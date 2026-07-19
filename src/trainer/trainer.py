# -*- coding: utf-8 -*-

import os
import time
import torch
import torch.nn as nn
import numpy as np
import soundfile as sf
import json
from PIL import Image

from utils.losses import batchMean_sisnrLoss
from torch.optim.lr_scheduler import ReduceLROnPlateau,LinearLR, SequentialLR,LambdaLR

class Trainer(object):
    
    def __init__(self, chkpt_dir, data, model, optimizer, scheduler, logger, config,start_epoch, rank=0):
        self.tr_loader = data['tr_loader']
        self.cv_loader = data['cv_loader']
        
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler

        # Training config
        self.epochs = config['epochs']
        self.max_norm = config['max_norm']
        self.accumulation_steps = config['accumulation_steps']
        self.logger = logger
        # save and load model
        self.save_folder = chkpt_dir
        self.checkpoint = config['checkpoint']
        self.rank = rank
        
        # logging
        self.print_freq = config['print_freq']
        if self.rank == 0:
            os.makedirs(self.save_folder, exist_ok=True)
        self.best_val_loss = float("inf")
        self.start_epoch = start_epoch
        
      
        self.samples_dir = os.path.join(self.save_folder, 'samples')
        if self.rank == 0:
            os.makedirs(self.samples_dir, exist_ok=True)
        self.samples_save_count = 0  
        self.sample_rate = config.get('sample_rate', 8000)  
        
       
        if 'STFT' in config and hasattr(config['STFT'], 'hop_length'):
            self.hop_length = config['STFT'].hop_length
        elif isinstance(config.get('STFT'), dict):
            self.hop_length = config['STFT'].get('hop_length', 64)
        else:      
            self.hop_length = 64

    def _set_data_epoch(self, epoch):
        sampler = getattr(self.tr_loader, 'sampler', None)
        if hasattr(sampler, 'set_epoch'):
            sampler.set_epoch(epoch)
        dataset = getattr(self.tr_loader, 'dataset', None)
        if hasattr(dataset, 'set_epoch'):
            dataset.set_epoch(epoch)
        
    def _run_train_epoch(self, epoch):

        start = time.time()
        total_loss = 0
        data_loader = self.tr_loader

        for i, (data) in enumerate(data_loader):

            mixture, source, embd, ilens,info = data
            mixture = mixture.cuda()
            source = source.cuda()
            embd = embd.cuda()
            ilens = ilens.cuda()
            
            initial_aux = embd.clone() if isinstance(embd, torch.Tensor) else embd
            
            model_output = self.model(mixture, embd)
            
            if isinstance(model_output, dict):
                estimate_source = model_output['est_list']
                aux_list = model_output.get('aux_list', None)       
                save_embd = aux_list          
                if 'info' in model_output:
                    info = model_output['info']
            elif isinstance(model_output, tuple) and len(model_output) == 2:
             
                estimate_source, aux_list = model_output
                save_embd = aux_list
            else:
                estimate_source = model_output
                save_embd = embd
            
        
            
            loss = batchMean_sisnrLoss(estimate_source, source)
            if torch.isnan(loss):            
                self.logger.info(f"nan:{info}")
                continue
            torch.distributed.barrier()
            loss.backward()
            if (i + 1) % self.accumulation_steps == 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(),
                                            self.max_norm)
                self.optimizer.step()
                self.optimizer.zero_grad()
                if isinstance(self.scheduler, LambdaLR):
                    self.scheduler.step() 
         
            total_loss += loss.item()

            if i % self.print_freq == 0:
                current_lr = self.optimizer.param_groups[0]['lr']
                log_str = 'Epoch {0:3d} | Iter {1:5d} | Average Loss {2:3.3f} | Current Loss {3:3.6f} | LR {4:.6f} | {5:5.1f} ms/batch | {6:}'.format(
                        epoch + 1, i + 1, total_loss / (i + 1),
                        loss.item(), current_lr,
                        1000 * (time.time() - start) / (i + 1),
                        ""
                    )

                self.logger.info(log_str)
                print(log_str)
                for handler in self.logger.handlers:
                    handler.flush()
        torch.cuda.empty_cache()

        return total_loss / (i + 1)
    
    def _run_valid_epoch(self, epoch):

        start = time.time()
        total_loss = 0
        total_sisnr = 0
        total_sisnri = 0
        data_loader = self.cv_loader

        for i, (data) in enumerate(data_loader):

            mixture, source, embd, ilens,info = data
            mixture = mixture.cuda()
            source = source.cuda()
            embd = embd.cuda()
            ilens = ilens.cuda()
            
        
            initial_aux = embd.clone() if isinstance(embd, torch.Tensor) else embd
            
            model_output = self.model(mixture, embd)
            
            if isinstance(model_output, dict):
                estimate_source = model_output['est_list']
                aux_list = model_output.get('aux_list', None)
                save_embd = aux_list
                if 'info' in model_output:
                    info = model_output['info']
            elif isinstance(model_output, tuple) and len(model_output) == 2:
                estimate_source, aux_list = model_output
                save_embd = aux_list
            else:
                estimate_source = model_output
                save_embd = embd
            
            min_len = min(estimate_source.shape[1], source.shape[1])
            loss = batchMean_sisnrLoss(estimate_source[:,:min_len], source[:,:min_len])
            mixture_loss = batchMean_sisnrLoss(mixture[:,:min_len], source[:,:min_len])
            
            total_loss += loss.item()
            total_sisnr += -loss.item()
            total_sisnri += mixture_loss.item() - loss.item()

            if i % self.print_freq == 0:
                self.logger.info('Epoch {0:3d} | Iter {1:5d} | Average Valid Loss {2:3.3f} | '
                    'Current Valid Loss {3:3.6f} | {4:5.1f} ms/batch'.format(
                        epoch + 1, i + 1, total_loss / (i + 1),
                        loss.item(), 1000 * (time.time() - start) / (i + 1)))
        
        stats = torch.tensor(
            [total_loss, total_sisnr, total_sisnri, i + 1],
            dtype=torch.float64,
            device=mixture.device,
        )
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.SUM)
        total_loss, total_sisnr, total_sisnri, sample_count = stats.tolist()
        torch.cuda.empty_cache()

        if self.rank == 0:
            self.logger.info(
                'Valid metrics | SI-SNR %.3f dB | SI-SNRi %.3f dB',
                total_sisnr / sample_count, total_sisnri / sample_count
            )

        return total_loss / sample_count
    
    def train(self):

        
        for epoch in range(self.start_epoch, self.epochs):
         
            self.samples_save_count = 0
            self._set_data_epoch(epoch)

            optim_state = self.optimizer.state_dict()
            self.logger.info('epoch start Learning rate: {lr:.6f}'.format(lr=optim_state['param_groups'][0]['lr']))
            self.logger.info("Training...")

            # train stage
            self.model.train()
            start = time.time()
            tr_loss = self._run_train_epoch(epoch)

            # train log
            self.logger.info('-' * 85)
            self.logger.info('Train Summary | End of Epoch {0:5d} | Time {1:.2f}s | '
                'Train Loss {2:.3f}'.format(
                    epoch + 1, time.time() - start, tr_loss))
            self.logger.info('-' * 85)

            # Save model each epoch
            if hasattr(torch.distributed, 'is_initialized') and torch.distributed.is_initialized():
                torch.distributed.barrier()
            if self.checkpoint and self.rank == 0:
                file_path = os.path.join(
                    self.save_folder, 'epoch%d.pth.tar' % (epoch + 1))
                torch.save({
                    'epoch': epoch+1,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state': self.optimizer.state_dict(),
                    'trandom_state': torch.get_rng_state(),
                    'nrandom_state': np.random.get_state()}, file_path)
                self.logger.info('Saving checkpoint model to %s' % file_path)

            # validation stage
            self.logger.info('Cross validation...')
            
            self.model.eval()
            with torch.no_grad():
                val_loss = self._run_valid_epoch(epoch)
                
            # val log
            self.logger.info('-' * 85)
            self.logger.info('Valid Summary | End of Epoch {0} | Time {1:.2f}s | '
                'Valid Loss {2:.3f}'.format(
                    epoch + 1, time.time() - start, val_loss))
            self.logger.info('-' * 85)

            # save the temp_best model
            if hasattr(torch.distributed, 'is_initialized') and torch.distributed.is_initialized():
                torch.distributed.barrier()
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                if self.rank == 0:
                    best_file_path = os.path.join(
                        self.save_folder, 'temp_best.pth.tar')
                    torch.save({
                        'epoch': epoch+1,
                        'model_state_dict': self.model.state_dict(),
                        'optimizer_state': self.optimizer.state_dict(),
                        'trandom_state': torch.get_rng_state(),
                        'nrandom_state': np.random.get_state()}, best_file_path)
                    self.logger.info("Find better validated model, saving to %s" % best_file_path)
            if isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(val_loss) 



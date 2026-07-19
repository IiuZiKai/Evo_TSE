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
        self.max_samples_per_epoch = config.get('max_samples_per_epoch', 0)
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

    def _save_sample_data(self, mixture, source, estimate, epoch, index, split, embd=None):
        sample_dir = os.path.join(
            self.samples_dir, f'epoch_{epoch:04d}', f'{split}_{index:04d}'
        )
        os.makedirs(sample_dir, exist_ok=True)
        mix = mixture[0].detach().cpu()
        ref = source[0].detach().cpu()
        est = estimate[0].detach().cpu()
        for step in range(mix.shape[0]):
            sf.write(os.path.join(sample_dir, f'{step:02d}_mix.wav'), mix[step].numpy(), self.sample_rate)
            sf.write(os.path.join(sample_dir, f'{step:02d}_ref.wav'), ref[step].numpy(), self.sample_rate)
            sf.write(os.path.join(sample_dir, f'{step:02d}_est.wav'), est[step].numpy(), self.sample_rate)
        if isinstance(embd, (list, tuple)):
            for step, aux in enumerate(embd):
                if isinstance(aux, torch.Tensor):
                    aux_wav = aux[0].detach().cpu().numpy() if aux.dim() > 1 else aux.detach().cpu().numpy()
                    sf.write(os.path.join(sample_dir, f'{step:02d}_aux.wav'), aux_wav, self.sample_rate)
    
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
            # import pdb;pdb.set_trace()
    
            initial_aux = embd.clone() if isinstance(embd, torch.Tensor) else embd
            
            model_output = self.model(mixture, embd,label=source)
            
            
            estimate_source = model_output['est_list']
            loss_dict = model_output['loss_dict']
            info = model_output['info']
            aux_list = model_output['aux_list']
        
            loss = loss_dict['total_loss']
            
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
            
            model_output = self.model(mixture, embd,label=source)
            
            estimate_source = model_output['est_list']
            
            info = model_output['info']
            aux_list = model_output['aux_list']
            loss_dict = model_output['loss_dict']
            loss = loss_dict['total_loss']
            sisnr_loss = loss_dict['sisdr_loss']
            mixture_loss = batchMean_sisnrLoss(mixture, source)
            
            if self.rank == 0 and i < self.max_samples_per_epoch:
                self._save_sample_data(
                    mixture, source, estimate_source,
                    epoch + 1, i, split='valid', embd=aux_list
                )
              

            total_loss += loss.item()
            total_sisnr += -sisnr_loss.item()
            total_sisnri += mixture_loss.item() - sisnr_loss.item()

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



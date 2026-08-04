# -*- coding: utf-8 -*-

import os
import random
import time
import torch
import torch.nn as nn
import numpy as np
import soundfile as sf
import json
from PIL import Image
from contextlib import nullcontext

from utils.losses import batchMean_sisnrLoss
from trainer.training_utils import all_ranks_finite, atomic_torch_save, preserve_legacy_best

from torch.optim.lr_scheduler import ReduceLROnPlateau,LinearLR, SequentialLR,LambdaLR
class Trainer(object):
    
    def __init__(self, chkpt_dir, data, model, optimizer, scheduler, logger, config,
                 start_epoch, rank=0, resume_state=None, accelerator=None):
        self.tr_loader = data['tr_loader']
        self.cv_loader = data['cv_loader']
        
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        if accelerator is None:
            raise ValueError('accelerator must be provided')
        self.accelerator = accelerator
        self.device = accelerator.device
        self.scheduler_type = config['sch_type']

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
        resume_state = resume_state or {}
        self.best_val_loss = float(resume_state.get('best_val_loss', float("inf")))
        if self.rank == 0 and resume_state and 'best_val_loss' not in resume_state:
            preserve_legacy_best(
                os.path.join(self.save_folder, 'temp_best.pth.tar'), self.logger
            )
        self.start_epoch = start_epoch
        self.global_step = int(resume_state.get('global_step', 0))
        self.batch_step = int(resume_state.get('batch_step', 0))
        self.early_stopping = bool(config.get('early_stopping', False))
        self.early_stopping_min_epochs = max(
            1, int(config.get('early_stopping_min_epochs', 10))
        )
        self.early_stopping_patience = max(
            1, int(config.get('early_stopping_patience', 8))
        )
        self.early_stopping_min_delta = float(
            config.get('early_stopping_min_delta', 0.0)
        )
        if self.early_stopping_min_delta < 0:
            raise ValueError('early_stopping_min_delta must be non-negative')
        self.early_stop_bad_epochs = int(
            resume_state.get('early_stop_bad_epochs', 0)
        )
        self.tensorboard_log_interval = max(
            1, int(config.get('tensorboard_log_interval', 10))
        )
        self.writer = None
        if self.rank == 0 and config.get('tensorboard', True):
            try:
                from torch.utils.tensorboard import SummaryWriter
            except ImportError as exc:
                raise RuntimeError(
                    "TensorBoard is enabled but not installed. Run: pip install tensorboard"
                ) from exc
            tensorboard_dir = config.get(
                'tensorboard_dir', os.path.join('runs', config['name'])
            )
            purge_step = self.batch_step + 1 if resume_state else None
            self.writer = SummaryWriter(log_dir=tensorboard_dir, purge_step=purge_step)
            self.logger.info('TensorBoard logs: %s', tensorboard_dir)
        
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
        if hasattr(self.tr_loader, 'set_epoch'):
            self.tr_loader.set_epoch(epoch)
        sampler = getattr(self.tr_loader, 'sampler', None)
        if hasattr(sampler, 'set_epoch'):
            sampler.set_epoch(epoch)
        dataset = getattr(self.tr_loader, 'dataset', None)
        if hasattr(dataset, 'set_epoch'):
            dataset.set_epoch(epoch)

    def _checkpoint_state(self, epoch):
        return {
            'epoch': epoch,
            'model_state_dict': self.accelerator.get_state_dict(self.model),
            'optimizer_state': self.optimizer.state_dict(),
            'scheduler_state': self.scheduler.state_dict(),
            'best_val_loss': self.best_val_loss,
            'global_step': self.global_step,
            'batch_step': self.batch_step,
            'early_stop_bad_epochs': self.early_stop_bad_epochs,
            'python_random_state': random.getstate(),
            'numpy_random_state': np.random.get_state(),
            'torch_random_state': torch.get_rng_state(),
            'cuda_random_state': torch.cuda.get_rng_state_all(),
        }

    def _optimizer_step(self, gradient_scale=1.0):
        if gradient_scale != 1.0:
            for parameter in self.model.parameters():
                if parameter.grad is not None:
                    parameter.grad.mul_(gradient_scale)
        grad_norm = self.accelerator.clip_grad_norm_(
            self.model.parameters(), self.max_norm
        )
        gradients_finite = all_ranks_finite(grad_norm)
        if not gradients_finite:
            self.logger.warning('Skipping optimizer step with non-finite gradients')
            if self.accelerator.scaler is not None:
                self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            return False
        self.optimizer.step()
        step_was_skipped = self.accelerator.optimizer_step_was_skipped
        self.optimizer.zero_grad(set_to_none=True)
        if step_was_skipped:
            self.logger.warning('Accelerate GradScaler skipped optimizer step')
            return False
        self.global_step += 1
        if self.scheduler_type in {'LambdaLR', 'CosLR'}:
            self.scheduler.step()
        return True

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
        processed_batches = 0
        accumulated_batches = 0
        data_loader = self.tr_loader
        self.optimizer.zero_grad(set_to_none=True)
        last_batch_end = time.perf_counter()

        for i, (data) in enumerate(data_loader):
            data_ready = time.perf_counter()
            data_ms = 1000.0 * (data_ready - last_batch_end)
            step_start = data_ready

            mixture, source, embd, ilens,info = data
            mixture = mixture.to(self.device, non_blocking=True)
            source = source.to(self.device, non_blocking=True)
            embd = embd.to(self.device, non_blocking=True)
            ilens = ilens.to(self.device, non_blocking=True)
            # import pdb;pdb.set_trace()
    
            initial_aux = embd.clone() if isinstance(embd, torch.Tensor) else embd
            
            with self.accelerator.autocast():
                model_output = self.model(mixture, embd, label=source)
            
            
            estimate_source = model_output['est_list']
            loss_dict = model_output['loss_dict']
            info = model_output['info']
            aux_list = model_output['aux_list']
        
            loss = loss_dict['total_loss']
            
            if not all_ranks_finite(loss):
                self.logger.warning(
                    'Skipping non-finite training loss at epoch %d batch %d',
                    epoch + 1, i + 1,
                )
                self.optimizer.zero_grad(set_to_none=True)
                accumulated_batches = 0
                last_batch_end = time.perf_counter()
                continue

            sync_gradients = (
                accumulated_batches + 1 == self.accumulation_steps
                or i + 1 == len(data_loader)
            )
            sync_context = (
                nullcontext() if sync_gradients
                else self.accelerator.no_sync(self.model)
            )
            with sync_context:
                self.accelerator.backward(loss)
            accumulated_batches += 1
            if accumulated_batches == self.accumulation_steps:
                self._optimizer_step()
                accumulated_batches = 0
            

            total_loss += loss.item()
            processed_batches += 1
            self.batch_step += 1
            step_ms = 1000.0 * (time.perf_counter() - step_start)
            samples_per_second = mixture.shape[0] * 1000.0 / max(
                data_ms + step_ms, 1e-12
            )

            if (
                self.writer is not None
                and self.batch_step % self.tensorboard_log_interval == 0
            ):
                self.writer.add_scalar('train/loss_batch', loss.item(), self.batch_step)
                self.writer.add_scalar(
                    'train/learning_rate', self.optimizer.param_groups[0]['lr'], self.batch_step
                )
                self.writer.add_scalar('perf/data_ms', data_ms, self.batch_step)
                self.writer.add_scalar('perf/step_ms', step_ms, self.batch_step)
                self.writer.add_scalar(
                    'perf/samples_per_second', samples_per_second, self.batch_step
                )

            if i % self.print_freq == 0:
                current_lr = self.optimizer.param_groups[0]['lr']
                log_str = 'Epoch {0:3d} | Iter {1:5d} | Average Loss {2:3.3f} | Current Loss {3:3.6f} | LR {4:.6f} | {5:5.1f} ms/batch | {6:}'.format(
                        epoch + 1, i + 1, total_loss / processed_batches,
                        loss.item(), current_lr,
                        1000 * (time.time() - start) / (i + 1),
                        ""
                    )
                self.logger.info(log_str)
                print(log_str)
                for handler in self.logger.handlers:
                    handler.flush()
            last_batch_end = time.perf_counter()
        if accumulated_batches:
            self._optimizer_step(self.accumulation_steps / accumulated_batches)
        torch.cuda.empty_cache()

        if processed_batches == 0:
            raise RuntimeError('Every training batch had a non-finite loss')
        return total_loss / processed_batches
    
    def _run_valid_epoch(self, epoch):

        start = time.time()
        total_loss = 0
        total_sisnr = 0
        total_sisnri = 0
        local_count = 0
        data_loader = self.cv_loader

        for i, (data) in enumerate(data_loader):

            mixture, source, embd, ilens,info = data
            mixture = mixture.to(self.device, non_blocking=True)
            source = source.to(self.device, non_blocking=True)
            embd = embd.to(self.device, non_blocking=True)
            ilens = ilens.to(self.device, non_blocking=True)
            
            initial_aux = embd.clone() if isinstance(embd, torch.Tensor) else embd
            
            with self.accelerator.autocast():
                model_output = self.model(mixture, embd, label=source)
            
            estimate_source = model_output['est_list']
            
            info = model_output['info']
            aux_list = model_output['aux_list']
            loss_dict = model_output['loss_dict']
            loss = loss_dict['total_loss']
            sisnr_loss = loss_dict['sisdr_loss']
            mixture_loss = batchMean_sisnrLoss(mixture.float(), source.float())
            if not all_ranks_finite(torch.stack((loss, sisnr_loss, mixture_loss))):
                raise RuntimeError(
                    f'Non-finite validation metric at epoch {epoch + 1} batch {i + 1}'
                )
            
            if self.rank == 0 and i < self.max_samples_per_epoch:
                self._save_sample_data(
                    mixture, source, estimate_source,
                    epoch + 1, i, split='valid', embd=aux_list
                )
              

            total_loss += loss.item()
            total_sisnr += -sisnr_loss.item()
            total_sisnri += mixture_loss.item() - sisnr_loss.item()
            local_count += 1

            if i % self.print_freq == 0:
                self.logger.info('Epoch {0:3d} | Iter {1:5d} | Average Valid Loss {2:3.3f} | '
                    'Current Valid Loss {3:3.6f} | {4:5.1f} ms/batch'.format(
                        epoch + 1, i + 1, total_loss / local_count,
                        loss.item(), 1000 * (time.time() - start) / (i + 1)))
        
        if local_count == 0:
            raise RuntimeError('Validation loader produced no batches')
        stats = torch.tensor(
            [total_loss, total_sisnr, total_sisnri, local_count],
            dtype=torch.float64,
            device=mixture.device,
        )
        stats = self.accelerator.reduce(stats, reduction='sum')
        total_loss, total_sisnr, total_sisnri, sample_count = stats.tolist()
        torch.cuda.empty_cache()

        if self.rank == 0:
            self.logger.info(
                'Valid metrics | SI-SNR %.3f dB | SI-SNRi %.3f dB',
                total_sisnr / sample_count, total_sisnri / sample_count
            )

        return {
            'loss': total_loss / sample_count,
            'si_snr': total_sisnr / sample_count,
            'si_snri': total_sisnri / sample_count,
        }
    
    def train(self):
        if (
            self.early_stopping
            and self.start_epoch >= self.early_stopping_min_epochs
            and self.early_stop_bad_epochs >= self.early_stopping_patience
        ):
            if self.rank == 0:
                self.logger.info(
                    'Checkpoint already satisfies early stopping at epoch %d '
                    '(%d non-improving epochs)',
                    self.start_epoch, self.early_stop_bad_epochs,
                )
            if self.writer is not None:
                self.writer.close()
            return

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

            # validation stage
            self.logger.info('Cross validation...')
            
            self.model.eval()
            with torch.no_grad():
                val_metrics = self._run_valid_epoch(epoch)
            val_loss = val_metrics['loss']
                
            # val log
            self.logger.info('-' * 85)
            self.logger.info('Valid Summary | End of Epoch {0} | Time {1:.2f}s | '
                'Valid Loss {2:.3f}'.format(
                    epoch + 1, time.time() - start, val_loss))
            self.logger.info('-' * 85)

            if self.scheduler_type == 'ReduceLR':
                self.scheduler.step(val_loss)

            is_best = val_loss < (
                self.best_val_loss - self.early_stopping_min_delta
            )
            if is_best:
                self.best_val_loss = val_loss
                self.early_stop_bad_epochs = 0
            else:
                self.early_stop_bad_epochs += 1

            if self.writer is not None:
                self.writer.add_scalar('epoch/index', epoch + 1, self.batch_step)
                self.writer.add_scalar('train/loss_epoch', tr_loss, self.batch_step)
                self.writer.add_scalar('valid/loss', val_loss, self.batch_step)
                self.writer.add_scalar(
                    'valid/si_snr', val_metrics['si_snr'], self.batch_step
                )
                self.writer.add_scalar(
                    'valid/si_snri', val_metrics['si_snri'], self.batch_step
                )
                self.writer.add_scalar(
                    'epoch/learning_rate',
                    self.optimizer.param_groups[0]['lr'],
                    self.batch_step,
                )
                self.writer.add_scalar(
                    'early_stop/bad_epochs',
                    self.early_stop_bad_epochs,
                    self.batch_step,
                )
                self.writer.flush()

            self.accelerator.wait_for_everyone()
            if self.rank == 0:
                state = self._checkpoint_state(epoch + 1)
                if self.checkpoint:
                    file_path = os.path.join(
                        self.save_folder, 'epoch%d.pth.tar' % (epoch + 1))
                    atomic_torch_save(state, file_path)
                    self.logger.info('Saving checkpoint model to %s', file_path)
                if is_best:
                    best_file_path = os.path.join(
                        self.save_folder, 'temp_best.pth.tar')
                    atomic_torch_save(state, best_file_path)
                    self.logger.info("Find better validated model, saving to %s" % best_file_path)

            should_stop = (
                self.early_stopping
                and epoch + 1 >= self.early_stopping_min_epochs
                and self.early_stop_bad_epochs >= self.early_stopping_patience
            )
            stop_flag = torch.tensor(
                int(should_stop), device=next(self.model.parameters()).device
            )
            stop_flag = self.accelerator.reduce(stop_flag, reduction='max')
            if stop_flag.item():
                if self.rank == 0:
                    self.logger.info(
                        'Early stopping after epoch %d: valid loss did not improve '
                        'for %d consecutive epochs',
                        epoch + 1, self.early_stop_bad_epochs,
                    )
                break

        if self.writer is not None:
            self.writer.close()



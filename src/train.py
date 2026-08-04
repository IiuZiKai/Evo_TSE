import os
import sys
import torch
sys.path.append('../../..')
import numpy as np
import logging
import argparse
import time
import random
import re
import shutil
import inspect
import math

from hyperpyyaml import load_hyperpyyaml
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau,LinearLR, SequentialLR,LambdaLR, ConstantLR
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
from dataset.data import tr_dataset, te_dataset
from dataset.data_group import tr_dataset_group, te_dataset_group
from dataset.emilia import EmiliaTSEDataset, EmiliaTSEGroupDataset

SEED = 3407
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

torch.cuda.manual_seed_all(SEED)


def _epoch_checkpoints(chkpt_dir):
    candidates = []
    for name in os.listdir(chkpt_dir) if os.path.isdir(chkpt_dir) else []:
        match = re.fullmatch(r'epoch(\d+)\.pth\.tar', name)
        if match:
            candidates.append((int(match.group(1)), os.path.join(chkpt_dir, name)))
    return [path for _, path in sorted(candidates, reverse=True)]


def _load_checkpoint(path):
    try:
        return torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        return torch.load(path, map_location='cpu')


def _load_training_checkpoint(path):
    checkpoint = _load_checkpoint(path)
    if not isinstance(checkpoint, dict):
        raise ValueError(f'Checkpoint is not a dictionary: {path}')
    required = {'epoch', 'model_state_dict', 'optimizer_state'}
    missing = sorted(required.difference(checkpoint))
    if missing:
        raise KeyError(f'Checkpoint {path} is missing required keys: {missing}')
    return checkpoint


def main(config, args):
    mixed_precision = str(config.get('mixed_precision', 'no')).strip().lower()
    mixed_precision = {'none': 'no', 'fp32': 'no', 'float32': 'no'}.get(
        mixed_precision, mixed_precision
    )
    if mixed_precision not in {'no', 'fp16', 'bf16'}:
        raise ValueError(
            f'mixed_precision must be no, fp16, or bf16; got {mixed_precision!r}'
        )
    accelerator = Accelerator(
        mixed_precision=mixed_precision,
        gradient_accumulation_steps=max(1, int(config['accumulation_steps'])),
        kwargs_handlers=[DistributedDataParallelKwargs(find_unused_parameters=True)],
    )
    rank = accelerator.process_index
    device = accelerator.device

    log_dir = os.path.join('logs', config['name'])
    if rank == 0:
        os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(
        log_dir, time.strftime('%Y-%m-%d-%H%M.log',time.localtime(time.time()))
    )

    root_logger = logging.getLogger()
    root_logger.handlers = []
    
    handlers = []

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    handlers.append(stream_handler)
    

    if rank == 0:
        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(logging.INFO)
        handlers.append(file_handler)
    

    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=handlers,
        force=True  
    )
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)

    dataset_type = config.get('dataset_type', 'normal')  
    
    if dataset_type in ('emilia', 'emilia_group'):
        manifest_dir = config['manifest_dir']
        common_kwargs = {
            'emilia_root': config['emilia_root'],
            'sample_rate': config['sample_rate'],
            'seed': config.get('seed', SEED),
            'snr_db_min': config.get('snr_db', [-5.0, 5.0])[0],
            'snr_db_max': config.get('snr_db', [-5.0, 5.0])[1],
            'max_audio_retries': config.get('max_audio_retries', 5),
            'min_segment_rms': config.get('min_segment_rms', 1e-5),
        }
        if dataset_type == 'emilia':
            logger.info("Using online Emilia Stage-I mixtures")
            trainset = EmiliaTSEDataset(
                manifest_path=os.path.join(manifest_dir, config.get('train_manifest', 'train.jsonl')),
                duration=config['duration'],
                aux_duration=config.get('aux_duration', 3.0),
                samples_per_epoch=config.get('train_samples_per_epoch', 100000),
                **common_kwargs,
            )
            validset = EmiliaTSEDataset(
                manifest_path=os.path.join(manifest_dir, config.get('valid_manifest', 'valid.jsonl')),
                recipe_path=os.path.join(
                    manifest_dir, config.get('valid_recipe', 'valid_stage1_recipes.jsonl')
                ),
                duration=config['duration'],
                aux_duration=config.get('aux_duration', 3.0),
                samples_per_epoch=1,
                **common_kwargs,
            )
        else:
            if config['batch_size'] != 1 or config['valid_batch_size'] != 1:
                raise ValueError("Emilia EvoTSE Stage-II requires batch_size=valid_batch_size=1")
            logger.info(f"Using online Emilia Stage-II groups, N={config['N']}")
            trainset = EmiliaTSEGroupDataset(
                manifest_path=os.path.join(manifest_dir, config.get('train_manifest', 'train.jsonl')),
                n=config['N'],
                duration=config['duration'],
                samples_per_epoch=config.get('train_samples_per_epoch', 10000),
                **common_kwargs,
            )
            validset = EmiliaTSEGroupDataset(
                manifest_path=os.path.join(manifest_dir, config.get('valid_manifest', 'valid.jsonl')),
                recipe_path=os.path.join(
                    manifest_dir, config.get('valid_recipe', 'valid_stage2_recipes.jsonl')
                ),
                n=config['N'],
                duration=config['duration'],
                samples_per_epoch=1,
                **common_kwargs,
            )
    elif dataset_type == 'group':
     
        if 'spk_group_json' not in config:
            raise ValueError("Using dataset_group requires spk_group_json parameter in config")
        if 'N' not in config:
            raise ValueError("Using dataset_group requires N parameter in config")
        
        logger.info(f"Using dataset_group, N={config['N']}")
        trainset = tr_dataset_group(
            mix_scp = os.path.join(config['train_path'], config['mix_scp']),
            ref_scp = os.path.join(config['train_path'], config['ref_scp']),
            spk_group_json = os.path.join(config['train_path'], config['spk_group_json']),
            N = config['N'],
            dur = config['duration'],
            fs = config['sample_rate'],
            expand = config.get('tr_expand', 200)
        )
        
        validset = tr_dataset_group(
            mix_scp = os.path.join(config['valid_path'], config['mix_scp']),
            ref_scp = os.path.join(config['valid_path'], config['ref_scp']),
            spk_group_json = os.path.join(config['valid_path'], config['spk_group_json']),
            dur = config['duration'],
            N = config['N'],
            fs = config['sample_rate'],
            expand = config.get('cv_expand', 200)
        )
    else:
        logger.info("Using normal dataset")
        trainset = tr_dataset(
            mix_scp = os.path.join(config['train_path'], config['mix_scp']),
            ref_scp = os.path.join(config['train_path'], config['ref_scp']),
            aux_scp = os.path.join(config['train_path'], config['aux_scp']),
            dur = config['duration'],
            fs = config['sample_rate']
        )
        
        validset = te_dataset(
            mix_scp = os.path.join(config['valid_path'], config['mix_scp']),
            ref_scp = os.path.join(config['valid_path'], config['ref_scp']),
            aux_scp = os.path.join(config['valid_path'], config['aux_scp']),
            fs = config['sample_rate']
        )
    
    num_workers = int(config['num_workers'])
    loader_options = {
        'num_workers': num_workers,
        'pin_memory': True,
    }
    if num_workers > 0:
        prefetch_factor = int(config.get('prefetch_factor', 4))
        if prefetch_factor < 1:
            raise ValueError('prefetch_factor must be at least 1')
        loader_options['prefetch_factor'] = prefetch_factor

    trainloader = DataLoader(
        dataset=trainset,
        batch_size=config['batch_size'],
        shuffle=True,
        **loader_options,
    )
    validloader = DataLoader(
        dataset=validset,
        batch_size=config['valid_batch_size'],
        shuffle=False,
        **loader_options,
    )

    data = {'tr_loader': trainloader, 'cv_loader': validloader}

    model = config['modules']['masknet']

    logger.info(model)
    logger.info('-' * 50)

    chkpt_dir = os.path.join('chkpt', config['name'])
    if rank == 0:
        os.makedirs(chkpt_dir, exist_ok=True)
        shutil.copyfile(args.config, os.path.join(chkpt_dir, 'config.yaml'))
        shutil.copyfile(inspect.getmodule(config['MaskNet'].__class__).__file__, os.path.join(chkpt_dir, 'model.py'))

    model_params = list(filter(lambda p: p.requires_grad, model.parameters()))
    optimizer = config['optimizer'](params=model_params)
    
    continue_from = config.get('continue_from', None)
    load_tar_model_from = config.get('load_tar_model_from', None)
    resume_state = {}
    if isinstance(continue_from, str) and continue_from.lower() == 'auto':
        continue_from = None
        for candidate in _epoch_checkpoints(chkpt_dir):
            try:
                resume_state = _load_training_checkpoint(candidate)
                continue_from = candidate
                break
            except Exception as exc:
                logger.warning('Ignoring unreadable checkpoint %s: %s', candidate, exc)
        if continue_from:
            logger.info(f'Auto-resume selected {continue_from}')
        else:
            logger.info(f'Auto-resume found no epoch checkpoint in {chkpt_dir}; starting fresh')


    # If both continue_from and load_tar_model_from are specified, continue_from takes precedence.
    if load_tar_model_from and not continue_from:

        from models.model_USEF_TF_Chain import SequentialTar_Model
        if isinstance(model, SequentialTar_Model):
            logger.info(f'Loading Tar_Model weights from {load_tar_model_from}')
            model.load_Tar_Model(load_tar_model_from)
            logger.info(f'Successfully loaded Tar_Model weights from {load_tar_model_from}')
        else:
            logger.warning(f'load_tar_model_from is specified but model is not SequentialTar_Model, skipping...')
    elif load_tar_model_from and continue_from:
        logger.warning(f'Both continue_from and load_tar_model_from are specified. continue_from will be used, load_tar_model_from will be ignored.')
    
    # model = torch.nn.DataParallel(model)

    if continue_from:
        logger.info('Loading checkpoint model %s', continue_from)
        if not resume_state:
            resume_state = _load_training_checkpoint(continue_from)
        ckpt = resume_state
        start_epoch = ckpt['epoch']
        state_dict = ckpt['model_state_dict']
        new_state_dict = {}
        for key, value in state_dict.items():
            new_key = key.replace('module.', '')
            new_state_dict[new_key] = value
            
        model.load_state_dict(new_state_dict)
    else:
        start_epoch = 0
    if config['sch_type'] == "ReduceLR":
        lr_scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3)
    elif config['sch_type'] == 'LinearLR':
        # pass
        warmup_steps = (
            config['sch_conf']['warm_up_step']  #* world_size
        )  # consider a fixed warmup steps while using accelerate multi-gpu ddp
        # otherwise by default with split_batches=False, warmup steps change with num_processes
        #total_steps = len(train_loader) * conf['scheduler']['max_epoch'] / conf['scheduler']['accumulation_steps']
        total_steps =  config['sch_conf']['total_steps'] 
        decay_steps = total_steps - warmup_steps
        logger.info(f"warmup_steps:{warmup_steps}")
        logger.info(f"decay_steps:{decay_steps}")
        warmup_scheduler = LinearLR(optimizer, start_factor=float(config['sch_conf']["start_factor1"]), end_factor=float(config['sch_conf']["end_factor1"]), total_iters=warmup_steps)
        decay_scheduler = LinearLR(optimizer, start_factor=float(config['sch_conf']["start_factor2"]), end_factor=float(config['sch_conf']["end_factor2"]), total_iters=decay_steps)
        lr_scheduler = SequentialLR(
            optimizer,schedulers=[warmup_scheduler, decay_scheduler], milestones=[warmup_steps]
        )
    elif config['sch_type'] == 'LambdaLR':
        initial_lr = optimizer.param_groups[0]['lr']
        print(f"initial_lr:{initial_lr}")
        target_lr = config['sch_conf']['target_lr']   # 例如 1e-3

        configured_warmup_steps = config['sch_conf']['warm_up_step']
        configured_total_steps = config['sch_conf']['total_steps']
        batches_per_process = math.ceil(len(trainloader) / accelerator.num_processes)
        updates_per_epoch = math.ceil(
            batches_per_process / max(int(config['accumulation_steps']), 1)
        )
        if isinstance(configured_total_steps, str) and configured_total_steps.lower() == 'auto':
            total_steps = updates_per_epoch * int(config['epochs'])
        else:
            total_steps = int(configured_total_steps)
        if (
            isinstance(configured_warmup_steps, str)
            and configured_warmup_steps.lower() == 'auto'
        ):
            warmup_ratio = float(config['sch_conf'].get('warm_up_ratio', 0.05))
            if not 0.0 <= warmup_ratio < 1.0:
                raise ValueError('LambdaLR warm_up_ratio must be in [0, 1)')
            warmup_steps = int(round(total_steps * warmup_ratio))
        else:
            warmup_steps = int(configured_warmup_steps)
        if total_steps <= warmup_steps:
            raise ValueError(
                f'LambdaLR total_steps ({total_steps}) must be greater than '
                f'warm_up_step ({warmup_steps})'
            )
        logger.info(
            'LambdaLR updates_per_epoch=%d, warmup_steps=%d, total_steps=%d',
            updates_per_epoch, warmup_steps, total_steps,
        )

        def lr_lambda(step):
            if step < warmup_steps:
                # warmup: initial_lr -> target_lr
                return (step / warmup_steps) * (target_lr / initial_lr)
            else:
                # decay 
                decay_steps = total_steps - warmup_steps
                progress = (step - warmup_steps) / decay_steps
                progress = min(max(progress, 0), 1)
                return (1 - progress) * (target_lr / initial_lr)

        lr_scheduler = LambdaLR(optimizer, lr_lambda)
    elif config['sch_type'] == 'CosLR':
        initial_lr = optimizer.param_groups[0]['lr']
        logger.info(f"initial_lr:{initial_lr}")
        
        min_lr_ratio = config['sch_conf'].get('min_lr_ratio', 0.1) 
        max_lr_ratio = config['sch_conf'].get('max_lr_ratio', 1.0)
        period = config['sch_conf'].get('period', 1000)  
        
        logger.info(f"CosLR: min_lr_ratio={min_lr_ratio}, max_lr_ratio={max_lr_ratio}, period={period}")
        
        def lr_lambda_cos(step):

            cos_value = np.sin(2 * np.pi * step / period)
            lr_ratio = min_lr_ratio + (max_lr_ratio - min_lr_ratio) * (cos_value + 1) / 2
            return lr_ratio
        
        lr_scheduler = LambdaLR(optimizer, lr_lambda_cos)
    elif config['sch_type'] == 'FixedLR' or config['sch_type'] == 'ConstantLR':
    
        logger.info(f"FixedLR: {optimizer.param_groups[0]['lr']}")
      
        lr_scheduler = ConstantLR(optimizer, factor=1.0, total_iters=0)
    else:
        raise Exception(f"unknown scheduler type: {config['sch_type']}")

    if resume_state:
        optimizer.load_state_dict(resume_state['optimizer_state'])
        logger.info('Restored optimizer state')
    if resume_state.get('scheduler_state') is not None:
        lr_scheduler.load_state_dict(resume_state['scheduler_state'])
        logger.info('Restored learning-rate scheduler state')
    elif resume_state:
        if isinstance(lr_scheduler, LambdaLR):
            estimated_step = start_epoch * updates_per_epoch
            lr_scheduler.last_epoch = estimated_step
            restored_lrs = [
                base_lr * lr_lambda_fn(estimated_step)
                for base_lr, lr_lambda_fn in zip(
                    lr_scheduler.base_lrs, lr_scheduler.lr_lambdas
                )
            ]
            for group, learning_rate in zip(optimizer.param_groups, restored_lrs):
                group['lr'] = learning_rate
            lr_scheduler._last_lr = restored_lrs
            logger.warning(
                'Legacy checkpoint has no scheduler state; reconstructed LambdaLR '
                'at estimated optimizer step %d', estimated_step,
            )
        else:
            logger.warning(
                'Legacy checkpoint has no scheduler state; preserving the optimizer '
                'learning rate but scheduler patience/history cannot be reconstructed'
            )

    if resume_state:
        python_state = resume_state.get('python_random_state')
        numpy_state = resume_state.get('numpy_random_state', resume_state.get('nrandom_state'))
        torch_state = resume_state.get('torch_random_state', resume_state.get('trandom_state'))
        cuda_state = resume_state.get('cuda_random_state')
        if python_state is not None:
            random.setstate(python_state)
        if numpy_state is not None:
            np.random.set_state(numpy_state)
        if torch_state is not None:
            torch.set_rng_state(torch_state)
        if cuda_state is not None:
            try:
                torch.cuda.set_rng_state_all(cuda_state)
            except Exception as exc:
                logger.warning('Could not restore CUDA RNG state: %s', exc)

    model, optimizer, trainloader, validloader = accelerator.prepare(
        model, optimizer, trainloader, validloader
    )
    data = {'tr_loader': trainloader, 'cv_loader': validloader}
    logger.info(
        'Accelerate initialized | device=%s | processes=%d | mixed_precision=%s',
        accelerator.device, accelerator.num_processes, accelerator.mixed_precision,
    )

    if args.trainer == 'evo':
        from trainer.trainer_evo import Trainer
    elif args.trainer == 'normal':
        from trainer.trainer import Trainer
    else:
        raise ValueError(f"unknown trainer: {args.trainer}")
        
    trainer = Trainer(chkpt_dir = chkpt_dir,
                      data = data,
                      model = model,
                      optimizer = optimizer,
                      scheduler= lr_scheduler,
                      logger = logger,
                      config = config,
                      start_epoch = start_epoch,
                      rank = rank,
                      resume_state = resume_state,
                      accelerator = accelerator,
    )
    resume_state.clear()
    trainer.train()


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Speech Separation: transformer')
    parser.add_argument('--config', default='config/config.yaml', type=str,
                        help='config file path (default: None)')
    parser.add_argument('--trainer', default='normal', type=str,
                        help='config file path (default: None)')
    
    args = parser.parse_args()

    # Read config of the whole system.
    assert os.path.isfile(args.config), "No such file: %s" % args.config
    with open(args.config, 'r') as f:
        config_strings = f.read()
    config = load_hyperpyyaml(config_strings)
    print('INFO: Loaded hparams from: {}'.format(args.config))

    main(config, args)

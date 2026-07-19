import os
import sys
import torch
sys.path.append('../../..')
import numpy as np
import logging
import argparse
import time
import random
import shutil
import inspect

from hyperpyyaml import load_hyperpyyaml
from torch.utils.data.distributed import DistributedSampler
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import ReduceLROnPlateau,LinearLR, SequentialLR,LambdaLR, ConstantLR
import torch.distributed as dist


from torch.nn.parallel import DistributedDataParallel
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


def main(config, args):
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    rank = dist.get_rank()
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    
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
    
    train_sampler = DistributedSampler(trainset)
    trainloader = DataLoader(
            dataset=trainset, 
            batch_size=config['batch_size'],
            # shuffle=True,
            sampler=train_sampler,
            num_workers=config['num_workers'],
            pin_memory=True,
            # sampler=None,
    )
    
    val_sampler = DistributedSampler(validset, shuffle=False)
    validloader = DataLoader(
            dataset=validset, 
            batch_size=config['valid_batch_size'],
            shuffle=False,
            sampler=val_sampler,
            num_workers=config['num_workers'],
            pin_memory=True,
            # sampler=None,
    )
    
    data = {'tr_loader': trainloader, 'cv_loader': validloader}

    model = config['modules']['masknet']
    
    model.cuda()
    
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
        print('Loading checkpoint model %s' % continue_from)
        # import pdb;pdb.set_trace()
        ckpt = torch.load(continue_from)
        start_epoch = ckpt['epoch']
        state_dict = ckpt['model_state_dict']
        new_state_dict = {}
        for key, value in state_dict.items():
            new_key = key.replace('module.', '')
            new_state_dict[new_key] = value
            
        model.load_state_dict(new_state_dict)
        
        optimizer.load_state_dict(ckpt['optimizer_state'])
        # import pdb;pdb.set_trace()
        torch.set_rng_state((ckpt['trandom_state']))
        np.random.set_state((ckpt['nrandom_state']))
    else:
        start_epoch = 0
    model = DistributedDataParallel(model, device_ids=[local_rank], output_device=local_rank, find_unused_parameters=True)
    
    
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

        warmup_steps = config['sch_conf']['warm_up_step']
        total_steps = config['sch_conf']['total_steps']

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
    )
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

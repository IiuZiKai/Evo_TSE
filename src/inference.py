import os
import sys
sys.path.append('../../..')
import argparse
import torch
import numpy as np
from tqdm import tqdm
from mir_eval.separation import bss_eval_sources
from hyperpyyaml import load_hyperpyyaml
# from pypesq import pesq

from torch.utils.data import DataLoader
from collections import OrderedDict
from torch.utils.data import Dataset
import librosa
import soundfile as sf
from dataset.data_group import tt_dataset_group
from models.model_USEF_TF_Chain import SequentialTar_Model
from models.model_USEF_TFGridNet import Tar_Model
from utils.log_funs import _save_info
import json
from PIL import Image



def load_pretrained_modules(model, ckpt_path):

    model_info = torch.load(ckpt_path, map_location='cpu')
    state_dict = OrderedDict()
    for k, v in model_info['model_state_dict'].items():
        name = k.replace("module.", "").replace("convolution_", "convolution_module.")   # remove 'module.'
        state_dict[name] = v
    model.load_state_dict(state_dict)
    return model

def load_from_tar_model(model, chkpt_path):
    tar_model = model
    stft = tar_model.stft
    istft = tar_model.istft
    real_att = tar_model.att
    
    n_freqs = getattr(real_att, 'n_freqs', 65)
    n_head = getattr(real_att, 'n_head', 4)
    emb_dim = getattr(real_att, 'emb_dim', 96)

    num_layers = getattr(tar_model, 'num_layers', 4)
    masknet_config = config['MaskNet']
    hidden_channels = getattr(masknet_config, 'hidden_channels', 128)
    emb_ks = getattr(masknet_config, 'emb_ks', 1)
    emb_hs = getattr(masknet_config, 'emb_hs', 1)
    eps = getattr(masknet_config, 'eps', 1e-5)
    aux_update_type = getattr(masknet_config, 'aux_update_type', 'time')
    aux_update_hidden_dim = getattr(masknet_config, 'aux_update_hidden_dim', 512)
    aux_update_num_layers = getattr(masknet_config, 'aux_update_num_layers', 3)
    use_mag_phase = getattr(masknet_config, 'use_mag_phase', False)
    kv_qk_dim = getattr(masknet_config, 'kv_qk_dim', None)
    kv_selection_mode = getattr(masknet_config, 'kv_selection_mode', 'random')
    kv_chunk_win = getattr(masknet_config, 'kv_chunk_win', None)
    update_aux = getattr(masknet_config, 'update_aux', False)
    pre_init_aux = getattr(masknet_config, 'pre_init_aux', False)
    shuffle_aux = getattr(masknet_config, 'shuffle_aux', False)
    min_replace_percent = getattr(masknet_config, 'min_replace_percent', 0.1)
    max_replace_percent = getattr(masknet_config, 'max_replace_percent', 0.3)
   
    model = SequentialTar_Model(
        stft=stft,
        istft=istft,
        real_att=real_att,
        n_freqs=n_freqs,
        hidden_channels=hidden_channels,
        n_head=n_head,
        emb_dim=emb_dim,
        emb_ks=emb_ks,
        emb_hs=emb_hs,
        num_layers=num_layers,
        eps=eps,
        aux_update_type=aux_update_type,
        aux_update_hidden_dim=aux_update_hidden_dim,
        aux_update_num_layers=aux_update_num_layers,
        use_mag_phase=use_mag_phase,
        kv_qk_dim=kv_qk_dim,
        kv_selection_mode=kv_selection_mode,
        kv_chunk_win=kv_chunk_win,
        update_aux=update_aux,
        pre_init_aux=pre_init_aux,
        shuffle_aux=shuffle_aux,
        min_replace_percent=min_replace_percent,
        max_replace_percent=max_replace_percent,
    )
    
    model.load_Tar_Model(chkpt_path)
    return model




def main(config, args):

    model = config['modules']['masknet']

    if isinstance(model, SequentialTar_Model):
        model.load_Tar_Model(args.chkpt_path)
    elif isinstance(model, Tar_Model):
        model = load_from_tar_model(model, args.chkpt_path)
    else:
        raise ValueError("Unsupported model type for loading pretrained modules.")
    model.cuda()
    model.eval()
    

    testset = tt_dataset_group(
        mix_dir=args.mix_dir,
        spk_group_json=args.spk_group_json,
        fs=config['sample_rate']
    )
    
    test_dataloader = DataLoader(
        dataset=testset, 
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        sampler=None,
    )  

    fs = config['sample_rate']
    os.makedirs(args.dump_dir, exist_ok=True)
    
    with torch.no_grad():
        total_cnt = 1

        for i, (mix_wav_list, aux_wav, source_len, info) in enumerate(tqdm(test_dataloader, desc="Processing")):
           
            spk_id = info['spk_id'][0]  # batch_size=1
            mix_keys = info['mix_keys']  # list of keys
            
            num_mixes = len(mix_wav_list)
            tqdm.write(f"Processing speaker group {spk_id} with {num_mixes} mix audio(s)")
            
            if aux_wav.dim() == 1:
                aux_wav = aux_wav.unsqueeze(0)  # (T,) -> (1, T)
            aux_wav = aux_wav.cuda()  # (1, T)
            if isinstance(model, SequentialTar_Model):
                mix_wav_batch_list = []
                for mix_wav_item in mix_wav_list:
                    if mix_wav_item.dim() == 1:
                        mix_wav_batch = mix_wav_item.unsqueeze(0).cuda()
                    else:
                        mix_wav_batch = mix_wav_item.cuda()
                    mix_wav_batch_list.append(mix_wav_batch)
            
                model.set_aux_buffer_id(spk_id)
    
                result = model(mix_wav_batch_list, aux_wav)

                est_list = result['est_list']       #(1, N, T)
                aux_list = result.get('aux_list', None) #(1, N, T)
                info = result.get('info', {})

                update_info = info.get('update_info', None)
            else:
                est_list = []
                # One-stage backbone: loop through each mix audio
                for mix_idx, mix_wav in enumerate(mix_wav_list):
                    mix_wav = mix_wav.to(device)  # (1, T)
                    est = model(mix_wav, aux_wav)  # (1, T)
                    est_list.append(est)

            aux_list_np = None
            if aux_list is not None:
                if isinstance(aux_list, (list, tuple)):
                
                    aux_list_np = []
                    for aux_item in aux_list:
                        aux_np = aux_item.squeeze(0).cpu().numpy()  # (T_i,)
                        aux_list_np.append(aux_np)
                else:
                    aux_np = aux_list.squeeze(0).cpu().numpy()  # (N, T)
                    aux_list_np = [aux_np[n] for n in range(aux_np.shape[0])]
            
            initial_aux_np = aux_wav.squeeze(0).cpu().numpy()  # (T,)
            
            if args.save_intermediate:
                samples_dir = args.dump_dir+'samples'
                os.makedirs(samples_dir, exist_ok=True) 
                sample_dir = os.path.join(samples_dir, f'batch{i}_sample0_train')
                os.makedirs(sample_dir, exist_ok=True)
                _save_info(info, sample_dir, batch_idx=0)
                tqdm.write(f"  Saved intermediate results to: {sample_dir}")
            
          # save temp results for analysis
            if isinstance(est_list, (list, tuple)):

                for mix_idx, (mix_key, est_item) in enumerate(zip(mix_keys, est_list)):
                    # est_item: (1, T_i)
                    est_source = est_item.squeeze(0).cpu().numpy()  # (T_i,)
                    
                    mix_key_str = str(mix_key[0]) if hasattr(mix_key, '__getitem__') else str(mix_key)
                       
                    output_path = os.path.join(args.dump_dir, f"{mix_key_str}.wav")
                    sf.write(output_path, est_source, fs)
                    tqdm.write(f"  Saved: {output_path}")
                 
            else:

                est_list_np = est_list.squeeze(0).cpu().numpy()  # (N, T)
                for n_idx in range(est_list_np.shape[0]):
                    est_source = est_list_np[n_idx]  # (T,)
                       
                    mix_key = mix_keys[n_idx]
                    mix_key_str = str(mix_key[0].numpy()) if hasattr(mix_key, '__getitem__') else str(mix_key)
                    output_path = os.path.join(args.dump_dir, f"{mix_key_str}.wav")
                    sf.write(output_path, est_source, fs)
                    tqdm.write(f"  Saved: {output_path}")
                 
            total_cnt += 1

def si_snr(x, s, remove_dc=True):
    """
    Compute SI-SNR
    Arguments:
        x: vector, enhanced/separated signal
        s: vector, reference signal(ground truth)
    """

    def vec_l2norm(x):
        return np.linalg.norm(x, 2)

    # zero mean, seems do not hurt results
    if remove_dc:
        x_zm = x - np.mean(x)
        s_zm = s - np.mean(s)
        t = np.inner(x_zm, s_zm) * s_zm / vec_l2norm(s_zm)**2
        n = x_zm - t
    else:
        t = np.inner(x, s) * s / vec_l2norm(s)**2
        n = x - t
    return 20 * np.log10(vec_l2norm(t) / vec_l2norm(n))


if __name__ == '__main__':
    parser = argparse.ArgumentParser('Speech Separation Chain Inference')
    parser.add_argument('-c', '--config', type=str, default='',
                        help='config file path')
    parser.add_argument("--save_step",
                        type=int,
                        nargs='+',
                        default=None,
                        help="List of step indices to save aux_buffer_list (e.g., --save_step 100 200 300)")
    parser.add_argument("--load_aux_buffer",
                        type=str,
                        default=None,
                        help="Path to directory containing saved aux_buffer_list to load")
    parser.add_argument('-p', '--chkpt-path', type=str, default='',
                        help='path to the chosen checkpoint')
    parser.add_argument("--mix_dir",
                        type=str,
                        required=True,
                        help="Directory containing mix audio files")
    parser.add_argument("--spk_group_json",
                        type=str,
                        required=True,
                        help="Path to speaker group JSON file")
    parser.add_argument("--dump_dir",
                        type=str,
                        required=True,
                        help="Directory to save output wav files")
    parser.add_argument("--save_intermediate",
                        action='store_true',
                        default=False,
                        help="Save intermediate results (aux_list, update_info, etc.)")
    parser.add_argument("--spk_sim_throld",
                        type=float,
                        default=0.5,
                        help="Speaker similarity threshold")
    
    args = parser.parse_args()

    for f in args.config, args.chkpt_path:
        assert os.path.isfile(f), "No such file: %s" % f
    assert os.path.isfile(args.spk_group_json), "No such file: %s" % args.spk_group_json
    assert os.path.isdir(args.mix_dir), "No such directory: %s" % args.mix_dir

    with open(args.config, 'r') as f:
        config_strings = f.read()
    config = load_hyperpyyaml(config_strings)
    print('INFO: Loaded hparams from: {}'.format(args.config))

    main(config, args)


import os
import json
import torch  
import torch.nn.functional as F
import numpy as np
import librosa
import tqdm
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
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
    return 20 * np.log10(vec_l2norm(t) / (vec_l2norm(n))) #+1e-10))


def compute_sisnr(mix_wav_path, clean_wav_path,tgt_sr=8000):
    if not os.path.exists(mix_wav_path):
        print(f"{mix_wav_path} not exists")
        return None,None
    mix, sr = librosa.load(mix_wav_path)
    if tgt_sr != sr:
        mix = librosa.resample(mix, orig_sr=sr, target_sr=tgt_sr)

    clean, sr = librosa.load(clean_wav_path)
    if tgt_sr != sr:
        clean = librosa.resample(clean, orig_sr=sr, target_sr=tgt_sr)

    min_len = min(len(mix), len(clean))
    mix = mix[:min_len]
    clean = clean[:min_len]

    sisnr = si_snr(mix, clean)
    mix_len_in_sec = min_len / tgt_sr
    return sisnr,mix_len_in_sec

def _compute_sisdr_single(args):
    """Helper function to compute SISNR for a single file"""
    mix_wav, clean_wav, tgt_sr = args


    sisnr, mix_len_in_sec = compute_sisdr(mix_wav, clean_wav, tgt_sr)
    uid = os.path.splitext(os.path.basename(mix_wav))[0]
    return uid, sisnr, mix_len_in_sec

def compute_sisdr_dir(mix_list, clean_list, tgt_sr=8000, num_workers=16):
    sisnr_list = []
    sisnr_dict = {}

    args_list = [(mix, clean, tgt_sr) for mix, clean in zip(mix_list, clean_list)]

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        # Submit all tasks
        futures = [executor.submit(_compute_sisdr_single, args) for args in args_list]

        # Use tqdm to display progress
        for f in tqdm.tqdm(as_completed(futures), total=len(futures)):
            uid, sisnr, mix_len_in_sec = f.result()
            if sisnr is not None:
                sisnr_list.append(sisnr)
            sisnr_dict[uid] = [sisnr, mix_len_in_sec]

    avg_sisnr = np.mean(sisnr_list)
    return avg_sisnr, sisnr_dict


if __name__ == "__main__":

    test_dir = sys.argv[1]
    mix_dir = os.path.join(test_dir,'noisy')
    clean_dir = os.path.join(test_dir,'label')
    # aux_dir = os.path.join(test_dir,'aux')
    noisy_dir = os.path.join(test_dir,'noisy')
    extracted_dir = os.path.join(test_dir,'extracted')
 
    log_dir = os.path.join(test_dir,'log')
    os.makedirs(log_dir,exist_ok=True)
    
    
   
    for sub_dir in os.listdir(extracted_dir):
        
        if os.path.exists(os.path.join(log_dir,f"{sub_dir}.json")):
            continue
        if sub_dir.startswith('.') or sub_dir.endswith('_visual'):
            continue
        print(f"Processing {sub_dir}")
        
        log = os.path.join(log_dir,f"{sub_dir}.log") 
        
        if os.path.exists(log):
            print(f"{log} exists, skip")
            continue

        est_dir = os.path.join(extracted_dir,sub_dir)

        
        est_list = [os.path.join(est_dir, f) for f in os.listdir(est_dir) if f.endswith('.wav')]
        
        mix_list = [f.replace(f'extracted/{sub_dir}','noisy') for f in est_list]
        clean_list = [f.replace(f'extracted/{sub_dir}','label') for f in est_list]
    
        
        avg_sisnr_est,est_log = compute_sisnr_dir(est_list, clean_list,tgt_sr=8000)
        avg_sisnr_mix,mix_log = compute_sisnr_dir(mix_list, clean_list,tgt_sr=8000)
        
        
        
        dump_json = {}

        for uid in mix_log.keys():
            dump_json[uid] = [
                mix_log[uid][0],
                est_log[uid][0],
                0.0,
            ]
        with open(os.path.join(log_dir,f"{sub_dir}.json"),'w') as f:
            json.dump(dump_json,f,indent=4)

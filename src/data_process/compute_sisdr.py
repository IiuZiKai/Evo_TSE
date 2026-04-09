import os
import json
import torch  
import torch.nn.functional as F
import numpy as np
import librosa
import tqdm
import sys
import hashlib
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
    return 20 * np.log10(vec_l2norm(t) / (vec_l2norm(n)+1e-10))


def compute_sisnr(mix_wav_path, clean_wav_path,tgt_sr=8000):
    if not os.path.exists(mix_wav_path):
        print(f"{mix_wav_path} not exists in compute_sisnr")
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

def compute_sisdr_dir(mix_list, clean_list, tgt_sr=8000, num_workers=8, cache_dir=None):
    # If cache directory is provided, try to load cache
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        # Generate cache file name (based on hash of input list)
        cache_key = hashlib.md5(
            (str(sorted(mix_list)) + str(sorted(clean_list)) + str(tgt_sr)).encode()
        ).hexdigest()
        cache_file = os.path.join(cache_dir, f"sisnr_cache_{cache_key}.json")

        # Check if cache exists
        if os.path.exists(cache_file):
            print(f"Loading cached results from {cache_file}")
            with open(cache_file, 'r') as f:
                cached_data = json.load(f)
                # Convert list back to dict (JSON saves dict as list)
                sisnr_dict = {k: v if isinstance(v, list) else [v, 0] for k, v in cached_data['sisnr_dict'].items()}
                avg_sisnr = cached_data['avg_sisnr']
                return avg_sisnr, sisnr_dict
    
    # 计算 SISNR
    sisnr_list = []
    sisnr_dict = {}

    args_list = [(mix, clean, tgt_sr) for mix, clean in zip(mix_list, clean_list)]

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        # 提交所有任务
        futures = [executor.submit(_compute_sisnr_single, args) for args in args_list]

        # 使用 tqdm 显示进度
        for f in tqdm.tqdm(as_completed(futures), total=len(futures)):
            uid, sisnr, mix_len_in_sec = f.result()
            if sisnr is not None:
                sisnr_list.append(sisnr)
            sisnr_dict[uid] = [sisnr, mix_len_in_sec]

    avg_sisnr = np.mean(sisnr_list)
    
    # 如果提供了缓存目录，保存结果
    if cache_dir is not None:
        cache_data = {
            'avg_sisnr': float(avg_sisnr),
            'sisnr_dict': {k: v for k, v in sisnr_dict.items()}
        }
        with open(cache_file, 'w') as f:
            json.dump(cache_data, f, indent=4)
        print(f"Cached results saved to {cache_file}")
    
    return avg_sisnr, sisnr_dict



if __name__ == "__main__":
    # test_dir = '/home/node57_data/Anonymous/Emotion/ESD_simu/esd_simu_1113_wo_noise_filtered_data'
    test_dir = sys.argv[1]
    mix_dir = os.path.join(test_dir,'noisy')
    clean_dir = os.path.join(test_dir,'label')
    # aux_dir = os.path.join(test_dir,'aux')
    infer_dir = os.path.join(test_dir,'infer')
    noisy_dir = os.path.join(test_dir,'noisy')
    extracted_dir = os.path.join(test_dir,'extracted')
    # extracted_dir = ['/home/node50_ssd/Anonymous/TSE_models/EmoTSE/CREMA-D/simu_0930/extracted/X-TF-GridNet']
    log_dir = os.path.join(test_dir,'log')
    os.makedirs(log_dir,exist_ok=True)
    
    clean_list = [os.path.join(clean_dir, f) for f in os.listdir(clean_dir)]
    mix_list = [f.replace('label','noisy') for f in clean_list]
    infer_list = [f.replace('label','infer').replace('.wav','_0.wav') for f in clean_list]
      
    for sub_dir in os.listdir(extracted_dir):

        try:
            if os.path.exists(os.path.join(log_dir,f"{sub_dir}.json")):
                continue
            if sub_dir.startswith('.') or sub_dir.endswith('_visual') or sub_dir.endswith('samples'):
                continue
            print(f"Processing {sub_dir}")
            
            log = os.path.join(log_dir,f"{sub_dir}.log") 
            
            if os.path.exists(log):
                print(f"{log} exists, skip")
                continue
            # import pdb; pdb.set_trace()
            est_dir = os.path.join(extracted_dir,sub_dir)

            est_list = [f.replace('label',f'extracted/{sub_dir}') for f in clean_list]
            
            cache_dir = os.path.join(test_dir, 'sisnr_cache')
            
            avg_sisnr_est,est_log = compute_sisnr_dir(est_list, clean_list,tgt_sr=8000)
            avg_sisnr_infer,infer_log = compute_sisnr_dir(infer_list, est_list,tgt_sr=8000)
            avg_sisnr_mix,mix_log = compute_sisnr_dir(mix_list, clean_list,tgt_sr=8000, cache_dir=cache_dir)
            
            
            
            dump_json = {}
            # import pdb; pdb.set_trace()
            for uid in mix_log.keys():
                dump_json[uid] = [
                    mix_log[uid][0],
                    est_log[uid][0],
                    infer_log[uid+"_0"][0],
                ]
            with open(os.path.join(log_dir,f"{sub_dir}.json"),'w') as f:
                json.dump(dump_json,f,indent=4)
        except Exception as e:
            print(f"Error processing {sub_dir}: {e}")
            continue

import os
import torch
from torch.utils.data import Dataset
import numpy as np
import random
import librosa
import json

class tr_dataset_group(Dataset):
    def __init__(self, mix_scp, ref_scp, spk_group_json, N, dur, fs,expand=200):
        """
        Training dataset based on speaker groups.

        Args:
            mix_scp: Mixed audio scp file. Format: key /path/2/wav
            ref_scp: Reference audio scp file. Format: key /path/2/wav
            spk_group_json: Speaker group JSON file. Format: {spk_id: [spk1_key1, spk1_key2, ...]}
            N: Speaker group dimension. Each speaker corresponds to N mixed audios and N target audios.
            dur: Audio duration (seconds).
            fs: Sampling rate.
        """
        self.mix = {x.split()[0]: x.split()[1] for x in open(mix_scp)}
        self.ref = {x.split()[0]: x.split()[1] for x in open(ref_scp)}
        
        
        with open(spk_group_json, 'r') as f:
            self.spk_group = json.load(f)
        

        all_keys = set()
        for spk_id, keys in self.spk_group.items():
            all_keys.update(keys)
            for key in keys:
                assert key in self.mix, f"Key {key} not found in mix_scp"
                assert key in self.ref, f"Key {key} not found in ref_scp"
        
        self.N = N
        self.tlen = int(dur * fs)
        self.fs = fs
     
        self.spk_ids = list(self.spk_group.keys())
        self.spk_len = len(self.spk_ids)
        self.len = self.spk_len * expand

    
    def _trun_wav(self, y, tlen, offset=0):

        if y.shape[0] < tlen:
            npad = tlen - y.shape[0]
            y = np.pad(y, (0, npad), mode='constant', constant_values=0)
        else:
            y = y[offset:offset+tlen]
        return y 
    
    def __getitem__(self, sample_idx):
        """
        Returns a single sample.

        Returns:
            mix_wav: torch.Tensor, shape (N, T)
            target_wav: torch.Tensor, shape (N, T)
            aux_wav: torch.Tensor, shape (T,)
            source_len: torch.Tensor, shape (N,)
            info: dict, containing path information
        """
        if isinstance(sample_idx, int):
            index, tlen = sample_idx, None
        elif len(sample_idx) == 2:
            index, tlen = sample_idx
        else:
            raise AssertionError
        
        spk_id = self.spk_ids[index % self.spk_len]
        spk_keys = self.spk_group[spk_id]
        
        assert len(spk_keys) >= self.N + 1, \
            f"Speaker {spk_id} has only {len(spk_keys)} keys, but need at least {self.N + 1}"
        
        selected_keys = random.sample(spk_keys, self.N + 1)
        
        aux_key = selected_keys[0]
        aux_wav_path = self.ref[aux_key]
        
        mix_keys = selected_keys[1:]
        target_keys = selected_keys[1:]  
        
        aux_wav, _ = librosa.load(aux_wav_path, sr=self.fs)
        
        mix_wav_list = []
        target_wav_list = []
        source_len_list = []
        
        for mix_key, target_key in zip(mix_keys, target_keys):
            mix_wav_path = self.mix[mix_key]
            target_wav_path = self.ref[target_key]
            
            mix_wav_item, _ = librosa.load(mix_wav_path, sr=self.fs)
            target_wav_item, _ = librosa.load(target_wav_path, sr=self.fs)
            
            offset = random.randint(0, max(len(target_wav_item) - self.tlen, 0))
            target_wav_item = self._trun_wav(target_wav_item, self.tlen, offset)
            mix_wav_item = self._trun_wav(mix_wav_item, self.tlen, offset)
            
            mix_wav_list.append(mix_wav_item)
            target_wav_list.append(target_wav_item)
            source_len_list.append(len(target_wav_item))
        
       
        offset = random.randint(0, max(len(aux_wav) - self.tlen , 0))
        aux_wav = self._trun_wav(aux_wav, self.tlen , offset)  # aux_len = 3s
        
        mix_wav = torch.from_numpy(np.stack(mix_wav_list))  # (N, T)
        target_wav = torch.from_numpy(np.stack(target_wav_list))  # (N, T)
        aux_wav = torch.from_numpy(aux_wav)  # (T,)
        
        source_len = np.array(source_len_list)
        source_len = torch.from_numpy(source_len)  # (N,)
        
        info = {
            "aux_wav_path": aux_wav_path,
            "mix_wav_paths": [self.mix[key] for key in mix_keys],
            "target_wav_paths": [self.ref[key] for key in target_keys],
            "spk_id": spk_id,
            "aux_key": aux_key,
            "mix_keys": mix_keys,
            "target_keys": target_keys
        }
        
        return mix_wav, target_wav, aux_wav, source_len, info
    
    def __len__(self):
        return self.len


class te_dataset_group(Dataset):
    def __init__(self, mix_scp, ref_scp, spk_group_json, N, dur, fs, expand=200):
        
        self.mix = {x.split()[0]: x.split()[1] for x in open(mix_scp)}
        self.ref = {x.split()[0]: x.split()[1] for x in open(ref_scp)}
        
        with open(spk_group_json, 'r') as f:
            self.spk_group = json.load(f)
        
        for spk_id, keys in self.spk_group.items():
            for key in keys:
                assert key in self.mix, f"Key {key} not found in mix_scp"
        
        self.N = N
        self.fs = fs
        
        self.spk_ids = list(self.spk_group.keys())
        self.len = len(self.spk_ids)
    
    def _trun_wav(self, y, tlen, offset=0):
        if y.shape[0] < tlen:
            npad = tlen - y.shape[0]
            y = np.pad(y, (0, npad), mode='constant', constant_values=0)
        else:
            y = y[offset:offset+tlen]
        return y 
    
    def __getitem__(self, sample_idx):
     
        if isinstance(sample_idx, int):
            index, tlen = sample_idx, None
        elif len(sample_idx) == 2:
            index, tlen = sample_idx
        else:
            raise AssertionError
        
        spk_id = self.spk_ids[index]
        spk_keys = self.spk_group[spk_id]
        
        assert len(spk_keys) >= self.N + 1, \
            f"Speaker {spk_id} has only {len(spk_keys)} keys, but need at least {self.N + 1}"
        
        selected_keys = random.sample(spk_keys, self.N + 1)
        
        aux_key = selected_keys[0]
        aux_wav_path = self.ref[aux_key]
        
        mix_keys = selected_keys[1:]
        target_keys = selected_keys[1:] 
        
        aux_wav, _ = librosa.load(aux_wav_path, sr=self.fs)
        
        mix_wav_list = []
        target_wav_list = []
        source_len_list = []
        
        for mix_key, target_key in zip(mix_keys, target_keys):
            mix_wav_path = self.mix[mix_key]
            target_wav_path = self.ref[target_key]
            
            mix_wav_item, _ = librosa.load(mix_wav_path, sr=self.fs)
            target_wav_item, _ = librosa.load(target_wav_path, sr=self.fs)
            
            mix_wav_list.append(mix_wav_item)
            target_wav_list.append(target_wav_item)
            source_len_list.append(len(target_wav_item))
        
        mix_wav = torch.from_numpy(np.stack(mix_wav_list))  # (N, T)
        target_wav = torch.from_numpy(np.stack(target_wav_list))  # (N, T)
        aux_wav = torch.from_numpy(aux_wav)  # (T,)
        
        source_len = np.array(source_len_list)
        source_len = torch.from_numpy(source_len)  # (N,)
        
        info = {
            "aux_wav_path": aux_wav_path,
            "mix_wav_paths": [self.mix[key] for key in mix_keys],
            "target_wav_paths": [self.ref[key] for key in target_keys],
            "spk_id": spk_id,
            "aux_key": aux_key,
            "mix_keys": mix_keys,
            "target_keys": target_keys
        }
        
        return mix_wav, target_wav, aux_wav, source_len, info
    
    def __len__(self):
        return self.len


class tt_dataset_group(Dataset):
    def __init__(self, mix_dir, spk_group_json, fs):
        
        self.mix_dir = mix_dir

        with open(spk_group_json, 'r') as f:
            self.spk_group = json.load(f)

        for spk_id, spk_data in self.spk_group.items():
            mix_keys = spk_data.get("mix", [])
            for key in mix_keys:
                mix_path = os.path.join(self.mix_dir, str(key)+'.wav')
                assert os.path.exists(mix_path), f"Mix file {mix_path} does not exist for key {key}"

            aux_data = spk_data.get("aux", {})
            aux_path = aux_data.get("path")
            assert aux_path is not None, f"Speaker {spk_id} missing aux path"
            assert os.path.exists(aux_path), f"Aux path {aux_path} does not exist"
        
        self.fs = fs

        self.spk_ids = list(self.spk_group.keys())
        random.shuffle(self.spk_ids)
        self.spk_len = len(self.spk_ids)
        self.len = self.spk_len


    def __getitem__(self, sample_idx):
       
        if isinstance(sample_idx, int):
            index, tlen = sample_idx, None
        elif len(sample_idx) == 2:
            index, tlen = sample_idx
        else:
            raise AssertionError
        

        spk_id = self.spk_ids[index % self.spk_len]
        spk_data = self.spk_group[spk_id]
        

        aux_data = spk_data.get("aux", {})
        aux_wav_path = aux_data.get("path")
        assert aux_wav_path is not None, f"Speaker {spk_id} missing aux path"
        
        mix_keys_raw = spk_data.get("mix", [])
        assert len(mix_keys_raw) > 0, f"Speaker {spk_id} has no mix keys"
    

        mix_keys = [str(key) for key in mix_keys_raw]
        

        aux_wav, _ = librosa.load(aux_wav_path, sr=self.fs)
        
        mix_wav_list = []
        source_len_list = []
        mix_wav_paths = []
        
        for mix_key in mix_keys:
            mix_wav_path = os.path.join(self.mix_dir, mix_key+'.wav')
            mix_wav_item, _ = librosa.load(mix_wav_path, sr=self.fs)
            
         
           
            mix_wav_tensor = torch.from_numpy(mix_wav_item)
            mix_wav_list.append(mix_wav_tensor) 
            
            source_len_list.append(len(mix_wav_item))
            mix_wav_paths.append(mix_wav_path)

       
        mix_wav = mix_wav_list  
        
        aux_wav = torch.from_numpy(aux_wav)  # (T,)

        source_len = np.array(source_len_list)
        source_len = torch.from_numpy(source_len)  # (M,)
        
       
        info = {
            "aux_wav_path": aux_wav_path,
            "aux_uid": aux_data.get("uid"),
            "mix_wav_paths": mix_wav_paths,
            "spk_id": str(spk_id), 
            "mix_keys": mix_keys  
        }

        return mix_wav, aux_wav, source_len, info
    
    def __len__(self):
        return self.len


if __name__ == "__main__":
    import argparse
    import soundfile as sf
    
    parser = argparse.ArgumentParser(description="Test data_group dataset and save sample data")
    parser.add_argument("--mix_scp", type=str, default=None, help="Path to mixed audio scp file (required for train and test modes)")
    parser.add_argument("--ref_scp", type=str, default=None, help="Path to reference audio scp file (required for train and test modes)")
    parser.add_argument("--mix_dir", type=str, default=None, help="Path to mixed audio directory (required for tt mode)")
    parser.add_argument("--spk_group_json", type=str, required=True, help="Path to speaker group JSON file")
    parser.add_argument("--N", type=int, default=None, help="Speaker group dimension N (required for train and test modes)")
    parser.add_argument("--dur", type=float, default=4.0, help="Audio duration (seconds), default 4.0 (required for train mode)")
    parser.add_argument("--fs", type=int, default=16000, help="Sampling rate, default 16000")
    parser.add_argument("--aux_chunk_len", type=int, default=None, help="Target length for aux audio (number of samples), if None keep original length (tt mode)")
    parser.add_argument("--mix_chunk_len", type=int, default=None, help="Target length for mix audio (number of samples), if None keep original length (tt mode)")
    parser.add_argument("--sample_dir", type=str, required=True, help="Path to directory for saving sample data")
    parser.add_argument("--num_samples", type=int, default=5, help="Number of samples to save, default 5")
    parser.add_argument("--mode", type=str, default="train", choices=["train", "test", "tt"], 
                       help="Dataset mode: train, test, or tt, default train")
    
    args = parser.parse_args()
    
    # Parameter validation
    if args.mode in ["train", "test"]:
        if args.N is None:
            raise ValueError(f"--N argument is required in {args.mode} mode")
        if args.mix_scp is None:
            raise ValueError(f"--mix_scp argument is required in {args.mode} mode")
        if args.ref_scp is None:
            raise ValueError(f"--ref_scp argument is required in {args.mode} mode")
    elif args.mode == "tt":
        if args.mix_dir is None:
            raise ValueError(f"--mix_dir argument is required in tt mode")
    
    # Create save directory
    os.makedirs(args.sample_dir, exist_ok=True)
    
    # Create dataset instance
    if args.mode == "train":
        dataset = tr_dataset_group(
            mix_scp=args.mix_scp,
            ref_scp=args.ref_scp,
            spk_group_json=args.spk_group_json,
            N=args.N,
            dur=args.dur,
            fs=args.fs
        )
        print(f"Training dataset loaded, total {len(dataset)} speaker groups")
    elif args.mode == "test":
        dataset = te_dataset_group(
            mix_scp=args.mix_scp,
            ref_scp=args.ref_scp,
            spk_group_json=args.spk_group_json,
            N=args.N,
            fs=args.fs
        )
        print(f"Test dataset loaded, total {len(dataset)} speaker groups")
    else:  # mode == "tt"
        dataset = tt_dataset_group(
            mix_dir=args.mix_dir,
            spk_group_json=args.spk_group_json,
            fs=args.fs,
            aux_chunk_len=args.aux_chunk_len,
            mix_chunk_len=args.mix_chunk_len
        )
        print(f"tt dataset loaded, total {len(dataset)} speaker groups")
    
    # Save sample data
    num_samples_to_save = min(args.num_samples, len(dataset))
    print(f"Start saving {num_samples_to_save} samples...")
    
    for sample_idx in range(num_samples_to_save):
        mix_wav, target_wav, aux_wav, source_len, info = dataset[sample_idx]
        
        # Create sample subdirectory
        sample_subdir = os.path.join(args.sample_dir, f"sample_{sample_idx:03d}")
        os.makedirs(sample_subdir, exist_ok=True)
        
        # Process different data formats based on dataset mode
        if args.mode == "tt":
            # tt_dataset_group: If mix_chunk_len is not None, mix_wav is tensor (M, mix_chunk_len)
            # If mix_chunk_len is None, mix_wav is list
            if args.mix_chunk_len is not None:
                # mix_wav is tensor, shape (M, mix_chunk_len)
                num_mixes = mix_wav.shape[0]
                mix_wav_numpy = mix_wav.numpy()
                
                # Save mix audio files
                for n_idx in range(num_mixes):
                    mix_path = os.path.join(sample_subdir, f"mix_{n_idx:02d}.wav")
                    mix_audio = mix_wav_numpy[n_idx]
                    sf.write(mix_path, mix_audio, args.fs)
                
                mix_wav_shape = list(mix_wav.shape)
            else:
                # mix_wav is list
                mix_wav_list = mix_wav
                num_mixes = len(mix_wav_list)
                
                # Save mix audio files
                for n_idx, mix_wav_item in enumerate(mix_wav_list):
                    mix_path = os.path.join(sample_subdir, f"mix_{n_idx:02d}.wav")
                    mix_audio = mix_wav_item.numpy()
                    sf.write(mix_path, mix_audio, args.fs)
                
                mix_wav_shape = [list(mix_item.shape) for mix_item in mix_wav_list]
            
            # aux_wav: (T,) -> Save 1 file
            aux_path = os.path.join(sample_subdir, "aux.wav")
            aux_audio = aux_wav.numpy()
            sf.write(aux_path, aux_audio, args.fs)
            
            # Save metadata information
            metadata = {
                "sample_idx": sample_idx,
                "spk_id": info["spk_id"],
                "num_mixes": num_mixes,
                "fs": args.fs,
                "source_len": source_len.tolist(),
                "aux_wav_path": info["aux_wav_path"],
                "aux_uid": info.get("aux_uid"),
                "mix_keys": info["mix_keys"],
                "mix_wav_paths": info["mix_wav_paths"],
                "mix_chunk_len": args.mix_chunk_len,
                "aux_chunk_len": args.aux_chunk_len,
                "audio_shapes": {
                    "mix_wav": mix_wav_shape,
                    "aux_wav": list(aux_wav.shape),
                    "source_len": list(source_len.shape)
                }
            }
            
            print(f"Sample {sample_idx:03d} saved to {sample_subdir}")
            print(f"  - Speaker ID: {info['spk_id']}")
            print(f"  - Mix audio: {num_mixes} files")
            print(f"  - Aux audio: 1 file")
            print(f"  - Metadata: metadata.json")
        else:
            # tr_dataset_group or te_dataset_group: mix_wav is tensor (N, T)
            # Save audio files
            # mix_wav: (N, T) -> Save N files
            for n_idx in range(args.N):
                mix_path = os.path.join(sample_subdir, f"mix_{n_idx:02d}.wav")
                mix_audio = mix_wav[n_idx].numpy()
                sf.write(mix_path, mix_audio, args.fs)
            
            # target_wav: (N, T) -> Save N files
            for n_idx in range(args.N):
                target_path = os.path.join(sample_subdir, f"target_{n_idx:02d}.wav")
                target_audio = target_wav[n_idx].numpy()
                sf.write(target_path, target_audio, args.fs)
            
            # aux_wav: (T,) -> Save 1 file
            aux_path = os.path.join(sample_subdir, "aux.wav")
            aux_audio = aux_wav.numpy()
            sf.write(aux_path, aux_audio, args.fs)
            
            # Save metadata information
            metadata = {
                "sample_idx": sample_idx,
                "spk_id": info["spk_id"],
                "N": args.N,
                "fs": args.fs,
                "dur": args.dur if args.mode == "train" else None,
                "source_len": source_len.tolist(),
                "aux_key": info["aux_key"],
                "aux_wav_path": info["aux_wav_path"],
                "mix_keys": info["mix_keys"],
                "mix_wav_paths": info["mix_wav_paths"],
                "target_keys": info["target_keys"],
                "target_wav_paths": info["target_wav_paths"],
                "audio_shapes": {
                    "mix_wav": list(mix_wav.shape),
                    "target_wav": list(target_wav.shape),
                    "aux_wav": list(aux_wav.shape),
                    "source_len": list(source_len.shape)
                }
            }
            
            print(f"Sample {sample_idx:03d} saved to {sample_subdir}")
            print(f"  - Speaker ID: {info['spk_id']}")
            print(f"  - Mix audio: {args.N} files")
            print(f"  - Target audio: {args.N} files")
            print(f"  - Aux audio: 1 file")
            print(f"  - Metadata: metadata.json")
        
        # Save metadata file
        metadata_path = os.path.join(sample_subdir, "metadata.json")
        with open(metadata_path, 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
    
    print(f"\nAll samples saved to {args.sample_dir}")
    print(f"Usage instructions:")
    print(f"  - Each sample saved in sample_XXX subdirectory")
    if args.mode == "tt":
        print(f"  - mix_XX.wav: Mixed audio (count determined by mix list in JSON file)")
        print(f"  - aux.wav: Auxiliary registration audio (1)")
    else:
        print(f"  - mix_XX.wav: Mixed audio (total {args.N})")
        print(f"  - target_XX.wav: Target audio (total {args.N})")
        print(f"  - aux.wav: Auxiliary registration audio (1)")
    print(f"  - metadata.json: Contains all metadata information")
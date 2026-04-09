
import argparse
import torch
import numpy as np
from tqdm import tqdm
import os
import json
from PIL import Image
import soundfile as sf
from pathlib import Path

SAMPLE_RATE = 8000
def _to_numpy(value):
        if isinstance(value, torch.Tensor):
            return value.cpu().detach().numpy() if value.requires_grad else value.cpu().numpy()
        elif isinstance(value, np.ndarray):
            return value
        else:
            return None

def _save_info(info, base_dir, batch_idx=0):
        """
        Unified recursive saving rules: Automatically save based on key suffixes and value types.

        Rules:
        1. Dictionary handling: Check if the value is a dictionary.
        - If the value is a dictionary: Create a subdirectory and process recursively.
        - If the value is not a dictionary: Save as the specified type based on the key suffix.
        2. Key suffix rules:
        - .wav -> Save as audio
        - .txt -> Save as text
        - .png -> Save as image
        - .json -> Save as JSON
        - .npy -> Save as NumPy array
        - No suffix -> Automatically determine based on the value type

        Args:
            info: The information to be saved (dict).
            base_dir: The base directory for saving.
            batch_idx: Batch index (used to extract the corresponding sample from batched data).
        """
        if info is None:
            return
        
        if not isinstance(info, dict):
            return
        
        for key, value in info.items():
            key_str = str(key)
            has_ext = '.' in key_str
            ext = key_str.split('.')[-1] if has_ext else None
            
            if isinstance(value, dict):
                key_dir = os.path.join(base_dir, key_str)
                os.makedirs(key_dir, exist_ok=True)
                _save_info(value, key_dir, batch_idx)
            else:
                if isinstance(value, (list, tuple)) and batch_idx < len(value):
                    value = value[batch_idx]
                
                if has_ext and ext in ['wav', 'txt', 'png', 'json', 'npy']:
                    file_path = os.path.join(base_dir, key_str)
                    _save_value_by_ext(value, file_path, ext, batch_idx)
                else:
                    file_path = os.path.join(base_dir, key_str)
                    _save_value_by_type(value, file_path, batch_idx)
    
def _save_value_by_ext(value, file_path, ext, batch_idx=0):
    if isinstance(value, (list, tuple)) and batch_idx < len(value):
        value = value[batch_idx]
    
    if ext == 'wav':
        arr = _to_numpy(value)
        if arr is not None and arr.ndim <= 2 and arr.size > 0:
            if arr.ndim == 2:
                arr = arr.flatten()
            arr = arr.astype(np.float32)
            sf.write(file_path, arr, SAMPLE_RATE)
    
    elif ext == 'txt':
        text = str(value) if not isinstance(value, str) else value
        with open(file_path, 'w', encoding='utf-8') as f:
            f.write(text)
    
    elif ext == 'png':
        arr = _to_numpy(value)
        if arr is not None:
            if arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] in [1, 3, 4]):
                if arr.ndim == 3 and arr.shape[2] == 1:
                    arr = arr.squeeze(2)
                if arr.dtype != np.uint8:
                    arr_min, arr_max = arr.min(), arr.max()
                    if arr_max > arr_min:
                        arr = ((arr - arr_min) / (arr_max - arr_min) * 255).astype(np.uint8)
                    else:
                        arr = np.zeros_like(arr, dtype=np.uint8)
                img = Image.fromarray(arr)
                img.save(file_path)
    
    elif ext == 'json':
        try:
            with open(file_path, 'w', encoding='utf-8') as f:
                json.dump(value, f, indent=2, ensure_ascii=False, default=str)
        except:
            with open(file_path, 'w', encoding='utf-8') as f:
                f.write(str(value))
    
    elif ext == 'npy':
        arr = _to_numpy(value)
        if arr is not None:
            np.save(file_path, arr)

def _save_value_by_type(value, file_path, batch_idx=0):
    """根据值类型自动保存"""
    if isinstance(value, (list, tuple)) and batch_idx < len(value):
        value = value[batch_idx]
    
    if isinstance(value, (np.ndarray, torch.Tensor)):
        arr = _to_numpy(value)
        if arr is None:
            return
        
        if arr.ndim <= 2 and arr.size > 0:
            if arr.ndim == 2:
                arr = arr.flatten()
            arr = arr.astype(np.float32)
            sf.write(file_path + '.wav', arr, SAMPLE_RATE)
        
        elif arr.ndim == 2 or (arr.ndim == 3 and arr.shape[2] in [1, 3, 4]):
            if arr.ndim == 3 and arr.shape[2] == 1:
                arr = arr.squeeze(2)
            if arr.dtype != np.uint8:
                arr_min, arr_max = arr.min(), arr.max()
                if arr_max > arr_min:
                    arr = ((arr - arr_min) / (arr_max - arr_min) * 255).astype(np.uint8)
                else:
                    arr = np.zeros_like(arr, dtype=np.uint8)
            img = Image.fromarray(arr)
            img.save(file_path + '.png')
        
        else:
            np.save(file_path + '.npy', arr)
    
    elif isinstance(value, str):
        with open(file_path + '.txt', 'w', encoding='utf-8') as f:
            f.write(value)
    
    elif isinstance(value, (int, float, bool)):
        with open(file_path + '.txt', 'w', encoding='utf-8') as f:
            f.write(str(value))
    
    else:
        try:
            with open(file_path + '.json', 'w', encoding='utf-8') as f:
                json.dump(value, f, indent=2, ensure_ascii=False, default=str)
        except:
            with open(file_path + '.txt', 'w', encoding='utf-8') as f:
                f.write(str(value))

def _load_info(base_dir):
    """
    Loads information saved by `_save_info`, recursively restoring a dictionary from the directory structure.

    Rules:
    1. Traverse all files and subdirectories within the directory.
    2. Files: Load based on file extension.
    - .wav -> Load as NumPy array (audio)
    - .txt -> Load as text
    - .png -> Load as NumPy array (image)
    - .json -> Load as JSON
    - .npy -> Load as NumPy array
    3. Subdirectories: Recursively load as nested dictionaries.

    Args:
        base_dir: The base directory to load from.

    Returns:
        dict: The loaded information dictionary.
    """
    if not os.path.exists(base_dir):
        return None
    
    if not os.path.isdir(base_dir):
        return None
    
    result = {}
    
    for item_name in os.listdir(base_dir):
        item_path = os.path.join(base_dir, item_name)
        
        if os.path.isdir(item_path):
            result[item_name] = _load_info(item_path)
        else:
            if '.' in item_name:
                ext = item_name.split('.')[-1]
                key_name = item_name.rsplit('.', 1)[0]  
                
                if ext == 'wav':
                    try:
                        arr, sr = sf.read(item_path)
                        result[key_name] = arr.astype(np.float32)
                    except Exception as e:
                        print(f"Warning: Failed to load audio file {item_path}: {e}")
                        result[key_name] = None
                
                elif ext == 'txt':
                    try:
                        with open(item_path, 'r', encoding='utf-8') as f:
                            content = f.read()
                        try:
                            if content.lower() == 'true':
                                result[key_name] = True
                            elif content.lower() == 'false':
                                result[key_name] = False
                            elif '.' in content:
                                result[key_name] = float(content)
                            else:
                                result[key_name] = int(content)
                        except ValueError:
                            result[key_name] = content
                    except Exception as e:
                        print(f"Warning: Failed to load text file {item_path}: {e}")
                        result[key_name] = None
                
                elif ext == 'png':
                    try:
                        img = Image.open(item_path)
                        arr = np.array(img)
                        result[key_name] = arr
                    except Exception as e:
                        print(f"Warning: Failed to load image file {item_path}: {e}")
                        result[key_name] = None
                
                elif ext == 'json':
                    try:
                        with open(item_path, 'r', encoding='utf-8') as f:
                            result[key_name] = json.load(f)
                    except Exception as e:
                        print(f"Warning: Failed to load JSON file {item_path}: {e}")
                        result[key_name] = None
                
                elif ext == 'npy':
                    try:
                        result[key_name] = np.load(item_path)
                    except Exception as e:
                        print(f"Warning: Failed to load numpy file {item_path}: {e}")
                        result[key_name] = None
                else:
                    try:
                        with open(item_path, 'r', encoding='utf-8') as f:
                            result[key_name] = f.read()
                    except:
                        result[key_name] = None
            else:
                try:
                    with open(item_path, 'r', encoding='utf-8') as f:
                        result[item_name] = f.read()
                except:
                    result[item_name] = None
    
    return result if result else None

def _load_aux_buffer_list(load_dir, device=None):
    
    aux_buffer_dict = _load_info(load_dir)
    if aux_buffer_dict is None:
        return None
  
    def _convert_to_tensor(obj, device):
        if isinstance(obj, dict):
            return {k: _convert_to_tensor(v, device) for k, v in obj.items()}
        elif isinstance(obj, np.ndarray):
            if device is not None:
                return torch.from_numpy(obj).to(device)
            else:
                return obj
        else:
            return obj
    
    if device is not None:
        aux_buffer_dict = _convert_to_tensor(aux_buffer_dict, device)
    
    return aux_buffer_dict
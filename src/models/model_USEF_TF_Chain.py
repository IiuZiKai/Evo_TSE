import torch
import torch.nn as nn
import torch.nn.functional as F
import sys
import os
import numpy as np
import torchaudio
import importlib

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(current_dir)
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from models.evo_comp.aux_selector import get_aux_selector
from models.evo_comp.aux_builder import get_aux_builder
from models.evo_comp.classifier_api import get_classifier
from models.evo_comp.aux_replacer import get_aux_replacer
from utils.losses import batchMean_sisnrLoss
EPS = 1e-8

from wespeaker.models.speaker_model import get_speaker_model
from wespeaker.cli.speaker import Speaker
from funasr import AutoModel


def get_tar_model(class_path: str, **kwargs):
    """
    Dynamically import and instantiate a Tar_Model class.

    Args:
        class_path: Full path to the class (e.g., 'models.model_USEF_TFGridNet.Tar_Model')
        **kwargs: Arguments to pass to the class constructor

    Returns:
        An instance of the Tar_Model class
    """
    if '.' in class_path:
        module_name, cls_name = class_path.rsplit('.', 1)
    else:
        module_name = __name__
        cls_name = class_path
    module = importlib.import_module(module_name)
    cls = getattr(module, cls_name)
    return cls(**kwargs)


class SequentialTar_Model(nn.Module):
  
    
    def __init__(
        self,
        stft,
        istft,
        real_att,
        n_freqs,
        hidden_channels,
        n_head,
        emb_dim,
        emb_ks,
        emb_hs,
        num_layers=6,
        eps=1e-5,

        update_aux=True,
        pre_init_aux=False,
        input_sample_rate=8000,
        speaker_net_sr=16000,
        max_buffer_num=None,
        speaker_model_dir=None,
        emotion_model_dir="iic/emotion2vec_plus_large",
        emotion_hub="hf",
        silence_removal_enabled=True,
        silence_removal_frame_size=0.025,
        silence_removal_frame_shift=0.01,
        silence_removal_energy_th_ratio=0.1,
        silence_removal_min_non_silence_dur=0.05,
        collect_debug_info=True,

        # Dynamic Tar_Model class selection
        tar_model_cls="models.model_USEF_TFGridNet.Tar_Model",
        tar_model_cfg=None,

        classifier_cls="models.evo_comp.classifier_api.ThresholdClassifier",
        classifier_cfg=None,
        aux_selector_cls="models.evo_comp.aux_selector.TopKSelector",
        aux_selector_cfg=None,
        aux_builder_cls="models.evo_comp.aux_builder.DefaultAuxBuilder",
        aux_builder_cfg=None,
        aux_replacer_cls="models.evo_comp.aux_replacer.DefaultReplacer",
        aux_replacer_cfg=None,
    ):
        super(SequentialTar_Model, self).__init__()

        # Build tar_model_cfg if not provided
        if tar_model_cfg is None:
            tar_model_cfg = {}
        # Merge common parameters with tar_model_cfg, allowing tar_model_cfg to override
        tar_model_kwargs = {
            'stft': stft,
            'istft': istft,
            'real_att': real_att,
            'n_freqs': n_freqs,
            'hidden_channels': hidden_channels,
            'n_head': n_head,
            'emb_dim': emb_dim,
            'emb_ks': emb_ks,
            'emb_hs': emb_hs,
            'num_layers': num_layers,
            'eps': eps,
        }
        tar_model_kwargs.update(tar_model_cfg)

        # Dynamically instantiate Tar_Model
        self.tar_model = get_tar_model(tar_model_cls, **tar_model_kwargs)
        
        # speaker model
        self.speaker = self._create_speaker_from_dir(speaker_model_dir)
        # emotion model
        # available_models = "iic/emotion2vec_plus_large",
        self.emotion_model = AutoModel(
            model=emotion_model_dir,
            hub=emotion_hub,
            disable_update=True,
            # 关闭 emotion2vec 内部进度条，避免训练时反复输出 rtf_avg。
            disable_pbar=True,
        ) if emotion_model_dir else None
        

        self.cls_loss_fn = nn.CrossEntropyLoss()
        self.classify_threshold = 0.6

        self.classify_decision_threshold = -1
        self.classify_weights = {
            'sdr': 0.5,
            'spk': 0.3,
            'emo': 0.2,
        }
        self.buffer_select_weights = {
            'spk': 0.5,
            'emo': 0.5,
        }
        self.max_buffer_num = max_buffer_num

        
        self.classifier = get_classifier(classifier_cls, **(classifier_cfg or {}))
        
        # aux selector
        self.aux_selector = get_aux_selector(aux_selector_cls, **(aux_selector_cfg or {}))
        
        # aux builder
        self.aux_builder = get_aux_builder(aux_builder_cls, **(aux_builder_cfg or {}))
        
        # aux replacer
        replacer_cfg = aux_replacer_cfg or {}
        if 'buffer_select_weights' not in replacer_cfg:
            replacer_cfg['buffer_select_weights'] = self.buffer_select_weights
        self.aux_replacer = get_aux_replacer(aux_replacer_cls, **replacer_cfg)
        
        # aux list
        self.aux_buffer_list = {
                    'init_aux':
                    {
                        'wav':None,
                        'spk_emb':None,
                        'emo_emb':None,
                        'emotion':None,
                    },
                    'est_aux':
                        {
                            'init':
                               {
                                    'wav':None,
                                    'spk_emb':None,
                                    'emo_emb':None,
                                    'emotion':None,
                                },
                        }
                        
                    
                }
       
        
        # spk sim matrix
        self.spk_sim_matrix = {
            'init':None,
        }
        # emo sim matrix
        self.emo_sim_matrix = {
            'init':None,
        }


       
        self.stft = stft
        self.istft = istft
        self.n_freqs = n_freqs

        self.pre_init_aux = pre_init_aux
        self.update_aux = bool(update_aux)

        self.input_sample_rate = int(input_sample_rate)
        self.speaker_net_sr = speaker_net_sr
        self.silence_removal_enabled = silence_removal_enabled
        self.silence_removal_frame_size = silence_removal_frame_size
        self.silence_removal_frame_shift = silence_removal_frame_shift
        self.silence_removal_energy_th_ratio = silence_removal_energy_th_ratio
        self.silence_removal_min_non_silence_dur = silence_removal_min_non_silence_dur
        # 关闭后仅省略体积较大的中间波形/决策日志，不参与模型计算。
        self.collect_debug_info = bool(collect_debug_info)

        if speaker_model_dir is None:
            raise ValueError("speaker_model_dir must be specified. It should be a directory containing config.yaml and avg_model.pt")

        if self.speaker is None:
            raise RuntimeError("speaker must be created. Check speaker_model_dir.")
        
        self.speaker.set_vad(False)  
        self.speaker.set_resample_rate(self.speaker_net_sr)
      
       
    
    def _create_speaker_from_dir(self, speaker_model_dir):

        if not os.path.exists(speaker_model_dir):
            raise FileNotFoundError(f"Speaker model directory not found: {speaker_model_dir}")
        
        print(f"Loading speaker model from directory: {speaker_model_dir}")
        try:
            speaker = Speaker(speaker_model_dir)
          
            print(f"Successfully loaded speaker model from: {speaker_model_dir}")
            return speaker
        except Exception as e:
            raise RuntimeError(f"Failed to load speaker model from {speaker_model_dir}: {e}")
    
    
    
    def load_Tar_Model(self, ckpt_path):

        import os

        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"Checkpoint file not found: {ckpt_path}")
        
        print(f'Loading Tar_Model checkpoint from {ckpt_path}')
        try:
            checkpoint = torch.load(
                ckpt_path, map_location='cpu', weights_only=False
            )
        except TypeError:
            checkpoint = torch.load(ckpt_path, map_location='cpu')
    
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        elif 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint
     
        tar_model_state_dict = {}
        has_tar_model_prefix = False

        for key in state_dict.keys():
            clean_key = key.replace('module.', '') 
            if clean_key.startswith('tar_model.'):
                has_tar_model_prefix = True
                break

        for key, value in state_dict.items():
          
            new_key = key.replace('module.', '')
            
            if has_tar_model_prefix:
          
                if new_key.startswith('tar_model.'):
            
                    tar_model_key = new_key.replace('tar_model.', '', 1)
                    tar_model_state_dict[tar_model_key] = value
            else:
            
                if (not new_key.startswith('aux_update') and 
                    not new_key.startswith('stft') and 
                    not new_key.startswith('istft') and
                    new_key != 'n_freqs' and
                    new_key != 'aux_update_type'):
                    tar_model_state_dict[new_key] = value
        
     
        missing_keys, unexpected_keys = self.tar_model.load_state_dict(tar_model_state_dict, strict=False)
        
        if missing_keys:
            print(f'Warning: Missing keys when loading Tar_Model: {missing_keys}')
        if unexpected_keys:
            print(f'Warning: Unexpected keys when loading Tar_Model: {unexpected_keys}')
        
        print(f'Successfully loaded Tar_Model weights from {ckpt_path}')
    
    def _remove_silence(self, wav, sr=8000):
       
        if not self.silence_removal_enabled:
            return wav
        
      
        original_dim = wav.dim()
        if wav.dim() == 1:
            wav = wav.unsqueeze(0)  # (1, T)
        elif wav.dim() == 2:
            pass  # (B, T)
        else:
            return wav  
        
        wav = wav.clone()
        B, T = wav.shape
        

        processed_wavs = []
        for b in range(B):
            wav_b = wav[b]  # (T,)
            
          
            factor = wav_b.abs().max().clamp(min=1e-8)
            wav_norm = wav_b / factor
            
            frame_len = int(self.silence_removal_frame_size * sr)
            frame_hop = int(self.silence_removal_frame_shift * sr)
            num_frames = (len(wav_norm) - frame_len) // frame_hop + 1
            
            energies = []
            for i in range(num_frames):
                start = i * frame_hop
                end = min(start + frame_len, len(wav_norm))
                frame = wav_norm[start:end]
                energy = (frame ** 2).mean()
                energies.append(energy)
            
            if len(energies) == 0:
                processed_wavs.append(wav_b)
                continue
                
            energies = torch.tensor(energies, device=wav_b.device)
            

            threshold = energies.mean() * self.silence_removal_energy_th_ratio
            

            voiced_mask = energies > threshold
            

            keep_regions = []
            in_region = False
            start_frame = 0
            
            for i, v in enumerate(voiced_mask):
                if v and not in_region:
                 
                    start_frame = i
                    in_region = True
                elif not v and in_region:
          
                    end_frame = i
                    in_region = False
     
                    start_sample = start_frame * frame_hop

                    end_sample = end_frame * frame_hop + frame_len
                    keep_regions.append((start_sample, end_sample))
          
            if in_region:
                start_sample = start_frame * frame_hop
                end_sample = len(wav_norm)
                keep_regions.append((start_sample, end_sample))
            
   
            min_len = int(self.silence_removal_min_non_silence_dur * sr)
            keep_regions = [(s, e) for s, e in keep_regions if e - s > min_len]
            

            if len(keep_regions) == 0:
           
                wav_out = wav_b
            else:

                kept_segments = [wav_norm[s:e] for s, e in keep_regions]
                wav_out = torch.cat(kept_segments, dim=0)               
       
                wav_out = wav_out * factor

                if len(wav_out) < min_len:
                    wav_out = wav_b
            
            processed_wavs.append(wav_out)
        
        lengths = [len(w) for w in processed_wavs]
        max_len = max(lengths) if lengths else T
        
   
        if len(set(lengths)) == 1:
            result = torch.stack(processed_wavs, dim=0)  # (B, T')
        else:
            padded_wavs = []
            for w in processed_wavs:
                if len(w) < max_len:
                    pad_right = max_len - len(w)
                    w = torch.nn.functional.pad(w, [0, pad_right], mode='constant', value=0.0)
                padded_wavs.append(w)
            result = torch.stack(padded_wavs, dim=0)  # (B, max_T)

        if original_dim == 1:
            result = result.squeeze(0)  # (T',) 或 (max_T,)
        
        return result
    
    def set_sim_throld(self, sim_throld):
        if self.classifier is None or not hasattr(self.classifier, 'decision_threshold'):
            raise AttributeError("Configured classifier does not expose decision_threshold")
        self.classifier.decision_threshold = float(sim_throld)

    def _ensure_stft_safe_aux(self, aux, fallback=None):
        """Return an auxiliary waveform long enough for centered STFT."""
        stft = getattr(self.tar_model, "stft", self.stft)
        min_samples = int(getattr(stft, "n_fft", 128)) // 2 + 1
        if aux is not None and aux.shape[-1] >= min_samples:
            return aux

        aux_samples = None if aux is None else aux.shape[-1]
        # 辅助音频过短时优先退回原始有效 enrollment；只有没有
        # 可用回退音频时才补零，并在屏幕打印警告，便于追踪异常样本。
        if fallback is not None and fallback.shape[-1] >= min_samples:
            print(
                f"[Stage-II][WARNING] auxiliary waveform is too short "
                f"({aux_samples} < {min_samples}); falling back to enrollment "
                f"with {fallback.shape[-1]} samples.",
                flush=True,
            )
            return fallback
        if aux is None:
            print(
                "[Stage-II][WARNING] auxiliary waveform is missing and no valid "
                "enrollment fallback is available.",
                flush=True,
            )
            raise RuntimeError("Auxiliary waveform is missing")

        print(
            f"[Stage-II][WARNING] auxiliary waveform is too short "
            f"({aux_samples} < {min_samples}) and no valid enrollment fallback "
            f"is available; padding it to {min_samples} samples.",
            flush=True,
        )
        return F.pad(aux, (0, min_samples - aux.shape[-1]))

    def _ensure_embedding_models_device(self, device):
        """确保冻结的说话人/情感编码器与当前训练进程位于同一设备。"""
        device = torch.device(device)
        speaker_device = getattr(self.speaker, "device", torch.device("cpu"))
        if torch.device(speaker_device) != device:
            self.speaker.set_device(str(device))
        self.speaker.model.eval()
        self.speaker.model.requires_grad_(False)

        if self.emotion_model is not None:
            try:
                emotion_device = next(self.emotion_model.model.parameters()).device
            except (AttributeError, StopIteration):
                emotion_device = device
            if emotion_device != device:
                self.emotion_model.model.to(device)
            self.emotion_model.kwargs["device"] = str(device)

    def _compute_speaker_embeddings(self, audio, sample_rate=8000):
        """批量计算冻结的 WeSpeaker embedding，避免逐条执行 GPU 前向。"""
        try:
            if not isinstance(audio, torch.Tensor):
                audio = torch.as_tensor(audio, dtype=torch.float32)
            if audio.dim() == 1:
                audio = audio.unsqueeze(0)
            elif audio.dim() != 2:
                raise ValueError(f"Unexpected audio dimension: {audio.dim()}")

            output_device = audio.device
            self._ensure_embedding_models_device(output_device)

            # Kaldi fbank 前端主要在 CPU 上执行；先逐条提取特征，再合并成一个
            # batch 送入 GPU 上的 ECAPA，减少频繁的小批次 GPU 调用。
            pcm = audio.detach().to(device="cpu", dtype=torch.float32)
            if int(sample_rate) != int(self.speaker.resample_rate):
                pcm = torchaudio.functional.resample(
                    pcm, int(sample_rate), int(self.speaker.resample_rate)
                )
            features = [
                self.speaker.compute_features(
                    pcm[index:index + 1],
                    sample_rate=int(self.speaker.resample_rate),
                    cmn=True,
                )
                for index in range(pcm.shape[0])
            ]
            feature_batch = torch.cat(features, dim=0).to(output_device)
            with torch.inference_mode():
                embeddings = self.speaker.model(feature_batch)
                if isinstance(embeddings, tuple):
                    embeddings = embeddings[-1]
            return embeddings.detach().to(output_device)
        except Exception as exc:
            print(f"Warning: Failed to compute speaker embeddings: {exc}")
            import traceback
            traceback.print_exc()
            return None

    def _compute_speaker_embedding(self, audio, sample_rate=8000):
        embeddings = self._compute_speaker_embeddings(audio, sample_rate)
        if embeddings is None:
            return None
        return embeddings[0] if embeddings.shape[0] == 1 else embeddings

    @staticmethod
    def _emotion_label(record):
        scores = record.get("scores", None)
        labels = record.get("labels", None)
        if scores is None or labels is None or len(scores) != len(labels) or not scores:
            return None
        return labels[int(np.argmax(scores))]

    def _compute_emotion_embeddings(self, audio, sample_rate=8000):
        """直接从内存批量计算情感 embedding，不再写入临时 WAV 文件。"""
        if self.emotion_model is None or audio is None:
            return None, None
        try:
            if not isinstance(audio, torch.Tensor):
                audio = torch.as_tensor(audio, dtype=torch.float32)
            if audio.dim() == 1:
                audio = audio.unsqueeze(0)
            elif audio.dim() != 2:
                raise ValueError(f"Unexpected audio dimension: {audio.dim()}")

            output_device = audio.device
            self._ensure_embedding_models_device(output_device)
            arrays = [
                row.contiguous().numpy()
                for row in audio.detach().to(device="cpu", dtype=torch.float32)
            ]
            model_input = arrays[0] if len(arrays) == 1 else arrays
            records = self.emotion_model.generate(
                model_input,
                fs=int(sample_rate),
                batch_size=len(arrays),
                output_dir=None,
                granularity="utterance",
                extract_embedding=True,
            )
            if isinstance(records, dict):
                records = [records]
            if not isinstance(records, (list, tuple)) or len(records) != len(arrays):
                raise RuntimeError(
                    f"emotion2vec returned {type(records).__name__} with "
                    f"{len(records) if hasattr(records, '__len__') else 'unknown'} "
                    f"records for batch size {len(arrays)}"
                )

            embeddings = []
            labels = []
            for record in records:
                feats = record.get("feats", None)
                if feats is None:
                    raise RuntimeError("emotion2vec result has no feats")
                embeddings.append(torch.as_tensor(np.asarray(feats), dtype=torch.float32))
                labels.append(self._emotion_label(record))
            return torch.stack(embeddings, dim=0).to(output_device), labels
        except Exception as exc:
            print(f"Warning: Failed to compute emotion embeddings: {exc}")
            import traceback
            traceback.print_exc()
            return None, None

    def _compute_emotion_embedding(self, audio, sample_rate=8000, tag="emo"):
        embeddings, labels = self._compute_emotion_embeddings(audio, sample_rate)
        if embeddings is None:
            return None, None
        return embeddings[0] if embeddings.shape[0] == 1 else embeddings, labels[0]

    def _cosine_sim(self, a, b):
        if a is None or b is None:
            return None
        if isinstance(a, torch.Tensor) and a.dim() == 1:
            a = a.unsqueeze(0)
        if isinstance(b, torch.Tensor) and b.dim() == 1:
            b = b.unsqueeze(0)
        if a.shape[0] == 1 and b.shape[0] > 1:
            a = a.repeat(b.shape[0], 1)
        elif b.shape[0] == 1 and a.shape[0] > 1:
            b = b.repeat(a.shape[0], 1)
        return F.cosine_similarity(a, b, dim=-1)

    def _get_aux_wav(self, key, device):
        if key == 'init':
            wav = self.aux_buffer_list.get('init_aux', {}).get('wav', None)
        else:
            wav = self.aux_buffer_list.get('est_aux', {}).get(key, {}).get('wav', None)
        if wav is None:
            return None
        if not isinstance(wav, torch.Tensor):
            wav = torch.tensor(wav)
        return wav.to(device)

    def _mix_aux_sim_vectors(self, mix_spk_emb, mix_emo_emb):
        emo_sim_vec = {}
        spk_sim_vec = {}
        # init
        init_spk = self.aux_buffer_list.get('init_aux', {}).get('spk_emb', None)
        init_emo = self.aux_buffer_list.get('init_aux', {}).get('emo_emb', None)
        if isinstance(init_spk, torch.Tensor) and isinstance(mix_spk_emb, torch.Tensor):
            init_spk = init_spk.to(mix_spk_emb.device)
        if isinstance(init_emo, torch.Tensor) and isinstance(mix_emo_emb, torch.Tensor):
            init_emo = init_emo.to(mix_emo_emb.device)
        if init_spk is not None and mix_spk_emb is not None:
            val = self._cosine_sim(mix_spk_emb, init_spk)
            if val is not None:
                spk_sim_vec['init'] = float(val.mean().item())
        if init_emo is not None and mix_emo_emb is not None:
            val = self._cosine_sim(mix_emo_emb, init_emo)
            if val is not None:
                emo_sim_vec['init'] = float(val.mean().item())
        # est_aux
        for k, entry in self.aux_buffer_list.get('est_aux', {}).items():
            if k == 'init':
                continue
            spk = entry.get('spk_emb', None)
            emo = entry.get('emo_emb', None)
            if isinstance(spk, torch.Tensor) and isinstance(mix_spk_emb, torch.Tensor):
                spk = spk.to(mix_spk_emb.device)
            if isinstance(emo, torch.Tensor) and isinstance(mix_emo_emb, torch.Tensor):
                emo = emo.to(mix_emo_emb.device)
            if spk is not None and mix_spk_emb is not None:
                val = self._cosine_sim(mix_spk_emb, spk)
                if val is not None:
                    spk_sim_vec[k] = float(val.mean().item())
            if emo is not None and mix_emo_emb is not None:
                val = self._cosine_sim(mix_emo_emb, emo)
                if val is not None:
                    emo_sim_vec[k] = float(val.mean().item())
        return emo_sim_vec, spk_sim_vec


    
    def declip(self,audio,clipping_threshold=0.99):
       
        if torch.any(torch.abs(audio) > clipping_threshold):
            maxamplevel = torch.max(torch.abs(audio)) / (clipping_threshold-EPS)
            audio = audio / maxamplevel
        return audio
          
    
    def forward(self, input, aux, label=None):
        """
        Args:
            input: 
                - If using tr_dataset or te_dataset: (B, N, T) - Tensor of N mixed audios.
                - If using tt_dataset: list of tensors - Each element is (B, T_i), lengths may vary.
            aux: (B, T) - Initial aux features (registration audio).
            label: (B, N, T) or list of tensors - Optional ground truth labels, stored in info if provided.
        Returns:
            dict: Dictionary containing the following keys:
                - 'est_list': (B, N, T) or list of tensors - N extracted target speeches.
                - 'aux_list': (B, N, T) or list of tensors - current_aux updated after each iteration.
                - 'update_info': list 
                - 'info': dict - Contains detailed intermediate result information.
        """
        
        info = {

        }
        if isinstance(input, (list, tuple)):
            is_list_input = True
            N = len(input)
            B = input[0].shape[0] if len(input) > 0 else 1
        else:
            is_list_input = False
            B, N, T = input.shape
        if B != 1:
            raise ValueError(
                "SequentialTar_Model maintains one memory bank and therefore requires batch size 1"
            )
        
        est_list = []
        aux_list = []
        
       
        if self.pre_init_aux:
            with torch.no_grad():
                if self.collect_debug_info:
                    info['init_aux_bef_tar.wav'] = aux.detach().cpu()
                original_aux = aux
                aux = self._remove_silence(aux, sr=self.input_sample_rate)
                aux = self._ensure_stft_safe_aux(aux, fallback=original_aux)
                current_aux = self.tar_model(aux, aux)  # (B, T)
                current_aux = self.declip(current_aux)
                if self.collect_debug_info:
                    info['init_aux_after_tar.wav'] = current_aux.detach().cpu()
        else:
            current_aux = aux  # (B, T)
        
        self.aux_buffer_list['est_aux'] = {
            'init': {
                'wav': None,
                'spk_emb': None,
                'emo_emb': None,
                'emotion': None,
            }
        }
        cls_losses = []

        init_spk_emb = self._compute_speaker_embedding(current_aux, sample_rate=self.input_sample_rate)
        init_emo_emb, init_emo_label = self._compute_emotion_embedding(current_aux, sample_rate=self.input_sample_rate, tag="init")
        if init_spk_emb is None:
            raise RuntimeError("Failed to compute the initial enrollment speaker embedding")
        if init_emo_emb is None:
            raise RuntimeError("Failed to compute the initial enrollment emotion embedding")
        # 记忆库只在当前序列内使用，因此保留在 GPU；避免每一步都进行
        # GPU -> CPU -> GPU 的往返拷贝，不改变 buffer 的选择和更新规则。
        self.aux_buffer_list['init_aux']['wav'] = current_aux.detach()
        self.aux_buffer_list['init_aux']['spk_emb'] = init_spk_emb.detach()
        self.aux_buffer_list['init_aux']['emo_emb'] = init_emo_emb.detach()
        self.aux_buffer_list['init_aux']['emotion'] = init_emo_label

        self.aux_buffer_list['est_aux']['init'] = self.aux_buffer_list['init_aux']
        if self.collect_debug_info:
            info['init_aux.wav'] = current_aux.detach().cpu()
            info['init_aux_emotion.txt'] = init_emo_label

        # 整组 mixture 在进入循环前已经确定，可提前批量计算冻结 embedding。
        # 循环中仍按原顺序取用，不改变 auxiliary 选择和分类器决策。
        mix_spk_embeddings = None
        mix_emo_embeddings = None
        mix_emo_labels = None
        if not is_list_input:
            mix_batch = input[0]
            mix_spk_embeddings = self._compute_speaker_embeddings(
                mix_batch, sample_rate=self.input_sample_rate
            )
            mix_emo_embeddings, mix_emo_labels = self._compute_emotion_embeddings(
                mix_batch, sample_rate=self.input_sample_rate
            )
            if mix_spk_embeddings is None or mix_emo_embeddings is None:
                raise RuntimeError("Failed to precompute mixture embeddings")

        for n in range(N):
            # mix: (B, T) 
            if is_list_input:
                
                current_mix = input[n]  
            else:
  
                current_mix = input[:, n, :]  
            
            
            if is_list_input:
                mix_spk_emb = self._compute_speaker_embedding(current_mix, sample_rate=self.input_sample_rate)
                mix_emo_emb, mix_emo_label = self._compute_emotion_embedding(current_mix, sample_rate=self.input_sample_rate, tag=f"mix_{n}")
            else:
                mix_spk_emb = mix_spk_embeddings[n]
                mix_emo_emb = mix_emo_embeddings[n]
                mix_emo_label = mix_emo_labels[n]
            if mix_spk_emb is None or mix_emo_emb is None:
                raise RuntimeError(f"Failed to compute mixture embeddings at sequence step {n}")

            # import pdb;pdb.set_trace()
            emo_sim_vec, spk_sim_vec = self._mix_aux_sim_vectors(mix_spk_emb, mix_emo_emb)

            selected_keys = self.aux_selector({
                'aux_keys': list(set(list(emo_sim_vec.keys()) + list(spk_sim_vec.keys()))),
                'emo_sim_vec': emo_sim_vec,
                'spk_sim_vec': spk_sim_vec,
            })
            if self.collect_debug_info:
                info.setdefault(f'N{n}', {})
                info[f'N{n}']['selected_aux_keys.txt'] = selected_keys
                info[f'N{n}']['mix_emo_sim_vec.txt'] = emo_sim_vec
                info[f'N{n}']['mix_spk_sim_vec.txt'] = spk_sim_vec

            current_aux_for_mix = self.aux_builder({
                'aux_list': self.aux_buffer_list,
                'keys': selected_keys,
                'fallback_aux': current_aux,
                'device': current_mix.device,
            })

            current_aux_for_mix = self._ensure_stft_safe_aux(
                current_aux_for_mix, fallback=current_aux
            )
            est = self.tar_model(current_mix, current_aux_for_mix)  # (B, T)
            aux_list.append(current_aux_for_mix)
            est = self.declip(est)

            est_list.append(est)
            est_full = est
  
            est = self._remove_silence(est, sr=self.input_sample_rate)
            
            if self.collect_debug_info:
                info[f'N{n}'] = info.get(f'N{n}', {})
                info[f'N{n}']['aux.wav'] = current_aux_for_mix.detach().cpu()
                info[f'N{n}']['init_aux.wav'] = current_aux.detach().cpu()
                info[f'N{n}']['mix.wav'] = current_mix.detach().cpu()
                info[f'N{n}']['est.wav'] = est.detach().cpu()
            
            est_key = f"est_{n:04d}"
            est_spk_emb = self._compute_speaker_embedding(est, sample_rate=self.input_sample_rate)
            est_emo_emb, est_emo_label = self._compute_emotion_embedding(est, sample_rate=self.input_sample_rate, tag=est_key)
            if est_spk_emb is None or est_emo_emb is None:
                raise RuntimeError(f"Failed to compute estimate embeddings at sequence step {n}")
            if self.collect_debug_info:
                info[f'N{n}']['mix.emotion'] = mix_emo_label
                info[f'N{n}']['est.emotion'] = est_emo_label

            spk_sim_init_est = self._cosine_sim(est_spk_emb, init_spk_emb)
            emo_sim_init_est = self._cosine_sim(est_emo_emb, init_emo_emb) 
            spk_sim_mix_init = self._cosine_sim(mix_spk_emb, init_spk_emb)
            emo_sim_mix_init = self._cosine_sim(mix_emo_emb, init_emo_emb) 
            spk_sim_mix_est = self._cosine_sim(mix_spk_emb, est_spk_emb)
            emo_sim_mix_est = self._cosine_sim(mix_emo_emb, est_emo_emb)

            sim_feats_tensor = torch.stack([
                spk_sim_init_est,
                emo_sim_init_est,
                spk_sim_mix_init,
                emo_sim_mix_init,
                spk_sim_mix_est,
                emo_sim_mix_est,
            ], dim=-1)

            cls_output = {}
            if self.classifier is not None:
                cls_output = self.classifier({
                    'aux_list': self.aux_buffer_list,
                    'init_spk': init_spk_emb,
                    'init_emo': init_emo_emb,
                    'mix_spk': mix_spk_emb,
                    'mix_emo': mix_emo_emb,
                    'est_spk': est_spk_emb,
                    'est_emo': est_emo_emb,
                    'sim_feats': sim_feats_tensor,
                    # 'decision_threshold': self.classify_decision_threshold,
                })
            decision = cls_output.get('decision', torch.tensor([True], device=est.device))
            should_update = bool((decision.float().mean() >= 0.5).item())
            cls_loss = None
          
            if self.collect_debug_info:
                info[f'N{n}']['pred_positive.txt'] = should_update
                info[f'N{n}']['spk_sim_init_est.txt'] = float(spk_sim_init_est.mean().item()) if spk_sim_init_est is not None else None
                info[f'N{n}']['emo_sim_init_est.txt'] = float(emo_sim_init_est.mean().item()) if emo_sim_init_est is not None else None
                if cls_loss is not None:
                    info[f'N{n}']['cls_loss.txt'] = float(cls_loss.item())
                info[f'N{n}']['should_update.txt'] = should_update

            accepted_to_buffer = False
            if should_update and self.update_aux:
                replacer_output = self.aux_replacer({
                    'aux_buffer_list': self.aux_buffer_list,
                    'max_buffer_num': self.max_buffer_num,
                    'est_key': est_key,
                    'est_spk_emb': est_spk_emb,
                    'est_emo_emb': est_emo_emb,
                    'est_wav': est,
                    'est_emotion': est_emo_label,
                    'spk_sim_matrix': self.spk_sim_matrix,
                    'emo_sim_matrix': self.emo_sim_matrix,
                    'buffer_select_weights': self.buffer_select_weights,
                    'device': est.device,
                })
                
                accepted_to_buffer = replacer_output['accepted_to_buffer']
                buffer_action = replacer_output['buffer_action']
                candidate_key = replacer_output.get('candidate_key')
                candidate_score = replacer_output.get('candidate_score')
                new_score = replacer_output.get('new_score')
                
                if self.collect_debug_info:
                    if candidate_key is not None:
                        info[f'N{n}']['buffer_candidate.txt'] = candidate_key
                    if candidate_score is not None:
                        info[f'N{n}']['buffer_candidate_score.txt'] = float(candidate_score)
                    if new_score is not None:
                        info[f'N{n}']['new_score.txt'] = float(new_score)
                    info[f'N{n}']['buffer_action.txt'] = buffer_action
                
                if not accepted_to_buffer:
                    should_update = False

            
                
        if self.collect_debug_info:
            info['aux_buffer_list'] = self.aux_buffer_list
        
      

        if is_list_input:
           
            pass
        else:   
            est_list = torch.stack(est_list, dim=1)

        result = {
            'est_list': est_list,
            'aux_list': aux_list,
            'info': info,
        }
        
        if label is not None:
            # 混合精度下 SI-SNR 的均值、投影和对数运算容易失稳，只将 loss
            # 计算提升到 FP32；模型主体前向仍保持配置指定的 FP16/BF16。
            sisdrloss = batchMean_sisnrLoss(est_list.float(), label.float())
            if len(cls_losses) > 0:
                ce_loss = torch.stack(cls_losses).mean()
                total_loss = sisdrloss + ce_loss
                loss_dict = {
                    'total_loss': total_loss,
                    'cls_loss': ce_loss,
                    'sisdr_loss': sisdrloss,
                }
            else:
                loss_dict = {
                    'total_loss': sisdrloss,
                    'sisdr_loss': sisdrloss,
                }
            result['loss_dict'] = loss_dict

        return result

import importlib
import torch
import torch.nn as nn
import random


class DefaultAuxBuilder(nn.Module):
    """
    Default Strategy:
    Given a list of keys, retrieve the corresponding WAV files, randomly crop a segment 
    of `clip_ratio` proportion from each, and concatenate them temporally.
    If no valid WAV files are available, return `fallback_aux`.
    The interface uniformly uses a dictionary for arguments to facilitate extending 
    different strategies.
    """

    def __init__(self, clip_ratio=0.3):
        super().__init__()
        self.clip_ratio = clip_ratio

    def forward(self, inputs: dict):
        aux_list = inputs.get('aux_list')
        keys = inputs.get('keys', [])
        fallback_aux = inputs.get('fallback_aux')
        device = inputs.get('device')

        if aux_list is None or len(keys) == 0:
            return fallback_aux

        wavs = []
        for k in keys:
            if k == 'init':
                wav = aux_list.get('init_aux', {}).get('wav', None)
            else:
                wav = aux_list.get('est_aux', {}).get(k, {}).get('wav', None)
            if wav is None:
                continue
            if not isinstance(wav, torch.Tensor):
                wav = torch.tensor(wav)
            wavs.append(wav.to(device))

        if len(wavs) == 0:
            return fallback_aux

        # (B, T)
        proc_wavs = []
        for w in wavs:
            if w.dim() == 1:
                w = w.unsqueeze(0)
            proc_wavs.append(w)

        clipped_segments = []
        for w in proc_wavs:
            T = w.shape[-1]
            clip_len = max(1, int(T * self.clip_ratio))
            if clip_len >= T:
                seg = w
            else:
                start = random.randint(0, T - clip_len)
                end = start + clip_len
                seg = w[..., start:end]
            clipped_segments.append(seg)

        aux_new = torch.cat(clipped_segments, dim=-1)
        return aux_new


class SampleSegmentAuxBuilder(nn.Module):
    """
    采样片段策略：
    从aux_list中读取若干条aux音频，按照segment_len切分为若干片段，
    得到片段list，从这个片段list中随机选取clip_ratio比例的片段，拼接返回。
    接口统一使用dict传参，便于扩展不同策略
    """

    def __init__(self, clip_ratio=0.3, segment_len=500, min_segment_len=65):
        super().__init__()
        self.clip_ratio = clip_ratio
        self.segment_len = segment_len
        self.min_segment_len = min_segment_len

    def forward(self, inputs: dict):
        aux_list = inputs.get('aux_list')
        keys = inputs.get('keys', [])
        fallback_aux = inputs.get('fallback_aux')
        device = inputs.get('device')

        if aux_list is None or len(keys) == 0:
            return fallback_aux

        wavs = []
        for k in keys:
            if k == 'init':
                wav = aux_list.get('init_aux', {}).get('wav', None)
            else:
                wav = aux_list.get('est_aux', {}).get(k, {}).get('wav', None)
            if wav is None:
                continue
            if not isinstance(wav, torch.Tensor):
                wav = torch.tensor(wav)
            wavs.append(wav.to(device))

        if len(wavs) == 0:
            return fallback_aux

        proc_wavs = []
        for w in wavs:
            if w.dim() == 1:
                w = w.unsqueeze(0)
            proc_wavs.append(w)

        all_segments = []
        for w in proc_wavs:
            T = w.shape[-1]
            if T < self.segment_len:
                if T >= self.min_segment_len:
                    all_segments.append(w)
            else:
                num_segments = T // self.segment_len
                first_segment_index = len(all_segments)
                for i in range(num_segments):
                    start = i * self.segment_len
                    end = start + self.segment_len
                    seg = w[..., start:end]
                    all_segments.append(seg)
                if T % self.segment_len > 0:
                    start = num_segments * self.segment_len
                    seg = w[..., start:]
                    if seg.shape[-1] >= self.min_segment_len:
                        all_segments.append(seg)
                    elif num_segments > 0:
                        # 过短尾段无法满足下游 STFT 的反射填充要求，
                        # 因此并入前一完整片段，既保留样本又避免随机抽中非法短音频。
                        last = first_segment_index + num_segments - 1
                        all_segments[last] = torch.cat(
                            [all_segments[last], seg], dim=-1
                        )

        if len(all_segments) == 0:
            return fallback_aux

        num_select = max(1, int(len(all_segments) * self.clip_ratio))
        selected_indices = random.sample(range(len(all_segments)), num_select)
        selected_segments = [all_segments[i] for i in sorted(selected_indices)]

        aux_new = torch.cat(selected_segments, dim=-1)
        return aux_new


def get_aux_builder(class_path: str, **kwargs):
   
    if '.' in class_path:
        module_name, cls_name = class_path.rsplit('.', 1)
    else:
        module_name = __name__
        cls_name = class_path
    module = importlib.import_module(module_name)
    cls = getattr(module, cls_name)
    return cls(**kwargs)


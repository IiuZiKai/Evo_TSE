import importlib
import torch
import torch.nn as nn
import torch.nn.functional as F
from .simple_binary_classifier import SimpleBinaryClassifier



class ThresholdClassifier(nn.Module):
    """
    Simple Threshold Strategy: Discriminates using only the maximum cosine 
    similarity between `est_spk_emb` and all `spk_emb`s in `aux_list`.
    """
    def __init__(self, decision_threshold=0.7):
        super().__init__()
        self.decision_threshold = decision_threshold

    def forward(self, inputs: dict):
        aux_list = inputs.get('aux_list')
        est_spk_emb = inputs.get('est_spk')
        th = inputs.get('decision_threshold', self.decision_threshold)
        if est_spk_emb is None or aux_list is None:
            return {
                'decision': torch.tensor([False], device=est_spk_emb.device if isinstance(est_spk_emb, torch.Tensor) else None),
                'max_sim': None,
            }

        ref_embs = []
        init_spk = aux_list.get('init_aux', {}).get('spk_emb', None)
        if init_spk is not None:
            ref_embs.append(init_spk)
        for k, v in aux_list.get('est_aux', {}).items():
            if k == 'init':
                continue
            emb = v.get('spk_emb', None)
            if emb is not None:
                ref_embs.append(emb)

        if len(ref_embs) == 0:
            return {
                'decision': torch.tensor([False], device=est_spk_emb.device),
                'max_sim': None,
            }

        refs = []
        for emb in ref_embs:
            if not isinstance(emb, torch.Tensor):
                emb = torch.tensor(emb)
            if emb.dim() == 1:
                emb = emb.unsqueeze(0)
            refs.append(emb.to(est_spk_emb.device))
        ref_all = torch.cat(refs, dim=0)  # (K, D) 或 (K, B, D)

        if est_spk_emb.dim() == 1:
            est_spk = est_spk_emb.unsqueeze(0)
        else:
            est_spk = est_spk_emb

        if ref_all.dim() == 2 and est_spk.dim() == 2:
            est_exp = est_spk.unsqueeze(0).expand(ref_all.shape[0], -1, -1)
            ref_exp = ref_all.unsqueeze(1)
            cos = F.cosine_similarity(ref_exp, est_exp, dim=-1)  # (K, B)
            max_sim = cos.max()
        else:
            max_sim = F.cosine_similarity(ref_all, est_spk, dim=-1).max()

        decision = max_sim >= th
        if decision.dim() == 0:
            decision = decision.unsqueeze(0)
        return {
            'decision': decision,
            'max_sim': max_sim,
        }


def get_classifier(class_path: str, **kwargs):

    if '.' in class_path:
        module_name, cls_name = class_path.rsplit('.', 1)
    else:
        module_name = __name__
        cls_name = class_path
    module = importlib.import_module(module_name)
    cls = getattr(module, cls_name)
    return cls(**kwargs)


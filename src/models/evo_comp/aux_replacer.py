
import importlib
import random
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F


class DefaultReplacer(nn.Module):
    """
    Default Replacement Strategy:
    1. If the buffer is not full, directly accept the new sample.
    2. If the buffer is full:
    If `replace_high_sim=True` (default):
        * Calculate the average weighted score of all existing samples (excluding 'init').
        * Select the sample with the highest score as the candidate.
        * If the new sample's score < candidate's score, replace the candidate; otherwise, discard the new sample.
    The interface uniformly uses a dictionary for arguments to facilitate extending different strategies.
    """

    def __init__(self, buffer_select_weights=None, replace_high_sim=True):
        super().__init__()
        self.buffer_select_weights = buffer_select_weights or {'spk': 0.5, 'emo': 0.5}
        self.replace_high_sim = replace_high_sim

    def _weighted_score(self, spk_mean, emo_mean, weights):

        score = 0.0
        if spk_mean is not None:
            score += weights.get('spk', 0.0) * spk_mean
        if emo_mean is not None:
            score += weights.get('emo', 0.0) * emo_mean
        return score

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

    def _get_aux_emb(self, aux_buffer_list, key, field):

        if key == 'init':
            entry = aux_buffer_list.get('init_aux', None)
        else:
            entry = aux_buffer_list.get('est_aux', {}).get(key, None)
        if entry is None:
            return None
        emb = entry.get(field, None)
        if emb is None:
            return None
        if isinstance(emb, torch.Tensor):
            return emb
        return torch.as_tensor(emb)

    def _compute_candidate_scores(self, existing_keys, spk_sim_matrix, emo_sim_matrix, buffer_select_weights):

        scores = {}
        for key in existing_keys:
            spk_vals = []
            emo_vals = []
            for other in ['init'] + existing_keys:
                if other == key:
                    continue
                spk_val = None
                emo_val = None
                if spk_sim_matrix.get(key) and other in spk_sim_matrix[key]:
                    spk_val = spk_sim_matrix[key][other]
                if emo_sim_matrix.get(key) and other in emo_sim_matrix[key]:
                    emo_val = emo_sim_matrix[key][other]
                if spk_val is not None:
                    spk_vals.append(spk_val)
                if emo_val is not None:
                    emo_vals.append(emo_val)
            spk_mean = float(np.mean(spk_vals)) if len(spk_vals) > 0 else None
            emo_mean = float(np.mean(emo_vals)) if len(emo_vals) > 0 else None
            scores[key] = self._weighted_score(spk_mean, emo_mean, buffer_select_weights)
        return scores

    def _pairwise_sim_and_score(self, est_spk_emb, est_emo_emb, other_keys, aux_buffer_list, device, buffer_select_weights):

        spk_vals = []
        emo_vals = []
        sim_dict_spk = {}
        sim_dict_emo = {}
        for other in other_keys:
            other_spk = self._get_aux_emb(aux_buffer_list, other, 'spk_emb')
            other_emo = self._get_aux_emb(aux_buffer_list, other, 'emo_emb')
            spk_sim = None
            emo_sim = None
            if est_spk_emb is not None and other_spk is not None:
                spk_sim = self._cosine_sim(est_spk_emb, other_spk.to(device))
                if spk_sim is not None:
                    spk_sim_val = float(spk_sim.mean().item())
                    spk_vals.append(spk_sim_val)
                    sim_dict_spk[other] = spk_sim_val
            if est_emo_emb is not None and other_emo is not None:
                emo_sim = self._cosine_sim(est_emo_emb, other_emo.to(device))
                if emo_sim is not None:
                    emo_sim_val = float(emo_sim.mean().item())
                    emo_vals.append(emo_sim_val)
                    sim_dict_emo[other] = emo_sim_val
        spk_mean = float(np.mean(spk_vals)) if len(spk_vals) > 0 else None
        emo_mean = float(np.mean(emo_vals)) if len(emo_vals) > 0 else None
        score = self._weighted_score(spk_mean, emo_mean, buffer_select_weights)
        return score, sim_dict_spk, sim_dict_emo

    def _remove_from_sim_matrices(self, key, spk_sim_matrix, emo_sim_matrix):

        if key in spk_sim_matrix:
            spk_sim_matrix.pop(key, None)
        if key in emo_sim_matrix:
            emo_sim_matrix.pop(key, None)
        for m in [spk_sim_matrix, emo_sim_matrix]:
            for k in list(m.keys()):
                if isinstance(m[k], dict) and key in m[k]:
                    m[k].pop(key, None)

    def _update_sim_matrix(self, matrix, key_a, key_b, value):

        if matrix.get(key_a) is None or not isinstance(matrix.get(key_a), dict):
            matrix[key_a] = {}
        if matrix.get(key_b) is None or not isinstance(matrix.get(key_b), dict):
            matrix[key_b] = {}
        matrix[key_a][key_b] = value
        matrix[key_b][key_a] = value

    def forward(self, inputs: dict):
        """
        Execute buffer replacement logic.

        Args:
            inputs: dict containing the following keys:
                - aux_buffer_list: The current aux buffer list.
                - max_buffer_num: Maximum buffer capacity (None indicates no limit).
                - est_key: The key of the new sample (e.g., 'est_0001').
                - est_spk_emb: The speaker embedding of the new sample.
                - est_emo_emb: The emotion embedding of the new sample.
                - est_wav: The audio of the new sample (for storage).
                - est_emotion: The emotion label of the new sample.
                - spk_sim_matrix: Speaker similarity matrix (will be modified).
                - emo_sim_matrix: Emotion similarity matrix (will be modified).
                - buffer_select_weights: Selection weights (optional, defaults to self.buffer_select_weights).
                - device: The device (e.g., CPU/GPU).

        Returns:
            dict containing the following keys:
                - accepted_to_buffer: bool, whether the new sample is accepted.
                - buffer_action: str, 'add'/'replace'/'discard_new'.
                - candidate_key: str, the key of the replaced candidate (if any).
                - candidate_score: float, the candidate's score (if any).
                - new_score: float, the new sample's score.
                - new_spk_sim_dict: dict, speaker similarity between the new sample and all other samples.
                - new_emo_sim_dict: dict, emotion similarity between the new sample and all other samples.
        """
        aux_buffer_list = inputs.get('aux_buffer_list')
        max_buffer_num = inputs.get('max_buffer_num')
        est_key = inputs.get('est_key')
        est_spk_emb = inputs.get('est_spk_emb')
        est_emo_emb = inputs.get('est_emo_emb')
        est_wav = inputs.get('est_wav')
        est_emotion = inputs.get('est_emotion')
        spk_sim_matrix = inputs.get('spk_sim_matrix')
        emo_sim_matrix = inputs.get('emo_sim_matrix')
        device = inputs.get('device')
        buffer_select_weights = inputs.get('buffer_select_weights', self.buffer_select_weights)

        if aux_buffer_list is None or est_key is None:
            return {
                'accepted_to_buffer': False,
                'buffer_action': 'discard_new',
                'candidate_key': None,
                'candidate_score': None,
                'new_score': None,
                'new_spk_sim_dict': {},
                'new_emo_sim_dict': {},
            }

        existing_keys = [k for k in aux_buffer_list['est_aux'].keys() if k != 'init']
        buffer_full = max_buffer_num is not None and len(existing_keys) >= max_buffer_num

        compare_keys = ['init'] + existing_keys
        new_score, new_spk_sim_dict, new_emo_sim_dict = self._pairwise_sim_and_score(
            est_spk_emb, est_emo_emb, compare_keys, aux_buffer_list, device, buffer_select_weights
        )

        accepted_to_buffer = False
        candidate_key = None
        candidate_score = None
        buffer_action = 'add'

        if buffer_full and len(existing_keys) > 0:
            candidate_scores = self._compute_candidate_scores(
                existing_keys, spk_sim_matrix, emo_sim_matrix, buffer_select_weights
            )
            
  
            if self.replace_high_sim:
                candidate_key = max(candidate_scores, key=candidate_scores.get)
                candidate_score = candidate_scores[candidate_key]
                should_replace = new_score < candidate_score
            else:
                candidate_key = min(candidate_scores, key=candidate_scores.get)
                candidate_score = candidate_scores[candidate_key]
                should_replace = new_score > candidate_score

            if should_replace:
                self._remove_from_sim_matrices(candidate_key, spk_sim_matrix, emo_sim_matrix)
                aux_buffer_list['est_aux'].pop(candidate_key, None)
                existing_keys = [k for k in existing_keys if k != candidate_key]
                new_spk_sim_dict.pop(candidate_key, None)
                new_emo_sim_dict.pop(candidate_key, None)
                buffer_action = 'replace'
                accepted_to_buffer = True
            else:
                buffer_action = 'discard_new'
                accepted_to_buffer = False
        else:
            accepted_to_buffer = True
            buffer_action = 'add'

        if accepted_to_buffer:
            # The bank is reset for every sequence. Keep frozen tensors on the
            # active device so the next step does not copy CPU -> GPU again.
            aux_buffer_list['est_aux'][est_key] = {
                'wav': est_wav.detach().to(device) if isinstance(est_wav, torch.Tensor) else est_wav,
                'spk_emb': est_spk_emb.detach().to(device) if isinstance(est_spk_emb, torch.Tensor) else est_spk_emb,
                'emo_emb': est_emo_emb.detach().to(device) if isinstance(est_emo_emb, torch.Tensor) else est_emo_emb,
                'emotion': est_emotion,
            }
            for other_key, sim_val in new_spk_sim_dict.items():
                self._update_sim_matrix(spk_sim_matrix, est_key, other_key, sim_val)
            for other_key, sim_val in new_emo_sim_dict.items():
                self._update_sim_matrix(emo_sim_matrix, est_key, other_key, sim_val)

        return {
            'accepted_to_buffer': accepted_to_buffer,
            'buffer_action': buffer_action,
            'candidate_key': candidate_key,
            'candidate_score': candidate_score,
            'new_score': new_score,
            'new_spk_sim_dict': new_spk_sim_dict,
            'new_emo_sim_dict': new_emo_sim_dict,
        }


def get_aux_replacer(class_path: str, **kwargs):

    if '.' in class_path:
        module_name, cls_name = class_path.rsplit('.', 1)
    else:
        module_name = __name__
        cls_name = class_path
    module = importlib.import_module(module_name)
    cls = getattr(module, cls_name)
    return cls(**kwargs)

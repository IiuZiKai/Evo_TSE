
import importlib
import torch.nn as nn


class TopExtremeSelector(nn.Module):
    """
    Retrieve several keys with the highest and lowest emotion/speaker similarity.
    Return a deduplicated list of keys.
    The interface uniformly uses a dictionary for arguments to facilitate extending different strategies.
    """

    def __init__(self, top_k=2):
        super().__init__()
        self.top_k = top_k

    def forward(self, inputs: dict):
        aux_keys = inputs.get('aux_keys', [])
        emo_sim_vec = inputs.get('emo_sim_vec', {})
        spk_sim_vec = inputs.get('spk_sim_vec', {})
   

        scores = []

        def _append_extremes(sim_vec, tag):
            if sim_vec is None or len(sim_vec) == 0:
                return
            sorted_items = sorted(sim_vec.items(), key=lambda x: x[1], reverse=True)
            for k, v in sorted_items[:self.top_k]:
                scores.append((tag, k, v))
            for k, v in sorted_items[-self.top_k:]:
                scores.append((tag, k, v))

        _append_extremes(emo_sim_vec, 'emo')
        _append_extremes(spk_sim_vec, 'spk')

        seen = set()
        result = []
        for _, k, _ in scores:
            if k in seen:
                continue
            seen.add(k)
            result.append(k)
        return result




class TopKSpkSelector(nn.Module):
    """
    Retrieve several keys with the highest and lowest emotion/speaker similarity.
    Return a deduplicated list of keys.
    The interface uniformly uses a dictionary for arguments to facilitate extending different strategies.
    """

    def __init__(self, top_k=2):
        super().__init__()
        self.top_k = top_k

    def forward(self, inputs: dict):
        aux_keys = inputs.get('aux_keys', [])
     
        spk_sim_vec = inputs.get('spk_sim_vec', {})
        scores = []

        def _append_extremes(sim_vec, tag):
            if sim_vec is None or len(sim_vec) == 0:
                return
            sorted_items = sorted(sim_vec.items(), key=lambda x: x[1], reverse=True)
            for k, v in sorted_items[:self.top_k]:
                scores.append((tag, k, v))
      
        _append_extremes(spk_sim_vec, 'spk')

        seen = set()
        result = []
        for _, k, _ in scores:
            if k in seen:
                continue
            seen.add(k)
            result.append(k)
        return result


class TopKEmoSelector(nn.Module):
    """
    Retrieve several keys with the highest and lowest emotion similarity.
    Return a deduplicated list of keys.
    The interface uniformly uses a dictionary for arguments to facilitate extending different strategies.
    """

    def __init__(self, top_k=2):
        super().__init__()
        self.top_k = top_k

    def forward(self, inputs: dict):
        aux_keys = inputs.get('aux_keys', [])
        emo_sim_vec = inputs.get('emo_sim_vec', {})

        scores = []

        def _append_extremes(sim_vec, tag):
            if sim_vec is None or len(sim_vec) == 0:
                return
            sorted_items = sorted(sim_vec.items(), key=lambda x: x[1], reverse=True)
            for k, v in sorted_items[:self.top_k]:
                scores.append((tag, k, v))

        _append_extremes(emo_sim_vec, 'emo')

        seen = set()
        result = []
        for _, k, _ in scores:
            if k in seen:
                continue
            seen.add(k)
            result.append(k)
        return result


class TopKSelector(nn.Module):
    """
    Retrieve several keys with the highest and lowest speaker similarity.
    Return a deduplicated list of keys.
    The interface uniformly uses a dictionary for arguments to facilitate extending different strategies.
    """

    def __init__(self, top_k=2):
        super().__init__()
        self.top_k = top_k

    def forward(self, inputs: dict):
        aux_keys = inputs.get('aux_keys', [])
        emo_sim_vec = inputs.get('emo_sim_vec', {})
        spk_sim_vec = inputs.get('spk_sim_vec', {})
   
        scores = []

        def _append_extremes(sim_vec, tag):
            if sim_vec is None or len(sim_vec) == 0:
                return
            sorted_items = sorted(sim_vec.items(), key=lambda x: x[1], reverse=True)
            for k, v in sorted_items[:self.top_k]:
                scores.append((tag, k, v))
           

        _append_extremes(emo_sim_vec, 'emo')
        _append_extremes(spk_sim_vec, 'spk')

        seen = set()
        result = []
        for _, k, _ in scores:
            if k in seen:
                continue
            seen.add(k)
            result.append(k)
        return result

def get_aux_selector(class_path: str, **kwargs):

    if '.' in class_path:
        module_name, cls_name = class_path.rsplit('.', 1)
    else:
        module_name = __name__
        cls_name = class_path
    module = importlib.import_module(module_name)
    cls = getattr(module, cls_name)
    return cls(**kwargs)


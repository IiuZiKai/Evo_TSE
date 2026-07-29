#!/usr/bin/env python3
"""Evaluate an Emilia Stage-I or Stage-II checkpoint on fixed recipes."""

import argparse
import os

import torch
from hyperpyyaml import load_hyperpyyaml
from torch.utils.data import DataLoader

from dataset.emilia import EmiliaTSEDataset, EmiliaTSEGroupDataset
from utils.losses import sisnr
import tqdm


def _dataset(config, split):
    manifest_dir = config['manifest_dir']
    common = {
        'emilia_root': config['emilia_root'],
        'manifest_path': os.path.join(manifest_dir, f'{split}.jsonl'),
        'sample_rate': config['sample_rate'],
        'seed': config.get('seed', 3407),
        'snr_db_min': config.get('snr_db', [-5.0, 5.0])[0],
        'snr_db_max': config.get('snr_db', [-5.0, 5.0])[1],
        'samples_per_epoch': 1,
    }
    if config.get('dataset_type') == 'emilia_group':
        return EmiliaTSEGroupDataset(
            recipe_path=os.path.join(manifest_dir, f'{split}_stage2_recipes.jsonl'),
            n=config['N'],
            duration=config['duration'],
            **common,
        )
    if config.get('dataset_type') == 'emilia':
        return EmiliaTSEDataset(
            recipe_path=os.path.join(manifest_dir, f'{split}_stage1_recipes.jsonl'),
            duration=config['duration'],
            aux_duration=config.get('aux_duration', 3.0),
            **common,
        )
    raise ValueError("Evaluation config must use dataset_type emilia or emilia_group")


def _load_checkpoint(model, path):
    print(f"Loading checkpoint from {path}")
    checkpoint = torch.load(path, map_location='cpu')
    state = checkpoint.get('model_state_dict', checkpoint.get('state_dict', checkpoint))
    state = {key.removeprefix('module.'): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--split', choices=['valid', 'test'], default='test')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--num-workers', type=int, default=2)
    parser.add_argument('--max-samples', type=int, default=0)
    args = parser.parse_args()

    with open(args.config, 'r', encoding='utf-8') as handle:
        config = load_hyperpyyaml(handle.read())
    device = torch.device(args.device)
    model = config['modules']['masknet'].to(device)
    _load_checkpoint(model, args.checkpoint)
    model.eval()
    print(f"Evaluating {args.checkpoint} on {args.split} split")

    dataset = _dataset(config, args.split)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=args.num_workers)
    total_sisnr = 0.0
    total_sisnri = 0.0
    count = 0
    with torch.no_grad():
        for mixture, source, aux, _, _ in tqdm.tqdm(loader, desc="Evaluating"):
            if args.max_samples and count >= args.max_samples:
                break
            mixture = mixture.to(device)
            source = source.to(device)
            aux = aux.to(device)
            if config.get('dataset_type') == 'emilia_group':
                estimate = model(mixture, aux, label=source)['est_list']
            else:
                output = model(mixture, aux)
                estimate = output['est_list'] if isinstance(output, dict) else output
            estimate_score = sisnr(estimate, source).mean().item()
            mixture_score = sisnr(mixture, source).mean().item()
            total_sisnr += estimate_score
            total_sisnri += estimate_score - mixture_score
            count += 1

    if count == 0:
        raise RuntimeError("No evaluation samples were processed")
    print(f"split={args.split} samples={count}")
    print(f"SI-SNR={total_sisnr / count:.4f} dB")
    print(f"SI-SNRi={total_sisnri / count:.4f} dB")


if __name__ == '__main__':
    main()

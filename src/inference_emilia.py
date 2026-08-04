#!/usr/bin/env python3
"""Run Emilia fixed-recipe inference and export aligned waveforms."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import soundfile as sf
import torch
import tqdm
from hyperpyyaml import load_hyperpyyaml

from dataset.emilia import EmiliaTSEGroupDataset
from models.model_USEF_TF_Chain import SequentialTar_Model
from utils.losses import sisnr


SCRIPT_DIR = Path(__file__).resolve().parent


def _resolve_path(value, config_path):
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    candidates = [
        Path.cwd() / path,
        config_path.parent / path,
        SCRIPT_DIR / path,
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def _torch_load(path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _load_full_checkpoint(model, path):
    checkpoint = _torch_load(path)
    state = checkpoint.get(
        "model_state_dict", checkpoint.get("state_dict", checkpoint)
    )
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def _write_wav(path, waveform, sample_rate):
    audio = waveform.detach().float().cpu().reshape(-1).numpy()
    sf.write(path, audio, sample_rate, subtype="FLOAT")


def _autocast(device, precision):
    if device.type != "cuda" or precision == "no":
        return nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _dataset(config, config_path, recipe_override):
    if config.get("dataset_type") != "emilia_group":
        raise ValueError(
            "inference_emilia.py requires a Stage-II config with "
            "dataset_type: emilia_group"
        )
    manifest_dir = _resolve_path(config["manifest_dir"], config_path)
    recipe_path = (
        _resolve_path(recipe_override, config_path)
        if recipe_override
        else manifest_dir / "test_stage2_recipes.jsonl"
    )
    return EmiliaTSEGroupDataset(
        emilia_root=str(_resolve_path(config["emilia_root"], config_path)),
        manifest_path=str(manifest_dir / config.get("test_manifest", "test.jsonl")),
        recipe_path=str(recipe_path),
        n=config["N"],
        sample_rate=config["sample_rate"],
        duration=config["duration"],
        snr_db_min=config.get("snr_db", [-5.0, 5.0])[0],
        snr_db_max=config.get("snr_db", [-5.0, 5.0])[1],
        samples_per_epoch=1,
        seed=config.get("seed", 3407),
        max_audio_retries=config.get("max_audio_retries", 5),
        min_segment_rms=config.get("min_segment_rms", 1e-5),
    ), recipe_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Stage-II YAML config")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument(
        "--checkpoint", help="Full trained Stage-II checkpoint"
    )
    weights.add_argument(
        "--tar-checkpoint",
        help="Stage-I Tar_Model checkpoint for pre-Stage-II smoke inference",
    )
    parser.add_argument(
        "--recipe",
        help="Recipe JSONL override (default: test_stage2_recipes.jsonl)",
    )
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--mixed-precision",
        choices=["no", "fp16", "bf16"],
        help="Defaults to mixed_precision in the YAML",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="Maximum recipe sequences; 0 means all",
    )
    args = parser.parse_args()

    config_path = Path(args.config).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = load_hyperpyyaml(handle.read())

    dataset, recipe_path = _dataset(config, config_path, args.recipe)
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    precision = args.mixed_precision or config.get("mixed_precision", "no")

    model = config["modules"]["masknet"]
    if not isinstance(model, SequentialTar_Model):
        raise TypeError("The configured model is not SequentialTar_Model")

    if args.checkpoint:
        weights_path = _resolve_path(args.checkpoint, config_path)
        print(f"Loading full Stage-II checkpoint: {weights_path}")
        _load_full_checkpoint(model, weights_path)
        checkpoint_mode = "stage2"
    else:
        tar_value = args.tar_checkpoint or config.get("load_tar_model_from")
        if not tar_value:
            parser.error(
                "provide --checkpoint or --tar-checkpoint, or set "
                "load_tar_model_from in the YAML"
            )
        weights_path = _resolve_path(tar_value, config_path)
        print(f"Loading Stage-I Tar_Model checkpoint: {weights_path}")
        print(
            "WARNING: no full Stage-II checkpoint was supplied; this validates "
            "the recipe/inference pipeline but is not a trained Stage-II result."
        )
        model.load_Tar_Model(str(weights_path))
        checkpoint_mode = "stage1_backbone"

    model.to(device).eval()
    sample_rate = int(config["sample_rate"])
    limit = len(dataset)
    if args.max_samples > 0:
        limit = min(limit, args.max_samples)

    results_path = output_dir / "results.jsonl"
    total_sisnr = 0.0
    total_sisnri = 0.0
    negative_sisnri = 0
    segment_count = 0

    with results_path.open("w", encoding="utf-8") as results_file:
        with torch.inference_mode():
            for index in tqdm.trange(limit, desc="Stage-II inference"):
                mixture, target, aux, _, info = dataset[index]
                mixture_device = mixture.unsqueeze(0).to(device)
                aux_device = aux.unsqueeze(0).to(device)
                with _autocast(device, precision):
                    output = model(mixture_device, aux_device)
                estimate = output["est_list"].squeeze(0).float().cpu()

                estimate_scores = sisnr(estimate, target.float())
                mixture_scores = sisnr(mixture.float(), target.float())
                improvements = estimate_scores - mixture_scores

                sequence_dir = output_dir / str(info["id"])
                sequence_dir.mkdir(parents=True, exist_ok=True)
                _write_wav(sequence_dir / "enrollment.wav", aux, sample_rate)
                steps = []
                for step in range(mixture.shape[0]):
                    step_dir = sequence_dir / f"step_{step:02d}"
                    step_dir.mkdir(parents=True, exist_ok=True)
                    _write_wav(step_dir / "mixture.wav", mixture[step], sample_rate)
                    _write_wav(step_dir / "target.wav", target[step], sample_rate)
                    _write_wav(step_dir / "estimate.wav", estimate[step], sample_rate)
                    sisnr_value = float(estimate_scores[step])
                    sisnri_value = float(improvements[step])
                    steps.append(
                        {
                            "step": step,
                            "target_id": info["target_ids"][step],
                            "interferer_id": info["interferer_ids"][step],
                            "snr_db": info["snr_db"][step],
                            "si_snr_db": sisnr_value,
                            "si_snri_db": sisnri_value,
                            "negative_si_snri": sisnri_value < 0.0,
                        }
                    )
                    total_sisnr += sisnr_value
                    total_sisnri += sisnri_value
                    negative_sisnri += int(sisnri_value < 0.0)
                    segment_count += 1

                record = {
                    "id": info["id"],
                    "speaker": info["spk_id"],
                    "aux_id": info["aux_id"],
                    "checkpoint_mode": checkpoint_mode,
                    "steps": steps,
                }
                with (sequence_dir / "metadata.json").open(
                    "w", encoding="utf-8"
                ) as handle:
                    json.dump(record, handle, ensure_ascii=False, indent=2)
                results_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                results_file.flush()

    if segment_count == 0:
        raise RuntimeError("No recipe sequences were processed")
    summary = {
        "config": str(config_path),
        "recipe": str(recipe_path),
        "weights": str(weights_path),
        "checkpoint_mode": checkpoint_mode,
        "mixed_precision": precision,
        "sequences": limit,
        "segments": segment_count,
        "si_snr_db": total_sisnr / segment_count,
        "si_snri_db": total_sisnri / segment_count,
        "nsr_percent": 100.0 * negative_sisnri / segment_count,
        "nsr_definition": "percentage of segments with SI-SNRi < 0",
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Waveforms written to: {output_dir}")


if __name__ == "__main__":
    main()

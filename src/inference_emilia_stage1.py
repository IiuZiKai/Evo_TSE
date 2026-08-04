#!/usr/bin/env python3
"""Run Stage-I Emilia fixed-recipe inference and export aligned waveforms."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import soundfile as sf
import torch
import tqdm
from hyperpyyaml import load_hyperpyyaml

from dataset.emilia import EmiliaTSEDataset
from utils.losses import sisnr


SCRIPT_DIR = Path(__file__).resolve().parent


def resolve_path(value, config_path):
    path = Path(value).expanduser()
    if path.is_absolute():
        return path
    for candidate in (
        Path.cwd() / path,
        config_path.parent / path,
        SCRIPT_DIR / path,
    ):
        if candidate.exists():
            return candidate.resolve()
    return (Path.cwd() / path).resolve()


def load_checkpoint(model, path):
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint.get(
        "model_state_dict", checkpoint.get("state_dict", checkpoint)
    )
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def write_wav(path, waveform, sample_rate):
    sf.write(
        path,
        waveform.detach().float().cpu().reshape(-1).numpy(),
        sample_rate,
        subtype="FLOAT",
    )


def align_estimate_to_mixture(estimate, mixture, eps=1e-8):
    """Resolve SI-SNR scale ambiguity without using the clean target."""
    estimate_zm = estimate - estimate.mean(dim=-1, keepdim=True)
    mixture_zm = mixture - mixture.mean(dim=-1, keepdim=True)
    numerator = torch.sum(estimate_zm * mixture_zm, dim=-1, keepdim=True)
    denominator = torch.sum(estimate_zm.square(), dim=-1, keepdim=True)
    gain = numerator / denominator.clamp_min(eps)
    if not bool(torch.isfinite(gain).all()):
        raise RuntimeError("Non-finite estimate-to-mixture gain")
    return estimate * gain, float(gain.reshape(-1)[0])


def autocast_context(device, precision):
    if device.type != "cuda" or precision == "no":
        return nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--recipe")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--mixed-precision", choices=["no", "fp16", "bf16"]
    )
    parser.add_argument("--max-samples", type=int, default=0)
    args = parser.parse_args()

    config_path = Path(args.config).expanduser().resolve()
    with config_path.open("r", encoding="utf-8") as handle:
        config = load_hyperpyyaml(handle.read())
    if config.get("dataset_type") != "emilia":
        raise ValueError("Stage-I inference requires dataset_type: emilia")

    manifest_dir = resolve_path(config["manifest_dir"], config_path)
    recipe_path = (
        resolve_path(args.recipe, config_path)
        if args.recipe
        else manifest_dir / "test_stage1_recipes.jsonl"
    )
    dataset = EmiliaTSEDataset(
        emilia_root=str(resolve_path(config["emilia_root"], config_path)),
        manifest_path=str(manifest_dir / config.get("test_manifest", "test.jsonl")),
        recipe_path=str(recipe_path),
        sample_rate=config["sample_rate"],
        duration=config["duration"],
        aux_duration=config.get("aux_duration", 3.0),
        snr_db_min=config.get("snr_db", [-5.0, 5.0])[0],
        snr_db_max=config.get("snr_db", [-5.0, 5.0])[1],
        samples_per_epoch=1,
        seed=config.get("seed", 3407),
        max_audio_retries=config.get("max_audio_retries", 5),
        min_segment_rms=config.get("min_segment_rms", 1e-5),
    )

    checkpoint_path = resolve_path(args.checkpoint, config_path)
    device = torch.device(args.device)
    precision = args.mixed_precision or config.get("mixed_precision", "no")
    model = config["modules"]["masknet"]
    print(f"Loading Stage-I checkpoint: {checkpoint_path}")
    load_checkpoint(model, checkpoint_path)
    model.to(device).eval()

    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    sample_rate = int(config["sample_rate"])
    limit = min(len(dataset), args.max_samples) if args.max_samples > 0 else len(dataset)
    total_sisnr = 0.0
    total_sisnri = 0.0
    negative = 0

    with (output_dir / "results.jsonl").open("w", encoding="utf-8") as result_file:
        with torch.inference_mode():
            for index in tqdm.trange(limit, desc="Stage-I inference"):
                mixture, target, aux, _, info = dataset[index]
                with autocast_context(device, precision):
                    estimate = model(
                        mixture.unsqueeze(0).to(device),
                        aux.unsqueeze(0).to(device),
                    )
                estimate_raw = estimate.squeeze(0).float().cpu()
                estimate, output_gain = align_estimate_to_mixture(
                    estimate_raw, mixture.float()
                )
                estimate_score = float(sisnr(estimate, target.float()))
                mixture_score = float(sisnr(mixture.float(), target.float()))
                improvement = estimate_score - mixture_score

                sample_dir = output_dir / str(info["id"])
                sample_dir.mkdir(parents=True, exist_ok=True)
                write_wav(sample_dir / "enrollment.wav", aux, sample_rate)
                write_wav(sample_dir / "mixture.wav", mixture, sample_rate)
                write_wav(sample_dir / "target.wav", target, sample_rate)
                write_wav(
                    sample_dir / "estimate_raw.wav", estimate_raw, sample_rate
                )
                write_wav(sample_dir / "estimate.wav", estimate, sample_rate)
                record = {
                    **info,
                    "estimate_gain": output_gain,
                    "estimate_gain_method": "least_squares_projection_to_mixture",
                    "si_snr_db": estimate_score,
                    "si_snri_db": improvement,
                    "negative_si_snri": improvement < 0.0,
                }
                with (sample_dir / "metadata.json").open(
                    "w", encoding="utf-8"
                ) as handle:
                    json.dump(record, handle, ensure_ascii=False, indent=2)
                result_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                result_file.flush()
                total_sisnr += estimate_score
                total_sisnri += improvement
                negative += int(improvement < 0.0)

    if limit == 0:
        raise RuntimeError("No Stage-I recipes were processed")
    summary = {
        "config": str(config_path),
        "recipe": str(recipe_path),
        "weights": str(checkpoint_path),
        "mixed_precision": precision,
        "samples": limit,
        "duration_seconds": float(config["duration"]),
        "si_snr_db": total_sisnr / limit,
        "si_snri_db": total_sisnri / limit,
        "nsr_percent": 100.0 * negative / limit,
        "nsr_definition": "percentage of samples with SI-SNRi < 0",
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Waveforms written to: {output_dir}")


if __name__ == "__main__":
    main()

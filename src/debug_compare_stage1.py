#!/usr/bin/env python3
"""用同一个 Stage-I 前向入口对比 DatasetA 与 Emilia 测试样本。"""

from __future__ import annotations

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from hyperpyyaml import load_hyperpyyaml

from dataset.dataset_a import DatasetAReader
from dataset.emilia import EmiliaTSEDataset
from utils.dataset_a_extraction import align_estimate_to_command, resolve_path


def load_checkpoint(model: torch.nn.Module, path: Path) -> None:
    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        checkpoint = torch.load(path, map_location="cpu")
    state = checkpoint.get(
        "model_state_dict", checkpoint.get("state_dict", checkpoint)
    )
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def autocast_context(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "no":
        return nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def write_wav(path: Path, waveform: torch.Tensor, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        path,
        waveform.detach().float().cpu().reshape(-1).numpy(),
        sample_rate,
        subtype="FLOAT",
    )


def resample(
    waveform: torch.Tensor,
    source_rate: int,
    target_rate: int,
) -> torch.Tensor:
    if source_rate == target_rate:
        return waveform
    return torchaudio.functional.resample(
        waveform, source_rate, target_rate
    )


class SharedStage1Inference:
    """两个数据集共用的唯一 Stage-I 前向入口。"""

    def __init__(
        self,
        model: torch.nn.Module,
        device: torch.device,
        precision: str,
    ) -> None:
        self.model = model.to(device).eval()
        self.device = device
        self.precision = precision

    def infer_one(
        self,
        mixture: torch.Tensor,
        enrollment: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """返回原始输出、增益对齐输出以及投影增益。"""
        with torch.inference_mode(), autocast_context(
            self.device, self.precision
        ):
            estimate = self.model(
                mixture.unsqueeze(0).to(self.device),
                enrollment.unsqueeze(0).to(self.device),
            )
        estimate_raw = estimate.squeeze(0).float().cpu()
        estimate_aligned, gain = align_estimate_to_command(
            estimate_raw, mixture.float()
        )
        return estimate_raw, estimate_aligned, gain


def write_metadata(path: Path, item: dict) -> None:
    path.write_text(
        json.dumps(item, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def export_dataset_a(
    runner: SharedStage1Inference,
    dataset_root: Path,
    output_root: Path,
    sample_rate: int,
    count: int,
) -> list[dict]:
    reader = DatasetAReader(dataset_root)
    records = list(reader.records(["pos"]))[:count]
    results = []

    for index, record in enumerate(records):
        enrollment_original, _ = reader.load_audio(
            record.wake_audio, 16000
        )
        mixture_original, _ = reader.load_audio(
            record.command_audio, 16000
        )
        enrollment, _ = reader.load_audio(
            record.wake_audio, sample_rate
        )
        mixture, _ = reader.load_audio(
            record.command_audio, sample_rate
        )
        estimate_raw, estimate, gain = runner.infer_one(
            mixture, enrollment
        )
        sample_dir = (
            output_root
            / "dataset_a"
            / f"{index:02d}_pos_{record.line_number:06d}"
        )

        # 这四个文件就是模型实际接收和产生的 8 kHz 波形。
        write_wav(
            sample_dir / "reference.wav", enrollment, sample_rate
        )
        write_wav(sample_dir / "input.wav", mixture, sample_rate)
        write_wav(
            sample_dir / "estimate_raw.wav",
            estimate_raw,
            sample_rate,
        )
        write_wav(sample_dir / "estimate.wav", estimate, sample_rate)

        # 保留 DatasetA 原始 16 kHz 波形，便于检查下采样前后的差异。
        write_wav(
            sample_dir / "reference_original_16k.wav",
            enrollment_original,
            16000,
        )
        write_wav(
            sample_dir / "input_original_16k.wav",
            mixture_original,
            16000,
        )

        # 以下 16 kHz 文件由模型波形升采样，仅用于统一试听。
        for name, waveform in (
            ("reference_16k.wav", enrollment),
            ("input_16k.wav", mixture),
            ("estimate_16k.wav", estimate),
        ):
            write_wav(
                sample_dir / name,
                resample(waveform, sample_rate, 16000),
                16000,
            )

        item = {
            "group": "dataset_a",
            "index": index,
            "sample_key": record.sample_key,
            "wake_audio": record.wake_audio,
            "command_audio": record.command_audio,
            "wake_text": record.wake_text,
            "reference_text": record.reference_text,
            "estimate_gain": gain,
            "output_dir": str(sample_dir),
        }
        write_metadata(sample_dir / "metadata.json", item)
        results.append(item)

    return results


def build_emilia_dataset(
    config: dict,
    config_path: Path,
) -> EmiliaTSEDataset:
    manifest_dir = resolve_path(config["manifest_dir"], config_path)
    return EmiliaTSEDataset(
        emilia_root=str(
            resolve_path(config["emilia_root"], config_path)
        ),
        manifest_path=str(
            manifest_dir / config.get("test_manifest", "test.jsonl")
        ),
        recipe_path=str(
            manifest_dir / "test_stage1_recipes.jsonl"
        ),
        sample_rate=config["sample_rate"],
        duration=config["duration"],
        aux_duration=config.get("aux_duration", 3.0),
        snr_db_min=config.get("snr_db", [-5.0, 5.0])[0],
        snr_db_max=config.get("snr_db", [-5.0, 5.0])[1],
        samples_per_epoch=1,
        seed=config.get("seed", 3407),
        max_audio_retries=config.get("max_audio_retries", 5),
        min_segment_rms=config.get("min_segment_rms", 1.0e-5),
    )


def export_emilia(
    runner: SharedStage1Inference,
    dataset: EmiliaTSEDataset,
    output_root: Path,
    sample_rate: int,
    count: int,
) -> list[dict]:
    results = []

    for index in range(min(count, len(dataset))):
        mixture, target, enrollment, _, info = dataset[index]
        estimate_raw, estimate, gain = runner.infer_one(
            mixture, enrollment
        )
        sample_dir = (
            output_root / "emilia" / f"{index:02d}_{info['id']}"
        )

        write_wav(
            sample_dir / "reference.wav", enrollment, sample_rate
        )
        write_wav(sample_dir / "input.wav", mixture, sample_rate)
        write_wav(
            sample_dir / "clean_target.wav", target, sample_rate
        )
        write_wav(
            sample_dir / "estimate_raw.wav",
            estimate_raw,
            sample_rate,
        )
        write_wav(sample_dir / "estimate.wav", estimate, sample_rate)

        item = {
            "group": "emilia",
            "index": index,
            **info,
            "estimate_gain": gain,
            "output_dir": str(sample_dir),
        }
        write_metadata(sample_dir / "metadata.json", item)
        results.append(item)

    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-a-root", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--count", type=int, default=10)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--mixed-precision",
        choices=["no", "fp16", "bf16"],
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.count <= 0:
        raise ValueError("--count must be positive")

    config_path = Path(args.config).expanduser().resolve()
    checkpoint_path = resolve_path(args.checkpoint, config_path)
    output_root = Path(args.output_dir).expanduser().resolve()
    output_root.mkdir(parents=True, exist_ok=True)

    with config_path.open("r", encoding="utf-8") as stream:
        config = load_hyperpyyaml(stream.read())
    if config.get("dataset_type") != "emilia":
        raise ValueError(
            "This comparison requires dataset_type: emilia"
        )

    model = config["modules"]["masknet"]
    load_checkpoint(model, checkpoint_path)
    precision = (
        args.mixed_precision
        or config.get("mixed_precision", "no")
    )
    runner = SharedStage1Inference(
        model, torch.device(args.device), precision
    )

    # 两组数据严格复用同一个模型对象和 infer_one()。
    dataset_a_results = export_dataset_a(
        runner,
        Path(args.dataset_a_root).expanduser().resolve(),
        output_root,
        int(config["sample_rate"]),
        args.count,
    )
    emilia_results = export_emilia(
        runner,
        build_emilia_dataset(config, config_path),
        output_root,
        int(config["sample_rate"]),
        args.count,
    )

    summary = {
        "config": str(config_path),
        "checkpoint": str(checkpoint_path),
        "device": str(args.device),
        "mixed_precision": precision,
        "dataset_a_samples": len(dataset_a_results),
        "emilia_samples": len(emilia_results),
        "shared_inference_entry": (
            "SharedStage1Inference.infer_one"
        ),
        "results": dataset_a_results + emilia_results,
    }
    write_metadata(output_root / "summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

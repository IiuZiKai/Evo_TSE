#!/usr/bin/env python3
"""Evaluate existing Evo-TSE checkpoints on DatasetA with SenseVoice ASR."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from utils.dataset_a_extraction import resolve_path, run_extraction
from utils.dataset_a_scoring import run_scoring


SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = Path("/root/sj-tmp/data/test_sets/datasetA")
DEFAULT_SENSEVOICE_ROOT = Path("/root/sj-tmp/rixi.xu/SenseVoice")
DEFAULT_SPEAKER_MODEL = (
    SCRIPT_DIR
    / "wespeaker_local/wespeaker_models/Wespeaker/"
    "wespeaker-ecapa-tdnn512-LM"
)


def _add_output_policy(parser: argparse.ArgumentParser) -> None:
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument(
        "--resume", action="store_true", help="Resume completed sample keys"
    )
    policy.add_argument(
        "--overwrite", action="store_true", help="Replace output manifests"
    )


def _add_extract_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--stage", choices=["stage1", "stage2"], required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--mixed-precision", choices=["no", "fp16", "bf16"]
    )
    parser.add_argument(
        "--speaker-model-dir", default=str(DEFAULT_SPEAKER_MODEL)
    )
    parser.add_argument(
        "--splits", nargs="+", choices=["pos", "neg"], default=["pos", "neg"]
    )
    parser.add_argument(
        "--max-samples", type=int, default=0, help="0 means all selected rows"
    )


def _add_score_arguments(
    parser: argparse.ArgumentParser,
    include_output: bool = True,
    include_device: bool = True,
) -> None:
    if include_output:
        parser.add_argument("--output-dir", required=True)
    parser.add_argument(
        "--extraction",
        help="Defaults to OUTPUT_DIR/extraction.jsonl",
    )
    parser.add_argument(
        "--sensevoice-root", default=str(DEFAULT_SENSEVOICE_ROOT)
    )
    parser.add_argument(
        "--sensevoice-checkpoint",
        default=str(DEFAULT_SENSEVOICE_ROOT / "ckpt"),
    )
    if include_device:
        parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--energy-threshold-db", type=float, default=-35.0)
    parser.add_argument("--speaker-threshold", type=float, default=0.50)
    parser.add_argument("--asr-batch-size", type=int, default=16)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract", help="Run TSE and export WAV files")
    _add_extract_arguments(extract)
    _add_output_policy(extract)

    score = subparsers.add_parser("score", help="Run NULL decision, ASR and CER")
    _add_score_arguments(score)
    _add_output_policy(score)

    all_parser = subparsers.add_parser("all", help="Run extract then score")
    _add_extract_arguments(all_parser)
    _add_score_arguments(
        all_parser, include_output=False, include_device=False
    )
    _add_output_policy(all_parser)
    return parser


def _extract_kwargs(args: argparse.Namespace) -> dict:
    config_path = resolve_path(args.config)
    return {
        "stage": args.stage,
        "config_path": config_path,
        "checkpoint_path": resolve_path(args.checkpoint, config_path),
        "dataset_root": Path(args.dataset_root).expanduser().resolve(),
        "output_dir": Path(args.output_dir).expanduser().resolve(),
        "device": args.device,
        "mixed_precision": args.mixed_precision,
        "speaker_model_dir": Path(args.speaker_model_dir).expanduser().resolve(),
        "splits": args.splits,
        "max_samples": args.max_samples,
        "resume": args.resume,
        "overwrite": args.overwrite,
    }


def _score_kwargs(args: argparse.Namespace) -> dict:
    output_dir = Path(args.output_dir).expanduser().resolve()
    extraction_path = (
        Path(args.extraction).expanduser().resolve()
        if args.extraction
        else output_dir / "extraction.jsonl"
    )
    return {
        "extraction_path": extraction_path,
        "output_dir": output_dir,
        "sensevoice_root": Path(args.sensevoice_root).expanduser().resolve(),
        "sensevoice_checkpoint": Path(args.sensevoice_checkpoint)
        .expanduser()
        .resolve(),
        "device": args.device,
        "energy_threshold_db": args.energy_threshold_db,
        "speaker_threshold": args.speaker_threshold,
        "asr_batch_size": args.asr_batch_size,
        "resume": args.resume,
        "overwrite": args.overwrite,
    }


def _release_tse() -> None:
    # all 模式按顺序加载两个大模型，显式回收可避免无意义的显存叠加。
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "extract":
        summary = run_extraction(**_extract_kwargs(args))
    elif args.command == "score":
        summary = run_scoring(**_score_kwargs(args))
    else:
        extraction_summary = run_extraction(**_extract_kwargs(args))
        print(json.dumps(extraction_summary, ensure_ascii=False, indent=2))
        _release_tse()
        summary = run_scoring(**_score_kwargs(args))

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

"""Pure metric and serialization helpers for DatasetA evaluation."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Iterable

import torch


SENSEVOICE_TAG = re.compile(r"<\|.*?\|>")


def clean_sensevoice_text(raw_text: str) -> str:
    """Remove SenseVoice control tags without changing scored text content."""
    return SENSEVOICE_TAG.sub("", str(raw_text)).strip()


def relative_rms_db(
    estimate: torch.Tensor,
    command: torch.Tensor,
    eps: float = 1.0e-8,
) -> float:
    estimate_rms = estimate.float().square().mean().sqrt()
    command_rms = command.float().square().mean().sqrt()
    value = 20.0 * torch.log10(
        estimate_rms.clamp_min(eps) / command_rms.clamp_min(eps)
    )
    return float(value)


def heuristic_presence(
    relative_energy_db: float | None,
    speaker_cosine: float | None,
    energy_threshold_db: float,
    speaker_threshold: float,
) -> tuple[bool, str | None]:
    """Return (accepted, rejection_reason) for the uncalibrated baseline."""
    if relative_energy_db is None or not math.isfinite(relative_energy_db):
        return False, "invalid_relative_rms"
    if speaker_cosine is None or not math.isfinite(speaker_cosine):
        return False, "speaker_embedding_failed"
    if relative_energy_db < energy_threshold_db:
        return False, "energy_below_threshold"
    if speaker_cosine < speaker_threshold:
        return False, "speaker_similarity_below_threshold"
    return True, None


def read_jsonl(path: str | Path) -> list[dict]:
    records = []
    with Path(path).open("r", encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSONL at {path}:{line_number}") from exc
    return records


def completed_sample_keys(path: str | Path) -> set[str]:
    output = Path(path)
    if not output.is_file():
        return set()
    return {str(item["sample_key"]) for item in read_jsonl(output)}


def append_jsonl(stream, record: dict) -> None:
    stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    stream.flush()


def write_json(path: str | Path, value: dict) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2)


def jiwer_cer_summary(records: Iterable[dict]) -> dict[str, float | int]:
    try:
        import jiwer
    except ImportError as exc:
        raise RuntimeError(
            "jiwer is required for CER; install it with: pip install jiwer"
        ) from exc

    positives = [item for item in records if item.get("split") == "pos"]
    references = [str(item["reference_text"]) for item in positives]
    hypotheses = [
        "" if item.get("predicted_text") is None else str(item["predicted_text"])
        for item in positives
    ]
    if not references:
        return {
            "corpus_cer": 0.0,
            "macro_cer": 0.0,
            "hits": 0,
            "substitutions": 0,
            "deletions": 0,
            "insertions": 0,
        }

    details = jiwer.process_characters(references, hypotheses)
    sample_scores = [
        float(jiwer.cer(reference, hypothesis))
        for reference, hypothesis in zip(references, hypotheses)
    ]
    return {
        "corpus_cer": float(details.cer),
        "macro_cer": sum(sample_scores) / len(sample_scores),
        "hits": int(details.hits),
        "substitutions": int(details.substitutions),
        "deletions": int(details.deletions),
        "insertions": int(details.insertions),
    }

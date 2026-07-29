#!/usr/bin/env python3
"""Create multilingual speaker-disjoint Evo-TSE manifests from tar metadata."""

from __future__ import annotations

import argparse
import json
import os
import random
import re
from collections import Counter
from pathlib import Path

from data_process.prepare_emilia import make_stage1_recipes, make_stage2_recipes

ORDER_RE = re.compile(r"_W(\d+)$")
REQUIRED = (
    "id", "speaker", "language", "duration", "dnsmos",
    "audio_tar", "audio_offset", "audio_length", "audio_sample_rate",
)


def rows(path):
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path}:{number}: {exc}") from exc
            missing = [field for field in REQUIRED if field not in row]
            if missing:
                raise ValueError(f"Missing {missing} at {path}:{number}")
            yield row


def normalized(row):
    uid = str(row["id"])
    match = ORDER_RE.search(uid)
    return {
        "id": uid,
        "speaker": str(row["speaker"]),
        "language": str(row["language"]).lower(),
        "duration": float(row["duration"]),
        "dnsmos": float(row["dnsmos"]),
        "order": int(match.group(1)) if match else -1,
        "audio_tar": str(row["audio_tar"]),
        "audio_offset": int(row["audio_offset"]),
        "audio_length": int(row["audio_length"]),
        "audio_sample_rate": int(row["audio_sample_rate"]),
    }


def write_rows(path, values):
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with temporary.open("w", encoding="utf-8") as handle:
        for value in values:
            handle.write(json.dumps(value, ensure_ascii=False) + "\n")
    os.replace(temporary, path)


def prepare(metadata, output, seed=3407, min_utterances=2,
            valid_speakers=1000, test_speakers=1000,
            stage1_valid=2000, stage1_test=2000,
            stage2_valid=200, stage2_test=200, stage2_n=8,
            progress_every=1_000_000):
    output.mkdir(parents=True, exist_ok=True)
    speaker_counts = Counter()
    language_counts = Counter()
    total = 0

    print("[1/2] Counting speakers in full metadata...", flush=True)
    for row in rows(metadata):
        total += 1
        speaker_counts[str(row["speaker"])] += 1
        language_counts[str(row["language"]).lower()] += 1
        if progress_every and total % progress_every == 0:
            print(f"  counted={total:,}", flush=True)

    eligible = sorted(
        speaker for speaker, count in speaker_counts.items()
        if count >= min_utterances
    )
    needed = valid_speakers + test_speakers
    if len(eligible) <= needed:
        raise ValueError(f"Need more than {needed} eligible speakers, found {len(eligible)}")
    rng = random.Random(seed)
    rng.shuffle(eligible)
    valid_set = set(eligible[:valid_speakers])
    test_set = set(eligible[valid_speakers:needed])
    eligible_set = set(eligible)

    temp_paths = {
        name: output / f".{name}.jsonl.tmp.{os.getpid()}"
        for name in ("train", "valid", "test")
    }
    handles = {name: path.open("w", encoding="utf-8") for name, path in temp_paths.items()}
    split_counts = Counter()
    split_speakers = {"train": set(), "valid": set(), "test": set()}
    split_languages = {"train": Counter(), "valid": Counter(), "test": Counter()}
    eval_records = {"valid": [], "test": []}

    print("[2/2] Writing speaker-disjoint manifests...", flush=True)
    processed = 0
    try:
        for raw in rows(metadata):
            processed += 1
            speaker = str(raw["speaker"])
            if speaker not in eligible_set:
                continue
            split = "valid" if speaker in valid_set else "test" if speaker in test_set else "train"
            item = normalized(raw)
            handles[split].write(json.dumps(item, ensure_ascii=False) + "\n")
            split_counts[split] += 1
            split_speakers[split].add(speaker)
            split_languages[split][item["language"]] += 1
            if split != "train":
                eval_records[split].append(item)
            if progress_every and processed % progress_every == 0:
                print(f"  processed={processed:,}, train={split_counts['train']:,}", flush=True)
    except Exception:
        for handle in handles.values():
            handle.close()
        for temp in temp_paths.values():
            temp.unlink(missing_ok=True)
        raise
    else:
        for handle in handles.values():
            handle.close()
        for name, temp in temp_paths.items():
            os.replace(temp, output / f"{name}.jsonl")

    recipe_specs = {
        "valid": (stage1_valid, stage2_valid, seed + 101),
        "test": (stage1_test, stage2_test, seed + 202),
    }
    for split, (stage1_count, stage2_count, recipe_seed) in recipe_specs.items():
        records = eval_records[split]
        write_rows(
            output / f"{split}_stage1_recipes.jsonl",
            make_stage1_recipes(records, stage1_count, recipe_seed, 4.0, 3.0),
        )
        write_rows(
            output / f"{split}_stage2_recipes.jsonl",
            make_stage2_recipes(records, stage2_count, recipe_seed + 1, stage2_n, 1.8),
        )

    summary = {
        "source_metadata": str(metadata.resolve()),
        "seed": seed,
        "min_utterances": min_utterances,
        "stage2_n": stage2_n,
        "source": {
            "utterances": total,
            "speakers": len(speaker_counts),
            "languages": dict(sorted(language_counts.items())),
        },
        "eligible_speakers": len(eligible),
        "excluded_utterances_below_min": sum(
            count for count in speaker_counts.values() if count < min_utterances
        ),
        "splits": {
            name: {
                "utterances": split_counts[name],
                "speakers": len(split_speakers[name]),
                "languages": dict(sorted(split_languages[name].items())),
            }
            for name in ("train", "valid", "test")
        },
    }
    temporary = output / f".summary.json.tmp.{os.getpid()}"
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output / "summary.json")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--min-utterances", type=int, default=2)
    parser.add_argument("--valid-speakers", type=int, default=1000)
    parser.add_argument("--test-speakers", type=int, default=1000)
    parser.add_argument("--stage1-valid-recipes", type=int, default=2000)
    parser.add_argument("--stage1-test-recipes", type=int, default=2000)
    parser.add_argument("--stage2-valid-recipes", type=int, default=200)
    parser.add_argument("--stage2-test-recipes", type=int, default=200)
    parser.add_argument("--stage2-n", type=int, default=8)
    parser.add_argument("--progress-every", type=int, default=1_000_000)
    args = parser.parse_args()
    prepare(
        args.metadata, args.output, args.seed, args.min_utterances,
        args.valid_speakers, args.test_speakers,
        args.stage1_valid_recipes, args.stage1_test_recipes,
        args.stage2_valid_recipes, args.stage2_test_recipes,
        args.stage2_n, args.progress_every,
    )


if __name__ == "__main__":
    main()

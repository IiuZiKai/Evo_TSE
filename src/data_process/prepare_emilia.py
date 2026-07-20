#!/usr/bin/env python3
"""Build speaker-disjoint Emilia manifests and deterministic TSE recipes."""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence

from tqdm.auto import tqdm


ORDER_RE = re.compile(r"_W(\d+)$")


def _write_jsonl(
    path: Path, rows: Iterable[dict], show_progress: bool = True
) -> None:
    total = len(rows) if hasattr(rows, "__len__") else None
    with path.open("w", encoding="utf-8") as handle:
        for row in tqdm(
            rows,
            total=total,
            desc=f"Writing {path.name}",
            unit="row",
            dynamic_ncols=True,
            disable=not show_progress,
        ):
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _resolve_audio(
    root: Path, language_dir: Path, jsonl_path: Path, wav: str
) -> Optional[Path]:
    raw = Path(wav)
    candidates = [raw] if raw.is_absolute() else [
        jsonl_path.parent / raw,
        language_dir / raw,
        root / raw,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()
    return None


def _portable_path(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def scan_emilia(
    root: Path,
    language: str,
    min_dnsmos: float,
    min_duration: float,
    max_duration: float,
    min_utterances: int,
    show_progress: bool = True,
    progress_update_interval: int = 1000,
    path_workers: int = 16,
    path_batch_size: int = 4096,
) -> tuple[List[dict], dict]:
    if path_workers < 1:
        raise ValueError("path_workers must be at least 1")
    if path_batch_size < 1:
        raise ValueError("path_batch_size must be at least 1")
    language_dir = root / language
    if not language_dir.is_dir():
        raise FileNotFoundError(f"Emilia language directory does not exist: {language_dir}")

    jsonl_paths = sorted(language_dir.glob("*.jsonl"))
    if not jsonl_paths:
        jsonl_paths = sorted(language_dir.rglob("*.jsonl"))
    if not jsonl_paths:
        raise FileNotFoundError(f"No jsonl files found below: {language_dir}")

    rejected = Counter()
    accepted: List[dict] = []
    seen_ids = set()
    file_progress = tqdm(
        jsonl_paths,
        desc="Scanning JSONL files",
        unit="file",
        dynamic_ncols=True,
        disable=not show_progress,
    )
    utterance_progress = tqdm(
        desc="Scanning utterances",
        unit="utt",
        dynamic_ncols=True,
        disable=not show_progress,
    )

    def refresh_scan_counts(force: bool = False) -> None:
        if not show_progress:
            return
        if force or utterance_progress.n % max(progress_update_interval, 1) == 0:
            utterance_progress.set_postfix(
                accepted=len(accepted),
                rejected=sum(rejected.values()),
                refresh=force,
            )

    def consume_batch(executor, batch: List[dict]) -> None:
        if not batch:
            return

        def resolve(item: dict) -> Optional[Path]:
            return _resolve_audio(
                root, language_dir, item["jsonl_path"], item["wav"]
            )

        paths = map(resolve, batch) if executor is None else executor.map(resolve, batch)
        for item, audio_path in zip(batch, paths):
            utterance_id = item["id"]
            if utterance_id in seen_ids:
                rejected["duplicate_id"] += 1
            elif item["duration"] < min_duration:
                rejected["too_short"] += 1
            elif item["duration"] > max_duration:
                rejected["too_long"] += 1
            elif item["dnsmos"] < min_dnsmos:
                rejected["low_dnsmos"] += 1
            elif audio_path is None:
                rejected["missing_audio"] += 1
            else:
                order_match = ORDER_RE.search(utterance_id)
                accepted.append({
                    "id": utterance_id,
                    "wav": _portable_path(audio_path, root),
                    "speaker": item["speaker"],
                    "language": item["language"],
                    "duration": item["duration"],
                    "dnsmos": item["dnsmos"],
                    "order": int(order_match.group(1)) if order_match else -1,
                })
                seen_ids.add(utterance_id)
        refresh_scan_counts(force=True)

    executor = (
        ThreadPoolExecutor(max_workers=path_workers) if path_workers > 1 else None
    )
    try:
        for jsonl_path in file_progress:
            file_progress.set_postfix_str(jsonl_path.name, refresh=False)
            pending: List[dict] = []
            with jsonl_path.open("r", encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    utterance_progress.update(1)
                    try:
                        item = json.loads(line)
                        pending.append({
                            "id": str(item["id"]),
                            "wav": str(item["wav"]),
                            "speaker": str(item["speaker"]),
                            "language": str(item.get("language", language)).lower(),
                            "duration": float(item["duration"]),
                            "dnsmos": float(item.get("dnsmos", 0.0)),
                            "jsonl_path": jsonl_path,
                        })
                    except (KeyError, TypeError, ValueError, json.JSONDecodeError):
                        rejected["invalid_json_or_fields"] += 1
                        refresh_scan_counts()
                        continue

                    if len(pending) >= path_batch_size:
                        consume_batch(executor, pending)
                        pending.clear()

            consume_batch(executor, pending)
            refresh_scan_counts(force=True)
    finally:
        if executor is not None:
            executor.shutdown(wait=True)
    file_progress.close()
    utterance_progress.close()

    by_speaker: Dict[str, List[dict]] = defaultdict(list)
    for item in tqdm(
        accepted,
        desc="Grouping speakers",
        unit="utt",
        dynamic_ncols=True,
        disable=not show_progress,
    ):
        by_speaker[item["speaker"]].append(item)
    eligible_speakers = {
        speaker for speaker, items in by_speaker.items() if len(items) >= min_utterances
    }
    rejected["speaker_below_min_utterances"] = sum(
        len(items) for speaker, items in by_speaker.items() if speaker not in eligible_speakers
    )
    accepted = [item for item in accepted if item["speaker"] in eligible_speakers]
    accepted.sort(key=lambda item: (item["speaker"], item["order"], item["id"]))

    stats = {
        "jsonl_files": len(jsonl_paths),
        "accepted_utterances": len(accepted),
        "eligible_speakers": len(eligible_speakers),
        "rejected": dict(sorted(rejected.items())),
    }
    return accepted, stats


def split_speakers(
    records: Sequence[dict], seed: int, show_progress: bool = True
) -> Dict[str, List[dict]]:
    speakers = sorted({item["speaker"] for item in records})
    num_speakers = len(speakers)
    eval_count = min(max(round(num_speakers * 0.025), 100), 1000, num_speakers // 10)
    if eval_count < 1 or num_speakers - 2 * eval_count < 1:
        raise ValueError(
            f"Need enough eligible speakers for train/valid/test, found {num_speakers}"
        )

    rng = random.Random(seed)
    rng.shuffle(speakers)
    valid_speakers = set(speakers[:eval_count])
    test_speakers = set(speakers[eval_count:2 * eval_count])
    split = {"train": [], "valid": [], "test": []}
    for item in tqdm(
        records,
        desc="Assigning speaker splits",
        unit="utt",
        dynamic_ncols=True,
        disable=not show_progress,
    ):
        speaker = item["speaker"]
        name = "valid" if speaker in valid_speakers else "test" if speaker in test_speakers else "train"
        split[name].append(item)
    return split


def _group_by_speaker(records: Sequence[dict]) -> Dict[str, List[dict]]:
    groups: Dict[str, List[dict]] = defaultdict(list)
    for item in records:
        groups[item["speaker"]].append(item)
    for items in groups.values():
        items.sort(key=lambda item: (item["order"], item["id"]))
    return dict(groups)


def _offset(rng: random.Random, duration: float, segment_duration: float) -> float:
    return rng.uniform(0.0, max(duration - segment_duration, 0.0))


def _other_speakers(
    rng: random.Random, speakers: Sequence[str], target_speaker: str, count: int
) -> List[str]:
    unique = len(speakers) - 1 >= count
    selected = []
    seen = set()
    while len(selected) < count:
        speaker = rng.choice(speakers)
        if speaker == target_speaker or (unique and speaker in seen):
            continue
        selected.append(speaker)
        seen.add(speaker)
    return selected


def make_stage1_recipes(
    records: Sequence[dict], count: int, seed: int, target_duration: float, aux_duration: float
) -> List[dict]:
    groups = _group_by_speaker(records)
    speakers = sorted(groups)
    if len(speakers) < 2:
        raise ValueError("Stage-I recipes require at least two speakers")
    rng = random.Random(seed)
    recipes = []
    for index in range(count):
        target_speaker = rng.choice(speakers)
        target, aux = rng.sample(groups[target_speaker], 2)
        interferer_speaker = _other_speakers(rng, speakers, target_speaker, 1)[0]
        interferer = rng.choice(groups[interferer_speaker])
        recipes.append({
            "id": f"stage1_{index:08d}",
            "target_id": target["id"],
            "aux_id": aux["id"],
            "interferer_id": interferer["id"],
            "target_offset": _offset(rng, target["duration"], target_duration),
            "aux_offset": _offset(rng, aux["duration"], aux_duration),
            "interferer_offset": _offset(rng, interferer["duration"], target_duration),
            "snr_db": rng.uniform(-5.0, 5.0),
        })
    return recipes


def make_stage2_recipes(
    records: Sequence[dict], count: int, seed: int, n: int, segment_duration: float
) -> List[dict]:
    groups = _group_by_speaker(records)
    speakers = sorted(spk for spk, items in groups.items() if len(items) >= n + 1)
    if len(speakers) < 2:
        raise ValueError("Stage-II recipes require at least two eligible speakers")
    rng = random.Random(seed)
    recipes = []
    for index in range(count):
        target_speaker = rng.choice(speakers)
        target_items = groups[target_speaker]
        start = rng.randrange(0, len(target_items) - n + 1)
        window = target_items[start:start + n]
        window_ids = {item["id"] for item in window}
        aux_candidates = [item for item in target_items if item["id"] not in window_ids]
        aux = rng.choice(aux_candidates)
        interferer_speakers = _other_speakers(rng, speakers, target_speaker, n)

        steps = []
        for target, interferer_speaker in zip(window, interferer_speakers):
            interferer = rng.choice(groups[interferer_speaker])
            steps.append({
                "target_id": target["id"],
                "interferer_id": interferer["id"],
                "target_offset": _offset(rng, target["duration"], segment_duration),
                "interferer_offset": _offset(rng, interferer["duration"], segment_duration),
                "snr_db": rng.uniform(-5.0, 5.0),
            })
        recipes.append({
            "id": f"stage2_{index:08d}",
            "speaker": target_speaker,
            "aux_id": aux["id"],
            "aux_offset": _offset(rng, aux["duration"], segment_duration),
            "steps": steps,
        })
    return recipes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--language", default="ZH")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-dnsmos", type=float, default=3.0)
    parser.add_argument("--min-duration", type=float, default=4.0)
    parser.add_argument("--max-duration", type=float, default=30.0)
    parser.add_argument("--min-utterances", type=int, default=9)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--stage2-N", "--stage2-n", dest="stage2_n", type=int, default=8)
    parser.add_argument("--stage1-valid-recipes", type=int, default=2000)
    parser.add_argument("--stage1-test-recipes", type=int, default=2000)
    parser.add_argument("--stage2-valid-recipes", type=int, default=200)
    parser.add_argument("--stage2-test-recipes", type=int, default=200)
    parser.add_argument("--no-progress", action="store_true", help="Disable tqdm progress bars")
    parser.add_argument(
        "--progress-update-interval",
        type=int,
        default=1000,
        help="Refresh accepted/rejected counts every N utterances",
    )
    parser.add_argument("--path-workers", type=int, default=16)
    parser.add_argument("--path-batch-size", type=int, default=4096)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    records, scan_stats = scan_emilia(
        root=root,
        language=args.language,
        min_dnsmos=args.min_dnsmos,
        min_duration=args.min_duration,
        max_duration=args.max_duration,
        min_utterances=args.min_utterances,
        show_progress=not args.no_progress,
        progress_update_interval=args.progress_update_interval,
        path_workers=args.path_workers,
        path_batch_size=args.path_batch_size,
    )
    split = split_speakers(records, args.seed, show_progress=not args.no_progress)
    summary = {"scan": scan_stats, "splits": {}}
    for split_name, split_records in split.items():
        _write_jsonl(
            output / f"{split_name}.jsonl",
            split_records,
            show_progress=not args.no_progress,
        )
        summary["splits"][split_name] = {
            "utterances": len(split_records),
            "speakers": len({item["speaker"] for item in split_records}),
        }

    recipe_specs = {
        "valid": (args.stage1_valid_recipes, args.stage2_valid_recipes, args.seed + 101),
        "test": (args.stage1_test_recipes, args.stage2_test_recipes, args.seed + 202),
    }
    for split_name, (stage1_count, stage2_count, recipe_seed) in recipe_specs.items():
        split_records = split[split_name]
        _write_jsonl(
            output / f"{split_name}_stage1_recipes.jsonl",
            make_stage1_recipes(split_records, stage1_count, recipe_seed, 4.0, 3.0),
            show_progress=not args.no_progress,
        )
        _write_jsonl(
            output / f"{split_name}_stage2_recipes.jsonl",
            make_stage2_recipes(split_records, stage2_count, recipe_seed + 1, args.stage2_n, 1.8),
            show_progress=not args.no_progress,
        )

    summary["config"] = {
        "root": str(root),
        "language": args.language,
        "seed": args.seed,
        "stage2_n": args.stage2_n,
    }
    with (output / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, ensure_ascii=False, indent=2)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

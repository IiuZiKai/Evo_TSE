#!/usr/bin/env python3
"""只读统计旧 Emilia manifest 与新版 tar 数据的对应情况。"""

import argparse
import json
from pathlib import Path


def read_jsonl(path):
    with path.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON: {path}:{number}: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"Expected JSON object: {path}:{number}")
            yield number, row


def add_example(items, value):
    if len(items) < 20:
        items.append(value)


def check(train_json, metadata, dataset_root, language="zh", progress_every=1_000_000):
    dataset_root = dataset_root.resolve()
    language = language.lower()
    new_uids = set()
    tar_sizes = {}
    metadata_rows = 0
    duplicate_uids = 0
    invalid_tar = 0
    invalid_examples = []

    print("[1/2] Scanning new metadata...", flush=True)
    for number, row in read_jsonl(metadata):
        if str(row.get("language", "")).lower() != language:
            continue
        metadata_rows += 1
        uid = str(row.get("id", row.get("uid", "")))
        if not uid:
            raise ValueError(f"Missing id/uid: {metadata}:{number}")
        if uid in new_uids:
            duplicate_uids += 1
        else:
            new_uids.add(uid)

        error = None
        required = ("audio_tar", "audio_offset", "audio_length")
        missing_fields = [field for field in required if field not in row]
        tar_path = None
        if missing_fields:
            error = f"missing fields: {missing_fields}"
        else:
            tar_path = Path(str(row["audio_tar"]))
            if not tar_path.is_absolute():
                tar_path = dataset_root / tar_path
            try:
                offset = int(row["audio_offset"])
                length = int(row["audio_length"])
            except (TypeError, ValueError):
                error = "offset/length is not an integer"
            else:
                if tar_path not in tar_sizes:
                    try:
                        tar_sizes[tar_path] = tar_path.stat().st_size
                    except OSError:
                        tar_sizes[tar_path] = None
                tar_size = tar_sizes[tar_path]
                if tar_size is None:
                    error = "tar file is missing"
                elif offset < 0 or length <= 0 or offset + length > tar_size:
                    error = (
                        f"invalid range: offset={offset}, length={length}, "
                        f"tar_size={tar_size}"
                    )
        if error:
            invalid_tar += 1
            add_example(invalid_examples, {
                "uid": uid,
                "tar": str(tar_path) if tar_path else None,
                "error": error,
            })
        if progress_every and metadata_rows % progress_every == 0:
            print(f"  metadata rows: {metadata_rows:,}", flush=True)

    print("[2/2] Scanning legacy train manifest...", flush=True)
    train_rows = 0
    matched = 0
    missing = 0
    legacy_wav_rows = 0
    tar_field_rows = 0
    missing_examples = []

    for number, row in read_jsonl(train_json):
        train_rows += 1
        uid = str(row.get("id", row.get("uid", "")))
        if not uid:
            raise ValueError(f"Missing id/uid: {train_json}:{number}")
        legacy_wav_rows += int("wav" in row)
        tar_field_rows += int(all(
            field in row for field in ("audio_tar", "audio_offset", "audio_length")
        ))
        if uid in new_uids:
            matched += 1
        else:
            missing += 1
            add_example(missing_examples, uid)
        if progress_every and train_rows % progress_every == 0:
            print(
                f"  train={train_rows:,}, matched={matched:,}, missing={missing:,}",
                flush=True,
            )

    return {
        "train_manifest": str(train_json.resolve()),
        "new_metadata": str(metadata.resolve()),
        "dataset_root": str(dataset_root),
        "language": language,
        "new_metadata_rows": metadata_rows,
        "new_unique_uids": len(new_uids),
        "new_duplicate_uids": duplicate_uids,
        "train_rows": train_rows,
        "matched_uids": matched,
        "missing_uids": missing,
        "legacy_wav_rows": legacy_wav_rows,
        "rows_with_tar_fields": tar_field_rows,
        "tar_files_referenced": len(tar_sizes),
        "tar_files_missing": sum(size is None for size in tar_sizes.values()),
        "invalid_tar_references": invalid_tar,
        "missing_uid_examples": missing_examples,
        "invalid_tar_examples": invalid_examples,
        "needs_json_format_change": legacy_wav_rows > 0,
        "all_old_uids_exist": missing == 0,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-json", "--manifest", dest="train_json", type=Path, required=True
    )
    parser.add_argument("--metadata", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--language", default="zh")
    parser.add_argument("--progress-every", type=int, default=1_000_000)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()

    result = check(
        train_json=args.train_json,
        metadata=args.metadata,
        dataset_root=args.dataset_root,
        language=args.language,
        progress_every=args.progress_every,
    )
    output = json.dumps(result, ensure_ascii=False, indent=2)
    print(output)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(output + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

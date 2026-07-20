#!/usr/bin/env python3
"""Copy manifest-referenced Emilia audio to a resumable local byte cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import stat
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm.auto import tqdm


SPLITS = ("train", "valid", "test")


def _manifest_fingerprint(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


def _collect_paths(manifest_dir: Path, source_root: Path) -> tuple[list[Path], str]:
    manifests = [manifest_dir / f"{split}.jsonl" for split in SPLITS]
    missing_manifests = [str(path) for path in manifests if not path.is_file()]
    if missing_manifests:
        raise FileNotFoundError(f"Missing manifests: {missing_manifests}")

    relative_paths = set()
    for manifest in manifests:
        with manifest.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, 1):
                item = json.loads(line)
                raw = Path(str(item["wav"]))
                if raw.is_absolute():
                    try:
                        relative = raw.relative_to(source_root)
                    except ValueError as exc:
                        raise ValueError(
                            f"Audio path outside source root at {manifest}:{line_number}: {raw}"
                        ) from exc
                else:
                    relative = raw
                if relative.is_absolute() or ".." in relative.parts:
                    raise ValueError(
                        f"Unsafe audio path at {manifest}:{line_number}: {relative}"
                    )
                relative_paths.add(relative)
    return sorted(relative_paths, key=lambda path: path.as_posix()), _manifest_fingerprint(manifests)


def _inspect_entry(entry: tuple[Path, Path, Path]):
    relative, source_root, cache_root = entry
    source = source_root / relative
    destination = cache_root / relative
    try:
        source_stat = source.stat()
    except OSError as exc:
        return relative, None, False, str(exc)
    if not stat.S_ISREG(source_stat.st_mode):
        return relative, None, False, "source is not a regular file"
    cached = False
    try:
        cached = destination.is_file() and destination.stat().st_size == source_stat.st_size
    except OSError:
        cached = False
    return relative, source_stat.st_size, cached, None


def _copy_entry(entry: tuple[Path, Path, Path, int]) -> str:
    relative, source_root, cache_root, expected_size = entry
    source = source_root / relative
    destination = cache_root / relative
    try:
        if destination.is_file() and destination.stat().st_size == expected_size:
            return "skipped"
    except OSError:
        pass

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    )
    try:
        shutil.copyfile(source, temporary)
        if temporary.stat().st_size != expected_size:
            raise IOError(f"Copied size mismatch for {source}")
        os.replace(temporary, destination)
        return "copied"
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def cache_audio(
    manifest_dir: Path,
    source_root: Path,
    cache_root: Path,
    workers: int = 16,
    show_progress: bool = True,
) -> dict:
    if workers < 1:
        raise ValueError("workers must be at least 1")
    manifest_dir = manifest_dir.resolve()
    source_root = source_root.resolve()
    cache_root = cache_root.resolve()
    cache_root.mkdir(parents=True, exist_ok=True)

    marker = cache_root / ".complete.json"
    marker.unlink(missing_ok=True)
    relative_paths, fingerprint = _collect_paths(manifest_dir, source_root)
    inspect_entries = [(path, source_root, cache_root) for path in relative_paths]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        inspected = list(tqdm(
            executor.map(_inspect_entry, inspect_entries),
            total=len(inspect_entries),
            desc="Checking cache inputs",
            unit="file",
            dynamic_ncols=True,
            disable=not show_progress,
        ))

    failures = [f"{relative}: {error}" for relative, _, _, error in inspected if error]
    if failures:
        preview = "\n".join(failures[:20])
        raise FileNotFoundError(
            f"{len(failures)} source audio files are unavailable. First failures:\n{preview}"
        )

    total_bytes = sum(size for _, size, _, _ in inspected)
    required_bytes = sum(size for _, size, cached, _ in inspected if not cached)
    free_bytes = shutil.disk_usage(cache_root).free
    if required_bytes > free_bytes:
        raise OSError(
            f"Insufficient cache space: need {required_bytes} bytes, have {free_bytes} bytes"
        )

    copy_entries = [
        (relative, source_root, cache_root, size)
        for relative, size, _, _ in inspected
    ]
    with ThreadPoolExecutor(max_workers=workers) as executor:
        results = list(tqdm(
            executor.map(_copy_entry, copy_entries),
            total=len(copy_entries),
            desc="Caching Emilia audio",
            unit="file",
            dynamic_ncols=True,
            disable=not show_progress,
        ))

    summary = {
        "manifest_fingerprint": fingerprint,
        "manifest_dir": str(manifest_dir),
        "source_root": str(source_root),
        "cache_root": str(cache_root),
        "files": len(relative_paths),
        "total_bytes": total_bytes,
        "copied": results.count("copied"),
        "skipped": results.count("skipped"),
    }
    temporary_marker = marker.with_name(f".{marker.name}.tmp.{os.getpid()}")
    try:
        with temporary_marker.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        os.replace(temporary_marker, marker)
    finally:
        try:
            temporary_marker.unlink()
        except FileNotFoundError:
            pass
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, default=Path("/tmp/emilia-cache"))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--no-progress", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary = cache_audio(
        args.manifest_dir,
        args.source_root,
        args.cache_root,
        workers=args.workers,
        show_progress=not args.no_progress,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

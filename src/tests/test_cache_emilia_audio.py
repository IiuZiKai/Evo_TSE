import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock


SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from data_process.cache_emilia_audio import cache_audio  # noqa: E402


def _write_manifests(manifest_dir, wavs):
    manifest_dir.mkdir(parents=True)
    for index, split in enumerate(("train", "valid", "test")):
        with (manifest_dir / f"{split}.jsonl").open("w", encoding="utf-8") as handle:
            for wav in wavs[index::3]:
                handle.write(json.dumps({"wav": wav}) + "\n")


class CacheEmiliaAudioTest(unittest.TestCase):
    def test_copies_bytes_and_resumes(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source"
            manifests = root / "manifests"
            cache = root / "cache"
            wavs = ["DE/a.mp3", "DE/nested/b.mp3", "DE/c.mp3"]
            for index, wav in enumerate(wavs):
                path = source / wav
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(bytes([index, 0, 255]))
            _write_manifests(manifests, wavs)

            first = cache_audio(manifests, source, cache, workers=2, show_progress=False)
            self.assertEqual(first["copied"], 3)
            self.assertTrue((cache / ".complete.json").is_file())
            for wav in wavs:
                self.assertEqual((source / wav).read_bytes(), (cache / wav).read_bytes())

            second = cache_audio(manifests, source, cache, workers=2, show_progress=False)
            self.assertEqual(second["copied"], 0)
            self.assertEqual(second["skipped"], 3)

    def test_missing_source_leaves_no_completion_marker(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source"
            source.mkdir()
            manifests = root / "manifests"
            cache = root / "cache"
            _write_manifests(manifests, ["DE/missing.mp3"])
            with self.assertRaises(FileNotFoundError):
                cache_audio(manifests, source, cache, workers=2, show_progress=False)
            self.assertFalse((cache / ".complete.json").exists())

    def test_insufficient_space_leaves_no_completion_marker(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "source"
            audio = source / "DE/a.mp3"
            audio.parent.mkdir(parents=True)
            audio.write_bytes(b"audio")
            manifests = root / "manifests"
            cache = root / "cache"
            _write_manifests(manifests, ["DE/a.mp3"])
            disk_usage = type("Usage", (), {"free": 0})()
            with mock.patch(
                "data_process.cache_emilia_audio.shutil.disk_usage",
                return_value=disk_usage,
            ):
                with self.assertRaises(OSError):
                    cache_audio(manifests, source, cache, workers=1, show_progress=False)
            self.assertFalse((cache / ".complete.json").exists())


if __name__ == "__main__":
    unittest.main()

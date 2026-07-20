import importlib.util
import math
import sys
import json
import tempfile
import unittest
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC_DIR))

from data_process.prepare_emilia import (  # noqa: E402
    make_stage1_recipes,
    make_stage2_recipes,
    scan_emilia,
    split_speakers,
)


def _records(num_speakers=20, utterances_per_speaker=12):
    rows = []
    for speaker_index in range(num_speakers):
        speaker = f"ZH_B{speaker_index:05d}_S00000"
        for order in range(utterances_per_speaker):
            rows.append({
                "id": f"{speaker}_W{order:06d}",
                "wav": f"ZH/fake/{speaker}_{order}.mp3",
                "speaker": speaker,
                "language": "zh",
                "duration": 5.0,
                "dnsmos": 4.0,
                "order": order,
            })
    return rows


class PrepareEmiliaTest(unittest.TestCase):
    def test_scan_resolves_language_relative_audio(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            language_dir = root / "ZH"
            audio_dir = language_dir / "ZH_B00000" / "ZH_B00000_S00000" / "mp3"
            audio_dir.mkdir(parents=True)
            manifest = language_dir / "manifests" / "ZH_B00000.jsonl"
            manifest.parent.mkdir()
            with manifest.open("w", encoding="utf-8") as handle:
                for index in range(9):
                    audio = audio_dir / f"ZH_B00000_S00000_W{index:06d}.mp3"
                    audio.touch()
                    handle.write(json.dumps({
                        "id": audio.stem,
                        "wav": audio.relative_to(language_dir).as_posix(),
                        "speaker": "ZH_B00000_S00000",
                        "language": "zh",
                        "duration": 5.0,
                        "dnsmos": 4.0,
                    }) + "\n")
            rows, stats = scan_emilia(
                root, "ZH", 3.0, 4.0, 30.0, 9, show_progress=False
            )
            self.assertEqual(len(rows), 9)
            self.assertEqual(stats["eligible_speakers"], 1)
            self.assertTrue(rows[0]["wav"].startswith("ZH/"))

    def test_parallel_scan_matches_serial_with_rejections(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            language_dir = root / "ZH"
            manifest = language_dir / "nested" / "records.jsonl"
            audio = language_dir / "audio" / "accepted.mp3"
            audio.parent.mkdir(parents=True)
            manifest.parent.mkdir(parents=True)
            audio.write_bytes(b"mp3")
            rows = [
                {
                    "id": "ZH_S00000_W000000", "wav": "audio/accepted.mp3",
                    "speaker": "ZH_S00000", "duration": 5.0, "dnsmos": 4.0,
                },
                {
                    "id": "ZH_S00000_W000000", "wav": "audio/missing.mp3",
                    "speaker": "ZH_S00000", "duration": 1.0, "dnsmos": 1.0,
                },
                {
                    "id": "ZH_S00000_W000001", "wav": "audio/missing.mp3",
                    "speaker": "ZH_S00000", "duration": 5.0, "dnsmos": 4.0,
                },
                {
                    "id": "ZH_S00000_W000002", "wav": "audio/missing.mp3",
                    "speaker": "ZH_S00000", "duration": 1.0, "dnsmos": 4.0,
                },
                {
                    "id": "ZH_S00000_W000003", "wav": "audio/missing.mp3",
                    "speaker": "ZH_S00000", "duration": 5.0, "dnsmos": 1.0,
                },
            ]
            with manifest.open("w", encoding="utf-8") as handle:
                for row in rows:
                    handle.write(json.dumps(row) + "\n")
                handle.write("not-json\n")

            options = (root, "ZH", 3.0, 4.0, 30.0, 1)
            serial = scan_emilia(
                *options, show_progress=False, path_workers=1, path_batch_size=2
            )
            parallel = scan_emilia(
                *options, show_progress=False, path_workers=4, path_batch_size=3
            )
            self.assertEqual(serial, parallel)
            self.assertEqual(parallel[1]["rejected"], {
                "duplicate_id": 1,
                "invalid_json_or_fields": 1,
                "low_dnsmos": 1,
                "missing_audio": 1,
                "speaker_below_min_utterances": 0,
                "too_short": 1,
            })

    def test_split_is_deterministic_and_speaker_disjoint(self):
        rows = _records()
        first = split_speakers(rows, 3407, show_progress=False)
        second = split_speakers(rows, 3407, show_progress=False)
        self.assertEqual(first, second)
        speaker_sets = {
            name: {item["speaker"] for item in items} for name, items in first.items()
        }
        self.assertFalse(speaker_sets["train"] & speaker_sets["valid"])
        self.assertFalse(speaker_sets["train"] & speaker_sets["test"])
        self.assertFalse(speaker_sets["valid"] & speaker_sets["test"])
        self.assertEqual(len(speaker_sets["valid"]), 2)
        self.assertEqual(len(speaker_sets["test"]), 2)

    def test_fixed_recipes_obey_speaker_constraints(self):
        rows = _records()
        by_id = {item["id"]: item for item in rows}
        stage1 = make_stage1_recipes(rows, 10, 3407, 4.0, 3.0)
        stage2 = make_stage2_recipes(rows, 5, 3408, 8, 1.8)
        self.assertEqual(stage1, make_stage1_recipes(rows, 10, 3407, 4.0, 3.0))
        self.assertEqual(stage2, make_stage2_recipes(rows, 5, 3408, 8, 1.8))
        for recipe in stage1:
            target = by_id[recipe["target_id"]]
            aux = by_id[recipe["aux_id"]]
            interferer = by_id[recipe["interferer_id"]]
            self.assertEqual(target["speaker"], aux["speaker"])
            self.assertNotEqual(target["id"], aux["id"])
            self.assertNotEqual(target["speaker"], interferer["speaker"])
        for recipe in stage2:
            self.assertEqual(len(recipe["steps"]), 8)
            self.assertNotIn(recipe["aux_id"], {step["target_id"] for step in recipe["steps"]})
            for step in recipe["steps"]:
                self.assertEqual(by_id[step["target_id"]]["speaker"], recipe["speaker"])
                self.assertNotEqual(
                    by_id[step["interferer_id"]]["speaker"], recipe["speaker"]
                )


@unittest.skipUnless(importlib.util.find_spec("torch"), "torch is not installed")
class OnlineMixTest(unittest.TestCase):
    def test_mix_snr_and_peak(self):
        import torch
        from dataset.emilia import EmiliaTSEDataset

        target = torch.linspace(-0.5, 0.5, 8000)
        interferer = torch.sin(torch.linspace(0.0, 100.0, 8000))
        requested_snr = 3.0
        mixture, scaled_target = EmiliaTSEDataset._mix(target, interferer, requested_snr)
        scaled_interferer = mixture - scaled_target
        measured = 20.0 * math.log10(
            float(scaled_target.square().mean().sqrt())
            / float(scaled_interferer.square().mean().sqrt())
        )
        self.assertAlmostEqual(measured, requested_snr, places=4)
        self.assertLessEqual(float(mixture.abs().max()), 0.990001)


if __name__ == "__main__":
    unittest.main()

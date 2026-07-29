"""Online target-speaker mixtures built from Emilia clean utterances."""

from __future__ import annotations

import io
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset


class RecoverableAudioError(RuntimeError):
    """An individual utterance or crop is unusable but another sample may work."""


def _read_jsonl(path: Path) -> List[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
    if not rows:
        raise ValueError(f"JSONL file is empty: {path}")
    return rows


class _EmiliaBase(Dataset):
    def __init__(
        self,
        emilia_root: str,
        manifest_path: str,
        sample_rate: int,
        samples_per_epoch: int,
        seed: int = 3407,
        recipe_path: Optional[str] = None,
        max_audio_retries: int = 5,
        min_segment_rms: float = 1e-5,
    ) -> None:
        self.root = Path(emilia_root)
        self.manifest_path = Path(manifest_path)
        self.sample_rate = int(sample_rate)
        self.samples_per_epoch = int(samples_per_epoch)
        self.seed = int(seed)
        self.epoch = 0
        self.max_audio_retries = max(int(max_audio_retries), 0)
        self.min_segment_rms = max(float(min_segment_rms), 0.0)

        self.records = _read_jsonl(self.manifest_path)
        self.by_id = {str(item["id"]): item for item in self.records}
        if len(self.by_id) != len(self.records):
            raise ValueError(f"Duplicate utterance IDs in {self.manifest_path}")
        grouped: Dict[str, List[dict]] = defaultdict(list)
        for item in self.records:
            grouped[str(item["speaker"])].append(item)
        for items in grouped.values():
            items.sort(key=lambda row: (int(row.get("order", -1)), str(row["id"])))
        self.by_speaker = dict(grouped)
        self.speakers = sorted(self.by_speaker)
        if len(self.speakers) < 2:
            raise ValueError("Emilia TSE datasets require at least two speakers")

        self.recipes = _read_jsonl(Path(recipe_path)) if recipe_path else None

    def __len__(self) -> int:
        return len(self.recipes) if self.recipes is not None else self.samples_per_epoch

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _rng(self, index: int) -> random.Random:
        return random.Random(self.seed + self.epoch * 1_000_003 + int(index))

    def _path(self, item: dict) -> Path:
        raw = item.get("audio_tar", item.get("wav"))
        if raw is None:
            raise RecoverableAudioError(
                f"Emilia record {item.get('id')} has neither audio_tar nor wav"
            )
        path = Path(str(raw))
        return path if path.is_absolute() else self.root / path

    def _decode(self, item: dict) -> torch.Tensor:
        path = self._path(item)
        if all(
            field in item for field in ("audio_tar", "audio_offset", "audio_length")
        ):
            try:
                import soundfile as sf
                import torchaudio

                offset = int(item["audio_offset"])
                length = int(item["audio_length"])
                if offset < 0 or length <= 0:
                    raise ValueError(f"invalid offset/length: {offset}/{length}")
                with path.open("rb") as handle:
                    handle.seek(offset)
                    payload = handle.read(length)
                if len(payload) != length:
                    raise IOError(
                        f"short tar read: expected={length}, actual={len(payload)}"
                    )
                array, source_rate = sf.read(
                    io.BytesIO(payload), dtype="float32", always_2d=True
                )
                array = np.asarray(array, dtype=np.float32).mean(axis=1)
                waveform = torch.from_numpy(array).to(torch.float32)
                if int(source_rate) != self.sample_rate:
                    waveform = torchaudio.functional.resample(
                        waveform, int(source_rate), self.sample_rate
                    )
                waveform = waveform.contiguous()
                if waveform.numel() == 0 or not bool(torch.isfinite(waveform).all()):
                    raise ValueError("decoded audio is empty or non-finite")
                return waveform
            except Exception as exc:
                raise RecoverableAudioError(
                    f"Failed to decode Emilia tar audio id={item.get('id')} "
                    f"tar={path} offset={item.get('audio_offset')} "
                    f"length={item.get('audio_length')}: {exc}"
                ) from exc

        torchaudio_error = None
        try:
            import torchaudio

            waveform, source_rate = torchaudio.load(str(path))
            waveform = waveform.to(torch.float32)
            if waveform.dim() == 2:
                waveform = waveform.mean(dim=0)
            if int(source_rate) != self.sample_rate:
                waveform = torchaudio.functional.resample(
                    waveform, int(source_rate), self.sample_rate
                )
            waveform = waveform.contiguous()
            if waveform.numel() == 0 or not bool(torch.isfinite(waveform).all()):
                raise RecoverableAudioError(
                    f"Decoded audio is empty or non-finite: {path}"
                )
            return waveform
        except Exception as exc:
            torchaudio_error = exc

        try:
            import librosa

            waveform, _ = librosa.load(str(path), sr=self.sample_rate, mono=True)
            waveform = torch.from_numpy(np.asarray(waveform, dtype=np.float32))
            if waveform.numel() == 0 or not bool(torch.isfinite(waveform).all()):
                raise RecoverableAudioError(
                    f"Decoded audio is empty or non-finite: {path}"
                )
            return waveform
        except Exception as librosa_error:
            raise RecoverableAudioError(
                f"Failed to decode Emilia audio {path}. "
                f"torchaudio error: {torchaudio_error}; librosa error: {librosa_error}"
            ) from librosa_error

    def _segment(
        self,
        item: dict,
        duration: float,
        rng: random.Random,
        offset_seconds: Optional[float] = None,
    ) -> torch.Tensor:
        waveform = self._decode(item)
        length = int(round(duration * self.sample_rate))
        max_offset = max(waveform.numel() - length, 0)
        if offset_seconds is None:
            offset = rng.randint(0, max_offset) if max_offset else 0
        else:
            offset = min(max(int(round(float(offset_seconds) * self.sample_rate)), 0), max_offset)
        segment = waveform[offset:offset + length]
        if segment.numel() < length:
            segment = F.pad(segment, (0, length - segment.numel()))

        def segment_rms(value: torch.Tensor) -> float:
            return float(value.square().mean().sqrt()) if value.numel() else 0.0

        rms = segment_rms(segment)
        if rms < self.min_segment_rms and max_offset > 0:
            # A metadata-clean utterance can still contain a silent crop. Search a
            # small deterministic grid within the same utterance before rejecting it.
            candidate_offsets = {
                int(round(max_offset * step / 15.0)) for step in range(16)
            }
            candidate_offsets.add(offset)
            best_segment = segment
            best_rms = rms
            for candidate_offset in sorted(candidate_offsets):
                candidate = waveform[candidate_offset:candidate_offset + length]
                if candidate.numel() < length:
                    candidate = F.pad(candidate, (0, length - candidate.numel()))
                candidate_rms = segment_rms(candidate)
                if candidate_rms > best_rms:
                    best_segment = candidate
                    best_rms = candidate_rms
            segment, rms = best_segment, best_rms

        if not bool(torch.isfinite(segment).all()) or rms < self.min_segment_rms:
            raise RecoverableAudioError(
                f"No usable non-silent {duration:.3f}s segment in {self._path(item)} "
                f"(best RMS={rms:.3e}, required={self.min_segment_rms:.3e})"
            )
        return segment.to(torch.float32).contiguous()

    def _get_with_retries(self, index: int, builder):
        attempts = 1 if self.recipes is not None else self.max_audio_retries + 1
        failures = []
        for attempt in range(attempts):
            retry_index = int(index) + attempt * 10_000_019
            try:
                return builder(index, self._rng(retry_index))
            except RecoverableAudioError as exc:
                failures.append(str(exc))
        details = " | ".join(failures)
        mode = "fixed recipe" if self.recipes is not None else "training sample"
        raise RuntimeError(
            f"Unable to build Emilia {mode} index={index} after {attempts} "
            f"attempt(s): {details}"
        )

    @staticmethod
    def _mix(target: torch.Tensor, interferer: torch.Tensor, snr_db: float):
        eps = torch.finfo(torch.float32).eps
        target_rms = target.square().mean().sqrt().clamp_min(eps)
        interferer_rms = interferer.square().mean().sqrt().clamp_min(eps)
        interferer_gain = target_rms / (
            interferer_rms * math.pow(10.0, float(snr_db) / 20.0)
        )
        mixture = target + interferer * interferer_gain
        peak = mixture.abs().max()
        scale = min(0.99 / float(peak), 1.0) if float(peak) > 0.0 else 1.0
        if scale < 1.0:
            mixture = mixture * scale
            target = target * scale
        return mixture.contiguous(), target.contiguous()

    def _record(self, utterance_id: str) -> dict:
        try:
            return self.by_id[str(utterance_id)]
        except KeyError as exc:
            raise KeyError(
                f"Recipe utterance {utterance_id!r} is absent from {self.manifest_path}"
            ) from exc

    def _sample_other_speakers(
        self, rng: random.Random, target_speaker: str, count: int
    ) -> List[str]:
        unique = len(self.speakers) - 1 >= count
        selected = []
        selected_set = set()
        while len(selected) < count:
            speaker = rng.choice(self.speakers)
            if speaker == target_speaker or (unique and speaker in selected_set):
                continue
            selected.append(speaker)
            selected_set.add(speaker)
        return selected


class EmiliaTSEDataset(_EmiliaBase):
    """Single-mixture dataset for Stage-I Tar_Model training."""

    def __init__(
        self,
        emilia_root: str,
        manifest_path: str,
        sample_rate: int = 8000,
        duration: float = 4.0,
        aux_duration: float = 3.0,
        snr_db_min: float = -5.0,
        snr_db_max: float = 5.0,
        samples_per_epoch: int = 100000,
        seed: int = 3407,
        recipe_path: Optional[str] = None,
        max_audio_retries: int = 5,
        min_segment_rms: float = 1e-5,
    ) -> None:
        super().__init__(
            emilia_root, manifest_path, sample_rate, samples_per_epoch, seed,
            recipe_path, max_audio_retries, min_segment_rms,
        )
        self.duration = float(duration)
        self.aux_duration = float(aux_duration)
        self.snr_db_min = float(snr_db_min)
        self.snr_db_max = float(snr_db_max)
        eligible = [spk for spk, items in self.by_speaker.items() if len(items) >= 2]
        if len(eligible) != len(self.speakers):
            self.speakers = sorted(eligible)
        if len(self.speakers) < 2:
            raise ValueError("Stage-I requires at least two speakers with two utterances each")

    def __getitem__(self, index: int):
        return self._get_with_retries(index, self._getitem_once)

    def _getitem_once(self, index: int, rng: random.Random):
        recipe = self.recipes[index] if self.recipes is not None else None
        if recipe is None:
            target_speaker = rng.choice(self.speakers)
            target, aux = rng.sample(self.by_speaker[target_speaker], 2)
            interferer_speaker = self._sample_other_speakers(rng, target_speaker, 1)[0]
            interferer = rng.choice(self.by_speaker[interferer_speaker])
            snr_db = rng.uniform(self.snr_db_min, self.snr_db_max)
            target_offset = aux_offset = interferer_offset = None
            sample_id = f"train_stage1_{self.epoch:04d}_{index:08d}"
        else:
            target = self._record(recipe["target_id"])
            aux = self._record(recipe["aux_id"])
            interferer = self._record(recipe["interferer_id"])
            snr_db = float(recipe["snr_db"])
            target_offset = recipe["target_offset"]
            aux_offset = recipe["aux_offset"]
            interferer_offset = recipe["interferer_offset"]
            sample_id = str(recipe["id"])

        target_wav = self._segment(target, self.duration, rng, target_offset)
        interferer_wav = self._segment(interferer, self.duration, rng, interferer_offset)
        aux_wav = self._segment(aux, self.aux_duration, rng, aux_offset)
        mixture, target_wav = self._mix(target_wav, interferer_wav, snr_db)
        source_len = torch.tensor([target_wav.numel()], dtype=torch.long)
        info = {
            "id": sample_id,
            "target_id": str(target["id"]),
            "target_speaker": str(target["speaker"]),
            "aux_id": str(aux["id"]),
            "interferer_id": str(interferer["id"]),
            "interferer_speaker": str(interferer["speaker"]),
            "snr_db": float(snr_db),
        }
        return mixture, target_wav, aux_wav, source_len, info


class EmiliaTSEGroupDataset(_EmiliaBase):
    """Ordered same-target sequences for EvoTSE Stage-II training."""

    def __init__(
        self,
        emilia_root: str,
        manifest_path: str,
        n: int = 8,
        sample_rate: int = 8000,
        duration: float = 1.8,
        snr_db_min: float = -5.0,
        snr_db_max: float = 5.0,
        samples_per_epoch: int = 10000,
        seed: int = 3407,
        recipe_path: Optional[str] = None,
        max_audio_retries: int = 5,
        min_segment_rms: float = 1e-5,
    ) -> None:
        super().__init__(
            emilia_root, manifest_path, sample_rate, samples_per_epoch, seed,
            recipe_path, max_audio_retries, min_segment_rms,
        )
        self.n = int(n)
        self.duration = float(duration)
        self.snr_db_min = float(snr_db_min)
        self.snr_db_max = float(snr_db_max)
        self.speakers = sorted(
            speaker for speaker, items in self.by_speaker.items() if len(items) >= self.n + 1
        )
        if len(self.speakers) < 2:
            raise ValueError(f"Stage-II requires two speakers with at least {self.n + 1} utterances")
        if self.recipes is not None:
            for recipe in self.recipes:
                if len(recipe.get("steps", [])) != self.n:
                    raise ValueError(
                        f"Recipe {recipe.get('id')} has {len(recipe.get('steps', []))} steps, expected {self.n}"
                    )

    def __getitem__(self, index: int):
        return self._get_with_retries(index, self._getitem_once)

    def _getitem_once(self, index: int, rng: random.Random):
        recipe = self.recipes[index] if self.recipes is not None else None
        if recipe is None:
            target_speaker = rng.choice(self.speakers)
            items = self.by_speaker[target_speaker]
            start = rng.randrange(0, len(items) - self.n + 1)
            targets = items[start:start + self.n]
            target_ids = {item["id"] for item in targets}
            aux = rng.choice([item for item in items if item["id"] not in target_ids])
            interferer_speakers = self._sample_other_speakers(
                rng, target_speaker, self.n
            )
            steps = []
            for target, interferer_speaker in zip(targets, interferer_speakers):
                steps.append({
                    "target": target,
                    "interferer": rng.choice(self.by_speaker[interferer_speaker]),
                    "target_offset": None,
                    "interferer_offset": None,
                    "snr_db": rng.uniform(self.snr_db_min, self.snr_db_max),
                })
            aux_offset = None
            sample_id = f"train_stage2_{self.epoch:04d}_{index:08d}"
        else:
            target_speaker = str(recipe["speaker"])
            aux = self._record(recipe["aux_id"])
            aux_offset = recipe["aux_offset"]
            sample_id = str(recipe["id"])
            steps = [{
                "target": self._record(step["target_id"]),
                "interferer": self._record(step["interferer_id"]),
                "target_offset": step["target_offset"],
                "interferer_offset": step["interferer_offset"],
                "snr_db": float(step["snr_db"]),
            } for step in recipe["steps"]]

        aux_wav = self._segment(aux, self.duration, rng, aux_offset)
        mixtures = []
        targets_wav = []
        target_ids = []
        interferer_ids = []
        snrs = []
        for step in steps:
            target_wav = self._segment(
                step["target"], self.duration, rng, step["target_offset"]
            )
            interferer_wav = self._segment(
                step["interferer"], self.duration, rng, step["interferer_offset"]
            )
            mixture, target_wav = self._mix(target_wav, interferer_wav, step["snr_db"])
            mixtures.append(mixture)
            targets_wav.append(target_wav)
            target_ids.append(str(step["target"]["id"]))
            interferer_ids.append(str(step["interferer"]["id"]))
            snrs.append(float(step["snr_db"]))

        mixture = torch.stack(mixtures)
        target = torch.stack(targets_wav)
        source_len = torch.full((self.n,), target.shape[-1], dtype=torch.long)
        info = {
            "id": sample_id,
            "spk_id": target_speaker,
            "aux_id": str(aux["id"]),
            "target_ids": target_ids,
            "interferer_ids": interferer_ids,
            "snr_db": snrs,
        }
        return mixture, target, aux_wav, source_len, info

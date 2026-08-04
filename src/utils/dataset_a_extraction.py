"""Stage-I/Stage-II waveform extraction for DatasetA."""

from __future__ import annotations

import time
from contextlib import nullcontext
from pathlib import Path
from typing import Sequence

import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
import tqdm
from hyperpyyaml import load_hyperpyyaml

from dataset.dataset_a import DatasetAReader, DatasetARecord
from utils.dataset_a_metrics import (
    append_jsonl,
    completed_sample_keys,
    relative_rms_db,
    write_json,
)


SCRIPT_DIR = Path(__file__).resolve().parents[1]


def resolve_path(value: str | Path, config_path: Path | None = None) -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    candidates = [Path.cwd() / path]
    if config_path is not None:
        candidates.append(config_path.parent / path)
    candidates.append(SCRIPT_DIR / path)
    for candidate in candidates:
        if candidate.exists():
            return candidate.resolve()
    return candidates[0].resolve()


def _torch_load(path: Path):
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


def _load_checkpoint(model: torch.nn.Module, path: Path) -> None:
    checkpoint = _torch_load(path)
    state = checkpoint.get(
        "model_state_dict", checkpoint.get("state_dict", checkpoint)
    )
    state = {key.removeprefix("module."): value for key, value in state.items()}
    model.load_state_dict(state, strict=True)


def _autocast(device: torch.device, precision: str):
    if device.type != "cuda" or precision == "no":
        return nullcontext()
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def _write_wav(path: Path, waveform: torch.Tensor, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(
        path,
        waveform.detach().float().cpu().reshape(-1).numpy(),
        sample_rate,
        subtype="FLOAT",
    )


def align_estimate_to_command(
    estimate: torch.Tensor,
    command: torch.Tensor,
    eps: float = 1.0e-8,
) -> tuple[torch.Tensor, float]:
    """Resolve the SI-SNR output-scale ambiguity without a clean target."""
    # Emilia 固定长度配方天然等长；DatasetA 任意长度经过 iSTFT 后可能少几个采样点。
    command_length = command.shape[-1]
    if estimate.shape[-1] < command_length:
        estimate = F.pad(estimate, (0, command_length - estimate.shape[-1]))
    elif estimate.shape[-1] > command_length:
        estimate = estimate[..., :command_length]

    estimate_zm = estimate - estimate.mean(dim=-1, keepdim=True)
    command_zm = command - command.mean(dim=-1, keepdim=True)
    numerator = torch.sum(estimate_zm * command_zm, dim=-1, keepdim=True)
    denominator = torch.sum(estimate_zm.square(), dim=-1, keepdim=True)
    gain = numerator / denominator.clamp_min(eps)
    if not bool(torch.isfinite(gain).all()):
        raise RuntimeError("Non-finite estimate-to-command gain")
    return estimate * gain, float(gain.reshape(-1)[0])


class SpeakerEmbeddingScorer:
    """Compute raw ECAPA cosine scores with the project WeSpeaker model."""

    def __init__(self, model_dir: Path, device: torch.device, speaker=None) -> None:
        if speaker is None:
            from wespeaker.cli.speaker import Speaker

            speaker = Speaker(str(model_dir))
        self.speaker = speaker
        self.device = device
        self.speaker.set_vad(False)
        self.speaker.set_resample_rate(16000)
        self.speaker.set_device(str(device))
        self.speaker.model.eval().requires_grad_(False)

    def embedding(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        pcm = waveform.detach().float().cpu().reshape(1, -1)
        if pcm.shape[-1] < int(0.03 * sample_rate):
            raise ValueError("Waveform is too short for speaker embedding")
        if sample_rate != self.speaker.resample_rate:
            pcm = torchaudio.functional.resample(
                pcm, sample_rate, self.speaker.resample_rate
            )
        features = self.speaker.compute_features(
            pcm, sample_rate=self.speaker.resample_rate, cmn=True
        ).to(self.device)
        with torch.inference_mode():
            embedding = self.speaker.model(features)
            if isinstance(embedding, tuple):
                embedding = embedding[-1]
        return embedding[0].detach()

    def cosine(
        self,
        enrollment: torch.Tensor,
        estimate: torch.Tensor,
        sample_rate: int,
    ) -> float:
        enrollment_embedding = self.embedding(enrollment, sample_rate)
        estimate_embedding = self.embedding(estimate, sample_rate)
        return float(
            F.cosine_similarity(
                enrollment_embedding.unsqueeze(0),
                estimate_embedding.unsqueeze(0),
                dim=-1,
            )[0]
        )


class TSEExtractor:
    """Load one checkpoint and expose a common one-pair inference interface."""

    def __init__(
        self,
        stage: str,
        config_path: Path,
        checkpoint_path: Path,
        device: torch.device,
        mixed_precision: str | None,
        speaker_model_dir: Path,
    ) -> None:
        if stage not in {"stage1", "stage2"}:
            raise ValueError(f"Unsupported stage: {stage}")
        self.stage = stage
        self.device = device
        with config_path.open("r", encoding="utf-8") as stream:
            self.config = load_hyperpyyaml(stream.read())
        self.sample_rate = int(self.config["sample_rate"])
        self.precision = mixed_precision or self.config.get(
            "mixed_precision", "no"
        )
        self.model = self.config["modules"]["masknet"]
        _load_checkpoint(self.model, checkpoint_path)
        self.model.to(device).eval()

        # Stage-II 已经持有 WeSpeaker，复用它可以避免额外占用一份显存。
        self.speaker_scorer = SpeakerEmbeddingScorer(
            speaker_model_dir,
            device,
            speaker=getattr(self.model, "speaker", None),
        )

    def extract(
        self, command: torch.Tensor, enrollment: torch.Tensor
    ) -> torch.Tensor:
        with torch.inference_mode(), _autocast(self.device, self.precision):
            if self.stage == "stage1":
                output = self.model(
                    command.unsqueeze(0).to(self.device),
                    enrollment.unsqueeze(0).to(self.device),
                )
                estimate = output.squeeze(0)
            else:
                # DatasetA 每行都是独立 KWS/CMD 对，Stage-II 必须按 N=1 推理。
                output = self.model(
                    command.unsqueeze(0).unsqueeze(0).to(self.device),
                    enrollment.unsqueeze(0).to(self.device),
                )
                estimate = output["est_list"].squeeze(0).squeeze(0)
        return estimate.detach().float().cpu()


def _record_prefix(record: DatasetARecord) -> dict:
    return {
        "sample_key": record.sample_key,
        "split": record.split,
        "line_number": record.line_number,
        "id": record.item_id,
        "wake_audio": record.wake_audio,
        "wake_text": record.wake_text,
        "command_audio": record.command_audio,
        "reference_text": record.reference_text,
    }


def run_extraction(
    *,
    stage: str,
    config_path: Path,
    checkpoint_path: Path,
    dataset_root: Path,
    output_dir: Path,
    device: str,
    mixed_precision: str | None,
    speaker_model_dir: Path,
    splits: Sequence[str],
    max_samples: int,
    resume: bool,
    overwrite: bool,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    extraction_path = output_dir / "extraction.jsonl"
    failure_path = output_dir / "failures.jsonl"
    if overwrite:
        extraction_path.unlink(missing_ok=True)
        failure_path.unlink(missing_ok=True)
    elif extraction_path.exists() and not resume:
        raise FileExistsError(
            f"{extraction_path} already exists; use --resume or --overwrite"
        )

    reader = DatasetAReader(dataset_root)
    records = list(reader.records(splits))
    if max_samples > 0:
        records = records[:max_samples]
    completed = completed_sample_keys(extraction_path) if resume else set()
    pending = [item for item in records if item.sample_key not in completed]
    if not pending:
        summary = {
            "stage": stage,
            "requested": len(records),
            "processed": 0,
            "resumed": len(completed),
            "failures": 0,
            "extraction": str(extraction_path),
        }
        write_json(output_dir / "extraction_summary.json", summary)
        return summary

    extractor = TSEExtractor(
        stage=stage,
        config_path=config_path,
        checkpoint_path=checkpoint_path,
        device=torch.device(device),
        mixed_precision=mixed_precision,
        speaker_model_dir=speaker_model_dir,
    )
    successes = 0
    failures = 0
    output_mode = "a" if resume and extraction_path.exists() else "w"
    failure_mode = "a" if resume and failure_path.exists() else "w"
    with extraction_path.open(output_mode, encoding="utf-8") as output_stream, \
            failure_path.open(failure_mode, encoding="utf-8") as failure_stream:
        for record in tqdm.tqdm(pending, desc=f"DatasetA {stage} extract"):
            try:
                command, _ = reader.load_audio(
                    record.command_audio, extractor.sample_rate
                )
                enrollment, _ = reader.load_audio(
                    record.wake_audio, extractor.sample_rate
                )
                started = time.perf_counter()
                estimate_raw = extractor.extract(command, enrollment)
                inference_seconds = time.perf_counter() - started
                if estimate_raw.numel() == 0 or not bool(
                    torch.isfinite(estimate_raw).all()
                ):
                    raise RuntimeError("TSE returned an empty or non-finite estimate")

                # SI-SNR 不约束输出的绝对幅度；对齐到识别音频，避免保存时异常放大。
                estimate, estimate_gain = align_estimate_to_command(
                    estimate_raw, command
                )
                energy_db = relative_rms_db(estimate, command)
                try:
                    speaker_cosine = extractor.speaker_scorer.cosine(
                        enrollment, estimate, extractor.sample_rate
                    )
                    embedding_error = None
                except Exception as exc:
                    speaker_cosine = None
                    embedding_error = f"{type(exc).__name__}: {exc}"

                filename = f"{record.line_number:06d}.wav"
                estimate_model_path = (
                    output_dir / "wav8k" / record.split / filename
                )
                estimate_16k_path = (
                    output_dir / "wav16k" / record.split / filename
                )
                _write_wav(estimate_model_path, estimate, extractor.sample_rate)
                estimate_16k = (
                    estimate
                    if extractor.sample_rate == 16000
                    else torchaudio.functional.resample(
                        estimate, extractor.sample_rate, 16000
                    )
                )
                _write_wav(estimate_16k_path, estimate_16k, 16000)

                duration = command.numel() / extractor.sample_rate
                append_jsonl(
                    output_stream,
                    {
                        **_record_prefix(record),
                        "status": "ok",
                        "stage": stage,
                        "config": str(config_path),
                        "checkpoint": str(checkpoint_path),
                        "model_sample_rate": extractor.sample_rate,
                        "estimate_8k": str(estimate_model_path),
                        "estimate_16k": str(estimate_16k_path),
                        "estimate_gain": estimate_gain,
                        "estimate_gain_method": "least_squares_projection_to_command",
                        "relative_rms_db": energy_db,
                        "speaker_cosine": speaker_cosine,
                        "speaker_embedding_error": embedding_error,
                        "command_duration_seconds": duration,
                        "inference_seconds": inference_seconds,
                        "rtf": inference_seconds / max(duration, 1.0e-8),
                    },
                )
                successes += 1
            except Exception as exc:
                append_jsonl(
                    failure_stream,
                    {
                        **_record_prefix(record),
                        "status": "failed",
                        "stage": stage,
                        "error": f"{type(exc).__name__}: {exc}",
                    },
                )
                failures += 1

    summary = {
        "stage": stage,
        "config": str(config_path),
        "checkpoint": str(checkpoint_path),
        "requested": len(records),
        "processed": successes,
        "resumed": len(completed),
        "failures": failures,
        "extraction": str(extraction_path),
    }
    write_json(output_dir / "extraction_summary.json", summary)
    return summary

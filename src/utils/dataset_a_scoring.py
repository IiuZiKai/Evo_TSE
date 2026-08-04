"""NULL decision, SenseVoice ASR and jiwer reporting for DatasetA."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import tqdm

from utils.dataset_a_metrics import (
    append_jsonl,
    clean_sensevoice_text,
    completed_sample_keys,
    heuristic_presence,
    jiwer_cer_summary,
    read_jsonl,
    write_json,
)


class SenseVoiceRecognizer:
    """Load the local SenseVoice checkout and expose stable batch ASR."""

    def __init__(
        self,
        sensevoice_root: Path,
        checkpoint_dir: Path,
        device: str,
    ) -> None:
        model_path = checkpoint_dir / "model.pt"
        incomplete_path = checkpoint_dir / "model.pt.incomplete"
        if not model_path.is_file():
            suffix = (
                f" Download is still incomplete: {incomplete_path}"
                if incomplete_path.exists()
                else ""
            )
            raise FileNotFoundError(f"SenseVoice model not found: {model_path}.{suffix}")

        code_path = sensevoice_root / "model.py"
        if not code_path.is_file():
            raise FileNotFoundError(f"SenseVoice model code not found: {code_path}")
        spec = importlib.util.spec_from_file_location(
            "local_sensevoice_model", code_path
        )
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot import SenseVoice model from {code_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        self.model, self.kwargs = module.SenseVoiceSmall.from_pretrained(
            model=str(checkpoint_dir), device=device
        )
        self.model.eval()

        from funasr.utils.postprocess_utils import rich_transcription_postprocess

        self.rich_postprocess = rich_transcription_postprocess

    def recognize_batch(
        self, audio_paths: list[str], keys: list[str]
    ) -> list[dict]:
        result = self.model.inference(
            data_in=audio_paths,
            key=keys,
            fs=16000,
            language="auto",
            use_itn=False,
            ban_emo_unk=False,
            **self.kwargs,
        )
        rows = result[0]
        if len(rows) != len(audio_paths):
            raise RuntimeError(
                f"SenseVoice returned {len(rows)} rows for {len(audio_paths)} inputs"
            )
        outputs = []
        for row in rows:
            raw_text = str(row.get("text", ""))
            outputs.append(
                {
                    "raw_asr_text": raw_text,
                    "clean_asr_text": clean_sensevoice_text(raw_text),
                    "rich_asr_text": self.rich_postprocess(raw_text),
                }
            )
        return outputs


def _make_score_config(
    extraction_path: Path,
    checkpoint_dir: Path,
    energy_threshold_db: float,
    speaker_threshold: float,
) -> dict:
    return {
        "extraction": str(extraction_path.resolve()),
        "sensevoice_checkpoint": str(checkpoint_dir.resolve()),
        "energy_threshold_db": float(energy_threshold_db),
        "speaker_threshold": float(speaker_threshold),
        "threshold_source": "heuristic_uncalibrated",
        "language": "auto",
        "use_itn": False,
    }


def _validate_resume_config(path: Path, current: dict, resume: bool) -> None:
    if not resume or not path.exists():
        return
    with path.open("r", encoding="utf-8") as stream:
        previous = json.load(stream)
    if previous != current:
        raise ValueError(
            "Cannot resume with changed thresholds or SenseVoice model; "
            "use --overwrite"
        )


def _prediction_base(
    extraction: dict,
    energy_threshold_db: float,
    speaker_threshold: float,
) -> tuple[dict, bool]:
    accepted, reason = heuristic_presence(
        extraction.get("relative_rms_db"),
        extraction.get("speaker_cosine"),
        energy_threshold_db,
        speaker_threshold,
    )
    return {
        **extraction,
        "energy_threshold_db": float(energy_threshold_db),
        "speaker_threshold": float(speaker_threshold),
        "threshold_source": "heuristic_uncalibrated",
        "rejected": not accepted,
        "rejection_reason": reason,
    }, accepted


def _finish_prediction(base: dict, asr: dict | None) -> dict:
    if base["rejected"]:
        predicted_text = None
        asr_fields = {
            "raw_asr_text": None,
            "clean_asr_text": None,
            "rich_asr_text": None,
        }
    else:
        if asr is None:
            raise RuntimeError("Accepted sample has no ASR result")
        asr_fields = asr
        predicted_text = asr["clean_asr_text"]

    sample_cer = None
    if base["split"] == "pos":
        import jiwer

        # 错误拒识必须按空 hypothesis 计入 CER，不能从正类统计中删除。
        hypothesis = "" if predicted_text is None else predicted_text
        sample_cer = float(jiwer.cer(str(base["reference_text"]), hypothesis))
    return {
        **base,
        **asr_fields,
        "predicted_text": predicted_text,
        "sample_cer": sample_cer,
    }


def build_summary(predictions: list[dict], config: dict) -> dict:
    positives = [item for item in predictions if item["split"] == "pos"]
    negatives = [item for item in predictions if item["split"] == "neg"]
    pos_rejected = sum(bool(item["rejected"]) for item in positives)
    neg_rejected = sum(bool(item["rejected"]) for item in negatives)
    rtf_values = [float(item["rtf"]) for item in predictions]
    return {
        **config,
        "samples": len(predictions),
        "pos_samples": len(positives),
        "neg_samples": len(negatives),
        **jiwer_cer_summary(predictions),
        "rr": neg_rejected / len(negatives) if negatives else None,
        "false_accept_rate": (
            1.0 - neg_rejected / len(negatives) if negatives else None
        ),
        "false_reject_rate": (
            pos_rejected / len(positives) if positives else None
        ),
        "accepted_positive_coverage": (
            1.0 - pos_rejected / len(positives) if positives else None
        ),
        "average_tse_rtf": (
            sum(rtf_values) / len(rtf_values) if rtf_values else None
        ),
    }


def _run_asr_with_retry(
    recognizer: SenseVoiceRecognizer,
    accepted: list[dict],
    batch_size: int,
) -> tuple[dict[str, dict], dict[str, str]]:
    results_by_key: dict[str, dict] = {}
    failures: dict[str, str] = {}
    for start in tqdm.trange(0, len(accepted), batch_size, desc="SenseVoice ASR"):
        batch = accepted[start : start + batch_size]
        paths = [item["estimate_16k"] for item in batch]
        keys = [item["sample_key"] for item in batch]
        try:
            rows = recognizer.recognize_batch(paths, keys)
            results_by_key.update(zip(keys, rows))
        except Exception:
            # 批量中单个坏样本不能拖垮全量评测，因此逐条重试并留下日志。
            for item in batch:
                key = item["sample_key"]
                try:
                    row = recognizer.recognize_batch(
                        [item["estimate_16k"]], [key]
                    )[0]
                    results_by_key[key] = row
                except Exception as exc:
                    failures[key] = f"{type(exc).__name__}: {exc}"
    return results_by_key, failures


def run_scoring(
    *,
    extraction_path: Path,
    output_dir: Path,
    sensevoice_root: Path,
    sensevoice_checkpoint: Path,
    device: str,
    energy_threshold_db: float,
    speaker_threshold: float,
    asr_batch_size: int,
    resume: bool,
    overwrite: bool,
) -> dict:
    try:
        import jiwer  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "jiwer is required for scoring; install it with: pip install jiwer"
        ) from exc
    if asr_batch_size <= 0:
        raise ValueError("asr_batch_size must be positive")

    output_dir.mkdir(parents=True, exist_ok=True)
    predictions_path = output_dir / "predictions.jsonl"
    rejected_path = output_dir / "rejected.jsonl"
    failure_path = output_dir / "asr_failures.jsonl"
    score_config_path = output_dir / "score_config.json"
    config = _make_score_config(
        extraction_path,
        sensevoice_checkpoint,
        energy_threshold_db,
        speaker_threshold,
    )
    if overwrite:
        for path in (
            predictions_path,
            rejected_path,
            failure_path,
            score_config_path,
        ):
            path.unlink(missing_ok=True)
    elif predictions_path.exists() and not resume:
        raise FileExistsError(
            f"{predictions_path} already exists; use --resume or --overwrite"
        )
    _validate_resume_config(score_config_path, config, resume)
    write_json(score_config_path, config)

    extraction_records = read_jsonl(extraction_path)
    missing_references = [
        item["sample_key"]
        for item in extraction_records
        if item.get("split") == "pos" and not isinstance(item.get("reference_text"), str)
    ]
    if missing_references:
        raise ValueError(
            "CER scoring requires pos reference_text; first missing sample: "
            f"{missing_references[0]}"
        )
    completed = completed_sample_keys(predictions_path) if resume else set()
    pending = [
        item for item in extraction_records if item["sample_key"] not in completed
    ]
    bases = []
    accepted = []
    for extraction in pending:
        base, is_accepted = _prediction_base(
            extraction, energy_threshold_db, speaker_threshold
        )
        bases.append(base)
        if is_accepted:
            accepted.append(base)

    asr_by_key: dict[str, dict] = {}
    asr_failures: dict[str, str] = {}
    if accepted:
        recognizer = SenseVoiceRecognizer(
            sensevoice_root, sensevoice_checkpoint, device
        )
        asr_by_key, asr_failures = _run_asr_with_retry(
            recognizer, accepted, asr_batch_size
        )

    output_mode = "a" if resume and predictions_path.exists() else "w"
    rejected_mode = "a" if resume and rejected_path.exists() else "w"
    failure_mode = "a" if resume and failure_path.exists() else "w"
    with predictions_path.open(output_mode, encoding="utf-8") as output_stream, \
            rejected_path.open(rejected_mode, encoding="utf-8") as rejected_stream, \
            failure_path.open(failure_mode, encoding="utf-8") as failure_stream:
        for base in bases:
            key = base["sample_key"]
            if key in asr_failures:
                append_jsonl(
                    failure_stream,
                    {"sample_key": key, "error": asr_failures[key]},
                )
                continue
            prediction = _finish_prediction(base, asr_by_key.get(key))
            append_jsonl(output_stream, prediction)
            if prediction["rejected"]:
                append_jsonl(rejected_stream, prediction)

    predictions = read_jsonl(predictions_path)
    summary = build_summary(predictions, config)
    summary.update(
        {
            "extraction_samples": len(extraction_records),
            "scored_samples": len(predictions),
            "asr_failures_this_run": len(asr_failures),
        }
    )
    write_json(output_dir / "summary.json", summary)
    return summary

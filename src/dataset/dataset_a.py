"""DatasetA JSONL parsing and audio loading helpers."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

import torch
import torchaudio


@dataclass(frozen=True)
class DatasetARecord:
    split: str
    line_number: int
    item_id: object
    wake_audio: str
    wake_text: str
    command_audio: str
    reference_text: str | None

    @property
    def sample_key(self) -> str:
        return f"{self.split}:{self.line_number}"


class DatasetAReader:
    """Read DatasetA from its authoritative pos/neg JSONL files."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        if not self.root.is_dir():
            raise FileNotFoundError(f"DatasetA root not found: {self.root}")

    def records(self, splits: Sequence[str]) -> Iterator[DatasetARecord]:
        for split in splits:
            if split not in {"pos", "neg"}:
                raise ValueError(f"Unsupported DatasetA split: {split}")
            index_path = self.root / f"{split}.jsonl"
            with index_path.open("r", encoding="utf-8") as stream:
                for line_number, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    has_reference = "识别文本" in item
                    reference_text = item.get("识别文本")
                    # 盲测索引可以不带标签；若提供标签，则校验官方 pos/neg 语义。
                    if has_reference and split == "pos" and not isinstance(reference_text, str):
                        raise ValueError(f"{index_path}:{line_number} pos label is not text")
                    if has_reference and split == "neg" and reference_text is not None:
                        raise ValueError(f"{index_path}:{line_number} neg label is not null")
                    yield DatasetARecord(
                        split=split,
                        line_number=line_number,
                        item_id=item.get("id"),
                        wake_audio=str(item["唤醒音频"]),
                        wake_text=str(item["唤醒文本"]),
                        command_audio=str(item["识别音频"]),
                        reference_text=reference_text,
                    )

    def resolve_audio(self, relative_path: str) -> Path:
        path = (self.root / relative_path).resolve()
        # JSONL 是唯一可信索引，同时禁止恶意或错误路径越出数据集目录。
        try:
            path.relative_to(self.root)
        except ValueError as exc:
            raise ValueError(f"Audio path escapes DatasetA root: {path}") from exc
        if not path.is_file():
            raise FileNotFoundError(path)
        return path

    def load_audio(
        self, relative_path: str, target_sample_rate: int
    ) -> tuple[torch.Tensor, int]:
        waveform, sample_rate = torchaudio.load(self.resolve_audio(relative_path))
        waveform = waveform.float().mean(dim=0).nan_to_num()
        if sample_rate != target_sample_rate:
            waveform = torchaudio.functional.resample(
                waveform, sample_rate, target_sample_rate
            )
        return waveform.contiguous(), target_sample_rate

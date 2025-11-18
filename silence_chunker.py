"""Utilities for chunking audio by silence before passing to Whisper."""

from __future__ import annotations

import contextlib
import math
import os
import tempfile
from dataclasses import dataclass
from typing import Any, Dict, Iterable, Iterator, List, Sequence, Tuple

from pydub import AudioSegment, silence


@dataclass
class SilenceChunkingConfig:
    """Configuration for splitting audio into non-silent chunks."""

    enabled: bool = True
    min_silence_len: int = 700  # milliseconds
    silence_threshold_offset: float = 16.0  # dB below average loudness
    seek_step: int = 5
    padding_ms: int = 0

    def resolve_threshold(self, audio: AudioSegment) -> float:
        """Calculate an absolute silence threshold for the given audio clip."""
        if math.isfinite(audio.dBFS):
            return audio.dBFS - self.silence_threshold_offset
        # For completely silent audio fall back to a conservative default.
        return -60.0


def _ensure_ranges(ranges: Sequence[Sequence[int]], audio_length: int) -> List[Tuple[int, int]]:
    if not ranges:
        return [(0, audio_length)]
    return [(int(start), int(end)) for start, end in ranges]


def _apply_padding(ranges: Iterable[Tuple[int, int]], padding: int, audio_length: int) -> List[Tuple[int, int]]:
    if padding <= 0:
        return list(ranges)

    padded: List[Tuple[int, int]] = []
    for start, end in ranges:
        start = max(0, start - padding)
        end = min(audio_length, end + padding)
        if padded and start <= padded[-1][1]:
            padded[-1] = (padded[-1][0], max(padded[-1][1], end))
        else:
            padded.append((start, end))
    return padded


def _shift_segment(segment: Dict[str, Any], offset: float) -> Dict[str, Any]:
    shifted = dict(segment)
    for key in ("start", "end"):
        value = segment.get(key)
        if value is None:
            value = 0.0
        shifted[key] = float(value) + offset

    words = segment.get("words")
    if isinstance(words, list):
        shifted_words = []
        for word in words:
            shifted_word = dict(word)
            for key in ("start", "end"):
                value = shifted_word.get(key)
                if value is None:
                    continue
                shifted_word[key] = float(value) + offset
            shifted_words.append(shifted_word)
        shifted["words"] = shifted_words

    return shifted


@contextlib.contextmanager
def _export_chunk(chunk: AudioSegment, suffix: str = ".wav") -> Iterator[str]:
    fd, temp_path = tempfile.mkstemp(suffix=suffix)
    os.close(fd)
    chunk.export(temp_path, format="wav")
    try:
        yield temp_path
    finally:
        with contextlib.suppress(OSError):
            os.remove(temp_path)


def transcribe_with_silence_chunks(
    model: Any,
    audio_path: str | os.PathLike[str],
    transcribe_options: Dict[str, Any],
    chunk_config: SilenceChunkingConfig | None = None,
) -> Dict[str, Any]:
    """
    Transcribe ``audio_path`` using the provided Whisper ``model`` by splitting
    the audio into non-silent regions before passing each chunk to Whisper.
    """

    if chunk_config is None or not chunk_config.enabled:
        return model.transcribe(str(audio_path), **transcribe_options)

    audio = AudioSegment.from_file(audio_path)
    silence_threshold = chunk_config.resolve_threshold(audio)
    ranges = silence.detect_nonsilent(
        audio,
        min_silence_len=chunk_config.min_silence_len,
        silence_thresh=silence_threshold,
        seek_step=chunk_config.seek_step,
    )
    ranges = _ensure_ranges(ranges, len(audio))
    ranges = _apply_padding(ranges, chunk_config.padding_ms, len(audio))

    combined_segments: List[Dict[str, Any]] = []
    combined_text_parts: List[str] = []
    base_metadata: Dict[str, Any] | None = None

    for idx, (start_ms, end_ms) in enumerate(ranges):
        chunk = audio[start_ms:end_ms]
        if len(chunk) == 0:
            continue
        with _export_chunk(chunk) as chunk_path:
            result = model.transcribe(chunk_path, **transcribe_options)
        offset = start_ms / 1000.0
        for segment in result.get("segments", []):
            combined_segments.append(_shift_segment(segment, offset))
        combined_text_parts.append(result.get("text", ""))
        if idx == 0:
            base_metadata = {k: v for k, v in result.items() if k not in {"text", "segments"}}

    combined_segments.sort(key=lambda seg: seg.get("start") or 0.0)
    combined_text = "".join(combined_text_parts).strip()

    final_result: Dict[str, Any] = base_metadata or {}
    final_result["text"] = combined_text
    final_result["segments"] = combined_segments
    return final_result


def build_chunk_config_from_dict(data: Dict[str, Any] | None) -> SilenceChunkingConfig:
    """Helper to construct a ``SilenceChunkingConfig`` from config dictionaries."""
    if not data:
        return SilenceChunkingConfig()

    allowed_keys = {
        "enabled",
        "min_silence_len",
        "silence_threshold_offset",
        "seek_step",
        "padding_ms",
    }
    invalid = sorted(key for key in data if key not in allowed_keys)
    if invalid:
        joined = ", ".join(invalid)
        raise ValueError(f"silence_chunking に未知のキーがあります: {joined}")

    return SilenceChunkingConfig(
        enabled=bool(data.get("enabled", True)),
        min_silence_len=int(data.get("min_silence_len", SilenceChunkingConfig.min_silence_len)),
        silence_threshold_offset=float(
            data.get("silence_threshold_offset", SilenceChunkingConfig.silence_threshold_offset)
        ),
        seek_step=int(data.get("seek_step", SilenceChunkingConfig.seek_step)),
        padding_ms=int(data.get("padding_ms", SilenceChunkingConfig.padding_ms)),
    )


__all__ = [
    "SilenceChunkingConfig",
    "build_chunk_config_from_dict",
    "transcribe_with_silence_chunks",
]

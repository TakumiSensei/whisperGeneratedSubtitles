"""Helpers for preparing Whisper transcribe options."""

from __future__ import annotations

from dataclasses import fields
from typing import Any, Dict, Optional

from whisper.decoding import DecodingOptions

_DECODING_OPTION_NAMES = {field.name for field in fields(DecodingOptions)}
_TRANSCRIBE_ONLY_OPTION_NAMES = {
    "compression_ratio_threshold",
    "logprob_threshold",
    "no_speech_threshold",
    "condition_on_previous_text",
    "initial_prompt",
    "carry_initial_prompt",
    "word_timestamps",
    "prepend_punctuations",
    "append_punctuations",
    "clip_timestamps",
    "hallucination_silence_threshold",
}
_VALID_TRANSCRIBE_OPTION_NAMES = _DECODING_OPTION_NAMES | _TRANSCRIBE_ONLY_OPTION_NAMES


def build_transcribe_options(
    *,
    task: str,
    language: Optional[str],
    base_overrides: Optional[Dict[str, Any]] = None,
    word_timestamps: bool = True,
    initial_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Build a safe set of options for Whisper's ``transcribe`` helper.

    The defaults favor accuracy (beam search, deterministic temperature).
    Unknown options trigger ``ValueError`` so invalid keys are caught early.
    """

    overrides = base_overrides or {}
    invalid_keys = sorted(
        key for key in overrides.keys() if key not in _VALID_TRANSCRIBE_OPTION_NAMES
    )
    if invalid_keys:
        joined = ", ".join(invalid_keys)
        raise ValueError(f"Whisperがサポートしていないオプションが含まれています: {joined}")

    options: Dict[str, Any] = {
        "task": task,
        "temperature": 0.0,
        "beam_size": 5,
        "patience": 1.0,
        "condition_on_previous_text": True,
        "compression_ratio_threshold": 2.4,
        "logprob_threshold": -1.0,
        "no_speech_threshold": 0.6,
        "word_timestamps": word_timestamps,
    }
    if language is not None:
        options["language"] = language
    if initial_prompt:
        options["initial_prompt"] = initial_prompt

    sanitized_overrides = {k: v for k, v in overrides.items() if v is not None}
    sanitized_overrides.pop("task", None)
    sanitized_overrides.pop("language", None)

    options.update(sanitized_overrides)
    return options

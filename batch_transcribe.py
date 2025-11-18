#!/usr/bin/env python3
"""MP3バッチ文字起こしスクリプト"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List

import torch
import whisper
from whisper.utils import get_writer

from silence_chunker import (
    SilenceChunkingConfig,
    build_chunk_config_from_dict,
    transcribe_with_silence_chunks,
)
from whisper_options import build_transcribe_options

SUPPORTED_OUTPUT_FORMATS = {"txt", "srt", "vtt"}
SUPPORTED_TASKS = {"transcribe", "translate"}
LANGUAGE_ALIASES = {
    "japanese": "ja",
    "jpn": "ja",
    "ja": "ja",
}


class ConfigError(Exception):
    """設定ファイルに関する例外"""


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="設定ファイルに基づきフォルダ内のMP3を順次文字起こしします。"
    )
    parser.add_argument(
        "--config",
        default="transcribe_config.json",
        help="設定ファイルへのパス（デフォルト: transcribe_config.json）",
    )
    return parser.parse_args()


def load_config(config_path: Path) -> Dict[str, Any]:
    if not config_path.exists():
        raise ConfigError(f"設定ファイル '{config_path}' が見つかりません。")
    try:
        with config_path.open("r", encoding="utf-8") as fp:
            return json.load(fp)
    except json.JSONDecodeError as exc:
        raise ConfigError(f"設定ファイルのJSON解析に失敗しました: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"設定ファイルを読み込めません: {exc}") from exc


def resolve_path(base_dir: Path, value: str) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = (base_dir / path).resolve()
    return path


def validate_config(config: Dict[str, Any], config_dir: Path) -> Dict[str, Any]:
    required_keys = [
        "model",
        "language",
        "task",
        "device",
        "output_format",
        "output_dir",
        "input_dir",
    ]
    missing = [key for key in required_keys if key not in config]
    if missing:
        raise ConfigError(f"設定ファイルに不足しているキーがあります: {', '.join(missing)}")

    validated: Dict[str, Any] = dict(config)
    output_format = str(config["output_format"]).lower()
    if output_format not in SUPPORTED_OUTPUT_FORMATS:
        raise ConfigError(f"output_format は {', '.join(sorted(SUPPORTED_OUTPUT_FORMATS))} から選択してください。")
    validated["output_format"] = output_format

    task = str(config["task"]).lower()
    if task not in SUPPORTED_TASKS:
        raise ConfigError(f"task は {', '.join(sorted(SUPPORTED_TASKS))} から選択してください。")
    validated["task"] = task

    language_value = str(config["language"]).lower()
    language = LANGUAGE_ALIASES.get(language_value, language_value)
    validated["language"] = language

    input_dir = resolve_path(config_dir, config["input_dir"])
    if not input_dir.exists() or not input_dir.is_dir():
        raise ConfigError(f"input_dir '{input_dir}' が存在しないかディレクトリではありません。")
    validated["input_dir"] = input_dir

    output_dir = resolve_path(config_dir, config["output_dir"])
    validated["output_dir"] = output_dir

    extra_options = config.get("transcribe_options")
    if extra_options is not None and not isinstance(extra_options, dict):
        raise ConfigError("transcribe_options はオブジェクト形式で指定してください。")

    try:
        validated["transcribe_options"] = build_transcribe_options(
            task=validated["task"],
            language=validated["language"],
            word_timestamps=True,
            initial_prompt=config.get("initial_prompt"),
            base_overrides=extra_options,
        )
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc

    try:
        silence_chunking = build_chunk_config_from_dict(config.get("silence_chunking"))
    except ValueError as exc:
        raise ConfigError(str(exc)) from exc
    validated["silence_chunking"] = silence_chunking

    return validated


def collect_mp3_files(input_dir: Path) -> List[Path]:
    files = [path for path in input_dir.iterdir() if path.is_file() and path.suffix.lower() == ".mp3"]
    files.sort()
    return files


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config_dir = config_path.parent

    try:
        raw_config = load_config(config_path)
        config = validate_config(raw_config, config_dir)
    except ConfigError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    mp3_files = collect_mp3_files(config["input_dir"])
    if not mp3_files:
        print(f"[ERROR] input_dir '{config['input_dir']}' にMP3ファイルが存在しません。", file=sys.stderr)
        return 1

    output_dir: Path = config["output_dir"]
    try:
        output_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        print(f"[ERROR] 出力ディレクトリを作成できません: {exc}", file=sys.stderr)
        return 1

    device = str(config["device"]).lower()
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("[WARN] CUDAが利用できないためCPUにフォールバックします。", file=sys.stderr)
        device = "cpu"

    print(
        f"[INFO] モデル: {config['model']} / 言語: {config['language']} / タスク: {config['task']} / デバイス: {device}",
        file=sys.stderr,
    )

    try:
        model = whisper.load_model(config["model"], device=device)
    except Exception as exc:  # pylint: disable=broad-except
        print(f"[ERROR] Whisperモデルのロードに失敗しました: {exc}", file=sys.stderr)
        return 1

    writer = get_writer(config["output_format"], str(output_dir))
    base_transcribe_options: Dict[str, Any] = dict(config["transcribe_options"])  # 安全な精度重視設定

    chunk_config: SilenceChunkingConfig = config["silence_chunking"]

    has_error = False
    for mp3_file in mp3_files:
        start_time = time.time()
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_stem = f"{mp3_file.stem}_{timestamp}"
        output_path = output_dir / f"{output_stem}.{config['output_format']}"
        print(f"[INFO] '{mp3_file.name}' の処理を開始します。", file=sys.stderr)

        try:
            result = transcribe_with_silence_chunks(
                model,
                str(mp3_file),
                base_transcribe_options,
                chunk_config,
            )
            writer(result, output_stem)
            elapsed = time.time() - start_time
            print(f"[SUCCESS] {mp3_file.name} -> {output_path.name} ({elapsed:.2f}秒)")
        except Exception as exc:  # pylint: disable=broad-except
            has_error = True
            print(f"[FAILED] {mp3_file.name}: {exc}", file=sys.stderr)

    return 1 if has_error else 0


if __name__ == "__main__":
    raise SystemExit(main())

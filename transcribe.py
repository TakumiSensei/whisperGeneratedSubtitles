#!/usr/bin/env python3
"""Whisper文字起こしコマンドラインツール."""

from __future__ import annotations

import argparse
import os
import sys
import time
from datetime import datetime
from typing import Dict, List

import torch
import whisper

from silence_chunker import SilenceChunkingConfig, transcribe_with_silence_chunks
from whisper_options import build_transcribe_options


def format_timestamp(seconds: float | None, separator: str = ",") -> str:
    """Whisper互換のHH:MM:SS,mmm表記を生成する."""
    if seconds is None:
        seconds = 0.0
    milliseconds = max(0, int(round(seconds * 1000)))
    hours, remainder = divmod(milliseconds, 3600 * 1000)
    minutes, remainder = divmod(remainder, 60 * 1000)
    seconds, milliseconds = divmod(remainder, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02}{separator}{milliseconds:03}"


def segments_to_srt(segments: List[Dict[str, object]]) -> str:
    """Whisper結果からSRTを生成."""
    lines: List[str] = []
    for idx, segment in enumerate(segments, 1):
        start = format_timestamp(segment.get("start"))
        end = format_timestamp(segment.get("end"))
        text = str(segment.get("text", "")).strip()
        lines.extend([str(idx), f"{start} --> {end}", text, ""])
    return "\n".join(lines).strip() + "\n"


def segments_to_vtt(segments: List[Dict[str, object]]) -> str:
    """Whisper結果からVTTを生成."""
    lines: List[str] = ["WEBVTT", ""]
    for segment in segments:
        start = format_timestamp(segment.get("start"), separator=".")
        end = format_timestamp(segment.get("end"), separator=".")
        text = str(segment.get("text", "")).strip()
        lines.extend([f"{start} --> {end}", text, ""])
    return "\n".join(lines).strip() + "\n"


def render_output(result: Dict[str, object], fmt: str) -> str:
    """指定フォーマットのテキストを返す."""
    segments = result.get("segments", [])
    if fmt == "srt":
        return segments_to_srt(segments)
    if fmt == "vtt":
        return segments_to_vtt(segments)
    return str(result.get("text", "")).strip() + "\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Whisper文字起こしツール")
    parser.add_argument("--file", required=True, help="文字起こしを行う音声ファイルへのパス")
    parser.add_argument(
        "--model",
        default="base",
        choices=["tiny", "base", "small", "medium", "large"],
        help="使用するWhisperモデルサイズ",
    )
    parser.add_argument(
        "--language",
        help="音声の言語（例: ja, en）。指定しない場合は自動検出",
    )
    parser.add_argument(
        "--task",
        default="transcribe",
        choices=["transcribe", "translate"],
        help="transcribe（同言語）かtranslate（英語翻訳）を選択",
    )
    parser.add_argument(
        "--output",
        help="出力テキストファイルのパス。未指定なら自動生成",
    )
    parser.add_argument(
        "--output_format",
        default="srt",
        choices=["txt", "srt", "vtt"],
        help="書き出しフォーマット。デフォルトはsrt",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="利用するデバイス（cuda / cpu）。デフォルトはcuda",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="サンプリング温度。0.0で決定的に動作",
    )
    parser.add_argument(
        "--beam_size",
        type=int,
        default=5,
        help="ビームサーチの幅。0でビームサーチ無効",
    )
    parser.add_argument(
        "--patience",
        type=float,
        default=1.0,
        help="ビームサーチのpatience（1.0で通常設定）",
    )
    parser.add_argument(
        "--initial_prompt",
        help="最初の窓に与えるプロンプト（固有名詞などのヒント）",
    )
    parser.add_argument(
        "--disable_word_timestamps",
        action="store_true",
        help="単語レベルのタイムスタンプ算出を無効化",
    )
    parser.add_argument(
        "--disable_silence_chunking",
        action="store_true",
        help="無音検出によるチャンク分割を無効化します（長時間音声での重複防止機能をオフ）",
    )
    parser.add_argument(
        "--silence_min_len",
        type=int,
        default=700,
        help="無音と判定する最小持続時間(ms)。デフォルト700ms",
    )
    parser.add_argument(
        "--silence_threshold_offset",
        type=float,
        default=16.0,
        help="平均音量から何dB下を無音とみなすかのオフセット（例:16dB）",
    )
    parser.add_argument(
        "--silence_seek_step",
        type=int,
        default=5,
        help="無音検出時のシークステップ(ms)。小さいほど精度向上",
    )
    parser.add_argument(
        "--silence_padding",
        type=int,
        default=0,
        help="チャンク毎に前後へ付与する余白(ms)",
    )
    return parser.parse_args()


def resolve_output_path(default_output: bool, args: argparse.Namespace) -> str | None:
    if default_output:
        base_dir = os.path.dirname(os.path.abspath(__file__))
        output_dir = os.path.join(base_dir, "outputs")
        os.makedirs(output_dir, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        return os.path.join(output_dir, f"{timestamp}.{args.output_format}")
    if args.output:
        return os.path.abspath(args.output)
    return None


def main() -> int:
    args = parse_args()

    if not os.path.exists(args.file):
        print(f"エラー: ファイル '{args.file}' が見つかりません。", file=sys.stderr)
        return 1

    default_output = args.output is None
    output_path = resolve_output_path(default_output, args)

    if output_path:
        if os.path.isdir(output_path):
            print(f"エラー: 出力パス '{output_path}' はディレクトリです。ファイルパスを指定してください。", file=sys.stderr)
            return 1
        output_dir = os.path.dirname(output_path) or "."
        if not os.path.exists(output_dir) and not default_output:
            print(f"エラー: 出力先ディレクトリ '{output_dir}' が存在しません。", file=sys.stderr)
            return 1

    print(f"モデル '{args.model}' をロード中...", file=sys.stderr)
    start_time = time.time()

    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("警告: CUDAが利用できないためCPUにフォールバックします。", file=sys.stderr)
        device = "cpu"
    model = whisper.load_model(args.model, device=device)

    print(f"モデルロード完了 ({time.time() - start_time:.2f}秒)", file=sys.stderr)
    print("文字起こし処理を開始します...", file=sys.stderr)

    transcribe_options = build_transcribe_options(
        task=args.task,
        language=args.language,
        word_timestamps=not args.disable_word_timestamps,
        initial_prompt=args.initial_prompt,
        base_overrides={
            "temperature": args.temperature,
            "beam_size": args.beam_size,
            "patience": args.patience,
        },
    )

    silence_chunk_config = SilenceChunkingConfig(
        enabled=not args.disable_silence_chunking,
        min_silence_len=args.silence_min_len,
        silence_threshold_offset=args.silence_threshold_offset,
        seek_step=args.silence_seek_step,
        padding_ms=args.silence_padding,
    )

    result = transcribe_with_silence_chunks(
        model,
        args.file,
        transcribe_options,
        silence_chunk_config,
    )

    output_content = render_output(result, args.output_format)
    if output_path:
        with open(output_path, "w", encoding="utf-8") as fp:
            fp.write(output_content)
        print(f"文字起こし結果を '{output_path}' に保存しました。", file=sys.stderr)
    else:
        print("\n" + "=" * 80, file=sys.stderr)
        print("文字起こし結果:", file=sys.stderr)
        print("=" * 80, file=sys.stderr)
        print(output_content.rstrip("\n"))

    print(f"\n処理時間: {time.time() - start_time:.2f}秒", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

# Whisper Transcription

OpenAI Whisper を用いて MP3 ファイルをバッチで文字起こし / 翻訳するツール群です。`batch_transcribe.py` は設定ファイルをもとに `inputs/` 配下の MP3 を処理し、タイムスタンプ付きの SRT/VTT/TXT を `outputs/` に保存します。CLI として完結しているため、サーバー不要でローカル GPU/CPU 上で動作します。

## 前提条件
- Python 3.10 以上（推奨）
- `ffmpeg`（`pydub` や `librosa` が内部で使用）
- NVIDIA GPU + CUDA（任意。`device` を `cuda` にした場合のみ必要）

## セットアップ
1. 仮想環境を作成しアクティブ化します。
   ```powershell
   python -m venv venv
   .\venv\Scripts\activate
   ```
   macOS/Linux の場合は `source venv/bin/activate`。
2. 依存パッケージをインストールします。
   ```bash
   pip install -r requirements.txt
   ```
3. 必要であれば `ffmpeg` をパスに通しておきます。

## 使い方
1. `transcribe_config.json` を確認し、下記の内容を必要に応じて変更します。
   - `model`: Whisper モデル名（例: `base`, `large`）。
   - `language`: ISO コードまたは `japanese` などのエイリアス。
   - `task`: `transcribe`（同言語）または `translate`（英訳）。
   - `device`: `cuda`, `cuda:0`, `cpu` など。GPU が無い場合は `cpu` に変更してください。
   - `output_format`: `srt`, `vtt`, `txt` に対応。
   - `input_dir` / `output_dir`: MP3 入力ディレクトリと書き出しディレクトリ。相対パスの場合、設定ファイルの場所を基準に解決されます。
   - `transcribe_options`: Whisper の詳細オプション。`temperature`, `beam_size`, `word_timestamps` などを辞書形式で指定します。`initial_prompt` はトップレベルキーとして追加可能です。
2. 文字起こししたい MP3 ファイルを `inputs/` に配置します。`.mp3` 以外は処理対象外です。
3. 仮想環境が有効になっていることを確認し、次を実行します。
   ```bash
   python batch_transcribe.py --config transcribe_config.json
   ```
   `--config` は省略可能ですが、複数の設定ファイルを使い分けたい場合は任意の JSON パスを指定してください。
4. 出力は `outputs/ファイル名_YYYYmmdd_HHMMSS.<format>` として保存されます。同名ファイルがあってもタイムスタンプ付与で衝突しません。

## コンフィグファイルの取り扱い
- 設定ファイルが存在しない場合や JSON 構文が壊れている場合、スクリプトは直ちにエラーを出して終了します。編集時は JSON Lint 等で検証してください。
- `input_dir` は実行前に実在するディレクトリである必要があります。`output_dir` は存在しない場合でも自動作成されます。
- Whisper の追加オプション（例: `temperature`, `beam_size`）は `transcribe_options` にまとめて記述します。型はオブジェクト（辞書）である必要があります。
- 同じ構成で繰り返し処理したい場合は、JSON を複製し別名で保存したうえで `python batch_transcribe.py --config custom_config.json` のように指定してください。
- リポジトリにはサンプル設定のみを含め、 API キーや個人情報を含む設定は `.gitignore` に追加してコミット対象から除外するようにしてください。

これで、仮想環境を有効にした状態で MP3 を `inputs/` に置き、`python batch_transcribe.py` を実行するだけで一括文字起こしできます。

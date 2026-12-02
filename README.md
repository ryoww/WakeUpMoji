# WakeUpMoji

WakeUpMojiは、ローカルのWhisperモデルで音声・動画を文字起こしするWindows向けデスクトップアプリです。

## 構成

- Tauri 2: デスクトップウィンドウ、権限、Python sidecarの起動
- React + TypeScript + Vite: UI、ドラッグ＆ドロップ、進捗・ログ表示
- Python 3.13 + faster-whisper: FFmpeg前処理、Whisper推論、ファイル出力
- uv: Python依存管理

PythonはPyInstallerで自己完結型のsidecarへ固め、Tauriのインストーラーへ同梱します。TypeScriptとPythonの通信は、標準入力のJSONと標準出力のJSON Linesです。

## 主な機能

- ファイルやフォルダをウィンドウへドラッグ＆ドロップ
- AAC、MP3、WAV、FLAC、M4A、MP4、MOV、MKV、WebMなどをFFmpeg経由で処理
- `E:\WakeUpMoji\models` / `D:\WakeUpMoji\models` のモデルを自動検出
- 日本語向けモデルを含む複数モデルをアプリ内からダウンロード・選択
- `faster-whisper`に加え、Qwen3-ASR（transformers形式）を任意のバックエンドとして選択
- 元ファイルと同じディレクトリへ同名のMarkdownを既定出力
- Markdown、TXT、SRT、VTT、JSON出力
- NVIDIA GPUを自動利用し、利用できないときはCPUへフォールバック
- 会議や講義向けのノイズ軽減・音量正規化
- 複数ファイルの連続処理、進捗表示、キャンセル

## 開発環境

- Windows 10/11
- Node.js 24以上
- Rust 1.84以上
- Python 3.13 / uv
- FFmpeg（`ffmpeg.exe`をPATHに追加）
- モデル保存用のE:またはD:ドライブ

NVIDIA GPUは任意です。GPUを使う場合は、CTranslate2と互換性のあるCUDA/cuDNNランタイムが必要です。

## 初回セットアップ

```powershell
npm install
uv sync --group dev
```

## デスクトップアプリの開発起動

```powershell
npm run desktop:dev
```

このコマンドは先にPython sidecarをビルドしてから、Tauriの開発ウィンドウを起動します。sidecarを作り直す必要がない場合は、次回から`npm run tauri dev`でも起動できます。

## 配布用インストーラー

```powershell
npm run desktop:build
```

MSIとNSISインストーラーを生成します。FFmpegは現状PATH上のものを利用し、インストーラーには同梱しません。

## 使い方

1. 「モデル管理」でモデルとE:またはD:の保存先を選び、ダウンロードします。
2. 音声・動画ファイルまたはフォルダを画面へドロップします。
3. モデル、言語、出力形式、GPU/CPUなどを選択します。
4. 「文字起こしを開始」を押します。

言語で「日本語＋英語」を選ぶと、発話区間ごとに日本語か英語かを判定し、判定した言語で書き起こします。日本語と英語が混ざる録音向けです。Qwen3-ASRでは「日本語＋英語」を指定できないため、言語を自動判定して書き起こします。

公開モデルはHugging Faceへのログインなしでも取得できます。環境変数`HF_TOKEN`、またはプロジェクト直下のGit除外済み`token`ファイルを設定すると、Hugging Face Hubの速度・回数制限が緩和されます。トークンはログへ出力しません。

既定では、たとえば`録音.mp3`と同じフォルダに`録音.md`を作成します。同名出力がある場合は安全のため停止し、「既存ファイルを上書き」を有効にした場合だけ上書きします。

## モデルの手動配置

CTranslate2変換済み`faster-whisper`モデルを、次のどちらかの直下へフォルダ単位で置けます。

```text
E:\WakeUpMoji\models\<モデルフォルダ>\
D:\WakeUpMoji\models\<モデルフォルダ>\
```

フォルダ内に`model.bin`と`config.json`があれば、アプリのモデル一覧に表示されます。

## Qwen3-ASR（任意）

`faster-whisper`に加えて、transformers形式の`Qwen/Qwen3-ASR-1.7B-hf`を文字起こしモデルとして選べます。`config.json`の`model_type`が`qwen3_asr`のフォルダを、上と同じモデル保存先に置くと一覧に表示されます。アプリの「モデル管理」からもダウンロードできます。

このモデルはCTranslate2ではなくPyTorchで動くため、torch（約2.9GB）が必要です。sidecarのexeへ同梱すると起動のたびに巨大な展開が発生するので、**torchは別のPythonランタイムに隔離しています。** 次のスクリプトで用意してください。

```powershell
.\scripts\setup-qwen-runtime.ps1
```

スクリプトは動作確認済みのバージョンに固定してインストールします。途中で失敗した場合は、同じスクリプトを再実行すれば続きから直せます。

既定では、モデル保存先の隣（`E:\WakeUpMoji\runtime\.venv`など）に作成し、sidecarが自動で見つけます。別の場所に置いた場合は、環境変数`WAKEUPMOJI_QWEN_PYTHON`にその`python.exe`のパスを設定してください。ランタイムが無い状態でQwenモデルを選ぶと、用意の手順を示して停止します。

Qwen3-ASRはWhisperと違いタイムスタンプを返しません。SRTやVTTの時刻は、Silero VADで検出した発話区間の境界から作ります。そのため時刻の粒度は単語単位ではなく発話区間単位です。

## MCP サーバー

MCP クライアント（Claude Code など）から、文字起こしの依頼、進捗の確認、キャンセル、結果の読み取りができます。文字起こし本体は、アプリと同じ`wakeupmoji.cli transcribe`を子プロセスとして起動して行います。

起動します（標準入出力でMCPクライアントと通信します）。

```powershell
uv run wakeupmoji-mcp
```

Claude Codeへの登録例です。`<このリポジトリのパス>`は自分の環境のパスに置き換えてください。

```powershell
claude mcp add wakeupmoji -- uv --directory <このリポジトリのパス> run wakeupmoji-mcp
```

提供するツール:

| ツール | 内容 |
|---|---|
| `list_models` | 利用できるモデル、モデルの検索先、Qwen用ランタイムの場所を返します。 |
| `start_transcription` | ファイルまたはフォルダの文字起こしを開始し、完了を待たずに`job_id`を返します。`language`は`ja`（既定）、`en`、`ja+en`（日本語と英語が混ざる録音向け）、`auto`などを指定できます。 |
| `get_job` | ジョブの状態、進捗、出力ファイル、ログの末尾を返します。`job_id`を省略すると全ジョブの一覧を返します。 |
| `cancel_job` | ジョブをキャンセルします。待機中なら取り消し、実行中なら停止を待ちます。 |
| `read_transcript` | 出力された文字起こしファイルを読みます。長い場合は`next_offset`を`offset`に渡して続きを読みます。 |

注意点:

- ジョブは1件ずつ順に処理します。複数依頼すると、後のものは待ち行列に入ります。2時間の録音で6〜12分ほどかかるため、`get_job`で30〜60秒おきに確認してください。
- `output_dir`を省略すると、出力は元のファイルと同じフォルダに保存されます。指定するフォルダは事前に存在している必要があります（自動では作りません）。
- `read_transcript`で読めるのは、このサーバーが起動してから実行したジョブの出力ファイルだけです。それ以外のパスはエラーになります。サーバーを再起動するとジョブの記録は消えるため、再起動前の出力は読めなくなります。
- MCPサーバーが終了すると、実行中の文字起こしも停止します。

## テストと検証

```powershell
uv run pytest
npm test
npm run build
cargo check --manifest-path src-tauri\Cargo.toml
```

Python sidecar単体のモデル検出確認:

```powershell
uv run python -m wakeupmoji.cli list-models
```

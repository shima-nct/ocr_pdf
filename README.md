# Ocr-Pdf

`ocr_pdf` は、PDF を OCR 付き検索可能 PDF に変換する Windows 向け CLI ツールです。

## Author

- shima-nct

## 処理フロー

1. Python の `pypdfium2` で PDF をページ画像（JPEG）に変換
2. `ndlocr-lite` で OCR（JSON 出力）
3. Python（`Pillow` + `reportlab`）で検索可能ページ PDF を生成
4. `pdftk` でページ PDF を結合

## 配布方針

- GitHub リポジトリは Public
- PyPI には登録しない
- `uv tool install --from git+https://...` でインストール
- バージョンタグは `vX.Y`（例: `v0.1`）

## 前提要件

- Windows
- Python 3.10+
- `uv`
- `pdftk`
- 傾き補正を使う場合: `ImageMagick (magick)`

`pypdfium2` / `Pillow` / `reportlab` は `ocr_pdf` インストール時に自動導入されます。

## インストール

初回インストール（例: `v0.1`）:

```powershell
uv tool install --from "git+https://github.com/shima-nct/Ocr-Pdf.git@v0.1" ocr_pdf
```

更新（例: `v0.2`）:

```powershell
uv tool install --reinstall --from "git+https://github.com/shima-nct/Ocr-Pdf.git@v0.2" ocr_pdf
```

アンインストール:

```powershell
uv tool uninstall ocr_pdf
```

## uv sync でのセットアップ（リポジトリ開発時）

CPU構成:

```powershell
uv sync
```

CPU provider（onnxruntime）を追加する場合:

```powershell
uv sync --extra onnxruntime
```

CUDA構成（任意）:

```powershell
uv sync --extra cuda
```

`uv sync --extra onnxruntime` は `onnxruntime`（CPU）を追加導入します。
`uv sync --extra cuda` は `onnxruntime-gpu`（CUDA）を追加導入します（いずれも `ocr_pdf` 実行環境向け）。
`ndlocr-lite` を `uv tool install` で別環境に入れている場合は、必要に応じて `--install-cuda-provider` も併用してください。

注意:
- `uv sync --extra ...` はプロジェクトの `.venv` だけを更新します。
- `uv tool install ndlocr-lite` の環境（`~/.uv-tools-local/ndlocr-lite`）は自動では更新されません。
- そのため、`ndlocr-lite` 側に CUDA provider を入れるには次を実行します。

```powershell
uv run ocr_pdf --install-cuda-provider "<入力PDF>" --resume
```

InputPath なしで導入だけ行う場合:

```powershell
uv run ocr_pdf --install-cuda-provider-only --device cuda
```

## 使い方

```powershell
ocr_pdf [InputPath] [OutputPath] [-r|--render-scale <1.0-8.0>] [-d|--device <cpu|cuda>] [-i|--install-cuda-provider] [-o|--install-cuda-provider-only] [-a|--auto-deskew] [-t|--deskew-threshold <0.1-100.0>] [-u|--resume] [-w|--work-dir <path>] [-s|--state-file <path>] [-k|--keep-work-dir]
```

- `InputPath`: 必須（`--install-cuda-provider-only` 指定時を除く）
- `OutputPath`: 省略可（未指定時は `*_ocr.pdf`）
- `-r`, `--render-scale`: 既定 `2.0`
- `-d`, `--device`: OCR実行デバイス（既定 `cpu`）
- `-i`, `--install-cuda-provider`: `ndlocr-lite` 環境へ `onnxruntime-gpu` を導入（任意）
- `-o`, `--install-cuda-provider-only`: provider導入だけ実行して終了（この場合は InputPath 不要）
- `-a`, `--auto-deskew`: 指定時のみ傾き補正
- `-t`, `--deskew-threshold`: 既定 `40.0`
- `-u`, `--resume`: 既存の状態ファイルを使って再開（状態ファイル内ジャーナルに基づきページ単位で未完了分のみ再実行）
- `-w`, `--work-dir`: 作業ディレクトリを明示指定
- `-s`, `--state-file`: 状態ファイルのパスを明示指定
- `-k`, `--keep-work-dir`: 完了後も作業ディレクトリを削除しない

例:

```powershell
ocr_pdf ".\sample.pdf"
ocr_pdf ".\sample.pdf" -d cuda
ocr_pdf ".\sample.pdf" -d cuda -i
ocr_pdf -o -d cuda
ocr_pdf ".\sample.pdf" ".\sample_ocr.pdf" -r 3.0
ocr_pdf ".\sample.pdf" -a -t 30
ocr_pdf "\\server\share\input.pdf" "\\server\share\output_ocr.pdf"
```

UNC パス指定時は、内部でローカル一時領域に退避して処理します。

再開例:

```powershell
# 1回目（通常実行）
ocr_pdf ".\large.pdf" ".\large_ocr.pdf" -a -d cuda

# 中断後に再開
ocr_pdf ".\large.pdf" ".\large_ocr.pdf" -a -d cuda -u
```

状態ファイルの既定値は `出力PDFパス + ".ocr_pdf.state.json"`、ログは `状態ファイル + ".log"` です。

## 補足

- `ndlocr-lite` が見つからない場合、`uv tool install ndlocr-lite` を自動実行します。
- `--install-cuda-provider` は `ndlocr-lite` の実行環境に対してのみ実施されます。
- `--install-cuda-provider-only` は PDF変換処理を行わず導入だけで終了します。
- `uv sync --extra cuda` でも CUDA 用ランタイムを導入できます（開発環境向け）。
- 処理途中で失敗・中断した場合、状態ファイルと作業ディレクトリを保持します。
- `--resume` では、画像化・傾き補正・OCR・ページPDF生成をページ単位で再開します。
- 再開判定は成果物ファイルの有無ではなく、状態ファイル内のジャーナル記録を使用します。
- 正常完了時は既定で作業ディレクトリを削除します（`--keep-work-dir` 指定時は保持）。

## トラブルシュート

- `コマンド 'pdftk' が見つかりません`
  - `pdftk` をインストールして PATH を設定
- `コマンド 'ndlocr-lite' が見つかりません ...`
  - `uv` の PATH 設定を確認
  - 手動で `uv tool install ndlocr-lite`
- `PDF画像化に必要なPythonモジュール 'pypdfium2' の読み込みに失敗しました`
  - `uv tool install --reinstall --from "git+https://github.com/shima-nct/Ocr-Pdf.git@<tag>" ocr_pdf`
- `検索可能PDF生成に必要なPythonモジュールの読み込みに失敗`
  - `uv tool install --reinstall --from "git+https://github.com/shima-nct/Ocr-Pdf.git@<tag>" ocr_pdf`
- `--resume が指定されましたが、状態ファイルが見つかりません`
  - `--state-file` 指定が誤っていないか確認
  - 先に通常実行で状態ファイルを作成
- `ndlocr-liteの実行でエラーが発生しました`（`-d cuda` 利用時）
  - CUDA対応PyTorch/CUDA環境を確認
  - 動作しない場合は `-d cpu` で実行
- `onnxruntime-gpu のインストールに失敗しました`
  - Pythonバージョンと `onnxruntime-gpu` 対応状況を確認
  - ネットワーク/プロキシ設定を確認

## 開発者向け

ローカルディレクトリからインストール:

```powershell
uv tool install --from . ocr_pdf
```

## ライセンス

MIT License。詳細は [LICENSE](./LICENSE) を参照してください。

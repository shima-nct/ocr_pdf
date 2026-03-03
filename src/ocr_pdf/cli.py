from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Callable


def _is_unc_path(path: str) -> bool:
    return path.startswith("\\\\")


def _which_any(names: list[str]) -> str | None:
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    return None


def _now_str() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _append_log(log_file: str, message: str) -> None:
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as wf:
        wf.write(f"[{_now_str()}] {message}\n")


def _run_external(
    executable: str,
    args: list[str],
    error_prefix: str,
    *,
    capture_output: bool = False,
    env: dict[str, str] | None = None,
) -> str:
    cmd = [executable, *args]
    if capture_output:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="ignore",
            env=env,
        )
        if completed.returncode != 0:
            raise RuntimeError(f"{error_prefix} (exit code: {completed.returncode})")
        return completed.stdout

    completed = subprocess.run(cmd, env=env)
    if completed.returncode != 0:
        raise RuntimeError(f"{error_prefix} (exit code: {completed.returncode})")
    return ""


def _cuda_version_key(name: str) -> tuple[int, int]:
    match = re.fullmatch(r"v(\d+)\.(\d+)", name, flags=re.IGNORECASE)
    if not match:
        return (0, 0)
    return (int(match.group(1)), int(match.group(2)))


def _collect_cuda_bin_candidates() -> list[Path]:
    candidates: list[Path] = []

    cuda_path = os.environ.get("CUDA_PATH", "")
    if cuda_path:
        candidates.append(Path(cuda_path) / "bin")

    toolkit_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
    if toolkit_root.is_dir():
        version_dirs = [
            path
            for path in toolkit_root.iterdir()
            if path.is_dir() and re.fullmatch(r"v\d+\.\d+", path.name, flags=re.IGNORECASE)
        ]
        version_dirs.sort(key=lambda path: _cuda_version_key(path.name), reverse=True)
        for version_dir in version_dirs:
            candidates.append(version_dir / "bin")

    unique_candidates: list[Path] = []
    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate).lower()
        if key in seen:
            continue
        seen.add(key)
        if candidate.is_dir():
            unique_candidates.append(candidate)
    return unique_candidates


def _build_cuda_runtime_env(log: Callable[[str], None] | None = None) -> dict[str, str]:
    env = os.environ.copy()
    path_value = env.get("PATH", "")
    path_entries = [entry for entry in path_value.split(os.pathsep) if entry]
    existing = {entry.lower() for entry in path_entries}

    added_entries: list[str] = []
    for bin_dir in _collect_cuda_bin_candidates():
        entry = str(bin_dir)
        if entry.lower() in existing:
            continue
        added_entries.append(entry)
        existing.add(entry.lower())

    if added_entries:
        env["PATH"] = os.pathsep.join([*added_entries, *path_entries]) if path_entries else os.pathsep.join(added_entries)
        if log:
            log(f"CUDAランタイムのPATHを補完しました: {', '.join(added_entries)}")

    return env


def _page_stem(page_no: int) -> str:
    return f"page_{page_no:04d}"


def _parse_page_journal(value: object, total_pages: int) -> set[int]:
    pages: set[int] = set()
    if not isinstance(value, list):
        return pages
    for item in value:
        try:
            page_no = int(item)
        except Exception:
            continue
        if 1 <= page_no <= total_pages:
            pages.add(page_no)
    return pages


def _dump_page_journal(pages: set[int]) -> list[int]:
    return sorted(pages)


def _ensure_ndlocr_lite_path() -> str:
    ndlocr = _which_any(["ndlocr-lite", "ndlocr-lite.exe"])
    if ndlocr:
        return ndlocr

    uv = _which_any(["uv", "uv.exe"])
    if not uv:
        raise RuntimeError(
            "コマンド 'ndlocr-lite' が見つかりません。さらに自動インストールに必要な 'uv' も見つかりません。"
            "先に uv をインストールしPATH設定を確認してください。"
        )

    print("ndlocr-lite が見つからないため、uv でインストールします...")
    _run_external(
        uv,
        ["tool", "install", "ndlocr-lite"],
        "uv による ndlocr-lite インストールに失敗しました",
    )

    ndlocr = _which_any(["ndlocr-lite", "ndlocr-lite.exe"])
    if ndlocr:
        return ndlocr

    raise RuntimeError(
        "uvでndlocr-liteをインストールしましたが、コマンド解決に失敗しました。"
        "ターミナルを再起動し、PATH設定を確認してください。"
    )


def _get_ndlocr_python_path(ndlocr_executable: str) -> str | None:
    ndlocr_path = Path(ndlocr_executable).resolve()
    ndlocr_dir = ndlocr_path.parent

    candidates: list[Path] = []
    candidates.append(ndlocr_dir / "python.exe")

    # uv shim (%USERPROFILE%\.local\bin\ndlocr-lite.exe) からツール実体へたどる
    if ndlocr_dir.name.lower() == "bin" and ndlocr_dir.parent.name.lower() == ".local":
        user_root = ndlocr_dir.parent.parent
        candidates.append(user_root / ".uv-tools-local" / "ndlocr-lite" / "Scripts" / "python.exe")

    user_profile = os.environ.get("USERPROFILE", "")
    if user_profile:
        candidates.append(Path(user_profile) / ".uv-tools-local" / "ndlocr-lite" / "Scripts" / "python.exe")

    seen: set[str] = set()
    for path in candidates:
        key = str(path).lower()
        if key in seen:
            continue
        seen.add(key)
        if path.is_file():
            return str(path)
    return None


def _ensure_cuda_provider_for_ndlocr(ndlocr_executable: str, log: Callable[[str], None]) -> None:
    ndlocr_python = _get_ndlocr_python_path(ndlocr_executable)
    if not ndlocr_python:
        raise RuntimeError(
            "CUDAプロバイダ導入用に ndlocr-lite 実行環境の python.exe を特定できませんでした。"
        )

    log("onnxruntime-gpu を ndlocr-lite 実行環境へインストールしています...")
    uv = _which_any(["uv", "uv.exe"])
    if uv:
        _run_external(
            uv,
            ["pip", "install", "--python", ndlocr_python, "--upgrade", "--reinstall", "onnxruntime-gpu"],
            "onnxruntime-gpu のインストールに失敗しました",
        )
    else:
        _run_external(
            ndlocr_python,
            ["-m", "pip", "install", "--upgrade", "--force-reinstall", "onnxruntime-gpu"],
            "onnxruntime-gpu のインストールに失敗しました",
        )

    provider_env = _build_cuda_runtime_env(log)
    providers_raw = _run_external(
        ndlocr_python,
        ["-c", "import onnxruntime as ort; print(','.join(ort.get_available_providers()))"],
        "onnxruntime provider の確認に失敗しました",
        capture_output=True,
        env=provider_env,
    )
    providers = providers_raw.strip()
    log(f"onnxruntime available providers: {providers}")

    if "CUDAExecutionProvider" not in providers:
        log("警告: CUDAExecutionProvider が有効化されていません。CUDAランタイム設定を確認してください。")
    else:
        log("CUDAExecutionProvider が利用可能です。")


def _invoke_pdfium_render(
    input_pdf: str,
    output_dir: str,
    scale: float,
    total_pages: int,
    done_pages: set[int],
    mark_done: Callable[[int], None],
    log: Callable[[str], None] | None = None,
) -> None:
    try:
        import pypdfium2 as pdfium
    except Exception as exc:
        raise RuntimeError(
            f"PDF画像化に必要なPythonモジュール 'pypdfium2' の読み込みに失敗しました: {exc}"
        ) from exc

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    try:
        pdf = pdfium.PdfDocument(input_pdf)
    except Exception as exc:
        raise RuntimeError(f"PDF画像化対象ファイルの読み込みに失敗しました: {exc}") from exc

    total = len(pdf)
    if total_pages > 0 and total != total_pages:
        raise RuntimeError(
            f"PDFのページ数が状態ファイルと一致しません。state={total_pages}, actual={total}"
        )

    rendered_pages = 0
    reused_pages = 0
    try:
        for index in range(total):
            page_no = index + 1
            if page_no == 1 or page_no % 25 == 0 or page_no == total:
                msg = f" - PDF画像化: {page_no}/{total}"
                print(msg)
                if log:
                    log(msg)

            if page_no in done_pages:
                reused_pages += 1
                continue

            output_path = out_root / f"{_page_stem(page_no)}.jpg"
            page = pdf[index]
            bitmap = None
            pil_image = None
            try:
                bitmap = page.render(scale=scale)
                pil_image = bitmap.to_pil()
                pil_image.save(output_path, format="JPEG", quality=95)
                rendered_pages += 1
                mark_done(page_no)
            except Exception as exc:
                raise RuntimeError(f"PDF画像化でエラーが発生しました (page={page_no}): {exc}") from exc
            finally:
                page.close()
                if pil_image is not None:
                    pil_image.close()
                if bitmap is not None and hasattr(bitmap, "close"):
                    bitmap.close()
    finally:
        pdf.close()

    summary = f" - PDF画像化サマリ: 新規={rendered_pages}, 再利用={reused_pages}, 合計={total}"
    print(summary)
    if log:
        log(summary)


def _invoke_image_deskew(
    magick_exe: str,
    image_dir: str,
    threshold_percent: float,
    total_pages: int,
    done_pages: set[int],
    mark_done: Callable[[int], None],
    log: Callable[[str], None] | None = None,
) -> None:
    if total_pages <= 0:
        raise RuntimeError("傾き補正対象の画像が見つかりませんでした。")

    threshold_arg = f"{threshold_percent}%"
    total = total_pages
    processed = 0
    reused = 0
    image_root = Path(image_dir)
    for page_no in range(1, total + 1):
        if page_no == 1 or page_no % 25 == 0 or page_no == total:
            msg = f" - 傾き補正: {page_no}/{total}"
            print(msg)
            if log:
                log(msg)

        if page_no in done_pages:
            reused += 1
            continue

        image = image_root / f"{_page_stem(page_no)}.jpg"
        if not image.is_file():
            raise RuntimeError(f"傾き補正対象画像が見つかりません: {image.name}")

        temp_path = image.with_name(image.stem + ".deskew_tmp.jpg")
        try:
            _run_external(
                magick_exe,
                [str(image), "-deskew", threshold_arg, "-quality", "100", str(temp_path)],
                "画像傾き補正でエラーが発生しました",
            )
            os.replace(temp_path, image)
            mark_done(page_no)
            processed += 1
        finally:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)

    summary = f" - 傾き補正サマリ: 新規={processed}, 再利用={reused}, 合計={total}"
    print(summary)
    if log:
        log(summary)


def _invoke_ndlocr_for_missing_pages(
    ndlocr_executable: str,
    image_dir: str,
    ocr_dir: str,
    device: str,
    pending_dir: str,
    total_pages: int,
    done_pages: set[int],
    mark_done: Callable[[int], None],
    log: Callable[[str], None] | None = None,
) -> None:
    if total_pages <= 0:
        raise RuntimeError("OCR対象の画像が見つかりませんでした。")

    image_root = Path(image_dir)
    missing_pages: list[int] = []
    reused = 0
    for page_no in range(1, total_pages + 1):
        if page_no in done_pages:
            reused += 1
        else:
            missing_pages.append(page_no)

    if not missing_pages:
        summary = f" - OCRサマリ: 新規=0, 再利用={reused}, 合計={total_pages}"
        print(summary)
        if log:
            log(summary)
        return

    pending_root = Path(pending_dir)
    if pending_root.exists():
        shutil.rmtree(pending_root, ignore_errors=True)
    pending_root.mkdir(parents=True, exist_ok=True)

    total_missing = len(missing_pages)
    for index, page_no in enumerate(missing_pages, start=1):
        if index == 1 or index % 25 == 0 or index == total_missing:
            msg = f" - OCR入力準備: {index}/{total_missing}"
            print(msg)
            if log:
                log(msg)
        image_name = f"{_page_stem(page_no)}.jpg"
        image_path = image_root / image_name
        if not image_path.is_file():
            raise RuntimeError(f"OCR対象画像が見つかりません: {image_name}")
        shutil.copy2(image_path, pending_root / image_name)

    ndlocr_env = _build_cuda_runtime_env(log) if device == "cuda" else None
    _run_external(
        ndlocr_executable,
        ["--sourcedir", str(pending_root), "--output", ocr_dir, "--device", device],
        "ndlocr-liteの実行でエラーが発生しました",
        env=ndlocr_env,
    )

    for page_no in missing_pages:
        mark_done(page_no)

    shutil.rmtree(pending_root, ignore_errors=True)
    summary = f" - OCRサマリ: 新規={total_missing}, 再利用={reused}, 合計={total_pages}"
    print(summary)
    if log:
        log(summary)


def _load_ndlocr_rows(json_path: Path) -> list[dict]:
    if not json_path.is_file():
        return []

    try:
        with json_path.open("r", encoding="utf-8") as rf:
            data = json.load(rf)
    except Exception:
        return []

    contents = data.get("contents")
    if not isinstance(contents, list) or not contents:
        return []

    first = contents[0]
    if isinstance(first, list):
        return [row for row in first if isinstance(row, dict)]
    return []


def _create_searchable_page_pdfs(
    image_dir: str,
    ocr_dir: str,
    page_pdf_dir: str,
    total_pages: int,
    done_pages: set[int],
    mark_done: Callable[[int], None],
    log: Callable[[str], None] | None = None,
) -> None:
    try:
        from PIL import Image
        from reportlab.lib.colors import blue
        from reportlab.lib.utils import ImageReader
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.cidfonts import UnicodeCIDFont
        from reportlab.pdfgen import canvas
    except Exception as exc:
        raise RuntimeError(f"検索可能PDF生成に必要なPythonモジュールの読み込みに失敗しました: {exc}") from exc

    if total_pages <= 0:
        raise RuntimeError("検索可能PDF生成対象の画像が見つかりませんでした。")

    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiMin-W3", isVertical=True))
    pdfmetrics.registerFont(UnicodeCIDFont("HeiseiKakuGo-W5", isVertical=False))

    ocr_root = Path(ocr_dir)
    out_root = Path(page_pdf_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    total = total_pages
    generated = 0
    reused = 0
    image_root = Path(image_dir)
    for page_no in range(1, total + 1):
        if page_no == 1 or page_no % 25 == 0 or page_no == total:
            msg = f" - ページPDF生成: {page_no}/{total}"
            print(msg)
            if log:
                log(msg)

        if page_no in done_pages:
            reused += 1
            continue

        stem = _page_stem(page_no)
        image_path = image_root / f"{stem}.jpg"
        if not image_path.is_file():
            raise RuntimeError(f"ページPDF生成対象画像が見つかりません: {image_path.name}")

        json_path = ocr_root / f"{stem}.json"
        output_pdf_path = out_root / f"{stem}.pdf"

        rows = _load_ndlocr_rows(json_path)

        with Image.open(image_path).convert("RGB") as img:
            img_w, img_h = img.size
            c = canvas.Canvas(str(output_pdf_path), pagesize=(img_w, img_h))
            c.drawImage(ImageReader(img), 0, 0, width=img_w, height=img_h)
            c.setFillColor(blue, alpha=0.0)

            for row in rows:
                bbox = row.get("boundingBox")
                text = row.get("text", "")
                if not isinstance(text, str) or not text or not isinstance(bbox, list) or len(bbox) < 3:
                    continue

                try:
                    x0, y0 = int(bbox[0][0]), int(bbox[0][1])
                    x1, y1 = int(bbox[1][0]), int(bbox[1][1])
                    x2, y2 = int(bbox[2][0]), int(bbox[2][1])
                except Exception:
                    continue

                if abs(x2 - x0) < abs(y1 - y0):
                    x = (x0 + x2) // 2
                    y = img_h - y0
                    font_size = max(1, abs(x2 - x0) * 3 // 4)
                    c.setFont("HeiseiMin-W3", font_size)
                    c.drawString(x, y, text)
                else:
                    x = min(x0, x2)
                    y = img_h - ((y0 + y1) // 2)
                    font_size = max(1, abs(y1 - y0))
                    c.setFont("HeiseiKakuGo-W5", font_size)
                    c.drawString(x, y, text)

            c.save()
            generated += 1
            mark_done(page_no)

    summary = f" - ページPDF生成サマリ: 新規={generated}, 再利用={reused}, 合計={total}"
    print(summary)
    if log:
        log(summary)


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(add_help=True)
    parser.add_argument("InputPath", nargs="?")
    parser.add_argument("OutputPath", nargs="?")
    parser.add_argument("-r", "--render-scale", type=float, default=2.0)
    parser.add_argument("-d", "--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("-i", "--install-cuda-provider", action="store_true")
    parser.add_argument("-o", "--install-cuda-provider-only", action="store_true")
    parser.add_argument("-a", "--auto-deskew", action="store_true")
    parser.add_argument("-t", "--deskew-threshold", type=float, default=40.0)
    parser.add_argument("-u", "--resume", action="store_true")
    parser.add_argument("-w", "--work-dir", default="")
    parser.add_argument("-s", "--state-file", default="")
    parser.add_argument("-k", "--keep-work-dir", action="store_true")
    ns = parser.parse_args(argv)

    if ns.render_scale < 1.0 or ns.render_scale > 8.0:
        parser.error("--render-scale (-r) は 1.0 から 8.0 の範囲で指定してください。")
    if ns.deskew_threshold < 0.1 or ns.deskew_threshold > 100.0:
        parser.error("--deskew-threshold (-t) は 0.1 から 100.0 の範囲で指定してください。")
    if ns.install_cuda_provider_only:
        if ns.resume:
            parser.error("--install-cuda-provider-only と --resume は同時指定できません。")
        if ns.keep_work_dir:
            parser.error("--install-cuda-provider-only と --keep-work-dir は同時指定できません。")
        if ns.work_dir:
            parser.error("--install-cuda-provider-only と --work-dir は同時指定できません。")
        if ns.OutputPath:
            parser.error("--install-cuda-provider-only では OutputPath を指定できません。")
    elif not ns.InputPath:
        parser.error("InputPath を指定してください。")
    return ns


def _default_work_dir(input_fs: str, output_fs: str) -> str:
    key = f"{input_fs.lower()}|{output_fs.lower()}".encode("utf-8", errors="ignore")
    digest = hashlib.sha1(key).hexdigest()[:16]
    return os.path.join(tempfile.gettempdir(), "ocr_pdf_work", digest)


def _state_compare_key(path: str) -> str:
    if _is_unc_path(path):
        return os.path.normpath(path).lower()
    return os.path.normcase(os.path.abspath(path))


def _load_state_file(state_file: str) -> dict:
    with open(state_file, "r", encoding="utf-8") as rf:
        return json.load(rf)


def _save_state_file(state_file: str, state: dict) -> None:
    state_path = Path(state_file)
    state_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = state_path.with_suffix(state_path.suffix + ".tmp")
    with tmp_path.open("w", encoding="utf-8") as wf:
        json.dump(state, wf, ensure_ascii=False, indent=2)
    os.replace(tmp_path, state_path)


def _get_journal_sets(
    state: dict,
    total_pages: int,
    *,
    auto_deskew: bool,
) -> dict[str, set[int]]:
    raw = state.get("journal")
    if not isinstance(raw, dict):
        raw = {}

    journal = {
        "render_pages": _parse_page_journal(raw.get("render_pages"), total_pages),
        "deskew_pages": _parse_page_journal(raw.get("deskew_pages"), total_pages),
        "ocr_pages": _parse_page_journal(raw.get("ocr_pages"), total_pages),
        "page_pdf_pages": _parse_page_journal(raw.get("page_pdf_pages"), total_pages),
    }

    # 旧状態ファイル(stepsのみ)からの移行
    steps = state.get("steps")
    if isinstance(steps, dict) and total_pages > 0:
        all_pages = set(range(1, total_pages + 1))
        if steps.get("render_done") and not journal["render_pages"]:
            journal["render_pages"] = set(all_pages)
        if steps.get("ocr_done") and not journal["ocr_pages"]:
            journal["ocr_pages"] = set(all_pages)
        if steps.get("page_pdf_done") and not journal["page_pdf_pages"]:
            journal["page_pdf_pages"] = set(all_pages)
        if auto_deskew and steps.get("deskew_done") and not journal["deskew_pages"]:
            journal["deskew_pages"] = set(all_pages)

    if not auto_deskew:
        journal["deskew_pages"] = set(range(1, total_pages + 1))

    return journal


def _write_journal_sets(state: dict, journal: dict[str, set[int]]) -> None:
    state["journal"] = {
        "render_pages": _dump_page_journal(journal["render_pages"]),
        "deskew_pages": _dump_page_journal(journal["deskew_pages"]),
        "ocr_pages": _dump_page_journal(journal["ocr_pages"]),
        "page_pdf_pages": _dump_page_journal(journal["page_pdf_pages"]),
    }


def _is_ocr_already_completed(state: dict) -> bool:
    steps = state.get("steps")
    if isinstance(steps, dict) and bool(steps.get("ocr_done")):
        return True

    total_pages_raw = state.get("total_pages", 0)
    try:
        total_pages = int(total_pages_raw)
    except Exception:
        total_pages = 0
    if total_pages <= 0:
        return False

    raw_journal = state.get("journal")
    if not isinstance(raw_journal, dict):
        return False

    ocr_pages = _parse_page_journal(raw_journal.get("ocr_pages"), total_pages)
    return len(ocr_pages) >= total_pages


def main(argv: list[str] | None = None) -> int:
    if argv is None:
        argv = sys.argv[1:]

    if os.name != "nt":
        print("ocr_pdf is supported on Windows only.", file=sys.stderr)
        return 1

    state: dict | None = None
    log_file = ""
    work_dir = ""
    cleanup_work_dir = False

    def log(message: str) -> None:
        print(message)
        if log_file:
            _append_log(log_file, message)

    try:
        args = _parse_args(argv)
        ndlocr = _ensure_ndlocr_lite_path()

        if args.install_cuda_provider_only:
            if args.state_file and args.state_file.strip():
                raw_state_file = args.state_file.strip()
                state_file = raw_state_file if _is_unc_path(raw_state_file) else os.path.abspath(raw_state_file)
                log_file = state_file + ".log"
            else:
                log_file = os.path.abspath("ocr_pdf.cuda_provider_setup.log")

            log("=== cuda provider setup start ===")
            log(f"デバイス: {args.device}")
            log(f"ndlocr-lite: {ndlocr}")
            _ensure_cuda_provider_for_ndlocr(ndlocr, log)
            log("CUDA provider 導入処理が完了しました。")
            return 0

        input_path = args.InputPath
        if not os.path.exists(input_path):
            raise RuntimeError(f"入力ファイル '{input_path}' が見つかりません。")
        input_fs = input_path if _is_unc_path(input_path) else os.path.abspath(input_path)

        output_path = args.OutputPath
        if not output_path or not output_path.strip():
            input_dir = os.path.dirname(input_fs)
            input_base, input_ext = os.path.splitext(os.path.basename(input_fs))
            if not input_ext:
                input_ext = ".pdf"
            output_path = os.path.join(input_dir, f"{input_base}_ocr{input_ext}")
            print(f"出力パス未指定のため自動設定: {output_path}")

        output_fs = output_path if _is_unc_path(output_path) else os.path.abspath(output_path)
        output_dir = os.path.dirname(output_fs)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir, exist_ok=True)

        if args.state_file and args.state_file.strip():
            raw_state_file = args.state_file.strip()
            state_file = raw_state_file if _is_unc_path(raw_state_file) else os.path.abspath(raw_state_file)
        else:
            state_file = output_fs + ".ocr_pdf.state.json"
        log_file = state_file + ".log"

        log("=== ocr_pdf start ===")
        log(f"入力: {input_fs}")
        log(f"出力: {output_fs}")
        log(f"デバイス: {args.device}")
        log(f"状態ファイル: {state_file}")
        log(f"ログファイル: {log_file}")
        if args.install_cuda_provider:
            log("CUDAExecutionProvider のオプションインストールを実行します。")
            _ensure_cuda_provider_for_ndlocr(ndlocr, log)

        steps_default = {
            "page_count_done": False,
            "render_done": False,
            "deskew_done": (not args.auto_deskew),
            "ocr_done": False,
            "page_pdf_done": False,
            "combine_done": False,
            "copy_back_done": False,
        }

        if args.resume:
            if not os.path.isfile(state_file):
                raise RuntimeError(f"--resume が指定されましたが、状態ファイルが見つかりません: {state_file}")

            state = _load_state_file(state_file)
            state_input = str(state.get("input_fs", ""))
            state_output = str(state.get("output_fs", ""))
            if _state_compare_key(state_input) != _state_compare_key(input_fs):
                raise RuntimeError("状態ファイルの入力パスと今回の入力パスが一致しません。")
            if _state_compare_key(state_output) != _state_compare_key(output_fs):
                raise RuntimeError("状態ファイルの出力パスと今回の出力パスが一致しません。")
            state_render_scale = float(state.get("render_scale", args.render_scale))
            state_device = str(state.get("device", args.device))
            state_auto_deskew = bool(state.get("auto_deskew", args.auto_deskew))
            state_deskew_threshold = float(state.get("deskew_threshold", args.deskew_threshold))
            if state_render_scale != args.render_scale:
                raise RuntimeError("状態ファイルの --render-scale 設定と今回の指定が一致しません。")
            ocr_already_completed = _is_ocr_already_completed(state)
            if (not ocr_already_completed) and state_device != args.device:
                raise RuntimeError("状態ファイルの --device 設定と今回の指定が一致しません。")
            if ocr_already_completed and state_device != args.device:
                log(
                    f"OCRが完了済みのため --device 不一致を許容します (state={state_device}, current={args.device})"
                )
            if state_auto_deskew != args.auto_deskew:
                raise RuntimeError("状態ファイルの --auto-deskew 設定と今回の指定が一致しません。")
            if state_deskew_threshold != args.deskew_threshold:
                raise RuntimeError("状態ファイルの --deskew-threshold 設定と今回の指定が一致しません。")

            work_dir = str(state.get("work_dir", ""))
            if not work_dir:
                raise RuntimeError("状態ファイルに作業ディレクトリ情報がありません。")

            if args.work_dir and args.work_dir.strip():
                requested_work_dir = os.path.abspath(args.work_dir.strip())
                if _state_compare_key(requested_work_dir) != _state_compare_key(work_dir):
                    raise RuntimeError("指定された --work-dir が状態ファイルと一致しません。")

            log(f"再開モード: {work_dir}")
            steps = state.get("steps")
            if not isinstance(steps, dict):
                steps = {}
            for key, value in steps_default.items():
                steps.setdefault(key, value)
            state["steps"] = steps
        else:
            if args.work_dir and args.work_dir.strip():
                work_dir = os.path.abspath(args.work_dir.strip())
            else:
                work_dir = _default_work_dir(input_fs, output_fs)

            if os.path.isdir(work_dir):
                log(f"既存作業ディレクトリを初期化します: {work_dir}")
                shutil.rmtree(work_dir, ignore_errors=True)

            image_dir = os.path.join(work_dir, "images")
            ocr_dir = os.path.join(work_dir, "ocr")
            page_pdf_dir = os.path.join(work_dir, "pages_pdf")
            ocr_pending_dir = os.path.join(work_dir, "ocr_pending")
            os.makedirs(image_dir, exist_ok=True)
            os.makedirs(ocr_dir, exist_ok=True)
            os.makedirs(page_pdf_dir, exist_ok=True)
            os.makedirs(ocr_pending_dir, exist_ok=True)

            input_for_processing = input_fs
            if _is_unc_path(input_for_processing):
                input_ext = os.path.splitext(input_for_processing)[1] or ".pdf"
                staged_input = os.path.join(work_dir, f"input_unc{input_ext}")
                log("UNC入力ファイルをローカル作業領域へコピーしています...")
                shutil.copy2(input_for_processing, staged_input)
                input_for_processing = staged_input

            output_for_processing = output_fs
            if _is_unc_path(output_for_processing):
                output_ext = os.path.splitext(output_for_processing)[1] or ".pdf"
                staged_output = os.path.join(work_dir, f"output_unc{output_ext}")
                output_for_processing = staged_output
                log("UNC出力先が指定されたため、ローカル生成後にコピーします。")

            state = {
                "version": 3,
                "input_fs": input_fs,
                "output_fs": output_fs,
                "work_dir": work_dir,
                "image_dir": image_dir,
                "ocr_dir": ocr_dir,
                "page_pdf_dir": page_pdf_dir,
                "ocr_pending_dir": ocr_pending_dir,
                "input_for_processing": input_for_processing,
                "output_for_processing": output_for_processing,
                "render_scale": args.render_scale,
                "device": args.device,
                "auto_deskew": args.auto_deskew,
                "deskew_threshold": args.deskew_threshold,
                "total_pages": 0,
                "completed": False,
                "steps": steps_default,
                "journal": {
                    "render_pages": [],
                    "deskew_pages": [],
                    "ocr_pages": [],
                    "page_pdf_pages": [],
                },
                "last_error": "",
                "updated_at": _now_str(),
            }
            _save_state_file(state_file, state)
            log("状態ファイルを初期化しました。")

        assert state is not None

        image_dir = str(state["image_dir"])
        ocr_dir = str(state["ocr_dir"])
        page_pdf_dir = str(state["page_pdf_dir"])
        ocr_pending_dir = str(state.get("ocr_pending_dir", os.path.join(work_dir, "ocr_pending")))
        state["ocr_pending_dir"] = ocr_pending_dir
        input_for_processing = str(state["input_for_processing"])
        output_for_processing = str(state["output_for_processing"])
        steps = state["steps"]

        os.makedirs(work_dir, exist_ok=True)
        os.makedirs(image_dir, exist_ok=True)
        os.makedirs(ocr_dir, exist_ok=True)
        os.makedirs(page_pdf_dir, exist_ok=True)
        os.makedirs(ocr_pending_dir, exist_ok=True)

        if _is_unc_path(input_fs) and not os.path.isfile(input_for_processing):
            input_ext = os.path.splitext(input_fs)[1] or ".pdf"
            input_for_processing = os.path.join(work_dir, f"input_unc{input_ext}")
            log("再開用のUNC入力ファイルをローカル作業領域へ再コピーしています...")
            shutil.copy2(input_fs, input_for_processing)
            state["input_for_processing"] = input_for_processing

        staged_output = None
        if _state_compare_key(output_for_processing) != _state_compare_key(output_fs):
            staged_output = output_for_processing
            os.makedirs(os.path.dirname(staged_output), exist_ok=True)

        pdftk = _which_any(["pdftk", "pdftk.exe"])
        if not pdftk:
            raise RuntimeError("コマンド 'pdftk' が見つかりません。インストールとPath設定を確認してください。")

        total_pages = int(state.get("total_pages", 0))
        if steps["page_count_done"] and total_pages > 0:
            log(f"--- ステップ1: スキップ（ページ数取得済み: {total_pages}）---")
        else:
            log("\n--- ステップ1: PDFのページ数を取得しています ---")
            pdf_data = _run_external(
                pdftk,
                [input_for_processing, "dump_data"],
                "pdftkによるPDF情報取得に失敗しました。",
                capture_output=True,
            )
            pages_match = re.search(r"(?m)^NumberOfPages:\s*(\d+)\s*$", pdf_data)
            total_pages = int(pages_match.group(1)) if pages_match else 0
            if total_pages <= 0:
                raise RuntimeError("PDFのページ数を取得できませんでした。")
            log(f"総ページ数: {total_pages}")
            steps["page_count_done"] = True
            state["total_pages"] = total_pages
            state["updated_at"] = _now_str()
            _save_state_file(state_file, state)

        journal = _get_journal_sets(state, total_pages, auto_deskew=args.auto_deskew)
        _write_journal_sets(state, journal)
        state["updated_at"] = _now_str()
        _save_state_file(state_file, state)

        def mark_page_done(stage: str, page_no: int) -> None:
            if page_no in journal[stage]:
                return
            journal[stage].add(page_no)
            _write_journal_sets(state, journal)
            state["updated_at"] = _now_str()
            _save_state_file(state_file, state)

        rendered_count = len(journal["render_pages"])
        if total_pages > 0 and rendered_count >= total_pages:
            if not steps["render_done"]:
                log(f"--- ステップ2: ジャーナルにより完了済み（{rendered_count}ページ）---")
                steps["render_done"] = True
                state["updated_at"] = _now_str()
                _save_state_file(state_file, state)
            else:
                log(f"--- ステップ2: スキップ（ジャーナル完了: {rendered_count}ページ）---")
        else:
            log("\n--- ステップ2: PDFを画像へ変換しています ---")
            _invoke_pdfium_render(
                input_for_processing,
                image_dir,
                args.render_scale,
                total_pages,
                journal["render_pages"],
                lambda page_no: mark_page_done("render_pages", page_no),
                log,
            )
            rendered_count = len(journal["render_pages"])
            if total_pages > 0 and rendered_count < total_pages:
                raise RuntimeError(
                    f"PDF画像化が未完了です。期待ページ数={total_pages}, ジャーナル済み={rendered_count}"
                )
            log(f"画像化ページ数(ジャーナル): {rendered_count}")
            steps["render_done"] = True
            state["updated_at"] = _now_str()
            _save_state_file(state_file, state)

        if args.auto_deskew:
            magick = _which_any(["magick", "magick.exe"])
            if not magick:
                raise RuntimeError(
                    "--auto-deskew (-a) が指定されましたが、コマンド 'magick' が見つかりません。"
                    "ImageMagickをインストールしPath設定を確認してください。"
                )

            deskew_done_count = len(journal["deskew_pages"])
            if total_pages > 0 and deskew_done_count >= total_pages:
                if not steps["deskew_done"]:
                    log(f"--- ステップ2.5: ジャーナルにより完了済み（{deskew_done_count}ページ）---")
                    steps["deskew_done"] = True
                    state["updated_at"] = _now_str()
                    _save_state_file(state_file, state)
                else:
                    log(f"--- ステップ2.5: スキップ（ジャーナル完了: {deskew_done_count}ページ）---")
            else:
                log("\n--- ステップ2.5: 画像の傾きを補正しています ---")
                _invoke_image_deskew(
                    magick,
                    image_dir,
                    args.deskew_threshold,
                    total_pages,
                    journal["deskew_pages"],
                    lambda page_no: mark_page_done("deskew_pages", page_no),
                    log,
                )
                deskew_done_count = len(journal["deskew_pages"])
                if total_pages > 0 and deskew_done_count < total_pages:
                    raise RuntimeError(
                        f"傾き補正が未完了です。期待ページ数={total_pages}, ジャーナル済み={deskew_done_count}"
                    )
                log("傾き補正が完了しました。")
                steps["deskew_done"] = True
                state["updated_at"] = _now_str()
                _save_state_file(state_file, state)
        else:
            if not steps["deskew_done"]:
                steps["deskew_done"] = True
                state["updated_at"] = _now_str()
                _save_state_file(state_file, state)

        json_count = len(journal["ocr_pages"])
        if total_pages > 0 and json_count >= total_pages:
            if not steps["ocr_done"]:
                log(f"--- ステップ3: ジャーナルにより完了済み（{json_count}ページ）---")
                steps["ocr_done"] = True
                state["updated_at"] = _now_str()
                _save_state_file(state_file, state)
            else:
                log(f"--- ステップ3: スキップ（ジャーナル完了: {json_count}ページ）---")
        else:
            log("\n--- ステップ3: ndlocr-liteでOCR処理を実行しています ---")
            _invoke_ndlocr_for_missing_pages(
                ndlocr,
                image_dir,
                ocr_dir,
                args.device,
                ocr_pending_dir,
                total_pages,
                journal["ocr_pages"],
                lambda page_no: mark_page_done("ocr_pages", page_no),
                log,
            )
            json_count = len(journal["ocr_pages"])
            if total_pages > 0 and json_count < total_pages:
                raise RuntimeError(
                    f"OCRが未完了です。期待ページ数={total_pages}, ジャーナル済み={json_count}"
                )
            log("OCR処理が完了しました。")
            steps["ocr_done"] = True
            state["updated_at"] = _now_str()
            _save_state_file(state_file, state)

        page_pdf_count = len(journal["page_pdf_pages"])
        if total_pages > 0 and page_pdf_count >= total_pages:
            if not steps["page_pdf_done"]:
                log(f"--- ステップ4: ジャーナルにより完了済み（{page_pdf_count}ページ）---")
                steps["page_pdf_done"] = True
                state["updated_at"] = _now_str()
                _save_state_file(state_file, state)
            else:
                log(f"--- ステップ4: スキップ（ジャーナル完了: {page_pdf_count}ページ）---")
        else:
            log("\n--- ステップ4: OCR結果から検索可能PDFを生成しています ---")
            _create_searchable_page_pdfs(
                image_dir,
                ocr_dir,
                page_pdf_dir,
                total_pages,
                journal["page_pdf_pages"],
                lambda page_no: mark_page_done("page_pdf_pages", page_no),
                log,
            )
            page_pdf_count = len(journal["page_pdf_pages"])
            if total_pages > 0 and page_pdf_count < total_pages:
                raise RuntimeError(
                    f"ページPDF生成が未完了です。期待ページ数={total_pages}, ジャーナル済み={page_pdf_count}"
                )
            steps["page_pdf_done"] = True
            state["updated_at"] = _now_str()
            _save_state_file(state_file, state)

        if steps["combine_done"]:
            log("--- ステップ5: スキップ（結合済み）---")
        else:
            if total_pages <= 0:
                raise RuntimeError("ページ数情報が不正なためPDF結合を実行できません。")
            if len(journal["page_pdf_pages"]) < total_pages:
                raise RuntimeError(
                    f"結合対象ページがジャーナル上で不足しています。期待ページ数={total_pages}, ジャーナル済み={len(journal['page_pdf_pages'])}"
                )

            page_pdfs = [Path(page_pdf_dir) / f"{_page_stem(i)}.pdf" for i in range(1, total_pages + 1)]
            log("\n--- ステップ5: PDFファイルを結合しています ---")
            combine_args = [str(p) for p in page_pdfs] + ["cat", "output", output_for_processing]
            _run_external(pdftk, combine_args, "PDF結合でエラーが発生しました")
            log("結合が完了しました。")
            steps["combine_done"] = True
            state["updated_at"] = _now_str()
            _save_state_file(state_file, state)

        if staged_output:
            if steps["copy_back_done"]:
                log("--- ステップ6: スキップ（UNC出力コピー済み）---")
            else:
                log("UNC出力先へファイルをコピーしています...")
                shutil.copy2(staged_output, output_fs)
                steps["copy_back_done"] = True
                state["updated_at"] = _now_str()
                _save_state_file(state_file, state)
        else:
            if not steps["copy_back_done"]:
                steps["copy_back_done"] = True
                state["updated_at"] = _now_str()
                _save_state_file(state_file, state)

        state["completed"] = True
        state["last_error"] = ""
        state["updated_at"] = _now_str()
        _save_state_file(state_file, state)

        log("\n--- 処理完了 ---")
        log(f"出力ファイル: {output_fs}")
        cleanup_work_dir = not args.keep_work_dir
        return 0

    except KeyboardInterrupt:
        if state is not None and log_file:
            state["last_error"] = "KeyboardInterrupt"
            state["updated_at"] = _now_str()
            _save_state_file(state_file, state)
            _append_log(log_file, "中断されました。--resume で再開できます。")
        print("エラー: 中断されました。--resume で再開できます。", file=sys.stderr)
        return 130
    except RuntimeError as exc:
        if state is not None and log_file:
            state["last_error"] = str(exc)
            state["updated_at"] = _now_str()
            _save_state_file(state_file, state)
            _append_log(log_file, f"エラー: {exc}")
        print(f"エラー: {exc}", file=sys.stderr)
        return 1
    finally:
        if work_dir and os.path.isdir(work_dir):
            if cleanup_work_dir:
                if log_file:
                    _append_log(log_file, f"作業ディレクトリを削除します: {work_dir}")
                shutil.rmtree(work_dir, ignore_errors=True)
                if log_file:
                    _append_log(log_file, "作業ディレクトリの削除が完了しました。")
            else:
                if log_file:
                    _append_log(log_file, f"作業ディレクトリを保持します: {work_dir}")


if __name__ == "__main__":
    raise SystemExit(main())

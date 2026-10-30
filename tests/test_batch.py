"""批量队列测试（需要 FFmpeg 与 OpenCV）。

直接运行：
    python tests/test_batch.py

覆盖：
1. 目录扫描与队列构造；
2. 顺序执行：成功计入 done，坏文件失败但不中断整批；
3. 跳过已存在的输出；
4. 多线程并行（jobs=2）；
5. 逐文件自动检测区域；
6. 列表文件（.txt）作为输入源；
7. 取消：中途取消后不再继续处理后续文件。
"""

from __future__ import annotations

import locale
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import _sandbox  # noqa: E402  (测试临时目录统一清理)
_sandbox.install()
sys.path.insert(0, str(ROOT / "tools"))

from make_test_video import make_test_video, watermark_rect  # noqa: E402

from app.core.batch import (  # noqa: E402
    DONE,
    BatchItem,
    BatchOptions,
    BatchRunner,
    collect_video_files,
    make_items,
)

FAILED_CHECKS: list[str] = []
WORK = Path(tempfile.mkdtemp(prefix="vwc_test_batch_"))
SIZE = (640, 360)
WM = watermark_rect(0.0, *SIZE, moving=False)


def check(name: str, cond: bool, extra: str = "") -> None:
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")
    if not cond:
        FAILED_CHECKS.append(name)


def residue(img: np.ndarray, rect: tuple[int, int, int, int]) -> float:
    x, y, w, h = rect
    patch = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(cv2.Laplacian(patch, cv2.CV_32F).std())


def grab(path, index=10):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def setup_sources() -> Path:
    src_dir = WORK / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    for i in range(1, 4):
        make_test_video(src_dir / f"clip{i}.mp4", seconds=2, width=SIZE[0],
                        height=SIZE[1], fps=25, with_audio=(i == 1))
    (src_dir / "broken.mp4").write_text("not a real video", encoding="ascii")
    (src_dir / "ignore.txt").write_text("hello", encoding="ascii")
    return src_dir


TEMPLATE = {
    "regions": [WM],
    "inpaint_mode": "opencv",
    "inpaint_params": {"method": "telea", "radius": 3},
    "temporal_smooth": False,
    "crf": 30,
    "encoder": "auto",
}


def test_collect(src_dir: Path) -> None:
    print("\n=== 1. 目录 / 列表文件扫描 ===")
    files = collect_video_files(src_dir)
    names = sorted(Path(f).name for f in files)
    check("目录扫描只收视频文件", names == ["broken.mp4", "clip1.mp4", "clip2.mp4", "clip3.mp4"],
          f"{names}")

    lst = WORK / "list.txt"
    # 相对路径按“列表文件所在目录”解析，所以这里要写成 src/clip1.mp4
    lst.write_text(
        f"# 注释行会被忽略\nsrc/clip1.mp4\n\n{src_dir / 'clip2.mp4'}\n不存在.mp4\n",
        encoding="utf-8",
    )
    files2 = collect_video_files(lst)
    check("列表文件解析（含注释/空行/相对路径/不存在的文件）",
          sorted(Path(f).name for f in files2) == ["clip1.mp4", "clip2.mp4"],
          f"{[Path(f).name for f in files2]}")

    n_before = len(collect_video_files(src_dir, recursive=False))
    sub = src_dir / "sub"
    sub.mkdir(exist_ok=True)
    make_test_video(sub / "nested.mp4", seconds=1, width=320, height=180, fps=25,
                    with_audio=False)
    check("默认不递归", len(collect_video_files(src_dir)) == n_before)
    check("--recursive 能扫到子目录", len(collect_video_files(src_dir, recursive=True)) == n_before + 1)


def test_sequential(src_dir: Path) -> None:
    print("\n=== 2. 顺序执行（含坏文件隔离）===")
    out_dir = WORK / "out_seq"
    files = [f for f in collect_video_files(src_dir) if Path(f).name != "broken.mp4"]
    files.append(str(src_dir / "broken.mp4"))
    items = make_items(files, output_dir=out_dir)

    opt = BatchOptions(items=items, template=dict(TEMPLATE), jobs=1, skip_existing=True)
    report = BatchRunner(opt, log=lambda m: None).run()

    check("成功的文件数正确", report.done == 3, f"done={report.done}")
    check("坏文件被标记失败且未中断整批", report.failed == 1, f"failed={report.failed}")
    check("失败明细记录了原因", bool(report.errors) and "broken" in report.errors[0][0],
          report.errors[0][1][:60] if report.errors else "")
    check("3 个输出文件都已生成", len(report.outputs) == 3)

    out1 = out_dir / "clip1_cleaned.mp4"
    check("输出文件存在", out1.is_file())
    from app.core import ffmpeg_tools as ff
    info = ff.probe(out1)
    check("输出时长正确", abs(info.duration - 2.0) < 0.2, f"{info.duration:.2f}s")
    check("clip1 的音频被保留", info.has_audio)

    src_frame = grab(src_dir / "clip1.mp4", 10)
    out_frame = grab(out1, 10)
    r_before, r_after = residue(src_frame, WM), residue(out_frame, WM)
    check("批量结果确实去掉了水印", r_after < r_before * 0.35, f"{r_before:.1f} → {r_after:.1f}")


def test_skip_existing(src_dir: Path) -> None:
    print("\n=== 3. 跳过已存在 ===")
    out_dir = WORK / "out_seq"
    files = [f for f in collect_video_files(src_dir) if Path(f).name != "broken.mp4"]
    items = make_items(files, output_dir=out_dir)
    opt = BatchOptions(items=items, template=dict(TEMPLATE), jobs=1, skip_existing=True)
    report = BatchRunner(opt, log=lambda m: None).run()
    check("第二次运行全部跳过", report.skipped == 3 and report.done == 0,
          f"skipped={report.skipped} done={report.done}")

    items2 = make_items(files, output_dir=out_dir)
    opt2 = BatchOptions(items=items2, template=dict(TEMPLATE), jobs=1, skip_existing=False)
    report2 = BatchRunner(opt2, log=lambda m: None).run()
    check("关闭跳过后会重新处理", report2.done == 3, f"done={report2.done}")


def test_parallel(src_dir: Path) -> None:
    print("\n=== 4. 并行执行（jobs=2）===")
    out_dir = WORK / "out_par"
    files = [f for f in collect_video_files(src_dir) if Path(f).name != "broken.mp4"]
    items = make_items(files, output_dir=out_dir)
    opt = BatchOptions(items=items, template=dict(TEMPLATE), jobs=2, skip_existing=True)

    t0 = time.time()
    report = BatchRunner(opt, log=lambda m: None).run()
    elapsed = time.time() - t0
    check("并行全部成功", report.done == 3, f"done={report.done} failed={report.failed}")
    check("并行输出齐全", all(Path(p).is_file() for p in report.outputs))
    print(f"      3 个文件 / 2 路并行耗时 {elapsed:.1f}s")


def test_detect_per_file(src_dir: Path) -> None:
    print("\n=== 5. 逐文件自动检测 ===")
    out_dir = WORK / "out_detect"
    files = [str(src_dir / "clip1.mp4"), str(src_dir / "clip2.mp4")]
    items = make_items(files, output_dir=out_dir)
    template = dict(TEMPLATE)
    template["regions"] = []          # 故意不给区域，全靠自动检测
    opt = BatchOptions(items=items, template=template, jobs=1,
                       skip_existing=True, detect_per_file=True)
    report = BatchRunner(opt, log=lambda m: None).run()
    check("逐文件检测模式可完成", report.done == 2, f"done={report.done} failed={report.failed}")

    if report.done:
        info_out = out_dir / "clip1_cleaned.mp4"
        if info_out.is_file():
            r_before = residue(grab(src_dir / "clip1.mp4", 10), WM)
            r_after = residue(grab(info_out, 10), WM)
            check("自动检测后水印被去除", r_after < r_before * 0.5,
                  f"{r_before:.1f} → {r_after:.1f}")


def test_cancel(src_dir: Path) -> None:
    print("\n=== 6. 批量取消 ===")
    out_dir = WORK / "out_cancel"
    files = [f for f in collect_video_files(src_dir) if Path(f).name != "broken.mp4"]
    items = make_items(files, output_dir=out_dir)
    opt = BatchOptions(items=items, template=dict(TEMPLATE), jobs=1, skip_existing=True)

    # 等第一个文件真正处理完再取消 —— 验证"队列跑到一半被叫停"
    cancel_flag = threading.Event()

    def on_item(index, item):
        if item.status == DONE:
            cancel_flag.set()

    report = BatchRunner(opt, log=lambda m: None, on_item=on_item,
                         is_cancelled=cancel_flag.is_set).run()
    check("取消后不会跑完整批", report.done < 3,
          f"done={report.done} cancelled={report.cancelled} failed={report.failed}")
    check("取消后没有产生失败项", report.failed == 0, f"failed={report.failed}")
    check("已完成的那一个文件是有效的",
          report.done >= 1 and Path(report.outputs[0]).is_file(),
          f"done={report.done}")


def test_validation() -> None:
    print("\n=== 7. 参数校验 ===")
    try:
        BatchOptions(items=[], template=dict(TEMPLATE)).validate()
        check("空队列应报错", False)
    except ValueError as exc:
        check("空队列应报错", "空" in str(exc), str(exc))

    # 队列非空、但没有区域且未开自动检测 → 应报"未指定区域"
    try:
        t = dict(TEMPLATE)
        t["regions"] = []
        BatchOptions(items=[BatchItem("a.mp4")], template=t, detect_per_file=False).validate()
        check("无区域且未开检测应报错", False)
    except ValueError as exc:
        check("无区域且未开检测应报错", "区域" in str(exc), str(exc))

    # 开了逐文件检测后，没有区域也应通过校验
    try:
        t = dict(TEMPLATE)
        t["regions"] = []
        BatchOptions(items=[BatchItem("a.mp4")], template=t, detect_per_file=True).validate()
        check("开了逐文件检测后可通过校验", True)
    except ValueError as exc:
        check("开了逐文件检测后可通过校验", False, str(exc))


def test_cli_gbk_console(src_dir: Path) -> None:
    """回归测试：CLI 批量必须在 GBK 控制台下也能正常退出。

    背景：曾经在批量结果里用 ✓/✗(U+2713/U+2717) 做标记，Windows 简体中文控制台
    是 GBK 编码，这两个字符不在 GBK 里 → UnicodeEncodeError → 进程崩溃
    （打包成 exe 后表现为 "PYI-ERROR Failed to execute script"）。
    当时的测试环境恰好都设了 PYTHONUTF8=1，把问题掩盖了。

    所以这里**故意清掉** PYTHONUTF8 / PYTHONIOENCODING，还原真实控制台编码。
    """
    print("\n=== 8. CLI 批量 · GBK 控制台回归 ===")
    out_dir = WORK / "out_cli"
    # 用干净目录（只放有效文件）：这样才能把"退出码 0"作为断言，
    # 否则 broken.mp4 失败会让退出码变成 1，测试就测不到想测的东西了。
    clean_dir = WORK / "cli_src"
    clean_dir.mkdir(exist_ok=True)
    files = []
    for f in collect_video_files(src_dir):
        if Path(f).name == "broken.mp4":
            continue
        dst = clean_dir / Path(f).name
        if not dst.is_file():
            shutil.copyfile(f, dst)
        files.append(str(dst))

    env = dict(os.environ)
    for key in ("PYTHONUTF8", "PYTHONIOENCODING", "PYTHONLEGACYWINDOWSSTDIO"):
        env.pop(key, None)
    env["PYTHONPATH"] = str(ROOT)

    cmd = [
        sys.executable, "-m", "app.main", "--cli",
        "--batch", str(clean_dir), "-o", str(out_dir),
        "--rect", f"{WM[0]},{WM[1]},{WM[2]},{WM[3]}",
        "--crf", "30", "--smooth-on",
    ]
    proc = subprocess.run(cmd, cwd=str(ROOT), env=env,
                          capture_output=True, timeout=600)

    def _decode(raw: bytes) -> str:
        """按真实控制台编码解码：清掉 PYTHONUTF8 后子进程输出的是 GBK，
        按 UTF-8 硬解会得到乱码，断言就会莫名其妙地失败。"""
        for enc in (locale.getpreferredencoding(False), "utf-8", "gbk"):
            try:
                return raw.decode(enc)
            except (UnicodeDecodeError, LookupError):
                continue
        return raw.decode("utf-8", errors="replace")

    stderr = _decode(proc.stderr)
    stdout = _decode(proc.stdout)

    check("GBK 控制台下 CLI 批量退出码为 0（不是崩溃）",
          proc.returncode == 0,
          f"returncode={proc.returncode}  stderr尾={stderr.strip().splitlines()[-1] if stderr.strip() else '(空)'}")
    check("没有 UnicodeEncodeError",
          "UnicodeEncodeError" not in stderr,
          stderr.strip().splitlines()[-1] if stderr.strip() else "")
    check("批量结果正常输出", "[批量结果]" in stdout and "[OK]" in stdout,
          stdout.strip().splitlines()[-1] if stdout.strip() else "(无输出)")
    n_ok = sum(1 for f in files if (out_dir / f"{Path(f).stem}_cleaned.mp4").is_file())
    check("CLI 批量产出文件齐全", n_ok == len(files), f"{n_ok}/{len(files)}")


def main() -> int:
    print("=" * 70)
    print("批量队列 · 测试")
    print(f"工作目录：{WORK}")
    print("=" * 70)

    src_dir = setup_sources()
    test_collect(src_dir)
    test_sequential(src_dir)
    test_skip_existing(src_dir)
    test_parallel(src_dir)
    test_detect_per_file(src_dir)
    test_cancel(src_dir)
    test_validation()
    test_cli_gbk_console(src_dir)

    print("\n" + "=" * 70)
    if FAILED_CHECKS:
        print(f"失败 {len(FAILED_CHECKS)} 项：")
        for f in FAILED_CHECKS:
            print("  -", f)
        return 1
    print("全部通过 ✓")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

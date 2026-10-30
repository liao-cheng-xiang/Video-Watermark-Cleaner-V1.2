"""一键运行全部测试。

    python tests/run_all.py            # 全部
    python tests/run_all.py tracker    # 只跑名称匹配的用例

依赖：FFmpeg、OpenCV、NumPy；GUI 测试还需要 PySide6。
GUI 测试会自动切到 offscreen 平台，因此无需真实显示器。
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TESTS = [
    ("arch", "tests/test_architecture.py", "架构层：契约/决策矩阵/调度/降级（无需 GPU）"),
    ("image", "tests/test_image.py", "图片去水印：遮罩/分块/IO/端到端（无需 GPU）"),
    ("tracker", "tests/test_tracker.py", "运动水印跟踪 + 动态遮罩（无需 FFmpeg）"),
    ("pipeline", "tests/test_pipeline.py", "处理管线端到端（需要 FFmpeg）"),
    ("batch", "tests/test_batch.py", "批量队列（需要 FFmpeg）"),
    ("gui", "tests/test_gui.py", "图形界面离屏冒烟（需要 PySide6）"),
]


def _safe_console() -> None:
    """让本脚本在 GBK 控制台里也不会崩。

    测试套件本身的输出里有 `▶` / `✓` / `✗`——它们不在 GBK 里。
    子进程会被设成 UTF-8，但**本进程**的 stdout 还是控制台编码：
    直接跑 `python tests/run_all.py` 时，第一行就会
    `UnicodeEncodeError: 'gbk' codec can't encode character '\\u25b6'`。

    这里只把错误策略改成 replace（保留控制台原编码），
    显示成 `?` 也比整个测试跑不起来好。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except (AttributeError, ValueError):
            pass


def main() -> int:
    _safe_console()
    keyword = sys.argv[1].lower() if len(sys.argv) > 1 else ""
    selected = [t for t in TESTS if not keyword or keyword in t[0]]

    if not selected:
        print(f"没有匹配 '{keyword}' 的测试。可选：{[t[0] for t in TESTS]}")
        return 2

    env = dict(os.environ)
    env.setdefault("PYTHONIOENCODING", "utf-8")
    env.setdefault("PYTHONUTF8", "1")
    env["QT_QPA_PLATFORM"] = "offscreen"
    # 让 tests/ 里的脚本能 import tools/
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT), str(ROOT / "tools"), env.get("PYTHONPATH", "")]
    ).strip(os.pathsep)

    print("=" * 72)
    print("视频去水印小工具 · 测试套件")
    print(f"Python : {sys.executable}")
    print("=" * 72)

    results: list[tuple[str, bool, float]] = []
    for key, rel, desc in selected:
        path = ROOT / rel
        print(f"\n▶ {key}: {desc}")
        print("-" * 72)
        t0 = time.time()
        proc = subprocess.run([sys.executable, str(path)], env=env, cwd=str(ROOT))
        elapsed = time.time() - t0
        results.append((key, proc.returncode == 0, elapsed))
        print("-" * 72)
        print(f"{'✓ 通过' if proc.returncode == 0 else '✗ 失败'}  {key}（{elapsed:.1f}s）")

    print("\n" + "=" * 72)
    print("汇总")
    print("=" * 72)
    for key, ok, elapsed in results:
        print(f"  {'✓' if ok else '✗'} {key:<10} {elapsed:>6.1f}s")

    failed = [k for k, ok, _ in results if not ok]
    if failed:
        print(f"\n失败：{', '.join(failed)}")
        return 1
    print(f"\n全部 {len(results)} 个测试文件通过 ✓")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

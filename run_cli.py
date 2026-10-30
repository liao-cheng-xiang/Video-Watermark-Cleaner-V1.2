"""命令行入口（打包成带控制台的 exe）。

为什么不和 GUI 共用一个 exe：
GUI 版必须是 windowed（console=False），否则每次双击都会弹一个黑框；
但 windowed 程序在命令行里运行时**没有 stdout**，`--cli` 的输出会被丢掉。
所以打包时生成两个 exe：
    视频去水印.exe   GUI（无控制台）
    视频去水印-命令行.exe                 命令行（带控制台）
两者共享同一个 _internal 目录，额外体积只有几百 KB。
"""

from __future__ import annotations

import multiprocessing
import sys

from app.main import main

#: 这些开关由本入口自己补上，用户不用写
CLI_FLAGS = {"--cli", "-cli", "/cli"}


if __name__ == "__main__":
    multiprocessing.freeze_support()

    # 输出被重定向（管道/文件）时统一用 UTF-8，脚本化调用才可预期。
    # 直接开控制台运行时**不动**——那时 Python 走 Windows 控制台 API，
    # 中文本来就是对的，强行改编码反而会乱。
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None and not stream.isatty():
                stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError, ValueError):
            pass

    argv = [a for a in sys.argv[1:] if a.lower() not in CLI_FLAGS]
    if not argv:
        argv = ["--help"]      # 直接双击时打印帮助，而不是静默退出

    sys.exit(main(["--cli", *argv]))

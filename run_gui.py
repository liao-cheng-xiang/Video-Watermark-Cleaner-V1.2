"""PyInstaller 打包入口（GUI）。

打包时不直接用 app/main.py，因为那样会走"相对导入 + sys.path 补丁"的分支；
用一个顶层脚本显式导入包，PyInstaller 的依赖分析更可靠。
"""

from __future__ import annotations

import multiprocessing
import sys

from app.main import main

if __name__ == "__main__":
    # 打包成 exe 后必须调用，否则子进程（如未来的多进程加速）会无限重启主程序
    multiprocessing.freeze_support()
    sys.exit(main())

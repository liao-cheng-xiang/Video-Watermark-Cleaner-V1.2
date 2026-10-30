"""PyTorch 族推理子进程入口（ProPainter / DiffuEraser / Decouple-Couple）。

与 ort_worker 完全对称，但加载的是 torch。
ProPainter 本身还是通过 subprocess 调用外部仓库脚本，
因此本进程其实只是"torch 侧的门面"——真正的 CUDA 分配发生在孙进程里，
OOM 通过 stderr 文本回传（见 engines/propainter_engine.py）。
"""

from __future__ import annotations

from typing import Any


def entry(job_q: Any, evt_q: Any, stop_evt: Any, log: Any = None) -> int:
    from .inference_worker import run_worker

    return run_worker("torch", job_q, evt_q, stop_evt, log)


if __name__ == "__main__":  # 手动调试用
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    entry(ctx.Queue(), ctx.Queue(), ctx.Event())

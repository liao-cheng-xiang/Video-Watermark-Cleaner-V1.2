"""ORT 族推理子进程入口。

**只有这个模块（及其 import 的 inference_worker / registry / engines.ort*）
会被加载到本进程**；torch 永远不会出现在这里。

调度器用 `multiprocessing.get_context("spawn")` 把 `entry` 当 target，
子进程是一个全新解释器，因此不存在"GUI 进程已经被 Qt 占用了 OpenMP"
这种污染。
"""

from __future__ import annotations

from typing import Any


def entry(job_q: Any, evt_q: Any, stop_evt: Any, log: Any = None) -> int:
    from .inference_worker import run_worker

    return run_worker("ort", job_q, evt_q, stop_evt, log)


if __name__ == "__main__":  # 允许手动 `python -m app.workers.ort_worker` 调试
    import multiprocessing as mp

    ctx = mp.get_context("spawn")
    entry(ctx.Queue(), ctx.Queue(), ctx.Event())

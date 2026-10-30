"""CPU 族推理子进程入口（OpenCV 兜底）。

仍然开子进程而不是就地执行：一是保持"任何 Engine 都在子进程里跑"的
统一心智模型，二是让 OOM/崩溃的爆炸半径始终限制在一个可丢弃的进程内。
CPU 推理没有显存问题，但 OpenCV 也会初始化自己的线程池。
"""

from __future__ import annotations

from typing import Any


def entry(job_q: Any, evt_q: Any, stop_evt: Any, log: Any = None) -> int:
    from .inference_worker import run_worker

    return run_worker("cpu", job_q, evt_q, stop_evt, log)

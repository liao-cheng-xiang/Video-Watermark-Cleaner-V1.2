"""推理子进程的消息主循环。

为什么这个文件里看不到 torch / onnxruntime 的 import
--------------------------------------------------
子进程的"运行时"由启动参数 `mode` 决定，真正的 import 发生在
`_load_runtime(mode)` 里。这样：

- `mode="ort"` 的子进程永远不会加载 PyTorch；
- `mode="torch"` 的子进程永远不会加载 onnxruntime；
- 两者不会因为 cuDNN / cuBLAS / OpenMP 版本不同而互相污染。

这直接对应"ORT 与 PyTorch 必须分进程"的架构决策。

OOM 处理归属
-----------
Worker **自己**负责"先收缩参数"这一级：它持有 param_ladder，
OOM 时前进一格、重建 Engine、重试当前批。
只有阶梯用尽时才上报 `OOMEvent(action="switch_engine")` 并退出，
由调度器负责"换 Engine"这第二级。

这样分的好处：收缩参数不需要跨进程往返，一次 OOM 只多花一次重建时间；
而换 Engine 需要销毁整个子进程（换运行时），必须由主进程统一裁决。
"""

from __future__ import annotations

import os
import queue
import time
import traceback
from typing import Any, Sequence

import numpy as np

from ..engines.base import EngineConfig, EngineOOM, EngineUnavailable, InpaintEngine
from ..engines.registry import build_engine, get_spec
from .protocol import (
    CancelJob,
    Cancelled,
    Done,
    EngineReady,
    ErrorMsg,
    FrameBatch,
    FrameDone,
    OOMEvent,
    Progress,
    ResourceReport,
    Shutdown,
    StartEngine,
    is_oom_message,
)

#: 子进程内最多尝试几次参数收缩（防止阶梯写错导致死循环）
MAX_SHRINK_ATTEMPTS = 6


def _load_runtime(mode: str) -> None:
    """按 mode 加载对应运行时；失败时给出可操作的错误。"""
    if mode == "ort":
        try:
            import onnxruntime  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            raise EngineUnavailable(
                "ort", f"onnxruntime 不可用：{type(exc).__name__}: {exc}"
            ) from exc
    elif mode == "torch":
        try:
            import torch  # noqa: F401
        except Exception as exc:  # noqa: BLE001
            raise EngineUnavailable(
                "torch", f"torch 不可用：{type(exc).__name__}: {exc}"
            ) from exc
        # 视频模型的显存碎片缓解；必须在任何 CUDA 分配之前设置
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # mode == "cpu" 不需要额外运行时


def _report_torch_memory(job_id: str) -> ResourceReport | None:
    """torch 模式回报自身视角的可用显存，供主进程二次校准预算。"""
    try:
        import torch

        if not torch.cuda.is_available():
            return ResourceReport(job_id=job_id, source="torch", gpu_name="(no cuda)")
        free, total = torch.cuda.mem_get_info()
        return ResourceReport(
            job_id=job_id,
            gpu_name=torch.cuda.get_device_name(0),
            free_gb=free / float(1024**3),
            total_gb=total / float(1024**3),
            source="torch-in-worker",
        )
    except Exception:  # noqa: BLE001 - 回报失败不影响主流程
        return None


class _Worker:
    def __init__(self, mode: str, job_q: Any, evt_q: Any, stop_evt: Any, log: Any = None):
        self.mode = mode
        self.job_q = job_q
        self.evt_q = evt_q
        self.stop_evt = stop_evt
        self.log = log

        self.engine: InpaintEngine | None = None
        self.engine_name = ""
        self.job_id = ""
        self.step = 0
        self.cancelled = False
        self.processed = 0

    # ------------------------------------------------------------ #
    def _emit(self, msg: Any) -> None:
        try:
            self.evt_q.put(msg, timeout=5.0)
        except Exception:  # noqa: BLE001 - 事件队列满了也不能拖死推理
            pass

    def _say(self, text: str) -> None:
        if callable(self.log):
            self.log(f"[worker:{self.mode}] {text}")

    # ------------------------------------------------------------ #
    def _build(self, engine_name: str, params: dict, cfg_extra: dict) -> None:
        self._teardown()
        spec = get_spec(engine_name)
        cfg = EngineConfig(
            params=dict(params),
            models_dir=cfg_extra.get("models_dir", "models"),
            budget_gb=float(cfg_extra.get("budget_gb", 0.0)),
            work_dir=cfg_extra.get("work_dir", ""),
            log=self._say,
        )
        engine = build_engine(engine_name, cfg)
        engine.init()
        self.engine = engine
        self.engine_name = engine_name
        self._say(f"{engine_name} 就绪（阶梯第 {self.step} 级）")

    def _teardown(self) -> None:
        if self.engine is not None:
            try:
                self.engine.cleanup()
            except Exception:  # noqa: BLE001
                pass
        self.engine = None
        # ORT 的 session 缓存必须清掉，否则切 Engine 后旧 session 仍占显存
        if self.mode == "ort":
            try:
                from ..engines.ort_session import release_all_sessions

                release_all_sessions()
            except Exception:  # noqa: BLE001
                pass

    # ------------------------------------------------------------ #
    def _shrink(self) -> dict | None:
        """前进一格参数阶梯；用尽返回 None。"""
        spec = get_spec(self.engine_name)
        ladder: Sequence[dict] = spec.param_ladder
        if self.step + 1 >= len(ladder):
            return None
        self.step += 1
        return dict(ladder[self.step])

    def _run_batch(self, msg: FrameBatch) -> list[np.ndarray]:
        assert self.engine is not None
        if self.engine.video_aware:
            return self.engine.process_clip(msg.frames, msg.masks)
        return self.engine.process(msg.frames, msg.masks)

    # ------------------------------------------------------------ #
    def handle_start(self, msg: StartEngine) -> None:
        self.job_id = msg.job_id
        self._load_and_report(msg, dict(msg.params), step=0)

    def _load_and_report(self, msg: StartEngine, params: dict, step: int) -> None:
        self.step = step
        try:
            _load_runtime(self.mode)
        except EngineUnavailable as exc:
            self._emit(ErrorMsg.from_exception(msg.job_id, msg.engine, exc))
            return

        try:
            self._build(msg.engine, params, {
                "models_dir": msg.models_dir,
                "budget_gb": msg.budget_gb,
                "work_dir": msg.work_dir,
            })
        except EngineUnavailable as exc:
            self._emit(ErrorMsg.from_exception(msg.job_id, msg.engine, exc))
            return
        except EngineOOM as exc:
            self._emit(
                OOMEvent(
                    job_id=msg.job_id, engine=msg.engine, step=0,
                    params=params, action="switch_engine",
                    detail=f"加载阶段就 OOM：{exc}",
                )
            )
            return

        providers: tuple[str, ...] = ()
        if self.mode == "ort":
            try:
                from ..engines.ort_session import available_providers

                providers = available_providers()
            except Exception:  # noqa: BLE001
                providers = ()

        self._emit(
            EngineReady(
                job_id=msg.job_id, engine=msg.engine, params=params, providers=providers
            )
        )
        if self.mode == "torch":
            rep = _report_torch_memory(msg.job_id)
            if rep is not None:
                self._emit(rep)

    # ------------------------------------------------------------ #
    def handle_batch(self, msg: FrameBatch) -> None:
        if self.engine is None:
            self._emit(
                ErrorMsg(
                    job_id=msg.job_id, engine=self.engine_name or "?",
                    err_type="NotReady", message="收到帧批次但 Engine 尚未就绪",
                )
            )
            return
        if self.cancelled or msg.job_id != self.job_id:
            self._emit(Cancelled(job_id=msg.job_id, at_frame=msg.seq))
            return

        t0 = time.perf_counter()
        attempt = 0
        while True:
            try:
                out = self._run_batch(msg)
                break
            except EngineOOM as exc:
                attempt += 1
                nxt = self._shrink()
                if nxt is None or attempt > MAX_SHRINK_ATTEMPTS:
                    self._emit(
                        OOMEvent(
                            job_id=msg.job_id, engine=self.engine_name, step=self.step,
                            params=dict(self.engine.cfg.params) if self.engine else {},
                            action="switch_engine", detail=str(exc),
                        )
                    )
                    return
                self._emit(
                    OOMEvent(
                        job_id=msg.job_id, engine=self.engine_name, step=self.step,
                        params=nxt, action="shrink", detail=str(exc),
                    )
                )
                self._say(f"OOM → 收缩到阶梯第 {self.step} 级：{nxt}")
                self._teardown()
                try:
                    self._build(self.engine_name, nxt, {
                        "models_dir": self.engine.cfg.models_dir if self.engine else "models",
                        "budget_gb": self.engine.cfg.budget_gb if self.engine else 0.0,
                        "work_dir": self.engine.cfg.work_dir if self.engine else "",
                    })
                except (EngineUnavailable, EngineOOM) as rebuild_exc:
                    self._emit(
                        OOMEvent(
                            job_id=msg.job_id, engine=self.engine_name, step=self.step,
                            params=nxt, action="switch_engine",
                            detail=f"收缩后重建失败：{rebuild_exc}",
                        )
                    )
                    return
            except Exception as exc:  # noqa: BLE001
                if is_oom_message(str(exc)):
                    # 兜底：有些后端把 OOM 包成普通 RuntimeError
                    self._emit(
                        OOMEvent(
                            job_id=msg.job_id, engine=self.engine_name, step=self.step,
                            params={}, action="switch_engine", detail=str(exc),
                        )
                    )
                    return
                self._emit(ErrorMsg.from_exception(msg.job_id, self.engine_name, exc))
                return

        elapsed = time.perf_counter() - t0
        self.processed += len(msg.frames)
        self._emit(FrameDone(job_id=msg.job_id, seq=msg.seq, frames=out, elapsed_s=elapsed))

    # ------------------------------------------------------------ #
    def serve(self) -> None:
        while not self.stop_evt.is_set():
            try:
                msg = self.job_q.get(timeout=0.2)
            except queue.Empty:
                continue
            except (EOFError, OSError):
                break

            if isinstance(msg, Shutdown):
                break
            if isinstance(msg, CancelJob):
                self.cancelled = True
                # 立刻回执，让主进程能把"已取消"写进日志；真正的释放走 cleanup
                self._emit(Cancelled(job_id=msg.job_id))
                continue
            if isinstance(msg, StartEngine):
                self.handle_start(msg)
                continue
            if isinstance(msg, FrameBatch):
                self.handle_batch(msg)
                continue

        self._teardown()
        self._emit(Done(job_id=self.job_id, engine=self.engine_name, frames=self.processed))


def run_worker(mode: str, job_q: Any, evt_q: Any, stop_evt: Any, log: Any = None) -> int:
    """子进程入口（module-level，可被 multiprocessing spawn 直接当 target）。"""
    try:
        _Worker(mode, job_q, evt_q, stop_evt, log).serve()
        return 0
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        return 1

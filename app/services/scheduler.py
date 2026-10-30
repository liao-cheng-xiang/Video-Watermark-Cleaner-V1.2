"""任务调度：sub-video 切分、背压、取消穿透、OOM 两级降级。

职责边界（重要）
----------------
本模块**不做任何推理**，也不知道 PyTorch/ORT 的存在。它只做四件事：

1. 按 Engine 声明的推荐块长把帧序列切成 sub-video（带重叠上下文）；
2. 通过 `Transport` 把块下发给子进程，等结果，按核心区间写回；
3. 处理 `OOMEvent`：
   - `action="shrink"`：子进程已自行收缩参数并重试，本层只记录；
   - `action="switch_engine"`：本层沿 `fallback_chain` 换 Engine、重启子进程、**重投当前块**；
4. 让取消信号穿透块边界与队列。

进程隔离的可测试性
------------------
`Transport` 是注入的：
- `ProcessTransport`：multiprocessing spawn，生产路径；
- `LocalTransport`：同进程直接跑 Engine，用于单元测试与排障
  （它**不是**推荐的生产用法，仅当 Engine 是 CPU 型或研究者主动降级时使用）。

这样"降级逻辑"可以在没有 GPU、没有 torch 的环境里被完整测到。
"""

from __future__ import annotations

import queue
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

import cv2
import numpy as np

from ..engines.registry import chain_from, get_spec
from ..workers.protocol import (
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
    SubVideo,
    split_subvideos,
    verify_split,
)

LogFn = Callable[[str], None]


# --------------------------------------------------------------------------- #
@dataclass
class JobSpec:
    job_id: str
    n_frames: int
    """总帧数，用于切块与进度。"""

    subvideo_length: int = 0
    """0 表示逐帧（块长 1）。视频感知 Engine 用它控制时序窗口。"""

    overlap: int = 0
    """块间上下文重叠帧数（只在视频感知 Engine 上有意义）。"""


@dataclass
class JobStats:
    engine_used: str = ""
    frames: int = 0
    oom_shrinks: int = 0
    engine_switches: int = 0
    cancelled: bool = False
    elapsed_s: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)


# --------------------------------------------------------------------------- #
class Transport(Protocol):
    """调度器与"推理执行者"之间的唯一接口。"""

    def start(self, job: JobSpec, engine: str, params: dict, *, budget_gb: float,
              models_dir: str, work_dir: str) -> None: ...

    def send_batch(self, batch: FrameBatch) -> None: ...

    def recv(self, timeout: float) -> Any: ...

    def cancel(self, job_id: str) -> None: ...

    def stop(self) -> None: ...


# --------------------------------------------------------------------------- #
def engine_mode(engine: str) -> str:
    """Engine → 子进程运行时类型。"""
    return get_spec(engine).profile.family


def _worker_target(mode: str) -> Any:
    if mode == "ort":
        from ..workers import ort_worker

        return ort_worker.entry
    if mode == "torch":
        from ..workers import torch_worker

        return torch_worker.entry
    from ..workers import cpu_worker

    return cpu_worker.entry


class ProcessTransport:
    """multiprocessing.spawn 子进程传输层（生产路径）。

    每个 Engine 族的**运行时**在进程启动时就固定，因此换 Engine 若跨族
    （ort ↔ torch）必须重启进程——这正是"ORT 与 PyTorch 永不同进程"的落地方式。
    """

    #: 冷启动预算：torch 导入 + 模型加载在 8GB 笔记本上可能要 30~60 秒
    START_TIMEOUT = 180.0

    def __init__(self, log: LogFn | None = None, recv_timeout: float = 0.2):
        self.log = log or (lambda _m: None)
        self.recv_timeout = recv_timeout
        self._ctx = None
        self._proc: Any = None
        self._job_q: Any = None
        self._evt_q: Any = None
        self._stop_evt: Any = None
        self._mode = ""
        self._engine = ""

    # ---------------------------------------------------------------- #
    def _ensure_ctx(self) -> Any:
        if self._ctx is None:
            import multiprocessing as mp

            # spawn：避免 fork 继承 GUI 进程里已初始化的 Qt/OpenMP 状态
            self._ctx = mp.get_context("spawn")
        return self._ctx

    def start(self, job: JobSpec, engine: str, params: dict, *, budget_gb: float,
              models_dir: str, work_dir: str) -> None:
        mode = engine_mode(engine)
        self.stop()

        ctx = self._ensure_ctx()
        self._job_q = ctx.Queue(maxsize=8)      # 背压：最多积压 8 个块
        self._evt_q = ctx.Queue(maxsize=64)
        self._stop_evt = ctx.Event()
        target = _worker_target(mode)
        self._proc = ctx.Process(
            target=target,
            args=(self._job_q, self._evt_q, self._stop_evt),
            name=f"wmr-{mode}",
            daemon=True,
        )
        self._proc.start()
        self._mode = mode
        self._engine = engine
        self.log(f"[worker] 已启动 {mode} 子进程 pid={self._proc.pid} → {engine}")

        self._job_q.put(
            StartEngine(
                job_id=job.job_id,
                engine=engine,
                params=dict(params),
                models_dir=models_dir,
                budget_gb=budget_gb,
                work_dir=work_dir,
            )
        )
        self._await_ready(engine)

    def _await_ready(self, engine: str) -> None:
        deadline = time.time() + self.START_TIMEOUT
        while time.time() < deadline:
            msg = self.recv(0.5)
            if msg is None:
                if self._proc is not None and not self._proc.is_alive():
                    raise RuntimeError(
                        f"推理子进程启动即退出（exitcode={self._proc.exitcode}）"
                    )
                continue
            if isinstance(msg, EngineReady):
                return
            if isinstance(msg, ErrorMsg):
                raise RuntimeError(f"{msg.err_type}: {msg.message}")
            if isinstance(msg, ResourceReport):
                # 预热期的资源回报，交给上层处理，不阻断启动
                self._pending_report = msg
        raise TimeoutError(f"{engine} 子进程在 {self.START_TIMEOUT:.0f}s 内未就绪")

    # ---------------------------------------------------------------- #
    def send_batch(self, batch: FrameBatch) -> None:
        if self._job_q is None:
            raise RuntimeError("子进程未启动")
        # 阻塞式 put 提供背压：队列满时主进程自然停在下发处，
        # 而不是把内存吃爆（720p 一块 50 帧 ≈ 135MB）
        self._job_q.put(batch, timeout=120.0)

    def recv(self, timeout: float) -> Any:
        if self._evt_q is None:
            return None
        try:
            return self._evt_q.get(timeout=timeout)
        except queue.Empty:
            return None

    def cancel(self, job_id: str) -> None:
        if self._job_q is not None:
            try:
                self._job_q.put_nowait(CancelJob(job_id=job_id))
            except Exception:  # noqa: BLE001 - 队列满时靠 stop_evt 兜底
                pass
        if self._stop_evt is not None:
            self._stop_evt.set()

    def stop(self) -> None:
        if self._proc is None:
            return
        try:
            if self._job_q is not None:
                try:
                    self._job_q.put_nowait(Shutdown())
                except Exception:  # noqa: BLE001
                    pass
            if self._stop_evt is not None:
                self._stop_evt.set()
            self._proc.join(timeout=10.0)
            if self._proc.is_alive():
                self.log("[worker] 优雅退出超时，强制终止")
                self._proc.terminate()
                self._proc.join(timeout=5.0)
        finally:
            for q in (self._job_q, self._evt_q):
                if q is not None:
                    try:
                        q.close()
                    except Exception:  # noqa: BLE001
                        pass
            self._proc = None
            self._job_q = self._evt_q = self._stop_evt = None


class LocalTransport:
    """同进程执行（测试/排障用）。没有隔离，不要在生产路径依赖它。"""

    def __init__(self, log: LogFn | None = None):
        self.log = log or (lambda _m: None)
        self.engine: Any = None
        self._job_id = ""
        self._events: list[Any] = []

    def start(self, job: JobSpec, engine: str, params: dict, *, budget_gb: float,
              models_dir: str, work_dir: str) -> None:
        from ..engines.base import EngineConfig
        from ..engines.registry import build_engine

        self._job_id = job.job_id
        self.engine = build_engine(
            engine,
            EngineConfig(
                params=dict(params),
                models_dir=models_dir,
                budget_gb=budget_gb,
                work_dir=work_dir,
                log=self.log,
            ),
        )
        self.engine.init()
        self._events.append(
            EngineReady(job_id=job.job_id, engine=engine, params=dict(params))
        )

    def send_batch(self, batch: FrameBatch) -> None:
        t0 = time.perf_counter()
        out = (
            self.engine.process_clip(batch.frames, batch.masks)
            if self.engine.video_aware
            else self.engine.process(batch.frames, batch.masks)
        )
        self._events.append(
            FrameDone(
                job_id=batch.job_id,
                seq=batch.seq,
                frames=list(out),
                elapsed_s=time.perf_counter() - t0,
            )
        )

    def recv(self, timeout: float) -> Any:
        return self._events.pop(0) if self._events else None

    def cancel(self, job_id: str) -> None:
        self._events.append(Cancelled(job_id=job_id))

    def stop(self) -> None:
        if self.engine is not None:
            try:
                self.engine.cleanup()
            except Exception:  # noqa: BLE001
                pass
        self.engine = None
        self._events.clear()


# --------------------------------------------------------------------------- #
@dataclass
class SchedulerConfig:
    models_dir: str = "models"
    work_dir: str = ""
    budget_gb: float = 0.0
    #: 视频感知 Engine 在低预算下的目标分辨率；None 表示不缩放
    downscale_to: tuple[int, int] | None = None
    max_engine_switches: int = 4


class TaskScheduler:
    """把一批帧交给 Engine 处理，期间负责切块、背压、降级与取消。"""

    def __init__(
        self,
        plan: Any,
        cfg: SchedulerConfig,
        *,
        transport_factory: Callable[[LogFn], Transport] | None = None,
        log: LogFn | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ):
        self.plan = plan
        self.cfg = cfg
        self.log = log or (lambda _m: None)
        self._factory = transport_factory or (lambda lg: ProcessTransport(lg))
        self._should_cancel = should_cancel or (lambda: False)
        self.stats = JobStats(engine_used=getattr(plan, "engine", ""))

        # 契约：chain 必须从 plan.engine 开始——scheduler 正是用 chain[0] 启进程的。
        # 早期 hardware 在"显式选 ProPainter"分支漏掉了自身，结果计划里写 propainter、
        # 实际跑 migan，日志里还看不出来。这种不一致必须当场炸掉，不能静默兜底。
        engine0 = str(getattr(plan, "engine", "") or "")
        chain0 = tuple(getattr(plan, "chain", ()) or ())
        if engine0 and chain0 and chain0[0] != engine0:
            raise ValueError(
                f"EnginePlan 契约被破坏：engine={engine0!r}，但 chain[0]={chain0[0]!r}。"
                f"chain 必须从自身 Engine 开始（完整链，含自身）。"
            )

    # ---------------------------------------------------------------- #
    def _blocks(self, n: int) -> list[SubVideo]:
        spec = get_spec(self.plan.engine)
        if spec.profile.video_aware:
            length = int(
                self.plan.params.get("subvideo_length")
                or spec.profile.recommended_subvideo_length
                or 50
            )
            overlap = int(self.plan.params.get("overlap", min(4, max(0, length - 1))))
            blocks = split_subvideos(n, length, overlap)
        else:
            blocks = split_subvideos(n, 1, 0)
        verify_split(blocks, n)
        return blocks

    @staticmethod
    def _fit(frames: Sequence[np.ndarray], target: tuple[int, int] | None) -> tuple[list[np.ndarray], tuple[int, int]]:
        if not target or not frames:
            return list(frames), (0, 0)
        w, h = target
        h0, w0 = frames[0].shape[:2]
        if w0 <= w and h0 <= h:
            return list(frames), (w0, h0)
        small = [cv2.resize(f, (w, h), interpolation=cv2.INTER_AREA) for f in frames]
        return small, (w0, h0)

    def _downscale_for(self, engine: str) -> tuple[int, int] | None:
        """低预算下视频感知后端必须降分辨率才可能不 OOM（8GB 硬约束）。"""
        if not get_spec(engine).profile.video_aware:
            return None
        res = self.plan.params.get("resolution")
        if isinstance(res, (tuple, list)) and len(res) == 2:
            return int(res[0]), int(res[1])
        return self.cfg.downscale_to

    # ---------------------------------------------------------------- #
    def process(
        self, frames: Sequence[np.ndarray], masks: Sequence[np.ndarray]
    ) -> list[np.ndarray]:
        n = len(frames)
        if n == 0:
            return []
        if len(masks) != n:
            raise ValueError(f"帧数({n})与遮罩数({len(masks)})不一致")

        t_start = time.perf_counter()
        out: list[np.ndarray] = [np.zeros((1, 1, 3), np.uint8)] * n

        job = JobSpec(job_id=f"job-{int(time.time())}", n_frames=n)
        chain = list(getattr(self.plan, "chain", (getattr(self.plan, "engine", "opencv"),)))
        blocks = self._blocks(n)

        ci = 0                                   # 当前链上的 Engine 下标
        transport: Transport | None = None
        engine = chain[ci]
        params = dict(self.plan.params)
        pending: list[SubVideo] = list(blocks)

        try:
            while pending:
                if self._should_cancel():
                    self.stats.cancelled = True
                    self.log("[取消] 用户取消，停止下发后续块")
                    break

                if transport is None:
                    engine = chain[ci]
                    transport = self._factory(self.log)
                    try:
                        transport.start(
                            job, engine, params,
                            budget_gb=self.cfg.budget_gb,
                            models_dir=self.cfg.models_dir,
                            work_dir=self.cfg.work_dir,
                        )
                    except Exception as exc:  # noqa: BLE001
                        self.log(f"[降级] {engine} 启动失败：{exc}")
                        self.stats.events.append(
                            {"kind": "start_failed", "engine": engine, "error": str(exc)}
                        )
                        transport.stop()
                        transport = None
                        ci = self._advance(chain, ci)
                        if ci is None:
                            raise RuntimeError("所有后端均不可用（含 OpenCV 兜底）") from exc
                        # 启动失败同样是一次**真实的引擎变更**：统计要跟上，
                        # 否则结果里写的还是那个根本没起来的引擎（实验日志会骗人）。
                        self.stats.engine_switches += 1
                        self.stats.engine_used = chain[ci]
                        continue

                block = pending[0]
                sub_frames = [frames[i] for i in range(block.start, block.end)]
                sub_masks = [masks[i] for i in range(block.start, block.end)]
                target = self._downscale_for(engine)
                fitted, original_size = self._fit(sub_frames, target)

                batch = FrameBatch(
                    job_id=job.job_id,
                    seq=block.index,
                    frames=fitted,
                    masks=sub_masks,
                    core_start=block.core_start - block.start,
                    core_end=block.core_end - block.start,
                )

                verdict = self._dispatch(transport, batch, block, original_size, target, out)
                if verdict == "retry":
                    transport.stop()
                    transport = None
                    ci = self._advance(chain, ci)
                    if ci is None:
                        raise RuntimeError("降级链已用尽，仍无法完成当前块")
                    engine = chain[ci]
                    params = self._params_for(engine)
                    self.stats.engine_switches += 1
                    # 统计必须跟着"真正在跑的"引擎走，否则实验日志里记的是计划值，
                    # 复现时会误以为第一次选型就成功了。
                    self.stats.engine_used = engine
                    self.log(f"[降级] 切换到 {engine}")
                    continue
                if verdict == "cancelled":
                    self.stats.cancelled = True
                    break
                pending.pop(0)
        finally:
            if transport is not None:
                transport.stop()
            self.stats.frames = sum(1 for im in out if im.shape[0] > 1)
            self.stats.elapsed_s = time.perf_counter() - t_start

        return out

    # ---------------------------------------------------------------- #
    def _params_for(self, engine: str) -> dict:
        spec = get_spec(engine)
        params = dict(spec.param_ladder[0])
        if engine in ("migan", "lama"):
            params.setdefault("max_side", 1280)
            params.setdefault("feather", 0)
        return params

    def _advance(self, chain: list[str], ci: int) -> int | None:
        nxt = ci + 1
        if nxt >= len(chain):
            return None
        if self.stats.engine_switches >= self.cfg.max_engine_switches:
            self.log("[降级] 已达到最大切换次数，停止")
            return None
        return nxt

    # ---------------------------------------------------------------- #
    def _dispatch(
        self,
        transport: Transport,
        batch: FrameBatch,
        block: SubVideo,
        original_size: tuple[int, int],
        target: tuple[int, int] | None,
        out: list[np.ndarray],
    ) -> str:
        """下发一块并等待结果。返回 "ok" / "retry" / "cancelled"。"""
        transport.send_batch(batch)

        while True:
            if self._should_cancel():
                transport.cancel(batch.job_id)
                return "cancelled"

            msg = transport.recv(0.2)
            if msg is None:
                continue

            if isinstance(msg, FrameDone):
                self._write_back(msg.frames, block, original_size, target, out)
                self.stats.events.append(
                    {"kind": "frame_done", "seq": msg.seq, "elapsed_s": round(msg.elapsed_s, 3)}
                )
                return "ok"

            if isinstance(msg, OOMEvent):
                self.stats.events.append(
                    {
                        "kind": "oom",
                        "engine": msg.engine,
                        "step": msg.step,
                        "action": msg.action,
                        "params": msg.params,
                    }
                )
                if msg.action == "shrink":
                    self.stats.oom_shrinks += 1
                    self.log(f"[OOM] {msg.engine} 收缩到第 {msg.step} 级：{msg.params}")
                    continue        # 子进程会自行重建并重试本块
                self.log(f"[OOM] {msg.engine} 阶梯用尽 → 准备换 Engine")
                return "retry"

            if isinstance(msg, Cancelled):
                return "cancelled"

            if isinstance(msg, ErrorMsg):
                self.stats.events.append(
                    {"kind": "error", "engine": msg.engine,
                     "err_type": msg.err_type, "message": msg.message}
                )
                self.log(f"[错误] {msg.engine} {msg.err_type}: {msg.message}")
                return "retry"

            if isinstance(msg, Progress):
                self.log(f"[进度] {msg.done}/{msg.total} {msg.fps:.1f}fps")
                continue

            if isinstance(msg, ResourceReport):
                # torch 工作进程的二次校准读数
                self.stats.events.append(
                    {"kind": "resource", "source": msg.source,
                     "free_gb": round(msg.free_gb, 2), "total_gb": round(msg.total_gb, 2)}
                )
                continue

            if isinstance(msg, Done):
                continue

    # ---------------------------------------------------------------- #
    def _write_back(
        self,
        produced: Sequence[np.ndarray],
        block: SubVideo,
        original_size: tuple[int, int],
        target: tuple[int, int] | None,
        out: list[np.ndarray],
    ) -> None:
        """只写回核心区间，避免重叠帧被写两次产生接缝跳动。"""
        core = block.core_start - block.start
        core_end = block.core_end - block.start
        for k in range(core, core_end):
            idx = block.start + k
            if k >= len(produced):
                break
            img = produced[k]
            if original_size[0] and img.shape[:2] != (original_size[1], original_size[0]):
                img = cv2.resize(img, original_size, interpolation=cv2.INTER_LINEAR)
            out[idx] = img

"""主进程 <-> 推理子进程的消息协议。

设计原则
--------
1. **控制消息与像素数据分开走不同队列**。
   控制消息（预检结果、进度、OOM、取消）很小但要求低延迟；
   帧数据很大（720p ≈ 2.7MB/帧）。混在一个队列里会导致
   "取消信号排在 200 帧后面"，用户点取消后界面还要卡十几秒。

2. **所有控制消息都是 dataclass**，可直接 pickle，也能 `asdict()` 成 JSON
   写进结构化日志（复现实验时按 job_id 串联即可）。

3. **异常必须过进程边界**。子进程里抛的异常不能直接 pickle
   （traceback 对象不可序列化），因此统一转成 `ErrorMsg`
   的 (err_type, message, traceback_text) 三元组。

4. **OOM 是一等公民**。它不是普通错误，而是触发"降级决策"的事件，
   因此有独立类型 `OOMEvent`，携带引擎、阶梯级别、当前参数与动作。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Union

import numpy as np

# ============================ 主进程 -> 子进程 ============================ #


@dataclass
class StartEngine:
    """要求子进程加载某个 Engine。

    `engine` 决定子进程走哪条运行时（ORT / torch / cpu），
    因此这条消息必须在**进程启动参数**里就确定，而不是运行时切换——
    见 workers/ort_worker.py 与 torch_worker.py 的说明。
    """

    job_id: str
    engine: str
    params: dict[str, Any] = field(default_factory=dict)
    models_dir: str = "models"
    budget_gb: float = 0.0
    work_dir: str = ""
    kind: str = "start_engine"


@dataclass
class FrameBatch:
    """一次推理任务：一个 sub-video 块。

    `core_start/core_end` 是**需要写回**的帧区间（相对本批）；
    两端多出来的帧只是给视频感知后端做时序上下文的，不写回。
    """

    job_id: str
    seq: int
    frames: list[np.ndarray]
    masks: list[np.ndarray]
    core_start: int = 0
    core_end: int = -1            # -1 表示到末尾
    kind: str = "frame_batch"

    def core_slice(self) -> slice:
        end = len(self.frames) if self.core_end < 0 else self.core_end
        return slice(self.core_start, end)


@dataclass
class CancelJob:
    job_id: str
    reason: str = "user"
    kind: str = "cancel"


@dataclass
class Shutdown:
    kind: str = "shutdown"


ToWorker = Union[StartEngine, FrameBatch, CancelJob, Shutdown]


# ============================ 子进程 -> 主进程 ============================ #


@dataclass
class EngineReady:
    job_id: str
    engine: str
    params: dict[str, Any]
    providers: tuple[str, ...] = ()
    kind: str = "engine_ready"


@dataclass
class FrameDone:
    job_id: str
    seq: int
    frames: list[np.ndarray]
    elapsed_s: float = 0.0
    kind: str = "frame_done"


@dataclass
class Progress:
    job_id: str
    done: int
    total: int
    fps: float = 0.0
    eta_s: float = 0.0
    kind: str = "progress"


@dataclass
class ResourceReport:
    """子进程回报自己的资源视角。

    主进程在预检阶段可能拿不到 torch 读数（打包环境下故意不导入 torch），
    因此 torch 推理子进程在 init 之后立刻回报一次，主进程据此**二次校准**预算。
    """

    job_id: str
    gpu_name: str = ""
    free_gb: float = 0.0
    total_gb: float = 0.0
    source: str = ""
    kind: str = "resource_report"


@dataclass
class OOMEvent:
    """显存不足事件。

    `action` ∈ {"shrink", "switch_engine", "abort"}：
    - shrink：已按阶梯收缩参数并重试
    - switch_engine：阶梯用尽，准备换 Engine
    - abort：没有可用后继（理论上只会在 opencv 上发生）
    """

    job_id: str
    engine: str
    step: int
    params: dict[str, Any] = field(default_factory=dict)
    action: str = "shrink"
    detail: str = ""
    kind: str = "oom"


@dataclass
class Cancelled:
    job_id: str
    at_frame: int = -1
    kind: str = "cancelled"


@dataclass
class ErrorMsg:
    job_id: str
    engine: str
    err_type: str
    message: str
    traceback_text: str = ""
    kind: str = "error"

    @classmethod
    def from_exception(cls, job_id: str, engine: str, exc: BaseException) -> "ErrorMsg":
        import traceback as tb

        return cls(
            job_id=job_id,
            engine=engine,
            err_type=type(exc).__name__,
            message=str(exc)[:4000],
            traceback_text="".join(tb.format_exception(type(exc), exc, exc.__traceback__))[-8000:],
        )


@dataclass
class Done:
    job_id: str
    engine: str
    frames: int
    stats: dict[str, Any] = field(default_factory=dict)
    kind: str = "done"


FromWorker = Union[
    EngineReady, FrameDone, Progress, ResourceReport, OOMEvent, Cancelled, ErrorMsg, Done
]


# ============================== 工具函数 ============================== #


def to_json(msg: Any) -> dict:
    """把控制消息转成可写日志的 dict（丢弃 numpy 数组，只留形状信息）。"""
    d = asdict(msg)
    for k, v in list(d.items()):
        if isinstance(v, np.ndarray):
            d[k] = {"shape": list(v.shape), "dtype": str(v.dtype)}
        elif isinstance(v, list) and v and isinstance(v[0], np.ndarray):
            d[k] = {"count": len(v), "shape": list(v[0].shape), "dtype": str(v[0].dtype)}
    return d


def is_oom_message(text: str) -> bool:
    """判断一段文本是否像是显存不足。

    子进程 OOM 不会以 Python 异常出现在主进程，只能靠文本匹配，
    因此这里集中放所有已知的 OOM 特征串。
    """
    t = text.lower()
    return any(
        h in t
        for h in (
            "out of memory",
            "cuda_error_out_of_memory",
            "cublas_status_alloc_failed",
            "cudnn_status_alloc_failed",
            "bfc_arena",
            "failed to allocate",
            "torch.outofmemoryerror",
        )
    )


# ============================ sub-video 切分 ============================ #


@dataclass(frozen=True)
class SubVideo:
    """一个处理块。

    `start/end` 是含上下文的全区间；`core_start/core_end` 是需要写回的核心区间。
    相邻块的核心区间**不重叠且恰好覆盖全部帧**，从而既保证时序上下文连续，
    又避免重叠帧被写两次造成接缝跳动。
    """

    index: int
    start: int
    end: int
    core_start: int
    core_end: int

    @property
    def length(self) -> int:
        return self.end - self.start

    @property
    def core_length(self) -> int:
        return self.core_end - self.core_start


def split_subvideos(n_frames: int, length: int, overlap: int = 0) -> list[SubVideo]:
    """按 `length` 切块并可留 `overlap` 帧上下文重叠。

    约束：0 <= overlap < length；否则抛 ValueError（否则会死循环）。
    """
    if n_frames <= 0:
        return []
    length = max(1, int(length))
    overlap = max(0, int(overlap))
    if overlap >= length:
        raise ValueError(f"overlap({overlap}) 必须小于 length({length})")

    step = length - overlap
    blocks: list[SubVideo] = []
    start = 0
    idx = 0
    while start < n_frames:
        end = min(n_frames, start + length)
        # 最后一块写回全部；其余只写回"下一块不会覆盖"的前 step 帧
        core_end = end if end >= n_frames else start + step
        blocks.append(SubVideo(idx, start, end, start, core_end))
        if end >= n_frames:
            break
        start += step
        idx += 1
    return blocks


def verify_split(blocks: list[SubVideo], n_frames: int) -> None:
    """自检：核心区间必须严格相邻、无重叠、完整覆盖 [0, n)。"""
    if not blocks:
        if n_frames != 0:
            raise AssertionError("非空帧序列却没有切出任何块")
        return
    expect = 0
    for b in blocks:
        if b.core_start != expect:
            raise AssertionError(f"块 {b.index} core_start={b.core_start} 期望 {expect}")
        if not (b.start <= b.core_start <= b.core_end <= b.end):
            raise AssertionError(f"块 {b.index} 核心区间不在块内")
        expect = b.core_end
    if expect != n_frames:
        raise AssertionError(f"核心区间未覆盖全部帧：{expect} != {n_frames}")

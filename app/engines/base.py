"""Engine 抽象基类与统一异常。

分层约定（Engine 层）
---------------------
- Engine **只知道**"给我若干帧 + 若干遮罩，还我若干帧"。
- Engine 不知道文件路径、时间轴、音频、GUI、队列。
- Engine 不得反向 import app.services / app.ui（见 tests/test_architecture.py 的依赖断言）。

两个层次的失败必须区分开：
- `EngineUnavailable`：环境不具备（模型缺失、驱动不支持）→ 应换 Engine，不该重试。
- `EngineOOM`：显存不够 → 先收缩参数重试，再换 Engine。
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any, ClassVar, Sequence

import numpy as np

from .profiles import ResourceProfile


class EngineError(RuntimeError):
    """Engine 层异常基类。"""


class EngineUnavailable(EngineError):
    """环境不具备运行条件：模型文件缺失、provider 不可用、依赖未安装。

    语义：**重试没有意义**，调用方应直接沿 fallback_chain 前进。
    """

    def __init__(self, engine: str, reason: str):
        super().__init__(f"[{engine}] 不可用：{reason}")
        self.engine = engine
        self.reason = reason


class EngineOOM(EngineError):
    """显存不足。

    语义：**先收缩参数**（param_ladder 前进一格），用尽后再换 Engine。
    绝不允许让整个任务因一次 OOM 崩掉。
    """

    def __init__(self, engine: str, step: int, detail: str = ""):
        super().__init__(f"[{engine}] 显存不足（阶梯第 {step} 级）：{detail}")
        self.engine = engine
        self.step = step
        self.detail = detail


@dataclass
class EngineConfig:
    """Engine 的实例配置。

    与 `EngineSpec.param_ladder` 的关系：ladder 是**候选**参数集，
    当前生效的那一套放在 `params` 里，由调度器在 OOM 时推进。
    """

    params: dict[str, Any] = field(default_factory=dict)
    models_dir: str = "models"
    budget_gb: float = 0.0
    """硬件预检得到的可用显存预算（已打 0.85 折）。"""

    work_dir: str = ""
    log: Any = None
    """可调用的日志函数；由子进程注入，默认 None 走 print。"""

    def param(self, key: str, default: Any = None) -> Any:
        return self.params.get(key, default)


class InpaintEngine(abc.ABC):
    """所有修复后端的统一接口。

    子类必须声明类属性 `name` / `profile` / `fallback_chain`；
    可选声明 `param_ladder`（收缩阶梯）。

    生命周期（严格顺序）：
        __init__(cfg) -> init() -> process()* -> cleanup()
    `cleanup()` 必须幂等且必须在 finally 中调用——GPU 显存不会因为
    进程退出以外的方式自动归还，session 泄漏会让下一个任务直接 OOM。
    """

    name: ClassVar[str] = "base"
    profile: ClassVar[ResourceProfile]
    fallback_chain: ClassVar[tuple[str, ...]] = ()
    param_ladder: ClassVar[tuple[dict, ...]] = ({},)
    video_aware: ClassVar[bool] = False

    def __init__(self, config: EngineConfig | None = None):
        self.cfg = config or EngineConfig()
        self._inited = False

    # ---------------------------------------------------------------- #
    def _log(self, msg: str) -> None:
        log = self.cfg.log
        if callable(log):
            log(f"[{self.name}] {msg}")
        else:
            print(f"[{self.name}] {msg}")

    # ---------------------------------------------------------------- #
    @abc.abstractmethod
    def init(self) -> None:
        """加载模型 / 创建 session / 预热。失败请抛 EngineUnavailable 或 EngineOOM。"""

    @abc.abstractmethod
    def process(
        self, frames: Sequence[np.ndarray], masks: Sequence[np.ndarray]
    ) -> list[np.ndarray]:
        """逐帧修复。长度与顺序必须与输入一致，形状/通道数不变。"""

    def process_clip(
        self, frames: Sequence[np.ndarray], masks: Sequence[np.ndarray]
    ) -> list[np.ndarray]:
        """视频感知后端的整块接口。

        默认退化为逐帧 process，这样调度器可以对任意 Engine 统一调用；
        视频感知后端（ProPainter / DiffuEraser）应覆盖本方法。
        """
        return self.process(frames, masks)

    def cleanup(self) -> None:
        """释放 session / 显存。必须幂等。"""

    # ---------------------------------------------------------------- #
    def __enter__(self) -> "InpaintEngine":
        self.init()
        return self

    def __exit__(self, *exc: object) -> None:
        self.cleanup()

    def describe(self) -> str:
        p = self.profile
        return (
            f"{self.name}（{p.family}，最低 {p.min_vram_gb:.1f}GB / "
            f"推荐 {p.recommended_vram_gb:.1f}GB，"
            f"推荐分辨率 {p.recommended_resolution[0]}×{p.recommended_resolution[1]}）"
        )

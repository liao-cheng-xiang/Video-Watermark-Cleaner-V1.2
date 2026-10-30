"""Decouple and Couple Engine：学术对比方法占位接口。

为什么单独留一个 Engine
-----------------------
"可见视频水印去除"这个任务上最容易直接对标的工作就是 Decouple and Couple
（IEEE TIP 2025）。它的思路是把水印与水印下方的背景解耦再耦合重建，
和本项目"半透明水印可解析反解 + 不可解部分交给 inpaint"的路线同源。

但在架构上它是**对比方法**，不是产品默认路径：
- 它不作为 MVP 硬编码进调度；
- 研究者拿到官方实现后，只需实现 `process()` 并把权重放到 models/ 下；
- 拿不到实现时，它仍可作为论文里的对比基线被引用（`describe()` 会说明状态）。

接入约定
--------
把复现代码放成可 import 的模块（例如 external/decouple_couple/infer.py），
在本类的 `init()` 里 import 并构造其推理器；`process()` 里逐帧调用。
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, ClassVar, Sequence

import numpy as np

from .base import EngineConfig, EngineUnavailable, InpaintEngine
from .profiles import DECOUPLE


class DecoupleCoupleEngine(InpaintEngine):
    name: ClassVar[str] = "decouple_couple"
    profile: ClassVar = DECOUPLE
    fallback_chain: ClassVar[tuple[str, ...]] = ("migan", "lama", "opencv")
    video_aware: ClassVar[bool] = False

    #: 研究者实现需要提供的函数签名：(infer_fn(frame, mask) -> frame)
    ENTRY_SYMBOL = "infer_frame"

    def __init__(self, config: EngineConfig | None = None):
        super().__init__(config)
        self._infer: Any = None

    # ---------------------------------------------------------------- #
    def init(self) -> None:
        entry = self.cfg.param("entry")
        if not entry:
            raise EngineUnavailable(
                self.name,
                "未配置复现入口。请把官方实现放到 external/decouple_couple/ 并在 "
                "configs/engines.yaml::engines.decouple_couple.entry 指向该 .py 文件",
            )
        path = Path(entry)
        if not path.is_file():
            raise EngineUnavailable(self.name, f"入口文件不存在：{path}")

        spec = importlib.util.spec_from_file_location("_dc_repro", path)
        if spec is None or spec.loader is None:
            raise EngineUnavailable(self.name, f"无法加载：{path}")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)  # type: ignore[union-attr]

        fn = getattr(module, self.ENTRY_SYMBOL, None)
        if not callable(fn):
            raise EngineUnavailable(
                self.name, f"{path} 缺少 {self.ENTRY_SYMBOL}(frame, mask) -> frame"
            )
        self._infer = fn
        self._inited = True
        self._log(f"已加载复现入口 {path.name}")

    # ---------------------------------------------------------------- #
    def process(
        self, frames: Sequence[np.ndarray], masks: Sequence[np.ndarray]
    ) -> list[np.ndarray]:
        if self._infer is None:
            raise EngineUnavailable(self.name, "未 init()")
        return [np.asarray(self._infer(f, m)) for f, m in zip(frames, masks)]

    def cleanup(self) -> None:
        self._infer = None
        self._inited = False

    def describe(self) -> str:
        state = "已加载复现实现" if self._infer is not None else "占位（等待研究者提供实现）"
        return f"{self.name}（{state}）"

"""OpenCV inpaint 基线 Engine：始终可用，最终兜底。

复用既有的 `app.core.inpainter.OpenCVInpainter`（已在真实素材上验证过），
这里只做接口适配，不重复实现算法。
"""

from __future__ import annotations

from typing import ClassVar, Sequence

import cv2
import numpy as np

from ..core.inpainter import OpenCVInpainter
from .base import EngineConfig, EngineUnavailable, InpaintEngine
from .profiles import OPENCV


class OpenCVInpaintEngine(InpaintEngine):
    name: ClassVar[str] = "opencv"
    profile: ClassVar = OPENCV
    fallback_chain: ClassVar[tuple[str, ...]] = ()
    param_ladder: ClassVar[tuple[dict, ...]] = ({},)
    video_aware: ClassVar[bool] = False

    def __init__(self, config: EngineConfig | None = None):
        super().__init__(config)
        self._impl: OpenCVInpainter | None = None

    def init(self) -> None:
        method = str(self.cfg.param("method", "telea"))
        radius = int(self.cfg.param("radius", 3))
        self._impl = OpenCVInpainter(method=method, radius=radius)
        self._inited = True
        self._log(f"就绪（method={method}, radius={radius}）")

    def process(
        self, frames: Sequence[np.ndarray], masks: Sequence[np.ndarray]
    ) -> list[np.ndarray]:
        if self._impl is None:
            raise EngineUnavailable(self.name, "未 init()")
        if len(frames) != len(masks):
            raise ValueError(f"帧数({len(frames)})与遮罩数({len(masks)})不一致")
        return [self._impl.inpaint(f, m) for f, m in zip(frames, masks)]

    def cleanup(self) -> None:
        self._impl = None
        self._inited = False

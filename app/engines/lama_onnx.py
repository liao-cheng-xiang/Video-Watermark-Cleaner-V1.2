"""LaMa ONNX Engine（512 级逐帧修复）。

复用既有 `app.core.inpainter.LamaOnnxInpainter`：
它已经实现了"原生 512 ROI、零重采样、输出量纲自适应、CUDA→CPU 运行时回退"，
这些是踩坑换来的，不在新架构里重写。

本文件只负责：
1. 把 EngineConfig 翻译成 LamaOnnxInpainter 的构造参数；
2. 把"模型缺失"翻译成 EngineUnavailable（让调度器换 Engine 而不是崩）；
3. OOM 识别：ORT 的 CUDA OOM 在 Python 侧表现为 RuntimeError/Fail，
   通过消息匹配转成 EngineOOM，交给调度器收缩参数。
"""

from __future__ import annotations

from pathlib import Path
from typing import ClassVar, Sequence

import numpy as np

from ..core.inpainter import LamaOnnxInpainter
from .base import EngineConfig, EngineOOM, EngineUnavailable, InpaintEngine
from .profiles import ONNX_512

_OOM_HINTS = ("out of memory", "cuda_error_out_of_memory", "bfc_arena", "cudnn", "failed to allocate")


def _looks_like_oom(exc: BaseException) -> bool:
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(h in text for h in _OOM_HINTS)


class LaMaOnnxEngine(InpaintEngine):
    name: ClassVar[str] = "lama"
    profile: ClassVar = ONNX_512
    fallback_chain: ClassVar[tuple[str, ...]] = ("migan", "opencv")
    video_aware: ClassVar[bool] = False

    def __init__(self, config: EngineConfig | None = None):
        super().__init__(config)
        self._impl: LamaOnnxInpainter | None = None

    # ---------------------------------------------------------------- #
    def init(self) -> None:
        models_dir = Path(self.cfg.models_dir)
        model = self.cfg.param("model_path") or str(models_dir / "lama_fp32.onnx")
        if not Path(model).is_file():
            raise EngineUnavailable(self.name, f"模型缺失：{model}（放到 {models_dir}/ 下）")

        try:
            self._impl = LamaOnnxInpainter(
                model,
                prefer_gpu=bool(self.cfg.param("prefer_gpu", True)),
                context_ratio=float(self.cfg.param("context_ratio", 0.6)),
                # 羽化会把遮罩边缘的原始像素按 alpha 混回来；贴合形状遮罩时
                # 混回来的正是没修干净的水印边缘，所以默认 0（实测踩过）。
                feather=int(self.cfg.param("feather", 0)),
                max_side=int(self.cfg.param("max_side", 1920)),
                log=self._log,
            )
        except FileNotFoundError as exc:
            raise EngineUnavailable(self.name, str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            if _looks_like_oom(exc):
                raise EngineOOM(self.name, 0, str(exc)) from exc
            raise EngineUnavailable(self.name, f"{type(exc).__name__}: {exc}") from exc

        self._inited = True
        self._log(self._impl.describe() if hasattr(self._impl, "describe") else "就绪")

    # ---------------------------------------------------------------- #
    def process(
        self, frames: Sequence[np.ndarray], masks: Sequence[np.ndarray]
    ) -> list[np.ndarray]:
        if self._impl is None:
            raise EngineUnavailable(self.name, "未 init()")
        out: list[np.ndarray] = []
        for frame, mask in zip(frames, masks):
            try:
                out.append(self._impl.inpaint(frame, mask))
            except Exception as exc:  # noqa: BLE001
                if _looks_like_oom(exc):
                    raise EngineOOM(self.name, 0, str(exc)) from exc
                raise
        return out

    def cleanup(self) -> None:
        impl, self._impl = self._impl, None
        if impl is not None and hasattr(impl, "close"):
            try:
                impl.close()
            except Exception:  # noqa: BLE001 - 清理失败不应影响退出
                pass
        self._inited = False

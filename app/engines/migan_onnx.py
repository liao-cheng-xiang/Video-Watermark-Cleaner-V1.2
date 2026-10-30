"""MI-GAN ONNX Engine：8GB 下的默认高质量逐帧方案。

与 LaMa 的差别
--------------
- MI-GAN 的导出模型输入输出名字/布局依版本而异，因此这里**在 init 时读
  session 的 input/output 元信息自适应**，而不是硬编码 `image` / `mask`。
- 显式走本项目的 `ort_session` 工厂，从而获得统一的
  gpu_mem_limit / arena / cudnn algo 配置与 session 复用。

遮罩精细化
----------
"只修复真正被水印覆盖的像素"这条要求由两件事保证：
1. 上游传入的 mask 必须是形状遮罩（贴合水印），不是矩形；
2. 本 Engine 在写回时**只覆盖 mask 内**的像素，mask 外严格保留原帧
   —— 这样即使模型输出的黑边/色偏越界，也不会污染背景。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, ClassVar, Sequence

import cv2
import numpy as np

from .base import EngineConfig, EngineOOM, EngineUnavailable, InpaintEngine
from .profiles import ONNX_512
from .ort_session import build_plan, create_session, release_all_sessions

_OOM_HINTS = ("out of memory", "cuda_error_out_of_memory", "bfc_arena", "failed to allocate")


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    """把模型输出归一到 0..255。

    踩过的坑：不同导出的 LaMa/MIGAN 有的输出 0..1，有的直接 0..255。
    用 p99.9 判断量纲比硬编码稳。
    """
    a = arr.astype(np.float32)
    if a.ndim == 4:
        a = a[0]
    if a.ndim == 3 and a.shape[0] in (1, 3) and a.shape[-1] not in (1, 3):
        a = np.transpose(a, (1, 2, 0))          # CHW -> HWC
    lo, hi = float(a.min()), float(a.max())
    if hi <= 1.5 and lo >= -0.1:
        a = a * 255.0
    elif hi <= 255.0 + 1e-3:
        pass
    else:
        p999 = float(np.percentile(a, 99.9))
        if p999 > 255.0:
            a = a / max(p999, 1e-6) * 255.0
    return np.clip(a, 0, 255).astype(np.uint8)


class MIGANOnnxEngine(InpaintEngine):
    name: ClassVar[str] = "migan"
    profile: ClassVar = ONNX_512
    fallback_chain: ClassVar[tuple[str, ...]] = ("lama", "opencv")
    video_aware: ClassVar[bool] = False

    def __init__(self, config: EngineConfig | None = None):
        super().__init__(config)
        self._sess: Any = None
        self._in_name = ""
        self._mask_name = ""
        self._size: tuple[int, int] = tuple(self.cfg.param("size", (512, 512)))  # type: ignore[assignment]
        self._mask_threshold = int(self.cfg.param("mask_threshold", 32))

    # ---------------------------------------------------------------- #
    def init(self) -> None:
        models_dir = Path(self.cfg.models_dir)
        model = Path(self.cfg.param("model_path") or (models_dir / "migan.onnx"))
        if not model.is_file():
            raise EngineUnavailable(
                self.name, f"模型缺失：{model}（放到 {models_dir}/ 下，或改用 lama）"
            )

        plan = build_plan(
            model,
            budget_gb=self.cfg.budget_gb,
            fp16=bool(self.cfg.param("fp16", False)),
            allow_dml=bool(self.cfg.param("allow_dml", True)),
            allow_tensorrt=bool(self.cfg.param("allow_tensorrt", False)),
        )
        try:
            self._sess = create_session(
                plan, cache_dir=Path(self.cfg.work_dir or ".") / "trt_cache"
            )
        except Exception as exc:  # noqa: BLE001
            if any(h in str(exc).lower() for h in _OOM_HINTS):
                raise EngineOOM(self.name, 0, str(exc)) from exc
            raise EngineUnavailable(self.name, f"{type(exc).__name__}: {exc}") from exc

        # 自适应输入名：优先找名字里含 mask 的输入作为遮罩
        inputs = self._sess.get_inputs()
        if len(inputs) >= 2:
            names = [i.name for i in inputs]
            mask_like = [n for n in names if "mask" in n.lower()]
            self._mask_name = mask_like[0] if mask_like else names[1]
            self._in_name = next(n for n in names if n != self._mask_name)
        else:  # 单输入模型：遮罩拼在 alpha 通道
            self._in_name = inputs[0].name
            self._mask_name = ""

        shape = inputs[0].shape
        if isinstance(shape, (list, tuple)) and len(shape) == 4:
            h = shape[2] if isinstance(shape[2], int) else 0
            w = shape[3] if isinstance(shape[3], int) else 0
            if h > 0 and w > 0:
                self._size = (int(w), int(h))

        self._inited = True
        self._log(
            f"就绪 | EP={plan.providers} | gpu_mem_limit="
            f"{plan.gpu_mem_limit / 1024**3:.1f}GB | 输入={self._in_name}"
            f"{('/' + self._mask_name) if self._mask_name else ''} | {self._size}"
            + (f" | {plan.notes}" if plan.notes else "")
        )

    # ---------------------------------------------------------------- #
    def _infer_roi(self, frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """把水印 ROI 裁出来、letterbox 到固定尺寸、推理、再贴回。

        ROI 裁切是 8GB 卡的关键：全画幅 720p 直接推理会让 512 模型的
        上下文窗口浪费在无关区域，且显存峰值高一个量级。
        """
        assert self._sess is not None
        ys, xs = np.nonzero(mask > self._mask_threshold)
        if len(xs) == 0:
            return frame.copy()

        h, w = frame.shape[:2]
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())
        pad = int(self.cfg.param("roi_pad", 24))
        x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
        x1, y1 = min(w - 1, x1 + pad), min(h - 1, y1 + pad)
        cw, ch = x1 - x0 + 1, y1 - y0 + 1

        crop = frame[y0 : y0 + ch, x0 : x0 + cw]
        mcrop = mask[y0 : y0 + ch, x0 : x0 + cw]

        tw, th = self._size
        scale = min(tw / cw, th / ch)
        nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
        canvas = np.zeros((th, tw, 3), np.uint8)
        mcanvas = np.zeros((th, tw), np.uint8)
        ox, oy = (tw - nw) // 2, (th - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = cv2.resize(
            crop, (nw, nh), interpolation=cv2.INTER_LINEAR
        )
        mcanvas[oy : oy + nh, ox : ox + nw] = cv2.resize(
            (mcrop > self._mask_threshold).astype(np.uint8) * 255,
            (nw, nh),
            interpolation=cv2.INTER_NEAREST,
        )

        img_in = canvas.astype(np.float32)[None, ...]          # N,H,W,3
        msk_in = (mcanvas > 0).astype(np.float32)[None, :, :, None]

        feeds: dict[str, np.ndarray] = {self._in_name: img_in}
        if self._mask_name:
            feeds[self._mask_name] = msk_in
        else:
            alpha = np.concatenate(
                [img_in, msk_in * 255.0], axis=-1
            )  # 单输入模型的 alpha 通道约定
            feeds[self._in_name] = alpha

        raw = self._sess.run(None, feeds)[0]
        pred = _to_uint8(raw)
        if pred.shape[0] != nh or pred.shape[1] != nw:
            pred = cv2.resize(pred, (nw, nh), interpolation=cv2.INTER_LINEAR)
        filled = pred[oy : oy + nh, ox : ox + nw]
        filled = cv2.resize(filled, (cw, ch), interpolation=cv2.INTER_LINEAR)

        # 只覆盖遮罩内像素，遮罩外严格保留原帧
        out = frame.copy()
        region = out[y0 : y0 + ch, x0 : x0 + cw]
        sel = mcrop > self._mask_threshold
        region[sel] = filled[sel]
        out[y0 : y0 + ch, x0 : x0 + cw] = region
        return out

    def process(
        self, frames: Sequence[np.ndarray], masks: Sequence[np.ndarray]
    ) -> list[np.ndarray]:
        if self._sess is None:
            raise EngineUnavailable(self.name, "未 init()")
        out: list[np.ndarray] = []
        for frame, mask in zip(frames, masks):
            try:
                out.append(self._infer_roi(frame, mask))
            except Exception as exc:  # noqa: BLE001
                if any(h in str(exc).lower() for h in _OOM_HINTS):
                    raise EngineOOM(self.name, 0, str(exc)) from exc
                raise
        return out

    def cleanup(self) -> None:
        self._sess = None
        release_all_sessions()
        self._inited = False

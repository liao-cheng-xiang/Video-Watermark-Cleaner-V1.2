"""图片去水印管线。

与视频管线的三点本质差异
------------------------
1. **没有时间维** → 遮罩不能靠 min_t|∇I_t|，改用单图局部对比（见 core/image_mask）。
2. **没有帧率约束** → 可以做**分块全分辨率修复**。
   LaMa/MI-GAN 是固定 512 输入；若水印 ROI 是 2000×600，整块送去会被 letterbox
   缩到 512，结果发虚。图片没有实时性要求，就把 ROI 切成若干 ≤480 的块分别推理，
   每块内部都是**原生分辨率**，质量显著更好。视频不能这么做（要接缝一致 + 太慢）。
3. **没有音频/编码** → 直接读写图片文件，只保留原格式与原通道。

复用什么
--------
- 遮罩几何：core/mask.py 的 build_mask / dilate_mask / mask_bbox
- 进程隔离、OOM 降级、Engine 选择：完全复用 services/scheduler + hardware
  （把每块当成"一帧"喂给 TaskScheduler，一次 process() 调用处理所有块，
  只启动一次推理子进程）
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

import cv2
import numpy as np

from ..core.image_mask import build_image_mask
from ..core.mask import mask_bbox
from .hardware import EnginePlan, select_engine_by_budget
from .image_io import ImageMeta, load_image, save_image
from .scheduler import SchedulerConfig, TaskScheduler

LogFn = Callable[[str], None]


@dataclass
class ImageOptions:
    regions: list[tuple[int, int, int, int]] = field(default_factory=list)

    mask_mode: str = "auto"
    """auto | rect | image-shape"""

    mask_expand: int = 3
    min_mask_confidence: float = 0.35

    tile_max: int = 480
    """单块最长边上限。<=0 表示不分块（整块送模型，大 ROI 会变糊）。"""

    tile_overlap: int = 56
    tile_context: int = 32
    """每块在遮罩包围盒之外额外留的上下文像素。"""

    quality: int | None = None
    keep_mode: bool = True
    preview: str = ""
    """非空则把遮罩可视化写到该路径（调试/论文配图用）。"""


@dataclass
class ImageResult:
    output: Path
    engine: str
    mask: np.ndarray
    mode: str
    tiles: int = 0
    elapsed_s: float = 0.0
    stats: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
def plan_tiles(
    bbox: tuple[int, int, int, int],
    image_shape: tuple[int, int],
    *,
    tile_max: int,
    overlap: int,
    context: int,
) -> list[tuple[int, int, int, int]]:
    """把遮罩包围盒切成若干带重叠的块（图像坐标，x,y,w,h）。

    - 每块最长边 <= tile_max（tile_max<=0 时返回单块）；
    - 相邻块重叠 overlap 像素，避免接缝；
    - 每块额外向外扩 context，让模型有足够上下文。
    """
    h, w = image_shape
    bx, by, bw, bh = bbox
    if tile_max <= 0 or max(bw, bh) <= tile_max:
        x0 = max(0, bx - context)
        y0 = max(0, by - context)
        x1 = min(w, bx + bw + context)
        y1 = min(h, by + bh + context)
        return [(x0, y0, x1 - x0, y1 - y0)]

    overlap = max(0, min(overlap, tile_max // 2))
    step = max(1, tile_max - overlap)

    def axis(start: int, length: int, limit: int) -> list[tuple[int, int]]:
        out: list[tuple[int, int]] = []
        pos = start
        end = start + length
        while pos < end:
            take = min(tile_max, end - pos)
            # 让最后一块贴住边界，避免出现极窄的尾块
            if end - (pos + take) < tile_max // 3:
                take = min(tile_max, end - pos)
            p0 = max(0, pos - context)
            p1 = min(limit, pos + take + context)
            out.append((p0, p1 - p0))
            if pos + take >= end:
                break
            pos += step
        return out

    xs = axis(bx, bw, w)
    ys = axis(by, bh, h)
    return [(x, y, tw, th) for (x, tw) in xs for (y, th) in ys]


def _tile_weight(h: int, w: int, overlap: int) -> np.ndarray:
    """块内权重：中心 1.0，四边在 overlap 宽度内线性降到 0.05。

    只用于**重叠区的加权平均**；遮罩之外的像素永远不会被写回，
    所以这里不需要考虑"污染背景"。
    """
    wy = np.ones(h, np.float32)
    wx = np.ones(w, np.float32)
    if overlap > 0:
        oy = min(overlap, h // 2)
        ox = min(overlap, w // 2)
        if oy > 0:
            ramp = np.linspace(0.05, 1.0, oy + 2)[1:-1].astype(np.float32)
            wy[:oy] = np.minimum(wy[:oy], ramp)
            wy[h - oy :] = np.minimum(wy[h - oy :], ramp[::-1])
        if ox > 0:
            ramp = np.linspace(0.05, 1.0, ox + 2)[1:-1].astype(np.float32)
            wx[:ox] = np.minimum(wx[:ox], ramp)
            wx[w - ox :] = np.minimum(wx[w - ox :], ramp[::-1])
    return wy[:, None] * wx[None, :]


# --------------------------------------------------------------------------- #
class ImagePipeline:
    """单张图片去水印。

    用法::

        pipe = ImagePipeline(ImageOptions(regions=[(20, 20, 240, 90)]))
        result = pipe.run("in.png", "out.png")
    """

    def __init__(
        self,
        options: ImageOptions,
        *,
        plan: EnginePlan | None = None,
        budget_gb: float | None = None,
        models_dir: str = "models",
        work_dir: str = "",
        log: LogFn | None = None,
        transport_factory: Callable[[LogFn], object] | None = None,
        should_cancel: Callable[[], bool] | None = None,
    ):
        self.opt = options
        self.log = log or (lambda _m: None)
        self.models_dir = models_dir
        self.work_dir = work_dir
        self._plan = plan
        self._budget = budget_gb
        self._factory = transport_factory
        self._should_cancel = should_cancel

    # ---------------------------------------------------------------- #
    def _ensure_plan(self) -> tuple[EnginePlan, float]:
        if self._plan is not None:
            return self._plan, float(self._budget or 0.0)
        budget = self._budget
        if budget is None:
            from .hardware import detect_vram_budget_gb

            rep = detect_vram_budget_gb()
            budget = rep.budget_gb
            self.log(
                f"[硬件] 预算 {budget:.2f}GB（{rep.gpu_name or '无 GPU'}）· {rep.basis}"
            )
        plan = select_engine_by_budget(budget, has_cuda=budget > 0)
        self._plan = plan
        self._budget = budget
        return plan, budget

    # ---------------------------------------------------------------- #
    def run(self, input_path: str | Path, output_path: str | Path) -> ImageResult:
        t0 = time.time()
        meta: ImageMeta = load_image(input_path)
        self.log(f"[图片] {Path(input_path).name}: {meta.describe()}")
        if meta.note:
            self.log(f"[图片] 注意：{meta.note}")

        mask_res = build_image_mask(
            meta.bgr,
            self.opt.regions,
            mode=self.opt.mask_mode,
            expand=self.opt.mask_expand,
            min_confidence=self.opt.min_mask_confidence,
            log=self.log,
        )
        mask = mask_res.mask
        covered = int((mask > 0).sum())
        if covered == 0:
            raise ValueError("遮罩为空，无法修复（检查 --rect 是否落在图内）")
        self.log(
            f"[遮罩] {mask_res.mode} · 置信度 {mask_res.confidence:.2f} · "
            f"{covered} px · {covered / (meta.width * meta.height) * 100:.2f}% 画面"
        )

        if self.opt.preview:
            from ..core.mask import overlay_mask

            save_image(self.opt.preview, overlay_mask(meta.bgr, mask), quality=None)

        bbox = mask_bbox(mask, padding=self.opt.tile_context)
        if bbox is None:
            raise ValueError("遮罩包围盒为空")
        tiles = plan_tiles(
            bbox,
            (meta.height, meta.width),
            tile_max=self.opt.tile_max,
            overlap=self.opt.tile_overlap,
            context=self.opt.tile_context,
        )
        self.log(
            f"[分块] 包围盒 {bbox[2]}×{bbox[3]} → {len(tiles)} 块"
            f"（单块上限 {self.opt.tile_max or '不限'}）"
        )

        plan, budget = self._ensure_plan()
        self.log(f"[Engine] {plan.engine}（{plan.reason}）")

        # 每块当作"一帧"，一次 process() 处理全部 → 只启一次推理子进程
        frames = [meta.bgr[y : y + th, x : x + tw] for (x, y, tw, th) in tiles]
        masks = [mask[y : y + th, x : x + tw] for (x, y, tw, th) in tiles]

        sched = TaskScheduler(
            plan,
            SchedulerConfig(
                models_dir=self.models_dir,
                work_dir=self.work_dir,
                budget_gb=budget,
            ),
            transport_factory=self._factory,  # type: ignore[arg-type]
            log=self.log,
            should_cancel=self._should_cancel,
        )
        repaired = sched.process(frames, masks)

        acc = np.zeros_like(meta.bgr, np.float32)
        wsum = np.zeros(mask.shape, np.float32)
        for (x, y, tw, th), rep_img in zip(tiles, repaired):
            if rep_img.shape[:2] != (th, tw):
                rep_img = cv2.resize(rep_img, (tw, th), interpolation=cv2.INTER_LINEAR)
            wgt = _tile_weight(th, tw, self.opt.tile_overlap)
            acc[y : y + th, x : x + tw] += rep_img.astype(np.float32) * wgt[..., None]
            wsum[y : y + th, x : x + tw] += wgt

        filled = meta.bgr.copy()
        sel = mask > 0
        safe = np.maximum(wsum, 1e-6)
        blended = acc / safe[..., None]
        filled[sel] = np.clip(blended[sel], 0, 255).astype(np.uint8)

        out = save_image(
            output_path, filled, meta=meta, quality=self.opt.quality,
            keep_mode=self.opt.keep_mode,
        )
        self.log(f"[输出] {out}")

        return ImageResult(
            output=Path(out),
            engine=getattr(sched.stats, "engine_used", plan.engine),
            mask=mask,
            mode=mask_res.mode,
            tiles=len(tiles),
            elapsed_s=time.time() - t0,
            stats={
                "mask_confidence": round(mask_res.confidence, 3),
                "mask_pixels": covered,
                "mask_mode": mask_res.mode,
                "mask_fallback": mask_res.fallback_reason,
                "tiles": len(tiles),
                "engine": sched.stats.engine_used,
                "oom_shrinks": sched.stats.oom_shrinks,
                "engine_switches": sched.stats.engine_switches,
                "cancelled": sched.stats.cancelled,
                "events": sched.stats.events,
                "budget_gb": round(budget, 3),
            },
        )


def process_images(
    inputs: Sequence[str | Path],
    output_dir: str | Path,
    options: ImageOptions,
    *,
    suffix: str = "_cleaned",
    **kwargs,
) -> list[ImageResult]:
    """批量处理图片（顺序执行，共享同一份硬件预检）。"""
    outdir = Path(output_dir)
    outdir.mkdir(parents=True, exist_ok=True)
    pipe = ImagePipeline(options, **kwargs)
    results: list[ImageResult] = []
    for i, src in enumerate(inputs, 1):
        src = Path(src)
        dst = outdir / f"{src.stem}{suffix}{src.suffix}"
        pipe.log(f"[{i}/{len(inputs)}] {src.name}")
        results.append(pipe.run(src, dst))
    return results

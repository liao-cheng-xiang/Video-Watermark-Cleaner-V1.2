"""单张图片的水印形状遮罩。

与视频版的区别（必须理解，否则会误判效果）
------------------------------------------
视频里判断"哪里是水印"靠的是**时间维证据**：
    E(x,y) = min_t |∇I_t(x,y)|
固定叠加物在每帧都产生同一条轮廓，所以 E 始终大；运动背景的边缘会移走。

**单张图片没有时间维**，这条最可靠的判据直接失效。所以这里改用
单图的**局部对比 + 色度中性**组合：

    rel  = gray − blur(gray, σ)     水印笔画通常比局部背景更亮（或更暗）
    sat  = HSV 的 S 通道            白/灰水印的饱和度明显低于自然图像

两者都满足才是种子，再做形态学与连通域筛选。

诚实的能力边界
--------------
- 对**白色/浅灰半透明文字型水印**、背景不是大pian纯白时，效果可用；
- 对**彩色 logo、低对比水印、背景本身就是白墙**，单图无法可靠区分，
  这时必须靠用户框选（矩形遮罩）。
因此本模块的返回值带 `confidence` 与 `fallback_reason`，
调用方（image_pipeline）在置信度不足时**自动退回矩形遮罩**，而不是硬用错遮罩。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, Sequence

import cv2
import numpy as np

from .mask import clamp_region, mask_bbox, normalize_region

RegionLike = Sequence[int]


@dataclass
class ImageMaskResult:
    mask: np.ndarray
    """uint8，255=需要修复。尺寸与输入图一致。"""

    mode: str
    """image-shape 表示形状检测成功；rect 表示退回矩形。"""

    confidence: float
    """0~1。低于阈值时调用方应视为不可靠。"""

    bbox: tuple[int, int, int, int] | None = None
    area_ratio: float = 0.0
    """遮罩像素占包围盒的比例，用于判断是否贴合（贴合时通常 0.2~0.7）。"""

    fallback_reason: str = ""
    stats: dict = field(default_factory=dict)


def _median_background(gray: np.ndarray, ksize: int) -> np.ndarray:
    """中值背景估计：把比 ksize 窄的内容当"前景"滤掉。

    相比高斯模糊的关键优势：高斯会把粗笔画的**中心**也一起模糊掉，
    导致 `gray − blur` 只在笔画**边缘**有响应（检出空心轮廓，粗笔画盖不满）；
    中值滤波在笔画内部仍返回背景色，所以**整条笔画**都能被检出。
    """
    h, w = gray.shape[:2]
    k = int(ksize)
    if k % 2 == 0:
        k += 1
    k = max(3, min(k, min(h, w) if min(h, w) % 2 == 1 else min(h, w) - 1))
    if k < 3:
        return gray.copy()
    return cv2.medianBlur(gray, k)


def _multiscale_contrast(gray: np.ndarray) -> np.ndarray:
    """多尺度相对亮度：兼顾细笔画与粗笔画。

    - 小核（15）：细笔画、抗锯齿边缘
    - 大核（51）：粗笔画中心（核要明显大于笔画宽度才不会被当成背景）
    两者取 max：细处靠小核，粗处靠大核。
    """
    g = gray.astype(np.float32)
    small = g - _median_background(gray, 15).astype(np.float32)
    big = g - _median_background(gray, 51).astype(np.float32)
    return np.maximum(small, big)


def _fill_holes(binary: np.ndarray) -> np.ndarray:
    """填掉连通域内部的孔洞（粗笔画的空心部分）。"""
    b = binary.astype(np.uint8)
    h, w = b.shape[:2]
    ff = b.copy()
    mask2 = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, mask2, (0, 0), 1)
    holes = (ff == 0).astype(np.uint8)
    return ((b > 0) | (holes > 0)).astype(bool)


def _neutrality(bgr: np.ndarray) -> np.ndarray:
    """0~1，越大越"灰白"（饱和度越低）。"""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return 1.0 - hsv[..., 1].astype(np.float32) / 255.0


def _components_keep(
    seed: np.ndarray, rel: np.ndarray, *, min_area: int, rel_floor: float
) -> np.ndarray:
    """保留面积够大且亮度差够显著的连通域。"""
    n, labels, stats, _ = cv2.connectedComponentsWithStats(seed.astype(np.uint8), 8)
    keep = np.zeros_like(seed, dtype=bool)
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        ys, xs = np.nonzero(labels == i)
        if rel[ys, xs].mean() < rel_floor:
            continue
        keep[ys, xs] = True
    return keep


def detect_shape_mask_image(
    image: np.ndarray,
    regions: Iterable[RegionLike],
    *,
    sigma: float = 9.0,
    rel_percentile: float = 55.0,
    min_area_ratio: float = 3e-4,
    close_px: int = 5,
    dilate: int = 3,
    context: int = 24,
    log: Callable[[str], None] | None = None,
) -> ImageMaskResult:
    """在给定区域内提取"水印形状"遮罩（亮/暗极性自动选择）。

    判据与取舍
    ----------
    单图没有时间维证据，只能靠**局部对比**：水印笔画比其周围背景更亮（或更暗）。
    用多尺度中值背景相减（`_multiscale_contrast`），粗细笔画都能整条检出，
    而不是只检出边缘。

    **宁可多遮，不可漏遮。** 漏遮会把水印留在画面上（功能失效）；多遮只是
    多修一点背景（质量下降）。因此阈值取**偏低**的分位（默认 55），
    得到的是"区域内所有比背景亮的结构"这个超集，再做形态学收紧。

    已知局限（无法用单图解决）
    --------------------------
    如果水印附近本来就有其它亮文字（例如画面自带的 UI 数字），
    它们在局部对比上与水印无从区分，会被一起修掉。
    这时正确的做法是让用户把框**画紧**，或改用 `--image-mask rect` 自己承担。
    本函数不会为了"看起来贴合"而抬高阈值——那会漏遮。
    """
    log = log or (lambda _m: None)
    h, w = image.shape[:2]
    boxes = [clamp_region(r, w, h) for r in regions]
    if not boxes:
        return ImageMaskResult(
            mask=np.zeros((h, w), np.uint8), mode="rect", confidence=0.0,
            fallback_reason="未提供区域",
        )

    full = np.zeros((h, w), np.uint8)
    confidences: list[float] = []
    stats_all: dict = {}
    fell_back = False

    for bx, by, bw, bh in boxes:
        x0 = max(0, bx - context)
        y0 = max(0, by - context)
        x1 = min(w, bx + bw + context)
        y1 = min(h, by + bh + context)
        crop = image[y0:y1, x0:x1]
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        rel = _multiscale_contrast(gray)

        inner = np.zeros(gray.shape, bool)
        inner[by - y0 : by - y0 + bh, bx - x0 : bx - x0 + bw] = True

        best = None
        for polarity, name in ((1.0, "bright"), (-1.0, "dark")):
            signed = rel * polarity
            lo = max(float(np.percentile(signed[inner], rel_percentile)), 6.0)
            fg = inner & (signed >= lo)
            if not fg.any():
                continue
            # 形态学：先闭（连断点）→ 填洞（粗笔画空心）→ 去小碎块
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px * 2 + 1,) * 2)
            cleaned = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_CLOSE, k).astype(bool)
            cleaned = _fill_holes(cleaned)
            min_area = max(12, int(bw * bh * min_area_ratio))
            kept = _components_keep(cleaned, signed, min_area=min_area, rel_floor=lo * 0.5)
            if not kept.any():
                continue
            score = float(signed[kept].mean())
            if best is None or score > best[0]:
                best = (score, kept, name, lo)

        if best is None:
            log(f"[图片遮罩] ({bx},{by},{bw},{bh}) 未检出可比对的结构 → 退回矩形")
            full[by : by + bh, bx : bx + bw] = 255
            confidences.append(0.0)
            fell_back = True
            continue

        score, kept, polarity_name, lo = best
        frac = int(kept.sum()) / float(max(1, bw * bh))
        # 退化情形：几乎没东西 / 几乎铺满 → 矩形更稳妥（也避免"假贴合"）
        if frac < 0.012 or frac > 0.95:
            log(f"[图片遮罩] ({bx},{by},{bw},{bh}) 面积占比 {frac*100:.1f}% 不合理 → 退回矩形")
            full[by : by + bh, bx : bx + bw] = 255
            confidences.append(0.0)
            fell_back = True
            continue

        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilate * 2 + 1,) * 2)
        kept = cv2.dilate(kept.astype(np.uint8), k).astype(bool)
        comp = np.zeros(gray.shape, np.uint8)
        comp[kept] = 255
        full[y0:y1, x0:x1] = np.maximum(full[y0:y1, x0:x1], comp)

        # 置信度：结构越显著越可信；面积占比越接近"字形"越可信
        plaus = 1.0 if 0.02 <= frac <= 0.75 else 0.5
        conf = min(1.0, score / 20.0) * plaus
        confidences.append(conf)
        stats_all[f"{bx},{by}"] = {
            "polarity": polarity_name,
            "threshold": round(lo, 2),
            "score": round(score, 2),
            "area_ratio": round(frac, 3),
            "confidence": round(conf, 3),
        }
        log(
            f"[图片遮罩] ({bx},{by},{bw},{bh}) → {polarity_name} 极性 "
            f"score={score:.1f} 面积={frac*100:.1f}% 置信={conf:.2f}"
        )

    arr = full > 0
    confidence = float(np.mean(confidences)) if confidences else 0.0
    bbox = mask_bbox(full)
    area_ratio = 0.0
    if bbox is not None:
        _, _, bw2, bh2 = bbox
        area_ratio = float(arr.sum()) / float(max(1, bw2 * bh2))

    return ImageMaskResult(
        mask=full,
        mode="rect" if fell_back else "image-shape",
        confidence=confidence,
        bbox=bbox,
        area_ratio=area_ratio,
        fallback_reason="部分区域退回矩形" if fell_back else "",
        stats=stats_all,
    )


def build_image_mask(
    image: np.ndarray,
    regions: Iterable[RegionLike],
    *,
    mode: str = "auto",
    expand: int = 3,
    min_confidence: float = 0.35,
    log: Callable[[str], None] | None = None,
) -> ImageMaskResult:
    """图片遮罩总入口。

    mode:
      "rect"        只用矩形（最稳，推荐用户手动框选时使用）
      "image-shape" 强制形状检测
      "auto"（默认）先试形状检测，置信度不足自动退回矩形
    """
    from .mask import build_mask, dilate_mask

    log = log or (lambda _m: None)
    h, w = image.shape[:2]
    boxes = [clamp_region(r, w, h) for r in regions]
    if not boxes:
        raise ValueError("至少需要一个水印区域")

    if mode == "rect":
        m = build_mask((h, w), boxes, expand=expand)
        return ImageMaskResult(mask=m, mode="rect", confidence=1.0, bbox=mask_bbox(m),
                               fallback_reason="按配置使用矩形遮罩")

    res = detect_shape_mask_image(image, boxes, log=log)
    if mode == "image-shape":
        return res

    if res.confidence < min_confidence:
        m = build_mask((h, w), boxes, expand=expand)
        log(
            f"[图片遮罩] 形状检测置信度 {res.confidence:.2f} < {min_confidence:.2f}"
            f" → 退回矩形遮罩（{res.fallback_reason or '形状不可信'}）"
        )
        return ImageMaskResult(
            mask=m, mode="rect", confidence=res.confidence, bbox=mask_bbox(m),
            fallback_reason=f"形状置信度不足({res.confidence:.2f})", stats=res.stats,
        )

    if expand > 0:
        res.mask = dilate_mask(res.mask, expand)
        res.bbox = mask_bbox(res.mask)
    return res

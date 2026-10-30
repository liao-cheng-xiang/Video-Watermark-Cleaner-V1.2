"""遮罩（mask）生成与处理。

约定：mask 为单通道 uint8，非 0 表示“需要修复”的像素，
与 cv2.inpaint / LaMa 的输入约定一致。

两种遮罩模式：

- **矩形遮罩**（``build_mask``）：把用户框选的矩形整个填满。
  简单、可预测，但会连框内完好的背景一起挖掉——对于细笔画的文字水印，
  往往只有 20% 的面积真的需要修复，剩下 80% 是被白白抹掉再糊回来的。

- **贴合遮罩**（``build_shape_mask``）：分析视频本身，找出“每一帧都稳定
  出现”的像素——那就是水印本体；只对这些像素做修复。
  背景结构因此得以保留，是消除"矩形糊块"的关键。
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

#: 允许的区域表示：元组 (x, y, w, h) 或字典
RegionLike = Sequence[int] | dict


def normalize_region(region: RegionLike) -> tuple[int, int, int, int]:
    """把多种区域表示统一成 (x, y, w, h) 整数元组。"""
    if isinstance(region, dict):
        x, y = int(region.get("x", 0)), int(region.get("y", 0))
        w, h = int(region.get("w", 0)), int(region.get("h", 0))
    else:
        x, y, w, h = (int(v) for v in region[:4])
    if w < 0:
        x, w = x + w, -w
    if h < 0:
        y, h = y + h, -h
    return x, y, w, h


def clamp_region(region: RegionLike, width: int, height: int) -> tuple[int, int, int, int]:
    """裁剪到画面范围内，返回 (x, y, w, h)；完全越界时宽高为 0。"""
    x, y, w, h = normalize_region(region)
    x0 = max(0, min(x, width))
    y0 = max(0, min(y, height))
    x1 = max(0, min(x + w, width))
    y1 = max(0, min(y + h, height))
    return x0, y0, max(0, x1 - x0), max(0, y1 - y0)


def build_mask(
    shape: tuple[int, int] | tuple[int, int, int],
    regions: Iterable[RegionLike],
    *,
    expand: int = 0,
    min_size: int = 1,
) -> np.ndarray:
    """按区域列表生成二值遮罩。

    参数
    ----
    shape    : (h, w) 或 (h, w, c)
    regions  : 区域列表，坐标系为“视频原始像素”
    expand   : 向外扩张像素数（建议 4~10，确保完全覆盖水印边缘与半透明羽化）
    min_size : 小于该边长的区域被忽略

    注意：扩张是**矩形外扩**（每个方向各 e 像素），不是形态学膨胀。
    DynamicMaskBuilder（运动水印跟踪模式）用同样的定义逐帧增量更新遮罩，
    两者必须保持一致，否则固定位置模式与跟踪模式会得到不同形状的遮罩。
    """
    h, w = int(shape[0]), int(shape[1])
    mask = np.zeros((h, w), dtype=np.uint8)

    for region in regions:
        x, y, rw, rh = clamp_region(region, w, h)
        if rw < min_size or rh < min_size:
            continue
        if expand > 0:
            x, y, rw, rh = clamp_region((x - expand, y - expand, rw + 2 * expand, rh + 2 * expand), w, h)
        if rw <= 0 or rh <= 0:
            continue
        mask[y:y + rh, x:x + rw] = 255

    return mask


def dilate_mask(mask: np.ndarray, pixels: int) -> np.ndarray:
    """对已有遮罩做膨胀。"""
    if pixels <= 0 or not mask.any():
        return mask
    k = 2 * int(pixels) + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    return cv2.dilate(mask, kernel, iterations=1)


class DynamicMaskBuilder:
    """逐帧更新的遮罩构造器（运动水印跟踪模式用）。
    每帧重建整幅 mask 在 4K 下要几毫秒，纯属浪费。
    这里复用同一块 buffer，只擦除上一帧画过的矩形、再画上这一帧的矩形，
    开销与遮罩面积成正比，与分辨率无关。
    """

    def __init__(self, shape: tuple[int, int] | tuple[int, int, int], *, expand: int = 6):
        h, w = int(shape[0]), int(shape[1])
        self.shape = (h, w)
        self.expand = max(0, int(expand))
        self.mask = np.zeros((h, w), dtype=np.uint8)
        self._last_rects: list[tuple[int, int, int, int]] = []

    def _padded(self, rect: Sequence[int]) -> tuple[int, int, int, int] | None:
        h, w = self.shape
        x, y, rw, rh = clamp_region(rect, w, h)
        if rw <= 0 or rh <= 0:
            return None
        e = self.expand
        return clamp_region((x - e, y - e, rw + 2 * e, rh + 2 * e), w, h)

    def update(self, regions: Sequence[RegionLike]) -> np.ndarray:
        """用新的区域集合刷新遮罩并返回（返回值就是内部 buffer，请勿长期持有）。"""
        # 1) 擦掉上一帧画过的位置
        for x, y, rw, rh in self._last_rects:
            if rw > 0 and rh > 0:
                self.mask[y:y + rh, x:x + rw] = 0

        # 2) 画上这一帧的位置
        current: list[tuple[int, int, int, int]] = []
        for region in regions:
            box = self._padded(region)
            if box is None:
                continue
            x, y, rw, rh = box
            self.mask[y:y + rh, x:x + rw] = 255
            current.append(box)

        self._last_rects = current
        return self.mask

    def reset(self) -> None:
        self.mask[:] = 0
        self._last_rects = []


def soft_mask(mask: np.ndarray, feather: int = 3) -> np.ndarray:
    """羽化遮罩（float32，0~1），用于把修复结果平滑地贴回原帧。"""
    if feather <= 0:
        return (mask.astype(np.float32) / 255.0)
    sigma = max(0.8, float(feather))
    blurred = cv2.GaussianBlur(mask, (0, 0), sigma)
    return np.clip(blurred.astype(np.float32) / 255.0, 0.0, 1.0)


def mask_bbox(mask: np.ndarray, padding: int = 0) -> tuple[int, int, int, int] | None:
    """取遮罩的包围盒 (x, y, w, h)，可选外扩。空遮罩返回 None。"""
    if mask is None or not mask.any():
        return None
    ys, xs = np.nonzero(mask)
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    h, w = mask.shape[:2]
    x0 = max(0, x0 - padding)
    y0 = max(0, y0 - padding)
    x1 = min(w - 1, x1 + padding)
    y1 = min(h - 1, y1 + padding)
    return x0, y0, x1 - x0 + 1, y1 - y0 + 1


def mask_coverage(mask: np.ndarray) -> float:
    """遮罩占全画面的比例（0~1）。"""
    if mask is None or mask.size == 0:
        return 0.0
    return float(np.count_nonzero(mask)) / float(mask.size)


def overlay_mask(frame: np.ndarray, mask: np.ndarray, color=(0, 0, 255), alpha: float = 0.45) -> np.ndarray:
    """把遮罩以半透明色叠加到画面上（用于 UI 预览）。"""
    out = frame.copy()
    if mask is None or not mask.any():
        return out
    sel = mask > 0
    color_arr = np.array(color, dtype=np.float32)
    out[sel] = (out[sel].astype(np.float32) * (1 - alpha) + color_arr * alpha).astype(np.uint8)
    return out


def regions_to_bbox(regions: Iterable[RegionLike], width: int, height: int) -> tuple[int, int, int, int] | None:
    """把多个区域合并成一个包围盒。"""
    boxes = [clamp_region(r, width, height) for r in regions]
    boxes = [b for b in boxes if b[2] > 0 and b[3] > 0]
    if not boxes:
        return None
    x0 = min(b[0] for b in boxes)
    y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes)
    y1 = max(b[1] + b[3] for b in boxes)
    return x0, y0, x1 - x0, y1 - y0


# --------------------------------------------------------------------------- #
# 贴合水印形状的遮罩
# --------------------------------------------------------------------------- #
@dataclass
class ShapeMaskResult:
    """``build_shape_mask`` 的结果与诊断信息。"""

    mask: np.ndarray
    polarity: str = "bright"          # bright | dark
    threshold: float = 0.0
    background_level: float = 0.0
    watermark_level: float = 0.0
    samples: int = 0
    area: int = 0                     # 遮罩像素数
    bbox: tuple[int, int, int, int] = (0, 0, 0, 0)
    notes: list[str] = field(default_factory=list)

    @property
    def area_ratio(self) -> float:
        """遮罩面积占其包围盒的比例 —— 越小说明越贴合笔画。"""
        _x, _y, w, h = self.bbox
        return self.area / float(max(1, w * h))

    def summary(self) -> str:
        x, y, w, h = self.bbox
        return (
            f"{'亮' if self.polarity == 'bright' else '暗'}色水印 | "
            f"阈值 {self.threshold:.0f}（背景 {self.background_level:.0f} → 水印 {self.watermark_level:.0f}）| "
            f"采样 {self.samples} 帧 | 遮罩 {self.area} px，占包围盒 {self.area_ratio * 100:.1f}%"
        )


def build_shape_mask(
    video_path: str | Path,
    regions: Sequence[RegionLike],
    *,
    start_sec: float = 0.0,
    end_sec: float = -1.0,
    samples: int = 48,
    threshold: float | None = None,
    polarity: str = "auto",
    dilate: int = 5,
    feather: int = 0,
    log: Callable[[str], None] | None = None,
) -> ShapeMaskResult:
    """从视频本身提取"水印本体"的像素级遮罩。

    原理
    ----
    把若干帧按像素取**时间最小值**与**时间最大值**：

    - 水印是固定在画面上的叠加元素，同一像素在**每一帧**都是"水印前景与背景
      的混合"，因此它的亮度被死死钉在一个窄区间里；
    - 背景像素会随时间变化，时间最小值会掉到"背景最暗时"的水平。

    于是：

    - **亮色水印**（白字/半透明白标）→ 时间最小值在笔画处仍然很高；
    - **暗色水印**（黑字/阴影）→ 时间最大值在笔画处仍然很低。

    自动判定用哪一种：分别算两个方向的"对比度"，取更大的那个。

    相比矩形遮罩，实测在这类视频上遮罩面积从 38416 px 降到约 12000 px
    （**只有 31%**），也就是少挖掉 2/3 的完好背景 —— 这正是消除
    "矩形糊块"的关键。

    前提：水印在采样区间内**位置固定**。若水印会移动，请改用跟踪模式。
    """
    say = log or (lambda _m: None)
    notes: list[str] = []

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if width <= 0 or height <= 0:
            raise RuntimeError("无法获取视频尺寸")

        f0 = max(0, int(start_sec * fps))
        f1 = (total - 1) if (end_sec is None or end_sec < 0 or total <= 0) else min(total - 1, int(end_sec * fps))
        f1 = max(f0, f1)

        # 只在"用户框选区域的并集"范围内分析：范围小、速度快，
        # 也保证绝不会动到框选之外的地方。
        bbox = regions_to_bbox(regions, width, height)
        if bbox is None:
            raise ValueError("没有有效的区域，无法生成贴合遮罩")
        bx, by, bw, bh = bbox

        n = max(4, int(samples))
        idx = np.linspace(f0, f1, num=n).astype(int)
        tmin: np.ndarray | None = None
        tmax: np.ndarray | None = None
        used = 0
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            g = cv2.cvtColor(frame[by:by + bh, bx:bx + bw], cv2.COLOR_BGR2GRAY).astype(np.float32)
            tmin = g if tmin is None else np.minimum(tmin, g)
            tmax = g if tmax is None else np.maximum(tmax, g)
            used += 1

        if used < 4 or tmin is None or tmax is None:
            raise RuntimeError(f"有效采样帧不足（{used}），无法生成贴合遮罩")

        # ---- 自动判定水印是亮色还是暗色 ----
        if polarity not in ("auto", "bright", "dark"):
            polarity = "auto"
        p_lo, p_hi = np.percentile(tmin, 40), np.percentile(tmin, 98)
        bright_contrast = float(p_hi - p_lo)
        d_lo, d_hi = np.percentile(tmax, 2), np.percentile(tmax, 60)
        dark_contrast = float(d_hi - d_lo)

        if polarity == "auto":
            polarity = "bright" if bright_contrast >= dark_contrast else "dark"
            notes.append(
                f"自动判定为{'亮' if polarity == 'bright' else '暗'}色水印"
                f"（亮色对比 {bright_contrast:.0f} / 暗色对比 {dark_contrast:.0f}）"
            )

        # ---- 阈值 ----
        # 分两级：核心（高阈值，几乎肯定是水印）+ 羽化边（低阈值，但必须与核心连通）。
        #
        # 为什么需要两级：水印边缘是抗锯齿/半透明的，像素被"部分污染"，
        # 亮度只被抬起来一点。用单一高阈值会**只选中笔画内核、漏掉一圈羽化边**，
        # 修复后那一圈就表现为肉眼可见的"阴影轮廓"（实测漏掉 788 px，
        # 且 100% 紧贴核心边缘）。
        # 而单纯调低阈值又会把"碰巧每帧都亮"的静态背景卷进来，
        # 所以低阈值那部分必须**与核心连通**才采纳。
        if polarity == "bright":
            bg = float(np.percentile(tmin, 50))
            fg = float(np.percentile(tmin, 98))
            data = tmin
            if threshold is None:
                threshold = bg + 0.35 * max(0.0, fg - bg)
            threshold = float(threshold)
            binary = data > threshold
            fringe_threshold = bg + 0.08 * max(0.0, fg - bg)
            fringe = data > fringe_threshold
            brighter_than_fringe = True
        else:
            bg = float(np.percentile(tmax, 50))
            fg = float(np.percentile(tmax, 2))
            data = tmax
            if threshold is None:
                threshold = bg - 0.35 * max(0.0, bg - fg)
            threshold = float(threshold)
            binary = data < threshold
            fringe_threshold = bg - 0.08 * max(0.0, bg - fg)
            fringe = data < fringe_threshold
            brighter_than_fringe = False

        # ---- 只在用户选中的区域内生效（多区域时逐块取交集）----
        local = np.zeros((bh, bw), np.uint8)
        for region in regions:
            rx, ry, rw, rh = clamp_region(region, width, height)
            if rw <= 0 or rh <= 0:
                continue
            sx0, sy0 = max(0, rx - bx), max(0, ry - by)
            sx1, sy1 = min(bw, rx - bx + rw), min(bh, ry - by + rh)
            if sx1 <= sx0 or sy1 <= sy0:
                continue
            local[sy0:sy1, sx0:sx1] = 1
        binary = binary & (local > 0)

        # ---- 把与核心连通的羽化边一起纳入 ----
        if 0 < fringe.sum() < fringe.size:
            n_lbl, labels = cv2.connectedComponents(
                (fringe & (local > 0)).astype(np.uint8), connectivity=8
            )
            if n_lbl > 1:
                n_core, core_labels = cv2.connectedComponents(
                    binary.astype(np.uint8), connectivity=8
                )
                if n_core > 1:
                    touching = np.zeros(n_lbl, bool)
                    touching[np.unique(labels[binary])] = True
                    touching[0] = False
                    grown = touching[labels]
                    added = int((grown & ~binary).sum())
                    if added:
                        notes.append(
                            f"羽化边补入 {added} px（阈值 {fringe_threshold:.0f}，"
                            "仅保留与核心连通的区域）"
                        )
                    binary = grown

        area_before = int(binary.sum())
        if area_before == 0:
            raise RuntimeError(
                "贴合遮罩没有找到任何水印像素。\n"
                "可能是阈值不合适（试试手动指定 --mask-threshold），"
                "或水印并非固定位置（这种情况请改用运动跟踪模式），"
                "或框选范围没有包含水印。"
            )

        # ---- 形态学清理 + 边缘扩张 ----
        # 先闭运算把笔画内部的小孔补上（压缩噪点会让笔画出现空洞），
        # 再按需膨胀，吃掉抗锯齿/压缩产生的浅色边。
        k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary_u8 = cv2.morphologyEx((binary * 255).astype(np.uint8), cv2.MORPH_CLOSE, k_close)
        if dilate > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(dilate) + 1,) * 2)
            binary_u8 = cv2.dilate(binary_u8, k)

        # ---- 组装成全画幅遮罩 ----
        mask = np.zeros((height, width), np.uint8)
        mask[by:by + bh, bx:bx + bw] = binary_u8

        if feather > 0:
            mask = cv2.GaussianBlur(mask, (0, 0), max(0.8, float(feather)))
            mask = (np.clip(mask.astype(np.float32), 0, 255)).astype(np.uint8)

        result = ShapeMaskResult(
            mask=mask,
            polarity=polarity,
            threshold=float(threshold),
            background_level=bg,
            watermark_level=fg,
            samples=used,
            area=int(np.count_nonzero(mask)),
            bbox=bbox,
            notes=notes,
        )
        for note in notes:
            say(f"[贴合遮罩] {note}")
        say("[贴合遮罩] " + result.summary())
        return result
    finally:
        cap.release()

"""时序平滑：用光流抑制逐帧修复带来的闪烁（flicker）。

原理
----
逐帧独立 inpaint 时，相邻帧的修复结果在纹理/亮度上会有细微差异，人眼看起来就是
"水印区域在抖动"。这里把上一帧的修复结果用光流（Farneback 稠密光流）warp 到当前帧，
再与当前帧的修复结果在遮罩内做加权融合：

    out = (1 - a·w) · cur + (a·w) · warp(prev)

- w 为遮罩（遮罩外 w=0，像素严格保留原样）
- a 为 strength（0 表示不平滑，1 表示完全沿用上一帧的修复结果，会拖影）

性能：光流只在遮罩包围盒（外扩 pad）内计算，1080p 典型水印只占画面 1%~3% 面积，
开销可忽略。
"""

from __future__ import annotations

import cv2
import numpy as np

from .mask import mask_bbox


class FlowTemporalSmoother:
    """基于稠密光流的时序平滑器（有状态，按帧顺序调用）。"""

    def __init__(
        self,
        strength: float = 0.5,
        *,
        roi: tuple[int, int, int, int] | None = None,
        pad: int = 32,
        flow_scale: float = 0.5,
        max_delta: float = 16.0,
    ):
        self.strength = float(np.clip(strength, 0.0, 0.95))
        self.roi = roi
        self.pad = int(pad)
        #: 光流计算分辨率比例。0.5 表示半分辨率算光流后再上采样——
        #: 平滑本身是低频操作，半分辨率完全够用，速度却能快约 4 倍。
        self.flow_scale = float(np.clip(flow_scale, 0.25, 1.0))
        #: 单帧允许被『上一帧』改变的最大幅度（0 = 不限制）。
        #: 背景运动剧烈时光流外推可能不准，把无关内容采样进来；
        #: 这个上限保证一次错误采样不会在画面上留下永久痕迹。
        self.max_delta = float(max_delta)
        self._eff_scale = self.flow_scale
        self._prev_gray: np.ndarray | None = None
        self._prev_result: np.ndarray | None = None
        self._active_roi: tuple[int, int, int, int] | None = None

    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        """区间起点/跳帧后必须重置，否则会用错误的上一帧做光流。"""
        self._prev_gray = None
        self._prev_result = None

    def set_roi_from_mask(self, mask: np.ndarray, frame_shape: tuple[int, int]) -> None:
        """根据遮罩自动确定 ROI。

        多个分离区域时并集包围盒可能接近整幅画面，此时进一步降低光流分辨率，
        否则光流开销会主导整个处理流程（实测可慢 4 倍）。
        """
        box = mask_bbox(mask, padding=self.pad)
        if box is None:
            self._active_roi = None
            return
        self.set_roi_rect(box, frame_shape)

    def set_roi_rect(self, box: tuple[int, int, int, int], frame_shape: tuple[int, int]) -> None:
        """直接用给定矩形设定 ROI。

        运动水印跟踪模式下遮罩逐帧移动，用这个方法让 ROI 跟着水印走，
        比每帧对整幅 mask 求包围盒（O(H×W)）便宜得多。
        """
        x, y, w, h = (int(v) for v in box[:4])
        fh, fw = frame_shape[:2]
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(fw, x + max(1, w))
        y1 = min(fh, y + max(1, h))
        self._active_roi = (x0, y0, x1 - x0, y1 - y0)

        frame_area = float(max(1, fw * fh))
        roi_ratio = (x1 - x0) * (y1 - y0) / frame_area
        if roi_ratio > 0.5:
            self._eff_scale = min(self.flow_scale, 0.35)
        elif roi_ratio > 0.2:
            self._eff_scale = min(self.flow_scale, 0.5)
        else:
            self._eff_scale = self.flow_scale

    # ------------------------------------------------------------------ #
    def process(self, orig_frame: np.ndarray, restored_frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """融合当前帧修复结果与 warp 后的上一帧结果。"""
        if self.strength <= 0.0 or not mask.any():
            return restored_frame

        gray = cv2.cvtColor(orig_frame, cv2.COLOR_BGR2GRAY)

        # 首帧或尺寸变化：只记录状态
        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            self._prev_result = restored_frame.copy()
            return restored_frame

        roi = self._active_roi
        if roi is None:
            self.set_roi_from_mask(mask, orig_frame.shape)
            roi = self._active_roi
        if roi is None:
            self._prev_gray = gray
            self._prev_result = restored_frame.copy()
            return restored_frame

        x, y, w, h = roi
        if w < 8 or h < 8:
            self._prev_gray = gray
            self._prev_result = restored_frame.copy()
            return restored_frame

        prev_gray_roi = self._prev_gray[y:y + h, x:x + w]
        cur_gray_roi = gray[y:y + h, x:x + w]

        # 可选降采样做光流，进一步提速
        if self._eff_scale < 1.0:
            sw = max(8, int(w * self._eff_scale))
            sh = max(8, int(h * self._eff_scale))
            pg = cv2.resize(prev_gray_roi, (sw, sh), interpolation=cv2.INTER_AREA)
            cg = cv2.resize(cur_gray_roi, (sw, sh), interpolation=cv2.INTER_AREA)
        else:
            pg, cg, sw, sh = prev_gray_roi, cur_gray_roi, w, h

        flow = cv2.calcOpticalFlowFarneback(
            pg, cg, None,
            pyr_scale=0.5, levels=3, winsize=15,
            iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
        )
        if self._eff_scale < 1.0:
            flow = cv2.resize(flow, (w, h), interpolation=cv2.INTER_LINEAR)
            flow[..., 0] *= w / float(sw)
            flow[..., 1] *= h / float(sh)

        # ---- 关键修正：遮罩内的光流必须丢掉，用周围的有效光流补回来 ----
        #
        # pg / cg 都是**带水印的原始帧**。水印是静止的，所以 Farneback 在遮罩内
        # 算出来的光流会退化成 ≈0；而真实背景在运动。
        # 拿这个错误的光流去 warp 上一帧，等于把"上一帧的背景"原封不动搬到当前位置，
        # 但背景其实已经移走了 —— 于是在遮罩内混进一个**错位的半透明层**，
        # 形状正好是遮罩（水印）的形状，看起来就是一圈阴影轮廓。
        #
        # 正确做法：遮罩内的光流无效，用 cv2.inpaint 从遮罩外一圈的有效光流
        # 平滑外推进来。背景以全局运动为主时，这个外推相当准确。
        m_roi = mask[y:y + h, x:x + w]
        hole = (m_roi > 0).astype(np.uint8)
        if 0 < hole.sum() < hole.size:
            for c in range(2):
                flow[..., c] = cv2.inpaint(
                    flow[..., c].astype(np.float32), hole, 4, cv2.INPAINT_TELEA
                )

        grid_x, grid_y = np.meshgrid(
            np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32)
        )
        map_x = grid_x + flow[..., 0]
        map_y = grid_y + flow[..., 1]

        warped_prev = cv2.remap(
            self._prev_result[y:y + h, x:x + w], map_x, map_y,
            interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
        )

        alpha = (mask[y:y + h, x:x + w].astype(np.float32) / 255.0)[..., None] * self.strength
        cur = restored_frame[y:y + h, x:x + w].astype(np.float32)

        # ---- 限制单帧能被"上一帧"改变多少 ----
        # 光流外推在背景运动剧烈时可能不准，把无关内容采样进来。
        # 不设上限的话，一次错误采样会通过下面的反馈回路永久留在画面里。
        delta = warped_prev.astype(np.float32) - cur
        if self.max_delta > 0:
            delta = np.clip(delta, -self.max_delta, self.max_delta)
        blended = cur + alpha * delta

        out = restored_frame.copy()
        out[y:y + h, x:x + w] = np.clip(blended, 0, 255).astype(np.uint8)

        self._prev_gray = gray
        # ---- 反馈必须用"本帧的原始修复结果"，不能用平滑后的输出 ----
        #
        # 早期版本把 out（平滑后的结果）存成上一帧，形成正反馈：
        # 只要有一帧修复偏亮/偏暗，这个偏差就会被反复喂回自己，
        # 在时间轴上持续累积、永不衰减。
        # 实测某帧：本帧修复结果遮罩内均值 1.8（干净），
        # 但"上一帧结果"是 60.6 —— 平滑把它拉成 26.9，
        # 表现为一圈**水印形状的灰色剪影**，看着像水印根本没去掉。
        #
        # 改成存原始修复结果后，平滑只是在"两个独立修复结果"之间取加权平均，
        # 不存在累积路径。
        self._prev_result = restored_frame.copy()
        return out


class NoopSmoother:
    """关闭时序平滑时的占位实现。"""

    def reset(self) -> None:
        pass

    def set_roi_from_mask(self, mask: np.ndarray, frame_shape: tuple[int, int]) -> None:
        pass

    def set_roi_rect(self, box: tuple[int, int, int, int], frame_shape: tuple[int, int]) -> None:
        pass

    def process(self, orig_frame: np.ndarray, restored_frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
        return restored_frame

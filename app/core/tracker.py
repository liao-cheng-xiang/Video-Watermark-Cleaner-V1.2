"""运动水印跟踪。

适用场景：水印/台标位置会移动（缓慢漂移、随镜头平移、角标位移），
一次框选后需要逐帧重新定位。

为什么不用 OpenCV 的 TrackerCSRT / TrackerKCF？
1. 那套 API 在 4.5.x 之后被挪到 `cv2.legacy`，不同发行版/版本可用性不一致，
   pip 装的 opencv-python 上经常直接 `AttributeError`；
2. 通用跟踪器是给"任意目标"设计的（要处理形变、遮挡、纹理变化），
   而水印是**刚性、高对比、形状不变的图案**——这正是模板匹配的最佳场景，
   精度更高、开销更低。

本模块的策略（两段式，兼顾快慢运动）：

    ① 速度外推    用上一帧的位移做线性预测，缩小搜索范围
    ② 模板匹配    在预测位置 ±search_radius 内做归一化互相关（可降采样加速）
                  → 给出精确位置 + 置信度
    ③ 相位相关兜底 当 ② 的置信度不足（水印跳变、被短暂遮挡）时，
                  用相位相关在更大窗口内估计整体位移，捕捉大跳变
    ④ 丢失处理    连续 N 帧都找不到就锁定在最后位置并计为 lost，
                  由调用方决定是否告警或回退成固定位置遮罩

坐标一律为**视频原始像素**，与界面框选、mask 生成保持同一坐标系。
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from .mask import clamp_region

#: cv2.phaseCorrelate(src1, src2) 返回的就是"内容从 src1 移动到 src2 的位移"。
#: 该结论由 tests/test_tracker.py::test_phase_sign 用已知位移断言验证过
#: （曾误设为 -1 导致快速移动时跟踪完全失效，务必不要再改回去）。
PHASE_SIGN = 1.0


@dataclass
class TrackResult:
    """单帧、单区域的跟踪结果。"""

    rect: tuple[int, int, int, int]
    score: float = 0.0          # 模板匹配置信度 0~1
    dx: float = 0.0             # 相对上一帧的位移
    dy: float = 0.0
    lost: bool = False
    used_phase: bool = False    # 本帧是否靠相位相关救回
    clipped: bool = False       # 是否被画面边界裁剪过

    def as_rect(self) -> tuple[int, int, int, int]:
        return self.rect


@dataclass
class TrackStats:
    """一次跟踪过程的统计（用于界面的「测试跟踪」）。"""

    frames: int = 0             # update() 调用次数（= 视频帧数）
    lost: int = 0               # 丢失的 区域·帧 数
    region_frames: int = 0
    phase_rescues: int = 0
    scores: list[float] = field(default_factory=list)
    centers: list[tuple[int, int]] = field(default_factory=list)
    max_jump: float = 0.0
    min_score_seen: float = 1.0

    def add(self, result: TrackResult) -> None:
        self.region_frames += 1
        self.scores.append(result.score)
        self.min_score_seen = min(self.min_score_seen, result.score)
        if result.lost:
            self.lost += 1
        if result.used_phase:
            self.phase_rescues += 1
        jump = float(np.hypot(result.dx, result.dy))
        self.max_jump = max(self.max_jump, jump)
        self.centers.append((result.rect[0] + result.rect[2] // 2,
                             result.rect[1] + result.rect[3] // 2))

    @property
    def avg_score(self) -> float:
        return float(np.mean(self.scores)) if self.scores else 0.0

    @property
    def lost_ratio(self) -> float:
        return self.lost / self.region_frames if self.region_frames else 0.0

    def summary(self) -> str:
        if not self.frames:
            return "未跟踪任何帧"
        return (
            f"跟踪 {self.frames} 帧 | 平均置信度 {self.avg_score:.3f} | "
            f"最低 {self.min_score_seen:.3f} | 丢失 {self.lost} 区域·帧"
            f"（{self.lost_ratio * 100:.1f}%）| 相位相关救回 {self.phase_rescues} 次 | "
            f"最大单帧位移 {self.max_jump:.1f}px"
        )

    def verdict(self) -> tuple[bool, str]:
        """给出"跟踪是否可靠"的结论，供界面提示用户。"""
        if not self.region_frames:
            return False, "没有采集到跟踪数据。"
        if self.lost_ratio > 0.25:
            return False, (
                f"丢失率 {self.lost_ratio * 100:.0f}% 偏高，跟踪不可靠。\n"
                "建议：把框选范围稍微放大（多包含一点水印周围的稳定背景），"
                "或提高「搜索半径」，或改回固定位置模式。"
            )
        if self.avg_score < 0.55:
            return False, (
                f"平均置信度只有 {self.avg_score:.2f}，匹配不稳定。\n"
                "建议：确认框选是否完整覆盖了水印图案，或降低「最低置信度」。"
            )
        return True, (
            f"跟踪可用：平均置信度 {self.avg_score:.2f}，"
            f"丢失率 {self.lost_ratio * 100:.1f}%。"
        )


# --------------------------------------------------------------------------- #
# 单区域跟踪器
# --------------------------------------------------------------------------- #
class TemplateTracker:
    """基于模板匹配 + 相位相关兜底的单目标跟踪器。

    用法：
        tr = TemplateTracker(search_radius=20)
        tr.init(frame0, (x, y, w, h))
        for frame in frames:
            result = tr.update(frame)      # result.rect 即当前帧水印位置
    """

    def __init__(
        self,
        *,
        search_radius: int = 16,
        min_score: float = 0.5,
        refine_scale: float = 0.5,
        phase_pad: int = 16,
        phase_min_response: float = 0.05,
        scales: Sequence[float] = (1.0,),
        smooth: float = 0.5,
        template_update: float = 0.0,
        max_lost: int = 30,
    ):
        """
        参数
        ----
        search_radius      : 模板匹配搜索半径（像素）。水印单帧位移超过它就会依赖相位相关兜底
        min_score          : 接受模板匹配结果的最低置信度（TM_CCOEFF_NORMED，0~1）
        refine_scale       : 匹配时的降采样比例。0.5 = 在 1/2 分辨率上匹配，
                             精度损失约 1~2px（有 mask expand 兜底，无影响），速度约快 4 倍
        phase_pad          : 相位相关窗口的外扩量
        phase_min_response : 相位相关的最低响应，低于它认为估计不可信
        scales             : 参与的尺度候选（画面有缩放时用，如 (0.96, 1.0, 1.04)）
        smooth             : 速度平滑系数，越大越平滑、对突变反应越慢
        template_update    : 模板 EMA 更新率，0 = 永不更新（水印是固定图案，推荐 0）
        max_lost           : 连续丢失多少帧后视为严重丢失
        """
        self.search_radius = max(2, int(search_radius))
        self.min_score = float(min_score)
        self.refine_scale = float(np.clip(refine_scale, 0.25, 1.0))
        self.phase_pad = max(4, int(phase_pad))
        self.phase_min_response = float(phase_min_response)
        self.scales = [float(s) for s in scales] or [1.0]
        self.smooth = float(np.clip(smooth, 0.0, 0.95))
        self.template_update = float(np.clip(template_update, 0.0, 0.5))
        self.max_lost = int(max_lost)

        self.rect: tuple[int, int, int, int] = (0, 0, 0, 0)
        self.x = self.y = 0.0
        self.vx = self.vy = 0.0
        self.lost_count = 0
        self.initialized = False

        self._template: np.ndarray | None = None      # 灰度模板（原始尺度）
        #: [(scale, 全分辨率模板, 降采样模板), ...] —— 每实例独立，避免多区域串味
        self._variants: list[tuple[float, np.ndarray, np.ndarray]] = []
        self._prev_gray: np.ndarray | None = None
        self._prev_box: tuple[int, int, int, int] | None = None

    # ------------------------------------------------------------------ #
    def init(self, frame: np.ndarray, rect: Sequence[int]) -> bool:
        """用第一帧和初始框初始化。框太小或模板无纹理时返回 False。"""
        h, w = frame.shape[:2]
        x, y, rw, rh = clamp_region(rect, w, h)
        if rw < 8 or rh < 8:
            return False

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        patch = gray[y:y + rh, x:x + rw].copy()
        # 纯色区域做 TM_CCOEFF_NORMED 会退化成 0/0，直接拒绝
        if float(np.std(patch)) < 3.0:
            return False

        self._template = patch
        self.x, self.y = float(x), float(y)
        self.vx = self.vy = 0.0
        self.rect = (x, y, rw, rh)
        self.lost_count = 0
        # 相位相关窗口外扩量：至少要保证窗口显著大于水印本身，
        # 否则可检测的位移上限（约窗口尺寸的一半）会小于水印自身的尺寸。
        self._phase_pad_eff = max(self.phase_pad, int(round(min(rw, rh) * 0.5)))
        self._build_variants()

        self._prev_gray = gray
        self._prev_box = (x, y, rw, rh)
        self.initialized = True
        return True

    def _build_variants(self) -> None:
        """预计算各尺度下的模板（含降采样版本），避免每帧重复缩放。"""
        assert self._template is not None
        s = self.refine_scale
        th, tw = self._template.shape[:2]
        variants: list[tuple[float, np.ndarray, np.ndarray]] = []
        for scale in self.scales:
            if abs(scale - 1.0) < 1e-6:
                full = self._template
            else:
                nw, nh = max(6, int(round(tw * scale))), max(6, int(round(th * scale)))
                full = cv2.resize(self._template, (nw, nh), interpolation=cv2.INTER_AREA)
            small = full if s >= 1.0 else cv2.resize(full, None, fx=s, fy=s,
                                                     interpolation=cv2.INTER_AREA)
            variants.append((scale, full, small))
        self._variants = variants

    # ------------------------------------------------------------------ #
    def _match(
        self, gray: np.ndarray, cx: float, cy: float, radius: int
    ) -> tuple[float, float, float, float]:
        """在 (cx, cy) 附近搜索最佳匹配。

        返回 (score, 模板左上角 x, 模板左上角 y, 命中的尺度)。
        失败返回 score = -1。
        """
        img_h, img_w = gray.shape[:2]
        s = self.refine_scale
        best_score, best_x, best_y, best_scale = -1.0, float(cx), float(cy), 1.0

        for scale, full, small in self._variants:
            sh, sh_w = full.shape[:2]
            x0 = int(round(cx)) - radius
            y0 = int(round(cy)) - radius
            x1 = x0 + sh_w + 2 * radius
            y1 = y0 + sh + 2 * radius

            pad_l, pad_t = max(0, -x0), max(0, -y0)
            pad_r, pad_b = max(0, x1 - img_w), max(0, y1 - img_h)
            sub = gray[max(0, y0):min(img_h, y1), max(0, x0):min(img_w, x1)]
            if sub.size == 0:
                continue
            if pad_l or pad_t or pad_r or pad_b:
                sub = cv2.copyMakeBorder(sub, pad_t, pad_b, pad_l, pad_r, cv2.BORDER_REPLICATE)

            if s < 1.0:
                sub_s = cv2.resize(sub, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
                tmpl_s = small
            else:
                sub_s, tmpl_s = sub, small

            if sub_s.shape[0] < tmpl_s.shape[0] or sub_s.shape[1] < tmpl_s.shape[1]:
                continue

            res = cv2.matchTemplate(sub_s, tmpl_s, cv2.TM_CCOEFF_NORMED)
            if not np.isfinite(res).all():
                continue
            _minv, maxv, _minl, maxl = cv2.minMaxLoc(res)
            if maxv > best_score:
                # 降采样坐标 → 原图坐标。sub 的左上角恰好等于 (x0, y0)（见上面的补边逻辑）
                best_score = float(maxv)
                best_x = x0 + maxl[0] / s
                best_y = y0 + maxl[1] / s
                best_scale = scale
        return best_score, best_x, best_y, best_scale

    # ------------------------------------------------------------------ #
    def update(self, frame: np.ndarray) -> TrackResult:
        """在当前帧定位水印。"""
        if not self.initialized or self._template is None:
            return TrackResult(self.rect, 0.0, 0.0, 0.0, lost=True)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img_h, img_w = gray.shape[:2]
        rw, rh = self.rect[2], self.rect[3]

        # ---- ① 位移估计：优先相位相关 ----
        # 相位相关在"窗口内以水印为主"时非常准（实测响应常达 0.9+），
        # 而且能直接捕捉远超 search_radius 的位移。
        # 早期版本只用速度外推定搜索中心，结果在运动方向反转的那一帧
        # 预测冲过头 30+px，搜索窗完全错过真值，反而接受了窗口边缘的伪匹配。
        center_x = self.x + self.vx
        center_y = self.y + self.vy
        radius = self.search_radius
        phase_shift = None
        if self._prev_gray is not None and self._prev_box is not None:
            phase_shift = self._phase_shift(self._prev_gray, gray, self._prev_box)
        if phase_shift is not None:
            sdx, sdy, _resp = phase_shift
            center_x = self.x + sdx
            center_y = self.y + sdy
            # 相位已经准到 1px 内，模板匹配只需小半径精修（也顺带避免远处伪匹配）
            radius = min(self.search_radius, 6)

        # ---- ② 模板匹配精修 ----
        score, nx, ny, scale = self._match(gray, center_x, center_y, radius)
        used_phase = phase_shift is not None

        # ---- ③ 精修失败 → 退回速度外推 + 全半径再试一次 ----
        if score < self.min_score and used_phase:
            score2, nx2, ny2, scale2 = self._match(
                gray, self.x + self.vx, self.y + self.vy, self.search_radius
            )
            if score2 > score:
                score, nx, ny, scale = score2, nx2, ny2, scale2
                used_phase = False

        # ---- ④ 接受 / 丢失 ----
        accepted = score >= self.min_score
        dx = dy = 0.0
        if accepted:
            dx = nx - self.x
            dy = ny - self.y
            if abs(scale - 1.0) > 1e-6:
                # 尺度发生变化：按新尺寸重建模板
                new_rw = max(8, min(img_w, int(round(rw * scale))))
                new_rh = max(8, min(img_h, int(round(rh * scale))))
                px, py = int(round(nx)), int(round(ny))
                patch = gray[py:py + new_rh, px:px + new_rw]
                if patch.shape[0] >= 8 and patch.shape[1] >= 8 and float(np.std(patch)) >= 3.0:
                    rw, rh = new_rw, new_rh
                    self._template = patch.copy()
                    self._build_variants()
            self.vx = self.smooth * self.vx + (1.0 - self.smooth) * dx
            self.vy = self.smooth * self.vy + (1.0 - self.smooth) * dy
            self.x, self.y = nx, ny
            self.lost_count = 0
        else:
            self.lost_count += 1
            self.vx *= 0.5
            self.vy *= 0.5

        # ---- ⑤ 边界裁剪 ----
        ix, iy = int(round(self.x)), int(round(self.y))
        x, y, cw, ch = clamp_region((ix, iy, rw, rh), img_w, img_h)
        if cw < 8 or ch < 8:
            self.lost_count += 1
            accepted = False
            x, y = max(0, min(img_w - 8, ix)), max(0, min(img_h - 8, iy))
            cw, ch = max(8, min(8, img_w - x)), max(8, min(8, img_h - y))
        clipped = (x, y, cw, ch) != (ix, iy, rw, rh)
        self.rect = (x, y, cw, ch)

        # ---- ⑥ 可选模板更新（默认关闭：水印是固定图案，更新反而会引入漂移）----
        if accepted and self.template_update > 0 and self._template is not None:
            patch = gray[y:y + ch, x:x + cw]
            if patch.shape == self._template.shape:
                self._template = cv2.addWeighted(
                    self._template, 1.0 - self.template_update, patch, self.template_update, 0
                )
                self._build_variants()

        self._prev_gray = gray
        self._prev_box = self.rect

        return TrackResult(
            rect=self.rect,
            score=float(max(0.0, score)),
            dx=float(dx),
            dy=float(dy),
            lost=not accepted,
            used_phase=used_phase,
            clipped=clipped,
        )

    # ------------------------------------------------------------------ #
    def _phase_shift(
        self,
        prev_gray: np.ndarray,
        cur_gray: np.ndarray,
        prev_box: tuple[int, int, int, int],
    ) -> tuple[float, float, float] | None:
        """用相位相关估计 prev_box 窗口内的整体位移（可捕捉远超 search_radius 的跳变）。"""
        h, w = prev_gray.shape[:2]
        x, y, rw, rh = prev_box
        p = getattr(self, "_phase_pad_eff", self.phase_pad)
        x0, y0 = max(0, x - p), max(0, y - p)
        x1, y1 = min(w, x + rw + p), min(h, y + rh + p)
        if x1 - x0 < 16 or y1 - y0 < 16:
            return None

        a = prev_gray[y0:y1, x0:x1]
        b = cur_gray[y0:y1, x0:x1]
        if float(np.std(a)) < 2.0:
            return None
        try:
            (dx, dy), response = cv2.phaseCorrelate(np.float32(a), np.float32(b))
        except cv2.error:
            return None
        if not np.isfinite(dx) or not np.isfinite(dy):
            return None
        if response < self.phase_min_response:
            return None
        return PHASE_SIGN * float(dx), PHASE_SIGN * float(dy), float(response)


# --------------------------------------------------------------------------- #
# 多区域跟踪
# --------------------------------------------------------------------------- #
class MultiRegionTracker:
    """对多个水印区域分别跟踪，并汇总统计。"""

    def __init__(self, regions: Sequence[Sequence[int]], **kwargs):
        self.regions = [tuple(int(v) for v in r[:4]) for r in regions]
        self.trackers = [TemplateTracker(**kwargs) for _ in self.regions]
        self.stats = TrackStats()
        self.initialized = False
        self.active: list[int] = list(range(len(self.regions)))

    def init(self, frame: np.ndarray) -> list[int]:
        """初始化；返回初始化失败（区域太小或没纹理）的区域下标。"""
        failed = []
        for i, (tr, rect) in enumerate(zip(self.trackers, self.regions, strict=True)):
            if not tr.init(frame, rect):
                failed.append(i)
        self.active = [i for i in range(len(self.regions)) if i not in failed]
        self.initialized = True
        return failed

    def update(self, frame: np.ndarray) -> list[TrackResult]:
        results: list[TrackResult] = []
        for tr in self.trackers:
            r = tr.update(frame)
            results.append(r)
            self.stats.add(r)
        self.stats.frames += 1
        return results

    def rects(self) -> list[tuple[int, int, int, int]]:
        return [tr.rect for tr in self.trackers]


# --------------------------------------------------------------------------- #
# 便捷函数：试跑跟踪（界面「测试跟踪」/ CLI --track-test）
# --------------------------------------------------------------------------- #
def preview_track(
    video_path: str,
    regions: Sequence[Sequence[int]],
    *,
    start_sec: float = 0.0,
    end_sec: float = -1.0,
    max_samples: int = 150,
    log: Callable[[str], None] | None = None,
    **tracker_kwargs,
) -> tuple[TrackStats, list[tuple[int, int, int, int]]]:
    """从 start_sec 起逐帧跟踪（最多 max_samples 帧），返回统计与最终位置。

    用于在正式处理前判断跟踪是否可靠——比跑完一整段再发现跟丢划算得多。
    """
    say = log or (lambda _m: None)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        f0 = max(0, int(start_sec * fps))
        f1 = total - 1 if end_sec is None or end_sec < 0 else min(total - 1, int(end_sec * fps))
        f1 = min(max(f1, f0), f0 + max_samples - 1)

        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError("无法读取起始帧")

        tracker = MultiRegionTracker(regions, **tracker_kwargs)
        failed = tracker.init(frame)
        if failed:
            say(f"[跟踪] 警告：区域 {[i + 1 for i in failed]} 太小或缺乏纹理，将保持固定位置。")

        while True:
            if tracker.stats.frames >= (f1 - f0):
                break
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            tracker.update(frame)

        say("[跟踪] " + tracker.stats.summary())
        return tracker.stats, tracker.rects()
    finally:
        cap.release()

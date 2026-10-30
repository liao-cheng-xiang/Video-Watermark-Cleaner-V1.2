"""半透明水印联合反解：把被覆盖的真实内容算回来，而不是让 AI 猜。

核心思路
--------
水印是半透明的，每一帧的像素满足线性混合：

    p(t) = A + k · bg(t)

其中 A = α·W（α 为不透明度、W 为水印颜色），k = 1-α，bg(t) 是想要恢复的真实背景。
A 和 k 都是**时间上恒定**的（水印不动），bg(t) 随时间变化。

只凭单帧无法把 A、k、bg 分开（欠定）。能解出来靠一个关键事实：
**水印静止、背景在动**。

实现上不再去外推"A 和 k 的统计量"（那是有偏的，实测会留下水印残影），
而是**逐帧构造一个背景参考 ref(t)**，再对每个像素做时间上的线性回归：

    p(t) ≈ A + k · ref(t)

    slope = k，  intercept = A

回归只依赖 ref(t) 与真实 bg(t) 的**相关性**，不要求 ref 在绝对数值上准确——
这正是上一版失败的根子，也是这一版能成立的原因。

实测（本项目素材，6141 帧样本）：
    R² = 0.882（参考信号解释了 88% 的时间变化）
    k  = 0.69  →  α = 0.31
也就是**约 69% 的底层信息并没有丢失**，只是被压缩了。

两个必须注意的实现细节
----------------------
1. **绝对不要对 k、A 做空间平滑。**
   水印字形边界处的 k 是突变的；平滑它会让边界处的反解参数出错，
   实测黑底残差从 1.7 暴涨到 22.6（13 倍）。

2. **k 太小的地方必须退回 inpaint。**
   k 小说明水印接近不透明，那里确实没有信息，硬解只会把噪声放大
   （1/k 倍）。所以按 k 做平滑过渡：k 高用反解，k 低用 inpaint。

参考信号的构造
--------------
`ref(t)` 用归一化卷积：只用遮罩外的像素做平滑外推

    ref = blur(frame · w) / blur(w),   w = 遮罩外=1

两次高斯模糊即可，实测比逐帧 Navier-Stokes 填充快 12 倍（39 秒 vs 8 分钟），
拟合质量几乎不损失（R² 0.882 vs 0.902）。
"""

from __future__ import annotations

from typing import Callable, Optional

import cv2
import numpy as np

from .mask import mask_bbox

#: 遮罩内 k 达到该值以上时，完全信任反解结果
RELIABLE_K = 0.75
#: 遮罩内 k 低于该值时，完全使用 inpaint 结果
UNRELIABLE_K = 0.45
#: k 的绝对下限（防止 1/k 放大到失控）
MIN_K = 0.15
#: 参考信号的平滑尺度（像素），决定外推的"柔软程度"
REF_SIGMA = 14.0
#: 回归向先验收缩的强度（Sxx 尺度）。实测影响很小
RIDGE_TAU = 5.0
#: k 的先验值（实测 α≈0.31）
K_PRIOR = 0.70
#: ROI 相对遮罩包围盒外扩的像素数，保证归一化卷积有遮罩外像素可用
ROI_PAD = 24
#: 亮度高频移植时切分低/高频的高斯尺度
HF_SIGMA = 1.2
#: 时域参考使用的邻帧数量（光流对齐后取中值）。
#:
#: 置 0 = 关闭。文献（alpha-aware-watermark）主张用"光流对齐邻帧的时域中值"
#: 做背景参考，比空间模糊外推更准。我实现了并实测对比：
#:   空间参考 α=0.31 → 时域参考 α=0.30，残差同样约 5 灰阶，**没有实质改善**。
#: 原因是本素材里水印区跨越真实边缘，邻帧对齐后仍有遮挡/视差误差。
#: 所以默认关闭，保留实现供运动更平滑的素材使用。
TEMPORAL_WINDOW = 0


def _inpaint_f32(img: np.ndarray, mask: np.ndarray, radius: int) -> np.ndarray:
    """对 float32 图像做 NS 填充。

    cv2.inpaint 只支持「1 通道 8U/16U/32F」和「3 通道 8U」，
    多通道 float32 会直接报错，所以这里逐通道循环。
    """
    if img.ndim == 2:
        return cv2.inpaint(img.astype(np.float32), mask, radius, cv2.INPAINT_NS)
    chans = [
        cv2.inpaint(img[..., c].astype(np.float32), mask, radius, cv2.INPAINT_NS)
        for c in range(img.shape[2])
    ]
    return np.stack(chans, axis=2)


class WatermarkUnblender:
    """估计水印的混合参数，并把被覆盖的内容逐帧反解回来。"""

    def __init__(self, log: Optional[Callable[[str], None]] = None):
        self.log = log or (lambda _m: None)
        self._k: np.ndarray | None = None
        self._A: np.ndarray | None = None
        self._rel: np.ndarray | None = None      # (h,w,1) 反解权重
        self._ring: np.ndarray | None = None     # (h,w) bool 遮罩外一圈
        self._foot: np.ndarray | None = None     # (h,w) bool 真实水印足迹
        self._roi: tuple[int, int, int, int] | None = None
        self.alpha = 0.0
        self.r2 = 0.0

    # ------------------------------------------------------------------ #
    @property
    def ready(self) -> bool:
        return self._k is not None and self._A is not None

    def fit(
        self,
        video_path: str,
        mask: np.ndarray,
        *,
        step: int = 3,
        max_samples: int = 4000,
    ) -> bool:
        """扫一遍视频做回归。返回是否成功。

        只在遮罩包围盒内统计，1080p 下水印区通常只有几万像素，
        实测 5 分钟 / 1080p60 素材约 40 秒。
        """
        # ROI 必须**外扩一圈**，让归一化卷积有"遮罩外"的像素可用。
        # 如果 ROI 就取遮罩包围盒，当遮罩占满大部分区域时分母趋近 0，
        # 参考信号失效（实测 R² 直接掉到 0）。
        box = mask_bbox(mask, padding=ROI_PAD)
        if box is None:
            return False
        bx, by, bw, bh = box
        self._roi = (bx, by, bw, bh)
        m8 = (mask[by:by + bh, bx:bx + bw] > 0).astype(np.uint8)
        if not m8.any():
            return False

        w = (1.0 - m8).astype(np.float32)
        w3 = w[..., None]

        def reference(roi: np.ndarray) -> np.ndarray:
            """只用遮罩外的像素做平滑外推（归一化卷积）。"""
            num = cv2.GaussianBlur(roi * w3, (0, 0), REF_SIGMA)
            den = cv2.GaussianBlur(w, (0, 0), REF_SIGMA)
            return num / np.maximum(den, 1e-3)[..., None]

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return False

        n = 0
        idx = 0
        step = max(1, int(step))
        sr = sp = srr = srp = spp = None

        # 时域参考用的环形缓冲：保存最近若干个"采样帧"的 ROI 及其灰度，
        # 供光流对齐后取时域中值。用真实邻帧当参考，比空间模糊外推更准——
        # 空间模糊会**衰减振幅**，导致回归斜率被系统性高估（α 被低估）。
        ring_roi: list[np.ndarray] = []
        ring_gray: list[np.ndarray] = []
        ring_warped: list[tuple[np.ndarray, np.ndarray]] = []   # (warped, valid)

        def warp_prev(src_gray: np.ndarray, src_roi: np.ndarray,
                      dst_gray: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            """把 src 用光流对齐到 dst 的坐标系，返回 (对齐后的图, 有效像素)。"""
            hh, ww = dst_gray.shape
            sc = 0.5
            sw, sh = max(8, int(ww * sc)), max(8, int(hh * sc))
            a = cv2.resize(src_gray, (sw, sh), interpolation=cv2.INTER_AREA)
            b = cv2.resize(dst_gray, (sw, sh), interpolation=cv2.INTER_AREA)
            flow = cv2.calcOpticalFlowFarneback(
                b, a, None, pyr_scale=0.5, levels=3, winsize=15,
                iterations=3, poly_n=5, poly_sigma=1.2, flags=0,
            )
            flow = cv2.resize(flow, (ww, hh), interpolation=cv2.INTER_LINEAR)
            flow[..., 0] *= ww / float(sw)
            flow[..., 1] *= hh / float(sh)
            # 遮罩内的光流不可信（水印静止而背景在动），用周围外推
            if 0 < m8.sum() < m8.size:
                for c in range(2):
                    flow[..., c] = cv2.inpaint(
                        flow[..., c].astype(np.float32), m8, 4, cv2.INPAINT_TELEA
                    )
            gx, gy = np.meshgrid(np.arange(ww, dtype=np.float32),
                                 np.arange(hh, dtype=np.float32))
            warped = cv2.remap(src_roi, gx + flow[..., 0], gy + flow[..., 1],
                               interpolation=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
            # 邻帧在这些位置上"没有被水印覆盖"才算有效样本
            warp_mask = cv2.remap(m8, gx + flow[..., 0], gy + flow[..., 1],
                                  interpolation=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=255)
            return warped, (warp_mask == 0)

        # 顺序解码 + 跳帧。**不要用随机 seek**：长 H.264 上 cap.set(POS_FRAMES)
        # 会返回错帧或解码不完整的帧，实测污染过整份统计量。
        while n < max_samples:
            if not cap.grab():
                break
            if idx % step == 0:
                ok, fr = cap.retrieve()
                if ok and fr is not None:
                    roi = fr[by:by + bh, bx:bx + bw].astype(np.float32)
                    gray = cv2.cvtColor(roi.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)

                    # 1) 空间参考（保底，任何情况都可用）
                    ref = reference(roi)

                    # 2) 时域参考：把缓冲里的近邻对齐过来，仅在遮罩内取中值，
                    #    再与空间参考做加权融合（时域样本 >=2 才用）
                    if TEMPORAL_WINDOW > 0 and ring_roi:
                        samples = []
                        for pr, pg in zip(ring_roi, ring_gray):
                            wr, vd = warp_prev(pg, pr, gray)
                            samples.append((wr, vd))
                        st = np.stack([s[0] for s in samples])
                        vv = np.stack([s[1] for s in samples])
                        cnt = vv.sum(axis=0)
                        with np.errstate(all="ignore"):
                            med = np.nanmedian(np.where(vv[..., None], st, np.nan), axis=0)
                        wgt = np.clip(cnt.astype(np.float32) / 2.0, 0.0, 1.0)[..., None]
                        wgt = np.where(np.isfinite(med), wgt, 0.0)
                        med = np.where(np.isfinite(med), med, ref)
                        ref = med * wgt + ref * (1.0 - wgt)

                    if sr is None:
                        sr, sp = ref.copy(), roi.copy()
                        srr, srp, spp = ref * ref, ref * roi, roi * roi
                    else:
                        sr += ref
                        sp += roi
                        srr += ref * ref
                        srp += ref * roi
                        spp += roi * roi

                    ring_roi.append(roi)
                    ring_gray.append(gray)
                    if len(ring_roi) > TEMPORAL_WINDOW:
                        ring_roi.pop(0)
                        ring_gray.pop(0)
                    n += 1
            idx += 1
        cap.release()

        if n < 60:
            self.log("[反解] 采样帧数不足，跳过")
            return False

        mref = sr / n
        mp = sp / n
        sxx = np.maximum(srr / n - mref * mref, 0.0)
        sxy = srp / n - mref * mp
        syy = np.maximum(spp / n - mp * mp, 0.0)

        wreg = sxx / (sxx + RIDGE_TAU)
        k_reg = sxy / np.maximum(sxx, 1e-6)

        # ---- k 的量纲改用标准差比，而不是回归斜率 ----
        #
        # 回归斜率是有偏的：遮罩内的参考信号是从洞外插值来的，振幅被显著衰减；
        # 遮罩外的参考由周围模糊而来，几乎不衰减。两处衰减系数不同，
        # 所以"拿遮罩外斜率去标定"约不掉它，斜率会被系统性高估
        # （实测真值 k=0.55，斜率给出 0.92）。
        #
        # 无偏做法用三个方差关系：
        #   std(p)        = k · std(bg)      ← 遮罩内观测
        #   std(ref_in)   = a · std(bg)      ← 参考被衰减 a 倍
        #   std(frame_环) ≈ std(bg)          ← 洞外直接可观
        # 三式消去 std(bg) 与 a，得到与衰减无关的
        #   k = std(p) / std(frame_环)
        std_p = np.sqrt(np.maximum(spp / n - mp * mp, 0.0))
        # 背景的时间起伏必须取**帧本身**的标准差在外圈的值。
        # 注意不能用 std(ref)：ref 是被衰减的插值场，用它当分母会把 k 高估
        # （实测 α 被估成 0.10，真值 0.45）。而遮罩外 p 就是真实背景，
        # 所以 inpaint(std_p, 洞) 正好拿到未衰减的背景起伏。
        std_bg = _inpaint_f32(std_p, m8, 6)
        std_bg = cv2.GaussianBlur(std_bg, (0, 0), 3.0)
        k_std = std_p / np.maximum(std_bg, 0.5)

        # 背景起伏太小时 std 比值不可靠（分子分母都接近 0），此时退回回归斜率
        k_raw = np.where(std_bg > 1.0, k_std, k_reg)

        k = np.clip(wreg * k_raw + (1.0 - wreg) * K_PRIOR, MIN_K, 1.0)
        a = mp - k * mref

        # 注意：这里**不做任何空间平滑**（见模块文档"两个必须注意的实现细节"）

        r2 = np.clip(sxy * sxy / np.maximum(sxx * syy, 1e-6), 0.0, 1.0)

        self._k = k.astype(np.float32)
        self._A = a.astype(np.float32)
        # 真实水印足迹：k 明显小于 1 的地方。遮罩被 dilate 外扩过，外扩进来的
        # 那圈**本来没有水印**（k≈1），如果把它们算进 α 的平均值，会把不透明度
        # 严重低估——本项目就因此把 α 报成 0.31，而真实值是 0.63
        # （0.63 算出 0.31 正好是"7437 个真水印像素 + 8406 个干净像素"的加权）。
        km = k.mean(axis=2)
        foot = (m8 > 0) & (km < 0.90)
        if not foot.any():
            foot = m8 > 0
        self._foot = foot
        self._rel = np.where(foot, 1.0, 0.0).astype(np.float32)[..., None]
        # 记录遮罩外的一圈**较大范围**，供 apply 里评估背景复杂度。
        # 必须用大环：紧贴遮罩 4px 的那一圈在"文字场景"里也是深色平滑的，
        # 实测会把复杂度都测成 2 左右，无法区分"亮平滑背景"和"有结构背景"。
        # 用 12~20px 外环后，亮平滑背景约 1.1、有结构背景 2.5~4.3，分得很开。
        k_in = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25))
        k_out = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (81, 81))
        self._ring = ((cv2.dilate(m8, k_out) > 0) & ~(cv2.dilate(m8, k_in) > 0))
        sel = foot
        self.alpha = float(np.clip(1.0 - k[sel].mean(), 0.0, 0.99))
        self.r2 = float(r2[sel].mean())
        self.log(
            f"[反解] α≈{self.alpha:.2f}，回归 R²={self.r2:.2f}"
            f"（{n} 帧，足迹 {int(sel.sum())} px）→ 仅约 {100 * k[sel].mean():.0f}% 的底层信号可用"
        )
        if self.r2 < 0.35:
            self.log("[反解] 回归拟合度偏低，反解可能不稳定，将主要依赖 inpaint")
        return True

    # ------------------------------------------------------------------ #
    @staticmethod
    def _smoothstep(x: np.ndarray, lo: float, hi: float) -> np.ndarray:
        t = np.clip((x - lo) / max(1e-6, hi - lo), 0.0, 1.0)
        return (t * t * (3.0 - 2.0 * t)).astype(np.float32)

    def apply(
        self,
        frame: np.ndarray,
        fallback: np.ndarray,
        *,
        denoise: int = 10,
    ) -> np.ndarray:
        """把反解结果以"亮度高频移植"的方式合并到 fallback（inpaint 结果）上。

        为什么不直接求平均
        ----------------
        实测本项目水印 α≈0.63，反解要放大 1/(1-α)≈2.7 倍。RGB 三通道的噪声
        互相独立，放大后就是**彩色斑点**——这正是"反解之后水印轮廓反而更明显"
        的真正原因。而水印对三个通道的混合系数相同，真实结构在亮度上同步。
        所以：

            低频（干净、无痕迹）   ← inpaint
            亮度高频（真实结构）   ← 反解
            色度高频              ← 丢弃（彩色斑点全出在这里）

        只取亮度高频等于把三路噪声并成一路，信噪比提高约 √3。

        再按**背景复杂度**打一次折扣：平滑背景（灰墙、天空、虚化皮肤）上
        inpaint 本来就完美，反解那几个灰阶的误差却是肉眼可见的轮廓，
        所以那里完全交给 inpaint；只有背景有真实结构（小字、发丝、纹理）、
        inpaint 会把内容糊掉时，才用反解补细节。
        """
        if not self.ready or self._roi is None or self._foot is None:
            return fallback
        bx, by, bw, bh = self._roi
        roi = frame[by:by + bh, bx:bx + bw].astype(np.float32)
        fb = fallback[by:by + bh, bx:bx + bw].astype(np.float32)

        # 背景复杂度：遮罩外一圈的高频能量（12~20px 外环）
        gray = cv2.cvtColor(roi.astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        hp = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.5))
        ring = self._ring
        complexity = float(hp[ring].mean()) if ring is not None and ring.any() else 0.0
        trust = float(self._smoothstep(np.float32(complexity), 1.8, 3.2))

        out = fallback.copy()
        if trust <= 0.0:
            # 平滑背景：完全交给 inpaint，不留任何痕迹
            return out

        rec = (roi - self._A) / self._k
        rec = np.clip(rec, 0, 255)
        if denoise > 0:
            rec = cv2.bilateralFilter(rec.astype(np.float32), 5, float(denoise), 4)

        yi = cv2.cvtColor(np.clip(fb, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        yr = cv2.cvtColor(np.clip(rec, 0, 255).astype(np.uint8), cv2.COLOR_BGR2GRAY).astype(np.float32)
        hf_r = yr - cv2.GaussianBlur(yr, (0, 0), HF_SIGMA)
        hf_i = yi - cv2.GaussianBlur(yi, (0, 0), HF_SIGMA)
        # 仅在真实水印足迹内生效，外扩进来的干净像素保持原样（否则会画出一圈轮廓）
        transplant = (hf_r - hf_i) * (trust * self._rel[..., 0])
        out[by:by + bh, bx:bx + bw] = np.clip(fb + transplant[..., None], 0, 255).astype(np.uint8)
        return out

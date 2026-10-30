"""自动检测水印区域。

三种手段，按“零依赖 → 需要模型”排列：

1. detect_static_overlay —— 纯 OpenCV 时序统计，无需任何模型。
   思路：固定位置水印在整段视频里**时间方差极低**（像素几乎不变），
   但它本身有**明显的空间边缘**（文字/图标轮廓）。把这两个条件取交集，
   再做形态学闭运算与连通域分析，就能框出候选区域。

2. YoloOnnxDetector —— 加载用户自行训练的 YOLO ONNX 模型检测水印/台标。
   注意：通用 COCO YOLO 检测不到水印，必须用你自己标注的数据训练。

3. SamRefiner —— 用 SAM/SAM2 把检测框细化为像素级遮罩（可选）。

重要说明：自动检测只是**辅助**，水印与画面内容在很多场景下本质不可分
（例如纯色背景上的不透明台标、静止画面上的水印）。请务必在预览中人工确认/微调。
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .mask import clamp_region


@dataclass
class Detection:
    """一个检测结果（视频原始像素坐标）。"""

    x: int
    y: int
    w: int
    h: int
    score: float = 1.0
    label: str = "watermark"

    def as_rect(self) -> tuple[int, int, int, int]:
        return self.x, self.y, self.w, self.h

    def iou(self, other: Detection) -> float:
        ax1, ay1, ax2, ay2 = self.x, self.y, self.x + self.w, self.y + self.h
        bx1, by1, bx2, by2 = other.x, other.y, other.x + other.w, other.y + other.h
        ix = max(0, min(ax2, bx2) - max(ax1, bx1))
        iy = max(0, min(ay2, by2) - max(ay1, by1))
        inter = ix * iy
        if inter <= 0:
            return 0.0
        union = self.w * self.h + other.w * other.h - inter
        return inter / union if union > 0 else 0.0


# --------------------------------------------------------------------------- #
# 1. 时序统计法（无需模型）
# --------------------------------------------------------------------------- #
def detect_static_overlay(
    video_path: str | Path,
    *,
    start_sec: float = 0.0,
    end_sec: float = -1.0,
    samples: int = 40,
    work_width: int = 1280,
    edge_percentile: float = 97.0,
    edge_absolute_min: float = 10.0,
    std_threshold: float = 4.0,
    close_px: int = 21,
    min_area_ratio: float = 2e-5,
    max_regions: int = 6,
    dilate: int = 8,
    log: Callable[[str], None] | None = None,
) -> list[Detection]:
    """检测固定位置的水印/台标区域。

    核心判据：**时序最小梯度**（temporal-minimum gradient）

        对每一帧求空间梯度幅值 |∇I_t|，再对时间取逐像素最小值：
            E(x,y) = min_t |∇I_t(x,y)|

    固定位置的叠加元素（水印、台标、时间戳底框）在**每一帧**都产生同一条轮廓，
    所以 E 在这些位置始终很大；而运动背景的边缘会随时间移走，某些帧该处没有边缘，
    最小值就被拉低。这个判据对**半透明水印**同样有效（透明度只削弱幅值，不改变
    "轮廓始终存在"这一事实），比单纯的时间方差法稳健得多。

    辅助判据：时间方差极小且边缘较强的像素（不透明水印的实心内部）一并纳入。

    已知局限（请务必人工确认）：
    - 完全静止的镜头里，整个画面都是"静态"的，会误报 → 请改用手动框选；
    - 水印与画面内容颜色接近、对比度极低时可能漏检；
    - 检测结果是**候选框**，建议在预览中微调后再处理。
    """
    say = log or (lambda _m: None)
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if total <= 0 or width <= 0:
            raise RuntimeError("视频信息不完整，无法自动检测")

        f0 = max(0, int(start_sec * fps))
        f1 = total - 1 if end_sec is None or end_sec < 0 else min(total - 1, int(end_sec * fps))
        if f1 <= f0:
            f0, f1 = 0, total - 1

        idxs = np.linspace(f0, f1, num=int(min(samples, max(2, f1 - f0 + 1)))).astype(int)

        scale = 1.0
        if width > work_width:
            scale = work_width / float(width)
        ww, wh = max(16, int(width * scale)), max(16, int(height * scale))

        edge_min: np.ndarray | None = None
        grays: list[np.ndarray] = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            if scale != 1.0:
                frame = cv2.resize(frame, (ww, wh), interpolation=cv2.INTER_AREA)
            grays.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32))

            mag = _color_edge_magnitude(frame)
            edge_min = mag if edge_min is None else np.minimum(edge_min, mag)

        if len(grays) < 4 or edge_min is None:
            say("[检测] 有效采样帧不足，放弃自动检测")
            return []

        stack = np.stack(grays, axis=0)
        temporal_std = stack.std(axis=0)

        # ---- 判据 1：稳定轮廓 ----
        thr = max(float(edge_absolute_min), float(np.percentile(edge_min, edge_percentile)))
        candidate = (edge_min > thr).astype(np.uint8)

        # ---- 判据 2：不透明水印的实心内部（时间上几乎不动 + 仍有边缘）----
        interior = ((temporal_std < std_threshold) & (edge_min > thr * 0.35)).astype(np.uint8)
        candidate = cv2.bitwise_or(candidate * 255, interior * 255)

        # ---- 形态学：把文字笔画连成整块 ----
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (close_px, max(3, close_px // 2)))
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, k_close, iterations=2)
        k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, k_open, iterations=1)

        num, _labels, stats, _cent = cv2.connectedComponentsWithStats(candidate, connectivity=8)
        min_area = max(40.0, min_area_ratio * ww * wh)

        dets: list[Detection] = []
        for i in range(1, num):
            x, y, w, h, area = (
                int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]),
                int(stats[i, cv2.CC_STAT_AREA]),
            )
            if area < min_area or w < 12 or h < 8:
                continue
            if w > 0.95 * ww and h > 0.95 * wh:      # 整屏
                continue
            if w * h > 0.35 * ww * wh:                # 过大，基本是误报
                continue
            fill = area / float(max(1, w * h))
            dets.append(Detection(x, y, w, h, score=float(np.clip(fill, 0.0, 1.0)), label="static"))

        # ---- 合并重叠 / 邻近的碎片（同一个水印的文字常常被切成多块）----
        dets = _merge_nearby(dets, gap=max(8, close_px))
        dets.sort(key=lambda d: d.w * d.h, reverse=True)
        dets = _merge_overlapping(dets, iou_threshold=0.3)[:max_regions]

        # ---- 还原到原始坐标并外扩 ----
        out: list[Detection] = []
        inv = 1.0 / scale if scale != 1.0 else 1.0
        for d in dets:
            x = int(d.x * inv) - dilate
            y = int(d.y * inv) - dilate
            w = int(d.w * inv) + dilate * 2
            h = int(d.h * inv) + dilate * 2
            cx, cy, cw, ch = clamp_region((x, y, w, h), width, height)
            if cw >= 8 and ch >= 8:
                out.append(Detection(cx, cy, cw, ch, score=d.score, label="static"))

        say(f"[检测] 稳定轮廓法命中 {len(out)} 个候选区域（阈值 {thr:.1f}，采样 {len(grays)} 帧）")
        return out
    finally:
        cap.release()


def _color_edge_magnitude(frame_bgr: np.ndarray) -> np.ndarray:
    """多通道边缘强度（逐通道 Sobel 后取最大值）。

    只算灰度会漏掉"亮度接近但色相不同"的边界——半透明彩色水印经常就是这种情况
    （例如红色徽标压在灰背景上，灰度差可能不到 5，但 B/R 通道差几十）。
    """
    mag: np.ndarray | None = None
    for c in range(frame_bgr.shape[2]):
        ch = frame_bgr[:, :, c].astype(np.float32)
        gx = cv2.Sobel(ch, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(ch, cv2.CV_32F, 0, 1, ksize=3)
        m = cv2.magnitude(gx, gy)
        mag = m if mag is None else np.maximum(mag, m)
    return mag if mag is not None else np.zeros(frame_bgr.shape[:2], np.float32)


def _merge_nearby(dets: Sequence[Detection], gap: int = 12) -> list[Detection]:
    """把间距小于 gap 像素的框合并（水印文字常被切成多块）。"""
    boxes = [Detection(d.x, d.y, d.w, d.h, d.score, d.label) for d in dets]
    merged = True
    while merged:
        merged = False
        result: list[Detection] = []
        while boxes:
            cur = boxes.pop()
            for other in boxes:
                if _gap_between(cur, other) <= gap:
                    x1 = min(cur.x, other.x)
                    y1 = min(cur.y, other.y)
                    x2 = max(cur.x + cur.w, other.x + other.w)
                    y2 = max(cur.y + cur.h, other.y + other.h)
                    other.x, other.y, other.w, other.h = x1, y1, x2 - x1, y2 - y1
                    other.score = max(cur.score, other.score)
                    merged = True
                    break
            else:
                result.append(cur)
        boxes = result
    return boxes


def _gap_between(a: Detection, b: Detection) -> int:
    """两个矩形的最小间距（重叠时为 0）。"""
    dx = max(0, max(a.x, b.x) - min(a.x + a.w, b.x + b.w))
    dy = max(0, max(a.y, b.y) - min(a.y + a.h, b.y + b.h))
    return max(dx, dy)


def _merge_overlapping(dets: Sequence[Detection], iou_threshold: float = 0.35) -> list[Detection]:
    """把高度重叠的框合并（保留得分高者并取并集）。"""
    merged: list[Detection] = []
    for d in sorted(dets, key=lambda x: x.score * x.w * x.h, reverse=True):
        for m in merged:
            if m.iou(d) > iou_threshold:
                x1 = min(m.x, d.x)
                y1 = min(m.y, d.y)
                x2 = max(m.x + m.w, d.x + d.w)
                y2 = max(m.y + m.h, d.y + d.h)
                m.x, m.y, m.w, m.h = x1, y1, x2 - x1, y2 - y1
                break
        else:
            merged.append(Detection(d.x, d.y, d.w, d.h, d.score, d.label))
    return merged


def detect_by_temporal_median(
    video_path: str | Path,
    *,
    start_sec: float = 0.0,
    end_sec: float = -1.0,
    samples: int = 24,
    diff_threshold: int = 18,
) -> list[Detection]:  # pragma: no cover - 备用算法，保留接口
    """备用算法：时间中值背景差分。

    适合"水印只在部分时间出现"的场景；对全程固定的水印效果不如 detect_static_overlay。
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        f0 = max(0, int(start_sec * fps))
        f1 = total - 1 if end_sec < 0 else min(total - 1, int(end_sec * fps))
        idxs = np.linspace(f0, max(f0 + 1, f1), num=min(samples, max(2, f1 - f0 + 1))).astype(int)

        frames = []
        for idx in idxs:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, fr = cap.read()
            if ok and fr is not None:
                frames.append(fr.astype(np.float32))
        if len(frames) < 3:
            return []
        median = np.median(np.stack(frames, axis=0), axis=0)
        diffs = [np.abs(f - median).mean(axis=2) for f in frames]
        persist = np.mean([(d > diff_threshold).astype(np.float32) for d in diffs], axis=0)
        mask = (persist > 0.8).astype(np.uint8) * 255
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
        num, _labels, stats, _c = cv2.connectedComponentsWithStats(mask, 8)
        dets: list[Detection] = []
        for i in range(1, num):
            x, y, w, h, area = (
                int(stats[i, 0]), int(stats[i, 1]), int(stats[i, 2]), int(stats[i, 3]), int(stats[i, 4])
            )
            if area > 200 and w > 12 and h > 10:
                dets.append(Detection(x, y, w, h, 1.0, "median"))
        return _merge_overlapping(dets)
    finally:
        cap.release()


# --------------------------------------------------------------------------- #
# 2. YOLO ONNX（需要用户自训练模型）
# --------------------------------------------------------------------------- #
class YoloOnnxDetector:
    """通用 YOLOv8/v11 ONNX 检测器。

    前提：模型必须是你**自己标注并训练**的水印/台标检测模型。
    通用 COCO 模型（person/car/...）检测不到水印。

    输出解码兼容 YOLOv8 风格 [1, 4+nc, N] 与 YOLOv5 风格 [1, N, 5+nc]。
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        input_size: int = 640,
        labels: Sequence[str] | None = None,
        log: Callable[[str], None] | None = None,
    ):
        self.log = log or (lambda _m: None)
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"未找到 YOLO 模型：{self.model_path}")

        try:
            import onnxruntime as ort  # type: ignore
        except ImportError as exc:
            raise RuntimeError("未安装 onnxruntime，无法使用 YOLO 检测。") from exc

        from .inpainter import pick_onnx_providers

        providers = pick_onnx_providers() or ["CPUExecutionProvider"]
        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold
        self.input_size = input_size
        self.labels = list(labels or [])
        self.log(f"[YOLO] 已加载 {self.model_path.name}（{self.session.get_providers()}）")

    def _letterbox(self, img: np.ndarray):
        h, w = img.shape[:2]
        s = self.input_size / max(h, w)
        nh, nw = int(round(h * s)), int(round(w * s))
        resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
        canvas = np.full((self.input_size, self.input_size, 3), 114, dtype=np.uint8)
        top, left = (self.input_size - nh) // 2, (self.input_size - nw) // 2
        canvas[top:top + nh, left:left + nw] = resized
        return canvas, s, left, top

    def detect(self, frame: np.ndarray) -> list[Detection]:
        img, scale, pad_x, pad_y = self._letterbox(frame)
        blob = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[None]

        pred = np.asarray(self.session.run(None, {self.input_name: blob})[0])
        if pred.ndim != 3:
            return []
        pred = pred[0]

        # YOLOv8: [4+nc, N] -> [N, 4+nc]；YOLOv5: [N, 5+nc] 保持不变
        if pred.shape[0] < pred.shape[1] and pred.shape[0] <= 512:
            pred = pred.transpose(1, 0)

        boxes, scores, class_ids = [], [], []
        for row in pred:
            if row.shape[0] < 5:
                continue
            if row.shape[0] == 5:  # YOLOv5: cx,cy,w,h,obj
                obj = float(row[4])
                cls_scores = np.array([obj])
                cx, cy, bw, bh = row[:4]
            else:
                cls_scores = row[4:]
                k = int(np.argmax(cls_scores))
                cx, cy, bw, bh = row[0], row[1], row[2], row[3]
                obj = float(cls_scores[k])
                class_ids.append(k)
            if obj < self.conf_threshold:
                if class_ids and len(class_ids) > len(boxes):
                    class_ids.pop()
                continue
            boxes.append([float(cx - bw / 2), float(cy - bh / 2), float(bw), float(bh)])
            scores.append(obj)
            if not class_ids:
                class_ids.append(0)

        results: list[Detection] = []
        if not boxes:
            return results

        idxs = cv2.dnn.NMSBoxes(boxes, scores, self.conf_threshold, self.iou_threshold)
        h, w = frame.shape[:2]
        for i in np.array(idxs).flatten().tolist() if len(idxs) else []:
            x, y, bw, bh = boxes[i]
            # 反 letterbox
            x = (x - pad_x) / scale
            y = (y - pad_y) / scale
            bw, bh = bw / scale, bh / scale
            cx, cy, cw, ch = clamp_region((int(x), int(y), int(bw), int(bh)), w, h)
            if cw < 4 or ch < 4:
                continue
            cid = class_ids[i] if i < len(class_ids) else 0
            label = self.labels[cid] if cid < len(self.labels) else f"cls{cid}"
            results.append(Detection(cx, cy, cw, ch, float(scores[i]), label))
        return results


# --------------------------------------------------------------------------- #
# 3. SAM 细化（可选）
# --------------------------------------------------------------------------- #
class SamRefiner:
    """用 SAM / SAM2 把检测框细化成像素级遮罩（可选增强）。

    依赖（需自行安装）：
        pip install git+https://github.com/facebookresearch/segment-anything.git
        # 权重：sam_vit_h_4b8939.pth 放到 models/
    """

    def __init__(self, checkpoint: str | Path, *, model_type: str = "vit_h", log: Callable[[str], None] | None = None):
        self.log = log or (lambda _m: None)
        self.checkpoint = Path(checkpoint)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(f"未找到 SAM 权重：{self.checkpoint}")
        try:
            from segment_anything import SamPredictor, sam_model_registry  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "未安装 segment-anything。安装：\n"
                "  pip install git+https://github.com/facebookresearch/segment-anything.git"
            ) from exc

        import torch  # type: ignore

        device = "cuda" if torch.cuda.is_available() else "cpu"
        sam = sam_model_registry[model_type](checkpoint=str(self.checkpoint))
        sam.to(device=device)
        self.predictor = SamPredictor(sam)
        self.log(f"[SAM] 已加载（{model_type} / {device}）")

    def refine(self, frame: np.ndarray, boxes: Iterable[Detection]) -> np.ndarray:
        """输入帧与检测框，输出像素级遮罩（uint8 0/255）。"""
        h, w = frame.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)
        self.predictor.set_image(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        for det in boxes:
            rect = np.array([det.x, det.y, det.x + det.w, det.y + det.h], dtype=np.float32)
            masks, _scores, _low = self.predictor.predict(box=rect[None, :], multimask_output=False)
            mask |= (masks[0].astype(np.uint8) * 255)
        return mask


# --------------------------------------------------------------------------- #
# 统一入口
# --------------------------------------------------------------------------- #
def auto_detect(
    video_path: str | Path,
    *,
    method: str = "temporal",
    start_sec: float = 0.0,
    end_sec: float = -1.0,
    yolo_model: str | Path | None = None,
    log: Callable[[str], None] | None = None,
) -> list[Detection]:
    """自动检测统一入口。

    method: "temporal"（默认，无需模型）| "yolo"（需自训练模型）
    """
    method = (method or "temporal").lower()
    if method == "yolo":
        if not yolo_model:
            raise ValueError("YOLO 模式需要提供模型文件路径（.onnx）")
        cap = cv2.VideoCapture(str(video_path))
        ok, frame = cap.read()
        if ok and frame is not None:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int((start_sec or 0) * (cap.get(cv2.CAP_PROP_FPS) or 25)))
            ok2, frame2 = cap.read()
            if ok2:
                frame = frame2
        cap.release()
        if frame is None:
            return []
        det = YoloOnnxDetector(yolo_model, log=log)
        return det.detect(frame)

    return detect_static_overlay(video_path, start_sec=start_sec, end_sec=end_sec, log=log)

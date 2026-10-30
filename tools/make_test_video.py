"""生成测试用视频（含静态水印 + 滚动时间戳 + 音轨）。

用途：在没有素材的情况下验证整条处理链路是否正常。
生成的画面是**合成的、无任何第三方版权内容**的测试图案。

用法：
    python tools/make_test_video.py 输出.mp4 [--seconds 8] [--size 1280x720] [--fps 30]
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

#: 静态水印的固定位置（相对画面右下角偏移）
WATERMARK_TEXT = "DEMO WATERMARK"
WATERMARK_SUBTEXT = "authorized test clip"

#: 水印尺寸
WATERMARK_SIZE = (300, 74)


def watermark_rect(
    t: float, width: int, height: int, *, moving: bool = False
) -> tuple[int, int, int, int]:
    """给定时刻的水印位置 (x, y, w, h)。

    固定模式：右下角固定位置。
    运动模式：水平往返 + 竖直缓慢起伏，单帧位移约 20~30px
             （故意超过跟踪器默认搜索半径 16px，用来验证相位相关兜底）。

    导出成独立函数是为了让测试脚本能拿到真值轨迹做精度断言。
    """
    wm_w, wm_h = WATERMARK_SIZE

    if not moving:
        return width - wm_w - 28, height - wm_h - 24, wm_w, wm_h

    span = max(0, width - wm_w - 56)
    period = 3.0
    phase = (t % period) / period
    tri = 2 * phase if phase < 0.5 else 2 * (1 - phase)      # 三角波：匀速往返
    x = 28 + int(span * tri)
    max_y = max(0, height - wm_h - 24)
    y = int(max_y * (0.5 + 0.35 * math.sin(t * 0.8)))
    return x, y, wm_w, wm_h


def _draw_background(frame: np.ndarray, t: float) -> None:
    """画一个随时间运动的背景，模拟真实视频的时域变化。"""
    h, w = frame.shape[:2]

    # 竖直渐变底色
    grad = np.linspace(30, 110, h, dtype=np.float32)[:, None]
    frame[:, :, 0] = grad
    frame[:, :, 1] = grad * 0.8
    frame[:, :, 2] = grad * 1.2

    # 若干运动圆
    for i in range(7):
        phase = t * (0.6 + i * 0.17) + i * 1.3
        cx = int(w * (0.5 + 0.42 * math.cos(phase)))
        cy = int(h * (0.5 + 0.36 * math.sin(phase * 1.31)))
        radius = int(min(w, h) * (0.05 + 0.02 * (i % 3)))
        color = (
            int(120 + 100 * math.sin(phase)),
            int(120 + 100 * math.cos(phase * 0.9)),
            int(120 + 100 * math.sin(phase * 1.7)),
        )
        cv2.circle(frame, (cx, cy), radius, color, -1, lineType=cv2.LINE_AA)

    # 斜条纹（提供高频纹理，用来检验修复算法在纹理背景上的表现）
    for k in range(-h, w, 96):
        x0 = int(k + (t * 60) % 96)
        cv2.line(frame, (x0, 0), (x0 + h, h), (70, 70, 70), 2, lineType=cv2.LINE_AA)


def make_test_video(
    output: str | Path,
    *,
    seconds: float = 8.0,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    with_audio: bool = True,
    moving: bool = False,
) -> Path:
    output = Path(output)
    total = int(seconds * fps)
    silent = Path(tempfile.mkdtemp(prefix="vwc_test_")) / "silent.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(silent), fourcc, float(fps), (width, height))
    if not writer.isOpened():
        raise RuntimeError("无法创建测试视频（VideoWriter 打开失败）")

    rng = np.random.default_rng(20261016)
    for i in range(total):
        t = i / fps
        frame = np.zeros((height, width, 3), dtype=np.uint8)
        _draw_background(frame, t)

        # 轻微噪点，模拟真实编码噪声
        noise = rng.normal(0, 3.0, (height, width, 1)).astype(np.float32)
        frame = np.clip(frame.astype(np.float32) + noise, 0, 255).astype(np.uint8)

        # ---- 水印（半透明徽标：固定位置 或 运动）---- #
        x0, y0, wm_w, wm_h = watermark_rect(t, width, height, moving=moving)
        overlay = frame[y0:y0 + wm_h, x0:x0 + wm_w].astype(np.float32)
        badge = np.zeros_like(overlay)
        badge[:, :] = (40, 40, 220)
        frame[y0:y0 + wm_h, x0:x0 + wm_w] = np.clip(
            overlay * 0.55 + badge * 0.45, 0, 255
        ).astype(np.uint8)
        cv2.putText(frame, WATERMARK_TEXT, (x0 + 12, y0 + 32),
                    cv2.FONT_HERSHEY_DUPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, WATERMARK_SUBTEXT, (x0 + 12, y0 + 58),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1, cv2.LINE_AA)
        cv2.rectangle(frame, (x0 + 3, y0 + 3), (x0 + wm_w - 4, y0 + wm_h - 4),
                      (255, 255, 255), 2, cv2.LINE_AA)

        # ---- 滚动时间戳（左上角，逐帧变化）---- #
        cv2.rectangle(frame, (18, 14), (270, 52), (0, 0, 0), -1)
        cv2.putText(frame, f"REC {t:07.3f}s  #{i:05d}", (26, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.66, (90, 255, 90), 2, cv2.LINE_AA)

        writer.write(frame)

    writer.release()

    if not with_audio:
        # 注意：Path.replace 无法跨盘符移动，必须用 shutil.move
        shutil.move(str(silent), str(output))
        return output

    # 用 FFmpeg 合成一段正弦音轨并混流（顺便验证音频链路）
    from app.core import ffmpeg_tools as ff

    cmd = [
        ff.find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(silent),
        "-f", "lavfi", "-i", f"sine=frequency=440:sample_rate=44100:duration={seconds:.3f}",
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-crf", "20", "-preset", "veryfast", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "128k", "-shortest",
        "-movflags", "+faststart",
        str(output),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace")
    if proc.returncode != 0:
        raise RuntimeError(f"FFmpeg 混流失败：{proc.stderr[-800:]}")
    silent.unlink(missing_ok=True)
    return output


def main() -> int:
    ap = argparse.ArgumentParser(description="生成带水印的测试视频")
    ap.add_argument("output", nargs="?", default="test_watermark.mp4")
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--size", default="1280x720", help="宽x高，例如 1280x720")
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--no-audio", action="store_true")
    ap.add_argument("--moving", action="store_true",
                    help="水印沿水平往返 + 竖直起伏移动（用于测试运动水印跟踪）")
    args = ap.parse_args()

    try:
        w, h = (int(v) for v in args.size.lower().split("x"))
    except ValueError:
        print("[错误] --size 格式应为 宽x高，例如 1280x720")
        return 2

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    path = make_test_video(
        args.output, seconds=args.seconds, width=w, height=h, fps=args.fps,
        with_audio=not args.no_audio, moving=args.moving,
    )
    r0 = watermark_rect(0.0, w, h, moving=args.moving)
    print(f"[完成] 测试视频已生成：{path}")
    print(f"水印起始位置（x,y,w,h）：{r0[0]},{r0[1]},{r0[2]},{r0[3]}"
          + ("   [运动模式]" if args.moving else "   [固定位置]"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

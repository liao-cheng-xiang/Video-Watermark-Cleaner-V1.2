"""多视频同帧对比工具 —— 用来肉眼验证修复效果。

用法：
    # 三路对比整帧（原片 / 处理后 / ...）
    python tools/compare_videos.py before.mp4 after.mp4 --frame 60 -o cmp.png

    # 只看水印区域（放大局部）
    python tools/compare_videos.py before.mp4 after.mp4 --frame 60 --crop 30,220,340,110 -o cmp.png

    # 加一列差异热力图
    python tools/compare_videos.py before.mp4 after.mp4 --frame 60 --diff -o cmp.png

参数说明：
    --frame    抽第几帧（默认 0）
    --crop     x,y,w,h，只对比该区域；不给则对比整帧
    --scale    缩放比例（默认 1.0；整帧对比建议 0.5~0.7）
    --diff     额外输出一张 |A-B| 的放大热力图（需要正好 2 个输入）
    --grid     横向并排（默认纵向堆叠）
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np


def grab(path: str, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"[错误] 无法打开视频：{path}")
    if index > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise SystemExit(f"[错误] 无法读取 {path} 的第 {index} 帧（可能超出时长）")
    return frame


def label(img: np.ndarray, text: str, color=(0, 255, 255)) -> np.ndarray:
    out = img.copy()
    bar = max(24, int(img.shape[0] * 0.06))
    cv2.rectangle(out, (0, 0), (img.shape[1], bar), (0, 0, 0), -1)
    cv2.putText(out, text, (8, int(bar * 0.72)), cv2.FONT_HERSHEY_SIMPLEX,
                max(0.4, bar / 38.0), color, 1, cv2.LINE_AA)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(
        description="多视频同帧对比（用于验证去水印效果）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    ap.add_argument("videos", nargs="+", help="要对比的视频（第一个通常作为基准）")
    ap.add_argument("--frame", type=int, default=0, help="抽第几帧（默认 0）")
    ap.add_argument("--crop", help="只对比 x,y,w,h 区域")
    ap.add_argument("--scale", type=float, default=1.0, help="缩放比例（默认 1.0）")
    ap.add_argument("--diff", action="store_true", help="追加 |A-B| 热力图（仅 2 个输入时有效）")
    ap.add_argument("--grid", action="store_true", help="横向并排（默认纵向堆叠）")
    ap.add_argument("--diff-gain", type=float, default=4.0, help="差异放大倍数（默认 4）")
    ap.add_argument("-o", "--output", default="compare.png", help="输出 PNG 路径")
    args = ap.parse_args()

    if len(args.videos) < 2:
        print("[错误] 至少需要两个视频才能对比。")
        return 2

    frames = [grab(v, args.frame) for v in args.videos]

    if args.crop:
        try:
            cx, cy, cw, ch = (int(float(v)) for v in args.crop.replace(":", ",").split(","))
        except ValueError:
            print("[错误] --crop 格式应为 x,y,w,h")
            return 2
        h, w = frames[0].shape[:2]
        x1, y1 = max(0, min(w, cx)), max(0, min(h, cy))
        x2, y2 = max(0, min(w, cx + cw)), max(0, min(h, cy + ch))
        frames = [f[y1:y2, x1:x2] for f in frames]

    if args.scale != 1.0:
        frames = [cv2.resize(f, None, fx=args.scale, fy=args.scale,
                             interpolation=cv2.INTER_AREA) for f in frames]

    tiles = [
        label(f, Path(v).name + (f"  (frame {args.frame})" if i == 0 else ""),
              (0, 255, 255) if i == 0 else (0, 255, 120))
        for i, (f, v) in enumerate(zip(frames, args.videos, strict=False))
    ]

    if args.diff and len(frames) == 2:
        a, b = frames[0], frames[1]
        if a.shape == b.shape:
            d = cv2.absdiff(a, b)
            d = cv2.cvtColor(d, cv2.COLOR_BGR2GRAY)
            d = cv2.convertScaleAbs(d, alpha=args.diff_gain)
            heat = cv2.applyColorMap(d, cv2.COLORMAP_JET)
            tiles.append(label(heat, f"DIFF x{args.diff_gain:g}", (0, 165, 255)))
        else:
            print("[警告] 两个视频画面尺寸不同，跳过热力图。")

    sep_color = np.full((6, tiles[0].shape[1], 3), 255, np.uint8)
    if args.grid:
        sep = np.full((tiles[0].shape[0], 6, 3), 255, np.uint8)
        out = tiles[0]
        for t in tiles[1:]:
            h = min(out.shape[0], t.shape[0])
            out = np.hstack([out[:h], sep[:h], t[:h]])
    else:
        rows: list[np.ndarray] = []
        for t in tiles:
            rows.append(t)
            rows.append(sep_color)
        out = np.vstack(rows[:-1])

    cv2.imwrite(args.output, out)
    print(f"[完成] 对比图已保存：{args.output}  ({out.shape[1]}x{out.shape[0]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

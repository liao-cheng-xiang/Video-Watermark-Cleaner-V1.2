"""图片读写：格式、透明通道、色彩模式、原子写入。

为什么不能直接用 `cv2.imread` / `cv2.imwrite`
--------------------------------------------
1. **透明通道**：RGBA PNG 用 `IMREAD_UNCHANGED` 读出来是 4 通道，
   直接喂给修复引擎会当成 BGRA 三通道处理错内容；必须把 alpha 拆出来，
   只修 RGB，最后再合回去。
2. **灰度/16 位**：单通道图送进 BGR 引擎会崩；16 位会被截断成 8 位。
   这里统一转 8 位 BGR 处理，并在保存时还原通道数（位深不支持无损还原，
   会明确记录到 meta 里）。
3. **JPEG 质量**：`cv2.imwrite` 默认质量 95，重存会二次压缩。
   这里按格式给合理默认，并允许调用方覆盖。
4. **原子写入**：先写 `.stage` 再 `os.replace`。本项目曾因"先删旧文件"丢过
   用户 460MB 的成片，这条已是硬规矩。
"""

from __future__ import annotations

import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

SUPPORTED_EXTS = frozenset(
    {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
)

#: 各格式的默认保存参数
_DEFAULT_PARAMS: dict[str, list[int]] = {
    ".jpg": [cv2.IMWRITE_JPEG_QUALITY, 95],
    ".jpeg": [cv2.IMWRITE_JPEG_QUALITY, 95],
    ".webp": [cv2.IMWRITE_WEBP_QUALITY, 95],
    ".png": [cv2.IMWRITE_PNG_COMPRESSION, 6],
    ".tif": [],
    ".tiff": [],
    ".bmp": [],
}


@dataclass
class ImageMeta:
    path: str
    ext: str
    bgr: np.ndarray
    alpha: np.ndarray | None = None
    """原始 alpha 通道（uint8，HxW），没有则为 None。"""

    original_channels: int = 3
    original_depth: int = 8
    was_grayscale: bool = False
    read_ok: bool = True
    note: str = ""
    extra: dict = field(default_factory=dict)

    @property
    def height(self) -> int:
        return int(self.bgr.shape[0])

    @property
    def width(self) -> int:
        return int(self.bgr.shape[1])

    def describe(self) -> str:
        kind = "灰度" if self.was_grayscale else "彩色"
        alpha = "含透明通道" if self.alpha is not None else "无透明通道"
        return (
            f"{self.width}×{self.height} {kind} {self.original_depth}bit，{alpha}，"
            f"{self.ext}"
        )


def is_image_path(path: str | os.PathLike) -> bool:
    return Path(path).suffix.lower() in SUPPORTED_EXTS


def load_image(path: str | os.PathLike) -> ImageMeta:
    """读取图片并归一化为 8 位 BGR（alpha 单独取出）。

    EXIF 方向：`cv2.imread` 默认会按 EXIF Orientation 旋转，
    因此这里拿到的已经是"视觉正确"的朝向，保存时无需再写回方向标记。
    """
    p = Path(path)
    ext = p.suffix.lower()
    raw = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise FileNotFoundError(f"无法读取图片：{p}")
    if ext not in SUPPORTED_EXTS:
        raise ValueError(f"不支持的图片格式：{ext}（支持 {sorted(SUPPORTED_EXTS)}）")

    depth = 8
    note = ""
    alpha: np.ndarray | None = None
    channels = 1 if raw.ndim == 2 else raw.shape[2]

    # 16 位降为 8 位（保留动态范围）
    if raw.dtype == np.uint16:
        depth = 16
        scale = 255.0 / 65535.0
        raw8 = np.clip(raw.astype(np.float32) * scale, 0, 255).astype(np.uint8)
        note = "16 位图已转 8 位处理，保存为 8 位（无法无损还原位深）"
    elif raw.dtype in (np.float32, np.float64):
        depth = 32
        peak = float(np.percentile(raw, 99.9)) or 1.0
        raw8 = np.clip(raw.astype(np.float32) / peak * 255.0, 0, 255).astype(np.uint8)
        note = "浮点图已归一化到 8 位处理"
    else:
        raw8 = raw

    was_gray = False
    if channels == 1:
        was_gray = True
        bgr = cv2.cvtColor(raw8, cv2.COLOR_GRAY2BGR)
    elif channels == 2:
        was_gray = True
        bgr = cv2.cvtColor(raw8[..., 0], cv2.COLOR_GRAY2BGR)
        alpha = raw8[..., 1]
    elif channels == 4:
        alpha = raw8[..., 3].copy()
        bgr = raw8[..., :3].copy()
    else:
        bgr = raw8[..., :3].copy()

    return ImageMeta(
        path=str(p),
        ext=ext,
        bgr=bgr,
        alpha=alpha,
        original_channels=channels,
        original_depth=depth,
        was_grayscale=was_gray,
        note=note,
    )


def save_image(
    path: str | os.PathLike,
    bgr: np.ndarray,
    *,
    meta: ImageMeta | None = None,
    quality: int | None = None,
    keep_mode: bool = True,
) -> Path:
    """按目标扩展名保存，必要时还原灰度/alpha，原子写入。

    `keep_mode=False` 可强制输出 BGR（调试用）。
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ext = p.suffix.lower()
    if ext not in SUPPORTED_EXTS:
        raise ValueError(f"不支持的输出格式：{ext}")

    out = bgr
    if keep_mode and meta is not None:
        if meta.was_grayscale:
            out = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY)
        if meta.alpha is not None:
            if out.ndim == 2:
                out = cv2.cvtColor(out, cv2.COLOR_GRAY2BGR)
            a = meta.alpha
            if a.shape[:2] != out.shape[:2]:
                a = cv2.resize(a, (out.shape[1], out.shape[0]), interpolation=cv2.INTER_NEAREST)
            out = np.dstack([out, a])

    params = list(_DEFAULT_PARAMS.get(ext, []))
    if quality is not None:
        if ext in (".jpg", ".jpeg"):
            params = [cv2.IMWRITE_JPEG_QUALITY, int(quality)]
        elif ext == ".webp":
            params = [cv2.IMWRITE_WEBP_QUALITY, int(quality)]

    # 先写同目录暂存文件，再原子替换：失败不会破坏已有成品
    fd, tmp = tempfile.mkstemp(dir=str(p.parent), prefix=f".{p.stem}.stage", suffix=ext)
    os.close(fd)
    try:
        ok = cv2.imwrite(tmp, out, params) if params else cv2.imwrite(tmp, out)
        if not ok or not Path(tmp).is_file() or Path(tmp).stat().st_size == 0:
            raise OSError(f"写入失败：{tmp}")
        os.replace(tmp, p)
    finally:
        if Path(tmp).exists():
            try:
                os.remove(tmp)
            except OSError:
                pass
    return p

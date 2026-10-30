"""FFmpeg / FFprobe 封装。

职责：
1. 定位 ffmpeg / ffprobe 可执行文件（PATH → 程序同级目录 → imageio-ffmpeg 兜底）；
2. 用 ffprobe 读取视频元信息（分辨率、帧率、时长、编码、旋转、音轨）；
3. 探测可用的视频编码器（用于 GPU 加速与自动降级）；
4. 分离音频 / 混流音频 / 封装输出。
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path


class FFmpegError(RuntimeError):
    """FFmpeg 调用失败。"""


class FFmpegNotFound(FFmpegError):
    """找不到 ffmpeg / ffprobe。"""


# --------------------------------------------------------------------------- #
# 子进程工具
# --------------------------------------------------------------------------- #
def _hidden_kwargs() -> dict:
    """Windows 下隐藏子进程黑窗。"""
    if os.name == "nt":
        return {"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)}
    return {}


def run(cmd: Sequence[str], timeout: float | None = None) -> subprocess.CompletedProcess:
    """执行命令并捕获输出（不抛异常，调用方检查 returncode）。"""
    return subprocess.run(
        list(cmd),
        capture_output=True,          # 等价于 stdout=PIPE, stderr=PIPE
        stdin=subprocess.DEVNULL,     # 防止子进程等待输入而挂死
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        **_hidden_kwargs(),
    )


def _search_dirs() -> list[Path]:
    """ffmpeg 可能的存放位置，按优先级排列。"""
    dirs: list[Path] = []

    env_dir = os.environ.get("VWC_FFMPEG_DIR")
    if env_dir:
        dirs.append(Path(env_dir))

    # 打包后：exe 同级 / PyInstaller 解包目录
    if getattr(sys, "frozen", False):
        dirs.append(Path(sys.executable).resolve().parent)
        meipass = getattr(sys, "_MEIPASS", None)
        if meipass:
            dirs.append(Path(meipass))

    # 源码运行：项目根 / bin 子目录
    project_root = Path(__file__).resolve().parents[2]
    dirs.append(project_root / "bin")
    dirs.append(project_root)
    return dirs


_FOUND: dict[str, str] = {}


def find_ffmpeg(name: str = "ffmpeg") -> str:
    """定位 ffmpeg 或 ffprobe，结果会缓存。

    查找顺序：**VWC_FFMPEG_DIR → 随包 sidecar → 项目 bin → PATH**。

    为什么把 PATH 放到最后
    ----------------------
    早期实现是 `shutil.which()` 优先，结果有两个真问题：
    1. 用户机器上任何一份旧的 / 精简版 ffmpeg 都会**盖掉包里自带的**那份——
       比如没有 nvenc、不支持某个滤镜，于是"打包了 FFmpeg 却还是报编码器不可用"；
    2. 文档里承诺的 `VWC_FFMPEG_DIR` 显式覆盖实际失效（PATH 里的先被选中）。
    显式配置和随包二进制都该比 PATH 更可信；PATH 只作为最后的兜底。
    """
    if name in _FOUND:
        return _FOUND[name]

    found: str | None = None

    for d in _search_dirs():
        for cand in (d / f"{name}.exe", d / name):
            try:
                if cand.is_file():
                    found = str(cand)
                    break
            except OSError:
                continue
        if found:
            break

    if not found:
        found = shutil.which(name) or shutil.which(f"{name}.exe")

    if not found:
        # 兜底：imageio-ffmpeg 自带一份静态 ffmpeg（无 ffprobe）
        try:
            import imageio_ffmpeg  # type: ignore

            exe = imageio_ffmpeg.get_ffmpeg_exe()
            if exe and name == "ffmpeg":
                found = exe
            elif exe and name == "ffprobe":
                sib = Path(exe).with_name("ffprobe.exe")
                if sib.is_file():
                    found = str(sib)
        except Exception:  # noqa: BLE001 - 可选依赖，失败即忽略
            pass

    if not found:
        raise FFmpegNotFound(
            f"未找到 {name}。请安装 FFmpeg 并加入 PATH，"
            f"或把 {name}.exe 放到程序同级目录/项目 bin 目录，"
            f"或设置环境变量 VWC_FFMPEG_DIR 指向 FFmpeg 所在文件夹。"
        )
    _FOUND[name] = found
    return found


def find_ffprobe() -> str:
    return find_ffmpeg("ffprobe")


def ffmpeg_version() -> str:
    try:
        p = run([find_ffmpeg(), "-version"])
        first = (p.stdout or "").splitlines()
        return first[0].strip() if first else "unknown"
    except FFmpegError:
        return "unknown"


# --------------------------------------------------------------------------- #
# 视频信息探测
# --------------------------------------------------------------------------- #
def _parse_fps(value: object) -> float:
    """把 '30000/1001' 或 '25' 解析成浮点帧率。"""
    if not value:
        return 0.0
    text = str(value)
    try:
        if "/" in text:
            num, den = text.split("/", 1)
            den_f = float(den)
            return float(num) / den_f if den_f else 0.0
        return float(text)
    except (ValueError, ZeroDivisionError):
        return 0.0


def _parse_float(value: object, default: float = 0.0) -> float:
    try:
        return float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


def _parse_int(value: object, default: int = 0) -> int:
    try:
        return int(float(value))  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return default


@dataclass
class VideoInfo:
    """ffprobe 解析出的关键视频信息。"""

    path: str = ""
    width: int = 0
    height: int = 0
    fps: float = 25.0
    duration: float = 0.0
    nb_frames: int = 0
    video_codec: str = ""
    pix_fmt: str = ""
    rotation: int = 0
    bit_rate: int = 0
    format_name: str = ""
    has_audio: bool = False
    audio_codec: str = ""
    audio_channels: int = 0
    audio_sample_rate: int = 0
    raw: dict = field(default_factory=dict, repr=False)

    @property
    def resolution(self) -> str:
        return f"{self.width}×{self.height}"

    @property
    def duration_hms(self) -> str:
        return format_hms(self.duration)

    def summary(self) -> str:
        lines = [
            f"文件        : {Path(self.path).name}",
            f"分辨率      : {self.resolution}",
            f"帧率        : {self.fps:.3f} fps",
            f"时长        : {self.duration_hms}（{self.duration:.2f} s）",
            f"总帧数(估)  : {self.nb_frames}",
            f"视频编码    : {self.video_codec} / {self.pix_fmt}",
            f"容器        : {self.format_name}",
            f"旋转        : {self.rotation}°",
            "音轨        : "
            + (f"{self.audio_codec} {self.audio_channels}ch {self.audio_sample_rate}Hz"
               if self.has_audio else "无"),
        ]
        return "\n".join(lines)


def probe(path: str | os.PathLike) -> VideoInfo:
    """用 ffprobe 读取视频信息。"""
    src = Path(path)
    if not src.is_file():
        raise FFmpegError(f"文件不存在：{src}")

    cmd = [
        find_ffprobe(), "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", str(src),
    ]
    proc = run(cmd, timeout=60)
    if proc.returncode != 0:
        raise FFmpegError(f"ffprobe 读取失败：{(proc.stderr or '').strip()[:500]}")

    try:
        data = json.loads(proc.stdout or "{}")
    except json.JSONDecodeError as exc:
        raise FFmpegError(f"ffprobe 输出无法解析：{exc}") from exc

    streams = data.get("streams") or []
    vstream = next((s for s in streams if s.get("codec_type") == "video"), None)
    astream = next((s for s in streams if s.get("codec_type") == "audio"), None)
    if vstream is None:
        raise FFmpegError("该文件不含视频流，无法处理。")

    fmt = data.get("format") or {}
    fps = _parse_fps(vstream.get("avg_frame_rate")) or _parse_fps(vstream.get("r_frame_rate")) or 25.0
    duration = _parse_float(fmt.get("duration")) or _parse_float(vstream.get("duration"))
    nb_frames = _parse_int(vstream.get("nb_frames"))
    if nb_frames <= 0 and duration > 0:
        nb_frames = int(round(duration * fps))

    # 旋转：新版 ffprobe 放在 side_data_list，老版放在 tags.rotate
    rotation = 0
    for sd in vstream.get("side_data_list") or []:
        if "rotation" in sd:
            rotation = _parse_int(sd.get("rotation"))
            break
    if rotation == 0:
        tags = vstream.get("tags") or {}
        rotation = _parse_int(tags.get("rotate"), 0)

    return VideoInfo(
        path=str(src),
        width=_parse_int(vstream.get("width")),
        height=_parse_int(vstream.get("height")),
        fps=fps,
        duration=duration,
        nb_frames=nb_frames,
        video_codec=str(vstream.get("codec_name") or ""),
        pix_fmt=str(vstream.get("pix_fmt") or ""),
        rotation=rotation,
        bit_rate=_parse_int(fmt.get("bit_rate")),
        format_name=str(fmt.get("format_name") or ""),
        has_audio=astream is not None,
        audio_codec=str((astream or {}).get("codec_name") or ""),
        audio_channels=_parse_int((astream or {}).get("channels")),
        audio_sample_rate=_parse_int((astream or {}).get("sample_rate")),
        raw=data,
    )


def format_hms(seconds: float) -> str:
    """秒 → HH:MM:SS.mmm"""
    if seconds is None or seconds < 0:
        seconds = 0.0
    ms = int(round((seconds - int(seconds)) * 1000))
    s = int(seconds)
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}.{ms:03d}"


# --------------------------------------------------------------------------- #
# 编码器探测（GPU 加速 / 自动降级）
# --------------------------------------------------------------------------- #
_ENCODERS: set[str] | None = None


def available_encoders(refresh: bool = False) -> set[str]:
    """返回 ffmpeg 支持的编码器名字集合。"""
    global _ENCODERS
    if _ENCODERS is not None and not refresh:
        return _ENCODERS

    names: set[str] = set()
    try:
        proc = run([find_ffmpeg(), "-hide_banner", "-encoders"], timeout=30)
        for line in (proc.stdout or "").splitlines():
            parts = line.split()
            # 形如： " V....D libx264              H.264 ..."
            if len(parts) >= 2 and parts[0][:1] in {"V", "A", "S"}:
                names.add(parts[1])
    except (FFmpegError, subprocess.SubprocessError):
        pass
    _ENCODERS = names
    return names


def has_encoder(name: str) -> bool:
    return name in available_encoders()


#: 自动模式下按优先级尝试的编码器
AUTO_ENCODER_PRIORITY = ("h264_nvenc", "h264_qsv", "h264_amf", "libx264")


def resolve_encoder(requested: str) -> tuple[str, list[str]]:
    """把用户选择的编码器解析成 (实际编码器, 编码参数列表)。

    自动模式优先硬件编码，任何一个不可用就降级到 libx264。
    """
    encoders = available_encoders()

    if requested == "auto":
        chosen = next((e for e in AUTO_ENCODER_PRIORITY if e in encoders), "libx264")
    elif requested in encoders:
        chosen = requested
    else:
        chosen = "libx264"

    return chosen, _encoder_extra_args(chosen)


def _encoder_extra_args(encoder: str) -> list[str]:
    """针对不同编码器的默认质量参数（CRF/CQ 在调用处追加）。"""
    if encoder.endswith("_nvenc"):
        # NVENC 使用 VBR + CQ 模式，质量接近 x264 CRF
        return ["-rc", "vbr", "-b:v", "0", "-preset", "p5", "-tune", "hq", "-bf", "3"]
    if encoder.endswith("_qsv"):
        return ["-preset", "medium", "-look_ahead", "1"]
    if encoder.endswith("_amf"):
        return ["-quality", "balanced", "-rc", "cqp"]
    return []  # libx264 / libx265 走 -crf -preset


def quality_args(encoder: str, crf: int, preset: str = "medium") -> list[str]:
    """按编码器生成质量参数。"""
    if encoder.endswith("_nvenc"):
        return ["-cq", str(crf), "-rc", "vbr", "-b:v", "0"]
    if encoder.endswith("_qsv"):
        return ["-global_quality", str(crf)]
    if encoder.endswith("_amf"):
        return ["-qp_i", str(crf), "-qp_p", str(crf)]
    return ["-crf", str(crf), "-preset", preset]


def ensure_even(n: int) -> int:
    """yuv420p 要求宽高为偶数。"""
    return n if n % 2 == 0 else n - 1


# --------------------------------------------------------------------------- #
# 音频 / 混流
# --------------------------------------------------------------------------- #
#: 可被 MP4 直接复制的音频编码
MP4_AUDIO_COPYABLE = {"aac", "mp3", "ac3", "eac3", "alac", "opus"}


def can_copy_audio(codec: str) -> bool:
    return (codec or "").lower() in MP4_AUDIO_COPYABLE


def extract_audio(
    src: str | os.PathLike,
    dst: str | os.PathLike,
    *,
    start: float | None = None,
    duration: float | None = None,
    copy_codec: bool = True,
    bitrate: str = "192k",
) -> subprocess.CompletedProcess:
    """从源视频分离音频。

    copy_codec=True 时尝试无损复制（快）；容器不兼容时调用方应改传 False 重新编码为 AAC。
    """
    cmd = [find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y"]
    if start and start > 0:
        cmd += ["-ss", f"{start:.6f}"]
    cmd += ["-i", str(src), "-vn"]
    if duration and duration > 0:
        cmd += ["-t", f"{duration:.6f}"]
    cmd += ["-c:a", "copy"] if copy_codec else ["-c:a", "aac", "-b:a", bitrate]
    cmd += [str(dst)]
    return run(cmd, timeout=None)


def mux_audio(
    video_path: str | os.PathLike,
    audio_path: str | os.PathLike,
    out_path: str | os.PathLike,
    *,
    duration: float | None = None,
) -> subprocess.CompletedProcess:
    """把音频与无音轨视频混流成最终文件（视频流直接 copy，不重编码）。"""
    cmd = [
        find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video_path),
        "-i", str(audio_path),
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "copy", "-c:a", "copy",
        "-movflags", "+faststart",
    ]
    if duration and duration > 0:
        cmd += ["-t", f"{duration:.6f}"]
    cmd += [str(out_path)]
    return run(cmd, timeout=None)


def remux_faststart(video_path: str | os.PathLike, out_path: str | os.PathLike) -> subprocess.CompletedProcess:
    """无音频场景下，仅搬移 moov 到文件头（保证网页/播放器可秒开）。"""
    cmd = [
        find_ffmpeg(), "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(video_path), "-c", "copy", "-movflags", "+faststart", str(out_path),
    ]
    return run(cmd, timeout=None)

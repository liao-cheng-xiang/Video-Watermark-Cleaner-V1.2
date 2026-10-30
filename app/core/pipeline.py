"""视频处理管线。

完整流程（对应需求文档的“处理流程要求”）：

    1. ffprobe 读取视频信息（分辨率/帧率/时长/音轨/旋转）
    2. OpenCV 逐帧读取画面
    3. 按用户框选（或自动检测结果）生成固定位置 mask
    4. 对 mask 区域做 inpaint / LaMa 修复（mask 外像素严格保留）
    5. 可选：光流时序平滑，抑制逐帧修复的闪烁
    6. 处理后的帧通过管道喂给 FFmpeg（libx264/NVENC）编码成临时视频
    7. FFmpeg 分离原音轨（可选按时间范围裁剪）
    8. FFmpeg 合并临时视频 + 音频 → 最终输出（视频流直接 copy，不再二次损失）

设计要点：
- 全程流式处理，内存占用与视频时长无关（只保留当前帧 + 一块 mask）。
- 用 ffmpeg 管道而不是 cv2.VideoWriter：质量可控（CRF）、支持硬件编码、速度更快。
- 任何一步失败都会清理临时文件，不会留下半个输出文件。
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import ffmpeg_tools as ff
from .inpainter import BaseInpainter, create_inpainter, flatten_flat_regions
from .mask import (
    DynamicMaskBuilder,
    build_mask,
    build_shape_mask,
    mask_bbox,
    mask_coverage,
)
from .temporal import FlowTemporalSmoother, NoopSmoother
from .tracker import MultiRegionTracker, TrackStats


def _union_rect(
    rects: Sequence[Sequence[int]], frame_w: int, frame_h: int, pad: int = 0
) -> tuple[int, int, int, int]:
    """把若干矩形合成一个包围盒并外扩、裁剪到画面内。"""
    if not rects:
        return 0, 0, frame_w, frame_h
    x0 = min(int(r[0]) for r in rects)
    y0 = min(int(r[1]) for r in rects)
    x1 = max(int(r[0]) + int(r[2]) for r in rects)
    y1 = max(int(r[1]) + int(r[3]) for r in rects)
    x0 = max(0, x0 - pad)
    y0 = max(0, y0 - pad)
    x1 = min(frame_w, x1 + pad)
    y1 = min(frame_h, y1 + pad)
    return x0, y0, max(1, x1 - x0), max(1, y1 - y0)


class CancelledError(RuntimeError):
    """用户取消任务。"""


class PipelineError(RuntimeError):
    """处理失败。"""


# --------------------------------------------------------------------------- #
# 参数
# --------------------------------------------------------------------------- #
#: ProPainter 裁切模式下 ROI 相对遮罩包围盒外扩的像素数。
#: 外扩不能太小——视频级修复需要上下文才能对齐光流；也不能太大，否则显存吃紧。
CLIP_ROI_PAD = 48


@dataclass
class ProcessOptions:
    """一次处理任务的全部参数。"""

    input_path: str
    output_path: str
    regions: list[tuple[int, int, int, int]] = field(default_factory=list)

    # 修复
    inpaint_mode: str = "opencv"            # opencv | lama | propainter
    inpaint_params: dict = field(default_factory=dict)

    # 区域模式
    #: "fixed" = 全片复用同一组区域（默认）
    #: "track" = 逐帧跟踪运动水印，每帧重新定位
    region_mode: str = "fixed"
    #: 跟踪参数，见 tracker.TemplateTracker（search_radius / min_score / refine_scale ...）
    track_params: dict = field(default_factory=dict)

    # 遮罩模式
    #: "rect"  = 把框选矩形整个填满（简单、可预测，但会连框内完好背景一起挖掉）
    #: "shape" = 分析视频，只对"每帧都稳定出现"的水印笔画做修复（推荐）
    mask_mode: str = "rect"
    #: 贴合遮罩参数，见 mask.build_shape_mask
    #: （threshold / polarity / dilate / samples / feather）
    mask_shape_params: dict = field(default_factory=dict)

    # 时间范围（秒）；end_sec < 0 表示到视频结尾
    start_sec: float = 0.0
    end_sec: float = -1.0
    export_only_range: bool = False         # True = 只导出该区间；False = 导出整片，区间外原样保留

    # 遮罩
    mask_expand: int = 6

    # 时序平滑
    temporal_smooth: bool = False
    smooth_strength: float = 0.5

    # 半透明水印反解：利用"水印静止、背景在动"把被覆盖的内容算回来。
    #
    # **默认关闭**。实测本项目素材水印不透明度 α≈0.63（推导见 unblend.py），
    # 反解要把残余信号放大 1/(1-α) ≈ 2.7 倍，噪声会放大成肉眼可见的彩色残影，
    # 水印轮廓反而更明显——"去水印"的首要目标是水印消失，所以默认走 inpaint。
    # 只有背景细节比"绝对无痕"更重要时，才值得显式打开。
    unblend: bool = False

    # 输出
    keep_audio: bool = True
    encoder: str = "auto"                   # auto | libx264 | h264_nvenc | ...
    crf: int = 18
    preset: str = "medium"

    # 其它
    prefer_gpu: bool = True
    keep_temp: bool = False

    def validate(self) -> None:
        if not Path(self.input_path).is_file():
            raise PipelineError(f"输入文件不存在：{self.input_path}")
        if not self.regions:
            raise PipelineError("未指定任何水印区域，请先在预览画面上框选。")
        out = Path(self.output_path)
        if out.suffix.lower() not in {".mp4", ".mov", ".mkv"}:
            raise PipelineError("输出文件扩展名必须是 .mp4 / .mov / .mkv")
        try:
            out.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise PipelineError(f"无法创建输出目录：{out.parent}（{exc}）") from exc
        if Path(self.input_path).resolve() == out.resolve():
            raise PipelineError("输出文件不能覆盖输入文件，请换一个文件名。")


# --------------------------------------------------------------------------- #
# FFmpeg 原始帧写入器（管道）
# --------------------------------------------------------------------------- #
class FFmpegRawWriter:
    """把 BGR 原始帧通过 stdin 管道喂给 FFmpeg 编码。

    相比 cv2.VideoWriter：可用 CRF 控制质量、可调用 NVENC/QSV 硬件编码、
    不会出现 mp4v 那种又大又糊的结果。
    """

    def __init__(
        self,
        path: str | Path,
        width: int,
        height: int,
        fps: float,
        *,
        encoder: str = "auto",
        crf: int = 18,
        preset: str = "medium",
        work_dir: Path,
        log: Callable[[str], None] = print,
    ):
        self.path = Path(path)
        self.width = ff.ensure_even(int(width))
        self.height = ff.ensure_even(int(height))
        self.fps = float(fps) if fps and fps > 0 else 25.0
        self.log = log
        self.frames_written = 0
        self._closed = False

        self.encoder, self.extra_args = ff.resolve_encoder(encoder)
        self.err_path = Path(work_dir) / "ffmpeg_encode.log"
        self._err_file = open(self.err_path, "wb")

        cmd = [
            ff.find_ffmpeg(), "-hide_banner", "-loglevel", "warning", "-y",
            "-f", "rawvideo",
            "-pix_fmt", "bgr24",
            "-s", f"{self.width}x{self.height}",
            "-r", f"{self.fps:.6f}",
            "-i", "pipe:0",
            "-an",
            "-c:v", self.encoder,
            *self.extra_args,
            *ff.quality_args(self.encoder, crf, preset),
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(self.path),
        ]
        self.log(f"[编码] {self.encoder} | {self.width}x{self.height} @ {self.fps:.3f}fps | crf={crf}")
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=self._err_file,
            **({"creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)} if os.name == "nt" else {}),
        )

    # -- 写帧 -------------------------------------------------------------- #
    def write(self, frame: np.ndarray) -> None:
        if self._closed:
            raise PipelineError("写入器已关闭")
        h, w = frame.shape[:2]
        if w != self.width or h != self.height:
            if w < self.width or h < self.height:
                # 尺寸不符时补边，避免 ffmpeg 读到错位数据
                canvas = np.zeros((self.height, self.width, 3), dtype=frame.dtype)
                canvas[:min(h, self.height), :min(w, self.width)] = frame[:self.height, :self.width]
                frame = canvas
            else:
                frame = frame[:self.height, :self.width]
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write(np.ascontiguousarray(frame).tobytes())
            self.frames_written += 1
        except (BrokenPipeError, OSError) as exc:
            detail = self.read_error_log()
            raise PipelineError(f"FFmpeg 编码进程异常退出：{detail or exc}") from exc

    # -- 收尾 -------------------------------------------------------------- #
    def read_error_log(self) -> str:
        try:
            self._err_file.flush()
            text = self.err_path.read_text(encoding="utf-8", errors="replace").strip()
            return text[-1200:]
        except OSError:
            return ""

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self.proc.stdin:
                self.proc.stdin.close()
        except OSError:
            pass
        code = self.proc.wait()
        self._err_file.close()
        if code != 0:
            raise PipelineError(f"FFmpeg 编码失败（exit={code}）：\n{self.read_error_log()}")

    def abort(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.proc.kill()
        except OSError:
            pass
        try:
            self._err_file.close()
        except OSError:
            pass


# --------------------------------------------------------------------------- #
# 管线
# --------------------------------------------------------------------------- #
class Pipeline:
    """视频修复管线。线程安全前提：一个实例只在一个线程里跑一次。"""

    def __init__(
        self,
        options: ProcessOptions,
        *,
        log: Callable[[str], None] | None = None,
        progress: Callable[[int, str], None] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
    ):
        self.opt = options
        self._log = log or (lambda _m: None)
        self._progress = progress or (lambda _p, _m: None)
        self._is_cancelled = is_cancelled or (lambda: False)

    # -- 小工具 ------------------------------------------------------------ #
    def log(self, msg: str) -> None:
        self._log(msg)

    def progress(self, pct: int, msg: str = "") -> None:
        self._progress(int(max(0, min(100, pct))), msg)

    def check_cancel(self) -> None:
        if self._is_cancelled():
            raise CancelledError("任务已取消")

    # -- 主流程 ------------------------------------------------------------ #
    def run(self) -> str:
        opt = self.opt
        opt.validate()
        t_start = time.time()

        work_dir = self._make_work_dir(Path(opt.output_path), self.log)
        writer: FFmpegRawWriter | None = None
        inpainter: BaseInpainter | None = None
        temp_video = work_dir / "video_noaudio.mp4"
        temp_audio = work_dir / "audio_track.m4a"

        # ---------- 0. 先处理已存在的输出文件 ----------
        # 输出策略：**全程写临时文件，成功了才原子替换**。
        #
        # 早期版本是"开始前先删掉已存在的同名文件"，理由是：
        #   1) 若目标只读/被占用，覆盖会静默失败，而旧文件仍然存在且非空，
        #      事后的"文件是否生成"检查会被骗过去 → 报成功但结果是旧文件；
        #   2) 提前失败比跑完整段再报错友好。
        #
        # 但那个做法有个严重缺陷：**一旦删除成功后后续失败，用户的旧成片就没了**
        # （实际踩到过：删掉了桌面上 460MB 的成片，而新文件又写不进去，
        # 用户直接损失一个已经跑了一小时的结果）。
        #
        # 现在改成：先探测能否写入（临时文件），旧文件原封不动；
        # 只有新文件完整生成并校验通过后，才替换掉旧的。
        # 失败时旧文件完好无损。
        out_path = Path(opt.output_path)

        # 顺手清掉上次异常退出遗留的临时工作目录，免得输出文件夹越用越乱。
        try:
            Pipeline.sweep_stale_work_dirs(out_path.expanduser().resolve().parent, log=self.log)
        except Exception:  # noqa: BLE001
            pass

        if out_path.exists():
            # (a) 目录能不能写？——只探测，不碰旧文件本身
            try:
                probe = out_path.parent / f".vwc_probe_{os.getpid()}"
                probe.write_bytes(b"")
                probe.unlink()
            except OSError as exc:
                raise PipelineError(
                    f"输出目录不可写：{out_path.parent}\n"
                    f"原因：{exc.strerror or exc}\n"
                    "请换一个可写的输出位置（界面上的「输出文件夹」或命令行的 -o）后重试。"
                ) from exc

            # (b) 旧文件能不能被替换？——只读属性、被播放器以独占方式打开，
            #     都会让最后那步 os.replace 失败。在这里**提前**发现，
            #     避免辛辛苦苦跑完整段视频才报错。
            #     注意：只是以读写方式打开再关掉，不修改任何内容。
            try:
                with open(out_path, "r+b"):
                    pass
            except OSError as exc:
                raise PipelineError(
                    f"无法覆盖已存在的输出文件：{out_path}\n"
                    f"原因：{exc.strerror or exc}\n"
                    "它可能是只读的，或正被播放器 / 资源管理器预览窗口占用。\n"
                    "请关闭占用它的程序、去掉只读属性，或换一个输出文件名。\n"
                    "（放心：你的旧文件没有被改动）"
                ) from exc

        staged: Path | None = None

        try:
            # ---------- 1. 读取信息 ----------
            self.progress(1, "读取视频信息…")
            info = ff.probe(opt.input_path)
            self.log("[信息] " + info.summary().replace("\n", "\n[信息] "))

            cap = cv2.VideoCapture(opt.input_path)
            if not cap.isOpened():
                raise PipelineError(f"OpenCV 无法打开视频：{opt.input_path}")

            try:
                ok, first = cap.read()
                if not ok or first is None:
                    raise PipelineError("无法读取第一帧，文件可能已损坏。")
                frame_h, frame_w = first.shape[:2]
                if (frame_w, frame_h) != (info.width, info.height):
                    self.log(
                        f"[提示] 实际画面尺寸 {frame_w}x{frame_h} 与容器标记 "
                        f"{info.width}x{info.height} 不一致（旋转元数据或裁剪），以实际画面为准。"
                    )
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

                # ---------- 2. 生成 mask ----------
                regions = [tuple(int(v) for v in r[:4]) for r in opt.regions]
                mask = self._build_static_mask(opt, info, regions, frame_w, frame_h)
                if not mask.any():
                    raise PipelineError("生成的遮罩为空：请检查框选区域是否在画面范围内。")
                cov = mask_coverage(mask) * 100.0
                self.log(f"[遮罩] {len(regions)} 个区域，覆盖画面 {cov:.2f}%")
                if cov > 25:
                    self.log("[警告] 遮罩面积超过画面 25%，修复效果可能不理想且速度很慢。")

                # ---------- 3. 时间范围 ----------
                fps = info.fps if info.fps > 0 else 25.0
                total_frames = info.nb_frames if info.nb_frames > 0 else int(info.duration * fps)
                if total_frames <= 0:
                    total_frames = 1
                f0 = max(0, min(total_frames - 1, int(round(opt.start_sec * fps))))
                f1 = total_frames - 1 if opt.end_sec is None or opt.end_sec < 0 else int(round(opt.end_sec * fps))
                f1 = max(f0, min(total_frames - 1, f1))
                n_range = f1 - f0 + 1
                self.log(
                    f"[范围] 处理第 {f0} ~ {f1} 帧（{ff.format_hms(f0 / fps)} ~ {ff.format_hms((f1 + 1) / fps)}，"
                    f"共 {n_range} 帧）；" + ("仅导出该区间" if opt.export_only_range else "导出整片，区间外原样保留")
                )

                # ---------- 4. 创建修复后端 ----------
                self.progress(3, "初始化修复算法…")
                params = dict(opt.inpaint_params or {})
                inpainter = create_inpainter(
                    opt.inpaint_mode, log=self.log, prefer_gpu=opt.prefer_gpu, **params
                )
                self.log(f"[修复] {inpainter.describe()}")

                # ---------- 4a. 半透明水印反解（可选）----------
                # 前提：遮罩位置固定。运动水印逐帧位置不同，混合参数无法统一，
                # 所以只在 fixed 模式下启用。
                unblender = None
                if opt.unblend and opt.region_mode != "track":
                    try:
                        from .unblend import WatermarkUnblender

                        self.progress(3, "分析水印透明度…")
                        cand = WatermarkUnblender(log=self.log)
                        if cand.fit(opt.input_path, mask):
                            unblender = cand
                        else:
                            self.log("[反解] 未能建立模型，本次仅用 inpaint")
                    except Exception as exc:  # noqa: BLE001
                        # 反解是可选增强，任何异常都不应让整个任务失败
                        self.log(f"[反解] 跳过（{type(exc).__name__}: {exc}）")
                elif opt.unblend:
                    self.log("[反解] 运动水印模式下无法反解（水印位置逐帧变化），已跳过")

                # ---------- 4b. 运动水印跟踪 ----------
                # 跟踪模式：遮罩逐帧变化，用 DynamicMaskBuilder 增量更新（避免每帧重建整幅 mask）。
                # 跟踪器必须用"处理区间第一帧"初始化，否则起点就对不上。
                tracker: MultiRegionTracker | None = None
                mask_builder: DynamicMaskBuilder | None = None
                track_stats: TrackStats | None = None
                if opt.region_mode == "track":
                    self.progress(4, "初始化运动水印跟踪…")
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
                    ok0, track_frame = cap.read()
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    if not ok0 or track_frame is None:
                        raise PipelineError(f"无法读取第 {f0} 帧，无法初始化跟踪。")
                    tracker = MultiRegionTracker(regions, **dict(opt.track_params or {}))
                    failed = tracker.init(track_frame)
                    if failed:
                        self.log(
                            f"[跟踪] 警告：区域 {[i + 1 for i in failed]} 太小或缺乏纹理，"
                            f"这些区域将保持在初始位置。"
                        )
                    mask_builder = DynamicMaskBuilder((frame_h, frame_w), expand=opt.mask_expand)
                    track_stats = tracker.stats
                    self.log(f"[跟踪] 已启用，{len(regions)} 个区域逐帧重新定位")

                # ---------- 5. clip 型后端（ProPainter）先整段修复 ----------
                restored_frames: dict[int, Path] = {}
                if inpainter.kind == "clip":
                    restored_frames = self._run_clip_backend(
                        cap, inpainter, mask, f0, f1, fps, frame_w, frame_h, work_dir,
                        tracker=tracker, mask_builder=mask_builder,
                    )
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

                # ---------- 6. 时序平滑 ----------
                smoother = (
                    FlowTemporalSmoother(opt.smooth_strength)
                    if opt.temporal_smooth
                    else NoopSmoother()
                )
                if opt.temporal_smooth:
                    smoother.set_roi_from_mask(mask, (frame_h, frame_w))
                    self.log(f"[时序] 光流平滑已开启，强度 {opt.smooth_strength:.2f}")

                # ---------- 7. 逐帧处理 + 编码 ----------
                self.progress(5, "开始逐帧处理…")
                # 起始帧：只导出区间时从 f0 开始；导出整片时必须从第 0 帧开始，
                # 否则区间之前的画面会整段丢失（容器时长靠音频撑着，很难发现）。
                start_index = f0 if opt.export_only_range else 0
                cap.set(cv2.CAP_PROP_POS_FRAMES, start_index)
                writer = FFmpegRawWriter(
                    temp_video, frame_w, frame_h, fps,
                    encoder=opt.encoder, crf=opt.crf, preset=opt.preset,
                    work_dir=work_dir, log=self.log,
                )

                processed = 0
                read_index = start_index
                t_proc = time.time()
                last_report = t_proc

                while True:
                    self.check_cancel()
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        break
                    # 关键：「只导出区间」时区间结束就可以停；
                    # 而「导出整片、区间外原样保留」必须一直解到文件结尾——
                    # 早期版本这里统一 break，导致默认语义下输出被悄悄截断
                    # （容器时长因为音频轨还在看起来正常，但视频流只剩区间那几帧）。
                    if opt.export_only_range and read_index > f1:
                        break

                    in_range = f0 <= read_index <= f1
                    if not in_range:
                        smoother.reset()

                    if not in_range:
                        if not opt.export_only_range:
                            writer.write(frame)          # 区间外原样写出
                    else:
                        # 跟踪模式：先按当前帧更新遮罩；固定模式复用同一块 mask
                        if tracker is not None and mask_builder is not None:
                            tracker.update(frame)
                            frame_mask = mask_builder.update(tracker.rects())
                            if opt.temporal_smooth:
                                # ROI 跟着水印走，避免为整幅画面算光流
                                smoother.set_roi_rect(
                                    _union_rect(tracker.rects(), frame_w, frame_h,
                                                pad=max(16, int(opt.track_params.get("search_radius", 16)))),
                                    (frame_h, frame_w),
                                )
                        else:
                            frame_mask = mask

                        if read_index in restored_frames:
                            restored = cv2.imread(str(restored_frames[read_index]), cv2.IMREAD_COLOR)
                            if restored is None or restored.shape[:2] != frame.shape[:2]:
                                restored = inpainter.inpaint(frame, frame_mask)
                        else:
                            restored = inpainter.inpaint(frame, frame_mask)
                        # 反解：把半透明水印下面的真实内容算回来，
                        # 再按不透明度与 inpaint 结果融合（不透明处仍用 inpaint）
                        if unblender is not None:
                            restored = unblender.apply(frame, restored)
                        # 平坦背景上把模型编出来的噪声拉平（详见 flatten_flat_regions）
                        restored = flatten_flat_regions(frame, restored, frame_mask)
                        restored = smoother.process(frame, restored, frame_mask)
                        writer.write(restored)
                        processed += 1

                    read_index += 1

                    # 按时间节流上报（短片段按帧上报会刷屏，长片段又太稀疏）
                    now = time.time()
                    if processed and processed <= n_range and (
                        now - last_report >= 0.4 or processed == n_range
                    ):
                        last_report = now
                        pct = 5 + int(88 * processed / n_range)
                        elapsed = max(1e-6, now - t_proc)
                        speed = processed / elapsed
                        eta = max(0.0, (n_range - processed) / speed) if speed > 0 else 0.0
                        extra = ""
                        if track_stats is not None and track_stats.region_frames:
                            extra = f" · 跟踪丢失 {track_stats.lost_ratio * 100:.1f}%"
                        self.progress(
                            pct,
                            f"处理中 {processed}/{n_range} 帧 · {speed:.1f} fps · 剩余约 {eta:.0f}s{extra}",
                        )

                cap.release()
                cap = None

                if track_stats is not None and track_stats.region_frames:
                    self.log("[跟踪] " + track_stats.summary())
                    if track_stats.lost_ratio > 0.2:
                        self.log(
                            "[跟踪] 警告：丢失率偏高，部分帧可能残留水印。"
                            "建议放大框选范围或提高搜索半径后重试。"
                        )

                # 自适应模式：报告有多少帧走了 AI、多少帧走了快速算法
                stats_line = getattr(inpainter, "stats_line", None)
                if callable(stats_line):
                    self.log("[修复] " + stats_line())

                if processed == 0:
                    raise PipelineError("没有处理任何帧，请检查时间范围设置。")

                self.progress(93, "完成编码，正在收尾…")
                writer.close()
                writer = None
                self.log(f"[编码] 共写入 {processed} 帧（区间内），耗时 {time.time() - t_proc:.1f}s")

                # ---------- 8. 音频 + 混流 ----------
                self.progress(95, "合并音频…")
                # 先写到**输出目录内**的临时文件，校验通过后再原子替换正式文件。
                # 必须放在输出目录而不是 work_dir：work_dir 可能回退到系统临时盘，
                # 跨卷时 os.replace 在 Windows 上会直接失败。
                # 以"."开头是为了在资源管理器里不那么显眼。
                staged = out_path.parent / f".{out_path.stem}.vwc_stage{out_path.suffix or '.mp4'}"
                self._safe_remove(staged)
                self._mux(opt, info, temp_video, temp_audio, work_dir, fps, dest=staged)

                # ---------- 9. 校验 ----------
                # 必须先确认文件真的落盘，再做后续解析。
                # 曾经这里只 probe 一次、失败仅记一条警告，结果：输出目录只读时
                # FFmpeg 压根没写出文件，程序照样报「完成」并返回退出码 0，
                # 用户以为成功了——比直接报错糟糕得多。
                self.progress(99, "校验输出…")
                if not staged.is_file() or staged.stat().st_size == 0:
                    raise PipelineError(
                        f"输出文件没有生成：{out_path}\n"
                        "常见原因（按可能性排序）：\n"
                        "  · 目标目录需要管理员权限——比如 Program Files、"
                        "系统盘根目录、其他用户的文件夹\n"
                        "  · 目标目录只读，或源视频在写保护的介质上"
                        "（光盘、带写保护开关的 SD 卡、只读共享）\n"
                        "  · 该文件正被播放器 / 资源管理器预览窗口占用\n"
                        "  · 磁盘已满，或被安全软件拦截\n"
                        "请换一个可写的输出位置后重试：\n"
                        "  · 界面：点「输出文件夹」右侧的「…」换目录\n"
                        "  · 命令行：用 -o 指定新路径\n"
                        "旧文件未被改动，可直接重试。"
                    )

                # ---------- 10. 原子替换 ----------
                try:
                    os.replace(staged, out_path)
                except OSError as exc:
                    raise PipelineError(
                        f"新视频已生成，但替换旧文件失败：{out_path}\n"
                        f"原因：{exc.strerror or exc}\n"
                        "通常是旧文件正被播放器 / 资源管理器预览占用。\n"
                        f"新文件已保留在这里，可直接改名使用：\n  {staged}"
                    ) from exc
                final_path = out_path

                try:
                    out_info = ff.probe(final_path)
                    self.log(
                        f"[输出] {final_path}\n"
                        f"[输出] {out_info.resolution} · {out_info.fps:.2f}fps · "
                        f"{out_info.duration_hms} · 音轨={'有' if out_info.has_audio else '无'} · "
                        f"大小={final_path.stat().st_size / 1024 / 1024:.1f} MB"
                    )
                except ff.FFmpegError as exc:
                    self.log(f"[警告] 输出文件已生成，但元信息解析失败：{exc}")

                self.progress(100, "完成")
                self.log(f"[完成] 总耗时 {time.time() - t_start:.1f}s → {final_path}")
                return str(final_path)

            finally:
                if cap is not None:
                    cap.release()

        except CancelledError:
            self.log("[取消] 用户已取消任务")
            if writer is not None:
                writer.abort()
            self._safe_remove(temp_video)
            self._safe_remove(staged)
            raise
        except Exception:
            if writer is not None:
                writer.abort()
            # 失败时清掉半成品临时文件；**正式输出文件始终没被碰过**
            self._safe_remove(staged)
            raise
        finally:
            if inpainter is not None:
                try:
                    inpainter.close()
                except Exception:  # noqa: BLE001
                    pass
            if not self.opt.keep_temp:
                shutil.rmtree(work_dir, ignore_errors=True)
            else:
                self.log(f"[临时] 保留工作目录：{work_dir}")

    # ------------------------------------------------------------------ #
    def _build_static_mask(
        self,
        opt: ProcessOptions,
        info: ff.VideoInfo,
        regions: list[tuple[int, int, int, int]],
        frame_w: int,
        frame_h: int,
    ) -> np.ndarray:
        """按所选模式生成全片复用的静态遮罩。"""
        if (opt.mask_mode or "rect").lower() != "shape":
            return build_mask((frame_h, frame_w), regions, expand=opt.mask_expand)

        self.progress(2, "分析水印形状…")
        params = dict(opt.mask_shape_params or {})
        # 未显式给扩张量时，复用界面上的「遮罩扩张」，避免多一个旋钮
        params.setdefault("dilate", max(2, int(opt.mask_expand)))
        params.setdefault("start_sec", opt.start_sec)
        params.setdefault("end_sec", opt.end_sec)

        try:
            result = build_shape_mask(opt.input_path, regions, log=self.log, **params)
        except (RuntimeError, ValueError) as exc:
            self.log(f"[贴合遮罩] 生成失败：{exc}")
            self.log("[贴合遮罩] 已自动退回矩形遮罩，处理继续。")
            return build_mask((frame_h, frame_w), regions, expand=opt.mask_expand)

        if result.mask.shape[:2] != (frame_h, frame_w):
            result.mask = cv2.resize(result.mask, (frame_w, frame_h), interpolation=cv2.INTER_NEAREST)

        rect_area = sum(max(0, r[2]) * max(0, r[3]) for r in regions)
        if rect_area > 0:
            self.log(
                f"[贴合遮罩] 相比矩形遮罩少挖掉 {(1 - result.area / rect_area) * 100:.0f}% 的背景像素"
            )
        return result.mask

    # ------------------------------------------------------------------ #
    @staticmethod
    def sweep_stale_work_dirs(base: Path, *, min_age_hours: float = 6.0,
                              log: Callable[[str], None] | None = None) -> int:
        """清掉上次遗留的 `.vwc_tmp_*` 工作目录（只清足够旧的）。

        正常结束时管线会在 finally 里自己删掉工作目录；但程序被强杀、断电、
        或任务管理器结束进程时，这些目录会留在输出文件夹里堆积成垃圾。

        为什么要求"足够旧"：可能有另一个实例正在跑，它自己的工作目录还很新。
        用 6 小时这个阈值，既能清掉真正的陈年残骸，又不会误删并发任务的目录。
        """
        import time as _time

        removed = 0
        try:
            candidates = list(base.glob(".vwc_tmp_*"))
        except OSError:
            return 0
        cutoff = _time.time() - min_age_hours * 3600
        for d in candidates:
            try:
                if not d.is_dir() or d.stat().st_mtime > cutoff:
                    continue
                shutil.rmtree(d, ignore_errors=True)
                removed += 1
            except OSError:
                continue
        if removed and log:
            log(f"[清理] 清掉了 {removed} 个上次遗留的临时工作目录")
        return removed

    @staticmethod
    def _make_work_dir(output_path: Path, log: Callable[[str], None]) -> Path:
        """创建临时工作目录，按可用性依次尝试多个位置。

        顺序：输出目录 → 系统临时目录 → 用户数据目录。

        **每一步都必须独立容错**：
        早期版本把 `tempfile.gettempdir()` 写在构造候选列表时无条件求值，
        结果系统临时目录一旦不可用（被清理策略删掉、权限异常、磁盘满），
        即使输出目录完全可写，函数也会在挑位置之前就抛
        `FileNotFoundError: No usable temporary directory found`——
        用户看到的是一个和"输出到哪"毫不相干的报错。
        所以这里逐个 try，能拿到哪个用哪个。
        """
        bases: list[Path] = []

        # 1) 输出文件所在目录（最理想：同盘、路径短、用户看得见）
        try:
            bases.append(output_path.expanduser().resolve().parent)
        except OSError:
            pass

        # 2) 系统临时目录（可能不存在 / 被安全策略清理 / 无权限）
        try:
            tmp = tempfile.gettempdir()          # 找不到可用目录时会抛 OSError
            if tmp:
                bases.append(Path(tmp))
        except OSError:
            pass

        # 3) 用户数据目录兜底：我们本来就在往这里写日志，必然可写
        try:
            from ..config import user_data_dir

            fallback = user_data_dir() / "work"
            fallback.mkdir(parents=True, exist_ok=True)
            bases.append(fallback)
        except OSError:
            pass

        stamp = f"{os.getpid()}_{int(time.time() * 1000)}"
        errors: list[str] = []
        for idx, base in enumerate(bases):
            work = base / f".vwc_tmp_{stamp}"
            try:
                work.mkdir(parents=True, exist_ok=False)
                if idx > 0:
                    log(f"[提示] 输出目录不可写，临时文件改用：{base}")
                return work
            except OSError as exc:
                errors.append(f"{base}（{exc.strerror or exc}）")

        raise PipelineError(
            "无法创建临时工作目录，已尝试以下位置：\n  " + "\n  ".join(errors or ["（无可用候选位置）"]) +
            "\n请检查磁盘空间与目录写权限，或用 -o 指定一个可写的输出位置。"
        )

    # ------------------------------------------------------------------ #
    def _run_clip_backend(
        self,
        cap: cv2.VideoCapture,
        inpainter: BaseInpainter,
        mask: np.ndarray,
        f0: int,
        f1: int,
        fps: float,
        width: int,
        height: int,
        work_dir: Path,
        *,
        tracker: MultiRegionTracker | None = None,
        mask_builder: DynamicMaskBuilder | None = None,
    ) -> dict[int, Path]:
        """把区间帧导出为 PNG，交给视频级后端（ProPainter）处理，再读回结果。

        跟踪模式下遮罩逐帧不同，所以每帧单独写一份 mask（而非复制同一张），
        这样 ProPainter 才能拿到随时间移动的修复区域。
        """
        frames_dir = work_dir / "clip_frames"
        masks_dir = work_dir / "clip_masks"
        out_dir = work_dir / "clip_out"
        for d in (frames_dir, masks_dir, out_dir):
            d.mkdir(parents=True, exist_ok=True)

        n = f1 - f0 + 1
        mode_desc = "运动跟踪" if tracker is not None else "固定位置"

        # ROI 裁切模式：ProPainter 在 1080p 全画幅下单次就要申请 7.8 GB 显存，
        # 8 GB 显卡直接 OOM（实测）。而水印只占很小一块，所以裁出水印附近区域
        # 送去推理，再把结果贴回原帧——既避开显存墙，又快一个数量级。
        crop = None
        if getattr(inpainter, "roi_crop", False):
            crop = mask_bbox(mask, padding=CLIP_ROI_PAD)
            if crop is not None:
                cx, cy, cw, ch = crop
                # 对齐到 8 的倍数，避免下采样时尺寸不整除
                cw = (cw + 7) // 8 * 8
                ch = (ch + 7) // 8 * 8
                cw = min(cw, width - cx)
                ch = min(ch, height - cy)
                crop = (cx, cy, cw, ch)
                self.log(f"[clip] ROI 裁切 {cw}×{ch} @ ({cx},{cy})："
                         f"显存占用降到全画幅的 {100.0 * cw * ch / (width * height):.0f}%")

        self.log(f"[clip] 导出 {n} 帧供视频级修复使用（遮罩模式：{mode_desc}）…")
        static_mask_path = None
        if tracker is None and crop is None:
            static_mask_path = masks_dir / "mask_static.png"
            cv2.imwrite(str(static_mask_path), mask)

        cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
        idx = f0
        while idx <= f1:
            self.check_cancel()
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            if tracker is not None and mask_builder is not None:
                tracker.update(frame)
                frame_mask = mask_builder.update(tracker.rects())
            else:
                frame_mask = mask
            if crop is not None:
                cx, cy, cw, ch = crop
                cv2.imwrite(str(frames_dir / f"{idx:06d}.png"), frame[cy:cy + ch, cx:cx + cw])
                cv2.imwrite(str(masks_dir / f"{idx:06d}.png"), frame_mask[cy:cy + ch, cx:cx + cw])
            else:
                cv2.imwrite(str(frames_dir / f"{idx:06d}.png"), frame)
                cv2.imwrite(str(masks_dir / f"{idx:06d}.png"), frame_mask)
            idx += 1

        self.progress(2, "调用视频级修复后端（ProPainter），这一步较慢…")
        result_dir = inpainter.process_clip(  # type: ignore[attr-defined]
            frames_dir, masks_dir, out_dir, is_cancelled=self._is_cancelled
        )

        result_files = sorted(result_dir.glob("*.png"))
        mapping: dict[int, Path] = {}
        for k, p in enumerate(result_files):
            mapping[f0 + k] = p
        self.log(f"[clip] 后端返回 {len(result_files)} 帧")
        if len(result_files) < n:
            self.log("[警告] 返回帧数少于输入帧数，缺失部分将回退为快速 inpaint。")

        # 裁切模式下把结果贴回全帧，供主循环按"整帧"读取
        if crop is not None:
            composed_dir = work_dir / "clip_full"
            composed_dir.mkdir(parents=True, exist_ok=True)
            cx, cy, cw, ch = crop
            cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
            idx = f0
            composed: dict[int, Path] = {}
            while idx <= f1:
                self.check_cancel()
                ok, frame = cap.read()
                if not ok or frame is None:
                    break
                src = mapping.get(idx)
                if src is not None:
                    part = cv2.imread(str(src), cv2.IMREAD_COLOR)
                    if part is not None:
                        if part.shape[:2] != (ch, cw):
                            part = cv2.resize(part, (cw, ch), interpolation=cv2.INTER_LINEAR)
                        frame = frame.copy()
                        frame[cy:cy + ch, cx:cx + cw] = part
                out_path = composed_dir / f"{idx:06d}.png"
                cv2.imwrite(str(out_path), frame)
                composed[idx] = out_path
                idx += 1
            self.log(f"[clip] 已贴回全帧 {len(composed)} 张")
            return composed
        return mapping

    # ------------------------------------------------------------------ #
    def _mux(
        self,
        opt: ProcessOptions,
        info: ff.VideoInfo,
        temp_video: Path,
        temp_audio: Path,
        work_dir: Path,
        fps: float,
        dest: Path | None = None,
    ) -> Path:
        """分离音频 → 合并 → 输出到 dest（默认 opt.output_path）。

        调用方传入的是临时文件路径，这样即使中途失败，
        用户原有的同名成片也不会被动过。
        """
        out_path = Path(dest) if dest is not None else Path(opt.output_path)
        trim_start = opt.start_sec if opt.export_only_range else None
        trim_dur = (max(0.0, opt.end_sec - opt.start_sec)
                    if (opt.export_only_range and opt.end_sec and opt.end_sec > 0) else None)

        if not opt.keep_audio or not info.has_audio:
            if opt.keep_audio and not info.has_audio:
                self.log("[音频] 源视频没有音轨，将输出无声视频。")
            # 说明：export_only_range=True 时临时视频本身只含区间帧，
            # 否则它与原片等长，两种情况都不需要再做裁剪。
            self._remux_or_report(temp_video, out_path, "写出输出文件")
            return out_path

        use_copy = ff.can_copy_audio(info.audio_codec)
        self.log(f"[音频] 分离音轨（{info.audio_codec}，{'直接复制' if use_copy else '转码为 AAC'}）…")
        proc = ff.extract_audio(
            opt.input_path, temp_audio,
            start=trim_start, duration=trim_dur, copy_codec=use_copy,
        )
        if proc.returncode != 0 or not temp_audio.is_file():
            self.log(f"[音频] 直接复制失败，改为转码 AAC 重试：{(proc.stderr or '').strip()[:200]}")
            proc = ff.extract_audio(
                opt.input_path, temp_audio,
                start=trim_start, duration=trim_dur, copy_codec=False,
            )
        if proc.returncode != 0 or not temp_audio.is_file():
            self.log("[警告] 音频分离失败，将导出无声视频。原文：" + (proc.stderr or "").strip()[:300])
            self._remux_or_report(temp_video, out_path, "写出无声输出文件")
            return out_path

        proc = ff.mux_audio(temp_video, temp_audio, out_path, duration=trim_dur)
        if proc.returncode != 0:
            self.log("[警告] 音频合并失败，将导出无声视频。原文：" + (proc.stderr or "").strip()[:300])
            self._remux_or_report(temp_video, out_path, "写出无声输出文件")
        return out_path

    def _remux_or_report(self, temp_video: Path, out_path: Path, what: str) -> None:
        """兜底重封装；失败时把 FFmpeg 的原始错误打出来。

        这里不抛异常——调用方（run 的第 9 步）会统一校验输出文件是否存在，
        并把失败信息包装成一句用户能看懂的话。此处负责留下**真实原因**。
        """
        proc = ff.remux_faststart(temp_video, out_path)
        if proc.returncode != 0 or not out_path.is_file():
            self.log(
                f"[错误] 无法{what}：{(proc.stderr or '').strip()[:400] or 'FFmpeg 未产生输出'}"
            )

    @staticmethod
    def _safe_remove(path: Path | None) -> None:
        if path is None:
            return
        try:
            Path(path).unlink(missing_ok=True)
        except OSError:
            pass


# --------------------------------------------------------------------------- #
# 便捷函数
# --------------------------------------------------------------------------- #
def process_video(options: ProcessOptions, **callbacks) -> str:
    """一行调用：处理视频并返回输出路径。"""
    return Pipeline(options, **callbacks).run()

"""程序入口：支持 GUI 与命令行两种模式。

GUI：
    python -m app.main
    python -m app.main D:\\video.mp4

CLI（便于批处理 / 无界面环境 / 自动化测试）：
    python -m app.main --cli input.mp4 -o output.mp4 --rect 10,10,220,80
    python -m app.main --cli input.mp4 -o out.mp4 --detect              # 自动检测区域
    python -m app.main --cli input.mp4 -o out.mp4 --rect ... --mode lama --model models/lama_fp32.onnx
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

# 允许 `python app/main.py` 这种直接运行方式
if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    __package__ = "app"

from .config import APP_NAME_CN, APP_VERSION, default_output_path  # noqa: E402


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _parse_rect(text: str) -> tuple[int, int, int, int]:
    parts = [p.strip() for p in text.replace("x", ",").replace(":", ",").split(",") if p.strip()]
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            f"区域格式应为 x,y,w,h（例如 10,10,220,80），收到：{text}"
        )
    try:
        return tuple(int(float(p)) for p in parts)  # type: ignore[return-value]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"区域必须是数字：{text}") from exc


def build_cli_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="app.main --cli",
        description=f"{APP_NAME_CN} v{APP_VERSION} 命令行模式（仅限处理已授权视频）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  自动检测并处理：\n"
            "    python -m app.main --cli in.mp4 -o out.mp4 --detect\n"
            "  手动指定区域 + 只处理 10~60 秒：\n"
            "    python -m app.main --cli in.mp4 -o out.mp4 --rect 20,20,240,90 --start 10 --end 60\n"
            "  运动水印跟踪（水印位置会移动）：\n"
            "    python -m app.main --cli in.mp4 -o out.mp4 --rect 20,20,240,90 --track --track-test\n"
            "  高质量 LaMa 修复：\n"
            "    python -m app.main --cli in.mp4 -o out.mp4 --rect 20,20,240,90 --mode lama "
            "--model models/lama_fp32.onnx\n"
            "  批量处理一个目录（同一套区域，2 路并行）：\n"
            "    python -m app.main --cli --batch D:\\clips -o D:\\out --rect 20,20,240,90 --jobs 2\n"
            "  批量 + 每个文件各自自动检测区域：\n"
            "    python -m app.main --cli --batch clips.txt -o D:\\out --detect --recursive\n"
        ),
    )
    p.add_argument("--cli", action="store_true", help="启用命令行模式（不加则启动图形界面）")
    p.add_argument("input", nargs="?", help="输入视频路径")
    p.add_argument("-o", "--output", help="输出视频路径；批量模式下为输出目录")

    g = p.add_argument_group("水印区域")
    g.add_argument("--rect", action="append", default=[], type=_parse_rect,
                   metavar="x,y,w,h", help="水印区域，可重复指定多次")
    g.add_argument("--detect", action="store_true",
                   help="自动检测区域（单文件模式与 --rect 合并；批量模式为逐文件检测）")
    g.add_argument("--detect-only", action="store_true", help="只检测并打印区域，不处理视频")
    g.add_argument("--expand", type=int, default=6, help="遮罩向外扩张像素（默认 6）")

    g = p.add_argument_group("遮罩模式")
    g.add_argument("--mask-mode", choices=["rect", "shape"], default="rect",
                   help="rect=矩形遮罩（默认，简单）; shape=贴合水印形状（推荐，保留背景）")
    g.add_argument("--mask-threshold", type=float, default=None,
                   help="贴合遮罩的亮度阈值；不指定则按背景/水印对比度自动计算")
    g.add_argument("--mask-polarity", choices=["auto", "bright", "dark"], default="auto",
                   help="水印是亮色还是暗色；auto 会自动判定")
    g.add_argument("--mask-dilate", type=int, default=None,
                   help="贴合遮罩的边缘扩张像素（默认跟 --expand 一致）")
    g.add_argument("--mask-samples", type=int, default=48,
                   help="生成贴合遮罩时采样多少帧（默认 48）")

    g = p.add_argument_group("图片模式（输入为 .png/.jpg/.webp/.bmp/.tif）")
    g.add_argument("--image-mask", choices=["auto", "shape", "rect"], default="auto",
                   help="图片遮罩：auto=先试形状检测、不可信则退回矩形（默认）；"
                        "shape=强制形状检测；rect=只用矩形（手动框选时最稳）")
    g.add_argument("--image-min-confidence", type=float, default=0.35,
                   help="auto 模式下退回矩形遮罩的置信度门限（默认 0.35）")
    g.add_argument("--tile-max", type=int, default=480,
                   help="图片分块单块最长边（默认 480）。水印 ROI 超过它时自动分块，"
                        "每块按原生分辨率推理；<=0 表示不分块")
    g.add_argument("--tile-overlap", type=int, default=56,
                   help="图片分块重叠像素（默认 56）")
    g.add_argument("--image-quality", type=int, default=None,
                   help="图片保存质量（JPEG/WebP 1-100）；默认 JPEG95/WebP95，PNG 无损")
    g.add_argument("--mask-preview", metavar="文件.png", default="",
                   help="把生成的遮罩可视化保存到指定文件（调试/论文配图）")

    g = p.add_argument_group("运动水印跟踪")
    g.add_argument("--track", action="store_true",
                   help="启用逐帧跟踪（水印位置会移动时使用）")
    g.add_argument("--track-radius", type=int, default=16,
                   help="模板匹配搜索半径（默认 16px）")
    g.add_argument("--track-min-score", type=float, default=0.5,
                   help="最低匹配置信度 0~1（默认 0.5）")
    g.add_argument("--track-scale", type=float, nargs="*", default=None,
                   metavar="S", help="额外尝试的尺度，如 --track-scale 0.96 1.04（画面有缩放时）")
    g.add_argument("--track-full-res", action="store_true",
                   help="模板匹配用全分辨率（更准但慢约 4 倍）")
    g.add_argument("--track-test", action="store_true",
                   help="只试跑跟踪并报告可靠性，不处理视频")

    g = p.add_argument_group("批量模式")
    g.add_argument("--batch", metavar="目录|列表.txt",
                   help="批量处理：传入目录或每行一个路径的文本文件")
    g.add_argument("--recursive", action="store_true", help="批量模式下递归扫描子目录")
    g.add_argument("--jobs", type=int, default=1, help="批量并行数（默认 1，建议 2~4）")
    g.add_argument("--no-skip-existing", action="store_true",
                   help="批量模式下不跳过已存在的输出（默认跳过）")
    g.add_argument("--stop-on-error", action="store_true",
                   help="批量模式下任一文件失败即停止（默认继续处理其余文件）")

    g = p.add_argument_group("修复算法")
    g.add_argument("--mode", choices=["opencv", "auto", "lama", "propainter"], default=None,
                   help="opencv=快速; auto=自适应（难帧用 AI、易帧用快速，推荐）; "
                        "lama=全程 AI; propainter=视频级。"
                        "视频默认 opencv；图片默认 auto（按显存自动选 Engine）")
    g.add_argument("--method", choices=["telea", "ns"], default="telea", help="OpenCV inpaint 算法")
    g.add_argument("--radius", type=int, default=3, help="OpenCV inpaint 半径（默认 3）")
    g.add_argument("--model", help="LaMa ONNX 模型路径")
    g.add_argument("--auto-high", type=float, default=12.0,
                   help="自适应：背景复杂度高于此值改用 AI（默认 12）")
    g.add_argument("--auto-low", type=float, default=6.0,
                   help="自适应：低于此值切回快速算法（默认 6；双阈值滞回防抖）")
    g.add_argument("--auto-ring", type=int, default=24,
                   help="自适应：评估背景复杂度时取遮罩外扩多少像素（默认 24）")
    g.add_argument("--smooth-on", action="store_true",
                   help="开启光流时序平滑（默认关闭）")
    g.add_argument("--smooth", type=float, default=0.45,
                   help="时序平滑强度 0~0.95（默认 0.45，需配合 --smooth-on）")
    g.add_argument("--unblend", action="store_true",
                   help="启用半透明水印反解（默认关闭）")
    g.add_argument("--no-gpu", action="store_true", help="禁用 GPU，强制 CPU 推理")

    g = p.add_argument_group("时间与输出")
    g.add_argument("--start", type=float, default=0.0, help="开始时间（秒）")
    g.add_argument("--end", type=float, default=-1.0, help="结束时间（秒），-1 表示到结尾")
    g.add_argument("--only-range", action="store_true", help="只导出该区间")
    g.add_argument("--encoder", default="auto",
                   help="auto | libx264 | h264_nvenc | hevc_nvenc | h264_qsv | h264_amf")
    g.add_argument("--crf", type=int, default=18, help="画质（越小越好，默认 18）")
    g.add_argument("--preset", default="medium", help="x264 preset（默认 medium）")
    g.add_argument("--no-audio", action="store_true", help="不保留音频")
    g.add_argument("--keep-temp", action="store_true", help="保留临时文件（调试用）")
    return p


def _build_track_params(args) -> dict:
    """把 CLI 的跟踪选项转成 TemplateTracker 参数。"""
    scales = [1.0]
    if args.track_scale:
        scales += [float(s) for s in args.track_scale if abs(float(s) - 1.0) > 1e-6]
    return {
        "search_radius": max(2, int(args.track_radius)),
        "min_score": float(args.track_min_score),
        "refine_scale": 1.0 if args.track_full_res else 0.5,
        "scales": tuple(scales),
    }


def _build_common_kwargs(args) -> dict:
    """CLI 参数 → ProcessOptions 的公共字段（批量模式的模板）。"""
    # `--mode` 的默认值是 None：视频要保留"快速模式"这个默认（快、稳），
    # 而图片模式应该按显存自动选 Engine（见 run_cli_image）。这里统一补默认值。
    mode = getattr(args, "mode", None) or "opencv"

    params: dict = {}
    if mode == "opencv":
        params = {"method": args.method, "radius": args.radius}
    elif mode == "lama":
        params = {"model_path": args.model}
    elif mode == "auto":
        # 自适应模式两种后端都要参数：快速的那套 + AI 的那套 + 切换阈值
        params = {
            "method": args.method,
            "radius": args.radius,
            "model_path": args.model,
            "threshold_high": args.auto_high,
            "threshold_low": args.auto_low,
            "ring": args.auto_ring,
        }

    shape_params: dict = {
        "polarity": args.mask_polarity,
        "samples": int(args.mask_samples),
    }
    if args.mask_threshold is not None:
        shape_params["threshold"] = float(args.mask_threshold)
    if args.mask_dilate is not None:
        shape_params["dilate"] = int(args.mask_dilate)

    return {
        "inpaint_mode": mode,
        "inpaint_params": params,
        "region_mode": "track" if args.track else "fixed",
        "track_params": _build_track_params(args),
        "mask_mode": args.mask_mode,
        "mask_shape_params": shape_params,
        "start_sec": args.start,
        "end_sec": args.end,
        "export_only_range": args.only_range,
        "mask_expand": args.expand,
        # 时序平滑默认**关闭**。
        # 它的收益（减少逐帧修复的细微闪烁）很微弱，但失败模式很严重：
        # 光流在静止水印处退化 + 反馈回路累积，会在画面里留下
        # **水印形状的灰色剪影**，看起来像水印根本没去掉。
        # 现代 inpaint（尤其 LaMa）逐帧结果已经足够稳定，不需要它。
        "temporal_smooth": bool(args.smooth_on),
        "smooth_strength": args.smooth,
        "unblend": bool(args.unblend),
        "keep_audio": not args.no_audio,
        "encoder": args.encoder,
        "crf": args.crf,
        "preset": args.preset,
        "prefer_gpu": not args.no_gpu,
        "keep_temp": args.keep_temp,
    }


def run_cli_batch(args, log) -> int:
    """批量模式：目录 / 列表文件 → 同一套参数依次（或并行）处理。"""
    from .core.batch import BatchOptions, BatchRunner, collect_video_files, make_items

    try:
        files = collect_video_files(args.batch, recursive=args.recursive)
    except FileNotFoundError as exc:
        print(f"[错误] {exc}")
        return 2

    if not files:
        print(f"[错误] 在 {args.batch} 中没有找到任何视频文件。")
        return 2

    regions = list(args.rect)
    if not regions and not args.detect:
        print("[错误] 批量模式需要指定水印区域（--rect），或加 --detect 逐文件自动检测。")
        return 2

    items = make_items(files, output_dir=args.output)
    template = _build_common_kwargs(args)
    template["regions"] = regions

    log(f"[批量] 共 {len(items)} 个文件，输出目录：{args.output or '（与源文件同目录）'}")
    if args.start or args.end > 0:
        log(f"[批量] 注意：时间范围 {args.start}~{args.end}s 会应用到每一个文件。")

    options = BatchOptions(
        items=items,
        template=template,
        jobs=max(1, int(args.jobs)),
        skip_existing=not args.no_skip_existing,
        detect_per_file=bool(args.detect),
        continue_on_error=not args.stop_on_error,
    )

    runner = BatchRunner(options, log=log, on_item=lambda _i, _it: None)
    try:
        report = runner.run()
    except Exception as exc:  # noqa: BLE001
        print(f"[失败] {type(exc).__name__}: {exc}")
        return 1

    print()
    print("[批量结果] " + report.summary())
    # 刻意用 ASCII 标记：Windows 中文控制台是 GBK 编码，
    # ✓/✗(U+2713/U+2717) 不在 GBK 里，会直接抛 UnicodeEncodeError 把进程打断。
    for out in report.outputs:
        print(f"    [OK]   {out}")
    for name, err in report.errors:
        print(f"    [FAIL] {name}: {err}")
    return 0 if report.failed == 0 else 1


def _harden_console() -> None:
    """保证控制台编码表示不了的字符不会让进程崩溃。

    Windows 简体中文环境的控制台默认是 GBK，像 ✓ / ✗ / emoji 这类字符会直接
    触发 UnicodeEncodeError 打断整个进程（打包成 exe 后尤其难排查，用户拿不到
    清晰的 traceback）。

    这里只改 errors 处理策略，**不改编码**——直接开控制台时 Python 走的是
    Windows 控制台 API，中文本来就是对的，强行改成 UTF-8 反而会乱码。
    """
    for stream in (sys.stdout, sys.stderr):
        try:
            if stream is not None and hasattr(stream, "reconfigure"):
                stream.reconfigure(errors="replace")
        except (OSError, ValueError):
            pass


def _collect_image_files(path: str | Path, *, recursive: bool = True) -> list[Path]:
    """收集图片文件（单文件 / 目录）。"""
    from .services.image_io import SUPPORTED_EXTS

    p = Path(path)
    if p.is_file():
        return [p] if p.suffix.lower() in SUPPORTED_EXTS else []
    if not p.is_dir():
        return []
    it = p.rglob("*") if recursive else p.glob("*")
    return [f for f in sorted(it) if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS]


def _image_output_path(args, src: Path) -> Path:
    """决定单张图片的输出路径。

    - `-o` 指向目录 → 目录/{stem}_cleaned{ext}
    - `-o` 指向文件 → 直接用它
    - 未给 `-o`   → 与视频一致，落到软件目录下的「输出」文件夹
    """
    if args.output:
        op = Path(args.output)
        if op.is_dir() or op.suffix == "":
            return op / f"{src.stem}_cleaned{src.suffix}"
        return op
    return Path(default_output_path(src))


def run_cli_image(args, log) -> int:
    """图片模式：单张或整目录。"""
    from .services.hardware import detect_vram_budget_gb, select_engine_by_budget
    from .services.image_pipeline import ImageOptions, ImagePipeline

    # 目标：单文件 or 目录
    target = Path(args.input) if args.input else Path(args.batch or "")
    files = _collect_image_files(target, recursive=bool(getattr(args, "recursive", True)))
    if not files:
        print(f"[错误] 在 {target} 中没有找到图片文件。")
        print("       支持的格式：.png .jpg .jpeg .webp .bmp .tif .tiff")
        return 2

    regions = list(args.rect)
    if not regions:
        print("[错误] 图片模式必须用 --rect 指定水印区域（x,y,w,h）。")
        print("       例如：--rect 20,20,240,90    多个区域可重复给 --rect")
        return 2
    if getattr(args, "detect", False):
        log("[提示] 图片模式不支持 --detect（它依赖视频的时间维证据），已忽略。")

    # Engine：把 --mode 映射到 Engine 名；没指定 / auto → 交给决策矩阵。
    # 图片是离线任务，默认就该用最好的可用后端（Gui 的图片模式也是这么做的），
    # 而不是像视频那样默认快速模式。
    requested = None if args.mode in (None, "auto") else args.mode
    if requested == "propainter":
        log("[提示] ProPainter 是视频级后端，对单张静止图片没有时序信息可用，"
            "已改用逐帧 Engine。")
        requested = None

    rep = detect_vram_budget_gb()
    log(f"[硬件] {rep.gpu_name or '未检测到 CUDA GPU'} · 预算 {rep.budget_gb:.2f}GB")
    log(f"       {rep.basis}")
    plan = select_engine_by_budget(
        rep.budget_gb, requested=requested,
        experiment_mode=bool(getattr(args, "experiment", False)),
        has_cuda=rep.has_cuda,
    )

    options = ImageOptions(
        regions=regions,
        mask_mode=args.image_mask,
        mask_expand=max(0, int(args.expand)),
        min_mask_confidence=float(args.image_min_confidence),
        tile_max=int(args.tile_max),
        tile_overlap=max(0, int(args.tile_overlap)),
        quality=args.image_quality,
        preview=args.mask_preview or "",
    )
    pipe = ImagePipeline(
        options, plan=plan, budget_gb=rep.budget_gb,
        models_dir=args.model_dir if hasattr(args, "model_dir") else "models",
        work_dir=str(Path(default_output_path(files[0])).parent),
        log=log,
    )

    log(f"[图片] 共 {len(files)} 个文件")
    ok = 0
    failed: list[str] = []
    for i, src in enumerate(files, 1):
        dst = _image_output_path(args, src)
        log(f"[{i}/{len(files)}] {src.name} → {dst.name}")
        try:
            res = pipe.run(src, dst)
            log(
                f"      完成 {res.elapsed_s:.2f}s · {res.engine} · 分块 {res.tiles} · "
                f"遮罩 {res.stats['mask_mode']}（{res.stats['mask_pixels']}px）"
            )
            ok += 1
        except Exception as exc:  # noqa: BLE001
            failed.append(f"{src.name}: {type(exc).__name__}: {exc}")
            print(f"  [失败] {src.name}: {type(exc).__name__}: {exc}")
            if not args.stop_on_error:
                continue

    print(f"\n[汇总] 成功 {ok} / {len(files)}")
    if failed:
        print(f"[汇总] 失败 {len(failed)} 项：")
        for f in failed:
            print(f"  - {f}")
        return 1
    return 0


def run_cli(argv: list[str]) -> int:
    from .core import ffmpeg_tools as ff
    from .core.detector import detect_static_overlay
    from .core.pipeline import CancelledError, Pipeline, ProcessOptions
    from .utils.logging_setup import setup_logging

    _harden_console()

    setup_logging()
    parser = build_cli_parser()
    args = parser.parse_args(argv)

    def log(msg: str) -> None:
        print(msg, flush=True)

    # ---- 图片模式：单张图片输入 ----
    from .services.image_io import is_image_path

    if args.input and is_image_path(args.input):
        return run_cli_image(args, log)

    # ---- 批量模式优先分支 ----
    if args.batch:
        # 目录里是图片就走图片管线；否则按视频批量处理
        if _collect_image_files(args.batch, recursive=bool(args.recursive)):
            return run_cli_image(args, log)
        return run_cli_batch(args, log)

    if not args.input:
        parser.error("缺少输入视频或图片路径")
    input_path = Path(args.input)
    if not input_path.is_file():
        print(f"[错误] 输入文件不存在：{input_path}")
        return 2

    # 没给 -o 时，默认落到**软件目录下的「输出」文件夹**，
    # 和图形界面保持一致（而不是丢回原视频旁边——那儿可能根本不可写）。
    output_path = args.output or str(default_output_path(input_path))

    # ---- 区域收集 ---- #
    regions = list(args.rect)
    if args.detect or args.detect_only:
        try:
            info = ff.probe(input_path)
            log(f"[信息] {info.resolution} · {info.fps:.3f}fps · {info.duration_hms}")
            dets = detect_static_overlay(
                input_path, start_sec=args.start, end_sec=args.end, log=log
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[错误] 自动检测失败：{exc}")
            return 3
        for d in dets:
            log(f"[检测] x={d.x} y={d.y} w={d.w} h={d.h} 置信度={d.score:.2f}")
            regions.append((d.x, d.y, d.w, d.h))

    if args.detect_only:
        if not regions:
            log("[检测] 未发现候选区域。建议改用手动框选（--rect）。")
            return 1
        log(f"[检测] 共 {len(regions)} 个区域。可直接复用：")
        log("  " + " ".join(f"--rect {x},{y},{w},{h}" for x, y, w, h in regions))
        return 0

    if not regions:
        parser.error("未指定任何水印区域，请用 --rect 或 --detect")

    track_params = _build_track_params(args)

    # ---- 跟踪试跑（只报告，不处理视频）----
    if args.track_test:
        from .core.tracker import preview_track

        try:
            log(f"[跟踪] 试跑 {input_path.name}（最多采样 {150} 帧）…")
            stats, final_rects = preview_track(
                str(input_path), regions,
                start_sec=args.start, end_sec=args.end,
                max_samples=150, log=log, **track_params,
            )
        except Exception as exc:  # noqa: BLE001
            print(f"[错误] 跟踪试跑失败：{exc}")
            return 3
        ok, verdict = stats.verdict()
        log("[跟踪] 结论：" + verdict.replace("\n", " "))
        log("[跟踪] 末帧区域：" + " ".join(f"({x},{y},{w},{h})" for x, y, w, h in final_rects))
        return 0 if ok else 1

    # 注意：region_mode / track_params 由 _build_common_kwargs 统一提供，
    # 这里不要再显式传一次，否则会 "got multiple values for keyword argument"。
    options = ProcessOptions(
        input_path=str(input_path),
        output_path=output_path,
        regions=regions,
        **_build_common_kwargs(args),
    )

    last_pct = -1

    def progress(pct: int, msg: str) -> None:
        nonlocal last_pct
        if pct == last_pct and not msg:
            return
        last_pct = pct
        print(f"\r[{pct:3d}%] {msg[:100]:<100}", end="", flush=True)

    try:
        pipeline = Pipeline(options, log=log, progress=progress)
        result = pipeline.run()
    except CancelledError:
        print("\n[取消] 任务已取消")
        return 130
    except Exception as exc:  # noqa: BLE001
        print(f"\n[失败] {type(exc).__name__}: {exc}")
        return 1

    print(f"\n[完成] {result}")
    return 0


# --------------------------------------------------------------------------- #
# 入口
# --------------------------------------------------------------------------- #
#: CLI 开关的等价写法。大小写不敏感，且允许出现在参数任意位置。
#  为什么要这么宽松：Windows 批处理包装脚本（run.cmd）会原样转发 %*，
#  用户写的是 `run.cmd -Cli ...`；如果这里只认小写 `--cli`，
#  就会静默掉进 GUI 分支、在无界面环境里挂住，非常难排查。
CLI_FLAGS = {"--cli", "-cli", "/cli"}
HELP_FLAGS = {"--help", "-h", "-?", "/?"}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)

    argv_lower = [a.lower() for a in argv]
    wants_cli = any(a in CLI_FLAGS for a in argv_lower)
    # `--help` 单独出现时也应该走 CLI（否则会去启动图形界面，很反直觉）
    if not wants_cli and argv_lower and argv_lower[0] in HELP_FLAGS:
        wants_cli = True

    if wants_cli:
        argv = [a for a in argv if a.lower() not in CLI_FLAGS]
        return run_cli(argv)

    try:
        from .ui.main_window import run_app
    except ImportError as exc:
        print(
            "无法加载图形界面依赖（PySide6）。\n"
            f"原始错误：{exc}\n\n"
            "请先安装依赖：pip install -r requirements.txt\n"
            "或使用命令行模式：python -m app.main --cli 输入.mp4 -o 输出.mp4 --rect x,y,w,h",
            file=sys.stderr,
        )
        return 1
    return run_app(sys.argv)


def _bootstrap() -> None:
    """进程入口的最早期引导。

    **必须在任何其它代码之前调用 `multiprocessing.freeze_support()`。**
    PyInstaller 冻结后，`multiprocessing` 的 spawn 会用 `--multiprocessing-fork`
    重新执行本 exe；`freeze_support()` 负责拦截这类启动参数并把控制权交给
    子进程的 target。缺了它，子进程会跑回正常入口（GUI/CLI）然后直接退出，
    表现为 `推理子进程启动即退出（exitcode=0）`——而且**只在打包后复现**，
    源码运行永远正常，是个很容易漏掉的坑。

    另外把两个环境变量钉住：
    - `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`：8GB 卡上减少显存碎片
    - `QT_QPA_PLATFORM`：仅测试环境设置，这里不动
    """
    import multiprocessing as _mp

    _mp.freeze_support()

    import os as _os

    _os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


if __name__ == "__main__":
    _bootstrap()
    raise SystemExit(main())

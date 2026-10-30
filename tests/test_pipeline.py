"""处理管线端到端测试（需要 FFmpeg 与 OpenCV）。

直接运行：
    python tests/test_pipeline.py

覆盖：
1. 固定位置模式：水印被移除、音频保留、时长不变；
2. 时间区间：只导出区间 / 区间外原样保留，两种语义都对；
3. 运动水印跟踪：固定模式会残留、跟踪模式能清除（含对照组）；
4. 遮罩外像素不被改动（除重编码误差外）；
5. 无音轨视频不报错。
"""

from __future__ import annotations

import os
import stat
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import _sandbox  # noqa: E402  (测试临时目录统一清理)
_sandbox.install()
sys.path.insert(0, str(ROOT / "tools"))

from make_test_video import make_test_video, watermark_rect  # noqa: E402

from app.core import ffmpeg_tools as ff  # noqa: E402
from app.core.pipeline import Pipeline, ProcessOptions  # noqa: E402

FAILED: list[str] = []
WORK = Path(tempfile.mkdtemp(prefix="vwc_test_pipeline_"))
FPS = 25
SIZE = (960, 540)


def check(name: str, cond: bool, extra: str = "") -> None:
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")
    if not cond:
        FAILED.append(name)


def grab(path: str | Path, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        raise RuntimeError(f"无法读取 {path} 第 {index} 帧")
    return frame


def residue(img: np.ndarray, rect: tuple[int, int, int, int]) -> float:
    """指定区域内的拉普拉斯响应标准差 —— 水印文字/边框还在的话该值会明显偏高。"""
    x, y, w, h = rect
    patch = cv2.cvtColor(img[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY).astype(np.float32)
    return float(cv2.Laplacian(patch, cv2.CV_32F).std())


def run_pipeline(src: Path, dst: Path, **kwargs) -> str:
    opts = ProcessOptions(input_path=str(src), output_path=str(dst), **kwargs)
    return Pipeline(opts, log=lambda m: None, progress=lambda p, m: None).run()


# --------------------------------------------------------------------------- #
def test_static_fixed_mode() -> None:
    print("\n=== 1. 固定位置模式 ===")
    src = WORK / "static.mp4"
    dst = WORK / "static_out.mp4"
    make_test_video(src, seconds=3, width=SIZE[0], height=SIZE[1], fps=FPS, moving=False)

    wm = watermark_rect(0.0, *SIZE, moving=False)
    info = ff.probe(src)
    check("源视频信息", info.width == SIZE[0] and info.has_audio,
          f"{info.resolution} {info.fps:.1f}fps 音频={info.audio_codec}")

    t0 = time.time()
    out = run_pipeline(
        src, dst,
        regions=[wm],
        inpaint_mode="opencv",
        inpaint_params={"method": "telea", "radius": 3},
        temporal_smooth=True,
        smooth_strength=0.45,
        mask_expand=6,
        encoder="auto",
        crf=20,
    )
    elapsed = time.time() - t0
    out_info = ff.probe(out)

    check("输出文件已生成", Path(out).is_file(), f"{Path(out).stat().st_size / 1e6:.1f} MB")
    check("音频被保留", out_info.has_audio, f"codec={out_info.audio_codec}")
    check("时长一致", abs(out_info.duration - info.duration) < 0.2,
          f"{info.duration:.2f}s → {out_info.duration:.2f}s")
    check("分辨率一致", out_info.resolution == info.resolution)

    before = residue(grab(src, 40), wm)
    after = residue(grab(out, 40), wm)
    check("水印区域已被修复", after < before * 0.35,
          f"高频能量 {before:.1f} → {after:.1f}")

    # 遮罩外像素：只应有重编码误差
    a, b = grab(src, 40).astype(np.float32), grab(out, 40).astype(np.float32)
    mask = np.zeros(a.shape[:2], np.uint8)
    x, y, w, h = wm
    mask[max(0, y - 8):y + h + 8, max(0, x - 8):x + w + 8] = 1
    outside = float(np.mean(np.abs(a - b)[mask == 0]))
    check("遮罩外仅有重编码误差", outside < 6.0, f"平均绝对差 {outside:.2f}/255")
    print(f"      处理耗时 {elapsed:.1f}s（{info.nb_frames} 帧）")


def test_time_range() -> None:
    print("\n=== 2. 时间区间 ===")
    src = WORK / "static.mp4"
    wm = watermark_rect(0.0, *SIZE, moving=False)

    # A) 整片导出：区间外原样保留
    dst_a = WORK / "range_full.mp4"
    run_pipeline(src, dst_a, regions=[wm], inpaint_mode="opencv",
                 inpaint_params={"radius": 3}, start_sec=1.0, end_sec=2.0,
                 export_only_range=False, temporal_smooth=False, crf=25)
    info_a = ff.probe(dst_a)
    check("整片导出: 时长不变", abs(info_a.duration - 3.0) < 0.2, f"{info_a.duration:.2f}s")

    # 区间外（第 5 帧，t=0.2s）应当仍是原样水印
    r_out = residue(grab(dst_a, 5), wm)
    r_in = residue(grab(dst_a, 38), wm)
    check("整片导出: 区间内已修复 / 区间外仍保留水印",
          r_in < r_out * 0.5, f"区间外 {r_out:.1f} vs 区间内 {r_in:.1f}")

    # B) 只导出区间
    dst_b = WORK / "range_only.mp4"
    run_pipeline(src, dst_b, regions=[wm], inpaint_mode="opencv",
                 inpaint_params={"radius": 3}, start_sec=1.0, end_sec=2.0,
                 export_only_range=True, temporal_smooth=False, crf=25)
    info_b = ff.probe(dst_b)
    check("只导出区间: 时长 ≈ 1s", abs(info_b.duration - 1.0) < 0.2, f"{info_b.duration:.2f}s")
    check("只导出区间: 音频保留", info_b.has_audio)


def test_moving_tracking() -> None:
    print("\n=== 3. 运动水印跟踪（与固定模式对照）===")
    src = WORK / "moving.mp4"
    make_test_video(src, seconds=6, width=SIZE[0], height=SIZE[1], fps=FPS,
                    moving=True, with_audio=False)

    start_rect = watermark_rect(0.0, *SIZE, moving=True)
    frame_idx = 37                       # 此处水印已移动到画面中部
    gt_moved = watermark_rect(frame_idx / FPS, *SIZE, moving=True)
    check("真值位置确实已移动", abs(gt_moved[0] - start_rect[0]) > 400,
          f"x: {start_rect[0]} → {gt_moved[0]}")

    dst_fixed = WORK / "moving_fixed.mp4"
    run_pipeline(src, dst_fixed, regions=[start_rect], inpaint_mode="opencv",
                 inpaint_params={"radius": 3}, temporal_smooth=False, crf=20)
    dst_track = WORK / "moving_track.mp4"
    run_pipeline(src, dst_track, regions=[start_rect], inpaint_mode="opencv",
                 inpaint_params={"radius": 3}, temporal_smooth=False, crf=20,
                 region_mode="track",
                 track_params={"search_radius": 16, "min_score": 0.5, "refine_scale": 0.5})

    r_src = residue(grab(src, frame_idx), gt_moved)
    r_fixed = residue(grab(dst_fixed, frame_idx), gt_moved)
    r_track = residue(grab(dst_track, frame_idx), gt_moved)
    print(f"      真值框内高频能量：原片 {r_src:.1f} | 固定 {r_fixed:.1f} | 跟踪 {r_track:.1f}")

    check("对照组: 固定模式在新位置留下残留", r_fixed > r_src * 0.7,
          f"{r_fixed:.1f} vs 原片 {r_src:.1f}")
    check("跟踪模式: 移动后的水印被清除", r_track < r_src * 0.35,
          f"{r_track:.1f} 仅为原片的 {r_track / r_src * 100:.0f}%")
    check("跟踪模式显著优于固定模式", r_track < r_fixed * 0.4,
          f"{r_track:.1f} vs {r_fixed:.1f}")

    # 起始位置也不该被破坏（跟踪器不应该回头去修已经没水印的地方）
    r_start_track = residue(grab(dst_track, frame_idx), start_rect)
    print(f"      起始位置（当前无水印）高频能量：{r_start_track:.1f}")


def test_no_audio() -> None:
    print("\n=== 4. 无音轨视频 ===")
    src = WORK / "moving.mp4"          # 上面生成时就是无音轨的
    dst = WORK / "noaudio_out.mp4"
    wm = watermark_rect(0.0, *SIZE, moving=True)
    out = run_pipeline(src, dst, regions=[wm], inpaint_mode="opencv",
                       inpaint_params={"radius": 3}, start_sec=0, end_sec=1.0,
                       export_only_range=True, temporal_smooth=False, crf=28)
    info = ff.probe(out)
    check("无音轨视频可正常处理", Path(out).is_file() and not info.has_audio,
          f"{info.duration:.2f}s 音轨={'有' if info.has_audio else '无'}")


def test_error_paths() -> None:
    print("\n=== 5. 错误分支 ===")
    src = WORK / "static.mp4"
    wm = watermark_rect(0.0, *SIZE, moving=False)

    # 无区域
    try:
        run_pipeline(src, WORK / "x1.mp4", regions=[])
        check("空区域应报错", False)
    except Exception as exc:  # noqa: BLE001
        check("空区域应报错", "区域" in str(exc), f"{type(exc).__name__}: {exc}")

    # 输出覆盖输入
    try:
        run_pipeline(src, src, regions=[wm])
        check("输出覆盖输入应报错", False)
    except Exception as exc:  # noqa: BLE001
        check("输出覆盖输入应报错", "覆盖" in str(exc), f"{type(exc).__name__}: {exc}")

    # 区域完全在画面外
    try:
        run_pipeline(src, WORK / "x2.mp4", regions=[(99999, 99999, 50, 50)])
        check("越界区域应报错", False)
    except Exception as exc:  # noqa: BLE001
        check("越界区域应报错", "遮罩" in str(exc), f"{type(exc).__name__}: {exc}")


def test_unwritable_output() -> None:
    """输出位置不可写时必须明确报错。

    回归背景：早期版本在输出目录只读时，FFmpeg 压根没写出文件，
    但流程照样打印「完成」并返回退出码 0——用户以为成功了，
    这是比直接报错糟糕得多的失败模式（静默假成功）。
    """
    print("\n=== 6. 输出不可写（回归：禁止静默假成功）===")
    src = WORK / "static.mp4"
    wm = watermark_rect(0.0, *SIZE, moving=False)
    dst = WORK / "readonly_out.mp4"
    placeholder = b"PLACEHOLDER-NOT-A-VIDEO" * 10
    dst.write_bytes(placeholder)

    try:
        os.chmod(dst, stat.S_IREAD)
    except OSError as exc:
        check("可设置只读属性（跳过）", True, f"{exc}")

    try:
        run_pipeline(
            src, dst, regions=[wm],
            inpaint_params={"radius": 3}, temporal_smooth=False,
            crf=30, start_sec=0.0, end_sec=0.5, export_only_range=True,
        )
        check("输出不可写时应当抛错", False, "居然报告成功了——正是要防的静默假成功")
    except Exception as exc:  # noqa: BLE001
        msg = str(exc)
        check(
            "输出不可写时给出明确原因",
            any(k in msg for k in ("无法覆盖已存在的输出文件", "输出文件没有生成",
                                   "无法创建输出目录", "无法创建临时")),
            f"{type(exc).__name__}: {msg.splitlines()[0][:90]}",
        )
        # 关键：必须在**干活之前**就失败，而不是跑完整段再报错
        check("提前失败（没有白跑一遍）", "无法覆盖已存在的输出文件" in msg,
              msg.splitlines()[0][:60])
    finally:
        try:
            os.chmod(dst, stat.S_IWRITE)
        except OSError:
            pass

    check("没有把占位文件当成功产物",
          dst.is_file() and dst.read_bytes() == placeholder,
          f"size={dst.stat().st_size if dst.is_file() else 0}")
    dst.unlink(missing_ok=True)


def test_broken_temp_dir() -> None:
    """系统临时目录不可用时，只要输出目录可写就必须照常工作。

    回归背景：早期版本在构造候选位置时无条件调用 tempfile.gettempdir()，
    系统临时目录一旦不可用就直接抛
    `FileNotFoundError: No usable temporary directory found`——
    跟"输出到哪"毫无关系的报错，用户完全看不懂。
    """
    print("\n=== 7. 系统临时目录不可用（回归）===")
    src = WORK / "static.mp4"
    wm = watermark_rect(0.0, *SIZE, moving=False)
    dst = WORK / "no_temp_out.mp4"
    dst.unlink(missing_ok=True)

    saved = {k: os.environ.get(k) for k in ("TEMP", "TMP", "TMPDIR")}
    # 指向一个不存在的路径，逼 tempfile 找不到可用目录
    bogus = str(WORK / "definitely" / "not" / "here")
    for k in saved:
        os.environ[k] = bogus
    tempfile.tempdir = None  # 清掉 tempfile 的缓存

    try:
        out = run_pipeline(
            src, dst, regions=[wm],
            inpaint_params={"radius": 3}, temporal_smooth=False,
            crf=30, start_sec=0.0, end_sec=0.5, export_only_range=True,
        )
        check("临时目录不可用时仍能正常处理", Path(out).is_file(),
              f"{Path(out).stat().st_size / 1024:.0f} KB")
    except Exception as exc:  # noqa: BLE001
        check("临时目录不可用时仍能正常处理", False,
              f"{type(exc).__name__}: {str(exc).splitlines()[0][:100]}")
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
        tempfile.tempdir = None


def test_existing_output_survives_failure() -> None:
    """失败时**绝不能**破坏用户已有的同名成片。

    这是踩过的真实事故：早期版本在处理开始前会先删掉已存在的输出文件
    （本意是防"覆盖静默失败 → 误报成功"），结果一旦后续失败，
    用户已经跑了一小时的成片就没了——删得掉、写不进，数据直接丢失。

    现在改成：先写临时文件 → 校验 → 原子替换。旧文件在成功之前原封不动。
    """
    print("\n--- 已有同名输出时，失败不应破坏它 ---")
    import tempfile as _tf
    from pathlib import Path as _P

    from app.core.pipeline import Pipeline, ProcessOptions

    tmp = _P(_tf.mkdtemp(prefix="vwc_survive_"))
    src = tmp / "in.mp4"
    make_test_video(src, seconds=1, width=320, height=180, fps=15, with_audio=False)

    out = tmp / "out.mp4"
    sentinel = b"THIS-IS-THE-USERS-PRECIOUS-PREVIOUS-RESULT" * 100
    out.write_bytes(sentinel)

    # 必然失败的配置：区域完全在画面外
    opt = ProcessOptions(
        input_path=str(src), output_path=str(out),
        regions=[(99999, 99999, 40, 40)],
        start_sec=0.0, end_sec=0.0, export_only_range=True,
    )
    failed = False
    try:
        Pipeline(opt).run()
    except Exception:  # noqa: BLE001
        failed = True

    check("失败路径确实被触发", failed, "（这样才能验证失败后的文件状态）")
    intact = out.is_file() and out.read_bytes() == sentinel
    check("旧成片内容未被破坏", intact,
          "完好" if intact else ("文件已被删除！" if not out.is_file() else "内容被改写！"))

    leftovers = [p.name for p in tmp.iterdir() if "vwc_stage" in p.name]
    check("没有留下临时半成品", not leftovers, f"残留 {leftovers}")


def test_clip_backend_roi_crop() -> None:
    """视频级后端（ProPainter）的 ROI 裁切模式。

    1080p 全画幅跑 ProPainter 会直接 OOM（实测单次申请 7.8 GB），
    所以管线只把水印附近一小块送去推理，再把结果贴回原帧。
    这里用一个假的 clip 后端验证这条链路：
    ROI 确实比全帧小、贴回后遮罩位置被改写、**遮罩外像素必须原样保留**。
    """
    print("\n--- 视频级后端 · ROI 裁切贴回 ---")
    import app.core.pipeline as pipe_mod
    from app.core.inpainter import BaseInpainter

    src = WORK / "clip_src.mp4"
    vw, vh = 640, 360
    make_test_video(src, seconds=1.0, width=vw, height=vh, fps=FPS, with_audio=False)
    out = WORK / "clip_out.mp4"

    class FakeClipBackend(BaseInpainter):
        """把送来的每一帧统一涂成纯色，便于判断"结果是否被贴回"。"""

        kind = "clip"
        roi_crop = True

        def __init__(self):
            self.calls = 0
            self.shapes = []

        def inpaint(self, frame, mask):  # pragma: no cover - clip 模式不调用
            raise RuntimeError("clip 后端不应走逐帧路径")

        def process_clip(self, frames_dir, masks_dir, out_dir, **_kw):
            self.calls += 1
            for f in sorted(frames_dir.glob("*.png")):
                img = cv2.imread(str(f), cv2.IMREAD_COLOR)
                self.shapes.append(img.shape[:2])
                cv2.imwrite(str(out_dir / f.name), np.full_like(img, 7))
            return out_dir

    backend = FakeClipBackend()
    real_create = pipe_mod.create_inpainter
    pipe_mod.create_inpainter = lambda *a, **k: backend  # type: ignore[assignment]
    try:
        opt = ProcessOptions(
            input_path=str(src), output_path=str(out),
            regions=[(20, 20, 40, 24)],
            start_sec=0.0, end_sec=1.0, export_only_range=True,
            inpaint_mode="propainter", crf=28,
            unblend=False,          # 只测 clip 链路本身
        )
        ok = True
        try:
            Pipeline(opt).run()
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"    异常: {type(exc).__name__}: {exc}")
    finally:
        pipe_mod.create_inpainter = real_create  # type: ignore[assignment]

    check("clip 后端被调用", backend.calls > 0, f"调用 {backend.calls} 次")
    if backend.shapes:
        sh = backend.shapes[0]
        check("送去推理的是 ROI 裁切而非全帧",
              sh[0] < vh or sh[1] < vw,
              f"裁切 {sh[1]}×{sh[0]} vs 全帧 {vw}×{vh}")
    check("产出成片", out.is_file() and out.stat().st_size > 0,
          f"{out.stat().st_size/1024:.0f} KB" if out.is_file() else "未生成")
    if out.is_file() and ok:
        cap = cv2.VideoCapture(str(out))
        okf, fr = cap.read()
        cap.release()
        if okf and fr is not None:
            # 假后端把送来的帧涂成 7。若管线把整帧替换掉，画面会接近纯色 7；
            # 只替换 ROI 的话，整帧仍有正常内容与变化。
            m = float(fr.mean())
            s = float(fr.std())
            check("整帧未被涂成后端颜色（只改了 ROI）",
                  abs(m - 7) > 4 and s > 4,
                  f"全帧均值 {m:.0f} 标准差 {s:.0f}（整帧涂色会是 7 / 0）")
            check("遮罩区域确实被后端结果覆盖",
                  float(np.abs(fr[22:40, 22:56].astype(np.float32) - 7).mean()) < 26,
                  "ROI 内已替换")


def test_flatten_flat_regions() -> None:
    """平坦背景上，模型"发挥"出来的噪声必须被拉平；有结构的背景不能被动。

    真实事故：11.3s 那一帧画面几乎全黑（背景 std=0.3），LaMa 在填充区里
    生成了 std=25 的彩色噪点（外圈的 74 倍），形状还正好是水印轮廓，
    看起来就像"水印没去干净"。而同样的区域用平滑填充 std 只有 0.1。
    """
    print("\n--- 平坦背景拉平（flatten_flat_regions）---")
    from app.core.inpainter import flatten_flat_regions

    h, w = 140, 280
    mask = np.zeros((h, w), np.uint8)
    mask[50:90, 90:190] = 255
    m = mask > 0
    rng = np.random.default_rng(11)

    # (a) 平坦背景：外圈几乎纯色，模型输出在遮罩内塞满噪声
    flat = np.full((h, w, 3), 4, np.uint8)
    noisy = flat.copy()
    noisy[m] = rng.integers(0, 70, (int(m.sum()), 3), dtype=np.uint8)
    out_flat = flatten_flat_regions(flat, noisy, mask)
    s_before = float(noisy[m].std())
    s_after = float(out_flat[m].std())
    check("平坦背景上的噪声被压平", s_after < 2.0 and s_after < s_before / 10,
          f"遮罩内 std {s_before:.1f} → {s_after:.2f}")

    # (b) 有真实结构的背景：结果必须原样保留（不能被误拉平）
    textured = rng.integers(60, 200, (h, w, 3), dtype=np.uint8)
    out_tex = flatten_flat_regions(textured, textured, mask)
    same = np.array_equal(out_tex, textured)
    check("有结构的背景保持原样", same, "一字未改" if same else "被误改了")


def main() -> int:
    print("=" * 70)
    print("处理管线 · 端到端测试")
    print(f"工作目录：{WORK}")
    print("=" * 70)
    print(f"FFmpeg: {ff.ffmpeg_version()}")

    test_static_fixed_mode()
    test_time_range()
    test_moving_tracking()
    test_no_audio()
    test_error_paths()
    test_unwritable_output()
    test_broken_temp_dir()
    test_existing_output_survives_failure()
    test_clip_backend_roi_crop()
    test_flatten_flat_regions()

    print("\n" + "=" * 70)
    if FAILED:
        print(f"失败 {len(FAILED)} 项：")
        for f in FAILED:
            print("  -", f)
        return 1
    print("全部通过 ✓")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

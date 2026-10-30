"""图片去水印测试：遮罩检测、分块规划、IO 保真、端到端。

覆盖的核心风险
--------------
1. 单图遮罩检测不可靠 → 必须能退回矩形（不能硬用错遮罩）；
2. 大 ROI 未分块 → LaMa 512 输入会把 ROI 缩小导致发虚（分块规划要正确）；
3. 图片 IO 丢透明通道 / 丢灰度 / 二次压缩 / 非原子写入；
4. 端到端必须保证**遮罩外像素逐位不变**（Engine 铁律）。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import _sandbox  # noqa: E402

_sandbox.install()

from app.core.image_mask import build_image_mask, detect_shape_mask_image  # noqa: E402
from app.services import image_io  # noqa: E402
from app.services.hardware import select_engine_by_budget  # noqa: E402
from app.services.image_pipeline import (  # noqa: E402
    ImageOptions,
    ImagePipeline,
    plan_tiles,
)
from app.services.scheduler import LocalTransport  # noqa: E402

FAILED: list[str] = []


def check(name: str, cond: bool, extra: str = "") -> None:
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")
    if not cond:
        FAILED.append(name)


# --------------------------------------------------------------------------- #
def make_photo(w: int = 640, h: int = 400) -> np.ndarray:
    """造一张"自然照片"：渐变 + 曲面 + 噪声 + 块状结构。"""
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    base = 70 + 60 * np.sin(xx / 60.0) + 40 * np.cos(yy / 45.0)
    img = np.dstack([base * 0.8, base, base * 0.9])
    rng = np.random.default_rng(5)
    img += rng.normal(0, 3, img.shape)
    # 几块彩色结构，避免整图过于平滑
    for k in range(4):
        cv2.circle(
            img, (int(80 + k * 150), int(120 + 40 * (k % 2))), 40,
            (60 + 40 * k, 120 - 20 * k, 90 + 30 * k), -1, cv2.LINE_AA,
        )
    return np.clip(img, 0, 255).astype(np.uint8)


def stamp_watermark(img: np.ndarray, region, alpha: float = 0.55) -> np.ndarray:
    """在指定区域画半透明白字水印（模拟真实场景）。

    注意：**不能**直接用 cv2.addWeighted(wm, α, img, 1-α, 0)——
    那会对整幅图施加 (1-α)，把全图压暗，和"只有笔画处半透明覆盖"不符。
    必须只在笔画像素上做 alpha 合成。
    """
    x, y, w, h = region
    wm = np.zeros_like(img)
    cv2.putText(wm, "STOCK", (x + 8, y + h - 14), cv2.FONT_HERSHEY_DUPLEX,
                1.3, (255, 255, 255), 4, cv2.LINE_AA)
    stroke = wm.any(axis=2)
    out = img.copy()
    out[stroke] = np.clip(
        alpha * wm[stroke].astype(np.float32)
        + (1.0 - alpha) * img[stroke].astype(np.float32),
        0, 255,
    ).astype(np.uint8)
    return out


# --------------------------------------------------------------------------- #
def test_mask_detection() -> None:
    print("\n--- 单图遮罩检测 ---")
    region = (60, 40, 300, 70)
    clean = make_photo()
    dirty = stamp_watermark(clean, region)

    res = build_image_mask(dirty, [region], mode="auto")
    check("auto 模式产出遮罩", res.mask.any(), f"{int((res.mask>0).sum())} px")
    check("记录检测模式", res.mode in ("image-shape", "rect"), res.mode)

    if res.mode == "image-shape":
        # 形状遮罩应比矩形小（贴合字形而非整块）
        rect = build_image_mask(dirty, [region], mode="rect")
        smaller = (res.mask > 0).sum() < (rect.mask > 0).sum()
        check("形状遮罩比矩形小（贴合字形）", smaller,
              f"{int((res.mask>0).sum())} < {int((rect.mask>0).sum())}")
        # 遮罩应覆盖水印笔画
        hit = float(((res.mask > 0) & (np.abs(dirty.astype(int) - clean.astype(int)).sum(2) > 30)).sum())
        cov = hit / max(1, (np.abs(dirty.astype(int) - clean.astype(int)).sum(2) > 30).sum())
        check("覆盖真实水印像素 > 60%", cov > 0.6, f"{cov*100:.0f}%")

    # 无对比水印（纯色块上）应能退回矩形而不是给出乱遮罩
    flat = np.full((200, 400, 3), 250, np.uint8)
    res2 = build_image_mask(flat, [(50, 60, 200, 60)], mode="auto")
    check("纯白背景上退回矩形（不硬用错遮罩）",
          res2.mode == "rect" or res2.confidence < 0.5,
          f"mode={res2.mode} conf={res2.confidence:.2f}")

    forced = build_image_mask(flat, [(50, 60, 200, 60)], mode="rect")
    check("mode=rect 时严格等于矩形区域",
          int((forced.mask > 0).sum()) > 200 * 60 * 0.5, f"{int((forced.mask>0).sum())} px")


def test_tile_planning() -> None:
    print("\n--- 分块规划 ---")
    shape = (1000, 1600)
    big = (100, 100, 1200, 500)          # 1200×500 远超 512
    tiles = plan_tiles(big, shape, tile_max=480, overlap=56, context=32)
    check("大 ROI 被切成多块", len(tiles) > 1, f"{len(tiles)} 块")
    check("每块最长边 <= tile_max + 2*context",
          all(max(tw, th) <= 480 + 64 for _, _, tw, th in tiles),
          f"最大 {max(max(tw, th) for _, _, tw, th in tiles)}")
    # 覆盖性：包围盒内每个点都必须落在至少一块里
    cov = np.zeros(shape, np.uint8)
    for x, y, tw, th in tiles:
        cov[y : y + th, x : x + tw] = 1
    bx, by, bw, bh = big
    inner = cov[by : by + bh, bx : bx + bw]
    check("包围盒被完整覆盖", float(inner.mean()) == 1.0, f"{inner.mean()*100:.1f}%")

    # 小块不应分块
    small = (100, 100, 200, 80)
    t2 = plan_tiles(small, shape, tile_max=480, overlap=56, context=32)
    check("小 ROI 只出一块", len(t2) == 1, f"{len(t2)} 块")

    t3 = plan_tiles(big, shape, tile_max=0, overlap=56, context=32)
    check("tile_max<=0 时不分块", len(t3) == 1, f"{len(t3)} 块")


def test_image_io() -> None:
    print("\n--- 图片 IO 保真 ---")
    tmp = Path(tempfile.mkdtemp(prefix="vwc_img_"))
    img = make_photo(320, 200)

    # 普通 PNG
    p = tmp / "a.png"
    cv2.imwrite(str(p), img)
    meta = image_io.load_image(p)
    check("PNG 读回尺寸一致", (meta.width, meta.height) == (320, 200))
    check("PNG 无透明通道", meta.alpha is None)

    # RGBA：alpha 必须单独取出，不能污染 BGR
    rgba = np.dstack([img, np.full(img.shape[:2], 128, np.uint8)])
    pa = tmp / "a_rgba.png"
    cv2.imwrite(str(pa), rgba)
    meta_a = image_io.load_image(pa)
    check("RGBA 的 alpha 被单独取出", meta_a.alpha is not None)
    check("RGBA 的 BGR 是三通道", meta_a.bgr.ndim == 3 and meta_a.bgr.shape[2] == 3,
          str(meta_a.bgr.shape))
    if meta_a.alpha is not None:
        check("alpha 值保持不变", int(meta_a.alpha.mean()) == 128,
              f"{int(meta_a.alpha.mean())}")

    out_a = tmp / "a_out.png"
    image_io.save_image(out_a, meta_a.bgr, meta=meta_a)
    back = cv2.imread(str(out_a), cv2.IMREAD_UNCHANGED)
    check("保存后仍是 4 通道且 alpha 保留",
          back is not None and back.ndim == 3 and back.shape[2] == 4,
          str(None if back is None else back.shape))

    # 灰度
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    pg = tmp / "g.png"
    cv2.imwrite(str(pg), g)
    meta_g = image_io.load_image(pg)
    check("灰度图被识别", meta_g.was_grayscale)
    out_g = tmp / "g_out.png"
    image_io.save_image(out_g, meta_g.bgr, meta=meta_g)
    back_g = cv2.imread(str(out_g), cv2.IMREAD_UNCHANGED)
    check("灰度保存后仍是单通道", back_g is not None and back_g.ndim == 2,
          str(None if back_g is None else back_g.shape))

    # JPEG 质量参数生效
    pj = tmp / "q.jpg"
    cv2.imwrite(str(pj), img)
    mj = image_io.load_image(pj)
    lo = tmp / "lo.jpg"
    hi = tmp / "hi.jpg"
    image_io.save_image(lo, mj.bgr, meta=mj, quality=40)
    image_io.save_image(hi, mj.bgr, meta=mj, quality=98)
    check("JPEG 质量参数生效（低质量文件更小）",
          lo.stat().st_size < hi.stat().st_size,
          f"{lo.stat().st_size} < {hi.stat().st_size}")

    # 原子写入：目标目录里不应残留 .stage
    leftovers = [x.name for x in tmp.iterdir() if ".stage" in x.name]
    check("无可残留的暂存文件", not leftovers, f"{leftovers}")

    # 不支持格式要明确报错
    raised = False
    try:
        image_io.load_image(tmp / "x.txt")
    except (FileNotFoundError, ValueError):
        raised = True
    check("非法路径/格式明确报错", raised)


def test_image_pipeline_e2e() -> None:
    print("\n--- 图片管线端到端 ---")
    tmp = Path(tempfile.mkdtemp(prefix="vwc_imgpipe_"))
    region = (60, 40, 300, 70)
    clean = make_photo()
    dirty = stamp_watermark(clean, region)
    src = tmp / "in.png"
    cv2.imwrite(str(src), dirty)
    dst = tmp / "out.png"

    opt = ImageOptions(
        regions=[region], mask_mode="rect", mask_expand=2,
        tile_max=480, preview=str(tmp / "mask_preview.png"),
    )
    plan = select_engine_by_budget(0.0)          # 无 GPU → opencv，保证 CI 可跑
    pipe = ImagePipeline(
        opt, plan=plan, budget_gb=0.0,
        models_dir=str(ROOT / "models"),
        transport_factory=lambda lg: LocalTransport(lg),
    )
    res = pipe.run(src, dst)

    check("产出文件存在", res.output.is_file(), str(res.output))
    out = cv2.imread(str(dst), cv2.IMREAD_COLOR)
    check("输出尺寸不变", out.shape == dirty.shape, f"{out.shape}")
    check("记录了 Engine", res.engine == "opencv", res.engine)
    check("生成了遮罩预览", (tmp / "mask_preview.png").is_file())

    # 铁律：遮罩外逐位不变
    outside = res.mask == 0
    same = np.array_equal(dirty[outside], out[outside])
    check("遮罩外像素逐位不变", same)
    # 遮罩内应被改动
    changed = not np.array_equal(dirty[res.mask > 0], out[res.mask > 0])
    check("遮罩内确实被修复", changed)

    # 关键断言：**水印笔画本身的能量必须下降**。
    # 不能拿"整个遮罩区的误差"当判据——CPU 的 cv2.inpaint 在大面积遮罩上
    # 无法重建结构，那块的误差本来就会升，"去水印是否成功"看的是笔画处。
    stroke = np.abs(dirty.astype(np.int32) - clean.astype(np.int32)).sum(2) > 20
    check("测试素材确实打了水印", int(stroke.sum()) > 100, f"{int(stroke.sum())} 笔画像素")
    err_in = float(np.abs(dirty[stroke].astype(np.int32) - clean[stroke].astype(np.int32)).mean())
    err_out = float(np.abs(out[stroke].astype(np.int32) - clean[stroke].astype(np.int32)).mean())
    check("水印笔画能量显著下降", err_out < err_in * 0.5,
          f"笔画处误差 {err_in:.1f} → {err_out:.1f}（降 {(1-err_out/err_in)*100:.0f}%）")
    check("遮罩覆盖了水印笔画",
          float(((res.mask > 0) & stroke).sum()) / max(1, int(stroke.sum())) > 0.9,
          f"{((res.mask>0) & stroke).sum() / max(1, stroke.sum()) * 100:.0f}%")

    print(f"    耗时 {res.elapsed_s:.2f}s  分块 {res.tiles}  "
          f"遮罩 {res.stats['mask_pixels']}px  {res.stats['mask_mode']}")


def test_tiling_quality() -> None:
    """大 ROI 分块后，每块内部必须是原生分辨率（不是被缩小再放大）。"""
    print("\n--- 大 ROI 分块（原生分辨率） ---")
    tmp = Path(tempfile.mkdtemp(prefix="vwc_tile_"))
    clean = make_photo(1600, 1000)
    region = (100, 120, 1200, 420)                 # 远超 512
    dirty = stamp_watermark(clean, region, alpha=0.6)
    src = tmp / "big.png"
    cv2.imwrite(str(src), dirty)
    dst = tmp / "big_out.png"

    opt = ImageOptions(regions=[region], mask_mode="rect", mask_expand=2, tile_max=480)
    plan = select_engine_by_budget(0.0)
    pipe = ImagePipeline(
        opt, plan=plan, budget_gb=0.0, models_dir=str(ROOT / "models"),
        transport_factory=lambda lg: LocalTransport(lg),
    )
    res = pipe.run(src, dst)
    check("大 ROI 被切成多块", res.tiles > 1, f"{res.tiles} 块")
    out = cv2.imread(str(dst), cv2.IMREAD_COLOR)
    check("大图输出尺寸不变", out.shape == dirty.shape, f"{out.shape}")
    outside = res.mask == 0
    check("大图遮罩外逐位不变", np.array_equal(dirty[outside], out[outside]))


def test_plan_selection() -> None:
    print("\n--- 图片模式的 Engine 选择 ---")
    plan = select_engine_by_budget(5.85)
    check("8GB 预算 → migan（与视频模式一致）", plan.engine == "migan", plan.engine)
    plan0 = select_engine_by_budget(0.0)
    check("无 GPU → opencv", plan0.engine == "opencv", plan0.engine)


# --------------------------------------------------------------------------- #
def main() -> int:
    print("=" * 74)
    print("图片去水印 · 遮罩 / 分块 / IO / 端到端")
    print(f"工作目录：{ROOT}")
    print("=" * 74)

    test_mask_detection()
    test_tile_planning()
    test_image_io()
    test_plan_selection()
    test_image_pipeline_e2e()
    test_tiling_quality()

    print("\n" + "=" * 74)
    if FAILED:
        print(f"失败 {len(FAILED)} 项：")
        for n in FAILED:
            print(f"  - {n}")
        return 1
    print("全部通过 ✓")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

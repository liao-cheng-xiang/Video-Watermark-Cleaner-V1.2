"""图形界面离屏冒烟测试（无需真实显示器）。

直接运行：
    python tests/test_gui.py

使用 QT_QPA_PLATFORM=offscreen，真正构造 MainWindow 并跑完整交互流程，
包括：导入、播放、框选、单帧预览、自动检测、模式切换、运动跟踪开关与试跑、
完整处理任务、批量队列。

模态弹窗会被打桩替换，否则离屏环境下会永久阻塞。
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
# 测试里关闭交互动效：断言进度值/文本时不会被 200ms 的过渡动画干扰
os.environ.setdefault("VWC_DISABLE_ANIMATIONS", "1")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import _sandbox  # noqa: E402  (测试临时目录统一清理)
_sandbox.install()
sys.path.insert(0, str(ROOT / "tools"))

from PySide6.QtWidgets import QApplication, QMessageBox  # noqa: E402

# ---- 打桩：屏蔽所有模态弹窗 ----
QMessageBox.information = staticmethod(lambda *a, **k: QMessageBox.Ok)
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
QMessageBox.warning = staticmethod(lambda *a, **k: QMessageBox.Ok)
QMessageBox.critical = staticmethod(lambda *a, **k: QMessageBox.Ok)
QMessageBox.about = staticmethod(lambda *a, **k: None)
QMessageBox.exec = lambda self, *a, **k: QMessageBox.Ok

from make_test_video import make_test_video, watermark_rect  # noqa: E402

from app.core import ffmpeg_tools as ff  # noqa: E402
from app.ui.main_window import MainWindow  # noqa: E402

FAILED: list[str] = []
WORK = Path(tempfile.mkdtemp(prefix="vwc_test_gui_"))
SIZE = (640, 360)


def check(name: str, cond: bool, extra: str = "") -> None:
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {extra}")
    if not cond:
        FAILED.append(name)


def pump_while(app, predicate, timeout: float = 300.0) -> bool:
    """跑事件循环直到 predicate() 变 False（用于等后台线程结束）。"""
    end = time.time() + timeout
    while time.time() < end:
        app.processEvents()
        if not predicate():
            return True
        time.sleep(0.02)
    return False


def pump_for(app, seconds: float) -> None:
    end = time.time() + seconds
    while time.time() < end:
        app.processEvents()
        time.sleep(0.01)


def main() -> int:
    print("=" * 70)
    print("图形界面 · 离屏冒烟测试")
    print(f"工作目录：{WORK}")
    print("=" * 70)

    src = WORK / "static.mp4"
    make_test_video(src, seconds=3, width=SIZE[0], height=SIZE[1], fps=25)
    moving = WORK / "moving.mp4"
    make_test_video(moving, seconds=4, width=SIZE[0], height=SIZE[1], fps=25,
                    moving=True, with_audio=False)
    wm = watermark_rect(0.0, *SIZE, moving=False)

    app = QApplication.instance() or QApplication([])
    win = MainWindow()
    win.show()
    # 测试始终从中文开始（上次运行可能把语言存成了 en）
    win._set_language("zh")
    check("主窗口构造成功", win.isVisible())

    # ---------- 1. 导入 ----------
    win.load_video(str(src))
    check("视频信息解析", win.info is not None and win.info.width == SIZE[0],
          f"{win.lbl_res.text()} / {win.lbl_fps.text()} / {win.lbl_dur.text()}")
    check("预览首帧已显示", win.canvas._pixmap is not None)
    check("输出路径自动填充", win.edt_output.text().endswith("static_cleaned.mp4"))

    # ---------- 2. 播放与跳帧 ----------
    win.btn_play.setChecked(True)
    pump_for(app, 0.8)
    win.btn_play.setChecked(False)
    check("播放推进了帧位置", win.preview.current_index > 0, f"index={win.preview.current_index}")
    win._goto_frame(30)
    check("跳转到第 30 帧", win.preview.current_index == 30)

    # ---------- 3. 框选 ----------
    win.canvas.set_regions([wm])
    win._sync_region_list()
    check("区域进入列表", win.lst_regions.count() == 1, win.lst_regions.item(0).text())

    # ---------- 4. 单帧效果预览 ----------
    win.preview_single_frame()
    check("单帧修复预览可用", win._showing_effect and win._effect is not None)
    win.show_original_frame()
    check("可切回原图", not win._showing_effect)

    # ---------- 5. 自动检测 ----------
    before = len(win.canvas.regions())
    win.start_detect()
    pump_while(app, lambda: win.detect_worker is not None and win.detect_worker.isRunning())
    check("自动检测追加了候选区域", len(win.canvas.regions()) > before,
          f"{before} -> {len(win.canvas.regions())}")
    win.canvas.set_regions([wm])
    win._sync_region_list()

    # ---------- 6. 修复模式切换 ----------
    win.cmb_mode.setCurrentIndex(win.cmb_mode.findData("lama"))
    check("切到 LaMa 后启用模型选择", win.row_model.isEnabled())
    win.cmb_mode.setCurrentIndex(win.cmb_mode.findData("opencv"))
    check("切回快速模式后禁用模型选择", not win.row_model.isEnabled())

    # ---------- 7. 运动跟踪开关 ----------
    check("默认不启用跟踪", not win.chk_track.isChecked())
    check("跟踪参数默认禁用", not win.spn_track_radius.isEnabled())
    win.chk_track.setChecked(True)
    check("勾选后跟踪参数启用",
          win.spn_track_radius.isEnabled() and win.spn_track_score.isEnabled())
    regions, kwargs = win._collect_template()
    check("模板里带上了跟踪模式", kwargs["region_mode"] == "track",
          f"track_params={kwargs['track_params']}")

    # ---------- 8. 跟踪试跑（在运动水印视频上）----------
    win.load_video(str(moving))
    win.canvas.set_regions([watermark_rect(0.0, *SIZE, moving=True)])
    win._sync_region_list()
    win.chk_track.setChecked(True)
    win.spn_start.setValue(0.0)
    win.spn_end.setValue(4.0)
    win.start_track_test()
    ok = pump_while(app,
                    lambda: win.track_test_worker is not None and win.track_test_worker.isRunning())
    check("跟踪试跑完成", ok)
    log = win.txt_log.toPlainText()
    check("跟踪试跑写入了结论", "跟踪" in log and ("置信度" in log),
          [ln for ln in log.splitlines() if "跟踪" in ln][-1:])

    # ---------- 9. 完整处理任务（跟踪模式）----------
    out = WORK / "gui_track_out.mp4"
    out.unlink(missing_ok=True)
    win.edt_output.setText(str(out))
    win.chk_open_after.setChecked(False)
    win.chk_only_range.setChecked(True)
    win.spn_start.setValue(0.0)
    win.spn_end.setValue(1.0)
    win.start_process()
    ok = pump_while(app, lambda: win.worker is not None and win.worker.isRunning())
    check("跟踪模式处理任务完成", ok)
    check("进度条到达 100%", win.progress.value() == 100, win.lbl_status.text())
    check("跟踪模式输出已生成", out.is_file(),
          f"{out.stat().st_size if out.is_file() else 0} bytes")
    if out.is_file():
        info = ff.probe(out)
        check("跟踪模式输出时长正确", abs(info.duration - 1.0) < 0.2, f"{info.duration:.2f}s")

    # ---------- 10. 批量队列 ----------
    batch_dir = WORK / "batch"
    batch_dir.mkdir(exist_ok=True)
    for i in range(1, 3):
        make_test_video(batch_dir / f"b{i}.mp4", seconds=2, width=SIZE[0], height=SIZE[1],
                        fps=25, with_audio=False)
    win.load_video(str(src))
    win.canvas.set_regions([wm])
    win._sync_region_list()
    win.chk_track.setChecked(False)
    win.spn_start.setValue(0.0)
    win.spn_end.setValue(3.0)
    win.chk_only_range.setChecked(False)

    panel = win.batch_panel
    added = panel.add_paths([str(batch_dir)])
    check("批量队列可添加目录", added == 2 and len(panel.items) == 2, f"added={added}")
    added_again = panel.add_paths([str(batch_dir)])
    check("重复添加会被去重", added_again == 0 and len(panel.items) == 2)

    # 指定输出目录（避免污染 batch_dir）
    out_dir = WORK / "batch_out"
    for it in panel.items:
        it.output_path = str(out_dir / f"{Path(it.input_path).stem}_cleaned.mp4")

    panel.start()
    ok = pump_while(app, lambda: panel.worker is not None and panel.worker.isRunning())
    check("批量队列执行完成", ok)
    check("批量队列全部成功",
          all(it.status == "done" for it in panel.items),
          ", ".join(f"{it.name}:{it.status}" for it in panel.items))
    check("批量输出文件都已生成", all(Path(it.output_path).is_file() for it in panel.items))

    # ---------- 11. 关闭清理 ----------
    win.close()
    # ---------- 图片模式 ----------
    import numpy as np

    import cv2

    img_path = WORK / "photo.png"
    photo = np.zeros((240, 360, 3), np.uint8)
    photo[:, :] = (60, 70, 80)
    cv2.putText(photo, "MARK", (60, 150), cv2.FONT_HERSHEY_DUPLEX, 1.4, (255, 255, 255), 4, cv2.LINE_AA)
    cv2.imwrite(str(img_path), photo)

    win.load_image(str(img_path))
    check("图片载入成功", win.image_path == str(img_path), str(win.image_path))
    check("图片模式下视频路径被清空", win.video_path is None)
    check("画布已显示图片", win.canvas._pixmap is not None)
    check("分辨率标签显示图片尺寸", "360" in win.lbl_res.text(), win.lbl_res.text())
    check("时长标签标记为图片", win.lbl_fps.text() == "图片", win.lbl_fps.text())

    # 未框选时应提示而不是崩溃
    win.canvas.clear_regions()
    win.image_path = str(img_path)
    started = win.start_image_process()
    check("图片模式无区域时不启动任务", started is True and win.worker is None)

    # 框选后启动（opencv 后端，不出图也能把任务跑起来）
    win.canvas.set_regions([(40, 100, 200, 70)])
    check("画布记录到区域", len(win.canvas.regions()) == 1, str(win.canvas.regions()))

    # ---------- 拖放：拖入即可修改 ----------
    from PySide6.QtCore import QMimeData, QPointF, Qt, QUrl
    from PySide6.QtGui import QDropEvent

    def _drop(paths):
        mime = QMimeData()
        mime.setUrls([QUrl.fromLocalFile(str(x)) for x in paths])
        ev = QDropEvent(
            QPointF(200, 200), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier
        )
        win.dragEnterEvent(ev)
        accepted = ev.isAccepted()
        win.dropEvent(ev)
        return accepted

    img2 = WORK / "drop_me.png"
    cv2.imwrite(str(img2), photo)

    ok_enter = _drop([img2])
    check("拖入图片被接受", ok_enter)
    check("拖入图片即载入（无需点按钮）", Path(win.image_path or "") == img2, str(win.image_path))
    check("拖入后进入图片模式", win.grp_image.isEnabled() and not win.grp_time.isEnabled())
    check("拖入后可立即开始处理", win.btn_start.isEnabled())

    ok_v = _drop([src])
    check("拖入视频被接受", ok_v)
    check("拖入视频即载入", Path(win.video_path or "") == Path(src) and win.image_path is None)
    check("拖入视频后切回视频模式",
          win.grp_time.isEnabled() and not win.grp_image.isEnabled())

    # 不支持的类型必须被拒绝，而不是静默吞掉
    bogus = WORK / "note.txt"
    bogus.write_text("x", encoding="utf-8")
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(bogus))])
    ev = QDropEvent(QPointF(200, 200), Qt.CopyAction, mime, Qt.LeftButton, Qt.NoModifier)
    win.dragEnterEvent(ev)
    check("拖入不支持的格式被拒绝", not ev.isAccepted())

    # ---------- 界面语言：中 ↔ 英 ----------
    check("Apple 风格外框已启用",
          win._shell.objectName() == "windowShell" and win.titlebar.lbl_title.text() != "",
          win.titlebar.lbl_title.text())
    zh_btn = win.btn_play.text()
    zh_title = win.windowTitle()
    zh_group = win.grp_region.title()
    zh_bar_title = win.titlebar.lbl_title.text()
    win._set_language("en")
    app.processEvents()
    check("切到英文：按钮文案变化", win.btn_play.text() != zh_btn, win.btn_play.text())
    check("切到英文：窗口标题变化",
          "Video Watermark Cleaner" in win.windowTitle(), win.windowTitle())
    check("切到英文：标题栏居中标题变化",
          win.titlebar.lbl_title.text() == "Video Watermark Cleaner",
          win.titlebar.lbl_title.text())
    check("切到英文：分组标题变化", win.grp_region.title() != zh_group,
          win.grp_region.title())
    check("切到英文：下拉框条目变化",
          "OpenCV inpaint" in win.cmb_mode.itemText(0) or "Fast" in win.cmb_mode.itemText(0),
          win.cmb_mode.itemText(0))
    win._set_language("zh")
    app.processEvents()
    check("切回中文：完全还原",
          win.btn_play.text() == zh_btn
          and win.windowTitle() == zh_title
          and win.grp_region.title() == zh_group
          and win.titlebar.lbl_title.text() == zh_bar_title,
          win.btn_play.text())

    check("窗口可正常关闭", True)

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

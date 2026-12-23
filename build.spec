# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 打包配置。

用法：
    pyinstaller build.spec --noconfirm

产物（默认目录模式）：
    dist/视频去水印/
        视频去水印.exe   图形界面（无控制台）
        视频去水印-命令行.exe                 命令行 / 批量（带控制台）
        _internal/                  两者共享的运行时（PySide6/OpenCV/...）
        ffmpeg.exe, ffprobe.exe     可选，见 WITH_FFMPEG
        models/                     可选，见 models/*.onnx

为什么是两个 exe：
    GUI 版必须 windowed，否则双击会弹黑框；但 windowed 程序在命令行里跑没有
    stdout，`--cli` 的输出会被丢掉。两个 exe 共享同一个 _internal，额外体积只有
    几百 KB。

可选环境变量：
    ONEFILE=1        打包成单个 exe（启动时需解包，首次启动慢 3~10 秒）
                     onefile 模式下只产出 GUI exe
    WITH_FFMPEG=1    把 bin/ffmpeg.exe、bin/ffprobe.exe 一起打包（+420MB，用户免安装）
    WITH_ONNX=1      打包 onnxruntime（高质量 LaMa 模式，+50~230MB）
    WITH_CUDA=1      连同 CUDA/cuDNN 运行库一起打包（+1.2GB），
                     让 LaMa 在打包版里也能走 GPU。
                     不带的话 LaMa 只能跑 CPU —— 实测 1748ms/帧，
                     5 分钟 1080p60 的片子要 8.9 小时，基本没法用。
    WITH_MODEL=0     不把 models/*.onnx 打进包（默认打）。省 ~200MB，
                     代价是用户必须自己放模型才能用高质量模式。
"""

import os
import site
import sys
from pathlib import Path

from PyInstaller.utils.hooks import collect_dynamic_libs

ROOT = Path(SPECPATH).resolve()
ONEFILE = os.environ.get("ONEFILE") == "1"
WITH_FFMPEG = os.environ.get("WITH_FFMPEG") == "1"
WITH_ONNX = os.environ.get("WITH_ONNX") == "1"
WITH_CUDA = os.environ.get("WITH_CUDA") == "1"

# --------------------------------------------------------------------------- #
# 一起打包的数据 / 二进制
# --------------------------------------------------------------------------- #
datas = []
binaries = []
hiddenimports = ["cv2", "numpy"]


# --------------------------------------------------------------------------- #
# 惰性加载的模块必须显式声明
# --------------------------------------------------------------------------- #
# app/engines/registry.py 用 `importlib.import_module(spec.module)` 按**字符串**
# 加载具体 Engine，PyInstaller 的静态分析看不到这种导入 —— 打包后会出现：
#     ModuleNotFoundError: No module named 'app.engines.opencv_engine'
# 而源码运行一切正常，只在发布版暴露。
#
# 这里**从注册表自动枚举**，而不是手写清单：新增 Engine 时不需要再改 spec，
# 从根上避免"清单漂移"。注册表本身只依赖标准库，可以在构建期安全导入。
def _collect_lazy_modules() -> list[str]:
    import sys as _sys

    if str(ROOT) not in _sys.path:
        _sys.path.insert(0, str(ROOT))
    mods: list[str] = []
    try:
        from app.engines.registry import ENGINE_SPECS

        mods += sorted({s.module for s in ENGINE_SPECS.values()})
        print(f"[build.spec] 从注册表枚举到 {len(mods)} 个 Engine 模块")
    except Exception as exc:  # noqa: BLE001
        print(f"[build.spec] 警告：无法导入注册表（{exc}），退回手写清单")
        mods += [
            "app.engines.opencv_engine",
            "app.engines.migan_onnx",
            "app.engines.lama_onnx",
            "app.engines.propainter_engine",
            "app.engines.diffueraser_engine",
            "app.engines.decouple_couple_engine",
        ]

    # 推理子进程是按 mode 动态取入口的（scheduler._worker_target），同样看不到
    mods += [
        "app.workers.inference_worker",
        "app.workers.ort_worker",
        "app.workers.torch_worker",
        "app.workers.cpu_worker",
        "app.workers.protocol",
        # 图片管线与 Engine 层，均为函数内延迟导入
        "app.services.hardware",
        "app.services.scheduler",
        "app.services.config_loader",
        "app.services.image_io",
        "app.services.image_pipeline",
        "app.core.image_mask",
        "app.core.unblend",
    ]
    return sorted(set(mods))


hiddenimports += _collect_lazy_modules()

# 实验配置（engines.yaml）
#
# services/config_loader 的查找顺序是「CWD/configs → _MEIPASS/configs」。
# 不随包收集的话，打包版永远走代码默认值：用户改 YAML 做实验对照时，
# **源码运行生效、打包版不生效**——这种"看起来改了其实没改"的差异最难排查。
configs_dir = ROOT / "configs"
if configs_dir.is_dir():
    datas.append((str(configs_dir), "configs"))
    print(f"[build.spec] 已收集 configs/（{len(list(configs_dir.glob('*.yaml')))} 个 YAML）")

# 内置模型
#
# 策略：**内置一份默认模型，外部 models/ 优先**。
#   · 打包内置 → 用户拿到就能用高质量模式，不必先找 200MB 权重；
#   · 外部优先 → 换模型不用重新打包（config.model_search_dirs 里 app_root 排在
#     _MEIPASS 之前，exe 同级 models/ 会覆盖包内那份）。
# 不想把权重打进包时设 WITH_MODEL=0，构建产物体积可少 ~200MB。
WITH_MODEL = os.environ.get("WITH_MODEL", "1") == "1"
models_dir = ROOT / "models"
if WITH_MODEL and models_dir.is_dir():
    for pattern in ("*.onnx", "*.md"):
        for f in sorted(models_dir.glob(pattern)):
            datas.append((str(f), "models"))
    packed = [f.name for f in models_dir.glob("*.onnx")]
    print(f"[build.spec] 已收集 {len(packed)} 个模型：{', '.join(packed) or '（无）'}")
else:
    print("[build.spec] 未内置模型（WITH_MODEL=0 或 models/ 为空），需放到 exe 同级 models\\")

# 说明文档
for doc in ("README.md", "LICENSE.txt", "使用说明.txt"):
    p = ROOT / doc
    if p.is_file():
        datas.append((str(p), "."))

# 主题资源（SVG 勾选框 / 箭头图标）
assets_dir = ROOT / "assets"
if assets_dir.is_dir():
    datas.append((str(assets_dir), "assets"))

# FFmpeg（可选）
if WITH_FFMPEG:
    found = 0
    for exe in ("ffmpeg.exe", "ffprobe.exe"):
        p = ROOT / "bin" / exe
        if p.is_file():
            binaries.append((str(p), "."))
            found += 1
        else:
            print(f"[build.spec] 警告：未找到 {p}，不会打包 {exe}")
    print(f"[build.spec] 已收集 {found} 个 FFmpeg 可执行文件")

# ONNX Runtime（可选）
if WITH_ONNX:
    try:
        import onnxruntime  # noqa: F401

        hiddenimports += ["onnxruntime", "onnxruntime.capi._pybind_state"]
        ort_libs = collect_dynamic_libs("onnxruntime")
        if not WITH_CUDA:
            # 本机装的是 onnxruntime-gpu，它的 capi 目录里带着 185MB 的
            # providers_cuda.dll。lite 包（不带 CUDA 运行库）里这个 DLL
            # **永远加载失败**：启动时刷一条 EP Error，然后回落到 CPU。
            # 既然用不上，就别打进去——包小 185MB，日志也干净。
            drop = ("onnxruntime_providers_cuda.dll", "onnxruntime_providers_tensorrt.dll")
            before = len(ort_libs)
            ort_libs = [
                (src, dst) for (src, dst) in ort_libs
                if os.path.basename(src).lower() not in drop
            ]
            print(f"[build.spec] lite 包：已排除 CUDA 版 ORT provider（{before - len(ort_libs)} 个文件）")
        binaries += ort_libs
        print("[build.spec] 已收集 onnxruntime，高质量 LaMa 模式可用")
    except ImportError:
        print("[build.spec] 警告：当前环境没装 onnxruntime，LaMa 模式在目标机上不可用")
    except Exception as exc:  # noqa: BLE001
        print(f"[build.spec] 警告：收集 onnxruntime 失败（{exc}）")

# CUDA / cuDNN 运行库（可选，但想让 LaMa 走 GPU 就必须带）
if WITH_CUDA and WITH_ONNX:
    cuda_files: list[tuple[str, str]] = []
    pkg_dirs = set()
    try:
        pkg_dirs |= set(site.getsitepackages())
        pkg_dirs.add(site.getusersitepackages())
    except (AttributeError, OSError):
        pass
    try:
        import sysconfig

        pkg_dirs.add(sysconfig.get_paths()["purelib"])
    except (KeyError, OSError):
        pass

    for sp in pkg_dirs:
        nvidia = Path(sp) / "nvidia"
        if not nvidia.is_dir():
            continue
        for dll in sorted(nvidia.rglob("*.dll")):
            # 保持 nvidia/<组件>/... 的相对结构,
            # 运行时由 inpainter.ensure_cuda_dlls() 递归找到并加入 DLL 搜索路径
            rel = dll.relative_to(nvidia)
            cuda_files.append((str(dll), str(Path("nvidia") / rel.parent)))

    if cuda_files:
        total_mb = sum(Path(src).stat().st_size for src, _ in cuda_files) / 1048576
        binaries += cuda_files
        print(f"[build.spec] 已收集 {len(cuda_files)} 个 CUDA/cuDNN 文件（{total_mb:.0f} MB）")
    else:
        print("[build.spec] 警告：未找到 nvidia-* CUDA 运行库，"
              "请先 pip install nvidia-cudnn-cu13 nvidia-cublas-cu13 nvidia-cuda-runtime-cu13")
elif WITH_CUDA:
    print("[build.spec] 提示：WITH_CUDA 需要同时开启 WITH_ONNX，已忽略")

# --------------------------------------------------------------------------- #
# 排除用不到的大块依赖
#
# 注意：不要排除 shiboken6 / shiboken6.Shiboken —— 那是 PySide6 的必需运行时；
# 也不要排除 PySide6.QtOpenGL，Qt6Gui 的某些渲染路径会用到它。
# --------------------------------------------------------------------------- #
excludes = [
    # 与本项目无关的大件
    "tkinter", "matplotlib", "scipy", "pandas", "IPython", "jupyter", "notebook",
    "torch", "torchvision", "tensorflow", "sklearn", "sympy", "pytest",
    # Qt 里明确没用到的模块
    "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick",
    "PySide6.QtWebChannel", "PySide6.QtWebSockets",
    "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.Qt3DAnimation", "PySide6.Qt3DExtras",
    "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtGraphs",
    "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets", "PySide6.QtSpatialAudio",
    "PySide6.QtQuick", "PySide6.QtQuick3D", "PySide6.QtQuickWidgets", "PySide6.QtQml",
    "PySide6.QtBluetooth", "PySide6.QtNfc", "PySide6.QtPositioning", "PySide6.QtLocation",
    "PySide6.QtSql", "PySide6.QtTest", "PySide6.QtDesigner", "PySide6.QtHelp",
    "PySide6.QtPdf", "PySide6.QtPdfWidgets", "PySide6.QtSerialPort",
    "PySide6.QtSensors", "PySide6.QtRemoteObjects", "PySide6.QtScxml",
    "PySide6.QtStateMachine", "PySide6.QtTextToSpeech", "PySide6.QtHttpServer",
    "PySide6.QtNetworkAuth", "PySide6.QtUiTools", "PySide6.QtSvgWidgets",
]

block_cipher = None
icon_path = ROOT / "assets" / "app.ico"
icon = str(icon_path) if icon_path.is_file() else None


def make_analysis(entry: str):
    return Analysis(
        [str(ROOT / entry)],
        pathex=[str(ROOT)],
        binaries=binaries,
        datas=datas,
        hiddenimports=hiddenimports,
        hookspath=[],
        hooksconfig={},
        runtime_hooks=[],
        excludes=excludes,
        win_no_prefer_redirects=False,
        win_private_assemblies=False,
        cipher=block_cipher,
        noarchive=False,
    )


APP_NAME = "视频去水印"
CLI_NAME = "视频去水印-命令行"


def _strip_ort_cuda(analysis) -> None:
    """从 Analysis 的 binaries 里去掉 CUDA 版 ORT provider。

    为什么还要在这里再过滤一次：PyInstaller 自带 `hook-onnxruntime`，
    它会把 capi 目录**所有** DLL 也收集进来——我们在前面过滤了显式列表，
    hook 又加回去了。所以必须在 TOC 阶段（Analysis 完成后、EXE/COLLECT 之前）
    再拿掉一次，否则 lite 包会白背 185MB 永远加载失败的 DLL。
    """
    drop = ("providers_cuda", "providers_tensorrt")
    before = len(analysis.binaries)
    analysis.binaries = [
        b for b in analysis.binaries
        if not any(d in str(b[0]).lower().replace("\\", "/") for d in drop)
    ]
    removed = before - len(analysis.binaries)
    if removed:
        print(f"[build.spec] 已从 TOC 移除 {removed} 个 CUDA 版 ORT provider")


a_gui = make_analysis("run_gui.py")
if WITH_ONNX and not WITH_CUDA:
    _strip_ort_cuda(a_gui)
pyz_gui = PYZ(a_gui.pure, a_gui.zipped_data, cipher=block_cipher)

if ONEFILE:
    exe = EXE(
        pyz_gui,
        a_gui.scripts,
        a_gui.binaries,
        a_gui.zipfiles,
        a_gui.datas,
        [],
        name=APP_NAME,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        upx_exclude=[],
        runtime_tmpdir=None,
        console=False,                 # GUI：不弹黑框
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        icon=icon,
    )
else:
    a_cli = make_analysis("run_cli.py")
    if WITH_ONNX and not WITH_CUDA:
        _strip_ort_cuda(a_cli)
    pyz_cli = PYZ(a_cli.pure, a_cli.zipped_data, cipher=block_cipher)

    exe_gui = EXE(
        pyz_gui,
        a_gui.scripts,
        [],
        exclude_binaries=True,
        name=APP_NAME,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=False,
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        icon=icon,
    )
    exe_cli = EXE(
        pyz_cli,
        a_cli.scripts,
        [],
        exclude_binaries=True,
        name=CLI_NAME,
        debug=False,
        bootloader_ignore_signals=False,
        strip=False,
        upx=False,
        console=True,                  # CLI：保留控制台，能打印进度和日志
        disable_windowed_traceback=False,
        argv_emulation=False,
        target_arch=None,
        codesign_identity=None,
        entitlements_file=None,
        icon=icon,
    )
    coll = COLLECT(
        exe_gui,
        exe_cli,
        a_gui.binaries,
        a_gui.zipfiles,
        a_gui.datas,
        strip=False,
        upx=False,
        upx_exclude=[],
        name=APP_NAME,
    )

    # ------------------------------------------------------------------ #
    # 打包后整理：让用户打开文件夹就知道该点哪个、结果去哪
    # ------------------------------------------------------------------ #
    # 说明文档默认被塞进 _internal\，用户根本看不到；
    # 复制一份到顶层，并预建「输出」文件夹 + 放一份说明，
    # 免得用户看到一个空文件夹以为是坏的。
    import shutil

    out_dir = Path(globals().get("DISTPATH", ROOT / "dist")) / APP_NAME
    if out_dir.is_dir():
        for doc in ("使用说明.txt", "README.md"):
            src_doc = ROOT / doc
            if src_doc.is_file():
                try:
                    shutil.copy2(src_doc, out_dir / doc)
                except OSError:
                    pass

        outbox = out_dir / "输出"
        outbox.mkdir(exist_ok=True)
        # 用 utf-8-sig 写：不带 BOM 的 UTF-8 在部分 Windows 环境下会被
        # 记事本/预览按系统 ANSI（GBK）解码，用户双击看到的就是乱码。
        (outbox / "说明.txt").write_text(
            "这个文件夹是放处理结果的。\n"
            "\n"
            "每次处理完成后，成片都会出现在这里，文件名是：\n"
            "    <原视频文件名>_cleaned.mp4\n"
            "\n"
            "程序界面上也有一个「打开」按钮，点一下就能直接跳到这个文件夹。\n"
            "默认情况下处理完成后会自动打开它。\n"
            "\n"
            "这个说明文件可以删掉，不影响使用。\n",
            encoding="utf-8-sig",
        )

        (out_dir / "先读我.txt").write_text(
            "视频去水印小工具\n"
            "================\n"
            "\n"
            "【怎么用】\n"
            "    双击「视频去水印.exe」，第一次运行会弹出使用须知，确认后进入主界面。\n"
            "    打开视频 → 在水印上拖一个框 → 点「开始处理」。\n"
            "    图片也一样：把图片拖进窗口（或「打开图片…」），框选后直接开始。\n"
            "\n"
            "【结果在哪】\n"
            "    就在本文件夹下的「输出」文件夹里。\n"
            "    处理完成后程序会自动帮你打开它。\n"
            "\n"
            "【文件夹里都是什么】\n"
            "    视频去水印.exe        主程序，双击这个\n"
            "    视频去水印-命令行.exe  命令行/批量处理，普通使用不需要\n"
            "    输出\\                 处理结果都放这里\n"
            "    使用说明.txt          完整说明（参数、批量、常见问题）\n"
            "    _internal\\            程序运行库，不要删除、不用理会\n"
            "\n"
            "【整个文件夹可以随便挪】\n"
            "    想放到 D 盘或桌面都行，只要整个文件夹一起移动。\n"
            "    但请不要只把 exe 单独拖出来——它需要旁边的 _internal。\n"
            "\n"
            "【合规提醒】\n"
            "    本工具仅用于处理您拥有版权或已获授权的视频。\n"
            "    请勿用于去除他人版权水印、来源标识，或规避平台限制。\n"
            "\n"
            "【问题反馈】\n"
            "    2481934861@qq.com\n"
            "    请附：版本号、Windows 版本、素材编码/分辨率、日志里的报错原文。\n"
            "\n"
            "【English】\n"
            "    Double-click 视频去水印.exe → box the watermark → start.\n"
            "    Images can be dragged in too. Full guide: 使用说明.txt (bilingual).\n"
            "    Feedback: 2481934861@qq.com\n"
            "\n"
            "【语言 / Language】\n"
            "    菜单「设置 → 语言 / Language」可切换 中文 / English，立即生效并记住。\n"
            "    Settings → Language switches 中文 / English instantly.\n"
            "\n"
            "【安全提示 / Security】\n"
            "    未签名：首次运行可能提示「Windows 已保护你的电脑」\n"
            "        → 点「更多信息」→「仍要运行」。\n"
            "    Unsigned build: if SmartScreen warns, click \"More info\" → \"Run anyway\".\n",
            encoding="utf-8-sig",
        )

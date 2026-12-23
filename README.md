# 视频去水印小工具 · Video Watermark Cleaner

> Windows 优先、可打包成 exe 的本地视频画面修复工具。
> 导入视频 → 预览 → 框选/自动检测水印区域 → 选择修复算法 → 导出修复后的视频（保留原音频与画质）。

**核心能力**

| 能力 | 说明 |
|---|---|
| 手动框选 | 画面上拖拽即可，支持多区域、移动、缩放手柄 |
| **运动水印跟踪** | 水印位置会移动？勾一下，逐帧重新定位（实测中心误差 < 1px） |
| 自动检测 | 时序最小梯度法，无需任何模型；也可接自训练 YOLO |
| 快速修复 | OpenCV inpaint，CPU 上就能跑到 30+ fps |
| 高质量修复 | LaMa (ONNX) / ProPainter（视频级） |
| **图片去水印** | 单张 PNG/JPG/WebP/TIFF：局部中值对比遮罩 + 分块原生分辨率修复（视频做不到） |
| **批量队列** | 一次配置，处理一整个目录；支持并行、跳过已存在、逐文件检测 |
| 时间区间 | 只处理第 10~60 秒，或整片导出、区间外原样保留 |
| GPU 加速 | NVENC/QSV/AMF 编码 + ONNX Runtime GPU，无 GPU 自动降级 |
| 双入口 | 图形界面 + 完整命令行（可脚本化、可批处理） |

**⚠️ 使用边界：本工具仅用于处理你拥有版权或已获得明确授权的视频。**
禁止用于去除他人作品的版权水印、作者署名、来源标识，或规避视频平台的内容识别与审核机制。
详见文末[合规声明](#11-合规声明)。

> 反馈 / 联系：**2481934861@qq.com**（也欢迎在仓库 Issues 里提问）
> English readers: jump to **[English Quick Start](#english-quick-start)**.

**界面预览（Apple / macOS 风格外观，v1.4.0）**

![视频模式 · Apple 风格界面](docs/screenshots/ui_apple_video.png)
![图片模式 · Apple 风格界面](docs/screenshots/ui_apple_image.png)
![空状态 · Apple 风格界面](docs/screenshots/ui_apple_empty.png)

> 无边框圆角窗口 + 左上角红黄绿交通灯 + 居中标题 + 白色分组卡片浮于浅灰底（类似 macOS「系统设置」）
> + 深色圆角预览画布（类似 QuickTime）+ 细窄浮层滚动条 + 系统蓝强调色。仅改外观，全部功能与快捷键保持不变。
> 主题定义在 `app/ui/theme.py`，窗口外框在 `app/ui/chrome.py`，交互动效在 `app/ui/motion.py`。
>
> **交互动效（v1.4.0）**：窗口淡入、按钮按压缩放/变暗反馈、交通灯悬停渐变、进度条平滑过渡、
> 设置面板惯性平滑滚动、菜单/徽标/合规弹窗淡入、画布首次出图淡入与新建/选中选区的高亮扩散。
> 测试或截图可设 `VWC_DISABLE_ANIMATIONS=1` 关闭全部动效。

---

## English Quick Start

**Video / Image Watermark Cleaner** is a local, Windows-first desktop tool
(PySide6 + OpenCV + FFmpeg) that repairs (inpaints) watermarked regions in
footage or images that you own or are authorized to edit.

> ⚠️ **Use it only on content you own or have explicit permission to edit.**
> Do not use it to remove copyright notices, author attribution or platform
> identifiers, or to evade content moderation.

| Feature | Notes |
|---|---|
| Manual box selection | drag on the preview; multiple regions per file |
| Moving-watermark tracking | phase correlation + template refine (~0.5 px mean error) |
| Auto-detection | temporal-minimum gradient (video), median contrast (image) |
| Fast repair | `cv2.inpaint`, runs on CPU |
| High quality | LaMa (ONNX); ProPainter (video-level, external repo) |
| Image mode | PNG/JPG/WebP/BMP/TIFF; tiled repair at native resolution |
| Batch queue | whole folders, parallel jobs, skip-existing, per-file detection |
| Time range | process only e.g. 10–60 s, keep the rest untouched |
| GPU | NVENC/QSV/AMF encoding + ONNX Runtime CUDA, auto fallback to CPU |
| Two entry points | PySide6 GUI and a scriptable CLI |

**Requirements**: Windows 10/11 · Python 3.11/3.12 (source run) · FFmpeg ·
optional NVIDIA GPU (CUDA 13 + cuDNN 9 for ONNX Runtime 1.31).

**Install (from source)**

```powershell
git clone <your-repo-url> video-watermark-cleaner
cd video-watermark-cleaner
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
winget install --id Gyan.FFmpeg -e
```

**Run**

```powershell
python -m app.main                                              # GUI
python -m app.main --cli in.mp4 -o out.mp4 --rect 20,20,240,90  # video
python -m app.main --cli photo.jpg -o photo.png --rect 100,820,480,90
python -m app.main --cli --batch D:\clips -o D:\out --rect 20,20,240,90 --jobs 2
```

**Prebuilt binaries**: see GitHub *Releases*. The full CUDA build is ~2.4 GB and
exceeds GitHub's 2 GB per-asset limit, so the release ships a lite build
(~990 MB, no CUDA); the full build can be split with 7-Zip or hosted elsewhere.
The executables are **unsigned**: if SmartScreen shows *"Windows protected your PC"*,
click **More info → Run anyway** (details in §9.2 *Windows Security Notice*).

**UI language**: switch between **中文 / English** under *Settings → Language*; it
applies instantly and is remembered. Menu, buttons, labels, dialogs and canvas hints
are translated; processing log lines from the engine remain in Chinese.

**Appearance & motion (v1.4.0)**: the interface follows Apple's macOS visual language — a
frameless rounded window with traffic lights and a centered title, white grouped cards
on `#F5F5F7`, a dark rounded preview canvas, `#007AFF` accents and slim scrollbars.
Interactions are animated with Qt's `QPropertyAnimation` (90–360ms, OutCubic): window
fade-in, press feedback on buttons, animated traffic-light hover, smoothly interpolated
progress bars, inertial smooth scrolling, fading menus/badge/dialogs, first-frame fade-in
and a pulse highlight on new/selected watermark regions. Set `VWC_DISABLE_ANIMATIONS=1`
to turn all motion off. All processing features and shortcuts are unchanged.

![English UI · Apple style](docs/screenshots/ui_apple_english.png)

**Docs**: `使用说明.txt` (bilingual quick guide) ·
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) (design & degradation strategy) ·
[docs/RELEASE.md](docs/RELEASE.md) (packaging & publishing).

**Contact**: 2481934861@qq.com

---

## 目录

1. [需求澄清](#1-需求澄清)
2. [技术架构](#2-技术架构)
3. [项目目录结构](#3-项目目录结构)
4. [依赖安装](#4-依赖安装)
5. [快速开始](#5-快速开始)
6. [关键实现说明](#6-关键实现说明)
7. [高质量模式接入（LaMa / ProPainter / YOLO / SAM）](#7-高质量模式接入)
8. [Windows 打包 exe](#8-windows-打包-exe)
9. [常见错误与解决方案](#9-常见错误与解决方案)
10. [性能优化建议](#10-性能优化建议)
11. [合规声明](#11-合规声明)

---

## 1. 需求澄清

原始需求里有几处存在多种合理解释，我先列出问题，再给出**本项目的默认选择**（都可以在界面里改）。

| # | 问题 | 备选方案 | 本项目默认 | 理由 |
|---|---|---|---|---|
| 1 | 时间范围外怎么处理？ | A. 只导出区间片段<br>B. 导出整片，区间外原样保留 | **B**（界面可勾选 A） | 用户通常只是"某段有水印"，整片导出才不会丢内容 |
| 2 | 音频如何处理？ | A. 分离→合并（多一次 IO）<br>B. 直接 FFmpeg 一次混流 | **A**，但视频流 `-c copy` 不重编码 | 需求里明确要求"分离音频"，且这样能按区间裁剪音轨 |
| 3 | 自动检测用什么？ | A. 传统 CV<br>B. YOLO（需自训练）<br>C. SAM | **A 为默认**，B/C 作为可插拔后端 | 通用 YOLO 检测不到水印；SAM 需 2.4GB 权重。传统法零依赖、开箱可用 |
| 4 | 选区是固定还是逐帧追踪？ | A. 全片复用同一 mask<br>B. 逐帧跟踪水印 | **A 为默认**，B 作为可勾选模式 | 固定位置水印是绝大多数情况；移动水印才需要跟踪（见 [7.5](#75-运动水印跟踪)）|
| 5 | 是否重编码整个视频？ | A. 是<br>B. 只重编码有变化的片段 | **A** | B 需要复杂的分段拼接，收益有限（见[性能优化](#10-性能优化建议)）|
| 6 | 预览要不要声音？ | 需要 / 不需要 | **不需要**（用 OpenCV 取帧） | 避免 QtMultimedia 依赖；且预览取帧路径与处理路径完全一致，框选坐标不会错位 |
| 7 | 输出容器？ | mp4 / mkv / mov | **mp4**（H.264 + AAC） | 兼容性最好；界面也可选 mov/mkv |

**需要你确认的事项**（如果与你的场景不符，告诉我我来改）：

1. **水印是否跨镜头变化？** 如果不同镜头的水印位置/样式不同，需要分镜头设置多组区域和多个时间区间（批量模式可以缓解：用「逐文件自动检测」）。
2. **是否需要"边预览边看跟踪轨迹"？** 当前是「测试跟踪」按钮跑一段给出可靠性报告 + 末帧位置，不是实时叠加轨迹动画。

---

## 2. 技术架构

```
┌──────────────────────────────────────────────────────────────────────┐
│                          PySide6 表现层 (app/ui)                      │
│                                                                      │
│   MainWindow ──┬── VideoCanvas      画面显示 + 鼠标框选/移动/缩放手柄   │
│                ├── PreviewController OpenCV 取帧、播放、跳转           │
│                ├── BatchPanel       批量队列面板                       │
│                └── ComplianceDialog  首次启动的合规确认                │
└───────────────┬──────────────────────────────────────────────────────┘
                │ Qt Signal/Slot（跨线程安全，worker 不碰 UI 对象）
┌───────────────▼──────────────────────────────────────────────────────┐
│                    后台线程层 (app/core/worker.py)                    │
│   ProcessWorker(QThread)     处理任务 + 进度/日志/取消                 │
│   DetectWorker(QThread)      自动检测                                 │
│   TrackTestWorker(QThread)   跟踪试跑与可靠性报告                      │
│   BatchWorker(QThread)       批量队列（内部可再并行 N 路）             │
└───────────────┬──────────────────────────────────────────────────────┘
                │ 纯 Python 调用（无 Qt 依赖，可独立脚本化）
┌───────────────▼──────────────────────────────────────────────────────┐
│                        核心处理层 (app/core)                          │
│                                                                      │
│   Pipeline ── 编排全流程，负责进度/取消/临时文件/异常清理                │
│   BatchRunner ── 队列调度：顺序/并行、跳过已存在、逐文件检测、失败隔离   │
│      │                                                               │
│      ├─► ffmpeg_tools   探测信息 / 编码器能力检测 / 分离音频 / 混流      │
│      ├─► mask           区域 → 二值 mask（扩张、羽化、包围盒）          │
│      │                   + DynamicMaskBuilder（跟踪模式逐帧增量更新）   │
│      ├─► tracker        运动水印跟踪（模板匹配 + 相位相关兜底）          │
│      ├─► inpainter      修复后端（策略模式）                            │
│      │     ├── OpenCVInpainter    cv2.inpaint（TELEA/NS）  逐帧        │
│      │     ├── LamaOnnxInpainter  LaMa + ONNX Runtime      逐帧        │
│      │     └── ProPainterBackend  外部仓库子进程           整段        │
│      ├─► temporal       Farneback 光流 warp + 遮罩内加权融合(抗闪烁)     │
│      └─► detector       自动检测水印区域                                │
│            ├── detect_static_overlay  时序最小梯度法（零依赖）           │
│            ├── YoloOnnxDetector      自训练 YOLO ONNX                  │
│            └── SamRefiner            SAM 像素级细化                    │
└───────────────┬──────────────────────────────────────────────────────┘
                │
┌───────────────▼──────────────────────────────────────────────────────┐
│                          外部依赖                                     │
│   FFmpeg / FFprobe   解码探测、H.264/NVENC 编码、音视频混流             │
│   ONNX Runtime       LaMa / YOLO 推理（自动 GPU→CPU 降级）             │
│   OpenCV             逐帧解码、inpaint、光流、模板匹配、相位相关、形态学  │
└──────────────────────────────────────────────────────────────────────┘
```

### 数据流（一次完整处理）

```
输入视频
   │
   ├─ ffprobe ──────────────► VideoInfo(分辨率/帧率/时长/音轨/旋转)
   │
   ├─ OpenCV 读第 1 帧 ─────► 确定真实画面尺寸（旋转元数据已应用）
   │
   ├─ 区域列表 + expand ────► uint8 二值 mask（全片复用）
   │
   └─ 逐帧循环 ─┬─ 区间内：inpaint(frame, mask) ─► 光流时序平滑 ─┐
                └─ 区间外：原样透传 ───────────────────────────┤
                                                              │
                        FFmpeg rawvideo 管道（bgr24）◄────────┘
                                 │
                                 ▼
                    临时视频 video_noaudio.mp4（yuv420p / CRF 可控）
                                 │
        源视频 ─► FFmpeg -vn ─► 音轨（区间裁剪，aac 可 copy）─┐
                                 │                          │
                                 └────────► FFmpeg 混流 ◄────┘
                                          -c:v copy（视频零二次损失）
                                                 │
                                                 ▼
                                          最终输出.mp4
```

**关键设计取舍**

- **不用 `cv2.VideoWriter`**：它只能输出 mp4v/MJPEG，又大又糊，且无法调用硬件编码。改用 rawvideo 管道喂给 FFmpeg，画质（CRF）、速度（NVENC）、兼容性全部可控。
- **mask 外像素严格不写**：`LamaOnnxInpainter` 用软遮罩融合、`OpenCVInpainter` 只处理 mask 内，保证非水印区域的画质损失只来自一次 H.264 重编码。
- **修复后端抽象成策略模式**：`kind="frame"` 的后端逐帧调用；`kind="clip"` 的后端（ProPainter）走"导出帧序列 → 外部推理 → 读回结果"的支路，主循环结构不变。

---

## 3. 项目目录结构

```
video-watermark-cleaner/
├── app/
│   ├── config.py                  # 路径解析（源码/冻结）、可写目录探测、输出命名
│   ├── main.py                    # 入口：GUI + CLI（视频 / 图片 / 批量）
│   ├── engines/                   # 修复引擎（策略模式，惰性导入）
│   │   ├── base.py                #   InpaintEngine 契约 / EngineConfig
│   │   ├── profiles.py            #   显存画像与参数阶梯（唯一真源）
│   │   ├── registry.py            #   名字 → 模块字符串的惰性工厂
│   │   ├── ort_session.py         #   ORT session（EP 降级 / 显存上限）
│   │   ├── opencv_engine.py       #   兜底：cv2.inpaint
│   │   ├── migan_onnx.py          #   MI-GAN（缺权重时降级）
│   │   ├── lama_onnx.py           #   LaMa ONNX
│   │   ├── propainter_engine.py   #   视频级（外部仓库子进程）
│   │   ├── diffueraser_engine.py  #   扩散范式对照（默认禁用）
│   │   └── decouple_couple_engine.py
│   ├── services/                  # 编排层
│   │   ├── hardware.py            #   显存三源预检 + 选型矩阵
│   │   ├── scheduler.py           #   子进程调度 / 背压 / OOM 两级降级
│   │   ├── config_loader.py       #   engines.yaml 覆盖
│   │   ├── image_io.py            #   图片读写（透明 / 灰度 / 原子写）
│   │   └── image_pipeline.py      #   图片去水印管线（分块 + 加权融合）
│   ├── workers/                   # 推理子进程
│   │   ├── protocol.py            #   消息协议 + sub-video 切分
│   │   ├── inference_worker.py    #   主循环 + 参数阶梯收缩
│   │   ├── ort_worker.py  torch_worker.py  cpu_worker.py
│   ├── core/                      # 视频处理核心（被引擎/管线复用）
│   │   ├── ffmpeg_tools.py        #   探测 / 编码器能力 / 音轨分离与混流
│   │   ├── mask.py                #   矩形/形状遮罩、动态遮罩、包围盒
│   │   ├── image_mask.py          #   单图遮罩（无时间维的替代判据）
│   │   ├── inpainter.py           #   信号层修复：OpenCV/LaMa/自适应/融合
│   │   ├── unblend.py             #   半透明水印反解（联合估计）
│   │   ├── temporal.py  tracker.py  detector.py
│   │   ├── pipeline.py  batch.py  worker.py
│   ├── ui/
│   │   ├── main_window.py  video_canvas.py  preview.py
│   │   ├── batch_panel.py  compliance.py
│   └── utils/logging_setup.py
├── configs/engines.yaml           # 引擎参数 / 降级链 / 实验开关（随包）
├── models/                        # 模型目录（默认内置一份，外部优先）
├── external/ProPainter/           # 可选：视频级后端外部仓库
├── bin/                           # ffmpeg.exe / ffprobe.exe（sidecar）
├── build.spec  build_exe.ps1      # PyInstaller：GUI + CLI 双 exe 共享 _internal
├── docs/ARCHITECTURE.md           # 架构设计：进程隔离 / 预算 / 降级 / 图片管线
├── tools/                         # make_test_video / compare_videos / verify_package
├── tests/                         # 6 个测试文件（无需 pytest）
├── run_gui.py  run_cli.py  run.ps1  run.cmd
├── requirements.txt  requirements-ai.txt
└── README.md
```

---

## 4. 依赖安装

### 4.1 安装 Python

推荐 **Python 3.11 或 3.12**（PySide6 / OpenCV / onnxruntime / PyInstaller 的 wheel 最齐全）。
Python 3.13/3.14 也能跑，但个别可选库可能还没有预编译包。

> 如果你是从 Microsoft Store 装的 Python，`python` 命令有时会指向一个失效的别名。
> 用 `py -0p` 查看本机所有解释器路径，或直接写全路径。

### 4.2 安装 FFmpeg（**必须**）

任选其一：

```powershell
# 方式 A：winget（推荐）
winget install --id Gyan.FFmpeg -e

# 方式 B：手动下载
# https://www.gyan.dev/ffmpeg/builds/  →  ffmpeg-release-full.7z
# 解压后把 bin 目录加入 PATH，或设置环境变量：
setx VWC_FFMPEG_DIR "D:\ffmpeg\bin"
```

验证：

```powershell
ffmpeg -version
ffprobe -version
```

程序查找 FFmpeg 的顺序：`VWC_FFMPEG_DIR` → exe 同级目录 / 随包 `_internal` → 项目 `bin\` → 系统 PATH → `imageio-ffmpeg` 兜底。

> 显式配置和**随包**的 ffmpeg 优先于 PATH：否则用户机器上一份旧版/精简版 ffmpeg 会盖掉包里自带的，
> 表现为"明明内置了 FFmpeg，还是报 nvenc 不可用"。

### 4.3 安装 Python 依赖

```powershell
cd video-watermark-cleaner

# 创建虚拟环境
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1

# 基础依赖（GUI + 快速修复）
python -m pip install -U pip
pip install -r requirements.txt
```

高质量 AI 修复（按显卡三选一）：

```powershell
# A. 只有 CPU
pip install onnxruntime

# B. NVIDIA 显卡（CUDA 版本必须与 onnxruntime 版本匹配：
#    本机实测 onnxruntime 1.31 → CUDA 13.x + cuDNN 9；版本错了会静默回落 CPU）
pip uninstall -y onnxruntime
pip install onnxruntime-gpu
# 缺运行库时可用 pip 装齐（不必装整套 CUDA Toolkit）：
# pip install nvidia-cudnn-cu13 nvidia-cublas-cu13 nvidia-cuda-runtime-cu13

# C. AMD / Intel 核显（Windows 通用）
pip install onnxruntime-directml
```

### 4.4 自检

```powershell
# 生成一段带水印的测试视频
python tools\make_test_video.py test_watermark.mp4 --seconds 6 --size 960x540 --fps 25

# 看看自动检测能不能找到水印
python -m app.main --cli test_watermark.mp4 --detect-only

# 完整跑一遍
python -m app.main --cli test_watermark.mp4 -o out.mp4 --rect 632,442,300,74

# 启动图形界面
python -m app.main

# 跑自动化测试套件（4 个文件，约 50 秒）
python tests\run_all.py
```

`python tests\run_all.py tracker` 可以只跑某一个（可选：`tracker` / `pipeline` / `batch` / `gui`）。

### 4.5 验证效果的两个小工具

```powershell
# 1) 生成测试素材（--moving 生成"水印会移动"的片子，用来试跟踪）
python tools\make_test_video.py demo.mp4 --seconds 6 --size 960x540 --moving

# 2) 多视频同帧对比 —— 肉眼看修复效果，还能出差异热力图
python tools\compare_videos.py in.mp4 out.mp4 --frame 60 --crop 600,340,360,140 --diff -o cmp.png
```

---

## 5. 快速开始

### 5.1 图形界面

```powershell
python -m app.main
# 或指定文件直接打开
python -m app.main "D:\videos\my_clip.mp4"
```

操作流程：

1. **导入**：把视频拖进窗口，或点「打开视频…」。
2. **框选**：在画面上按住左键拖动 = 新建区域；拖动区域内部 = 移动；拖动手柄 = 缩放；`Delete` 删除；方向键微调（`Shift` 加速）。
3. **（可选）自动检测**：点「开始检测」，会把候选区域**追加**到列表，请人工确认后再用。
4. **（可选）预览效果**：点「预览单帧修复效果」，只看当前帧，秒级反馈，用来快速试参数。
5. **（水印会移动时）勾选「跟踪运动水印」**，然后点「测试跟踪」先跑 150 帧看可靠性报告 —— 确认可用再正式处理，比跑完一整段才发现跟丢划算得多。
6. **设置时间范围**：不勾「只导出该区间」= 导出整片、区间外原样保留（推荐）。
7. **选编码器**：`auto` 会自动挑硬件编码器，失败回退 libx264。
8. **开始处理**：可随时取消，临时文件会自动清理。
9. **（多个视频）用底部「批量队列」**：添加文件/文件夹 → 用当前这套参数开始队列。

### 5.2 命令行模式

```powershell
# 自动检测 + 处理
python -m app.main --cli in.mp4 -o out.mp4 --detect

# 手动指定区域（可多个），只处理 10~60 秒
python -m app.main --cli in.mp4 -o out.mp4 --rect 20,20,240,90 --rect 800,600,200,60 --start 10 --end 60

# 只导出 10~60 秒这一段
python -m app.main --cli in.mp4 -o out.mp4 --rect 20,20,240,90 --start 10 --end 60 --only-range

# 运动水印跟踪：先试跑看可靠性，再正式处理
python -m app.main --cli in.mp4 --rect 28,221,300,74 --track --track-test
python -m app.main --cli in.mp4 -o out.mp4 --rect 28,221,300,74 --track

# 高质量 LaMa 修复 + 强制 CPU
python -m app.main --cli in.mp4 -o out.mp4 --rect 20,20,240,90 --mode lama --model models/lama_fp32.onnx --no-gpu

# 批量处理一个目录（同一套区域，2 路并行，递归子目录）
python -m app.main --cli --batch D:\clips -o D:\out --rect 20,20,240,90 --jobs 2 --recursive

# 批量 + 每个文件各自自动检测区域
python -m app.main --cli --batch clips.txt -o D:\out --detect

# 只检测不处理，并把可用参数打印出来
python -m app.main --cli in.mp4 --detect-only
```

完整参数：

```powershell
python -m app.main --cli --help
```

### 5.3 批量处理

同一机位/同一批素材（水印位置样式一致）时，用批量队列一次搞定。

**界面**：底部「⑧ 批量队列」→ 添加文件/文件夹 → 用当前这套参数点「开始队列」。

**命令行**：

```powershell
# 目录批量（默认不递归）
python -m app.main --cli --batch D:\clips -o D:\out --rect 20,20,240,90

# 列表文件（每行一个路径，# 开头为注释，相对路径按列表文件所在目录解析）
python -m app.main --cli --batch clips.txt -o D:\out --rect 20,20,240,90

# 2 路并行 + 递归子目录 + 不跳过已存在
python -m app.main --cli --batch D:\clips -o D:\out --rect 20,20,240,90 --jobs 2 --recursive --no-skip-existing

# 每个文件各自自动检测区域（水印位置略有差异时用）
python -m app.main --cli --batch D:\clips -o D:\out --detect
```

**设计要点**

| 特性 | 说明 |
|---|---|
| 参数模板 | 存一份公共参数，每项只覆盖输入/输出/区域，避免字段到处复制 |
| 失败隔离 | 默认 `continue_on_error`：单个文件失败只标记该项并继续，最后汇总。批量跑 50 个文件，第 3 个坏了不该让后面 47 个白等 |
| 跳过已存在 | 默认开启，中断后重跑不用从头再来 |
| 并行 | 每个 Pipeline 实例完全独立（各自的 VideoCapture、FFmpeg 子进程、临时目录），线程级并行安全。但 CPU/显存/磁盘带宽会竞争，**建议 2~4** |
| 逐文件检测 | 可选。会为每个文件单独跑一次水印检测，适合位置有差异的素材；同机位素材不用开，能省不少时间 |

输出命名：`<原名>_cleaned.mp4`；指定 `-o 目录` 时统一放到该目录。

### 5.4 作为 Python 库调用

```python
from app.core.pipeline import ProcessOptions, process_video

out = process_video(ProcessOptions(
    input_path="in.mp4",
    output_path="out.mp4",
    regions=[(20, 20, 240, 90)],      # x, y, w, h（视频原始像素坐标）
    inpaint_mode="opencv",            # opencv | lama | propainter
    inpaint_params={"method": "telea", "radius": 3},
    start_sec=10, end_sec=60,
    temporal_smooth=True, smooth_strength=0.45,
    keep_audio=True, encoder="auto", crf=18,
), log=print)
print(out)
```

### 5.5 图片去水印

单张图片没有时间轴，处理完直接写回原格式文件；遮罩、分块、编码都不共用视频那套参数。

```powershell
# 单张
python -m app.main --cli photo.jpg -o photo_cleaned.png --rect 100,820,480,90

# 整个目录（输出 <原名>_cleaned.<原后缀>）
python -m app.main --cli --batch D:\照片 -o D:\输出 --rect 100,820,480,90

# 强制形状遮罩 / 只用矩形 / 调整分块
python -m app.main --cli photo.jpg -o out.png --rect 100,820,480,90 --image-mask shape
python -m app.main --cli photo.jpg -o out.png --rect 100,820,480,90 --image-mask rect --tile-max 640
```

**界面**：`文件 → 打开图片…`（`Ctrl+Shift+O`），或直接把图片拖进窗口 → 画布上框选 → 「开始处理」。
图片模式下时间轴、跟踪、编码、音轨这些控件会自动置灰，不会给你"能点但其实无效"的假象。

支持 PNG / JPG / WebP / BMP / TIFF。透明通道会拆出来单独保留，灰度图不会被强行变三通道，
JPEG 默认质量 95（`--image-quality` 可改），PNG 无损。

| 参数 | 默认 | 什么时候改 |
|---|---|---|
| `--image-mask` | `auto` | 先跑形状检测，置信度 < 0.35 自动退回矩形，**不会硬用错遮罩**。水印压着画面里其它亮字时改用 `rect` 并画紧 |
| `--tile-max` | 480 | 单块最长边。ROI 很大时自动分块，每块原生分辨率推理；`<=0` 表示不分块（大 ROI 会发虚） |
| `--tile-overlap` | 56 | 块间重叠，用于加权融合消接缝 |

> **默认引擎和视频不同**：图片是离线任务，`--mode` 不指定时走 `auto`（按显存查决策矩阵，
> 本机实测预算 5.85~6.2GB → MI-GAN，缺权重自动回落 LaMa）；视频未指定时仍是 `opencv` 快速模式。
> 想强制快速/强制 AI：`--mode opencv` / `--mode lama`。

原理与视频模式的差异见 [6.7](#67-图片模式为什么不能照搬视频的遮罩与修复)。

### 5.6 界面语言（中文 / English）

菜单 **设置 → 语言 / Language** 可在 **中文** 与 **English** 之间即时切换，选择会记住（`QSettings`，
下次启动沿用）。

- 立即生效：菜单、分组标题、按钮、下拉框、表单标签、状态栏、画布提示、合规声明与「关于」都会切换；
- **不需要重启**，也不会改动你的参数或已框选的区域；
- 处理日志（引擎/算法输出）仍为中文——这部分来自核心层，未做翻译。

英文界面覆盖范围：主界面全部静态文案 + 合规弹窗 + 关于 + 批量面板；处理进度与日志保留中文。

---

## 6. 关键实现说明

### 6.1 坐标系：两套坐标千万别混

`app/ui/video_canvas.py`

```python
def _to_video_point(self, p: QPoint) -> QPoint:
    """控件坐标 → 视频原始像素坐标。
    界面显示是等比缩放并居中（letterbox）的，必须减去偏移再除以缩放比。"""
    vx = int(round((p.x() - self._disp.x()) / self._scale))
    vy = int(round((p.y() - self._disp.y()) / self._scale))
    return QPoint(vx, vy)
```

**只有视频坐标才会被写进 `ProcessOptions.regions`**。导出结果与预览所见完全一致。

### 6.2 遮罩生成：扩张是为了容错

`app/core/mask.py`

```python
def build_mask(shape, regions, *, expand=0, min_size=1):
    mask = np.zeros((h, w), dtype=np.uint8)
    for region in regions:
        x, y, rw, rh = clamp_region(region, w, h)
        mask[y:y + rh, x:x + rw] = 255
    if expand > 0:
        # 水印边缘常有半透明羽化/抗锯齿，不扩张就会留下一圈残影
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * expand + 1,) * 2)
        mask = cv2.dilate(mask, kernel, iterations=1)
    return mask
```

界面默认 `expand=6`。**如果导出后还能看到水印边缘的浅色轮廓，把它调到 10~16。**

### 6.3 FFmpeg 管道写入：为什么不用 cv2.VideoWriter

`app/core/pipeline.py`

```python
cmd = [
    ffmpeg, "-f", "rawvideo", "-pix_fmt", "bgr24",
    "-s", f"{self.width}x{self.height}", "-r", f"{self.fps:.6f}",
    "-i", "pipe:0", "-an",
    "-c:v", self.encoder, *quality_args,
    "-pix_fmt", "yuv420p", "-movflags", "+faststart",
    str(self.path),
]
```

- `yuv420p` 要求宽高为偶数，所以 `ensure_even()` 会把奇数尺寸裁掉 1 像素（比让 FFmpeg 报错好）。
- FFmpeg 的 `stderr` 重定向到**临时文件**而不是 `PIPE`：若用 `PIPE` 又不读，缓冲区写满会导致 FFmpeg 阻塞、整个流程死锁。

### 6.4 LaMa ONNX 后端的三个关键点

`app/core/inpainter.py`

```python
# ① 维度顺序：模型吃 NCHW，OpenCV 给的是 HWC
chw = np.transpose(rgb, (2, 0, 1))[None]          # [1,3,H,W]
m = (mask > 127).astype(np.float32)[None, None]   # [1,1,H,W]
img = (chw * (1.0 - m)).astype(np.float32)        # 把待修复区域挖空

# ② 只在遮罩包围盒 + 上下文内推理（速度提升 3~10 倍）
ctx = max(self.min_context, int(round(max(bw, bh) * self.context_ratio)))

# ③ 自适应固定输入尺寸（很多 LaMa 的 ONNX 导出是 512x512 固定输入）
shape = list(self.session.get_inputs()[0].shape)
if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
    self.fixed_size = (int(shape[3]), int(shape[2]))
```

融合时用软遮罩，保证遮罩外像素**逐位不变**：

```python
alpha = soft_mask(roi_mask, self.feather)[..., None]     # 羽化 α
blended = pred * alpha + region * (1.0 - alpha)          # 只在遮罩内生效
```

### 6.5 光流时序平滑：为什么是"上一帧 warp 过来"而不是"下一帧"

`app/core/temporal.py`

逐帧独立 inpaint，相邻帧的修复纹理会有细微差异，看起来就是水印区域在抖。
做法：算前一帧→当前帧的稠密光流，把**上一帧已修复的结果** warp 到当前帧，再在遮罩内加权融合：

```
out = (1 - a·w) · cur + (a·w) · warp(prev_result)
```

- `w` 是遮罩（遮罩外 = 0，像素严格不变）
- `a` = strength，0.3~0.5 比较自然；调到 0.9 会出现拖影

**性能坑**：多个分离区域时，ROI 并集可能接近整幅画面，Farneback 光流会吃掉 80% 的时间（实测慢 4 倍）。所以按 ROI 占比自动降采样：

```python
if roi_ratio > 0.5:   self._eff_scale = min(self.flow_scale, 0.35)
elif roi_ratio > 0.2: self._eff_scale = min(self.flow_scale, 0.5)
```

### 6.6 自动检测：时序最小梯度

`app/core/detector.py`

固定水印的轮廓**在每一帧都出现**；运动背景的边缘会随时间移走，某些帧该处没有边缘。

```
E(x,y) = min over t of |∇I_t(x,y)|
```

对半透明水印同样有效——透明度只削弱幅值，不改变"轮廓始终存在"这一事实。
比单纯的时间方差法稳健得多（方差法在半透明水印 + 运动背景下会完全失效）。

细节：梯度在 **BGR 三个通道分别求、再取最大**。只算灰度会漏掉"亮度接近但色相不同"的边界，而彩色半透明水印经常就是这种情况。

**已知局限**：完全静止的镜头里整个画面都是静态的，会误报。所以自动检测的结果一律视为**候选框**，请人工确认。

### 6.7 图片模式：为什么不能照搬视频的遮罩与修复

三处差异都不是"少写几行代码"，而是判据本身失效：

**① 遮罩失去时间维**

视频靠 `E(x,y) = min_t |∇I_t(x,y)|` 判定固定叠加物；单图没有 t。`app/core/image_mask.py` 改用
「多尺度中值背景差分 + 色度中性」：

```
rel = gray − median(gray, 15/51)     # 取 max：细笔画靠小核，粗笔画靠大核
sat = HSV 的 S 通道                   # 白/灰水印饱和度明显低于自然图像
```

**为什么是中值而不是高斯**：高斯会把粗笔画的中心一起模糊掉，`gray − blur` 只在笔画边缘有响应，
检出的是"空心轮廓"（实测只有 50% 笔画进遮罩）；中值在笔画内部仍返回背景色，**整条笔画都能检出**。

阈值取低分位，原则是**宁可多遮，不可漏遮**：漏遮 = 水印还在（功能失效），多遮只是多修一点背景。
同时返回 `confidence`，低于门限时**自动退回矩形**，而不是拿一份错遮罩硬修。

**② 可以分块，而且必须分块**

LaMa / MI-GAN 是固定 512 输入。2000×600 的水印 ROI 整块送去会被 letterbox 缩到 512，结果发虚。
图片没有帧率约束，于是按 480 分块、重叠 56，块内权重「中心 1.0、边缘 0.05」加权平均后融合。
每块内部都是**原生分辨率**——这是视频做不到的（接缝要跨帧一致，而且太慢）。

**③ 没有音频/帧率，但写盘更讲究**

直接读写图片文件；仍是「先写 `.stage` 再 `os.replace`」的原子写，JPEG 默认质量 95，PNG 无损，
透明通道单独拆出来、修完再合回去。

实测（`tests/test_image.py`）：笔画处误差 **79.7 → 14.7（降 82%）**，遮罩外像素逐位不变。
对抗性用例（水印压着画面自带的白字）会退回矩形 —— 单图原理上区分不了两者，这时请把框画紧。

---

## 7. 高质量模式接入

### 7.1 LaMa（单帧大遮罩修复，推荐首选）

| 项 | 说明 |
|---|---|
| 输入 | `image` `[1,3,H,W]` float32 RGB 0~1（挖空后）<br>`mask` `[1,1,H,W]` float32 0/1 |
| 输出 | `[1,3,H,W]` float32 RGB 0~1（修复后的完整图） |
| 放置 | `models/lama_fp32.onnx`（程序自动查找） |

获取方式（本仓库不附带权重）：

```bash
git clone https://github.com/advimman/lama
# 按官方 README 下载 big-lama 权重，再用 torch.onnx.export 导出，
# 导出时保持两个输入：image 与 mask
```

校验模型签名：

```python
import onnxruntime as ort
s = ort.InferenceSession("models/lama_fp32.onnx")
print([(i.name, i.shape) for i in s.get_inputs()])
print([(o.name, o.shape) for o in s.get_outputs()])
```

程序的兼容处理（无需手动配置）：

| 模型情况 | 程序行为 |
|---|---|
| 2 个输入 | 按 `image` + `mask` 喂入 |
| 1 个输入 | 拼成 4 通道 `RGB+mask` 喂入 |
| 固定 H/W | 把 ROI 缩放到该尺寸，输出再缩回原尺寸 |
| 动态 H/W | 补齐到 8 的倍数 |
| GPU provider 初始化失败 | 自动降级 CPU 重试，原因写入日志 |
| 找不到模型 | 明确报错并提示放置路径 |

**降级方案**：如果没有 ONNX 模型或 onnxruntime，直接用默认的 `opencv` 快速模式即可，
对纯色/渐变/简单纹理背景效果已经够用（见[实测对比](#实测结果)）。

> LaMa 官方权重为 CC BY-NC 4.0（非商业）。商业用途请自行寻找可商用替代模型
> （如 MI-GAN、ZITS、或自行训练的模型）。

### 7.2 ProPainter（视频级修复，效果最好但最重）

适合：水印区域大、背景复杂、要求时序一致性强。

```bash
# 1. 克隆官方仓库
cd video-watermark-cleaner
git clone https://github.com/sczhou/ProPainter external/ProPainter

# 2. 准备独立环境（官方要求 torch 2.x）
py -3.12 -m venv .venv-propainter
.\.venv-propainter\Scripts\Activate.ps1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r external\ProPainter\requirements.txt

# 3. 按官方 README 下载权重到 external/ProPainter/weights/
```

界面选择「视频级模式 · ProPainter」即可。程序的工作方式：

```
导出区间帧 → clip_frames/000123.png
复制 mask  → clip_masks/000123.png
                    │
                    ▼
  python external/ProPainter/inference_propainter.py \
      --video clip_frames --mask clip_masks --output clip_out --save_frames --fp16
                    │
                    ▼
        读回 clip_out/**/*.png，按序号替换回原帧
```

注意：

- ProPainter 需要**整段视频一起推理**，显存占用随时长线性增长。建议**按镜头分段**处理（用时间范围一次处理一小段）。
- 帧数多时会先落盘成 PNG，**准备足够的磁盘空间**（1080p PNG 约 2~3 MB/帧）。
- 若 ProPainter 未就绪，程序会明确提示缺失路径，不会静默失败。

### 7.3 YOLO 水印检测（可选）

通用 COCO 模型检测不到水印，**必须自己标注训练**：

```bash
pip install ultralytics
# 1) 用 labelImg / X-AnyLabeling 框出水印，导出 YOLO 格式
# 2) yolo detect train data=watermark.yaml model=yolov8n.pt epochs=100 imgsz=640
# 3) yolo export model=runs/detect/train/weights/best.pt format=onnx opset=12
# 4) 把 best.onnx 放到 models/，界面选「自动检测：YOLO ONNX」
```

代码同时兼容 YOLOv8 风格 `[1, 4+nc, N]` 与 YOLOv5 风格 `[1, N, 5+nc]` 的输出布局。

### 7.4 SAM / SAM2 遮罩细化（可选）

先用框选或 YOLO 得到大致区域，再用 SAM 抠像素级轮廓，适合形状不规则的水印。

```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
# 权重 sam_vit_h_4b8939.pth（约 2.4GB）放到 models/
```

接口见 `app/core/detector.py` 的 `SamRefiner.refine()`。

### 7.5 运动水印跟踪

水印位置会移动（缓慢漂移、随镜头平移、角标位移）时，勾选「跟踪运动水印」即可逐帧重新定位。

**为什么不用 OpenCV 的 TrackerCSRT / TrackerKCF？**

1. 那套 API 在 4.5.x 之后被挪到 `cv2.legacy`，不同发行版可用性不一致，pip 装的 opencv-python 上经常直接 `AttributeError`；
2. 通用跟踪器是给"任意目标"设计的（要处理形变、遮挡、纹理变化），而水印是**刚性、高对比、形状不变的图案**——这正是模板匹配的最佳场景。

**实现策略（两段式，兼顾快慢运动）**

```
① 相位相关     在上帧水印窗口内估计整体位移 → 作为搜索中心
               （窗口尺寸自适应：至少为水印短边的 1.5 倍，否则可测位移上限会小于水印本身）
② 模板匹配     ±6px 小半径精修 → 得到像素级位置 + 置信度
③ 失败回退     ② 不达标时改用速度外推 + 全半径再试一次
④ 丢失处理     连续找不到就锁定最后位置并计数，结束时报告丢失率
```

**一个踩过的坑**：最初只用「速度外推」预测搜索中心，结果在运动方向反转的那一帧预测冲过头 30+ px，搜索窗完全错过真值，反而接受了窗口边缘 0.55 分的伪匹配，误差一路累积到 170px。
现在改成**相位相关定位、模板匹配只做 ±6px 精修**，同一段素材的平均中心误差从 170px 降到 **0.45px**。

**参数怎么调**

| 参数 | 默认 | 什么时候改 |
|---|---|---|
| 搜索半径 | 16 px | 水印单帧位移超过它时会依赖相位相关兜底；位移特别大且背景简单时可加大 |
| 最低置信度 | 0.50 | 水印被频繁遮挡/半透明严重时降到 0.35；误匹配多时提到 0.65 |
| 全分辨率匹配 | 关（0.5x） | 需要亚像素精度且不在乎速度时打开（慢约 4 倍，精度 0.68px → 0.00px）|

**先测再跑**：界面上的「测试跟踪」按钮（或 CLI `--track-test`）会先跑 150 帧，输出报告：

```
[跟踪] 跟踪 149 帧 | 平均置信度 0.939 | 最低 0.746 | 丢失 0 区域·帧（0.0%）
       | 相位相关救回 149 次 | 最大单帧位移 18.7px
[跟踪] 结论：跟踪可用：平均置信度 0.94，丢失率 0.0%。
```

丢失率 > 25% 或平均置信度 < 0.55 时会明确给出"不可靠"的结论和调整建议。

**实测效果**（水印从 x=28 移动到 x=623 的第 37 帧，真值框内高频能量）：

| | 原片 | 固定位置模式 | 跟踪模式 |
|---|---|---|---|
| 高频能量 | 65.2 | 64.6（几乎没动，水印完整保留）| **3.5（仅为原片 5%）** |

**局限**：跟踪器只做平移（可选尺度）。水印若发生**旋转、透视变形、或长时间被完全遮挡**，需要引入 SAM2 视频分割之类的重方案。

### 7.6 展示进度：clip 型后端

`ProPainterBackend.kind == "clip"`，管线会自动走支路：

```python
if inpainter.kind == "clip":
    restored_frames = self._run_clip_backend(...)   # 导出帧 → 外部推理 → 建索引
...
if read_index in restored_frames:
    restored = cv2.imread(str(restored_frames[read_index]))   # 用外部结果
else:
    restored = inpainter.inpaint(frame, mask)                 # 回退到逐帧修复
```

外部后端返回帧数不足时，缺失部分自动回退为快速 inpaint，不会中断任务。

---

## 8. Windows 打包 exe

> 从打包、自检、压 zip 到上传 GitHub Release 的完整流程，见 **[docs/RELEASE.md](docs/RELEASE.md)**。

### 8.1 一键打包

```powershell
cd video-watermark-cleaner
powershell -ExecutionPolicy Bypass -File build_exe.ps1 -Clean
```

产物：`dist\视频去水印\视频去水印.exe`（目录模式，启动快）

### 8.2 常用组合

```powershell
# 单文件 exe（方便分发，首次启动要解包，慢 3~10 秒）
.\build_exe.ps1 -OneFile -Clean

# 自带 FFmpeg，用户免安装（体积 +80MB）
.\build_exe.ps1 -WithFfmpeg -Clean

# 自带 FFmpeg + 支持 LaMa 高质量模式（体积 +130MB）
.\build_exe.ps1 -OneFile -WithFfmpeg -WithOnnx -Clean
```

### 8.3 手动打包

```powershell
pip install pyinstaller
$env:WITH_FFMPEG="1"; $env:WITH_ONNX="1"; $env:WITH_CUDA="1"   # 按需，CUDA 会让体积 +1.2GB
$env:WITH_MODEL="0"                                            # 可选：不把 models/*.onnx 打进包（省 ~200MB）
pyinstaller build.spec --noconfirm --clean
```

> `build.spec` 会从 `app/engines/registry.py` **自动枚举** Engine 模块并加进 hiddenimports。
> 新增引擎不需要改 spec——注册表是唯一真源。

### 8.4 打包体积参考

各层体积是**实测量级**（同一台机器，目录模式的 `dist\视频去水印`）：

| 配置 | 体积 | 说明 |
|---|---|---|
| 基础（代码 + PySide6 + OpenCV + NumPy） | ~120 MB | 目标机自备 FFmpeg |
| + ONNX Runtime + 内置 LaMa | ~320 MB | 高质量模式可用（`lama_fp32.onnx` 198 MB）|
| + FFmpeg（full 静态版） | ~990 MB | 完全绿色免安装（lite 包不含 CUDA provider，仅 CPU） |
| + CUDA/cuDNN 运行库（完整版） | **2404 MB（实测）** | 打包版里 GPU 推理与 NVENC；不带则 LaMa 回落 CPU（约 1.7 s/帧） |

> **FFmpeg 体积提示**：官方 full 静态版单个 exe 约 210 MB，两个就 420 MB。
> 如果觉得太大，可以改用体积小得多的 **shared 构建**（exe 只有几百 KB，
> 外加约 60 MB 的 DLL），把 `ffmpeg.exe` + `ffprobe.exe` + 所有 `*.dll`
> 一起放进 `bin\` 即可——程序会从 exe 同级目录找到它们。

已排除 QtWebEngine / Qt3D / QtMultimedia / QtQuick / matplotlib / torch 等无用模块。

**默认产出两个 exe**

| 文件 | 用途 | 控制台 |
|---|---|---|
| `视频去水印.exe` | 图形界面 | 无（双击不弹黑框）|
| `视频去水印-命令行.exe` | 命令行 / 批量处理 | 有（能打印进度与日志）|

两者共享同一个 `_internal` 目录，额外体积只有几百 KB。
窗口化的 GUI exe 在命令行里跑是没有 stdout 的，所以 `--cli` 的输出必须靠
单独的 CLI exe，否则用户会以为程序没反应。

### 8.5 打包注意事项

1. **首次运行**会弹「使用须知与合规声明」，用户确认后才进主界面。
2. **杀毒软件误报**：PyInstaller 产物常被误报。解决：代码签名，或把 `dist` 目录加入白名单。
3. **onefile 模式启动慢**：每次运行都要解压到 `%TEMP%`。对体积敏感的场景建议用目录模式 + Inno Setup 做安装包。
4. **模型文件**：`models/*.onnx` 默认打进包（内置一份默认模型，开箱可用高质量模式）；运行时 **exe 同级的 `models\` 优先**，所以换模型不用重新打包。不想内置就设 `WITH_MODEL=0`。
5. **控制台版本**：调试打包问题时，把 `build.spec` 里两处 `console=False` 改成 `True`，就能看到崩溃堆栈。
6. **打包后自检**：`python tools\verify_package.py "dist\视频去水印"` 检查 ffmpeg sidecar、ORT provider DLL、`configs/engines.yaml`，并**真的启动一次打包版 CLI**——惰性 import 的 Engine 模块只有冻结后才会暴露缺失，源码运行永远测不出来。
7. **配置随包**：`configs/engines.yaml` 会打进 `_internal\configs\`；用户想改参数做实验，优先在 exe 同级建 `configs\` 覆盖（查找顺序同模型）。

---

## 9. 常见错误与解决方案

| # | 现象 | 原因 | 解决 |
|---|---|---|---|
| 1 | `FFmpegNotFound: 未找到 ffmpeg` | 未安装或不在 PATH | `winget install Gyan.FFmpeg`，或设 `VWC_FFMPEG_DIR`，或把 `ffmpeg.exe`/`ffprobe.exe` 放到 `bin\` |
| 2 | `ModuleNotFoundError: cv2` | 依赖没装 / 装错解释器 | `pip install -r requirements.txt`；确认 `python -c "import sys;print(sys.executable)"` 是你激活的那个环境 |
| 3 | `ImportError: DLL load failed while importing QtCore` | PySide6 与 Python 版本不匹配，或缺 VC++ 运行库 | 换 Python 3.11/3.12；安装 [VC++ 2015-2022 Redistributable](https://aka.ms/vs/17/release/vc_redist.x64.exe) |
| 4 | 界面能开但预览是黑屏 | 视频用了特殊编码（HEVC 10bit / AV1），OpenCV 解不了 | 先转码：`ffmpeg -i in.mkv -c:v libx264 -crf 18 -c:a copy fixed.mp4` |
| 5 | 导出后水印边缘还有一圈浅影 | mask 没盖住水印的半透明羽化边 | 把「遮罩扩张」调到 10~16，重跑 |
| 6 | 画面有轻微闪烁/抖动 | 逐帧修复结果不一致 | 开启光流时序平滑，强度 0.4~0.6 |
| 7 | 修复结果出现"拖影" | 平滑强度过高 | 强度降到 0.2~0.3，或关掉时序平滑 |
| 8 | `FFmpeg 编码失败（exit=1）` + `height not divisible by 2` | 视频宽高是奇数 | 程序已自动裁成偶数；若仍报错，先转码成偶数尺寸 |
| 9 | 输出没有声音 | 源无音轨 / 音频编码不兼容 | 程序会自动降级为 AAC 重编码；仍失败会在日志给出 FFmpeg 原文 |
| 10 | 音画不同步 | 源是 VFR（可变帧率） | 先转成 CFR：`ffmpeg -i in.mp4 -vsync cfr -r 30 -c:v libx264 -c:a copy cfr.mp4` |
| 11 | `onnxruntime ... CUDAExecutionProvider 初始化失败` | CUDA/cuDNN 版本不匹配（ORT 1.31 实测要 CUDA 13.x + cuDNN 9） | 程序已自动降级 CPU；要 GPU 就按 onnxruntime 官方版本矩阵配对，别混装版本 |
| 12 | `未指定 LaMa 模型` | `models/` 下没有 onnx | 见 [7.1](#71-lama单帧大遮罩修复推荐首选)，或改用 `opencv` 模式 |
| 13 | ProPainter `未找到推理脚本` | 没克隆仓库 | `git clone https://github.com/sczhou/ProPainter external/ProPainter` |
| 14 | 处理到一半卡住不动（网络盘/外接盘） | IO 太慢 | 把源视频和输出都放到本地 SSD |
| 15 | 取消后残留 `.vwc_tmp_*` 目录 | 进程被强杀（任务管理器结束） | 手动删掉即可；正常取消会自动清理 |
| 16 | 打包后的 exe 启动闪退 | 缺少 Qt 插件或依赖 | 用 `console=True` 重新打包看堆栈；确认 `dist` 整个目录一起分发 |
| 17 | 自动检测框出一大堆误报 | 镜头完全静止，整个画面都"静态" | 该场景请手动框选；或缩小检测时间范围到有运动的片段 |
| 18 | 处理速度只有几 fps | CPU 瓶颈 / 遮罩太大 / 光流 ROI 太大 | 见[性能优化](#10-性能优化建议) |
| 19 | 执行 `run.ps1` 出现莫名解析错误或中文乱码 | Windows PowerShell 5.1 会把**无 BOM** 的 UTF-8 脚本按系统 ANSI（简体中文 = GBK）解码 | 用 VS Code 以「UTF-8 with BOM」重新保存该文件；或改用 `pwsh`（PowerShell 7）执行 |
| 20 | `run.cmd` 后续命令报"不是内部或外部命令" | 在 .cmd 里执行了 `chcp`。cmd.exe 会按**新代码页重新读取文件字节**，导致后续所有行解析错位（经典 cmd 陷阱） | 不要在 .cmd 内部 `chcp`；需要 UTF-8 控制台请在外层先设置好 |
| 21 | `python -m app.main --help` 直接弹出了图形界面 | 旧版本只在小写 `--cli` 时才进 CLI 模式 | 已修复：`--cli` / `-cli` / `/cli` 大小写不敏感，`--help` 也走 CLI |
| 22 | `run.cmd -Cli ...` 卡住不动 | `-Cli` 被原样转发给 Python，旧版只认 `--cli`，于是掉进 GUI 分支 | 同上，已修复 |
| 23 | 勾了跟踪但水印还是有残留 | 跟踪丢失率高（水印移动太快/太小/半透明严重）| 先点「测试跟踪」看报告；提高「搜索半径」，或把框选范围扩大到包含水印周围一圈稳定背景 |
| 24 | 跟踪时画面出现一块块错位修复 | 跟踪器锁到了错误的相似图案上 | 提高「最低置信度」到 0.6~0.7；框选时尽量只框水印本身，不要把大片背景框进去 |
| 25 | 批量跑到一半某个文件失败 | 该文件损坏 / 编码不支持 / 磁盘满 | 默认不中断整批，失败的会在结尾汇总；修好后重跑同一条命令，已完成的会被自动跳过 |
| 26 | 批量并行时反而变慢 | `--jobs` 过大，CPU/磁盘/显存互相抢 | 降到 2；CPU 编码时并行收益本来就有限，用硬件编码更划算 |
| 27 | 批量模式下每个文件水印位置不同 | 固定区域套不上 | 加 `--detect`（或界面勾「逐文件自动检测区域」）|
| 28 | `FileNotFoundError: No usable temporary directory found` | 系统临时目录不可用（被清理策略删掉/权限异常），而早期版本把它写成了无条件求值 | 已修复：现在按「输出目录 → 系统临时目录 → 用户数据目录」逐个尝试，任一可用即可。若已遇到，更新到最新版本即可 |
| 29 | 提示「无法覆盖已存在的输出文件」 | 同名文件只读或被播放器/资源管理器预览占用 | 关掉占用它的程序，或改输出文件名。程序会**提前**报错，不会白跑一遍 |
| 30 | 提示「输出文件没有生成」 | 目标目录只读/磁盘满/被杀软拦截 | 换一个可写的输出位置。程序绝不会"报成功但没文件" |
| 31 | 图片修完还有水印轮廓 | 形状遮罩置信度不足退回矩形后仍盖不住半透明边 | 加 `--image-mask rect` 并把框向外多画 3~6 px；或调低 `--image-min-confidence` 让形状检测更激进 |
| 32 | 图片里画面**自带**的文字也被修掉了 | 单图区分不了"水印"和"同一区域的文字"，两者都被当作前景 | 原理性限制：把框画紧；或 `--image-mask rect` 只框水印本身 |
| 33 | 4K 大图处理很慢 | 分块数随 ROI 面积增长，每块一次固定 512 推理 | 调大 `--tile-max` 减少块数（代价是每块被缩得更多）；或把框画小 |
| 34 | 打包版报 `No module named 'app.engines.xxx'`，源码运行正常 | `importlib.import_module(字符串)` 对 PyInstaller 静态分析不可见 | 已修复：`build.spec` 从注册表**自动枚举** hiddenimports；`tools/verify_package.py` 会真的启动一次打包版 CLI |

### 9.1 Windows 安全提示（SmartScreen / 杀毒软件）

本项目的 exe **没有数字签名**，从网络下载后首次运行时 Windows 可能拦截。三种常见提示与处理：

| 提示 | 含义 | 处理 |
|---|---|---|
| 「Windows 已保护你的电脑」 | SmartScreen：未签名 + 无下载信誉 | 点「**更多信息**」→「**仍要运行**」 |
| 杀毒软件"发现威胁/已隔离" | PyInstaller 常见启发式误报 | 在「保护历史记录」里**还原**并加信任；必要时提交误报 |
| 双击没反应 / 被策略阻止 | 文件带"来自 Internet"标记，或被组策略拦 | 先解除锁定（见下） |

**运行前建议先解除下载锁定：**

```powershell
# zip 与解压后的目录都要做（标记会被解压继承）
Unblock-File .\视频去水印_v1.1.0_win64.zip
Get-ChildItem .\视频去水印 -Recurse -File | Unblock-File

# 校验文件完整性：对比 Release 页面公布的 SHA256
Get-FileHash .\视频去水印_v1.1.0_win64.zip -Algorithm SHA256
```

仓库里还有一键脚本：`tools\unblock_download.ps1`（解除锁定 + 校验哈希 + 打印下一步）。

如果仍被拦：设置 → 隐私和安全性 → **Windows 安全中心** → 应用和浏览器控制 → 基于声誉的保护 →
临时关闭「检查应用和文件」（仅本机临时使用，用完恢复）。
**根治办法**只有代码签名：EV 证书可立即消除提示，OV 证书需累积信誉；详见 [docs/RELEASE.md](docs/RELEASE.md)。

### 9.2 Windows Security Notice (English)

The executables are **not code-signed**. When you run a downloaded build, Windows may block it:

| Prompt | Meaning | What to do |
|---|---|---|
| **"Windows protected your PC"** | SmartScreen: unsigned build with no download reputation | Click **More info** → **Run anyway** |
| Antivirus "threat found / quarantined" | Common PyInstaller heuristic false positive | Restore it in *Protection history*; report a false positive if needed |
| Nothing happens on double-click | File carries the *Mark of the Web*, or blocked by policy | Unblock it first (below) |

**Unblock before running:**

```powershell
# Do this for the zip AND for the extracted folder (the mark is inherited)
Unblock-File .\视频去水印_v1.1.0_win64.zip
Get-ChildItem .\视频去水印 -Recurse -File | Unblock-File

# Verify integrity: compare with the SHA256 published on the Release page
Get-FileHash .\视频去水印_v1.1.0_win64.zip -Algorithm SHA256
```

Still blocked? Windows Security → App & browser control → Reputation-based protection →
temporarily turn off *Check apps and files* (local and temporary only; turn it back on afterwards).
**The only permanent fix is code signing**: an EV certificate removes the warning immediately;
an OV certificate builds reputation over time. See [docs/RELEASE.md](docs/RELEASE.md).

---

## 10. 性能优化建议

### 10.1 先定位瓶颈

程序日志里已经分了阶段，先看是解码、修复、光流还是编码慢：

```
[编码] 共写入 150 帧（区间内），耗时 5.0s     ← 含解码+修复+光流+编码
```

把「时序平滑」关掉再跑一次，两者之差就是光流开销。再换 `--crf 30` 试，差值是编码开销。

### 10.2 各环节优化手段

| 环节 | 手段 | 预期收益 |
|---|---|---|
| **编码** | 用 `h264_nvenc`（NVIDIA）/ `h264_qsv`（Intel）/ `h264_amf`（AMD） | 3~10× （`auto` 已自动选用） |
| **编码** | preset 调 `veryfast`，CRF 18→22 | 2~3× ，画质损失可接受 |
| **修复** | 缩小遮罩（只框水印本身，别框一大片） | 开销 ∝ 遮罩像素数 |
| **修复** | LaMa 的 `context_ratio` 从 0.6 降到 0.3 | 1.5~3× |
| **修复** | onnxruntime-gpu + TensorRT EP | 10~30× |
| **修复** | LaMa 换 fp16 模型 | 1.5~2× |
| **光流** | 关掉时序平滑（画面本身不闪就不需要） | 1.3~4× |
| **光流** | 降低 `smooth_strength` 不影响速度；降低 ROI 占比才有效 | — |
| **解码** | 用 FFmpeg 硬件解码 + 直接管道（当前架构的下一步优化） | 2~5×（4K 明显）|
| **整体** | 只处理有水印的区间（`--only-range` 或缩短时间范围） | 线性 |
| **整体** | 多进程分片并行（见下） | 接近核数倍 |

### 10.3 多进程分片（4K 长视频推荐）

按时间切成 N 段，每段一个进程，最后用 FFmpeg concat 拼接：

```powershell
# 1) 起 4 个进程分别处理 0-60s / 60-120s / 120-180s / 180-240s
$seg = 60
0..3 | ForEach-Object {
    $s = $_ * $seg; $e = $s + $seg
    Start-Process python -ArgumentList @(
        "-m","app.main","--cli","in.mp4","-o","part_$_.mp4",
        "--rect","20,20,240,90","--start",$s,"--end",$e,"--only-range"
    )
}
Wait-Process

# 2) 拼接
"file 'part_0.mp4'`nfile 'part_1.mp4'`nfile 'part_2.mp4'`nfile 'part_3.mp4'" | Out-File list.txt -Encoding ascii
ffmpeg -f concat -safe 0 -i list.txt -c copy out.mp4
```

注意：**每个分片首尾会因关键帧对齐产生 1~2 帧误差**；分段点尽量选在镜头切换处。

### 10.4 GPU 加速清单

| 组件 | 安装 | 说明 |
|---|---|---|
| 推理 | `pip install onnxruntime-gpu` | CUDA 版本要匹配 onnxruntime 版本（本机 1.31 → CUDA 13.x + cuDNN 9）；不匹配会静默回落 CPU |
| 推理（通用） | `pip install onnxruntime-directml` | AMD/Intel 也能用，性能介于 CPU 和 CUDA 之间 |
| 推理（极致） | 加 `TensorrtExecutionProvider` | 首次运行要编译 engine（慢），之后最快 |
| 编码 | `h264_nvenc` / `hevc_nvenc` | 界面「编码器」选 auto 即可，程序自动探测 |
| 解码 | 当前未启用 | 进阶：`cv2.cudacodec` 或 FFmpeg `-hwaccel cuda` 管道 |
| OpenCV | 需自行编译 `opencv-contrib-python` 的 CUDA 版 | **pip 官方 wheel 不含 CUDA**，所以 `cv2.inpaint` 只能走 CPU |

GPU 能力在启动时就会写进日志面板：

```
ONNX Runtime : CUDAExecutionProvider, CPUExecutionProvider
CUDA(ORT)    : 可用
OpenCV CUDA  : 不可用（pip wheel 默认无 CUDA）
硬件编码器   : h264_nvenc, hevc_nvenc
```

**没有 GPU 也完全能用**：程序每一层都有降级路径（provider → CPU、硬件编码 → libx264、LaMa → OpenCV inpaint）。

### 10.5 批处理技巧

- **同位置水印的多个视频**：直接用 `--batch 目录 --rect ...`，见 [5.3](#53-批量处理)。
- **位置略有差异**：加 `--detect` 逐文件检测；但每个文件多跑一次检测，批量大时明显变慢。
- **并行度**：`--jobs 2~4`。再多会因为 CPU/显存/磁盘带宽竞争而收益递减；用 NVENC 编码时并行收益更明显（编码不抢 CPU）。
- **中断重跑**：默认跳过已存在的输出，中断后直接重跑同一条命令即可续上。
- **参数调优**：先用 `--start 0 --end 5 --only-range --crf 30` 在**一个文件**上快速试跑，满意了再去掉这些参数跑整批。

---

## 实测结果

所有结论都来自本机实测（Python 3.12 / OpenCV 5.0 / FFmpeg 9.0 / NVIDIA NVENC），
测试代码在 `tests/`，可自行复现：**`python tests/run_all.py`**。

**自动化测试（6 个文件，全部通过）**

| 测试文件 | 覆盖内容 | 耗时 |
|---|---|---|
| `tests/test_architecture.py` | 惰性导入、决策矩阵、sub-video 切分、消息协议、调度器 OOM 降级/取消穿透、配置覆盖 | 1.0s |
| `tests/test_image.py` | 图片形状遮罩与退回、分块规划、IO 保真（透明/灰度/JPEG 质量/原子写）、端到端、大图分块 | 3.1s |
| `tests/test_tracker.py` | 相位相关方向、慢速/快速跟踪精度、纯色拒绝、多区域、动态遮罩一致性 | 8.2s |
| `tests/test_pipeline.py` | 修复效果、音频保留、时间区间两种语义、跟踪 vs 固定对照、无音轨、错误分支 | 44.0s |
| `tests/test_batch.py` | 目录/列表扫描、顺序、跳过已存在、并行、逐文件检测、取消、坏文件隔离 | 59.1s |
| `tests/test_gui.py` | 界面 44 项：构造/导入/播放/框选/预览/检测/模式切换/跟踪/处理/批量/图片模式/拖放 | 15.0s |

**跟踪精度**（合成真值轨迹，中心误差）

| 场景 | 平均误差 | 最大误差 | 丢失率 | 平均置信度 |
|---|---|---|---|---|
| 缓慢漂移（~3px/帧） | 0.57 px | 1.00 px | 0.0% | 0.945 |
| 快速往返（~16px/帧，超过搜索半径） | 0.45 px | 1.00 px | 0.0% | 0.934 |
| 多区域同时跟踪 | 0.00 px | — | 0.0% | 0.980 |
| 早期版本（只用速度外推） | **170.97 px** | 421 px | 74% | 0.311 |

**运动水印修复效果**（真值框内高频能量，越低越干净）

| | 原片 | 固定位置模式 | 跟踪模式 |
|---|---|---|---|
| 第 37 帧（水印已移到 x=623） | 65.2 | 64.6 | **3.5** |

**图片去水印**（合成水印测笔画处误差）

| 用例 | 采用的遮罩 | 笔画误差 |
|---|---|---|
| 水印落在干净区域 | 形状（自动） | 79.7 → **14.7（降 82%）** |
| 水印压着画面自带亮字（对抗性）| 自动退回矩形 | 73.3 → 42.0（降 43%） |

第二行是**原理性上限**：单图无法区分"水印"与"同一区域里画面自带的文字"，两者会被一起修掉。
这时正确行为是让用户把框画紧，而不是假装能分开。

**其他**

| 测试 | 结果 |
|---|---|
| 静态水印修复 | 高频能量 60.9 → 2.5 |
| 遮罩外像素 | 平均绝对差 1.81/255（仅一次 H.264 重编码损失） |
| 图片：遮罩外像素 | 逐位不变 |
| 图片：1600×1000 大 ROI | 自动切成 6 块，输出尺寸与通道数不变 |
| 时间区间（只导出 1~2s） | 输出 1.04s，音频正确裁剪 |
| 时间区间（整片导出） | 时长 3.00s 不变；区间内已修复(3.0)、区间外保留水印(61.2) |
| 批量：4 文件含 1 个损坏 | 3 成功 / 1 失败，坏文件未中断整批 |
| 批量：3 文件 2 路并行 | 2.4s 完成 |
| 处理速度（960×540，含跟踪+平滑） | 48 fps（NVENC） |

**开发中修掉的关键缺陷**（都由测试发现，不是"理论上可能"）

| # | 缺陷 | 影响 |
|---|---|---|
| 1 | 相位相关符号取反 | 快速移动时跟踪完全失效（0.45px → 171px）|
| 2 | 只用速度外推定搜索中心 | 运动反向那帧预测冲过头，接受伪匹配并累积误差 |
| 3 | LaMa 输入 NCHW/NHWC 广播错误 | 高质量模式必然崩溃 |
| 4 | 非「只导出区间」时循环从 f0 开始 | **丢掉区间之前的全部画面**（容器时长被音频撑着，极难发现）|
| 5 | 非「只导出区间」时在 f1 处 break | 输出被悄悄截断到区间末尾 |
| 6 | `-Cli` 大小写 | `run.cmd -Cli` 静默启动 GUI 并挂死 |
| 7 | 动态遮罩与 build_mask 形状不一致 | 跟踪模式与固定模式遮罩不同形状 |
| 8 | PowerShell 脚本缺 UTF-8 BOM | PS 5.1 按 GBK 解码中文注释，脚本解析错乱 |
| 9 | `.cmd` 里用 `chcp` | cmd.exe 按新代码页重读文件字节，后续所有行解析错位 |
| 10 | 批量结果里用了 `✓`/`✗` | 中文 Windows 控制台是 GBK，这两个字符不在 GBK 里 → `UnicodeEncodeError` → **打包后表现为 "PYI-ERROR: Failed to execute script"**，打包前的测试因为设了 `PYTHONUTF8=1` 完全没暴露 |
| 11 | `tempfile.gettempdir()` 被无条件求值 | 系统临时目录一旦不可用，**和输出位置毫不相干**的报错就冒出来了（用户实际遇到：`No usable temporary directory found`）|
| 12 | 输出目录只读时**静默假成功** | FFmpeg 没写出文件，程序照样打印「完成」并返回退出码 0。比直接报错糟糕得多 |
| 13 | 输出校验只看"文件是否存在" | 只读的旧文件仍在且非空 → 检查被骗过去。改为**开始前先删除旧输出**，既防假成功又能提前发现不可写 |
| 14 | 显式选 ProPainter 的 `EnginePlan.chain` 漏掉了自身 | scheduler 用 `chain[0]` 启动子进程 → **计划写 propainter、实际跑 migan**，日志里看不出来。已改为 `(engine,) + fallback_chain`，并在 scheduler 构造时校验（不一致直接抛错）|
| 15 | TensorRT 出现在 provider 名单里但库没装 | `get_available_providers()` 对 GPU 版 ORT **总是**列出 TRT；每次启动先初始化失败一次、打一条 EP Error，再回落 CUDA。已改为检测 `nvinfer*.dll` 是否真能加载 |
| 16 | 打包版没带 `configs/engines.yaml` | YAML 里的实验参数**只对源码运行生效**，打包版永远走代码默认值。已加入 `build.spec` 的 datas，并支持 exe 同级 `configs/` 覆盖 |
| 17 | FFmpeg 查找把 PATH 排在随包之前 | 用户机器上一份旧版/精简版 ffmpeg 会盖掉包里自带的，`VWC_FFMPEG_DIR` 也失效。已改为「显式配置 → 随包 → 项目 bin → PATH」 |

---

## 11. 合规声明

**本工具的定位：帮助你修复自己拥有权利的视频素材。**

### ✅ 允许的用途

- 去除**自己拍摄/制作**视频时添加的 LOGO、时间戳、测试水印；
- 清理**已购买并获授权修改**的素材上的标识；
- 修复监控、行车记录仪等**自有设备**录制的画面上的叠加文字；
- 教学演示、算法研究、技术验证。

### ❌ 禁止的用途

- 去除**他人作品**的版权水印、作者署名、来源标识；
- 规避视频平台的内容识别、版权保护、审核机制；
- 将处理后的内容冒充原创、二次售卖或传播；
- 任何违反当地法律法规或平台服务条款的行为。

### 技术中立性说明

本工具实现的是**通用的图像区域修复算法**（inpainting），这类算法在图像处理领域有大量正当用途
（老照片修复、划痕去除、物体移除、医学影像处理等）。工具本身不针对任何特定平台或特定水印做适配，
不包含任何在线下载、破解、抓取或平台规避功能。

### 隐私

- **完全本地运行**，不上传任何视频数据；
- 不收集任何个人信息；
- 唯一写入的用户目录是 `%LOCALAPPDATA%\VideoWatermarkCleaner\`（日志文件），可随时删除。

### 责任

使用者需自行确保对处理素材拥有合法权利，并自行承担因不当使用产生的一切法律责任。
作者不对任何滥用行为负责。

---

## 许可

本项目代码可自由用于合法用途。第三方模型（LaMa / ProPainter / SAM / YOLO）的许可证各不相同，
**请各自遵守**——特别是 LaMa 官方权重为 CC BY-NC 4.0（非商业）。

---

## 反馈与联系

- **邮箱**：2481934861@qq.com
- 也可以在仓库的 **Issues** 里提问 / 报 bug / 提需求
- 反馈时建议附上：版本号（界面标题栏或 `--help` 第一行）、Windows 版本、素材的编码/分辨率/帧率、
  以及日志面板里的**报错原文**。请勿上传他人版权素材
- 商务 / 授权相关的问题请直接发邮件，不要贴在公开 Issue 里

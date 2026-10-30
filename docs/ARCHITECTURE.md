# 视频去水印软件 · 架构设计（学术研究用途）

> 目标平台：Windows 10/11 · 目标硬件下限：RTX 5060 Laptop **8GB**（实测可用预算 5.85GB）
> 用途限定：仅处理用户拥有版权/已获授权的视频，以及合成数据。
> 本文所有显存数字均为**实测**，非标称值，非厂商文档值。

---

## 0. 先看结论：这份架构为什么长这样

三条来自现场的经验，直接决定了结构，而不是"最佳实践"式的设计：

| 现象（实测） | 结构上的后果 |
|---|---|
| GUI 进程里同时存在 PySide6 与 PyTorch，偶发**无异常栈**的界面假死；批量越多概率越高 | 推理必须**子进程隔离**，且 ORT 与 torch **不能同进程**（§1、§3） |
| 8GB 标称卡按标称值选型 → ProPainter 到 60 秒后 OOM | 预算必须 **三源取最小 × 0.85**，禁止看标称容量（§2） |
| 720p ProPainter 需 19GB；一次 OOM 就整任务失败 | **两级降级**：先收缩参数，再换 Engine（§2.3） |

---

## 0.1 落地状态：文档画的不等于全部在跑（先看这张表）

| 路径 | 实际执行栈 | 状态 |
|---|---|---|
| **视频**去水印（主场景） | `core/pipeline.py` → `core/inpainter.py`（**主进程内**） | 在跑。反解、低频融合、自适应难度、时序平滑都在这一层 |
| **图片**去水印 | `services/image_pipeline.py` → `services/scheduler.py` → `engines/*`（spawn 子进程） | 在跑。分块被当作"帧"，一次 `process()` 处理所有块，只启一次子进程 |
| 视频走 Engine 子进程 | `FrameBatch` → `workers/inference_worker.py` | **未迁移**。engines 目前只实现"纯修复"，core 的信号层特性还没搬过去 |
| 硬件预检 / 选型矩阵 | 图片路径：`services/hardware.py`；GUI 启动日志：`core/inpainter.gpu_report()` | 两处实现并存：选型用前者，能力报告仍来自 core（待合并） |
| Engine 注册表 / 惰性导入 | `engines/registry.py` + `build.spec` 自动枚举 | 已落地，有测试守护（GUI 进程零 torch/ort） |

**所以：** §1 的进程边界、OOM 阶梯、`FrameBatch` 协议是**已实现且被图片路径验证过**的架构；
但视频主路径仍在主进程里逐帧推理。迁移的前提是把 `unblend / match_surroundings / 时序平滑`
做成 Engine 的后处理接口，而不是重写一遍——否则会丢掉已经调好的修复质量。

> 把这条偏差明写在最前面，是因为文档比代码好读：读者会默认"图里画的都跑起来了"。
> 评审、复现实验、以及后续接手的人，请以本表为准。

---

## 1. 架构总览

### 1.1 进程边界

```
┌──────────────────────────────────────────────────────────────────────────┐
│  主进程（GUI 进程）                                                       │
│  职责：PySide6 界面 · 文件探测 · 任务编排 · 进度展示 · 结构化日志          │
│  铁律：**永不 import torch / onnxruntime**                               │
│                                                                          │
│  ┌─────────────┐   ┌──────────────────┐   ┌───────────────────────────┐  │
│  │  View       │──▶│  ViewModel       │──▶│  Service                  │  │
│  │  窗口/画布  │◀──│  Qt 信号/槽      │◀──│  硬件预检 · 选型 · 调度    │  │
│  └─────────────┘   └──────────────────┘   └───────────┬───────────────┘  │
│                                                       │                  │
│                             ┌─────────────────────────┼──────────────┐   │
│                             ▼                         ▼              ▼   │
│                     ┌──────────────┐        ┌──────────────┐  ┌────────┐ │
│                     │ 解码线程      │        │ 编码线程      │  │ FFmpeg │ │
│                     │ cv2/管道      │        │ 写 stdout     │  │ 子进程 │ │
│                     └──────┬───────┘        └──────▲───────┘  │ 音频   │ │
└────────────────────────────┼───────────────────────┼──────────┴────────┘ │
                             │ job_q (bounded)       │ evt_q (bounded)    │
        ═════════════════════╪═════════ 进程边界 ══════╪═══════════════════
                             ▼                       │                    │
┌────────────────────────────────────────────────────┴───────────────────┐
│  推理子进程（spawn，**运行时固定**）                                     │
│                                                                        │
│   ort_worker  ── 只 import onnxruntime ──┐                             │
│   torch_worker ─ 只 import torch        ─┼─▶ Engine（策略，可插拔）      │
│   cpu_worker  ── 只 import cv2          ─┘        │                     │
│                                                   ▼                     │
│                                          ┌──────────────────┐           │
│                                          │ InpaintEngine    │           │
│                                          │ + param_ladder   │           │
│                                          └──────────────────┘           │
│   ProPainter 另起**孙进程**调外部仓库脚本；它的 OOM 以 stderr 文本回传    │
└────────────────────────────────────────────────────────────────────────┘
```

> **现状（见 §0.1）**：这条"推理子进程"链路目前由**图片管线**驱动（把分块当帧）。
> 视频逐帧修复仍走主进程内的 `core/inpainter.py`——图里画的是目标架构，不是全部现状。

### 1.2 数据流 / 控制流 / 决策点

```
                     ┌───────────────────────────────┐
  用户点"开始" ─────▶ │ ① 硬件预检 (services/hardware) │
                     │   pynvml / nvidia-smi / torch  │  ← torch 探针跑在
                     │   三源取最小 × 0.85            │    短命子进程里
                     └───────────────┬───────────────┘
                                     ▼
                     ┌───────────────────────────────┐
                     │ ② 选型决策矩阵                 │
                     │   budget → Engine + 参数 +     │
                     │   并行会话数 + fallback_chain  │
                     └───────────────┬───────────────┘
                                     ▼
   解码线程 ──frame──▶ ┌───────────────────────────────┐
                      │ ③ TaskScheduler               │
   遮罩生成 ─mask───▶ │   sub-video 切分（带重叠）     │
                      │   有界队列背压                 │
                      └───────────────┬───────────────┘
                                      │ StartEngine / FrameBatch
                                      ▼
                      ┌───────────────────────────────┐
                      │ ④ 推理子进程                   │
                      │   OOM? ──是──▶ 阶梯前进一格     │──OOMEvent(shrink)──┐
                      │   阶梯用尽 ──▶ 上报             │──OOMEvent(switch)─┐│
                      └───────────────┬───────────────┘                    ││
                                      │ FrameDone                          ││
                                      ▼                                    ││
                      ┌───────────────────────────────┐                    ││
                      │ ⑤ 只写回 core 区间（防接缝）    │                    ││
                      └───────────────┬───────────────┘                    ││
                                      ▼                                    ││
                              编码线程 → FFmpeg → 临时视频轨               ││
                                      │                                    ││
                                      ▼                                    ││
                              FFmpeg 合并音频（-c:v copy）                  ││
                                                                           ││
   ⑥ 降级决策（主进程）：  ◀─────────────────────────────────────────────┘│
       shrink      → 记录，继续等同一块的结果                                │
       switch_engine → 销毁子进程 → 链上取下一个 Engine → **重投当前块** ────┘
```

### 1.3 关键位置速查

| 关注点 | 位置 |
|---|---|
| 进程隔离 | `app/workers/{ort,torch,cpu}_worker.py`、`services/scheduler.ProcessTransport` |
| 硬件预检 | `app/services/hardware.py::detect_vram_budget_gb` |
| 选型矩阵 | `app/services/hardware.py::select_engine_by_budget` |
| 降级（收缩） | `app/workers/inference_worker.py::_Worker._shrink` |
| 降级（换引擎） | `app/services/scheduler.py::TaskScheduler._advance` |
| sub-video 切分 | `app/workers/protocol.py::split_subvideos / verify_split` |
| 参数阶梯定义 | `app/engines/profiles.py`、`configs/engines.yaml` |
| 图片遮罩（无时间维） | `app/core/image_mask.py::build_image_mask` |
| 图片分块与融合 | `app/services/image_pipeline.py::plan_tiles / _tile_weight` |
| 打包（provider DLL / FFmpeg / 配置 / 模型） | `build.spec`、`tools/verify_package.py` |

---

## 2. 硬件自适应层

### 2.1 为什么必须三源取最小

实测（RTX 5060 Laptop，空闲态）：

| 来源 | 读数 | 含义 |
|---|---|---|
| `pynvml` | **7.20 GB** free / 7.96 total | 驱动视角：物理上还剩多少（含别的进程） |
| `nvidia-smi` | **7.20 GB** free / 7.96 total | 独立进程复核，可发现 pynvml 被 WDDM 过度上报 |
| `torch.cuda.mem_get_info()` | **6.88 GB** free / 7.93 total | CUDA context 视角：**我实际能拿到多少** |

单一来源都会骗你：标称 8GB → 实际 7.96 → 驱动可用 7.20 → 进 CUDA 上下文只剩 6.88。
取最小再 × 0.85 = **5.85 GB**，这才是能放心给模型用的预算。

### 2.2 一个必须讲清楚的设计细节：torch 探针在子进程

`torch.cuda.mem_get_info()` 是三者中最贴近真相的，但它必须 `import torch`。
**在 GUI 进程里 import torch 正是要避免的事**。所以：

- 未打包：用短命 `python -c` 子进程取数，读完即退出（`hardware.read_torch_probe`）；
- 已打包：`sys.executable` 不是解释器 → **跳过该源**，改由 torch 推理子进程
  `init()` 后回报 `ResourceReport`，主进程**二次校准**预算。

这是"进程隔离"落到硬件检测上的具体形态，不是权宜之计。

### 2.3 决策矩阵（含本机落点）

| budget_gb | 默认 Engine | ProPainter 参数（若显式选择） | ORT 并行会话 |
|---|---|---|---|
| ≥12 | propainter / diffueraser | FP16，720×480，subvideo 80 | 3 |
| 8–11.9 | migan（或 lama） | FP16，640×480，subvideo 50，neighbor 5–6，ref_stride 15–20 | 2 |
| 5–7.9 | **migan** ← **本机 5.85GB 落在这里** | 显式选择时：FP16，**480×360**，subvideo 40 | **1** |
| <5 / 无 CUDA | opencv | 不启用视频模型 | 1（CPU） |

> **⚠ 待确认项 D-1（已按默认方案落地）**
> 原始矩阵写的是 `<6GB → OpenCV`。但按 `min×0.85` 在本机实测为 **5.85GB**，
> 照 6.0 卡边界会把一台**实测能跑 720p LaMa** 的 8GB 卡判成纯 CPU（与已确认
> 上下文"8GB 默认 MI-GAN/LaMa"直接冲突）。
> **默认方案**：阈值取 `MIN_GPU_BUDGET_GB = 5.0`；若需严格遵循原文，改这一个常量即可。

### 2.4 运行时 OOM 降级（两级，不允许整任务崩溃）

**第一级 · 收缩参数**（子进程内完成，无需跨进程往返）

ProPainter 的参数阶梯，一次只动一个维度，便于日志归因：

| 级 | subvideo | neighbor | ref_stride | resize_ratio | 目标 |
|---|---|---|---|---|---|
| 0（起点） | 50 | 6 | 15 | 1.0 | ~6GB |
| 1 | **40** | 6 | 15 | 1.0 | 收时序窗口 |
| 2 | 40 | **4** | 15 | 1.0 | 收邻帧数 |
| 3 | 40 | 4 | **20** | 1.0 | 收参考帧密度 |
| 4 | 40 | 4 | 20 | **0.5** | 降分辨率 |
| 5 | — | — | — | — | **阶梯用尽 → 换 Engine** |

**第二级 · 换 Engine**：销毁子进程 → 沿 `fallback_chain` 前进 → **重投当前块**。
换引擎可能要跨运行时（ort ↔ torch），必须重启进程 —— 这正是隔离带来的代价，也是它带来的安全性。

> 原则：**不要一次 OOM 就放弃视频时序模型**。先收缩，保住学术对照价值。

### 2.5 日志要求（结构化，可复现实验）

预检与每次降级都写一条 JSON（`protocol.to_json`）：

```json
{"event":"preflight","checked_at":"2026-10-19T21:50:03",
 "gpu_name":"NVIDIA GeForce RTX 5060 Laptop GPU",
 "readings":[{"source":"pynvml","free_gb":7.20,"ok":true},
             {"source":"nvidia-smi","free_gb":7.20,"ok":true},
             {"source":"torch","free_gb":6.88,"ok":true}],
 "raw_free_gb":6.88,"budget_gb":5.848,"safe_ratio":0.85,
 "basis":"取最小来源 6.88GB（pynvml/nvidia-smi/torch）× 0.85 − 0.0GB 预留 = 5.85GB",
 "engine":"migan","params":{"tile":512,"fp16":false},"ort_parallel_sessions":1}
```

```json
{"event":"oom","job_id":"job-1759…","engine":"propainter","step":2,
 "params":{"subvideo_length":40,"neighbor_length":4,"ref_stride":15,"resize_ratio":1.0},
 "action":"shrink","detail":"CUDA out of memory. Tried to allocate 7.82 GiB"}
```

---

## 3. 分层与依赖方向

```
View ──▶ ViewModel ──▶ Service ──▶ Engine(契约) ──▶ 运行时
  ▲          │            │              │
  └──────────┘            │              └─ 不得反向依赖 View/Service
                          └─ 只依赖 engines.base / profiles / registry
                             （**不得** import 具体 Engine 模块）
```

| 约束 | 守护方式 |
|---|---|
| View 不得调用 FFmpeg/ORT/torch | 代码评审 + `test_registry_is_lazy` |
| Service 不得 import 具体 Engine | `registry.build_engine` 是唯一入口（惰性 import） |
| Engine 不得反向依赖 | Engine 只接收 `EngineConfig`，不接收路径/队列/窗口 |
| GUI 进程零重型运行时 | `test_registry_is_lazy` 断言 `sys.modules` 中无 torch/onnxruntime |

**为什么注册表只存字符串**：`ENGINE_SPECS` 里是 `module="app.engines.lama_onnx"` 这样的字符串，
`build_engine()` 时才 `importlib.import_module`。这样 GUI 查画像（`profiles_summary()`）
不会把 ONNX Runtime 拉进进程。

---

## 4. 目录结构

```
video-watermark-cleaner/
├── app/
│   ├── main.py                  # 入口（GUI / CLI：视频、图片、批量）
│   ├── config.py                # 路径、FFmpeg/_MEIPASS 解析、可写目录探测
│   ├── engines/                 # ★ Engine 层（可插拔，惰性导入）
│   │   ├── profiles.py          #   ResourceProfile + 实测画像（唯一真源，纯标准库）
│   │   ├── base.py              #   InpaintEngine ABC / EngineConfig / EngineOOM
│   │   ├── registry.py          #   EngineSpec 表 + 惰性工厂 + 链校验
│   │   ├── ort_session.py       #   ORT session 工厂（EP 降级 + 显存上限 + 复用）
│   │   ├── opencv_engine.py     #   1. 最终兜底
│   │   ├── migan_onnx.py        #   2. 8GB 默认高质量（缺权重则降级 lama）
│   │   ├── lama_onnx.py         #   3. 备选高质量（当前唯一实际可用的 ONNX 权重）
│   │   ├── propainter_engine.py #   4. 视频感知学术基线（外部仓库子进程）
│   │   ├── diffueraser_engine.py#   5. 扩散对照（默认禁用）
│   │   └── decouple_couple_engine.py # 6. 对比方法占位
│   ├── services/                # ★ 编排层
│   │   ├── hardware.py          #   三源检测 + 决策矩阵 + preflight
│   │   ├── scheduler.py         #   TaskScheduler / Transport / OOM 降级
│   │   ├── config_loader.py     #   engines.yaml 覆盖（CWD → exe 同级 → 包内）
│   │   ├── image_io.py          #   图片读写：透明/灰度/原子写
│   │   └── image_pipeline.py    #   图片去水印：遮罩 → 分块 → 调度 → 加权融合
│   ├── workers/                 # ★ 子进程层
│   │   ├── protocol.py          #   消息协议 + sub-video 切分
│   │   ├── inference_worker.py  #   消息主循环 + 阶梯收缩
│   │   ├── ort_worker.py        #   ORT 族入口
│   │   ├── torch_worker.py      #   torch 族入口
│   │   └── cpu_worker.py        #   CPU 族入口
│   ├── core/                    # 视频主路径（信号层），也被 Engine 复用
│   │   ├── pipeline.py          #   全流程编排 + FFmpeg 管道写入
│   │   ├── inpainter.py         #   OpenCV/LaMa/自适应/低频融合 + provider 选择
│   │   ├── mask.py              #   矩形/形状遮罩 + 动态遮罩
│   │   ├── image_mask.py        #   单图遮罩（无时间维的替代判据）
│   │   ├── unblend.py           #   半透明水印反解
│   │   ├── tracker.py temporal.py detector.py batch.py worker.py
│   ├── ui/                      # PySide6 视图
│   └── utils/
├── configs/
│   └── engines.yaml             # ★ 参数覆盖 + 实验开关（不含画像定义），随包
├── models/                      # 模型目录：默认内置一份，外部优先覆盖
│   ├── lama_fp32.onnx           #   随包内置（WITH_MODEL=1，默认开）
│   └── README.md                #   获取方式 / 输入签名 / 许可证
├── bin/                         # ffmpeg.exe / ffprobe.exe（sidecar）
├── external/                    # ProPainter / DiffuEraser 外部仓库（可选）
├── build.spec                   # ★ 主 spec：provider DLL + FFmpeg + 配置 + 模型
├── build_exe.ps1                # 一键打包（-WithFfmpeg / -WithOnnx / -WithCuda）
├── tools/
│   ├── verify_package.py        # ★ 打包后自检（provider/ffmpeg/配置/CLI 启动）
│   ├── make_test_video.py       #   合成带水印测试视频（含运动水印）
│   └── compare_videos.py        #   同帧对比 + 差异热力图
├── tests/
│   ├── test_architecture.py     # ★ 契约/矩阵/切分/协议/调度降级/provider 选择
│   ├── test_image.py            #   图片遮罩/分块/IO/端到端
│   └── test_{pipeline,batch,tracker,gui}.py
└── docs/ARCHITECTURE.md
```

---

## 5. 关键接口（真实签名，可直接引用）

### 5.1 Engine 契约

```python
# app/engines/base.py
class InpaintEngine(abc.ABC):
    name: ClassVar[str]
    profile: ClassVar[ResourceProfile]        # 最低/推荐显存、分辨率、FP16、subvideo
    fallback_chain: ClassVar[tuple[str, ...]]  # 降级后继，末尾必须是 opencv
    param_ladder: ClassVar[tuple[dict, ...]]   # OOM 收缩阶梯（最苛刻 → 最省）
    video_aware: ClassVar[bool] = False

    def init(self) -> None: ...                                  # 加载模型 / 建 session
    def process(self, frames, masks) -> list[np.ndarray]: ...     # 逐帧
    def process_clip(self, frames, masks) -> list[np.ndarray]:    # 视频感知（可选覆盖）
    def cleanup(self) -> None: ...                                # 必须幂等
```

```python
# app/engines/profiles.py
@dataclass(frozen=True)
class ResourceProfile:
    min_vram_gb: float
    recommended_vram_gb: float
    min_resolution: tuple[int, int]
    recommended_resolution: tuple[int, int]
    recommended_fp16: bool
    recommended_subvideo_length: int = 0
    family: Literal["cpu", "ort", "torch"] = "cpu"
    video_aware: bool = False
```

两类失败必须区分（决定降级动作）：

```python
class EngineUnavailable(EngineError): ...   # 换 Engine（重试无意义）
class EngineOOM(EngineError): ...           # 先收缩参数，再换 Engine
```

### 5.2 显存预检

```python
# app/services/hardware.py
def detect_vram_budget_gb(*, include_torch=True, readings=None) -> VramReport:
    """三源取最小 × 0.85。无任何可用读数 → budget=0（走 CPU）。"""

def select_engine_by_budget(
    budget_gb: float, *, requested: str | None = None,
    experiment_mode: bool = False, has_cuda: bool = True,
) -> EnginePlan: ...

def preflight(*, requested=None, experiment_mode=False) -> tuple[VramReport, EnginePlan]:
    """GUI 启动时调用一次。"""
```

### 5.3 调度

```python
# app/services/scheduler.py
class TaskScheduler:
    def __init__(self, plan, cfg: SchedulerConfig, *,
                 transport_factory=None, log=None, should_cancel=None): ...
    def process(self, frames, masks) -> list[np.ndarray]: ...

class ProcessTransport:   # 生产：multiprocessing spawn
class LocalTransport:     # 测试/排障：同进程（无隔离）
```

---

## 6. 消息协议（`app/workers/protocol.py`）

| 方向 | 消息 | 关键字段 |
|---|---|---|
| 主 → 子 | `StartEngine` | job_id, engine, params, models_dir, budget_gb |
| 主 → 子 | `FrameBatch` | seq, frames, masks, **core_start/core_end** |
| 主 → 子 | `CancelJob` / `Shutdown` | job_id |
| 子 → 主 | `EngineReady` | engine, params, providers |
| 子 → 主 | `FrameDone` | seq, frames, elapsed_s |
| 子 → 主 | `Progress` | done, total, fps, eta_s |
| 子 → 主 | `ResourceReport` | free_gb, total_gb, source（torch 二次校准） |
| 子 → 主 | **`OOMEvent`** | engine, **step**, params, **action ∈ {shrink, switch_engine, abort}** |
| 子 → 主 | `ErrorMsg` | err_type, message, traceback_text |
| 子 → 主 | `Cancelled` / `Done` | at_frame / frames, stats |

**设计要点**

1. **控制消息与像素数据分队列**：控制消息小且要求低延迟；帧数据大（720p≈2.7MB/帧）。
   混在一个队列会让"取消"排在 200 帧后面。
2. **异常必须过边界**：`ErrorMsg.from_exception()` 抽成 (类型, 消息, traceback 文本) 三元组，
   traceback 对象本身不可 pickle。
3. **OOM 是一等公民**，有独立类型与 `action` 语义，不是普通错误。
4. **`core_start/core_end`** 让"上下文重叠"与"写回去重"同时成立（§8 接缝）。

---

## 7. ONNX Runtime Session 管理

```python
# app/engines/ort_session.py
def provider_plan(*, prefer=None, allow_dml=True, allow_tensorrt=False,
                  available=None) -> tuple[tuple[str, ...], str]:
    """TRT > CUDA > DML > CPU，但只保留本机真实存在的。"""

def build_plan(model_path, *, budget_gb, fp16=False, vram_fraction=0.70,
               **kw) -> SessionPlan: ...

def create_session(plan, *, cache_key=None, cache_dir=None, force_reload=False): ...
def release_all_sessions() -> None:      # 切 Engine 前必须调用
```

配置（实测项已注明）：

```python
so.enable_mem_pattern = False            # 8GB 卡牺牲速度换显存
so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
providers = [("CUDAExecutionProvider", {
    "device_id": 0,
    "gpu_mem_limit": int(budget_gb * 0.70 * 2**30),
    "arena_extend_strategy": "kSameAsRequested",
    "cudnn_conv_algo_search": "HEURISTIC",
    "do_copy_in_default_stream": True,
}), ("CPUExecutionProvider", {})]
```

**DirectML 的真实约束（实测）**

```
onnxruntime-gpu 的 available providers:
  ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
```

**没有 `DmlExecutionProvider`** —— 因为 `onnxruntime-gpu` 与 `onnxruntime-directml`
是编译期互斥的两个发行包，同环境安装会互相覆盖 DLL。
所以"无 CUDA 的独显走 DML"需要**换一个安装包**，由 `configs/engines.yaml::migan.params.allow_dml`
显式声明；请求了但没有该 provider 时会回落 CPU 并写日志。
另注：DirectML 已进入 sustained engineering（新特性转向 WinML），学术用途建议直接用 CUDA 或 CPU。

---

## 8. 视频 I/O、音频与打包

### 8.1 数据通路

```
解码线程（主进程）: cv2.VideoCapture 顺序读 → RGB/BGR 帧
        │ FrameBatch（有界队列，背压：最多积压 8 块）
        ▼
推理子进程 → FrameDone
        ▼
编码线程（主进程）: 写 PNG/rawvideo → FFmpeg stdin --(h264/nvenc)--> 临时视频轨
        ▼
FFmpeg 子进程: 分离音频 → 合并（-c:v copy，不二次编码）
        ▼
原子替换到目标路径（先写 .stage 再 os.replace，失败不破坏旧成片）
```

要点：
- 音频全程 `-c:v copy`，绝不重编码视频轨。
- FFmpeg 路径需兼容开发环境与 `_MEIPASS`：`app/core/ffmpeg_tools.find_ffmpeg()` 已实现双路径查找；
  优先级是 **`VWC_FFMPEG_DIR` → exe 同级 → `_MEIPASS` → 项目 `bin\` → PATH**。
  PATH 排最后是刻意的：否则用户机器上的旧版/精简版 ffmpeg 会盖掉随包那份。
- **临时文件 + 原子替换**是数据安全底线（本项目曾因"先删旧成片"丢过 460MB 结果）。

### 8.2 PyInstaller：`build.spec`（唯一真源）

早期还有一份 `build/arch.spec` 片段，它与主 spec 各说各话（模型策略、sidecar 目录、环境变量名都不同），
已删除。现在只有根目录的 `build.spec`：

```python
# 1) 惰性 import 的 Engine 必须显式收集：PyInstaller 看不见 importlib.import_module(字符串)
hidden  = sorted({s.module for s in ENGINE_SPECS.values()})     # 从注册表自动枚举
hidden += ["app.workers.inference_worker", "app.workers.ort_worker", ...]

# 2) ORT 的 provider DLL：PyInstaller 看不到运行时的 LoadLibrary，必须显式收集
binaries  = collect_dynamic_libs("onnxruntime")                  # providers_cuda/shared/...
binaries += nvidia/*/**/*.dll                                    # cudart/cublas/cudnn（保持相对结构）

# 3) FFmpeg sidecar、配置、模型
datas = [("configs", "configs"), ("models/*.onnx", "models"), ("使用说明.txt", ".")]
```

**开关与体积**（同一台机器实测）：

| 开关 | 作用 | 体积 |
|---|---|---|
| （无） | 代码 + PySide6 + OpenCV + NumPy，目标机自备 FFmpeg | ~120 MB |
| `WITH_ONNX=1` | 打包 onnxruntime + 内置 LaMa | ~320 MB |
| `WITH_FFMPEG=1` | ffmpeg/ffprobe full 静态版（各 ~212 MB） | ~990 MB（lite） |
| `WITH_CUDA=1` | + CUDA 13 / cuDNN 9 运行库（15 个 DLL，1229 MB） | **2404 MB（实测）** |
| `WITH_MODEL=0` | 不内置模型，用户自备 | −198 MB |

`WITH_CUDA` 必须与 `WITH_ONNX` 同时开。`nvidia-*` 运行库保持 `nvidia/<组件>/bin` 的相对结构，
运行时由 `inpainter.ensure_cuda_dlls()` 递归加入 DLL 搜索路径（打包版和源码版走同一条路径）。

> **lite 包为什么还要删 provider**：本机装的是 `onnxruntime-gpu`，它的 capi 目录里带着
> 185 MB 的 `providers_cuda.dll`；不带 CUDA 运行库时这个 DLL 永远加载失败，启动会刷
> EP Error 再回落 CPU。`build.spec` 因此在 TOC 阶段把 `providers_cuda/providers_tensorrt`
> 移除，并在 `provider_plan()` / `pick_onnx_providers()` 里用"包内有没有该 DLL"作为判据，
> lite 包运行时只有 `CPUExecutionProvider`（实测 0 条 EP Error）。

**打包后必须自检**（`tools/verify_package.py`）：

- provider DLL、`ffmpeg.exe`/`ffprobe.exe`、`configs/engines.yaml` 都在包里；
- **真的启动一次打包版 CLI**（`--help`）——惰性 import 的引擎模块只有冻结后才暴露缺失；
- 模型只允许出现在 `models/` 下（设计内行为：内置一份，外部优先覆盖）。

"打包后只剩 CPU"是**静默失败**：程序照跑，只是慢 10 倍。权威判据是运行日志里的
`[LaMa] 模型已加载：... | providers=['CUDAExecutionProvider', ...]`（本机已验证）。

### 8.3 常见错误排查清单

| 症状 | 根因 | 处置 |
|---|---|---|
| 打包后 `available_providers` 只有 CPU | `onnxruntime_providers_cuda.dll` 未被收集（PyInstaller 看不到动态加载） | `build.spec` 里 `collect_dynamic_libs("onnxruntime")` 显式收集；`verify_package.py` 断言 |
| `DLL load failed` 加载 provider | 缺 CUDA runtime（cudart/cublas/cudnn） | 从 `nvidia-*` pip 包收集；或装 CUDA Toolkit 并确认 PATH |
| 装了 `onnxruntime-gpu` 仍报 DML 不可用 | 两包互斥 | 二选一；学术用途建议 CUDA/CPU |
| `from torch...` 报 cuDNN 版本冲突 | ORT 与 torch 在同进程 | **本架构不允许**；检查是否被绕过（`test_registry_is_lazy`） |
| FFmpeg 找不到 | sidecar 未随包 / `_MEIPASS` 路径未处理 | `ffmpeg_tools` 双路径查找 + `verify_package.py` |
| 打包后能跑但速度像 CPU | 静默回落 | 看 `[build.spec]` 构建日志 + 运行日志里的 `providers` 字段 |
| 8GB 上 ProPainter 起不来 | 默认参数按 720p | 走 480×360 档；`select_engine_by_budget` 已自动降级 |
| 每次启动先报 `Please install TensorRT libraries` 再回落 CUDA | `get_available_providers()` **总是**列出 TRT（哪怕没装库） | 已修：`core/inpainter.py::tensorrt_available()` 只在 `nvinfer*.dll` 真能加载时才请求 TRT |
| 显式选了 ProPainter，跑起来却是 migan | `EnginePlan.chain` 漏掉自身，scheduler 用 `chain[0]` 启进程 | 已修：显式分支改为 `(engine,) + fallback_chain`；`TaskScheduler.__init__` 校验不一致即抛错 |

### 8.4 图片模式：复用调度器，而不是另起一套

```
load_image ─► build_image_mask ─► mask_bbox ─► plan_tiles
                                                   │ 每块 = 一个"帧"
                                                   ▼
                 TaskScheduler.process(tiles, tile_masks)   ← spawn / OOM 阶梯 / 取消 全部复用
                                                   │
                    _tile_weight 加权累加 ◄──────────┘
                              │
                 只在 mask>0 处写回原图（遮罩外逐位不变）
                              │
                 原子写回原格式（.stage → os.replace）
```

三个决定：

1. **把"块"当"帧"**：调度器接口是 `process(frames, masks)`。图片没有帧，但"若干独立图像区域 +
   各自遮罩"的形状完全一致。于是不必为图片写第二套子进程协议、第二套 OOM 阶梯。
2. **一次 `process()` 传所有块**：加载 200MB 模型很贵，图片只该付一次；视频才是流式多批。
3. **只在遮罩内写回**：融合结果按权重累加后 `filled[mask>0] = blended[mask>0]`，遮罩外**逐位不变**，
   与视频路径同一条铁律。

§2 的预算矩阵对图片同样成立：模型一样、显存压力一样；差别只是"并行会话数"按块数封顶（默认 1）。

**为什么遮罩不能照搬视频**：视频靠 `min_t |∇I_t|` 的时间维证据；单图没有 t，改用
「多尺度中值背景差分 + 色度中性」，并在置信度不足时**退回矩形**（宁可矩形多修一点，不可漏遮）。
细节见 `app/core/image_mask.py` 模块文档与 README §6.7。

**为什么必须分块**：LaMa/MI-GAN 固定 512 输入。2000×600 的 ROI 整块送去会被缩到 512 发虚；
图片没有帧率约束，按 480 分块、重叠 56、块内权重（中心 1.0 / 边缘 0.05）加权融合，
每块都是原生分辨率。视频不能这么做（接缝要跨帧一致，而且太慢）。

---

## 9. Engine 配置示例（8GB 降级链）

见 `configs/engines.yaml`（完整可加载）。核心片段：

```yaml
fallback_chain:
  order: [propainter, migan, lama, opencv]

engines:
  propainter:
    enabled: true
    family: torch
    resource_profile: {min_vram_gb: 6.0, recommended_vram_gb: 19.0,
                       min_resolution: [480, 360], recommended_resolution: [1280, 720],
                       recommended_fp16: true, recommended_subvideo_length: 50}
    params: {fp16: true, subvideo_length: 40, neighbor_length: 4,
             ref_stride: 20, resolution: [480, 360], overlap: 4}
    param_ladder:            # OOM 收缩：一次只动一个维度
      - {fp16: true, subvideo_length: 50, neighbor_length: 6, ref_stride: 15, resize_ratio: 1.0}
      - {fp16: true, subvideo_length: 40, neighbor_length: 6, ref_stride: 15, resize_ratio: 1.0}
      - {fp16: true, subvideo_length: 40, neighbor_length: 4, ref_stride: 15, resize_ratio: 1.0}
      - {fp16: true, subvideo_length: 40, neighbor_length: 4, ref_stride: 20, resize_ratio: 1.0}
      - {fp16: true, subvideo_length: 40, neighbor_length: 4, ref_stride: 20, resize_ratio: 0.5}

  migan:
    enabled: true
    family: ort
    resource_profile: {min_vram_gb: 2.0, recommended_vram_gb: 4.0,
                       recommended_resolution: [1280, 720]}
    model: models/migan.onnx
    params: {size: [512, 512], roi_pad: 24, mask_threshold: 32, fp16: false, allow_dml: true}

  diffueraser:
    enabled: false                      # 需 academic.experiment_mode: true
    resource_profile: {min_vram_gb: 8.0, recommended_vram_gb: 12.0,
                       recommended_resolution: [640, 360], hard_max_pixels: 230400}
    env: {PYTORCH_CUDA_ALLOC_CONF: expandable_segments:True}

  opencv:
    enabled: true
    family: cpu
    params: {method: telea, radius: 3}
```

---

## 10. 性能与稳定性检查清单

### 进程与资源
- [ ] 关闭窗口后子进程确实退出（`ProcessTransport.stop()` → join → terminate）
- [ ] 连续跑 3 个任务，`nvidia-smi` 显存回落到基线（session 泄漏检查）
- [ ] 切 Engine 时旧 session 已释放（`release_all_sessions()`）
- [ ] 取消后 2 秒内不再有新块下发（取消穿透队列）
- [ ] GUI 进程 `sys.modules` 里没有 torch/onnxruntime（`test_registry_is_lazy`）

### 队列与内存
- [ ] 有界队列满载时主进程阻塞而非 OOM（背压生效）
- [ ] 720p×50 帧块的内存占用 ≈ 135MB，不随总帧数增长
- [ ] 解码线程与推理速度差 > 3 倍时不出现队列无限堆积

### 显存
- [ ] 预检日志含三源读数与 basis（可复现）
- [ ] 人为把 budget 调低 30%，仍能跑完（降级链有效）
- [ ] ProPainter 首次 OOM 后进入阶梯 1，而不是直接换 Engine
- [ ] 阶梯用尽后切到 migan 并**重投当前块**（不丢帧、不重复）
- [ ] 全程无 `CUDA out of memory` 逃逸到主进程

### 正确性
- [ ] **遮罩外像素逐位不变**（Engine 铁律，`test_scheduler_normal` 断言）
- [ ] sub-video 边界无接缝：`verify_split` 通过；边界帧只有一块写回
- [ ] 输出帧数 == 输入帧数（无占位黑洞）
- [ ] 取消后输出仍是合法视频（不是半截损坏文件）
- [ ] 音频时长与源一致（`-c:v copy` 未被重编码）

### 打包
- [ ] `verify_package.py` 返回 0
- [ ] 运行日志里 `providers` 含 `CUDAExecutionProvider`（非静默回落）
- [ ] `configs/engines.yaml` 在包内；exe 同级 `configs/` 能覆盖它
- [ ] 内置模型在 `models/` 下，且外部 `models/` 能覆盖
- [ ] CPU 包在无 CUDA 机器上能起（走 opencv）

---

## 11. 待确认问题（约束 6：不静默假设）

| # | 问题 | 默认方案（已落地） | 影响面 |
|---|---|---|---|
| D-1 | 矩阵原文 `<6GB → OpenCV`，但实测预算 5.85GB 会把 8GB 卡判成 CPU | 阈值取 **5.0**（`MIN_GPU_BUDGET_GB`） | 决定本机默认 Engine |
| D-2 | MI-GAN ONNX 的输入布局/量纲（`image+mask` 双输入 vs alpha 四通道）随导出而异 | `init()` 读 session 元信息**自适应**；`_to_uint8` 按 p99.9 判量纲 | 换模型可能需微调 |
| D-3 | MI-GAN 权重来源与许可未定（本机现只有 LaMa） | 缺模型 → `EngineUnavailable` → 回落 lama；发布包内置 LaMa | 8GB 默认档实际会走 lama |
| D-4 | DiffuEraser / Decouple-and-Couple 官方实现是否可获得 | 占位接口；不可得时作为论文对比引用 | 不影响主路径 |
| D-5 | 是否需要"逐帧/整段"两种实验协议并各出一份日志 | 当前按 sub-video 整段；cell 级日志预留 `JobStats.events` | 论文复现粒度 |
| D-6 | 音频是否需要重采样/声道处理 | 直接 `-c copy`（不改动） | 输出保真 |
| D-7 | 单图没有时间维，水印判据从 `min_t|∇I_t|` 退化为局部对比，无法区分"水印"与画面自带文字 | 置信度不足即退回矩形；文档明写这是原理上限（README §6.7） | 图片模式的正确使用姿势：框画紧 |
| D-8 | 视频主路径仍在主进程内推理，未走 Engine 子进程（见 §0.1） | 先不迁：信号层特性（反解/融合/时序）还在 core，迁错会掉质量 | 长期：把信号层做成 Engine 后处理 |
| D-9 | 是否发布 CPU-only 包 | 已产出 lite 包（`WITH_CUDA=0`，~990MB）：从 TOC 移除 CUDA 版 ORT provider，运行时只有 `CPUExecutionProvider` | 分发体积 |

---

## 12. 合规声明

- 本软件仅用于**学术研究**，处理对象限于**用户拥有版权或已获授权**的视频，以及**合成数据**。
- 不得用于去除他人作品的水印、来源标识，或规避平台限制。
- 输出文件不附带任何"可绕过版权保护"的功能或说明。
- 研究中使用的方法（MI-GAN / LaMa / ProPainter / DiffuEraser / Decouple and Couple）
  各自受其原始许可约束；分发时需分别遵守。
- 建议在论文/报告中记录：预检日志（硬件与预算）、选型决策、降级事件，以保证实验可复现。
- 联系 / 反馈：**2481934861@qq.com**（架构与实现问题请附版本号与 `providers` 日志行）。

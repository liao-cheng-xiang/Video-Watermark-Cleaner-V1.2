# 视频去水印 v1.1.0

> Windows 10/11 · 本地运行 · 仅用于处理你拥有版权或已获授权的视频/图片。

## 新增

- **图片去水印**：支持 PNG / JPG / WebP / BMP / TIFF，单张或整目录。
  - 单图没有时间维，遮罩改用「多尺度中值背景差分 + 色度中性」；置信度不足自动退回矩形。
  - 大 ROI 自动分块（默认 480、重叠 56），每块原生分辨率修复，避免整块缩到 512 发虚。
  - 透明通道、灰度图保留；JPEG 默认质量 95，PNG 无损。
- **图片拖放**：图片可直接拖进窗口，框选后立即处理；图片模式下无关控件自动置灰。
- **引擎分层（架构层）**：可插拔 Engine + 惰性注册表 + 子进程调度（spawn）+ OOM 两级降级。
  图片路径已全线走这条链路；视频主路径仍使用原有信号层（见 `docs/ARCHITECTURE.md` §0.1）。
- **发布自检**：`tools/verify_package.py` 增加「真的启动一次打包版 CLI」；
  `tools/make_release_zip.ps1` 一键压包并检查 GitHub 体积上限。

## 修复

- 显式选择 ProPainter 时 `EnginePlan.chain` 漏掉自身 → 实际跑成了 MI-GAN（计划/实际不一致）。
  现在链必须从自身开始，`TaskScheduler` 构造时会校验并直接抛错。
- TensorRT 出现在 provider 名单里但未安装库 → 每次启动先失败一次再回落 CUDA。
  现在只在 `nvinfer*.dll` 真能加载时才请求 TRT。
- 打包版缺少 `configs/engines.yaml` → YAML 实验参数只对源码运行生效。现已随包收集，
  且支持 exe 同级 `configs/` 覆盖。
- FFmpeg 查找把 PATH 排在随包之前 → 系统里的旧版 ffmpeg 会盖掉包里自带的，
  且 `VWC_FFMPEG_DIR` 失效。现顺序为「显式配置 → 随包 → 项目 bin → PATH」。
- 引擎切换统计停留在计划值（OOM 切换 / 启动失败两种路径）→ 实验日志会记错引擎。
- `tests/run_all.py`、`tools/verify_package.py` 在 GBK 控制台直接运行会 `UnicodeEncodeError`。
- `build_exe.ps1` 丢失 UTF-8 BOM → PowerShell 5.1 下解析报错（已补回）。

## 打包说明

| 包型 | 体积（实测） | 说明 |
|---|---|---|
| 完整版（内置 FFmpeg + ONNX + LaMa + CUDA） | **2404 MB** | GPU 推理；超过 GitHub Release 单文件 2GB 上限 |
| 轻量版（去掉 CUDA） | ~990 MB | 推荐作为 Release 资产；无 N 卡也能跑（LaMa 回落 CPU） |

- 模型策略：内置一份 `lama_fp32.onnx`，**exe 同级 `models\` 优先**，换模型不用重新打包。
- 已排除 QtWebEngine / QtMultimedia / torch 等无用依赖。

## 已知限制

- 单图无法区分「水印」与同一区域的画面文字：这类情况请把框画紧，或改用矩形遮罩。
- 视频主路径仍是主进程内逐帧推理；Engine 子进程链路目前由图片路径使用。
- 运动水印跟踪只做平移（可选尺度），不做旋转/透视。

## 合规

本工具仅用于处理你拥有版权或已获得明确授权的素材。
禁止用于去除他人作品的版权水印、作者署名、来源标识，或规避平台的内容识别与审核机制。

第三方模型各自受其原始许可约束：LaMa 官方权重为 **CC BY-NC 4.0（非商业）**。

## 反馈

- 邮箱：**2481934861@qq.com**
- Issue 反馈请附：版本号、Windows 版本、素材编码/分辨率/帧率、日志报错原文

---

## English summary

- **New**: image watermark removal (PNG/JPG/WebP/BMP/TIFF), tiled native-resolution
  repair, drag-and-drop, mode-aware UI.
- **New**: pluggable engine layer (lazy registry, spawned inference workers,
  two-level OOM degradation); the image path already runs on it.
- **Fixed**: an explicit ProPainter plan silently ran MI-GAN; TensorRT provider
  noise when its libraries are absent; packaged builds missed
  `configs/engines.yaml`; FFmpeg lookup preferred PATH over bundled binaries;
  engine stats kept the planned value after fallbacks.
- **Bilingual**: `使用说明.txt` and the README now include English sections.
- **Compliance**: use only on content you own or are explicitly authorized to edit.
- **Contact**: 2481934861@qq.com

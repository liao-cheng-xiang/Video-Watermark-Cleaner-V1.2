# 模型目录

把 AI 修复模型放在这里。程序启动时会自动查找下表中的文件名，也可以在界面里手动选择。

## 1. LaMa（高质量模式，推荐先试这个）

| 项目 | 说明 |
| --- | --- |
| 文件名 | `lama_fp32.onnx` / `lama.onnx` / `big-lama.onnx` 任选其一 |
| 用途 | 单帧大遮罩修复，对文字、台标、时间戳效果远好于 OpenCV inpaint |
| 输入 | `image` : float32 `[1,3,H,W]`，RGB，0~1，水印区域被置 0<br>`mask` : float32 `[1,1,H,W]`，0/1 |
| 输出 | float32 `[1,3,H,W]`，RGB，0~1（即修复后的完整图像） |
| 尺寸 | 动态 H/W 或固定尺寸（如 512×512）都能自动适配 |
| 体积 | fp32 约 200 MB，fp16 约 100 MB |
| 速度 | 1080p 单帧：CPU 约 1~3 s，RTX 3060 约 30~80 ms |

### 获取方式

本仓库**不附带**模型权重（版权与体积原因）。可选：

1. **官方仓库自行导出**（推荐，最可控）

   ```bash
   git clone https://github.com/advimman/lama
   # 按官方 README 下载 big-lama 权重
   pip install torch onnx
   # 使用社区导出脚本把 .pth 转成 .onnx（导出时保持两个输入 image/mask）
   ```

2. **搜索现成的 ONNX 导出**
   关键词：`lama onnx` / `big-lama onnx` / `Carve lama onnx`。
   下载后请**校验输入输出签名**是否与上表一致：

   ```python
   import onnxruntime as ort
   s = ort.InferenceSession("models/lama_fp32.onnx")
   print([(i.name, i.shape, i.type) for i in s.get_inputs()])
   print([(o.name, o.shape) for o in s.get_outputs()])
   ```

> 本程序对模型来源不做限制，但请自行确认模型许可证允许你的使用场景
> （LaMa 官方权重为 **CC BY-NC 4.0**，仅限非商业用途；商业用途请自行寻找可商用替代模型）。

### 兼容性说明

程序按以下顺序自适应，无需手动配置：

- 输入个数 ≥ 2 → 按 `image` + `mask` 两个输入喂入；
- 输入只有 1 个 → 按 `RGB + mask` 拼成 4 通道喂入；
- 输入尺寸是固定的具体数字 → 自动把 ROI 缩放到该尺寸再推理，输出再缩回；
- 输入尺寸是动态的 → 只补齐到 8 的倍数。

如果加载失败，程序会自动从 GPU 降级到 CPU 重试，并把原因写进日志面板。

## 2. YOLO 水印检测模型（可选）

通用 COCO 预训练模型**检测不到水印**，必须用你自己标注的数据训练。

```bash
pip install ultralytics
# 1) 标注：用 labelImg / X-AnyLabeling 框出水印，导出 YOLO 格式
# 2) 训练：
yolo detect train data=watermark.yaml model=yolov8n.pt epochs=100 imgsz=640
# 3) 导出 ONNX：
yolo export model=runs/detect/train/weights/best.pt format=onnx opset=12
# 4) 把 best.onnx 放到本目录，在界面中选择「自动检测：YOLO ONNX」
```

输出解码同时兼容 YOLOv8 风格 `[1, 4+nc, N]` 与 YOLOv5 风格 `[1, N, 5+nc]`。

## 3. SAM / SAM2 遮罩细化（可选，进阶）

先用框选或 YOLO 得到大致区域，再用 SAM 抠出像素级轮廓，适合形状不规则的水印。

```bash
pip install git+https://github.com/facebookresearch/segment-anything.git
# 下载权重 sam_vit_h_4b8939.pth（约 2.4 GB）放到本目录
```

代码接口见 `app/core/detector.py` 的 `SamRefiner`。

## 4. ProPainter（视频级修复，重量级）

需要独立环境（PyTorch + 官方仓库），不放在本目录，而是：

```bash
cd <项目根目录>
git clone https://github.com/sczhou/ProPainter external/ProPainter
# 按官方 README 下载权重到 external/ProPainter/weights/
```

详见主 README 的「高质量模式接入」章节。

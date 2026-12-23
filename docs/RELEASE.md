# 打包与发布（Windows → GitHub）

这份文档只讲两件事：**怎么打出能用的 exe 包**，以及**怎么把它传到 GitHub**。
两者是分开的：源码走 `git push`，exe 压缩包走 **Release 资产**——不要试图把 `dist\` 提交进仓库。

---

## 0. 先记住三条硬限制

| 位置 | 限制 | 对本项目的意义 |
|---|---|---|
| 仓库单文件 | **100 MB**（超了 push 直接被拒） | `models/*.onnx`(198MB)、`bin/ffmpeg.exe`(212MB)、`dist/` 都不能进仓库 |
| Release 单个资产 | **2 GB** | 完整 GPU 版实测 **2.4 GB**，压缩后仍超限 → 必须用 lite 包或分卷 |
| 仓库总体积 | 建议 < 1 GB | 二进制一律走 Release |

`.gitignore` 已经把这些排除掉了，提交前用 `git status` 复查一眼即可。

---

## 1. 本地打包

### 1.1 准备环境（只需一次）

```powershell
cd video-watermark-cleaner

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -r requirements.txt
pip install onnxruntime-gpu pyinstaller

# 如果要用 GPU 版，装齐 CUDA 运行库（不必装整套 CUDA Toolkit）
pip install nvidia-cudnn-cu13 nvidia-cublas-cu13 nvidia-cuda-runtime-cu13
```

FFmpeg 用系统 PATH 里的那份即可（打包时脚本会把它复制进 `bin\`）。

### 1.2 两种包型

```powershell
# A. 完整版：内置 FFmpeg + ONNX + LaMa 模型 + CUDA 运行库
#    实测 2404 MB，GPU 推理可用
powershell -ExecutionPolicy Bypass -File .\build_exe.ps1 -WithFfmpeg -WithOnnx -WithCuda

# B. 轻量版：内置 FFmpeg + ONNX + 模型，不带 CUDA（约 990 MB）
#    没有 NVIDIA 显卡也能跑（LaMa 回落 CPU），**推荐作为 GitHub Release 资产**
powershell -ExecutionPolicy Bypass -File .\build_exe.ps1 -WithFfmpeg -WithOnnx
```

常用开关：

| 开关 | 作用 |
|---|---|
| `-WithFfmpeg` | 把 `bin\ffmpeg.exe`/`ffprobe.exe` 打进包（+424 MB，用户免安装） |
| `-WithOnnx` | 打进 onnxruntime（高质量模式必需） |
| `-WithCuda` | 打进 CUDA/cuDNN 运行库（+1229 MB，GPU 推理） |
| `-SkipTests` | 跳过打包前的测试（确认刚跑过再用） |
| `-Clean` | 先删 `build\`、`dist\` |
| `-OneFile` | 单文件 exe（启动慢 3~10 秒，只产出 GUI） |

产物固定在这里：

```
dist\视频去水印\
├── 视频去水印.exe            ← 双击这个
├── 视频去水印-命令行.exe
├── _internal\                ← 运行库，必须一起分发
├── 先读我.txt / 使用说明.txt
└── 输出\                     ← 成片默认落点
```

> 不经过脚本也可以：
> `$env:WITH_FFMPEG="1"; $env:WITH_ONNX="1"; $env:WITH_CUDA="1"; pyinstaller build.spec --noconfirm`

### 1.3 打包后必须自检（30 秒）

```powershell
python tools\verify_package.py "dist\视频去水印"
```

它会检查：FFmpeg sidecar、ORT provider DLL、`configs/engines.yaml`、内置模型，
并**真的启动一次打包版 CLI**（惰性 import 的引擎模块只有冻结后才会暴露缺失）。

然后跑一次真实样例，确认日志里出现 CUDA：

```powershell
& "dist\视频去水印\视频去水印-命令行.exe" demo.mp4 -o out.mp4 --rect 20,20,240,90 --mode lama
# 日志里应有：[LaMa] 模型已加载：... | providers=['CUDAExecutionProvider', ...]
```

---

## 2. 压成可上传的 zip

```powershell
powershell -ExecutionPolicy Bypass -File tools\make_release_zip.ps1
```

输出：`releases\视频去水印_v<版本>_win64.zip`（版本号自动从 `app/config.py` 读）。

体积超过 GitHub 2 GB 上限时，脚本不会硬压，会给出三条路：

| 方案 | 做法 | 适用 |
|---|---|---|
| **A. 发 lite 包**（推荐） | 不带 `-WithCuda` 重新打包 → ~990 MB | 大多数用户；GPU 用户可另下完整版 |
| B. 7-Zip 分卷 | 装 [7-Zip](https://7-zip.org/) 后重跑脚本 → `.7z.001/.002` | 一定要发完整版，且能接受"下载全部卷再解压" |
| C. 网盘 + Release 链接 | 完整版放网盘，Release 只放说明 | 不想折腾分卷 |

---

## 3. 上传源码到 GitHub

### 3.1 建仓库

GitHub → 右上角 `+` → **New repository**：

- 名称：`video-watermark-cleaner`
- 可见性：Public / Private 自选
- **Description（简介）最多 350 字符** —— 不要把 README 或更新日志粘进来，
  否则会报 `Description may not be longer than 350 characters`。
  直接留空也行；想填就用下面这句（约 120 字符）：

  ```
  Windows 本地视频/图片去水印工具：框选或自动检测、运动水印跟踪、LaMa 高质量修复、
  批量队列与图片分块。Local & offline. Use only on content you own or are authorized to edit.
  ```

- **不要**勾 "Add a README / .gitignore / license"（本地已有，勾了会冲突）

> 简介写错了不用重建仓库：仓库首页右侧 **About** 的齿轮 → 改 Description → Save。
> 长篇介绍放 README，版本更新放 Release 说明，两者都不受 350 字符限制。

### 3.2 首次提交与推送

先设置提交身份（会写进每次 commit，公开可见）：

```powershell
git config --global user.name "安建宇"
git config --global user.email "2481934861@qq.com"
```

然后：

```powershell
cd video-watermark-cleaner
git init
git add .
git status                     # ★ 确认列表里没有 dist/、models\*.onnx、bin\*.exe

git commit -m "视频去水印 v1.4.0：图片模式、引擎分层、打包自检"
git branch -M main
git remote add origin https://github.com/<你的用户名>/video-watermark-cleaner.git
git push -u origin main
```

**认证**（HTTPS 必须用 Token，不能用账号密码）：

1. GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)
2. 勾 `repo`，生成后复制
3. push 时用户名填 GitHub 用户名，密码粘贴 Token

或用 SSH：

```powershell
ssh-keygen -t ed25519 -C "2481934861@qq.com"
# 把 ~/.ssh/id_ed25519.pub 贴到 GitHub → Settings → SSH and GPG keys
git remote set-url origin git@github.com:<用户名>/video-watermark-cleaner.git
```

### 3.3 如果不小心把大文件提交了

```powershell
# 还没 push：撤销暂存
git rm --cached -r dist models\*.onnx bin

# 已经 push 过：需要重写历史（装 git-filter-repo）
pip install git-filter-repo
git filter-repo --path dist --path models --path bin --invert-paths
git push --force
```

---

## 4. 发布 Release（exe 包放这里）

### 4.1 网页操作

1. 仓库页 → 右侧 **Releases** → **Draft a new release**
2. **Choose a tag**：输入 `v1.4.0` → 点 "Create new tag"
3. 标题：`视频去水印 v1.4.0`
4. 说明：可以直接抄 `docs/RELEASE_NOTES_v1.4.0.md`
5. 把 `releases\video-watermark-cleaner_v1.4.0_win64.zip` 拖进 **Attach binaries**
6. **Publish release**

### 4.2 命令行（gh CLI）

```powershell
winget install GitHub.cli
gh auth login                                  # 选 GitHub.com → HTTPS → 浏览器登录

gh release create v1.4.0 `
  "releases\video-watermark-cleaner_v1.4.0_win64.zip" `
  --title "视频去水印 v1.4.0" `
  --notes-file docs\RELEASE_NOTES_v1.4.0.md
```

自检：

```powershell
gh release view v1.4.0
```

---

## 5. 上传前检查清单

- [ ] `python tests\run_all.py` 全绿
- [ ] `python tools\verify_package.py "dist\视频去水印"` 返回 0
- [ ] 打包版跑过一次真实视频 + 一张图片
- [ ] 日志里 `providers` 含 `CUDAExecutionProvider`（GPU 版）
- [ ] `git status` 里没有 `dist/`、`models/*.onnx`、`bin/*.exe`
- [ ] `app/config.py` 的 `APP_VERSION` 已更新
- [ ] README 的「实测结果」没有过期数字
- [ ] Release 说明里写了**合规声明**（仅限处理自有/已授权素材）

---

## 6. 常见坑

| 现象 | 原因 | 处理 |
|---|---|---|
| `remote: error: File ... is 198 MB; exceeds GitHub's file size limit` | 模型/FFmpeg 被提交 | 按 §3.3 撤销；确认 `.gitignore` 生效 |
| zip 里中文文件名乱码 | 解压工具按本地编码解析 | 用 Windows 资源管理器或 7-Zip 解压；脚本已写入 UTF-8 标志 |
| `build_exe.ps1` 报"无法加载文件……未数字签名" | 执行策略 | `powershell -ExecutionPolicy Bypass -File .\build_exe.ps1 ...` |
| 脚本中文变乱码 / 解析报错 | PS 5.1 把无 BOM 的 UTF-8 当 GBK | 用 VS Code 存成 **UTF-8 with BOM**（仓库里的脚本已带 BOM） |
| 打包后启动闪退、无提示 | GUI 无控制台 | 先用 `视频去水印-命令行.exe --help` 看报错；调试时把 spec 里 `console=False` 改 `True` |
| 杀毒软件报毒 | PyInstaller 通病 | Release 说明里提示加白名单；有条件做代码签名 |
| Release 资产传一半失败 | 网络 / 文件过大 | 用 lite 包；或用 `gh release upload` 断点重试 |

---

## 7. （可选）GitHub Actions 自动出包

如果想让别人一键下载、自己不用本机打包，可以加一个只构建 **CPU/lite** 版的工作流
（完整 CUDA 版不建议放 Actions：缓存太大、产物超限）。

```yaml
# .github/workflows/build-lite.yml
name: build-lite
on: [workflow_dispatch]
jobs:
  win:
    runs-on: windows-latest
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: { python-version: "3.12" }
      - run: pip install -r requirements.txt onnxruntime pyinstaller
      - run: powershell -ExecutionPolicy Bypass -File build_exe.ps1 -WithFfmpeg -WithOnnx -SkipTests
      - uses: actions/upload-artifact@v4
        with:
          name: 视频去水印-lite
          path: dist/视频去水印
```

> 注意：CI 里没有你的 `models/lama_fp32.onnx`（被 .gitignore 排除），
> 所以 Actions 产出的包**不含模型**，需要用户自己放，或在 workflow 里用密钥下载模型。

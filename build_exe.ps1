# ============================================================
#  Windows 一键打包脚本
#
#  用法（在项目根目录执行）：
#      powershell -ExecutionPolicy Bypass -File build_exe.ps1
#
#  可选参数：
#      -OneFile        打包成单个 exe（体积相同，但启动时要解包，首次启动慢 3~10 秒）
#                      onefile 模式只产出 GUI exe
#      -WithFfmpeg     把 bin\ffmpeg.exe + ffprobe.exe 打进包（用户免装 FFmpeg）
#      -WithOnnx       把 onnxruntime 打进包（高质量 LaMa 模式可用）
#      -WithCuda       连 CUDA/cuDNN 运行库一起打进包（+1.2GB）
#                      不带的话 LaMa 在打包版里只能跑 CPU：实测 1748ms/帧，
#                      5 分钟 1080p60 的片子要 8.9 小时，基本没法用。
#                      想让打包版真正能用 AI 修复，就加上这个开关。
#      -SkipTests      跳过打包前的自动化测试
#      -Clean          打包前清理 build/ dist/
#
#  例：
#      .\build_exe.ps1 -WithFfmpeg -WithOnnx -WithCuda -Clean   # 完整版 ≈1.9GB
#      .\build_exe.ps1 -WithFfmpeg -WithOnnx -Clean             # 无 GPU ≈0.7GB
#
#  产物：
#      dist\视频去水印\
#          视频去水印.exe   图形界面（无控制台窗口）
#          视频去水印-命令行.exe                 命令行 / 批量（带控制台）
#          _internal\                  两者共享的运行时
#          ffmpeg.exe / ffprobe.exe    仅 -WithFfmpeg 时存在
#          _internal\nvidia\...        仅 -WithCuda 时存在
# ============================================================

param(
    [switch]$OneFile,
    [switch]$WithFfmpeg,
    [switch]$WithOnnx,
    [switch]$WithCuda,
    [switch]$SkipTests,
    [switch]$Clean
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
Set-Location $root

# 控制台按 UTF-8 输出，避免中文乱码
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

Write-Host "=== 视频去水印小工具 · 打包 ===" -ForegroundColor Cyan
Write-Host "项目目录: $root"

# ---------- 1. 选择 Python ----------
$python = $null
foreach ($cand in @("$root\.venv\Scripts\python.exe", "python", "py")) {
    try {
        $v = & $cand --version 2>&1
        if ($LASTEXITCODE -eq 0) { $python = $cand; Write-Host "Python  : $cand ($v)"; break }
    } catch { }
}
if (-not $python) { throw "未找到可用的 Python，请先安装 Python 3.10+ 并加入 PATH。" }

# ---------- 2. 检查依赖 ----------
Write-Host "`n--- 检查依赖 ---"
$missing = & $python -c "import importlib.util as u; print(' '.join(m for m in ('PySide6','cv2','numpy','PyInstaller') if u.find_spec(m) is None))" 2>&1
if ($LASTEXITCODE -ne 0) { throw "依赖检查失败：$missing" }
if ($missing.Trim()) {
    Write-Host "缺少：$missing —— 正在安装 requirements.txt ..." -ForegroundColor Yellow
    & $python -m pip install --only-binary=:all: -r "$root\requirements.txt"
    if ($LASTEXITCODE -ne 0) { throw "依赖安装失败。" }
} else {
    Write-Host "依赖齐全"
}

# 注意：不要在这里无条件 `pip install --upgrade pyinstaller`。
# pip 在多包联合求解时可能长时间卡住（实测 13 分钟无进展），
# 用户会以为脚本死掉。已装好的版本直接用。

# ---------- 3. 打包前的自动化测试 ----------
if (-not $SkipTests) {
    Write-Host "`n--- 运行测试套件（可用 -SkipTests 跳过）---"
    & $python "$root\tests\run_all.py"
    if ($LASTEXITCODE -ne 0) {
        throw "测试未通过，已中止打包。确认无误后可用 -SkipTests 强制继续。"
    }
}

# ---------- 4. FFmpeg ----------
$ff = Get-Command ffmpeg -ErrorAction SilentlyContinue
if ($ff) { Write-Host "`nFFmpeg  : $($ff.Source)" }
else { Write-Host "`nFFmpeg  : 未在 PATH 中找到" -ForegroundColor Yellow }

if ($WithFfmpeg) {
    New-Item -ItemType Directory -Force -Path "$root\bin" | Out-Null
    if (-not $ff) { throw "-WithFfmpeg 需要 ffmpeg 在 PATH 中，或手动放到 bin\ffmpeg.exe" }
    Copy-Item $ff.Source "$root\bin\ffmpeg.exe" -Force
    $ffp = Get-Command ffprobe -ErrorAction SilentlyContinue
    if (-not $ffp) { throw "-WithFfmpeg 需要 ffprobe 在 PATH 中，或手动放到 bin\ffprobe.exe" }
    Copy-Item $ffp.Source "$root\bin\ffprobe.exe" -Force
    Write-Host "已复制 FFmpeg 到 bin\"
}

# ---------- 5. 清理 ----------
if ($Clean) {
    Remove-Item -Recurse -Force "$root\build", "$root\dist" -ErrorAction SilentlyContinue
    Write-Host "已清理 build\ 与 dist\"
}

# ---------- 6. 打包 ----------
Remove-Item Env:\ONEFILE -ErrorAction SilentlyContinue
Remove-Item Env:\WITH_FFMPEG -ErrorAction SilentlyContinue
Remove-Item Env:\WITH_ONNX -ErrorAction SilentlyContinue
Remove-Item Env:\WITH_CUDA -ErrorAction SilentlyContinue
if ($OneFile)     { $env:ONEFILE = "1" }
if ($WithFfmpeg)  { $env:WITH_FFMPEG = "1" }
if ($WithOnnx)    { $env:WITH_ONNX = "1" }
if ($WithCuda)    { $env:WITH_CUDA = "1" }

# CUDA 运行库不在的话提前给出可操作的提示，而不是等打包完发现 GPU 用不了
if ($WithCuda) {
    $nv = & $python -c "import importlib.util as u; print('ok' if u.find_spec('nvidia') else 'missing')" 2>&1
    if ($nv.Trim() -ne "ok") {
        Write-Host "未找到 nvidia-* 运行库，正在安装 ..." -ForegroundColor Yellow
        & $python -m pip install --only-binary=:all: nvidia-cudnn-cu13 nvidia-cublas-cu13 nvidia-cuda-runtime-cu13
        if ($LASTEXITCODE -ne 0) { throw "CUDA 运行库安装失败。" }
    } else {
        Write-Host "CUDA 运行库: 已就绪"
    }
}

Write-Host "`n--- 开始打包（首次约 3~10 分钟）---" -ForegroundColor Cyan
Write-Host ("模式: {0} | FFmpeg: {1} | ONNX: {2} | CUDA: {3}" -f `
    $(if ($OneFile) { "单文件" } else { "目录" }), `
    $(if ($WithFfmpeg) { "内置" } else { "外部" }), `
    $(if ($WithOnnx) { "内置" } else { "外部" }), `
    $(if ($WithCuda) { "内置(GPU可用)" } else { "无(GPU不可用)" }))

& $python -m PyInstaller "$root\build.spec" --noconfirm `
    --distpath "$root\dist" --workpath "$root\build"
if ($LASTEXITCODE -ne 0) { throw "PyInstaller 打包失败，请查看上面的错误信息。" }

# ---------- 7. 结果 ----------
Write-Host "`n=== 打包完成 ===" -ForegroundColor Green
if ($OneFile) {
    $exes = @(Get-Item "$root\dist\视频去水印.exe" -ErrorAction SilentlyContinue)
} else {
    $exes = @(Get-ChildItem "$root\dist\视频去水印\*.exe" -ErrorAction SilentlyContinue)
}
foreach ($e in $exes) {
    Write-Host ("  {0,-30} {1,8:N1} MB" -f $e.Name, ($e.Length / 1MB))
}
if (-not $OneFile) {
    $dir = "$root\dist\视频去水印"
    $size = [math]::Round((Get-ChildItem $dir -Recurse -File |
             Measure-Object -Property Length -Sum).Sum / 1MB, 1)
    Write-Host ("  整个目录共 {0} MB" -f $size)
    Write-Host "`n目录结构：" -ForegroundColor Cyan
    Get-ChildItem $dir | ForEach-Object {
        if ($_.PSIsContainer) { Write-Host ("    [文件夹] {0}" -f $_.Name) }
        else { Write-Host ("    [文件]   {0,-26} {1,7:N1} MB" -f $_.Name, ($_.Length / 1MB)) }
    }
    Write-Host "`n自检命令：" -ForegroundColor Cyan
    Write-Host "  & '$dir\视频去水印-命令行.exe' --help"
    Write-Host "  & '$dir\视频去水印-命令行.exe' your_video.mp4 -o out.mp4 --rect 20,20,240,90"
}

Write-Host @"

发布前请确认：
  1. 目标机器上已安装 FFmpeg（或用 -WithFfmpeg 打进包里）；
  2. 如需 LaMa 高质量模式：把 lama_fp32.onnx 放到 models\ 后再打包，
     并使用 -WithOnnx；
  3. 首次运行会弹出「使用须知与合规声明」，需用户确认。
"@

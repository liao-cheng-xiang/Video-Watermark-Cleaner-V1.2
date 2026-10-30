# ============================================================
#  源码方式启动（开发 / 日常使用）
#
#  用法：
#      .\run.ps1                          # 启动图形界面
#      .\run.ps1 -Cli <参数...>            # 命令行模式，后面原样转发给 Python
#
#  例：
#      .\run.ps1 -Cli test.mp4 -o out.mp4 --rect 20,20,240,90
#      .\run.ps1 -Cli test.mp4 --detect-only
#      .\run.ps1 D:\videos\my.mp4          # 用界面直接打开该文件
#
#  两个实现细节，改这个文件时请勿破坏：
#    1) 不使用 param() 声明参数。否则 PowerShell 会把要转发给程序的 -o / --rect
#       当成自己的参数解析而报错；未声明的参数会原样留在 $args 里，正好用来透传。
#    2) 本文件必须保存为 **UTF-8 with BOM**。Windows PowerShell 5.1 会把无 BOM 的
#       UTF-8 脚本按系统 ANSI（简体中文 = GBK）解码，导致中文注释乱码甚至解析出错。
# ============================================================

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
Set-Location $root

# ---------- 0. 控制台编码：保证 Python 的中文输出不乱码 ----------
try {
    [Console]::OutputEncoding = [System.Text.Encoding]::UTF8
    $OutputEncoding = [System.Text.Encoding]::UTF8
} catch { }
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"

# ---------- 1. 拆出 -Cli 开关，其余原样转发 ----------
$cliMode = $false
$forward = @()
foreach ($a in $args) {
    if ($a -eq "-Cli" -or $a -eq "--cli") { $cliMode = $true }
    else { $forward += $a }
}

# ---------- 2. 选择 Python ----------
$python = $null
foreach ($cand in @("$root\.venv\Scripts\python.exe", "python", "py")) {
    try {
        & $cand --version *> $null
        if ($LASTEXITCODE -eq 0) { $python = $cand; break }
    } catch { }
}
if (-not $python) {
    Write-Host "错误：未找到 Python，请先安装 Python 3.10+ 并加入 PATH。" -ForegroundColor Red
    exit 1
}

# ---------- 3. 让工作区内的 .pylibs（如存在）参与导入 ----------
if (Test-Path "$root\.pylibs") {
    $env:PYTHONPATH = "$root\.pylibs"
}

# ---------- 4. 检查 FFmpeg ----------
if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue) -and -not $env:VWC_FFMPEG_DIR) {
    Write-Host "警告：PATH 中未找到 ffmpeg。请安装 FFmpeg 或设置 VWC_FFMPEG_DIR 指向其目录。" -ForegroundColor Yellow
}

# ---------- 5. 启动 ----------
if ($cliMode) {
    & $python -m app.main --cli @forward
} else {
    & $python -m app.main @forward
}
exit $LASTEXITCODE

# ============================================================
#  把 dist 里的发布包压成可上传的 zip
#
#  用法（在本项目根目录）：
#      powershell -ExecutionPolicy Bypass -File tools\make_release_zip.ps1
#      powershell -ExecutionPolicy Bypass -File tools\make_release_zip.ps1 -Dist "dist\视频去水印"
#
#  参数：
#      -Dist      要打包的目录（默认 dist\视频去水印）
#      -OutDir    输出目录（默认 releases\）
#      -Force     超过 GitHub 单文件上限时仍然压缩（默认只提示不压）
#
#  为什么需要这个脚本
#  ------------------
#  GitHub Release 单个文件上限 2 GB。完整版（内置 CUDA）实测 2.4 GB，
#  直接压会得到一个传不上去的 zip。脚本会先量体积，超限时给出三条可走的路：
#     A. 构建 lite 包（WITH_CUDA=0，约 750 MB）用于 Release；
#     B. 装 7-Zip 后分卷压缩（.001/.002），用户解压第一个卷即可；
#     C. 完整包放网盘，Release 里放说明 + 链接。
# ============================================================

param(
    [string]$Dist = "dist\视频去水印",
    [string]$OutDir = "releases",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot | Split-Path -Parent
Set-Location $root
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

$GITHUB_LIMIT_MB = 1900   # 留 100MB 余量（真实上限 2048MB）

if (-not (Test-Path $Dist)) {
    throw "找不到发布目录：$Dist`n请先打包：.\build_exe.ps1 -WithFfmpeg -WithOnnx -WithCuda"
}

# ---- 版本号（从 app/config.py 读，避免手写不同步）----
$version = "0.0.0"
$cfg = Join-Path $root "app\config.py"
if (Test-Path $cfg) {
    $m = Select-String -Path $cfg -Pattern 'APP_VERSION\s*=\s*"([\d.]+)"' | Select-Object -First 1
    if ($m) { $version = $m.Matches[0].Groups[1].Value }
}

$leaf = Split-Path $Dist -Leaf
$name = "video-watermark-cleaner_v${version}_win64"
$zip = Join-Path $OutDir "$name.zip"

$sizeBytes = (Get-ChildItem -LiteralPath $Dist -Recurse -File | Measure-Object Length -Sum).Sum
$sizeMB = [math]::Round($sizeBytes / 1MB, 1)
Write-Host "发布目录 : $Dist"
Write-Host "版本     : $version"
Write-Host ("体积     : {0:N1} MB" -f $sizeMB)

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# ---- 7-Zip 分卷（如果装了）----
function Get-SevenZip {
    foreach ($p in @("$env:ProgramFiles\7-Zip\7z.exe", "${env:ProgramFiles(x86)}\7-Zip\7z.exe", "7z.exe")) {
        if ($p -eq "7z.exe") {
            $c = Get-Command 7z.exe -ErrorAction SilentlyContinue
            if ($c) { return $c.Source }
        } elseif (Test-Path $p) { return $p }
    }
    return $null
}

if ($sizeMB -gt $GITHUB_LIMIT_MB) {
    $sevenZip = Get-SevenZip
    if ($sevenZip) {
        $volMB = 1500
        Write-Host "`n体积超过 GitHub 单文件上限，改用 7-Zip 分卷（每卷 ${volMB}MB）..." -ForegroundColor Yellow
        $archive = Join-Path $OutDir "$name.7z"
        & $sevenZip a -t7z "-v${volMB}m" $archive (Join-Path $Dist "*") | Out-Null
        if ($LASTEXITCODE -ne 0) { throw "7-Zip 压缩失败（exit=$LASTEXITCODE）" }
        Write-Host "`n已生成分卷：" -ForegroundColor Green
        Get-ChildItem $OutDir -Filter "$name.7z*" | ForEach-Object {
            Write-Host ("  {0,-45} {1,8:N1} MB" -f $_.Name, ($_.Length / 1MB))
        }
        Write-Host @"

上传方法：
  1. 把所有分卷 .7z.001/.002/... 一起传到 GitHub Release；
  2. 说明里写清楚：下载全部卷后，用 7-Zip 右键第一卷解压。
"@
        exit 0
    }

    if (-not $Force) {
        Write-Host @"

体积超过 GitHub 单文件上限（2GB），**没有直接压缩**。

三条可走的路：
  A.（推荐）构建 lite 包用于 Release：
       `$env:WITH_CUDA=0; .\build_exe.ps1 -WithFfmpeg -WithOnnx -SkipTests
     体积约 750 MB，一台没有 CUDA 的机器也能跑（LaMa 回落 CPU）。
     完整 GPU 版另放网盘，或作为第二个 Release 资产分卷上传。

  B. 安装 7-Zip（https://7-zip.org/）后重跑本脚本 —— 会自动分卷 .001/.002。

  C. 把完整包放网盘，Release 里只放说明和下载链接。

确认要强行压成一个 zip（大概率传不上去）时，加 -Force。
"@ -ForegroundColor Yellow
        exit 2
    }
}

# ---- 单文件压缩（.NET ZipFile，支持 Zip64）----
Write-Host "`n正在压缩 → $zip ..." -ForegroundColor Cyan
if (Test-Path $zip) { Remove-Item $zip -Force }

Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory(
    (Resolve-Path $Dist).Path,
    (Join-Path (Resolve-Path $OutDir).Path "$name.zip"),
    [System.IO.Compression.CompressionLevel]::Optimal,
    $true   # 把 $Dist 目录本身作为 zip 根目录
)

$zipMB = [math]::Round((Get-Item $zip).Length / 1MB, 1)
Write-Host ("已生成：{0}（{1:N1} MB）" -f $zip, $zipMB) -ForegroundColor Green

if ($zipMB -gt $GITHUB_LIMIT_MB) {
    Write-Host "`n注意：压缩后仍超过 2GB，GitHub Release 可能拒绝。建议按上面的方案 A/B/C 处理。" -ForegroundColor Yellow
    exit 3
}

Write-Host @"

下一步：
  1. GitHub 仓库页 → Releases → Draft a new release
  2. Tag 填 v$version，标题写「视频去水印 v$version」
  3. 把 $name.zip 拖进 Assets，Publish release
  4. （可选）命令行：gh release create v$version "$zip" --title "视频去水印 v$version"
"@

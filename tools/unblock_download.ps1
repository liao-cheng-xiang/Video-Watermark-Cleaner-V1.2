# ============================================================
#  解除“来自 Internet”锁定 + 校验 SHA256
#
#  为什么需要
#  ----------
#  从 GitHub / 网盘下载的 zip 会被 Windows 打上 Zone.Identifier
#  （俗称 MOTW）。带这个标记的 exe 一运行就会触发 SmartScreen
#  “Windows 已保护你的电脑”，哪怕文件本身完全正常。
#  解压出来的文件会继承标记，所以 zip 和目录都要处理。
#
#  用法：
#     powershell -ExecutionPolicy Bypass -File tools\unblock_download.ps1 -Path ".\视频去水印_v1.1.0_win64.zip"
#     powershell -ExecutionPolicy Bypass -File tools\unblock_download.ps1 -Path ".\视频去水印" -Recurse
#     powershell ... -Path zip -ExpectedHash 3EE119...
#
#  注意：解除锁定只影响“这是下载来的文件”这一标记，不代表文件安全；
#        请始终用 SHA256 或签名确认来源。
# ============================================================

param(
    [Parameter(Mandatory = $true)]
    [string]$Path,

    # 可选的期望 SHA256；给了就会比对，不一致直接报错退出
    [string]$ExpectedHash = ""
)

$ErrorActionPreference = "Stop"
try { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8 } catch { }

if (-not (Test-Path -LiteralPath $Path)) {
    throw "路径不存在：$Path"
}
$target = (Resolve-Path -LiteralPath $Path).Path
Write-Host "目标：$target"

# ---- 1. 解除锁定 ----
$removed = 0
if (Test-Path -LiteralPath $target -PathType Container) {
    $files = Get-ChildItem -LiteralPath $target -Recurse -File -ErrorAction SilentlyContinue
    foreach ($f in $files) { Unblock-File -LiteralPath $f.FullName -ErrorAction SilentlyContinue; $removed++ }
    Write-Host "已处理目录内 $removed 个文件（解除“来自 Internet”标记）"
} else {
    # 先看有没有 Zone.Identifier 流，便于给出准确提示
    $hadMotw = $false
    try {
        $streams = Get-Item -LiteralPath $target -Stream * -ErrorAction SilentlyContinue
        $hadMotw = [bool]($streams | Where-Object { $_.Stream -eq "Zone.Identifier" })
    } catch { }
    Unblock-File -LiteralPath $target -ErrorAction SilentlyContinue
    if ($hadMotw) { Write-Host "已解除锁定（原本带有 Zone.Identifier 标记）" }
    else { Write-Host "该文件没有“来自 Internet”标记（若仍弹 SmartScreen，是未签名/无信誉导致的）" }
}

# ---- 2. 校验 SHA256 ----
if (-not (Test-Path -LiteralPath $target -PathType Container)) {
    $hash = (Get-FileHash -LiteralPath $target -Algorithm SHA256).Hash
    Write-Host "SHA256：$hash"
    if ($ExpectedHash) {
        $expect = ($ExpectedHash -replace '\s', '').ToUpperInvariant()
        if ($hash -ne $expect) {
            throw "哈希不一致！期望 $expect，实际 $hash。文件可能损坏或被替换。"
        }
        Write-Host "哈希校验通过 ✓" -ForegroundColor Green
    }
}

# ---- 3. 下一步提示 ----
if ($target -like "*.zip") {
    Write-Host @"

下一步：
  1. 右键 zip → 全部解压缩（不要直接在压缩包里双击 exe）；
  2. 解压后再对本目录跑一次本脚本：-Path ".\视频去水印"；
  3. 双击 视频去水印.exe；若仍提示“Windows 已保护你的电脑”：
       点「更多信息」→「仍要运行」。
"@
}

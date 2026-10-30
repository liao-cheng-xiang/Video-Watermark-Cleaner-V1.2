# 视频去水印 v1.2.0

> Windows 10/11 · 本地运行 · 仅用于处理你拥有版权或已获授权的视频/图片。
> Local, offline tool for content you own or are authorized to edit.

## 新增

- **界面语言切换（中文 / English）**：菜单「设置 → 语言 / Language」，
  即时生效、无需重启，选择会被记住。
  - 覆盖：菜单、分组标题、按钮、下拉框、表单标签、状态栏、画布提示、
    合规声明与「关于」对话框；
  - 处理日志（引擎输出）仍为中文，本版未翻译。
- **安全提示文档**：SmartScreen「Windows 已保护你的电脑」与杀毒软件误报的
  处理方法（中英双语，见 README §9.1/§9.2 与 `使用说明.txt`）。

## 改进

- lite 包不再携带 185 MB 无用的 CUDA provider DLL，启动日志里不再出现
  `EP Error`；包体 989 MB，zip 约 486 MB。
- 随包的 `README.md`、`使用说明.txt`、`先读我.txt` 全部中英双语。
- 版本号 1.1.0 → 1.2.0；首次启动会重新显示一次合规声明（属正常）。

## English summary

- **UI language switch (中文 / English)**: *Settings → Language*, applied instantly
  and remembered. Menus, buttons, labels, combos, status bar, canvas hints, the
  compliance dialog and About are translated; engine log lines remain Chinese.
- **Security notice**: how to handle SmartScreen *"Windows protected your PC"* and
  antivirus false positives (see README §9.2).
- Lite build no longer ships an unusable 185 MB CUDA provider DLL (no more
  `EP Error` in the log); package 989 MB, zip ~486 MB.
- Documentation shipped in both Chinese and English.

## 安全 / Security

未签名；首次运行如提示 SmartScreen，请点「更多信息 → 仍要运行」。
Unsigned build: if SmartScreen warns, click **More info → Run anyway**.
校验：对比 Release 页面公布的 SHA256（`Get-FileHash … -Algorithm SHA256`）。

## 校验 / Checksum

```
video-watermark-cleaner_v1.2.0_win64.zip
SHA-256  2E0D87DDE97CD83EC9AF6EAF53C992726CBE8C469615195D1F11D0694043C166
大小     485.8 MB
```


## 反馈 / Feedback

- 邮箱 / Email：**2481934861@qq.com**
- Issue 请附：版本号、Windows 版本、素材编码/分辨率/帧率、日志报错原文

# 视频去水印 v1.3.0

> Windows 10/11 · 本地运行 · 仅用于处理你拥有版权或已获授权的视频/图片。
> Local, offline tool for content you own or are authorized to edit.

## 全新外观：Apple / macOS 风格

- **无边框圆角窗口**：左上角红黄绿交通灯（悬停显示符号）、居中标题、圆角外壳与柔和阴影；
  双击标题栏缩放，四边/四角可拉伸（通过 Windows `WM_NCHITTEST` 原生命中测试）。
- **macOS「系统设置」式布局**：浅灰底 `#F5F5F7` 上浮着白色 12px 圆角分组卡片，
  小标题位于卡片上方；内容区滚动时只滚卡片，底部「执行」卡片固定不动。
- **系统蓝强调色 `#007AFF`**：主按钮、选中的下拉项/列表项、勾选框、滑块已填充部分、进度条统一使用。
- **深色圆角预览画布**：类似 QuickTime；白色胶囊播放控制条（蓝色播放键、细滑块、等宽时间码）。
- **重绘的控件**：蓝色勾选框带白色对勾、细线 chevron 下拉/微调箭头、无边框列表与输入框、
  细窄浮层滚动条、深色等宽日志控制台（类似 Xcode 控制台）。
- **菜单收进标题栏 ⋯**：移除窗口内原生菜单栏；打开视频/图片、输出位置、语言、合规声明、
  日志目录、关于、退出都在右上角 ⋯ 菜单里，快捷键 `Ctrl+O` / `Ctrl+Shift+O` 保持不变。
- **中英双语界面继续生效**：切换语言后标题栏、菜单、卡片标题、控件文案同步切换（处理日志仍为中文）。

## 兼容性

- 修复算法、处理管线、命令行参数均未改动。
- 主题代码：`app/ui/theme.py`（配色/QSS）；窗口外框：`app/ui/chrome.py`（交通灯/阴影/拖动/命中测试）。
- 界面图标资源：`assets/ui/*.svg`（随包分发）。

## English summary

- **New Apple / macOS-style UI**: frameless rounded window, traffic lights, centered title,
  soft shadow; native edge-resize hit testing; double-click title bar to zoom.
- **System Settings-like layout**: white rounded cards on `#F5F5F7`, floating dark rounded
  preview canvas, white pill transport bar, `#007AFF` accent, redrawn checkboxes/chevrons/
  sliders/progress bars/thin scrollbars and a dark console-style log view.
- **Menus move into the title-bar ⋯ button**; shortcuts stay the same.
- Chinese / English switching still works across the new UI (processing logs remain Chinese).
- No changes to processing algorithms, pipeline or CLI flags.

## 校验 / Checksum

```
video-watermark-cleaner_v1.3.0_win64.zip
SHA-256  2F4CADF97E30068A2A7C973519C91032D8BF99EA4424C07B51CF2404FC175154
大小     485.9 MB
```

## 反馈 / Feedback

- 邮箱 / Email：**2481934861@qq.com**
- Issue 反馈请附：版本号、Windows 版本、素材编码/分辨率/帧率、日志报错原文

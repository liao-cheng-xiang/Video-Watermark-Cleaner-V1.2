# 视频去水印 v1.4.0

> Windows 10/11 · 本地运行 · 仅用于处理你拥有版权或已获授权的视频/图片。
> Local, offline tool for content you own or are authorized to edit.

## 新增：Apple 风格交互动效

全部使用 Qt 原生 `QPropertyAnimation` + `OutCubic` 缓动，时长 90–360ms，克制、不拖沓：

| 交互 | 动效 |
|---|---|
| 窗口首次显示 | 整窗淡入（约 320ms） |
| 任意按钮 / 复选框按下 | 轻微变暗（90ms），松开 170ms 回弹 |
| 标题栏红黄绿交通灯悬停 | 圆点轻微放大，符号随悬停渐显 |
| 进度条 | 数值平滑过渡，不跳变（主进度条 + 批量队列） |
| 右侧设置面板滚轮 | 平滑惯性滚动，不再是整格瞬移 |
| 标题栏 `⋯` 菜单 / 语言子菜单 | 弹出淡入 |
| 模式徽标（视频/图片/未载入） | 文案切换时淡入 |
| 预览画布 | 首次出图从暗到亮淡入；新建 / 选中水印区域时外圈高亮扩散淡出 |
| 合规声明弹窗 | 出现淡入 |

说明：

- 所有动画都只是表现层，不改变任何处理结果、参数或流程；窗口缩放、四边拉伸仍由系统原生完成。
- 测试或截图可用环境变量 `VWC_DISABLE_ANIMATIONS=1` 一键关闭全部动效，控件立即更新。
- 代码位置：`app/ui/motion.py`（通用动效组件）、`app/ui/chrome.py`（交通灯悬停动画）、
  `app/ui/video_canvas.py`（画布出图 / 选区高亮）。

## English summary

- **New interaction motion (Apple style)**: window fade-in, button press dim/release feedback,
  animated traffic-light hover, smoothly interpolated progress bars, inertial smooth scrolling
  in the settings panel, fading menus, fading mode badge, first-frame fade-in and a
  pulse highlight when a watermark region is created or selected, plus a fading compliance dialog.
- Built entirely with `QPropertyAnimation` (OutCubic, 90–360ms). Set
  `VWC_DISABLE_ANIMATIONS=1` to disable all motion for tests or screenshots.
- Presentation only: no changes to processing results, parameters or CLI.

## 校验 / Checksum

```
video-watermark-cleaner_v1.4.0_win64.zip
SHA-256  2450FCAC76CB46B0375D7E493ACC718B5678C810ECB4AD267E25E9D347565701
大小     485.9 MB
```

## 反馈 / Feedback

- 邮箱 / Email：**2481934861@qq.com**
- Issue 反馈请附：版本号、Windows 版本、素材编码/分辨率/帧率、日志报错原文

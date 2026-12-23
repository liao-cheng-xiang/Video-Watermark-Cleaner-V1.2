"""使用须知 / 合规声明对话框。

本工具的技术能力是中性的：修复画面区域。请把它用在你有权处理的素材上。
首次启动必须确认，确认结果记录在 QSettings 中。
"""

from __future__ import annotations

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDialogButtonBox,
    QTextBrowser,
    QVBoxLayout,
)

from ..config import APP_ID, APP_NAME_CN, APP_VERSION, ORG_NAME
from . import i18n, motion

COMPLIANCE_HTML_ZH = f"""
<h3>使用须知与合规声明</h3>
<p><b>{APP_NAME_CN} v{APP_VERSION}</b> 是一个本地视频画面修复工具，
用于移除<b>你自己拥有版权或已获得明确授权</b>的视频中的水印、台标、时间戳等叠加元素。</p>

<p><b>你可以用它：</b></p>
<ul>
  <li>去除自己拍摄/制作视频时添加的 LOGO、时间戳、测试水印；</li>
  <li>清理自己购买的、已获授权素材上的标识（授权允许修改时）；</li>
  <li>修复监控/行车记录等自有素材上的叠加文字；</li>
  <li>教学、研究、算法验证等合法用途。</li>
</ul>

<p><b style="color:#c0392b;">请勿用于：</b></p>
<ul>
  <li>去除他人作品的版权水印、作者署名、来源标识；</li>
  <li>规避视频平台的内容识别、版权保护或审核机制；</li>
  <li>二次传播、售卖或冒充他人作品；</li>
  <li>任何违反当地法律法规或平台服务条款的行为。</li>
</ul>

<p>本工具完全在本地运行，<b>不上传任何视频数据</b>，不收集任何个人信息，
也不提供任何在线下载、破解或平台规避功能。</p>

<p>使用者需自行确保对处理素材拥有合法权利，并自行承担因不当使用产生的一切法律责任。</p>
"""

COMPLIANCE_HTML_EN = f"""
<h3>Usage Notice &amp; Compliance</h3>
<p><b>Video Watermark Cleaner v{APP_VERSION}</b> is a local repair tool for video and
image frames. Use it only on content that <b>you own or are explicitly authorized
to edit</b>.</p>

<p><b>You may use it to:</b></p>
<ul>
  <li>remove logos, timestamps or test watermarks you added to your own footage;</li>
  <li>clean marks on assets you purchased, when the license allows modification;</li>
  <li>repair overlay text on footage from your own cameras or dashcams;</li>
  <li>teach, research and validate algorithms.</li>
</ul>

<p><b style="color:#c0392b;">Do not use it to:</b></p>
<ul>
  <li>remove copyright watermarks, attribution or source marks from others' work;</li>
  <li>evade platform content recognition, copyright protection or moderation;</li>
  <li>resell, redistribute or misrepresent someone else's work;</li>
  <li>violate any applicable law or platform terms of service.</li>
</ul>

<p>Everything runs locally: <b>no video data is uploaded</b>, no personal data is
collected, and no online downloading, cracking or evasion features are provided.</p>

<p>You are responsible for ensuring you have the rights to the material you process,
and for any consequences of misuse.</p>
"""


def compliance_html() -> str:
    return COMPLIANCE_HTML_EN if i18n.get_language() == "en" else COMPLIANCE_HTML_ZH


class ComplianceDialog(QDialog):
    """首次启动的使用须知确认框。"""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(i18n.tr("使用须知与合规声明"))
        self.setMinimumSize(560, 520)

        layout = QVBoxLayout(self)
        browser = QTextBrowser(self)
        browser.setHtml(compliance_html())
        browser.setOpenExternalLinks(True)
        layout.addWidget(browser)

        self.check = QCheckBox(
            i18n.tr("我已阅读并同意：仅将本工具用于我拥有版权或已获授权的视频")
        )
        layout.addWidget(self.check)

        buttons = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel, self)
        self._ok = buttons.button(QDialogButtonBox.Ok)
        self._ok.setText(i18n.tr("同意并继续"))
        self._ok.setEnabled(False)
        buttons.button(QDialogButtonBox.Cancel).setText(i18n.tr("退出"))
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self.check.toggled.connect(self._ok.setEnabled)
        self.setWindowFlag(Qt.WindowContextHelpButtonHint, False)

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._fade_anim = motion.fade_in_window(self, motion.DUR_MED)

    @staticmethod
    def ensure_accepted(parent=None) -> bool:
        """已确认过则直接返回 True；否则弹窗询问。"""
        settings = QSettings(ORG_NAME, APP_ID)
        if settings.value("compliance/accepted", "false") == "true":
            return True

        dlg = ComplianceDialog(parent)
        if dlg.exec() == QDialog.Accepted and dlg.check.isChecked():
            settings.setValue("compliance/accepted", "true")
            settings.setValue("compliance/accepted_version", APP_VERSION)
            return True
        return False

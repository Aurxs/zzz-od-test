"""委托助手对话正反例、前后台和模式切换。"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from one_dragon.base.matcher.ocr.onnx_ocr_matcher import OnnxOcrMatcher, OnnxOcrParam
from one_dragon.base.matcher.template_matcher import TemplateMatcher
from one_dragon.base.screen.profile_screen_context import ProfileScreenContext
from one_dragon.base.screen.template_loader import TemplateLoader
from one_dragon.utils import cv2_utils
from zzz_od.operation.gamepad import commission_assistant as assistant


def test_dialog_markers_and_menu_negative() -> None:
    ocr = OnnxOcrMatcher(OnnxOcrParam(use_gpu=False, det_limit_side_len=1920))
    assert ocr.init_model()
    loader = ProfileScreenContext()
    loader.reload()
    ctx = SimpleNamespace(ocr=ocr, screen_loader=loader, tm=TemplateMatcher(TemplateLoader()))
    root = Path(__file__).resolve().parents[3] / 'screens'
    try:
        for file, expected in (
            ('咖啡店/ios_tinmaster_dialog.webp', ['请来一杯汀曼特调！', '请来一杯浓缩咖啡！', '暂时不用']),
            ('迷失之地-大世界/ios_dialog_short.webp', []),
            ('迷失之地-大世界/ios_dialog_ellipsis.webp', ['我是独立调查员.', '拜托，只是兼职委托…']),
        ):
            image = cv2_utils.read_image(str(root / file))
            result = assistant.read_dialog(ctx, image)
            assert result is not None and result[1] == expected
        image = cv2_utils.read_image(str(root / '迷失之地-通用选择/ios_quantity_not_dialog.webp'))
        assert assistant.read_dialog(ctx, image) is None
    finally:
        ocr.cleanup()


def test_battle_waits_for_guard_then_closes_on_mode_change(monkeypatch: pytest.MonkeyPatch) -> None:
    app = Mock(run_mode=1, last_screenshot_time=10.)
    app.config.pause_in_background = False
    app.config.dialog_click_interval = 0.5
    app.config.sleep_after_empty_screen = 0.1
    app.ctx.macos_config.menu_action_interval_ms = 300
    battle = Mock()
    battle.update.side_effect = [False, True]
    monkeypatch.setattr(assistant, 'MacBattleAssistantSession', Mock(return_value=battle))
    monkeypatch.setattr(assistant, 'read_dialog', Mock(return_value=None))
    session = assistant.MacCommissionSession(app)
    session.tick()
    app.ctx.auto_battle_context.check_battle_state.assert_not_called()
    session.tick()
    app.ctx.auto_battle_context.check_battle_state.assert_called_once()
    app.run_mode = 0
    session.tick()
    session.close()
    battle.close.assert_called_once()
    app.ctx.controller.btn_tap.assert_not_called()


def test_background_and_stale_frame_never_advance(monkeypatch: pytest.MonkeyPatch) -> None:
    app = Mock(run_mode=0, last_screenshot_time=10.)
    app.config.pause_in_background = True
    app.config.story_mode = '自动点击'
    app.config.dialog_click_interval = 0.5
    app.ctx.macos_config.menu_action_interval_ms = 300
    monkeypatch.setattr(assistant, 'foreground_game', Mock(side_effect=[False, True, True]))
    monkeypatch.setattr(assistant, 'read_dialog', Mock(return_value=('台词', [])))
    session = assistant.MacCommissionSession(app)
    session.tick()
    app.ctx.controller.btn_tap.assert_not_called()
    session.tick()
    session.last_action = 0
    session.tick()
    app.ctx.controller.btn_tap.assert_called_once_with('south')


def test_macos_mode_buttons_use_application_events(monkeypatch: pytest.MonkeyPatch) -> None:
    from PySide6.QtWidgets import QApplication
    from qfluentwidgets import PushButton

    from zzz_od.application.commission_assistant.commission_assistant_const import (
        MAC_MODE_EVENT,
    )
    from zzz_od.gui.view.game_assistant import commission_assistant_interface as gui

    qapp = QApplication.instance() or QApplication([])
    monkeypatch.setattr(gui, "sys", SimpleNamespace(platform="darwin"))
    panel = SimpleNamespace(ctx=Mock())
    content = gui.CommissionAssistantRunInterface.get_widget_at_top(panel)
    for i, text in enumerate(('普通对话', '自动闪避', '自动战斗')):
        button = next(b for b in content.findChildren(PushButton) if b.text() == text)
        button.click()
        panel.ctx.dispatch_event.assert_called_with(MAC_MODE_EVENT, i)
    content.close()
    qapp.processEvents()

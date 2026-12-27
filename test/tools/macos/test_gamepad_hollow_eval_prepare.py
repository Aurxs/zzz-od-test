"""核对固定难度与出战准备的手柄操作。"""

from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest

from zzz_od.operation.gamepad.hollow_eval_speed import (
    GamepadHollowEvalDeploy,
    GamepadHollowEvalPrepare,
)


def test_prepare_moves_to_fixed_mission_and_stops_without_deploying() -> None:
    op = GamepadHollowEvalPrepare(SimpleNamespace(controller=Mock()))
    op._after_round_wait = Mock()
    op._is_ready = Mock(return_value=False)
    op._selected_mission = Mock(side_effect=[
        '施工废墟-核心', '施工废墟-腹地', '施工废墟-内部', '施工废墟-内部',
    ])
    op.save_screenshot = Mock(return_value='出战准备页')
    for _ in range(4):
        assert not op.prepare().is_success
    op._is_ready.return_value = True
    result = op.prepare()
    assert result.is_success
    assert result.data == {'screenshot': '出战准备页'}
    assert op.ctx.controller.btn_tap.call_args_list == [call('dpad_up'), call('dpad_up'), call('start')]


def test_unknown_preparation_origin_cannot_trigger_deploy() -> None:
    op = GamepadHollowEvalPrepare(SimpleNamespace(controller=Mock()))
    op._after_round_wait = Mock()
    op.transport._at_hollow_hub = Mock(return_value=False)
    op._zone_screen = Mock(return_value=False)
    op._selected_mission = Mock(return_value=None)
    op._is_ready = Mock(return_value=True)
    assert op.reach().is_fail
    assert not op.prepare().is_success
    op.ctx.controller.btn_tap.assert_not_called()


def test_deploy_from_known_ready_sends_start_once_and_requires_board() -> None:
    op = GamepadHollowEvalDeploy(SimpleNamespace(controller=Mock()))
    op._after_round_wait = Mock()
    op._is_ready = Mock(return_value=True)
    op.navigation._read_area = Mock(return_value=None)
    op.save_screenshot = Mock(return_value='已确认局内')
    assert not op.deploy().is_success
    assert not op.deploy().is_success
    op.ctx.controller.btn_tap.assert_called_once_with('start')
    op.navigation._read_area.side_effect = lambda _, area: (
        (None, {'请领取鸣徽': object(), 'A': object(), '选择': object()}) if area == '手柄-速刷鸣徽' else None
    )
    assert op.deploy().data == {'screenshot': '已确认局内'}


def test_resume_only_accepts_the_fixed_ongoing_mission_and_confirmation_focus() -> None:
    op = GamepadHollowEvalDeploy(SimpleNamespace(controller=Mock()))
    op._after_round_wait = Mock()
    op._resume_prompt = Mock(side_effect=[(False, True), (True, False), (True, True)])
    assert op.deploy().is_fail
    assert not op.deploy().is_success
    op.ctx.controller.btn_tap.assert_not_called()
    assert not op.deploy().is_success
    op.ctx.controller.btn_tap.assert_called_once_with('south')


def test_missing_download_does_not_confirm_or_resume() -> None:
    """资源缺失时两个入口都要停止，不误确认。"""
    op = GamepadHollowEvalPrepare(SimpleNamespace(controller=Mock()))
    op._after_round_wait = Mock()
    op.last_screenshot = Mock()
    op.ctx.ocr = Mock()
    op.ctx.ocr.run_ocr.return_value = {}
    words = dict.fromkeys(['资源下载', '缺少相关资源，', '下载对应资源后才能继续。', '是否下载？', '取消', '确定'])
    op.navigation._read_area = Mock(return_value=(None, words))
    for node in (op.reach, op.prepare):
        result = node()
        assert result.is_fail and '缺少游戏资源' in result.status
    op.ctx.controller.btn_tap.assert_not_called()
    del words['资源下载']
    assert not op._resource_prompt()


def test_download_requires_unique_cancel_focus(monkeypatch: pytest.MonkeyPatch) -> None:
    """确定高亮只能移焦，双焦点不得确认，取消高亮仅提交一次。"""
    from zzz_od.operation.gamepad import hollow_eval_speed as speed

    ctx = SimpleNamespace(controller=Mock(), ocr=Mock())
    ctx.ocr.run_ocr.return_value = {'A选择': []}
    op = GamepadHollowEvalPrepare(ctx)
    op._after_round_wait = Mock()
    op.last_screenshot = Mock()
    words = {}
    for name in ('取消', '确定'):
        matches = Mock()
        matches.__len__ = Mock(return_value=1)
        matches.max.rect = name
        words[name] = matches
    op.navigation._read_area = Mock(return_value=(None, words))
    highlighted = {'确定'}
    monkeypatch.setattr(speed, 'has_filled_highlight', lambda image, rect, color: rect in highlighted)
    op._missing_resources()
    highlighted.add('取消')
    op._missing_resources()
    ctx.controller.btn_tap.assert_called_once_with('dpad_left')
    highlighted.remove('确定')
    op._missing_resources()
    op._missing_resources()
    assert ctx.controller.btn_tap.call_args_list == [call('dpad_left'), call('south')]


def test_authorized_download_confirms_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """只在明确授权且确定高亮时触发一次下载。"""
    from zzz_od.operation.gamepad import hollow_eval_speed as speed

    ctx = SimpleNamespace(controller=Mock(), ocr=Mock())
    ctx.ocr.run_ocr.return_value = {'A': [], '选择': []}
    op = GamepadHollowEvalPrepare(ctx, allow_resource_download=True)
    op._after_round_wait = Mock()
    op.last_screenshot = Mock()
    words = {}
    for name in ('取消', '确定'):
        matches = Mock()
        matches.__len__ = Mock(return_value=1)
        matches.max.rect = name
        words[name] = matches
    op.navigation._read_area = Mock(return_value=(None, words))
    monkeypatch.setattr(speed, 'has_filled_highlight', lambda image, rect, color: rect == '确定')
    op._missing_resources()
    op._missing_resources()
    ctx.controller.btn_tap.assert_called_once_with('south')

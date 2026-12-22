"""离线验证手柄地图焦点恢复与周纪进度识别。"""

from types import SimpleNamespace
from unittest.mock import Mock, call

import numpy as np
import pytest

from one_dragon.base.geometry.rectangle import Rect
from one_dragon.base.matcher.match_result import MatchResult, MatchResultList
from zzz_od.operation.gamepad.rewards_weekly import GamepadRiduWeekly
from zzz_od.operation.gamepad.transport import GamepadTransport


def test_retry_region_entry_after_focus_returns(monkeypatch: pytest.MonkeyPatch) -> None:
    """区域焦点未变化时不连按，移开并选回目标后只再按一次 A。"""
    operation = GamepadTransport(SimpleNamespace(controller=Mock(), run_context=Mock()), '澄辉坪', '阿朔')
    target = Rect(640, 100, 1250, 360)
    other = Rect(1260, 100, 1870, 360)
    frames = iter([target, target, target, other, target, target])
    names = {'澄辉坪': [Rect(1080, 310, 1180, 335)], '六分街': [Rect(1750, 310, 1820, 335)]}
    monkeypatch.setattr(operation, '_focus', lambda point: None if point else (next(frames), {}))
    monkeypatch.setattr(operation, '_text_rects', lambda _, name: names.get(name, []))
    monkeypatch.setattr(operation, '_teleport_dialog', lambda: False)
    monkeypatch.setattr(operation, '_after_round_wait', Mock())
    monkeypatch.setattr('zzz_od.operation.gamepad.transport.monotonic', Mock(side_effect=[1, 5]))
    for _ in range(6):
        assert not operation.choose_area().is_success
    assert operation.ctx.controller.btn_tap.call_args_list == [
        call('south'), call('dpad_right'), call('dpad_left'), call('south'),
    ]


def test_left_scroll_checks_each_known_trailing_point(monkeypatch: pytest.MonkeyPatch) -> None:
    """已确认在目标后面的卡片只触发一次左移，目标前面或未知地点停止。"""
    operation = GamepadTransport(SimpleNamespace(controller=Mock(), run_context=Mock()), '澄辉坪', '阿朔')
    frame = Rect(900, 0, 1190, 131)
    focused_name = '镇风地'

    def focused_point(point: bool) -> tuple[Rect, dict[str, MatchResultList]]:
        assert point
        matches = MatchResultList()
        matches.append(MatchResult(1, 1000, 98, 80, 24))
        return frame, {focused_name: matches}

    monkeypatch.setattr(operation, '_focus', focused_point)
    monkeypatch.setattr(operation, '_after_round_wait', Mock())
    assert not operation.choose_point().is_success
    assert not operation.choose_point().is_success
    focused_name = '饮茶仙'
    assert not operation.choose_point().is_success
    focused_name = '随便观'
    assert operation.choose_point().is_fail
    focused_name = '未确认地点'
    assert operation.choose_point().is_fail
    assert operation.ctx.controller.btn_tap.call_args_list == [call('dpad_left'), call('dpad_left')]


def test_weekly_tight_progress_requires_two_reads() -> None:
    """纵向放大的进度框须两次读为未完成，单次命中不能动用领奖输入。"""
    ocr = Mock()
    operation = GamepadRiduWeekly(SimpleNamespace(controller=Mock(), ocr=ocr, run_context=Mock()))
    cell = np.full((200, 300, 3), 180, dtype=np.uint8)
    progress = np.full((40, 70, 3), 180, dtype=np.uint8)

    ocr.run_ocr_single_line.side_effect = ['2/4', '2/4']
    assert operation._confirmed_unfinished_progress(cell, ['214'], progress)
    assert [args.args[0].shape for args in ocr.run_ocr_single_line.call_args_list] == [
        (52, 70, 3), (52, 70, 3),
    ]
    ocr.run_ocr_single_line.side_effect = ['2/4', '2/2', '214']
    assert not operation._confirmed_unfinished_progress(cell, ['214'], progress)
    operation.ctx.controller.btn_tap.assert_not_called()


def test_known_later_region_page_backtracks_once_per_focus(monkeypatch: pytest.MonkeyPatch) -> None:
    """已观察到的后续城区页只左移一次；其他未知页不猜方向。"""
    operation = GamepadTransport(SimpleNamespace(controller=Mock(), run_context=Mock()), '澄辉坪', '阿朔')
    frame = Rect(1280, 580, 1910, 850)
    names = {'六分街': [Rect(500, 300, 620, 330)], '芭莱大厦前': [Rect(1720, 580, 1850, 610)],
             '野火镇': [Rect(1730, 810, 1870, 840)]}
    monkeypatch.setattr(operation, '_focus', lambda point: None if point else (frame, {}))
    monkeypatch.setattr(operation, '_text_rects', lambda _, name: names.get(name, []))
    monkeypatch.setattr(operation, '_teleport_dialog', lambda: False)
    monkeypatch.setattr(operation, '_after_round_wait', Mock())
    assert not operation.choose_area().is_success
    assert not operation.choose_area().is_success
    frame = Rect(640, 580, 1270, 850)
    assert not operation.choose_area().is_success
    names.pop('野火镇')
    assert operation.choose_area().is_fail
    assert operation.ctx.controller.btn_tap.call_args_list == [call('dpad_left'), call('dpad_left')]

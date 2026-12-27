"""核对固定业绩路线的领取、满额及继续规则。"""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from one_dragon.base.matcher.ocr.onnx_ocr_matcher import OnnxOcrMatcher, OnnxOcrParam
from one_dragon.base.matcher.template_matcher import TemplateMatcher
from one_dragon.base.operation.application_run_record import AppRunRecord
from one_dragon.base.operation.operation_base import OperationResult
from one_dragon.base.screen.profile_screen_context import ProfileScreenContext
from one_dragon.base.screen.template_loader import TemplateLoader
from one_dragon.utils import cv2_utils
from zzz_od.application.hollow_zero.hollow_eval_speed.hollow_eval_speed_app import (
    HollowEvalSpeedApp,
)
from zzz_od.operation.gamepad import hollow_eval_run
from zzz_od.operation.gamepad.hollow_eval_exit import GamepadHollowEvalFinish
from zzz_od.operation.gamepad.hollow_eval_receipt import (
    GamepadHollowEvalMeritReceipt,
    confirms_weekly_merit_cap,
)


@pytest.mark.parametrize(('texts', 'expected'), [
    (['本周零号业绩获取已达上限'], True),
    (['本周零号业绩 900/900'], True),
    (['本周零号业绩 900/900', '本周零号业绩 600/900'], False),
    (['业绩考察点空', '调查点数900/900', '若本周零号业绩获取已达上限'], False),
])
def test_cap_requires_explicit_receipt(texts: list[str], expected: bool) -> None:
    assert confirms_weekly_merit_cap(texts) is expected


def test_merit_icon_needs_positive_amount_in_the_same_slot() -> None:
    icon = SimpleNamespace(x=30, y=40, w=90, h=90, confidence=0.95)
    op = GamepadHollowEvalFinish(SimpleNamespace(tm=Mock()), {})
    op.ctx.tm.match_template.return_value.max = icon
    matching_line = SimpleNamespace(center=SimpleNamespace(x=61, y=153))
    next_slot = SimpleNamespace(center=SimpleNamespace(x=185, y=152))
    op.navigation._read_area = Mock(return_value=(None, {'50': [matching_line], '1110': [next_slot]}))
    assert op._read_settlement_merit() == (True, 50)
    op.navigation._read_area.return_value = (None, {'1110': [next_slot]})
    assert op._read_settlement_merit() == (False, None)


def test_positive_merit_starts_next_expedition_until_verified_weekly_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    app = object.__new__(HollowEvalSpeedApp)
    app.ctx = SimpleNamespace(run_context=SimpleNamespace(is_context_running=True))
    app._after_round_wait = Mock()
    record = SimpleNamespace(
        run_status_under_now=AppRunRecord.STATUS_WAIT, daily_run_times=0, update_status=Mock(),
        check_and_update_status=Mock(), is_finished_by_day=Mock(return_value=False),
    )
    record.update = Mock(side_effect=lambda name, value, save: setattr(record, name, value))
    app.run_record = record
    receipts = iter((
        {'merit_increase': 50, 'weekly_cap_confirmed': False},
        {'merit_increase': None, 'weekly_cap_confirmed': True, 'weekly_cap_screenshot': '周满回执'},
    ))
    child = Mock(return_value=SimpleNamespace(execute=lambda: OperationResult(
        True, GamepadHollowEvalFinish.STATUS_RETURNED, next(receipts),
    )))
    monkeypatch.setattr(sys, 'platform', 'darwin')
    monkeypatch.setattr(hollow_eval_run, 'GamepadHollowEvalRun', child)
    assert app.check_first_screen().is_success
    assert child.call_count == 2
    assert record.daily_run_times == 2 and record.no_eval_point


def test_actual_hollow_award_captures_30_and_sends_confirmation_once() -> None:
    path = Path(__file__).resolve().parents[3] / 'screens/零号空洞-事件/手柄-零号业绩获得.webp'
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    frame[376:848, 804:1115] = cv2_utils.read_image(str(path))
    screen_loader = ProfileScreenContext()
    screen_loader.reload()
    ocr = OnnxOcrMatcher(OnnxOcrParam(use_gpu=False))
    ctx = SimpleNamespace(screen_loader=screen_loader, tm=TemplateMatcher(TemplateLoader()), ocr=ocr, controller=Mock())
    op = GamepadHollowEvalMeritReceipt(ctx)
    op._after_round_wait = Mock()
    op.save_screenshot = Mock(return_value='当局业绩回执')
    op.last_screenshot = frame
    try:
        for _ in range(2):
            assert not op.try_confirm().is_fail
        assert op.pending == (30, '当局业绩回执')
        op.save_screenshot.assert_called_once_with(prefix='macos_hollow_eval_merit_award')
        ctx.controller.btn_tap.assert_called_once_with('south')
    finally:
        ocr.cleanup()


def test_exit_keeps_distinct_in_run_receipts_when_settlement_has_no_merit() -> None:
    op = GamepadHollowEvalFinish(SimpleNamespace(), {
        'screenshot': '停止点',
        'merit_receipts': [
            {'amount': 30, 'screenshot': '第一处'},
            {'amount': 30, 'screenshot': '第一处'},
            {'amount': 50, 'screenshot': '第二处'},
        ],
    })
    op._after_round_wait = Mock()
    op.save_screenshot = Mock(return_value='街区')
    op._settlement = '无业绩的终止结算'
    assert op._returned().data['merit_increase'] == 80


def test_licence_animation_retries_only_same_settlement_once() -> None:
    ctx = SimpleNamespace(controller=Mock(), ocr=Mock())
    ctx.ocr.run_ocr.return_value = {}
    op = GamepadHollowEvalFinish(ctx, {})
    op._after_round_wait = Mock()
    op.save_screenshot = Mock(return_value='结算')
    op._read_settlement_merit = Mock(return_value=(True, 150))
    op.navigation._read_area = Mock(side_effect=lambda screen, key: (None, {
        '手柄-速刷结算标题': {'施工废墟·内部': [], 'MISSION FAILED': []},
        '手柄-速刷结算进度': {'执照等级': [], '空洞层数': []},
        '手柄-速刷完成按键': {'B完成': []},
    }[key]))
    for ts in (10, 10, 11):
        op.last_screenshot_time = ts
        op._finish_settlement()
    ctx.controller.btn_tap.assert_called_once_with('east')
    op._read_settlement_merit.return_value = (True, 30)
    op.last_screenshot_time = 14
    op._finish_settlement()
    ctx.controller.btn_tap.assert_called_once()
    op._read_settlement_merit.return_value = (True, 150)
    for ts in (15, 20):
        op.last_screenshot_time = ts
        op._finish_settlement()
    assert [call.args for call in ctx.controller.btn_tap.call_args_list] == [('east',), ('east',)]


def test_unvisited_empty_point_requires_two_frames_and_locked_gate() -> None:
    from one_dragon.base.geometry.rectangle import Rect
    from zzz_od.hollow_zero.game_data.hollow_zero_event import HollowZeroEntry
    from zzz_od.hollow_zero.hollow_map.hollow_zero_map import (
        HollowZeroMap,
        HollowZeroMapNode,
    )
    from zzz_od.operation.gamepad.hollow_eval_board import GamepadHollowEvalStep

    domain = SimpleNamespace(level_info=SimpleNamespace(phase=1), had_been_entry=Mock(return_value=False))
    ctx = SimpleNamespace(controller=Mock(), tm=TemplateMatcher(TemplateLoader()), withered_domain=domain,
                          ocr=Mock(run_ocr=Mock(return_value={})))
    step = GamepadHollowEvalStep(ctx, stop_on_merit=True)
    step._after_round_wait = Mock()
    step.save_screenshot = Mock(return_value='空点')
    step.floor = 2
    nodes = [HollowZeroMapNode(Rect(*rect), HollowZeroEntry(name), confidence=.98) for name, rect in (
        ('0000-当前', (900, 803, 1021, 913)), ('0073-业绩考察点空', (1443, 325, 1570, 430)),
        ('0010-门扉禁闭-侵蚀', (1302, 450, 1426, 551)),
        ('0001-空白已通行', (1443, 450, 1570, 551)),
    )]
    board = HollowZeroMap(nodes, 0, {0: [], 1: [3], 2: [3], 3: [1, 2]})
    root = Path(__file__).resolve().parents[3] / 'screens/零号空洞-事件'
    step.last_screenshot = cv2_utils.read_image(str(root / '手柄-空考察点初见.webp'))
    step.last_screenshot_time = 1
    assert not step._merit_stop(board).is_success
    assert not step._merit_stop(board).is_success
    step.last_screenshot = cv2_utils.read_image(str(root / '手柄-空考察点复核.webp'))
    step.last_screenshot_time = 2
    result = step._merit_stop(board)
    assert result.is_success and result.data['empty_before_visit'] and not result.data['weekly_cap_screenshot']
    domain.had_been_entry.return_value = True
    assert not step._empty_behind_gate(board)
    domain.had_been_entry.return_value = False
    nodes[2].confidence = .4
    assert not step._empty_behind_gate(board)
    nodes[2].confidence = .98
    step.last_screenshot[:] = 0
    assert not step._empty_behind_gate(board)


def test_empty_settlement_animation_then_verified_return(monkeypatch: pytest.MonkeyPatch) -> None:
    ocr = OnnxOcrMatcher(OnnxOcrParam(use_gpu=False, det_limit_side_len=1920))
    assert ocr.init_model()
    loader = ProfileScreenContext()
    loader.reload()
    ctx = SimpleNamespace(controller=Mock(), ocr=ocr, tm=TemplateMatcher(TemplateLoader()), screen_loader=loader,
                          run_context=SimpleNamespace(is_context_running=True))
    op = GamepadHollowEvalFinish(ctx, {
        'floor': 2, 'empty_merit_tile': True, 'empty_before_visit': True, 'screenshot': '空点',
    })
    op._after_round_wait = Mock()
    op.save_screenshot = Mock(side_effect=['结算', '街区'])
    root = Path(__file__).resolve().parents[3] / 'screens/零号空洞-事件'
    try:
        for ts, label in ((1, '动画'), (2, '完成'), (3, '完成')):
            op.last_screenshot = cv2_utils.read_image(str(root / f'手柄-空点结算{label}.webp'))
            op.last_screenshot_time = ts
            result = op._finish_settlement()
            assert result is not None and not result.is_fail
            if ts != 3:
                ctx.controller.btn_tap.assert_not_called()
        ctx.controller.btn_tap.assert_called_once_with('east')
        receipt = op._returned().data
        assert receipt['empty_before_visit'] and not receipt['weekly_cap_confirmed']
        assert receipt['merit_increase'] is None
    finally:
        ocr.cleanup()
    app = object.__new__(HollowEvalSpeedApp)
    app.ctx = ctx
    app._after_round_wait = Mock()
    record = SimpleNamespace(run_status_under_now=AppRunRecord.STATUS_WAIT, daily_run_times=0,
                             update_status=Mock(), check_and_update_status=Mock())
    record.update = Mock(side_effect=lambda name, value, save: setattr(record, name, value))
    app.run_record = record
    child = Mock(return_value=SimpleNamespace(execute=lambda: OperationResult(
        True, GamepadHollowEvalFinish.STATUS_RETURNED, receipt,
    )))
    monkeypatch.setattr(sys, 'platform', 'darwin')
    monkeypatch.setattr(hollow_eval_run, 'GamepadHollowEvalRun', child)
    assert app.check_first_screen().is_success
    child.assert_called_once()
    assert record.no_eval_point and record.daily_run_times == 1

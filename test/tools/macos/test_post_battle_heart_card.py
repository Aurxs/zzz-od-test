"""心意卡结算的单次确认、焦点和普通返回回归，不连接游戏。"""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from one_dragon.base.matcher.match_result import MatchResult, MatchResultList
from one_dragon.base.operation.operation_round_result import OperationRoundResult
from one_dragon.base.screen.profile_screen_context import ProfileScreenContext
from zzz_od.application.charge_plan.charge_plan_config import ChargePlanItem
from zzz_od.operation.gamepad.combat_simulation import GamepadCombatSimulation


def test_post_battle_heart_card_confirms_only_once_when_focused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """只关本场弹出的心意卡，前往高亮、其他道具或未点结算时不输入。"""
    loader = ProfileScreenContext(defer_missing_screens=True)
    loader.reload()
    controller = Mock()
    ocr = Mock()
    operation = GamepadCombatSimulation(
        SimpleNamespace(screen_loader=loader, controller=controller, ocr=ocr,
                        run_context=Mock(), current_instance_idx=2),
        ChargePlanItem(),
    )
    monkeypatch.setattr(operation, '_after_round_wait', Mock())
    operation.last_screenshot = np.zeros((1080, 1920, 3), dtype=np.uint8)
    words = [
        {'x': 932, 'y': 410, 'width': 54, 'height': 24, 'text': '获得'},
        {'x': 932, 'y': 618, 'width': 54, 'height': 20, 'text': '心意卡'},
        {'x': 1051, 'y': 801, 'width': 38, 'height': 22, 'text': '选择'},
        {'x': 1105, 'y': 719, 'width': 52, 'height': 22, 'text': '确认'},
    ]
    def find_area(_frame: object, screen: str, name: str) -> OperationRoundResult:
        expected = {'标题-获得': '获得', '手柄-心意卡名称': '心意卡', '手柄-奖励选择提示': '选择'}
        if screen == '实战模拟室':
            return operation.round_success() if preset else operation.round_retry()
        return (operation.round_success() if any(w['text'] == expected[name] for w in words)
                else operation.round_retry())

    preset = False
    monkeypatch.setattr(operation, 'round_by_find_area', find_area)
    matches = MatchResultList()
    matches.append(MatchResult(1, 1105 - 967, 719 - 686, 52, 22))
    ocr.crop_and_run_ocr.return_value = {'确认': matches}
    frame = operation.last_screenshot
    frame[695:766, 670:942] = (235, 220, 0)
    assert not operation.wait_for_return().is_success
    operation._finish_sent = True
    assert not operation.wait_for_return().is_success
    operation.ctx.controller.btn_tap.assert_not_called()
    frame[695:766, 972:1255] = (235, 220, 0)
    words[1]['text'] = '其他道具'
    assert not operation.wait_for_return().is_success
    operation.ctx.controller.btn_tap.assert_not_called()
    words[1]['text'] = '心意卡'
    assert operation.wait_for_return().status == '已确认心意卡，等待结算返回预设页'
    assert not operation.wait_for_return().is_success
    operation.ctx.controller.btn_tap.assert_called_once_with('south')
    preset = True
    words[1]['text'] = '无弹窗'
    assert operation.wait_for_return().is_success

"""多倍次数与临时卡数组合的最小验证，不访问设备。"""

from types import SimpleNamespace

import pytest
from PySide6.QtWidgets import QApplication

from one_dragon.base.matcher.match_result import MatchResult, MatchResultList
from zzz_od.application.charge_plan.charge_plan_config import ChargePlanItem
from zzz_od.game_data.compendium import CompendiumService
from zzz_od.gui.view.one_dragon import charge_plan_interface
from zzz_od.operation.gamepad.double_reward import (
    make_double_reward_plan,
    make_patrol_reward_plan,
    read_double_reward_count,
)


def matches(x: int, y: int, width: int) -> MatchResultList:
    result = MatchResultList()
    result.append(MatchResult(1, x, y, width, 30))
    return result


@pytest.mark.parametrize('multiplier', ['双倍', '二倍', '三倍'])
def test_double_counter_must_belong_to_label_row(multiplier: str) -> None:
    words = {f'每日怪物卡{multiplier}掉落次数': matches(700, 300, 300), '3/5': matches(1020, 300, 50), '5/5': matches(1020, 700, 50)}
    assert read_double_reward_count(words) == 3
    del words['3/5']
    with pytest.raises(ValueError):
        read_double_reward_count(words)
    assert read_double_reward_count({'基础材料': matches(700, 300, 100)}) == 0


@pytest.mark.parametrize(('remaining', 'charge', 'cards'), [(5, 100, '5'), (3, 45, '2'), (0, 100, None), (5, 19, None)])
def test_temp_plan_never_mutates_source(remaining: int, charge: int, cards: str | None) -> None:
    source = ChargePlanItem(mission_name='音擎专项', predefined_team_idx=6, plan_times=8, run_times=4)
    before = source.to_dict()
    result = make_double_reward_plan(source, remaining, charge)
    assert source.to_dict() == before
    if cards is None:
        assert result is None
    else:
        assert result.card_num == cards
        assert (result.run_times, result.plan_times, result.predefined_team_idx) == (0, 1, 6)
        assert result.plan_id != source.plan_id


@pytest.mark.parametrize('platform', ['darwin', 'win32'])
def test_event_editors_follow_switch_on_both_supported_platforms(
    monkeypatch: pytest.MonkeyPatch, platform: str,
) -> None:
    """两平台都显示独立的模拟室与巡防编辑器，绑定同一活动开关。"""
    qapp = QApplication.instance() or QApplication([])
    monkeypatch.setattr(charge_plan_interface, 'sys', SimpleNamespace(platform=platform))
    compendium = CompendiumService()
    compendium.reload()
    interface = charge_plan_interface.ChargePlanInterface(SimpleNamespace(
        compendium_service=compendium, team_config=SimpleNamespace(team_list=[]),
    ))
    content = interface.get_content_widget()
    interface.on_double_reward_changed(False)
    assert not interface.combat_simulation_double_reward_config_card.isEnabled()
    interface.on_double_reward_changed(True)
    assert interface.combat_simulation_double_reward_config_card.isEnabled()
    area_patrol = interface.area_patrol_double_reward_config_card
    assert area_patrol is not None and area_patrol.isEnabled()
    assert area_patrol.category_name == '区域巡防'
    assert area_patrol is not interface.combat_simulation_double_reward_config_card
    interface.on_double_reward_changed(False)
    assert not area_patrol.isEnabled()
    content.close()
    interface.close()
    qapp.processEvents()


@pytest.mark.parametrize('multiplier', ['双倍', '二倍', '三倍'])
def test_patrol_counter_is_anchored_to_event(multiplier: str) -> None:
    words = {f'每日{multiplier}掉落次数': matches(700, 300, 300), '1/2': matches(1020, 300, 50),
             '2/2': matches(1020, 700, 50), '160/240': matches(1200, 50, 100)}
    assert read_double_reward_count(words, '区域巡防') == 1
    del words['1/2']
    with pytest.raises(ValueError):
        read_double_reward_count(words, '区域巡防')
    with pytest.raises(ValueError):
        read_double_reward_count({'每日怪物卡双倍 2/5': matches(700, 300, 300)}, '区域巡防')


@pytest.mark.parametrize(('charge', 'runs'), [(59, 0), (60, 1), (119, 1), (120, 2), (240, 2)])
def test_patrol_event_uses_runs_not_cards(charge: int, runs: int) -> None:
    source = ChargePlanItem(category_name='区域巡防', mission_type_name='扈从与私兵', predefined_team_idx=2)
    saved = source.to_dict()
    plan = make_patrol_reward_plan(source, 2, charge)
    assert source.to_dict() == saved
    if runs:
        assert plan is not None and plan.plan_id != source.plan_id
        assert (plan.run_times, plan.plan_times, plan.predefined_team_idx, plan.card_num) == (0, runs, 2, source.card_num)
    else:
        assert plan is None


def test_patrol_rechecks_new_frame_before_using_counter() -> None:
    from unittest.mock import Mock

    from zzz_od.operation.gamepad.double_reward import GamepadCheckDoubleReward

    op = GamepadCheckDoubleReward(Mock(), '区域巡防')
    op.last_screenshot = Mock()
    op._after_round_wait = Mock()
    op.save_screenshot = Mock()
    op.ctx.ocr.run_ocr.return_value = {
        '驱动盘': matches(500, 245, 90), '扈从与私兵': matches(560, 390, 150),
        '高塔与巨炮': matches(560, 600, 150), '每日双倍掉落次数': matches(700, 300, 300),
        '2/2': matches(1020, 300, 50), '076/240': matches(1270, 45, 120),
    }
    op.last_screenshot_time = 100
    assert not op.inspect().is_success
    assert not op.inspect().is_success
    op.last_screenshot_time = 101
    assert op.inspect().is_success
    assert (op._remaining, op._charge) == (2, 76)
    op.ctx.controller.btn_tap.assert_not_called()

"""检查 3.4 副本在计划编辑器、手册和狩猎准备页之间的对应关系。"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from one_dragon.base.geometry.rectangle import Rect
from one_dragon.base.matcher.match_result import MatchResult, MatchResultList
from one_dragon.base.screen.profile_screen_context import ProfileScreenContext
from one_dragon.utils import cv2_utils
from zzz_od.application.charge_plan.charge_plan_config import (
    ChargePlanConfig,
    ChargePlanItem,
    RestoreChargeEnum,
)
from zzz_od.game_data.compendium import CompendiumService
from zzz_od.operation.gamepad import notorious_hunt
from zzz_od.operation.gamepad.charge_plan import validate_macos_charge_plan
from zzz_od.operation.gamepad.charge_transport import (
    GamepadChargeTransport,
    match_charge_mission,
)


@pytest.mark.parametrize('category,name,label', [
    ('区域巡防', '扈从与私兵', '星之碑 赤翼夜曲'),
    ('专业挑战室', '复写体·僭越者', '复写体·僭越者'),
    ('恶名狩猎', '新生之结·无名容盏', '新生之结·无名容盏'),
])
def test_editor_value_reaches_handbook(category: str, name: str, label: str) -> None:
    service = CompendiumService()
    service.reload()
    ctx = SimpleNamespace(compendium_service=service, run_context=Mock())
    options = service.get_charge_plan_mission_type_list(category)
    assert [item.value for item in options if item.label == label] == [name]
    plan = ChargePlanItem(category_name=category, mission_type_name=name, mission_name=None)
    assert ChargePlanConfig.validate_item(ctx, plan) is None
    config = SimpleNamespace(plan_list=[plan], double_reward=False, restore_charge=RestoreChargeEnum.NONE.value.value)
    assert validate_macos_charge_plan(config) is None
    transport = GamepadChargeTransport(ctx, category, name)
    transport._after_round_wait = Mock()
    assert transport.check_target().is_success


@pytest.mark.parametrize('title,expected', [
    ('新生之结', '新生之结·无名容盏'),
    ('新生之结・？？？', '新生之结·无名容盏'),
    ('魔缚者・???', '魇缚者·叶释渊'),
    ('魇缚者', '魇缚者·叶释渊'),
    ('新生之结的材料', None),
    ('???', None),
])
def test_story_name_requires_unique_mission(title: str, expected: str | None) -> None:
    assert match_charge_mission(title, '恶名狩猎') == expected


def test_expert_challenge_alias_uses_original_plan_target() -> None:
    assert match_charge_mission('复写体·特里薇亚', '专业挑战室') == '复写体·僭越者'


def test_weekly_hunt_selects_hidden_title_and_rechecks_detail(monkeypatch: pytest.MonkeyPatch) -> None:
    target = '新生之结·无名容盏'
    ctx = SimpleNamespace(run_context=Mock(), controller=Mock())
    transport = notorious_hunt.GamepadHuntTransport(ctx, target)
    transport.save_screenshot = Mock()
    transport._after_round_wait = Mock()
    transport.navigation._teleport_dialog = Mock(return_value=False)
    rect = Rect(10, 10, 100, 40)
    transport.navigation._read_area = Mock(return_value=(None, {'新生之结': [SimpleNamespace(rect=rect)]}))
    monkeypatch.setattr(notorious_hunt, 'find_yellow_frames', lambda _: [Rect(0, 0, 150, 70)])
    transport.select_target()
    ctx.controller.btn_tap.assert_called_once_with('south')

    plan = ChargePlanItem(category_name='恶名狩猎', mission_type_name=target)
    prepare = notorious_hunt.GamepadHuntPrepare(ctx, plan)
    prepare._after_round_wait = Mock()
    prepare.navigation._read_area = Mock(return_value=(None, {'剩余奖励次数：1/3': []}))
    for title, allowed in [('新生之结', True), ('库萨里库', False)]:
        monkeypatch.setattr(notorious_hunt, 'read_preset_area', lambda *_, word=title: (None, {word: []}))
        assert prepare.check_target().is_success is allowed


def test_spoiler_warning_requires_selected_mission_and_confirm_focus() -> None:
    """回放首次选本的提示，确认焦点和本次请求缺一不可，画面停留不重复确认。"""
    ctx = SimpleNamespace(run_context=Mock(), controller=Mock())
    nav = GamepadChargeTransport(ctx, '专业挑战室', '复写体·僭越者').navigation
    nav._after_round_wait = Mock()
    loader = ProfileScreenContext(defer_missing_screens=True)
    loader.reload()
    loader.apply_profile_patches()
    path = Path(__file__).resolve().parents[3] / 'screens/快捷手册/macos_story_mission_warning_34.webp'
    frame = cv2_utils.read_image(str(path))
    image = cv2_utils.crop_image_only(frame, loader.get_area('快捷手册', '手柄-副本列表').rect)
    confirm = MatchResultList()
    cancel = MatchResultList()
    confirm.append(MatchResult(1, 631, 432, 58, 34))
    cancel.append(MatchResult(1, 327, 434, 60, 31))
    words = {'游戏剧情有较大关联': MatchResultList(), '仍要进入该关卡吗?': MatchResultList(), '确认': confirm}
    assert nav.handle_story_warning(image, {'确认': confirm}, True) is None
    assert nav.handle_story_warning(image, words, False).is_fail
    nav.handle_story_warning(image, {**words, '确认': cancel}, True)
    ctx.controller.btn_tap.assert_not_called()
    nav.handle_story_warning(image, words, True)
    nav.handle_story_warning(image, words, True)
    ctx.controller.btn_tap.assert_called_once_with('south')

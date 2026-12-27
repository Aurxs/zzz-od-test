"""回放施工废墟实拍事件及核对手柄输入。"""

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from one_dragon.base.matcher.ocr.onnx_ocr_matcher import OnnxOcrMatcher, OnnxOcrParam
from one_dragon.base.matcher.template_matcher import TemplateMatcher
from one_dragon.base.screen.profile_screen_context import ProfileScreenContext
from one_dragon.base.screen.template_loader import TemplateLoader
from one_dragon.utils import cv2_utils
from zzz_od.application.hollow_zero.withered_domain.withered_domain_context import (
    WitheredDomainContext,
)
from zzz_od.game_data.agent import AgentEnum
from zzz_od.hollow_zero.hollow_zero_challenge_config import HollowZeroChallengeConfig
from zzz_od.operation.gamepad.hollow_eval_event import GamepadHollowEvalEvent


@pytest.fixture(scope='module')
def recognition() -> Iterator[SimpleNamespace]:
    ocr = OnnxOcrMatcher(OnnxOcrParam(use_gpu=False, det_limit_side_len=1920))
    assert ocr.init_model()
    screens = ProfileScreenContext()
    screens.reload()
    templates = TemplateLoader()
    yield SimpleNamespace(ocr=ocr, screen_loader=screens, tm=TemplateMatcher(templates), template_loader=templates)
    ocr.cleanup()


@pytest.fixture
def event(recognition: SimpleNamespace) -> GamepadHollowEvalEvent:
    ctx = SimpleNamespace(**vars(recognition), controller=Mock())
    domain = WitheredDomainContext(ctx)
    domain.init_before_run(
        challenge_config=HollowZeroChallengeConfig('', is_mock=True),
        speed_run=True,
    )
    ctx.withered_domain = domain
    op = GamepadHollowEvalEvent(ctx)
    op._after_round_wait = Mock()
    return op


def _load(op: GamepadHollowEvalEvent, name: str) -> None:
    folder = Path(__file__).resolve().parents[3] / 'screens' / '零号空洞-事件'
    op.last_screenshot = cv2_utils.read_image(str(folder / f'手柄-{name}.webp'))
    assert op.last_screenshot is not None
    op.last_screenshot_time += 1


def test_support_observes_real_team_and_updates_only_after_join(event: GamepadHollowEvalEvent) -> None:
    domain = event.ctx.withered_domain
    _load(event, '呼叫增援')
    assert event.identify_entry() == '呼叫增援'
    event.try_respond()
    assert [agent and agent.agent_name for agent in domain.agent_list] == ['雅', None, None]
    _load(event, '增援选择位置')
    event.try_respond()
    assert domain.agent_list[1] is None
    _load(event, '增援确认')
    event.try_respond()
    event.try_respond()
    assert domain.agent_list[1] is AgentEnum.SOUKAKU.value
    assert [call.args[0] for call in event.ctx.controller.btn_tap.call_args_list] == ['south'] * 3


def test_unknown_support_receipt_does_not_update_team(event: GamepadHollowEvalEvent) -> None:
    _load(event, '增援确认')
    assert event.try_respond().status == '增援结果与本次选位不一致'
    assert event.ctx.withered_domain.agent_list is None
    event.ctx.controller.btn_tap.assert_not_called()


@pytest.mark.parametrize(('name', 'entry', 'key'), (
    ('商店', '邦布商人', 'east'),
    ('压力过载', None, 'south'),
    ('插件获得', None, 'south'),
    ('战后鸣徽', None, 'dpad_right'),
    ('投机客援助', None, 'dpad_down'),
))
def test_real_event_replay_presses_only_the_confirmed_action(
    event: GamepadHollowEvalEvent, name: str, entry: str | None, key: str,
) -> None:
    """鸣徽优先级会选第二张，左卡下方的 A 确认当前焦点。"""
    event.ctx.withered_domain.challenge_config.resonium_priority = ['闪避']
    _load(event, name)
    assert event.identify_entry() == entry
    result = event.try_respond()
    assert result is not None
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with(key)


def test_speculator_aid_requires_both_free_effects(event: GamepadHollowEvalEvent) -> None:
    _load(event, '投机客援助')
    area = event._read_event_panel()
    assert area is not None
    area[1].pop('压力值-20')
    result = event.try_respond()
    assert result is not None and result.status == '没有核实到速刷允许的事件选项'
    event.ctx.controller.btn_tap.assert_not_called()


def test_camp_rest_uses_two_distinct_inline_prompts(event: GamepadHollowEvalEvent) -> None:
    for name in ('篝火休整', '篝火恢复'):
        _load(event, name)
        assert event.identify_entry() == '邂逅'
        assert event.try_respond() is not None
        assert event.try_respond() is not None
    assert [call.args[0] for call in event.ctx.controller.btn_tap.call_args_list] == ['south', 'south']


def test_support_reward_respects_category_priority(event: GamepadHollowEvalEvent) -> None:
    event.ctx.withered_domain.challenge_config.resonium_priority = ['决斗']
    _load(event, '增援物资')
    assert event.identify_entry() is None
    assert event.try_respond() is not None
    event.ctx.controller.btn_tap.assert_called_once_with('dpad_down')


@pytest.mark.parametrize('sample', ['获得战利品', '好大威风'])
def test_support_reward_receipt_confirms_known_resonium_once(event: GamepadHollowEvalEvent, sample: str) -> None:
    _load(event, sample)
    assert event.try_respond() is not None
    assert event.try_respond() is not None
    event.ctx.controller.btn_tap.assert_called_once_with('south')


def test_lost_property_canonical_title_and_return(event: GamepadHollowEvalEvent) -> None:
    for name in ('侦探出现', '侦探递卡', '侦探道别'):
        _load(event, name)
        assert event.identify_entry() == '奇怪的侦探'
        assert event.try_respond() is not None
        assert event.try_respond() is not None
    _load(event, '音频数据卡')
    assert event.try_respond() is not None
    assert [call.args[0] for call in event.ctx.controller.btn_tap.call_args_list] == ['south'] * 3 + ['east']


@pytest.mark.parametrize('name', ('压力过载', '抗性衰弱', '蛮横'))
def test_corrosion_confirms_complete_symptom_and_single_button(
    event: GamepadHollowEvalEvent, name: str,
) -> None:
    _load(event, name)
    assert event.try_respond() is not None
    assert event.try_respond() is not None
    event.ctx.controller.btn_tap.assert_called_once_with('south')


def test_academic_aid_replays_narrative_and_one_free_offer(event: GamepadHollowEvalEvent) -> None:
    for name in ('学会安全点', '学会离开', '学会赠礼', '学会休整', '获得战利品', '学会恢复'):
        _load(event, name)
        assert event.try_respond() is not None
        assert event.try_respond() is not None
    assert [call.args[0] for call in event.ctx.controller.btn_tap.call_args_list] == ['south'] * 6


def test_uc0011_report_continues_once_per_page(event: GamepadHollowEvalEvent) -> None:
    for name in ('特殊区域播报', '特殊区域委托目标'):
        _load(event, name)
        assert event.identify_entry() == '盲盒区域'
        assert event.try_respond() is not None
        event.last_screenshot_time += 1
        assert event.try_respond() is not None
    assert [call.args[0] for call in event.ctx.controller.btn_tap.call_args_list] == ['south', 'south']


def test_uc0011_report_waits_if_commission_code_is_missing(event: GamepadHollowEvalEvent) -> None:
    _load(event, '特殊区域播报')
    area = event._read_event_panel()
    assert area is not None
    for text in list(area[1]):
        if 'UC-0011' in text:
            del area[1][text]
    assert event.identify_entry() is None
    assert event.try_respond() is not None
    event.ctx.controller.btn_tap.assert_not_called()


def test_special_area_report_uses_body_signature_instead_of_fixed_area_code(
    event: GamepadHollowEvalEvent,
) -> None:
    _load(event, '特殊区域代号播报')
    assert event.identify_entry() == '盲盒区域'
    assert event.try_respond() is not None
    event.last_screenshot_time += 1
    assert event.try_respond() is not None
    event.ctx.controller.btn_tap.assert_called_once_with('south')
    area = event._read_event_panel()
    assert area is not None
    for text in list(area[1]):
        if '0018' in text:
            area[1][text.replace('0018', '0099')] = area[1].pop(text)
    assert event.try_respond() is not None
    assert [call.args[0] for call in event.ctx.controller.btn_tap.call_args_list] == ['south', 'south']


def test_special_zone_exit_only_confirms_the_known_continue_option(event: GamepadHollowEvalEvent) -> None:
    _load(event, '离开特殊区域')
    assert event.identify_entry() == '不宜久留'
    assert event.try_respond() is not None
    event.last_screenshot_time += 1
    assert event.try_respond() is not None
    event.ctx.controller.btn_tap.assert_called_once_with('south')


def test_house_options_match_live_alias_and_original_reward_order(event: GamepadHollowEvalEvent) -> None:
    _load(event, '坍塌的房屋')
    assert event.identify_entry() == '房屋残骸'
    assert event.try_respond() is not None
    event.last_screenshot_time += 1
    assert event.try_respond() is not None
    event.ctx.controller.btn_tap.assert_called_once_with('dpad_down')


def test_house_uses_the_verified_row_when_preferred_reward_is_unreadable(
    event: GamepadHollowEvalEvent,
) -> None:
    _load(event, '坍塌的房屋')
    area = event._read_event_panel()
    assert area is not None
    area[1].pop('获得1400齿轮硬币')
    assert event.try_respond() is not None
    event.ctx.controller.btn_tap.assert_called_once_with('south')


def test_house_narrative_uses_inline_continue_once(event: GamepadHollowEvalEvent) -> None:
    _load(event, '坍塌房屋结果')
    assert event.try_respond() is not None
    event.last_screenshot_time += 1
    assert event.try_respond() is not None
    event.ctx.controller.btn_tap.assert_called_once_with('south')


def test_station_moves_towards_verified_exit_even_with_changed_focused_effect(
    event: GamepadHollowEvalEvent,
) -> None:
    _load(event, '研究站默认焦点')
    assert event.identify_entry() == '怀斯塔学会研究站'
    assert event.try_respond() is not None
    event.last_screenshot_time += 1
    assert event.try_respond() is not None
    event.ctx.controller.btn_tap.assert_called_once_with('dpad_down')


@pytest.mark.parametrize('effect_visible', (True, False))
def test_treasure_only_moves_for_verified_timed_mission_decline(
    event: GamepadHollowEvalEvent, effect_visible: bool,
) -> None:
    _load(event, '邦布的秘宝')
    if not effect_visible:
        area = event._read_event_panel()
        assert area is not None
        area[1].pop('放弃限时任务')
    assert event.identify_entry() == ('限时战斗' if effect_visible else None)
    assert event.try_respond() is not None
    if effect_visible:
        event.ctx.controller.btn_tap.assert_called_once_with('dpad_down')
    else:
        event.ctx.controller.btn_tap.assert_not_called()


def test_inline_retry_is_bounded_and_excludes_choices(event: GamepadHollowEvalEvent) -> None:
    """动画期未推进时仅同一正文补一次，选项确认仍不补按。"""
    signature = ('投机客', '对话')
    for timestamp in (10., 10., 11., 13., 16., 23.):
        event.last_screenshot_time = timestamp
        event._advance_inline(signature)
    assert event.ctx.controller.btn_tap.call_count == 2
    for timestamp in (24., 30.):
        event.last_screenshot_time = timestamp
        event._tap('south', ('投机客', '离开'))
    assert event.ctx.controller.btn_tap.call_count == 3


def test_catalyst_title_cannot_replace_select_button(event: GamepadHollowEvalEvent) -> None:
    from one_dragon.base.matcher.match_result import MatchResult, MatchResultList

    _load(event, '战后鸣徽')
    event.ctx.withered_domain.challenge_config.resonium_priority = ['闪避']
    image, words = event._read('手柄-速刷鸣徽')
    heading = MatchResultList()
    heading.append(MatchResult(1, 585, 35, 214, 30))
    event._read = Mock(return_value=(image, {'请选择要催化的鸣徽': heading, **words}))
    assert event._resonium() is not None
    event.ctx.controller.btn_tap.assert_called_once_with('dpad_right')


def test_speculator_game_only_accepts_exit(event: GamepadHollowEvalEvent) -> None:
    from one_dragon.base.geometry.rectangle import Rect
    from one_dragon.base.matcher.match_result import MatchResult, MatchResultList

    words = {}
    for name, x, y in [('「石头剪子布」高手', 166, 21), ('石头', 310, 336), ('剪子', 309, 441),
                       ('布', 310, 546), ('不玩了', 309, 653)]:
        words[name] = MatchResultList()
        words[name].append(MatchResult(1, x, y - 12, 100, 24))
    game = event._configured_list_event(words)
    assert game is not None
    event.last_screenshot_time = 1
    event._choose_configured_list_row(game, words, Rect(228, 292, 827, 382))
    event.ctx.controller.btn_tap.assert_called_once_with('dpad_down')
    del words['不玩了']
    event.last_screenshot_time += 1
    event._choose_configured_list_row(game, words, Rect(228, 292, 827, 382))
    event.ctx.controller.btn_tap.assert_called_once()


def test_quarantine_gate_skips_dimmed_scan_and_does_not_confirm_leave(event: GamepadHollowEvalEvent) -> None:
    _load(event, '异化检疫门')
    event.try_respond()
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with('dpad_up')
    assert event._last_action[:2] == ('异化检疫门', '强行闯入通道')


def test_support_bangboo_uses_original_priority(event: GamepadHollowEvalEvent) -> None:
    _load(event, '助战邦布')
    event.ctx.withered_domain.challenge_config = SimpleNamespace(resonium_priority=['邦布 气压布'])
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with('dpad_right')


def test_guardian_prompt_requires_warning_and_one_confirm(event: GamepadHollowEvalEvent) -> None:
    _load(event, '守门人战斗')
    event.try_respond()
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with('south')


def test_researcher_matches_recovery_variant_and_prioritizes_catalyst(event: GamepadHollowEvalEvent) -> None:
    _load(event, '假面研究者')
    event.try_respond()
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with('dpad_down')
    assert event._last_action[1] == '想要催化剂'


def test_swift_supply_moves_to_original_pressure_choice(event: GamepadHollowEvalEvent) -> None:
    _load(event, '及时补给')
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with('dpad_right')


def test_corruption_clears_only_focused_card_once(event: GamepadHollowEvalEvent) -> None:
    _load(event, '清除侵蚀')
    event.try_respond()
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with('south')


def test_researcher_duplicate_config_label_is_one_focused_row(event: GamepadHollowEvalEvent) -> None:
    _load(event, '研究者重复选项')
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with('dpad_down')
    assert event._last_action[1] == '战斗物资'


@pytest.mark.parametrize('sample', ['进阶鸣徽', '进阶鸣徽分行', '青柠味'])
def test_advanced_resonium_only_confirms_single_received_card(event: GamepadHollowEvalEvent, sample: str) -> None:
    _load(event, sample)
    result = event.try_respond()
    assert result is not None and event._last_action, result.status if result else None
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with('south')


@pytest.mark.parametrize(('speed', 'key'), [(True, 'dpad_down'), (False, 'south')])
def test_rescue_respects_normal_and_speed_event_rules(event: GamepadHollowEvalEvent, speed: bool, key: str) -> None:
    event.ctx.withered_domain.force_only_boss = speed
    _load(event, '救助伤员')
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with(key)


@pytest.mark.parametrize('page', ['等待增援', '无人待命', '增援补给'])
def test_support_waiting_text_is_not_a_team_replacement(event: GamepadHollowEvalEvent, page: str) -> None:
    _load(event, page)
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with('south')
    assert not event._support_slot_sent


@pytest.mark.parametrize('speed', [True, False])
def test_only_normal_challenge_enters_final_battle(event: GamepadHollowEvalEvent, speed: bool) -> None:
    _load(event, '危险目标')
    event.ctx.withered_domain.force_only_boss = speed
    event.try_respond()
    if speed:
        event.ctx.controller.btn_tap.assert_not_called()
    else:
        event.ctx.controller.btn_tap.assert_called_once_with('south')


def test_withered_victory_screen_and_denny_receipt(recognition: SimpleNamespace) -> None:
    from zzz_od.operation.gamepad.hollow_eval_battle import completed_mission
    from zzz_od.operation.gamepad.withered_domain import GamepadWitheredFinish

    ctx = SimpleNamespace(**vars(recognition), controller=Mock(), compendium_service=Mock())
    ctx.compendium_service.get_mission_list_data.return_value = []
    op = GamepadWitheredFinish(ctx, '旧都列车-内部')
    op._after_round_wait = Mock()
    op.save_screenshot = Mock(return_value='结算凭证')
    path = Path(__file__).resolve().parents[3] / 'screens' / '零号空洞-入口' / 'ios_wdcomplete.webp'
    op.last_screenshot = cv2_utils.read_image(str(path))
    nav = op.back_op.selector.navigation
    nav.last_screenshot = op.last_screenshot
    assert completed_mission(nav) == op.mission
    op.last_screenshot_time = 1
    op.confirm()
    ctx.controller.btn_tap.assert_not_called()
    op.last_screenshot_time += 1
    op.confirm()
    assert op._reward is True
    ctx.controller.btn_tap.assert_called_once_with('east')
    op.mission = '施工废墟-内部'
    assert op.confirm().is_fail
    ctx.controller.btn_tap.assert_called_once_with('east')


def test_train_rift_options_and_continuation(event: GamepadHollowEvalEvent) -> None:
    event.ctx.withered_domain.force_only_boss = False
    for name in ('裂隙首项', '裂隙末项', '裂隙省略号', '裂隙结果'):
        _load(event, name)
        if name.endswith('项'):
            assert event.identify_entry() == '裂隙'
        assert event.try_respond() is not None
        event.try_respond()
    assert [call.args[0] for call in event.ctx.controller.btn_tap.call_args_list] == [
        'dpad_down', 'south', 'south', 'south',
    ]


def test_rift_reward_requires_both_known_cards(event: GamepadHollowEvalEvent) -> None:
    _load(event, '裂隙双卡')
    service = event.ctx.withered_domain.data_service
    known = service.cate_2_resonium.pop('以太')
    assert event.try_respond() is not None
    event.ctx.controller.btn_tap.assert_not_called()
    service.cate_2_resonium['以太'] = known
    event.try_respond()
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with('south')


def test_researcher_unlisted_focus_only_moves_to_known_option(event: GamepadHollowEvalEvent) -> None:
    _load(event, '研究者未配置焦点')
    event.try_respond()
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with('dpad_down')
    _load(event, '研究者物资焦点')
    event.try_respond()
    assert event._last_action[1] == '拿点垃圾物资'
    assert [call.args[0] for call in event.ctx.controller.btn_tap.call_args_list] == ['dpad_down', 'south']


def test_treasure_party_order_and_speed_exit(event: GamepadHollowEvalEvent) -> None:
    domain = event.ctx.withered_domain
    domain.force_only_boss = False
    _load(event, '前人藏宝正文')
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with('south')
    _load(event, '前人藏宝分行')
    event.try_respond()
    assert event._normalized_event_text(event._last_action[1]) == '拜托3号队员'
    assert event.ctx.controller.btn_tap.call_args.args == ('dpad_down',)
    _load(event, '前人藏宝焦点')
    event.try_respond()
    assert event.ctx.controller.btn_tap.call_args.args == ('south',)
    domain.force_only_boss = True
    event.handle_init()
    _load(event, '前人藏宝分行')
    event.try_respond()
    assert event._last_action[1] == '离开'
    assert event.ctx.controller.btn_tap.call_args.args == ('dpad_down',)


def test_logistics_station_label_and_three_rewards(event: GamepadHollowEvalEvent) -> None:
    for name in ('后勤站正文', '后勤站选项', '后勤站三卡'):
        _load(event, name)
        assert event.try_respond() is not None
        event.try_respond()
        if name == '后勤站选项':
            assert event._last_action[1] == '热情夸赞他们，空手套物资'
    assert event._last_action == ('获得战利品', '[能量]尖笑', '[支援]冲力反馈装置', '[决斗]震荡拳套')
    assert [call.args[0] for call in event.ctx.controller.btn_tap.call_args_list] == ['south'] * 3


def test_ios_yixuan_support_requires_confirmed_empty_slots(event: GamepadHollowEvalEvent) -> None:
    domain = event.ctx.withered_domain
    domain.force_only_boss = False
    _load(event, '仪玄单人增援')
    assert domain.check_agent_list(event.last_screenshot) is None
    original = event.last_screenshot.copy()
    event.last_screenshot[966:1050, 1030:1170] = 0
    event.try_respond()
    event.ctx.controller.btn_tap.assert_not_called()
    assert domain.agent_list is None
    event.last_screenshot = original
    event.last_screenshot_time += 1
    event.try_respond()
    assert domain.agent_list == [AgentEnum.YIXUAN.value, None, None]
    assert event._support_agent == AgentEnum.PANYINHU.value
    event.ctx.controller.btn_tap.assert_called_once_with('south')


def test_saw_reward_requires_upstream_assault_entry(event: GamepadHollowEvalEvent) -> None:
    _load(event, '钢制手锯')
    table = event.ctx.withered_domain.data_service.cate_2_resonium
    assault = table.pop('强袭')
    event.try_respond()
    event.ctx.controller.btn_tap.assert_not_called()
    table['强袭'] = assault
    event.try_respond()
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with('south')


def test_ambush_requires_gear_coin_effect(event: GamepadHollowEvalEvent) -> None:
    _load(event, '埋伏选项')
    assert event.identify_entry() == '馅饼天降'
    _, words = event._read_event_panel()
    label = '花费所有齿轮硬币，获得1枚S级鸣徽'
    description = words.pop(label)
    event.try_respond()
    event.ctx.controller.btn_tap.assert_not_called()
    words[label] = description
    event.try_respond()
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with('south')
    assert event._last_action[1] == '忍了，买吧'


def test_treasure_misread_quote_only_moves_toward_configured_slot(event: GamepadHollowEvalEvent) -> None:
    event.ctx.withered_domain.force_only_boss = False
    _load(event, '藏宝焦点引号')
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with('dpad_down')
    assert event._normalized_event_text(event._last_action[1]) == '拜托3号队员'


def test_bank_only_moves_toward_verified_exit(event: GamepadHollowEvalEvent) -> None:
    _load(event, '银行业务')
    event.try_respond()
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with('dpad_down')


def test_bank_goodbye_needs_inline_prompt(event: GamepadHollowEvalEvent) -> None:
    _load(event, '银行道别')
    event.try_respond()
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with('south')


def test_researcher_random_catalysis(event: GamepadHollowEvalEvent) -> None:
    _load(event, '研究者随机催化')
    event.try_respond()
    event.try_respond()
    event.ctx.controller.btn_tap.assert_called_once_with('south')

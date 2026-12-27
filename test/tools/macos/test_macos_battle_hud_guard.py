"""验证 Mac 输入保护与生产连携头像识别接口兼容。"""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from one_dragon.base.geometry.rectangle import Rect
from one_dragon.base.matcher.template_matcher import TemplateMatcher
from one_dragon.base.screen.profile_screen_context import ProfileScreenContext
from one_dragon.base.screen.template_loader import TemplateLoader
from zzz_od.auto_battle.auto_battle_context import (
    CHAIN_BAR_MIN_LENGTH,
    AutoBattleContext,
)
from zzz_od.controller.macos_battle_input_guard import MacBattleHudGuard
from zzz_od.game_data.agent import AgentEnum


@pytest.mark.parametrize('matched_area', [0, 1, None])
def test_chain_hud_uses_production_matcher(matched_area: int | None) -> None:
    """普攻不可用时，两侧真实识别入口均可放行连携，未命中仍拒绝。"""
    battle = AutoBattleContext.__new__(AutoBattleContext)
    agent = AgentEnum.KAFKA.value
    battle.ctx = SimpleNamespace(template_loader=TemplateLoader(), tm=SimpleNamespace(match_template=Mock(
        side_effect=[SimpleNamespace(max=agent if matched_area == i else None)
                     for i in range(2)],
    )))
    battle.is_normal_attack_btn_available = Mock(return_value=False)
    battle.agent_context = SimpleNamespace(
        get_possible_agent_list=lambda: [(agent, agent.agent_id)],
    )
    battle.area_chain_1 = SimpleNamespace(rect=Rect(20, 30, 60, 70))
    battle.area_chain_2 = SimpleNamespace(rect=Rect(80, 90, 120, 130))

    allowed = MacBattleHudGuard(battle)(np.zeros((1080, 1920, 3), dtype=np.uint8))

    assert allowed is (matched_area is not None)


@pytest.mark.parametrize('method_name', ['_match_chain_agent_in', '_match_quick_assist_agent_in'])
@pytest.mark.parametrize('raises', [False, True])
def test_matcher_clears_trace_offset_after_match_or_error(method_name: str, raises: bool) -> None:
    """识别结束或异常时都清除裁剪偏移，避免后续识别框错位。"""
    battle = AutoBattleContext.__new__(AutoBattleContext)
    bus = Mock()
    agent = AgentEnum.KAFKA.value
    matcher = Mock(side_effect=RuntimeError('failed') if raises else None)
    if not raises:
        matcher.return_value = SimpleNamespace(max=agent)
    tm = SimpleNamespace(match_template_blackout=matcher) if method_name == '_match_quick_assist_agent_in' else (
        SimpleNamespace(match_template=matcher)
    )
    battle.ctx = SimpleNamespace(template_loader=TemplateLoader(), tm=tm, debug_trace_bus=bus)
    method = getattr(battle, method_name)
    if raises:
        with pytest.raises(RuntimeError):
            method(np.zeros((40, 40, 3), dtype=np.uint8), [(agent, agent.agent_id)], Rect(20, 30, 60, 70))
    else:
        assert method(np.zeros((40, 40, 3), dtype=np.uint8), [(agent, agent.agent_id)], Rect(20, 30, 60, 70)) is agent
    if method_name == '_match_quick_assist_agent_in':
        assert matcher.call_args.args[3] == (10, 10)
    bus.set_crop_offset.assert_called_once_with(20, 30)
    bus.reset_crop_offset.assert_called_once_with()


@pytest.mark.parametrize('entry,variant,last_id', [
    (AgentEnum.ROBIN, 'robin_cosmic_beat', 'robin'),
    (AgentEnum.KAFKA, 'kafka', 'missing'),
    (AgentEnum.SUNBRINGER, 'sunbringer_lindverne', 'sunbringer_dracaene'),
])
def test_chain_recognizes_distributed_portraits(entry: AgentEnum, variant: str, last_id: str) -> None:
    """用发行模板回放换装、形态切换和上次模板缺失后的连携识别。"""
    loader = TemplateLoader()
    battle = AutoBattleContext.__new__(AutoBattleContext)
    battle.ctx = SimpleNamespace(template_loader=loader, tm=TemplateMatcher(loader))
    image = loader.get_template('battle', f'avatar_chain_{variant}').raw
    height, width = image.shape[:2]
    assert battle._match_chain_agent_in(image, [(entry.value, last_id)], Rect(0, 0, width, height)) is entry.value


@pytest.fixture(scope='module')
def hud() -> AutoBattleContext:
    """只加载 Mac 画面与原模板，不创建手柄或游戏进程。"""
    screens = ProfileScreenContext(defer_missing_screens=True)
    screens.reload()
    screens.apply_profile_patches()
    loader = TemplateLoader()
    battle = AutoBattleContext(SimpleNamespace(screen_loader=screens, template_loader=loader, tm=TemplateMatcher(loader)))
    battle.init_screen_area()
    return battle


def test_chain_bar_requires_contiguous_red_above_black(hud: AutoBattleContext) -> None:
    """合成临界长度、缺黑底和断开的条，判据不能只数红色像素。"""
    screen = np.zeros((1080, 1920, 3), dtype=np.uint8)
    r = hud.area_chain_bar.rect
    assert CHAIN_BAR_MIN_LENGTH == 200
    for size in (0, 199, 200, r.width):
        screen[r.y1, r.x1:r.x1 + size] = (255, 0, 0)
        assert hud._check_chain_bar(screen) == size
    screen[r.y1 + 4:r.y1 + 7, r.x1:r.x2] = (255, 0, 0)
    assert hud._check_chain_bar(screen) == 0
    screen[r.y1 + 4:r.y1 + 7, r.x1:r.x2] = 0
    screen[r.y1, r.x1 + r.width // 2] = 0
    assert hud._check_chain_bar(screen) == r.width // 2 < CHAIN_BAR_MIN_LENGTH


@pytest.mark.parametrize('entry,variant', [
    (AgentEnum.YESHUNGUANG, 'yeshunguang'),
    (AgentEnum.SUNNA, 'sunna_delusions_in_business'),
    (AgentEnum.ARIA, 'aria_cuteness_loading'),
    (AgentEnum.JANE_DOE, 'jane_doe_nocturne_of_light'),
    (AgentEnum.PHOENIX, 'phoenix_the_illness_called_life'),
])
def test_real_template_positions_in_synthetic_hud(hud: AutoBattleContext, entry: AgentEnum, variant: str) -> None:
    """用发行模板合成裁图，分别检查快速支援固定落位和连携两侧非固定落位。"""
    agent = entry.value
    candidates = [(agent, None)]
    r = hud.area_btn_switch.rect
    assert (r.x1, r.y1, r.x2, r.y2) == (1731, 920, 1827, 1016)
    image = np.zeros((r.height, r.width, 3), dtype=np.uint8)
    assert hud._match_quick_assist_agent_in(image, candidates, r) is None
    quick = hud.ctx.template_loader.get_template('battle', f'avatar_quick_{variant}').raw
    image[10:10 + quick.shape[0], 10:10 + quick.shape[1]] = quick
    assert hud._match_quick_assist_agent_in(image, candidates, r) is agent

    chain = hud.ctx.template_loader.get_template('battle', f'avatar_chain_{variant}').raw
    for area, x in ((hud.area_chain_1, 3), (hud.area_chain_2, 14)):
        image = np.zeros((area.rect.height, area.rect.width, 3), dtype=np.uint8)
        image[6:6 + chain.shape[0], x:x + chain.shape[1]] = chain
        assert hud._match_chain_agent_in(image, candidates, area.rect) is agent


def test_switch_cooldown_uses_center_and_clears(hud: AutoBattleContext) -> None:
    """外圈全亮时仍按中心 44×44 的亮点占比写入、清除冷却。"""
    from zzz_od.auto_battle.auto_battle_state import BattleStateEnum

    screen = np.full((1080, 1920, 3), 255, dtype=np.uint8)
    r = hud.area_btn_switch.rect
    icon = screen[r.y1 + 26:r.y1 + 70, r.x1 + 26:r.x1 + 70]
    icon[:] = 99
    icon[:13] = 100
    icon[13, :8] = 100
    state = hud.state_record_service.get_state_recorder(BattleStateEnum.STATUS_SWITCH_COOLDOWN.value)
    assert state.last_record_time == -1
    hud._check_switch_cooldown(screen, 100.)
    assert state.last_record_time == 100.
    assert state.last_value == 0
    icon[13, 8] = 100
    hud._check_switch_cooldown(screen, 101.)
    assert (state.last_record_time, state.last_value) == (0, None)

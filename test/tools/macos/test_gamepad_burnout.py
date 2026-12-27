"""专业挑战室按计划核对燃竭模式与实际电量。"""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from zzz_od.application.charge_plan.charge_plan_config import ChargePlanItem
from zzz_od.operation.gamepad import expert_challenge as expert
from zzz_od.operation.gamepad.reserve_charge import reserve_plan_cost


def test_burnout_plan_cost_and_editor() -> None:
    from zzz_od.gui.view.one_dragon.charge_plan_interface import ChargePlanCard

    plan = ChargePlanItem.from_dict({'category_name': '专业挑战室', 'mission_type_name': '复写体·僭越者'})
    assert plan.estimated_charge_power == reserve_plan_cost(plan) == 40
    card = SimpleNamespace(plan=plan, burnout_box=Mock(), _emit_value=Mock())
    card.burnout_box.itemData.return_value = 'on'
    ChargePlanCard._on_burnout_changed(card, 1)
    card._emit_value.assert_called_once_with()
    saved = ChargePlanItem.from_dict(plan.to_dict())
    assert saved.plan_id == plan.plan_id
    assert saved.estimated_charge_power == reserve_plan_cost(saved) == 80
    op = expert.GamepadExpertChallenge(Mock(), saved, config=Mock())
    assert not op.bind_prepared_charge(40)
    assert op.bind_prepared_charge(80)


@pytest.mark.parametrize('mode', ['燃竭模式 RS OFF', '燃竭模式 OFF', '燃竭模式 RS ON OFF', ''])
def test_enable_requires_rs_and_fresh_on(monkeypatch: pytest.MonkeyPatch, mode: str) -> None:
    ctx = SimpleNamespace(controller=Mock(), run_context=Mock(), ocr=Mock())
    ctx.ocr.run_ocr.return_value = {}
    target = '复写体·僭越者'
    op = expert.GamepadSetBurnout(ctx, target, True)
    op.last_screenshot = Mock()
    op._after_round_wait = Mock()

    def read_area(context: object, image: object, area: str, screen: str) -> tuple[None, list[str]]:
        return None, [target if area == '手柄-副本标题' else mode]

    monkeypatch.setattr(expert, 'read_preset_area', read_area)
    assert not op.configure().is_success
    assert not op.configure().is_success
    if mode == '燃竭模式 RS OFF':
        ctx.controller.btn_tap.assert_called_once_with('right_stick_click')
        mode = '燃竭模式 RS ON'
        assert op.configure().is_success
        ctx.controller.btn_tap.assert_called_once()
    else:
        ctx.controller.btn_tap.assert_not_called()


def test_burnout_actual_team_cost_and_short_balance_bar() -> None:
    from pathlib import Path

    from one_dragon.base.matcher.ocr.onnx_ocr_matcher import (
        OnnxOcrMatcher,
        OnnxOcrParam,
    )
    from one_dragon.base.screen.profile_screen_context import ProfileScreenContext
    from one_dragon.utils import cv2_utils
    from zzz_od.operation.gamepad.charge_balance import GamepadReadChargeBalances
    from zzz_od.operation.gamepad.simulation_preset import read_preset_charge

    ocr = OnnxOcrMatcher(OnnxOcrParam(use_gpu=False, det_limit_side_len=1920))
    assert ocr.init_model()
    folder = Path(__file__).resolve().parents[3] / 'screens' / '专业挑战室'
    screens = ProfileScreenContext()
    screens.reload()
    ctx = SimpleNamespace(controller=Mock(), run_context=Mock(), ocr=ocr, screen_loader=screens)
    try:
        before = cv2_utils.read_image(str(folder / 'ios_expert_ready_80.webp'))
        assert read_preset_charge(ctx, before) == (102, 80)
        op = GamepadReadChargeBalances(ctx)
        op._daily_visible = Mock(return_value=True)
        op.last_screenshot = cv2_utils.read_image(str(folder / 'ios_expert_after_80.webp'))
        assert op._read_handbook() == (22, 82, 5)
    finally:
        ocr.cleanup()

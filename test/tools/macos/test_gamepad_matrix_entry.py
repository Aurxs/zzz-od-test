"""矩阵行动周期入口及编队的按键边界。"""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from zzz_od.operation.gamepad.lost_void import (
    GamepadLostVoidChooseMission,
    GamepadMatrixTeamEntry,
)


@pytest.mark.parametrize('missing', ['按钮-周期', '区域-矩阵行动', '按钮-前往挑战', '手柄-前往挑战焦点', None])
def test_matrix_entry_requires_all_markers(missing: str | None) -> None:
    ctx = SimpleNamespace(controller=Mock())
    op = GamepadLostVoidChooseMission(ctx, '矩阵行动')
    op._after_round_wait = Mock()
    op.check_and_update_current_screen = Mock(return_value=None)
    op.round_by_find_area = Mock(side_effect=lambda img, screen, name: SimpleNamespace(is_success=name != missing))
    op.choose_mission()
    op.choose_mission()
    if missing is None:
        ctx.controller.btn_tap.assert_called_once_with('south')
    else:
        ctx.controller.btn_tap.assert_not_called()


def test_matrix_next_never_repeats_start() -> None:
    ctx = SimpleNamespace(controller=Mock())
    op = GamepadMatrixTeamEntry(ctx)
    op._after_round_wait = Mock()
    op.check_and_update_current_screen = Mock(side_effect=[None, '迷失之地-矩阵行动-编队选择'])
    op.round_by_find_area = Mock(return_value=SimpleNamespace(is_success=True))
    assert not op.enter_team().is_success
    assert not op.enter_team().is_success
    assert op.enter_team().is_success
    ctx.controller.btn_tap.assert_called_once_with('start')


@pytest.mark.parametrize('idx,names', [(20, ['编队1']), (0, ['编队1', '编队 1']), (0, [''])])
def test_matrix_does_not_confirm_ambiguous_preset(idx: int, names: list[str]) -> None:
    from zzz_od.operation.gamepad.matrix_party import GamepadMatrixPreset

    ctx = SimpleNamespace(
        controller=Mock(), team_config=SimpleNamespace(team_list=[SimpleNamespace(name=n) for n in names]),
        lost_void=SimpleNamespace(challenge_config=SimpleNamespace(predefined_team_idx=idx)),
    )
    op = GamepadMatrixPreset(ctx)
    op._after_round_wait = Mock()
    assert op.select().is_fail
    ctx.controller.btn_tap.assert_not_called()


def test_matrix_real_support_focus_and_weapon_priority() -> None:
    from pathlib import Path

    from one_dragon.base.matcher.ocr.onnx_ocr_matcher import (
        OnnxOcrMatcher,
        OnnxOcrParam,
    )
    from one_dragon.base.screen.profile_screen_context import ProfileScreenContext
    from one_dragon.utils import cv2_utils
    from zzz_od.operation.gamepad.matrix_party import GamepadMatrixSupport

    folder = Path(__file__).resolve().parents[3] / 'screens' / '迷失之地-矩阵行动-编队选择'
    ocr = OnnxOcrMatcher(OnnxOcrParam(use_gpu=False, det_limit_side_len=1920))
    assert ocr.init_model()
    screens = ProfileScreenContext()
    screens.reload()
    priority: list[str] = []
    cfg = SimpleNamespace(clear_artifact_priority_in_battle=priority.clear, artifact_priority_in_battle=priority)
    ctx = SimpleNamespace(controller=Mock(), ocr=ocr, screen_loader=screens, lost_void=SimpleNamespace(challenge_config=cfg))
    op = GamepadMatrixSupport(ctx)
    op._after_round_wait = Mock()
    op.check_and_update_current_screen = Mock(return_value=op.SCREEN)
    try:
        for frame in ('support0', 'support1', 'support2', 'supportback'):
            op.last_screenshot = cv2_utils.read_image(str(folder / f'ios_{frame}.webp'))
            result = op.select()
        assert result.is_success and priority == ['防护']
        assert [c.args[0] for c in ctx.controller.btn_tap.call_args_list] == ['south', 'south', 'east']
    finally:
        ocr.cleanup()

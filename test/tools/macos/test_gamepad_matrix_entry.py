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

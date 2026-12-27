"""验证走格在镜头重排后按棋盘相对位置核对。"""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from one_dragon.base.geometry.rectangle import Rect
from one_dragon.base.matcher.match_result import MatchResult, MatchResultList
from zzz_od.hollow_zero.game_data.hollow_zero_event import HollowZeroEntry
from zzz_od.hollow_zero.hollow_map.hollow_zero_map import (
    HollowZeroMap,
    HollowZeroMapNode,
)
from zzz_od.operation.gamepad import hollow_eval_battle, hollow_eval_board
from zzz_od.operation.gamepad.hollow_eval_board import (
    GamepadHollowEvalStep,
    _board_cells,
    board_moved_one_tile,
)
from zzz_od.operation.gamepad.hollow_eval_door import GamepadHollowEvalDoor
from zzz_od.operation.gamepad.hollow_eval_event import GamepadHollowEvalEvent
from zzz_od.operation.gamepad.hollow_eval_exit import GamepadHollowEvalSuspend
from zzz_od.operation.gamepad.hollow_eval_path import route_around_loop


def _board(positions: tuple[int, ...], current: int) -> HollowZeroMap:
    nodes = [
        HollowZeroMapNode(
            Rect(x - 25, 375, x + 25, 425),
            HollowZeroEntry(f'{index:04d}-{name}'),
            confidence=0.95,
        )
        for index, (name, x) in enumerate(zip(('当前', '齿轮硬币箱', '侵蚀', '休息区'), positions, strict=True))
    ]
    edges = {0: [1], 1: [0, 2], 2: [1, 3], 3: [2]}
    return HollowZeroMap(nodes, current, edges)


def test_board_shift_uses_two_anchors_instead_of_screen_coordinates() -> None:
    before = _board((440, 590, 740, 890), 0)
    after = _board((150, 330, 510, 690), 1)
    assert board_moved_one_tile(_board_cells(before), _board_cells(after), (1, 0))
    assert not board_moved_one_tile(_board_cells(before), _board_cells(after), (-1, 0))
    assert not board_moved_one_tile({(3, 0): '休息区'}, {(2, 0): '休息区'}, (1, 0))


def test_two_rows_can_match_even_with_repeated_categories_and_lost_column() -> None:
    names = ('齿轮硬币箱', '呼叫增援', '齿轮硬币箱', '邦布商人')
    before = {(x, y): name for y in (0, 1) for x, name in enumerate(names, 1)}
    after = {(x - 1, y): name for (x, y), name in before.items() if x > 1}
    assert board_moved_one_tile(before, after, (1, 0))
    assert not board_moved_one_tile(before, after, (0, 1))


def test_narrow_board_needs_an_independent_reward_for_one_remaining_landmark() -> None:
    before = {(1, 0): '齿轮硬币箱', (2, 0): '邦布商人'}
    after = {(1, 0): '邦布商人'}
    assert not board_moved_one_tile(before, after, (1, 0))
    assert board_moved_one_tile(before, after, (1, 0), reward_confirmed=True)
    assert not board_moved_one_tile(before, after, (0, -1), reward_confirmed=True)


@pytest.mark.parametrize(('floor', 'pressure', 'resonium', 'confirmed'), [
    (2, 60, 10, True),
    (2, 60, 9, False),
    (2, 50, 10, False),
    (3, 60, 10, False),
])
def test_narrow_capsule_lane_needs_both_board_rewards_and_the_same_floor(
    floor: int, pressure: int, resonium: int, confirmed: bool,
) -> None:
    op = GamepadHollowEvalStep(SimpleNamespace())
    op.moved_node = SimpleNamespace(entry=HollowZeroEntry('0026-扭蛋机'))
    op.direction = (1, 0)
    op.before = {(1, 0): '扭蛋机', (2, 0): '危机'}
    op._before_floor, op.floor = 2, floor
    op._before_reward, op._before_resonium_count = (50, 5205), 9
    op._reward_hud = Mock(return_value=(pressure, 5205))
    op._board_number = Mock(return_value=resonium)
    assert op._narrow_reward_receipt({(1, 0): '危机'}) is confirmed
    assert not op._narrow_reward_receipt({(2, 0): '危机'})


def test_cycle_replanning_preserves_directed_rails_to_a_reachable_goal() -> None:
    positions = [(300, 400), (150, 400), (300, 260), (450, 260)]
    names = ['当前', '空白已通行', '轨道-右', '业绩考察点']
    nodes = [
        HollowZeroMapNode(Rect(x - 25, y - 25, x + 25, y + 25), HollowZeroEntry(f'{i:04d}-{name}'))
        for i, ((x, y), name) in enumerate(zip(positions, names, strict=True))
    ]
    board = HollowZeroMap(nodes, 0, {0: [1, 2], 1: [0], 2: [3]})
    assert route_around_loop(board, [nodes[3]], {(-1, 0)}, set()) == (nodes[2], (0, -1), nodes[3])
    assert route_around_loop(board, [nodes[3]], {(-1, 0), (0, -1)}, set()) is None
    board.edges = {0: [1, 2], 1: [0], 3: [2]}
    assert route_around_loop(board, [nodes[3]], {(-1, 0)}, set()) is None


def test_white_tile_animation_never_drives_movement_and_requires_stable_layout() -> None:
    first = _board((440, 590, 740, 890), 0)
    target = first.nodes[2]
    target.path_first_node = first.nodes[1]
    selector = Mock(return_value=target)
    op = GamepadHollowEvalStep(SimpleNamespace(
        controller=Mock(), withered_domain=SimpleNamespace(get_next_to_move=selector, level_info=SimpleNamespace(phase=1)),
    ))
    op._after_round_wait = Mock()
    op.active_board = Mock(return_value=first)
    op._reward_hud = Mock(return_value=None)
    op.save_screenshot = Mock(return_value='私有棋盘图')
    frame = np.zeros((1080, 1920, 3), dtype=np.uint8)
    white = first.nodes[1].pos
    frame[white.y1:white.y2, white.x1:white.x2] = 255
    op.last_screenshot = frame
    for _ in range(2):
        assert op.move().status == '等待棋盘展开和稳定'
    op.save_screenshot.assert_called_once_with(prefix='macos_hollow_eval_board_expanding')
    frame[:] = 0
    assert op.move().status == '等待棋盘展开和稳定'
    selector.assert_not_called()
    op.ctx.controller.btn_tap.assert_not_called()
    assert op.move().status == '等待走格后的新画面'
    selector.assert_called_once_with(first)
    op.ctx.controller.btn_tap.assert_called_once_with('dpad_right')


def test_step_does_not_repeat_until_actual_movement() -> None:
    before = _board((440, 590, 740, 890), 0)
    after = _board((150, 330, 510, 690), 1)
    before.nodes[2].path_first_node = before.nodes[1]
    context = SimpleNamespace(
        get_next_to_move=Mock(return_value=before.nodes[2]), update_context_after_move=Mock(),
        level_info=SimpleNamespace(phase=1),
    )
    op = GamepadHollowEvalStep(SimpleNamespace(controller=Mock(), withered_domain=context), reuse_run=True)
    op._after_round_wait = Mock()
    op.active_board = Mock(side_effect=[before, before, after])
    op.save_screenshot = Mock(return_value='新棋盘')
    for time in (101, 102):
        op.last_screenshot_time = time
        assert not op.move().is_success
        context.update_context_after_move.assert_not_called()
    op.last_screenshot_time = 103
    assert op.move().is_success
    op.ctx.controller.btn_tap.assert_called_once_with('dpad_right')
    context.update_context_after_move.assert_called_once_with(before, before.nodes[1], update_current=False)


def test_pending_event_entry_requires_same_node_and_a_new_frame() -> None:
    before = _board((440, 590, 740, 890), 0)
    before.nodes[1].entry = HollowZeroEntry('0042-邦布商人')
    updater = Mock()
    op = GamepadHollowEvalStep(SimpleNamespace(withered_domain=SimpleNamespace(update_context_after_move=updater)))
    op.before_board = before
    op.moved_node = before.nodes[1]
    op.direction = (1, 0)
    op._last_frame_time = op.last_screenshot_time = 10
    assert not op.confirm_event_entry('邦布商人')
    op.last_screenshot_time = 11
    assert not op.confirm_event_entry('呼叫增援')
    updater.assert_not_called()
    assert op.confirm_event_entry('邦布商人')
    updater.assert_called_once_with(before, before.nodes[1], update_current=False)


def _word(x: int, y: int) -> MatchResultList:
    result = MatchResultList()
    result.append(MatchResult(1, x, y, 15, 20))
    return result


def test_s_door_requires_its_own_prompt_and_confirms_once() -> None:
    op = GamepadHollowEvalDoor(SimpleNamespace(controller=Mock(), tm=Mock()))
    op._after_round_wait = Mock()
    op.save_screenshot = Mock(return_value='开门图')
    op.last_screenshot = np.zeros((1080, 1920, 3), dtype=np.uint8)
    panel = np.zeros((110, 690, 3), dtype=np.uint8)
    panel[:, 139:] = (230, 220, 0)
    words = {'开门': _word(171, 31), '上一场『守门人』战斗获得S评价可通过': _word(173, 61)}
    op.navigation._read_area = Mock(return_value=(panel, words))
    op.ctx.tm.match_template.return_value.max = None
    assert not op.open().is_success
    op.ctx.controller.btn_tap.assert_not_called()
    op.ctx.tm.match_template.return_value.max = object()
    assert op.open().is_success
    assert not op.open().is_success
    op.ctx.controller.btn_tap.assert_called_once_with('south')


def test_s_door_preempts_pending_battle_without_counting_a_move(monkeypatch: pytest.MonkeyPatch) -> None:
    op = hollow_eval_board.GamepadHollowEvalExplore(SimpleNamespace(controller=Mock()))
    op._after_round_wait = Mock()
    op.door.try_open = Mock(return_value=op.round_success('已请求开门'))
    battle = Mock(return_value=True)
    monkeypatch.setattr(hollow_eval_board, 'is_native_battle', battle)
    op.step.direction = (1, 0)
    op._combat_wait_until = 100.0
    assert op.explore().status == '已请求开门'
    battle.assert_not_called()
    assert op.step.direction is None and op._combat_wait_until is None and op.completed == 0


def test_loan_selection_moves_to_refusal_and_requires_its_focus() -> None:
    refuse = SimpleNamespace(option_name='不需要借款', ocr_word='不需要借款')
    loan = SimpleNamespace(option_name='借888齿轮硬币', ocr_word='借888齿轮硬币')
    data = SimpleNamespace(get_normal_event_by_name=Mock(return_value=SimpleNamespace(options=(loan, refuse))))
    op = GamepadHollowEvalEvent(SimpleNamespace(controller=Mock(), withered_domain=SimpleNamespace(data_service=data)))
    op._after_round_wait = Mock()
    image = np.zeros((740, 820, 3), dtype=np.uint8)
    op.last_screenshot_time = 30
    op._choose_right_option(
        '投机客', image, {'A': _word(190, 320), '借888齿轮硬币': _word(350, 330), '不需要借款': _word(350, 630)},
        [Rect(230, 290, 820, 370)],
    )
    op.last_screenshot_time = 31
    op._choose_right_option(
        '投机客', image, {'A': _word(190, 630), '借888齿轮硬币': _word(350, 330), '不需要借款': _word(350, 630)},
        [Rect(230, 600, 820, 680)],
    )
    assert [call.args[0] for call in op.ctx.controller.btn_tap.call_args_list] == ['dpad_down', 'south']


def test_existing_suspend_dialog_requires_this_operation_to_request_it() -> None:
    op = GamepadHollowEvalSuspend(SimpleNamespace(controller=Mock()))
    op._after_round_wait = Mock()
    op.last_screenshot = np.zeros((1080, 1920, 3), dtype=np.uint8)
    modal = {'是否确认暂停空洞探索，返回街区？': _word(100, 20)}
    op.navigation._read_area = Mock(return_value=(op.last_screenshot, modal))
    assert op.leave().is_fail
    op.ctx.controller.btn_tap.assert_not_called()


def test_combat_guard_stops_strategy_before_wrapping_a_valid_return(monkeypatch: pytest.MonkeyPatch) -> None:
    context = SimpleNamespace(controller=Mock(), auto_battle_context=Mock(), run_context=Mock(),
                              withered_domain=SimpleNamespace(app_id='hollow_eval_speed'), current_instance_idx=1)
    op = hollow_eval_battle.GamepadHollowEvalBattle(context)
    op._after_round_wait = Mock()
    op.last_screenshot = np.zeros((1080, 1920, 3), dtype=np.uint8)
    monkeypatch.setattr(hollow_eval_battle, 'is_native_battle', Mock(return_value=False))
    assert not op.prepare().is_success
    context.controller.begin_battle_input_scope.assert_not_called()
    op._active = True
    op._in_return_scene = Mock(return_value=True)
    op.save_screenshot = Mock()
    monkeypatch.setattr(hollow_eval_battle, 'MacBattleHudGuard', Mock(return_value=Mock(return_value=False)))
    assert op.fight().is_success
    context.auto_battle_context.stop_auto_battle.assert_called_once()
    context.controller.btn_tap.assert_not_called()


def test_merit_milestone_requires_current_floor_and_stable_board() -> None:
    context = SimpleNamespace(level_info=SimpleNamespace(level=2, phase=1))
    op = GamepadHollowEvalStep(SimpleNamespace(controller=Mock(), withered_domain=context), stop_on_merit=True)
    op._after_round_wait = Mock()
    op.save_screenshot = Mock(return_value='第三层考察点已核')
    board = _board((440, 590, 740, 890), 0)
    op._confirmed_merit_floor = 2
    op.floor = 3
    assert op._merit_stop(board) is None
    op._confirmed_merit_floor = 3
    op.merit_award_floor = 3
    assert not op._merit_stop(board).is_success
    result = op._merit_stop(board)
    assert result.status == op.STATUS_READY_TO_LEAVE
    assert result.data == {
        'floor': 3, 'empty_merit_tile': False, 'screenshot': '第三层考察点已核', 'weekly_cap_screenshot': None,
    }
    op.ctx.controller.btn_tap.assert_not_called()


def test_closed_award_counts_once_and_next_expedition_clears_it() -> None:
    op = hollow_eval_board.GamepadHollowEvalExplore(SimpleNamespace())
    op._after_round_wait = Mock()
    op.merit_receipt._after_round_wait = Mock()
    op.merit_receipt.try_confirm = Mock(return_value=None)
    op.merit_receipt.pending = (30, '当前回执')
    op.merit_receipt.requested_frame = 10
    op.step.active_board = Mock(return_value=_board((440, 590, 740, 890), 0))
    op.step.floor = 2
    op.last_screenshot_time = 11
    assert '30' in op._handle_merit_receipt().status
    assert op._handle_merit_receipt() is None
    assert op.merit_receipts == [(30, '当前回执')] and op.step.merit_award_floor == 2
    op.handle_init()
    assert not op.merit_receipts and op.step.merit_award_floor is None


def test_short_loop_can_return_to_mainline_without_inheriting_an_award() -> None:
    positions = [(400, 500), (240, 500), (240, 380), (560, 500)]
    labels = ('当前', '开启的门', '传送点', '诡雾')
    nodes = [
        HollowZeroMapNode(Rect(x - 25, y - 25, x + 25, y + 25), HollowZeroEntry(f'{i:04d}-{label}'), confidence=0.95)
        for i, ((x, y), label) in enumerate(zip(positions, labels, strict=True))
    ]
    board = HollowZeroMap(nodes, 0, {0: [1, 3], 1: [0, 2], 2: [1], 3: [0]})
    nodes[3].path_first_node = nodes[3]
    hollow = SimpleNamespace(level_info=SimpleNamespace(level=2, phase=1), get_next_to_move=Mock(return_value=nodes[3]),
                             _get_avoid=Mock(return_value=[]))
    op = GamepadHollowEvalStep(SimpleNamespace(controller=Mock(), withered_domain=hollow))
    op._after_round_wait = Mock()
    op.save_screenshot = Mock(return_value='棋盘')
    op.active_board = Mock(return_value=board)
    op.floor = 2
    landmarks = tuple(sorted((cell, name) for cell, name in _board_cells(board).items() if name in op.LANDMARKS))
    op._recent_routes.append(((2, 1, landmarks, None), (1, 0)))
    assert not op.move().is_fail
    op.ctx.controller.btn_tap.assert_called_once_with('dpad_left')
    assert op._mainline_phase == (2, 1) and op.merit_award_floor is None


@pytest.mark.parametrize('empty_tile', [False, True])
def test_unproven_third_floor_or_empty_tile_keeps_the_expedition(empty_tile: bool) -> None:
    context = SimpleNamespace(level_info=SimpleNamespace(level=3, phase=2))
    op = GamepadHollowEvalStep(SimpleNamespace(controller=Mock(), withered_domain=context), stop_on_merit=True)
    op._after_round_wait = Mock()
    op.save_screenshot = Mock(return_value='现场')
    board = _board((440, 590, 740, 890), 0)
    if empty_tile:
        board.nodes[1].entry = HollowZeroEntry('0073-业绩考察点空')
    op.floor = 3
    assert not op._merit_stop(board).is_success
    result = op._merit_stop(board)
    assert result.is_fail and result.data['weekly_cap_screenshot'] is None
    op.ctx.controller.btn_tap.assert_not_called()


def test_known_battle_entry_waits_for_hud_without_more_board_input(monkeypatch: pytest.MonkeyPatch) -> None:
    explore = hollow_eval_board.GamepadHollowEvalExplore(SimpleNamespace(controller=Mock()))
    explore._after_round_wait = Mock()
    explore._stalled_frames = 8
    explore._combat_wait_until = 40
    explore.event.identify_entry = Mock(return_value=None)
    explore.event.try_respond = Mock(return_value=None)
    explore.step.move = Mock()
    monkeypatch.setattr(hollow_eval_board, 'is_native_battle', Mock(return_value=False))
    monkeypatch.setattr(hollow_eval_board.time, 'monotonic', Mock(return_value=20))
    result = explore.explore()
    assert not result.is_fail and '等待过场' in result.status
    explore.step.move.assert_not_called()
    explore.ctx.controller.btn_tap.assert_not_called()


def test_mid_battle_result_does_not_confirm_final_b_prompt() -> None:
    op = hollow_eval_battle.GamepadHollowEvalBattleResult(SimpleNamespace(controller=Mock()))
    op._after_round_wait = Mock()
    op.last_screenshot = np.zeros((1080, 1920, 3), dtype=np.uint8)
    op.round_by_find_area = Mock(return_value=SimpleNamespace(is_success=True))
    op._has_result_action = Mock(side_effect=lambda _, icon, _label: icon == 'B')
    op.navigation._read_area = Mock(return_value=(None, {}))
    assert not op.confirm().is_success
    op.ctx.controller.btn_tap.assert_not_called()


def test_fake_neighbor_waits_for_fresh_real_edge() -> None:
    from one_dragon.base.operation.operation_round_result import (
        OperationRoundResultEnum,
    )

    board = _board((440, 590, 740, 890), 0)
    board.nodes[2].path_first_node = board.nodes[1]
    fake = SimpleNamespace(path_first_node=object())
    context = SimpleNamespace(get_next_to_move=Mock(side_effect=[fake, board.nodes[2]]),
                              level_info=SimpleNamespace(phase=1))
    op = GamepadHollowEvalStep(SimpleNamespace(controller=Mock(), withered_domain=context), reuse_run=True)
    op._after_round_wait = Mock()
    op.active_board = Mock(return_value=board)
    op.save_screenshot = Mock(return_value='新棋盘')
    op.last_screenshot_time = 101
    assert op.move().result == OperationRoundResultEnum.RETRY
    assert op.move().result == OperationRoundResultEnum.RETRY
    op.ctx.controller.btn_tap.assert_not_called()
    op.last_screenshot_time = 102
    op.move()
    op.ctx.controller.btn_tap.assert_called_once_with('dpad_right')


@pytest.mark.parametrize('moved', [True, False])
@pytest.mark.parametrize('deadline', [10, 68])
def test_event_only_crisis_requires_displacement(monkeypatch: pytest.MonkeyPatch, moved: bool, deadline: int) -> None:
    board = _board((440, 590, 740, 890), 0)
    board.nodes[1].entry = HollowZeroEntry('0040-危机')
    after = _board((150, 330, 510, 690), 1) if moved else board
    context = SimpleNamespace(controller=Mock(), withered_domain=Mock())
    explore = hollow_eval_board.GamepadHollowEvalExplore(context)
    explore._after_round_wait = Mock()
    explore.save_screenshot = Mock()
    explore._combat_wait_until = deadline
    explore.last_screenshot_time = 100
    explore.event.identify_entry = Mock(return_value=None)
    explore.event.try_respond = Mock(return_value=None)
    explore.step._after_round_wait = Mock()
    explore.step.save_screenshot = Mock()
    explore.step.direction = (1, 0)
    explore.step.before_board = board
    explore.step.before = _board_cells(board)
    explore.step.moved_node = board.nodes[1]
    explore.step.active_board = Mock(return_value=after)
    monkeypatch.setattr(hollow_eval_board, 'is_native_battle', Mock(return_value=False))
    monkeypatch.setattr(hollow_eval_board.time, 'monotonic', Mock(return_value=50))
    assert explore.explore().is_fail is (not moved and deadline <= 50)
    assert explore.completed == int(moved)
    context.controller.btn_tap.assert_not_called()


def test_elite_helper_requires_shop_lane_and_icon() -> None:
    from one_dragon.base.matcher.template_matcher import TemplateMatcher
    from one_dragon.base.screen.template_loader import TemplateLoader

    loader = TemplateLoader()
    op = GamepadHollowEvalStep(SimpleNamespace(tm=TemplateMatcher(loader)))
    op.last_screenshot = np.zeros((1080, 1920, 3), dtype=np.uint8)
    nodes = [HollowZeroMapNode(Rect(x, 345, x + 256, 604), HollowZeroEntry(name), confidence=0.98)
             for x, name in zip((560, 830, 1100), ('0000-当前', '0001-未知', '0019-邦布商人'), strict=True)]
    board = HollowZeroMap(nodes, 0, {0: [1], 1: [0, 2], 2: [1]})
    assert not op._elite_helper(board, nodes[1])
    icon = loader.get_template('ios_gamepad', 'hollow_elite_bangboo').raw
    op.last_screenshot[416:416 + icon.shape[0], 860:860 + icon.shape[1]] = icon
    assert op._elite_helper(board, nodes[1])
    nodes[2].entry = HollowZeroEntry('0002-危机')
    assert not op._elite_helper(board, nodes[1])


def test_portal_requires_changed_stable_layout_on_same_floor() -> None:
    op = GamepadHollowEvalStep(SimpleNamespace())
    op._before_floor = op.floor = 2
    op.direction = (0, -1)
    op.moved_node = SimpleNamespace(entry=SimpleNamespace(entry_name='传送点'))
    op.before = {(0, -1): '传送点', (1, 0): '空白未通行'}
    cells = {(i, 0): name for i, name in enumerate(
        ['危机', '失联', '呼叫增援', '齿轮硬币箱', '房屋残骸', '通道'], start=1)}
    assert not op._same_floor_portal(op.before)
    assert not op._same_floor_portal(cells)
    assert op._same_floor_portal(cells)
    op.floor = 3
    assert not op._same_floor_portal(cells)
    op.floor = 2
    op.moved_node.entry.entry_name = '危机'
    assert not op._same_floor_portal(cells)


def test_withered_rest_area_requires_pressure_reset_and_stable_layout() -> None:
    step = GamepadHollowEvalStep(SimpleNamespace(controller=Mock()), reuse_run=True)
    step.use_challenge_route = True
    step.floor = step._before_floor = 1
    step._before_reward = (90, 1436)
    step._reward_hud = Mock(side_effect=[(90, 1436), (0, 1436), (0, 1436)])
    layout = {(0, -1): '休息区', (2, 0): '休息区', (2, -1): '休息区', (1, 0): '危机'}
    assert not step._entered_rest_area(layout)
    assert not step._entered_rest_area(layout)
    assert step._entered_rest_area(layout)
    step.reset_move()
    assert not step._entered_rest_area(layout)


def test_withered_keeps_guardian_target_but_does_not_reverse_in_corridor() -> None:
    board = _board((440, 590, 740, 890), 1)
    goal = board.nodes[3]
    goal.entry = HollowZeroEntry('0040-守门人')
    goal.path_first_node = board.nodes[0]
    context = SimpleNamespace(
        get_next_to_move=Mock(return_value=goal), _get_avoid=Mock(return_value=[]),
        level_info=SimpleNamespace(phase=1),
    )
    op = GamepadHollowEvalStep(SimpleNamespace(controller=Mock(), withered_domain=context), reuse_run=True)
    op.use_challenge_route = True
    op._after_round_wait = Mock()
    op.active_board = Mock(return_value=board)
    op.save_screenshot = Mock()
    op.last_screenshot_time = 10
    op.move()
    op.ctx.controller.btn_tap.assert_called_once_with('dpad_right')
    assert op.moved_node is board.nodes[2]


@pytest.mark.parametrize('revealed', ['空白未通行', '插件获取', '齿轮硬币箱', '鸣徽催化剂'])
def test_breaking_wall_does_not_count_as_a_move(monkeypatch: pytest.MonkeyPatch, revealed: str) -> None:
    board = _board((440, 590, 740, 890), 0)
    board.nodes[1].entry = HollowZeroEntry('0023-残破的障碍物', can_visited_times=5)
    ctx = SimpleNamespace(controller=Mock(), withered_domain=Mock())
    step = GamepadHollowEvalStep(ctx, reuse_run=True)
    step.use_challenge_route = True
    step._after_round_wait = Mock()
    step.direction = (1, 0)
    step.floor = step._before_floor = 2
    step.moved_node = board.nodes[1]
    step.before_board = board
    step.before = {(1, 0): '残破的障碍物', (1, 2): '侵蚀', (2, 3): '传送点', (3, 1): '危机'}
    step.active_board = Mock(return_value=board)
    step.last_screenshot_time = 12
    step._direction_inputs = 1
    step._recent_routes.append(((2, 1, (), None), (1, 0)))
    cells = dict(step.before)
    monkeypatch.setattr(hollow_eval_board, '_board_cells', lambda _board: cells)
    assert '等待相邻' in step.move().status
    ctx.controller.btn_tap.assert_called_once_with('dpad_right')
    step.last_screenshot_time += 2
    board.nodes[1].entry = HollowZeroEntry(f"0001-{revealed}")
    cells[1, 0] = revealed
    assert '重新寻路' in step.move().status
    assert not step._recent_routes
    ctx.withered_domain.update_context_after_move.assert_not_called()
    assert step.direction is None


def test_unknown_middle_cannot_shorten_the_withered_route() -> None:
    board = _board((440, 590, 740, 890), 0)
    board.nodes[2].entry = HollowZeroEntry('0000-未知')
    assert route_around_loop(board, [board.nodes[3]], set(), set(), exclude_unknown=True) is None
    board.edges[1].append(3)
    assert route_around_loop(board, [board.nodes[3]], set(), set(), exclude_unknown=True)[0] is board.nodes[1]


def test_withered_avoids_locked_shortcut_but_allows_only_gate() -> None:
    board = _board((440, 590, 740, 890), 1)
    board.nodes[0].entry = HollowZeroEntry('0020-门扉禁闭-财富')
    board.nodes[2].entry = HollowZeroEntry('0040-危机')
    board.edges = {1: [0, 2], 0: [3], 2: [3]}
    goal = board.nodes[3]
    assert route_around_loop(board, [goal], set(), {'危机'}, exclude_unknown=True)[0] == board.nodes[2]
    board.edges[1] = [0]
    assert route_around_loop(board, [goal], set(), {'危机'}, exclude_unknown=True)[0] == board.nodes[0]


@pytest.mark.parametrize('key', ['bangboo', 'text'])
def test_shop_rest_requires_distinct_icon_and_pressure_drop(key: str) -> None:
    from one_dragon.base.matcher.template_matcher import TemplateMatcher
    from one_dragon.base.screen.template_loader import TemplateLoader

    loader = TemplateLoader()
    op = GamepadHollowEvalStep(SimpleNamespace(tm=TemplateMatcher(loader)))
    op.last_screenshot = np.zeros((1080, 1920, 3), dtype=np.uint8)
    nodes = [HollowZeroMapNode(Rect(x, 345, x + 256, 604), HollowZeroEntry(name), confidence=0.98)
             for x, name in zip((560, 830, 1100), ('0000-当前', '0001-未知', '0019-邦布商人'), strict=True)]
    board = HollowZeroMap(nodes, 0, {0: [1], 1: [0, 2], 2: [1]})
    assert not op._shop_rest(board, nodes[1])
    icon = loader.get_template('ios_gamepad', f'hollow_rest_{key}').raw
    op.last_screenshot[421:421 + icon.shape[0], 862:862 + icon.shape[1]] = icon
    assert op._shop_rest(board, nodes[1])
    assert not op._elite_helper(board, nodes[1])
    op.before = {(1, 0): '休息区', (2, 0): '邦布商人'}
    op.moved_node = SimpleNamespace(entry=SimpleNamespace(entry_name='休息区'))
    op.direction = (1, 0)
    op.floor = op._before_floor = 1
    op._before_reward = (90, 1807)
    op._reward_hud = Mock(side_effect=[(90, 1807), (60, 1807)])
    assert not op._narrow_reward_receipt({(1, 0): '邦布商人'})
    assert op._narrow_reward_receipt({(1, 0): '邦布商人'})


@pytest.mark.parametrize('has_exit', [True, False])
def test_post_merit_hidden_exit_uses_original_route_only_when_no_exit_exists(has_exit: bool) -> None:
    board = _board((440, 590, 740, 890), 0)
    if has_exit:
        board.nodes[3].entry = HollowZeroEntry('0032-传送点')
        board.edges[2] = [1]
    board.nodes[1].path_first_node = board.nodes[1]
    ctx = SimpleNamespace(
        controller=Mock(), withered_domain=SimpleNamespace(
            level_info=SimpleNamespace(level=2, phase=2), get_next_to_move=Mock(return_value=board.nodes[1]),
            _get_avoid=Mock(return_value=[]),
        ),
    )
    step = GamepadHollowEvalStep(ctx, stop_on_merit=True)
    step.merit_award_floor = step.floor = 2
    step._after_round_wait = Mock()
    step.active_board = Mock(return_value=board)
    step.save_screenshot = Mock()
    assert step.move().is_fail is has_exit
    assert ctx.controller.btn_tap.call_count == int(not has_exit)


def test_last_coin_box_can_reset_pressure_only_with_balance_and_shop_shift() -> None:
    step = GamepadHollowEvalStep(SimpleNamespace(controller=Mock()))
    step.before = {(1, 0): '齿轮硬币箱', (2, 0): '邦布商人'}
    step.direction = (1, 0)
    step.floor = step._before_floor = 1
    step.moved_node = SimpleNamespace(entry=SimpleNamespace(entry_name='齿轮硬币箱'))
    step._before_reward = (90, 2231)
    step._reward_hud = Mock(side_effect=[(0, 2231), (0, 2761), (0, 2761)])
    assert not step._narrow_reward_receipt({(1, 0): '邦布商人'})
    assert not step._narrow_reward_receipt({(2, 0): '邦布商人'})
    assert step._narrow_reward_receipt({(1, 0): '邦布商人'})


def test_blue_animation_in_same_column_is_not_three_guardians() -> None:
    from pathlib import Path

    import cv2

    path = Path(__file__).resolve().parents[3] / 'screens' / '零号空洞-事件' / '手柄-棋盘蓝紫过渡.webp'
    screen = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    nodes = [
        HollowZeroMapNode(Rect(x - 75, y - 65, x + 75, y + 65), HollowZeroEntry('0040-守门人'))
        for x, y in ((659, 636), (662, 360), (661, 499))
    ]
    assert hollow_eval_board._has_white_tiles(screen, HollowZeroMap(nodes, 0, {}))
    assert not hollow_eval_board._has_white_tiles(screen, HollowZeroMap(nodes[:1], 0, {}))


def test_blind_box_transition_requires_new_exit_and_stable_map() -> None:
    step = GamepadHollowEvalStep(SimpleNamespace())
    step.moved_node = SimpleNamespace(entry=SimpleNamespace(entry_name='盲盒区域'))
    step._before_floor = step.floor = 1
    step.direction = (1, 0)
    step.before = {(1, 0): '盲盒区域', (0, 1): '危机', (2, 0): '齿轮硬币箱'}
    after = {(i, 0): '空白未通行' for i in range(1, 8)}
    assert not step._same_floor_portal(after)
    assert not step._same_floor_portal(after)
    after[(4, 0)] = '不宜久留'
    assert not step._same_floor_portal(after)
    assert step._same_floor_portal(after)


@pytest.mark.parametrize('row,coins', [
    ({(1, 0): '危机', (2, 0): '齿轮硬币箱', (3, 0): '齿轮硬币箱', (4, 0): '邦布商人', (5, 0): '守门人'}, (2814, 2867)),
    ({(1, 0): '齿轮硬币箱', (2, 0): '齿轮硬币箱', (3, 0): '齿轮硬币箱', (4, 0): '危机'}, (4992, 5522)),
])
def test_identical_coin_rows_need_both_reward_and_exact_row_collapse(
    row: dict[tuple[int, int], str], coins: tuple[int, int],
) -> None:
    op = GamepadHollowEvalStep(SimpleNamespace())
    op.direction = (0, 1)
    op.floor = op._before_floor = 1
    op.moved_node = SimpleNamespace(entry=SimpleNamespace(entry_name='齿轮硬币箱'))
    op._before_reward = (40, coins[0])
    op._reward_hud = Mock(side_effect=[(40, coins[0]), (50, coins[1]), (50, coins[1])])
    op.before = row | {(x, 1): name for (x, _), name in row.items()} | {(0, 1): '齿轮硬币箱'}
    assert not op._narrow_reward_receipt(row)
    assert op._narrow_reward_receipt(row)
    assert not op._narrow_reward_receipt(dict(list(row.items())[:-1]))


@pytest.mark.parametrize(('x', 'sign', 'seconds'), [(588, -1, .18), (899, -1, .1), (1120, 1, .135), (1500, 1, .18)])
def test_hollow_turn_uses_calibrated_stick_only_on_mac(x: int, sign: int, seconds: float) -> None:
    from zzz_od.hollow_zero.hollow_battle import HollowBattle

    ctx = SimpleNamespace(controller=Mock(), project_config=SimpleNamespace(screen_standard_width=1920),
                          macos_config=SimpleNamespace(turn_distance_per_second=771.9, turn_stick_amplitude=.5))
    battle = SimpleNamespace(ctx=ctx)
    hollow_eval_battle._GamepadHollowBattle._turn_to_marker(battle, x)
    ctx.controller.move_camera.assert_called_once_with(sign * .5, 0, press_time=pytest.approx(seconds, abs=.001))
    ctx.controller.turn_by_distance.assert_not_called()
    HollowBattle._turn_to_marker(battle, x)
    ctx.controller.turn_by_distance.assert_called_once_with(sign * 50)


@pytest.mark.parametrize('won', [False, True])
def test_floor_result_discards_only_confirmed_previous_board(monkeypatch: pytest.MonkeyPatch, won: bool) -> None:
    from one_dragon.base.operation.operation_base import OperationResult

    ctx = SimpleNamespace(controller=Mock(), withered_domain=Mock())
    explore = hollow_eval_board.GamepadHollowEvalExplore(ctx)
    explore._after_round_wait = Mock()
    explore._handle_merit_receipt = Mock(return_value=None)
    explore.door.try_open = Mock(return_value=None)
    explore.last_screenshot = np.zeros((1080, 1920, 3), dtype=np.uint8)
    explore.round_by_find_area = Mock(return_value=SimpleNamespace(is_success=True))
    explore.step.direction = (1, 0)
    explore.step.before_path = '上一层移动前'
    explore._combat_wait_until = 10
    explore.event._last_action = ('守门人入口', '进入守门人战斗')
    monkeypatch.setattr(hollow_eval_board, 'is_native_battle', Mock(return_value=False))
    child = Mock()
    child.return_value.execute.return_value = OperationResult(won, '进入下层' if won else '未核实')
    monkeypatch.setattr(hollow_eval_board, 'GamepadHollowEvalBattleResult', child)
    assert explore.explore().is_fail != won
    assert (explore.step.direction is None) == won
    assert (explore.step.before_path is None) == won
    assert (explore._combat_wait_until is None) == won
    assert (explore.event._last_action is None) == won
    assert explore.completed == 0
    assert ctx.withered_domain.update_to_next_level.call_count == int(won)
    ctx.controller.btn_tap.assert_not_called()


def test_withered_reuses_corridor_only_for_a_different_target() -> None:
    board = _board((440, 590, 740, 890), 1)
    goal = board.nodes[3]
    goal.entry = HollowZeroEntry('0040-传送点')
    goal.path_first_node = board.nodes[2]
    context = SimpleNamespace(
        get_next_to_move=Mock(return_value=goal), _get_avoid=Mock(return_value=[]),
        level_info=SimpleNamespace(phase=1, level=2),
    )
    op = GamepadHollowEvalStep(SimpleNamespace(controller=Mock(), withered_domain=context), reuse_run=True)
    op.use_challenge_route = True
    op._after_round_wait = Mock()
    op.active_board = Mock(return_value=board)
    op.save_screenshot = Mock()
    op.last_screenshot_time = 10
    op.floor = 2
    landmarks = tuple(sorted((cell, name) for cell, name in _board_cells(board).items() if name in op.LANDMARKS))
    op._recent_routes.append(((2, 1, landmarks, None, '邂逅'), (1, 0)))
    assert not op.move().is_fail
    op.ctx.controller.btn_tap.assert_called_once_with('dpad_right')
    op.reset_move()
    op.floor = 2
    op.last_screenshot_time += 2
    assert op.move().is_fail
    op.ctx.controller.btn_tap.assert_called_once()


def test_compact_result_requires_same_row_completion() -> None:
    op = hollow_eval_battle.GamepadHollowEvalBattleResult(SimpleNamespace(controller=Mock()))
    op._after_round_wait = Mock()
    op.save_screenshot = Mock()
    op.last_screenshot = np.zeros((1080, 1920, 3), dtype=np.uint8)
    op.round_by_find_area = Mock(side_effect=lambda _, screen, area: SimpleNamespace(
        is_success=(screen, area) == ('零号空洞-战斗', '手柄-紧凑结果标题'),
    ))
    objective = {'完成关卡': _word(40, 15), '1/1': _word(480, 52)}
    areas = {'手柄-紧凑完成关卡': objective, '手柄-紧凑结果底栏': {'A': _word(205, 25), '确定': _word(250, 25)}}
    op.navigation._read_area = Mock(side_effect=lambda _, area: (None, areas[area]))
    op.confirm()
    op.ctx.controller.btn_tap.assert_not_called()
    objective['1/1'] = _word(480, 15)
    op.confirm()
    op.confirm()
    op.ctx.controller.btn_tap.assert_called_once_with('south')


def test_bank_left_on_resume_is_not_a_new_detour() -> None:
    board = _board((440, 590, 740, 890), 1)
    bank, _, route, goal = board.nodes
    bank.entry = HollowZeroEntry('0056-零号银行')
    bank.path_first_node = bank
    goal.entry = HollowZeroEntry('0040-传送点')
    goal.path_first_node = route
    context = SimpleNamespace(
        get_next_to_move=Mock(side_effect=[bank, goal]), _get_avoid=Mock(return_value=[]),
        level_info=SimpleNamespace(phase=1, level=2), update_context_after_move=Mock(),
    )
    op = GamepadHollowEvalStep(SimpleNamespace(controller=Mock(), withered_domain=context), reuse_run=True)
    op.use_challenge_route = True
    op._after_round_wait = Mock()
    op.active_board = Mock(return_value=board)
    op.save_screenshot = Mock()
    op.last_screenshot_time = 10
    op.floor = 2
    marks = (((3, 0), '传送点'),)
    op._recent_routes.append(((2, 1, marks, None, '传送点'), (1, 0)))
    assert not op.move().is_fail
    context.update_context_after_move.assert_called_once_with(board, bank, update_current=False)
    op.ctx.controller.btn_tap.assert_called_once_with('dpad_right')


def test_stationary_support_retries_only_once(monkeypatch: pytest.MonkeyPatch) -> None:
    board = _board((440, 590, 740, 890), 0)
    board.nodes[1].entry = HollowZeroEntry('0009-呼叫增援')
    ctx = SimpleNamespace(controller=Mock(), withered_domain=Mock())
    step = GamepadHollowEvalStep(ctx, reuse_run=True)
    step.use_challenge_route = True
    step._after_round_wait = Mock()
    step.direction = (1, 0)
    step.floor = step._before_floor = 3
    step.moved_node = board.nodes[1]
    step.before_board = board
    step.before = {(1, 0): '呼叫增援', (2, 0): '休息区', (0, -4): '邦布商人', (2, -4): '危机', (2, -2): '守门人'}
    step.active_board = Mock(return_value=board)
    step._before_reward = (70, 3333)
    step._reward_hud = Mock(return_value=step._before_reward)
    step._last_frame_time = 10
    step._direction_inputs = 1
    monkeypatch.setattr(hollow_eval_board, '_board_cells', lambda _board: step.before.copy())
    step.last_screenshot_time = 12
    step.move()
    ctx.controller.btn_tap.assert_not_called()
    for timestamp in (16, 25):
        step.last_screenshot_time = timestamp
        assert not step.move().is_success
    ctx.controller.btn_tap.assert_called_once_with('dpad_right')
    ctx.withered_domain.update_context_after_move.assert_not_called()

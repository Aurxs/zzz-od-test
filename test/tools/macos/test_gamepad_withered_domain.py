"""普通枯萎之都选择与速刷配置隔离。"""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import pytest

from one_dragon.base.matcher.match_result import MatchResult, MatchResultList
from zzz_od.operation.gamepad.withered_domain import (
    GamepadWitheredDeploy,
    GamepadWitheredExplore,
    GamepadWitheredFinish,
    GamepadWitheredSelect,
)


@pytest.mark.parametrize(('sample', 'title', 'y', 'expected'), [
    ('wdtrain', '旧都列车·核心', 670, '旧都列车-核心'),
    ('wdtower2', '巨廈遗骸·腹地', 220, '巨厦遗骸-腹地'),
    ('wdsite', '施工废墟·前线', 65, '施工废墟-前线'),
])
def test_selected_card(sample: str, title: str, y: int, expected: str) -> None:
    ctx = SimpleNamespace(controller=Mock(), compendium_service=Mock())
    ctx.compendium_service.get_mission_list_data.return_value = [SimpleNamespace(mission_name=expected)]
    op = GamepadWitheredSelect(ctx, expected)
    path = Path(__file__).resolve().parents[3] / 'screens' / '零号空洞-入口' / f'ios_{sample}.webp'
    frame = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    words = MatchResultList()
    words.append(MatchResult(1, 70, y, 210, 25))
    op._has_labels = Mock(return_value=True)
    op.navigation._read_area = Mock(return_value=(frame[151:950, 1090:1880], {title: words}))
    assert op._selected_mission() == expected
    assert op._selected_mission() != '施工废墟-内部'
    ctx.controller.btn_tap.assert_not_called()


def test_mismatched_mission_never_deploys() -> None:
    ctx = SimpleNamespace(controller=Mock(), compendium_service=Mock())
    ctx.compendium_service.get_mission_list_data.return_value = []
    op = GamepadWitheredDeploy(ctx, '枯败花圃')
    op._after_round_wait = Mock()
    assert op.reach().is_fail
    ctx.controller.btn_tap.assert_not_called()


def test_normal_route_rejects_speed_context() -> None:
    ctx = SimpleNamespace(controller=Mock(), withered_domain=SimpleNamespace(force_only_boss=True))
    op = GamepadWitheredExplore(ctx)
    op._after_round_wait = Mock()
    assert op.initialize().is_fail
    assert op.step.use_challenge_route and op.step.reuse_run and not op.step.stop_on_merit


def test_extra_exit_requires_matching_plan_and_finished_basic_runs() -> None:
    from zzz_od.operation.gamepad.withered_domain import GamepadWitheredExtraExit

    runner = Mock()
    runner.config.mission_name = '旧都列车-内部'
    runner.config.extra_exit = '2层业绩后退出'
    runner.run_record.is_finished_by_weekly_times.return_value = False
    evidence = {'mission': '旧都列车-内部', 'extra_exit': '2层业绩后退出'}
    op = GamepadWitheredExtraExit(SimpleNamespace(controller=Mock()), runner, evidence)
    assert not op._valid_stop(2, False)
    runner.run_record.is_finished_by_weekly_times.return_value = True
    assert not op._valid_stop(1, True)
    assert op._valid_stop(2, False)
    runner.config.extra_exit = '通关'
    assert not op._valid_stop(3, True)
    runner.config.extra_exit = '2层业绩后退出'
    runner.config.mission_name = '施工废墟-内部'
    assert not op._valid_stop(2, False)


def test_finished_plan_never_opens_hollow_or_changes_counts() -> None:
    from zzz_od.application.hollow_zero.withered_domain.withered_domain_app import (
        WitheredDomainApp,
    )

    app = Mock()
    app.run_record.is_finished_by_day.return_value = True
    WitheredDomainApp._run_gamepad(app)
    app.round_success.assert_called_once_with(app.STATUS_TIMES_FINISHED)
    app._create_runner.assert_not_called()
    app.run_record.add_times.assert_not_called()
    app.run_record.add_daily_times.assert_not_called()


@pytest.mark.parametrize('confirmed', [True, False])
def test_app_counts_only_returned_victory(monkeypatch: pytest.MonkeyPatch, confirmed: bool) -> None:
    from zzz_od.application.hollow_zero.withered_domain.withered_domain_app import (
        WitheredDomainApp,
    )
    from zzz_od.operation.gamepad import withered_domain as wd

    app = Mock()
    app.mission_name = '旧都列车-内部'
    app.run_record.is_finished_by_day.side_effect = [False, True]
    app.run_record.is_finished_by_week.return_value = False
    deploy, explore, finish = Mock(), Mock(), Mock()
    monkeypatch.setattr(wd, 'GamepadWitheredDeploy', deploy)
    monkeypatch.setattr(wd, 'GamepadWitheredExplore', explore)
    monkeypatch.setattr(wd, 'GamepadWitheredFinish', finish)
    deploy.return_value.execute.return_value = SimpleNamespace(success=True, data=app.mission_name)
    explore.return_value.execute.return_value = SimpleNamespace(
        success=True, status='枯萎之都通关结算', data=app.mission_name,
    )
    finish.return_value.execute.return_value = SimpleNamespace(
        success=True, status='枯萎之都通关并返回街区',
        data={'mission': app.mission_name, 'settlement': '已确认' if confirmed else '', 'denny': True},
    )
    WitheredDomainApp._run_gamepad(app)
    assert app.run_record.add_times.call_count == int(confirmed)
    assert app.run_record.add_daily_times.call_count == int(confirmed)
    if confirmed:
        assert app.run_record.period_reward_complete is False


def test_resume_requires_exact_mission_and_current_confirm_focus() -> None:
    ctx = SimpleNamespace(controller=Mock(), compendium_service=Mock())
    ctx.compendium_service.get_mission_list_data.return_value = [SimpleNamespace(mission_name='旧都列车-内部')]
    op = GamepadWitheredDeploy(ctx, '旧都列车-内部')
    op._after_round_wait = Mock()
    op._resume_prompt = Mock(side_effect=[(False, True), (True, False), (True, True), (True, True)])
    assert op.deploy().is_fail
    op.deploy()
    ctx.controller.btn_tap.assert_not_called()
    op.deploy()
    op.deploy()
    ctx.controller.btn_tap.assert_called_once_with('south')
    assert op.resume_mission == '旧都列车-内部'


def test_large_tv_battle_requires_landing_layout_and_reward() -> None:
    from one_dragon.base.geometry.rectangle import Rect
    from one_dragon.base.matcher.ocr.onnx_ocr_matcher import (
        OnnxOcrMatcher,
        OnnxOcrParam,
    )
    from one_dragon.base.screen.profile_screen_context import ProfileScreenContext
    from one_dragon.utils import cv2_utils
    from zzz_od.operation.gamepad.withered_domain import GamepadWitheredStep

    ocr = OnnxOcrMatcher(OnnxOcrParam(use_gpu=False, det_limit_side_len=1920))
    assert ocr.init_model()
    loader = ProfileScreenContext()
    loader.reload()
    step = GamepadWitheredStep(SimpleNamespace(ocr=ocr, controller=Mock(), screen_loader=loader), None)
    step.before_board = SimpleNamespace(current_idx=0, nodes=[SimpleNamespace(pos=Rect(1063, 254, 1236, 404))])
    step.moved_node = SimpleNamespace(entry=SimpleNamespace(entry_name='休息区'), pos=Rect(921, 441, 1239, 740))
    step.before = {(-3, 1): '危机', (-2, 3): '插件获取', (0, 3): '临时拍档', (-1, -1): '开启的门',
                   (-3, 2): '休息区', (0, 2): '休息区', (-3, 0): '侵蚀', (-2, 2): '盲盒区域', (1, 3): '守门人'}
    after = {(-2, 0): '危机', (1, 0): '及时补给', (-1, 2): '插件获取', (1, 2): '临时拍档', (0, 1): '邦布商人',
             (0, -2): '开启的门', (1, 1): '安全区', (-2, 1): '休息区', (-2, -1): '侵蚀', (2, 2): '守门人'}
    step.direction = (0, 1)
    step.floor = step._before_floor = 1
    root = Path(__file__).resolve().parents[3] / 'screens/零号空洞-事件'
    try:
        step.last_screenshot = cv2_utils.read_image(str(root / '手柄-大电视战前.webp'))
        step._before_reward = step._reward_hud()
        assert step._before_reward == (90, 2496)
        assert not step._narrow_reward_receipt(after)
        step.last_screenshot = cv2_utils.read_image(str(root / '手柄-大电视战后.webp'))
        assert step._reward_hud() == (0, 3197)
        assert step._narrow_reward_receipt(after)
        shuffled = {**after, (1, 0): '邦布商人', (0, 1): '安全区', (1, 1): '齿轮硬币箱'}
        assert step._narrow_reward_receipt(shuffled)
        assert not step._narrow_reward_receipt({**after, (1, 0): '未知'})
        assert not step._narrow_reward_receipt({pos: shuffled[pos] for pos in ((1, 0), (0, 1), (1, 1))})
        step.moved_node.pos = Rect(1063, 440, 1236, 582)
        assert not step._narrow_reward_receipt(after)
        step.direction = (-1, 0)
        step.floor = step._before_floor = 2
        step.before_board.nodes[0].pos = Rect(1249, 253, 1427, 403)
        step.moved_node.pos = Rect(913, 278, 1238, 571)
        step.before = {(-4, 2): '及时补给', (-3, 0): '临时拍档', (0, 3): '邦布商人', (-4, 0): '失联',
                       (-1, 3): '门扉禁闭-财富', (-1, 2): '通道', (-4, 3): '守门人'}
        after = {(-2, 2): '及时补给', (-1, 0): '临时拍档', (2, 3): '邦布商人', (-2, 0): '失联',
                 (1, 3): '门扉禁闭-财富', (1, 2): '通道', (-2, 3): '守门人',
                 (1, 0): '齿轮硬币箱', (0, 1): '邦布商人', (1, 1): '安全区'}
        step.last_screenshot = cv2_utils.read_image(str(root / '手柄-侧入大电视战前.webp'))
        step._before_reward = step._reward_hud()
        assert step._before_reward == (50, 3681)
        step.last_screenshot = cv2_utils.read_image(str(root / '手柄-侧入大电视战后.webp'))
        assert step._reward_hud() == (50, 4137)
        assert step._narrow_reward_receipt(after)
        step._before_reward = (30, 2917)
        step._reward_hud = Mock(return_value=(20, 3417))
        assert not step._narrow_reward_receipt(after)
        step.battle_returned = True
        assert step._narrow_reward_receipt(after)
        step.direction = (0, 1)
        assert not step._narrow_reward_receipt(after)
        step.reset_move()
        assert not step.battle_returned
        step.ctx.controller.btn_tap.assert_not_called()
    finally:
        ocr.cleanup()


def test_locked_train_reentry_requires_matching_zone() -> None:
    from one_dragon.base.matcher.ocr.onnx_ocr_matcher import (
        OnnxOcrMatcher,
        OnnxOcrParam,
    )
    from one_dragon.base.screen.profile_screen_context import ProfileScreenContext
    from one_dragon.utils import cv2_utils

    ocr = OnnxOcrMatcher(OnnxOcrParam(use_gpu=False, det_limit_side_len=1920))
    assert ocr.init_model()
    loader = ProfileScreenContext()
    loader.reload()
    ctx = SimpleNamespace(ocr=ocr, controller=Mock(), screen_loader=loader, compendium_service=Mock())
    ctx.compendium_service.get_mission_list_data.return_value = []
    try:
        path = Path(__file__).resolve().parents[3] / 'screens/零号空洞-入口/ios_wd_locked_train.webp'
        image = cv2_utils.read_image(str(path))
        for mission, expected in (('旧都列车-内部', True), ('施工废墟-内部', False)):
            op = GamepadWitheredSelect(ctx, mission)
            op.last_screenshot = op.navigation.last_screenshot = image
            assert op._zone_screen() is expected
        ctx.controller.btn_tap.assert_not_called()
    finally:
        ocr.cleanup()


def test_empty_point_does_not_write_before_extra_exit() -> None:
    from zzz_od.hollow_zero.hollow_runner import HollowRunner
    from zzz_od.operation.gamepad.withered_domain import GamepadWitheredStep

    runner = object.__new__(HollowRunner)
    runner.ctx = SimpleNamespace(withered_domain=SimpleNamespace(level_info=SimpleNamespace(level=2, phase=1),
                                                               had_been_entry=Mock(return_value=False)))
    runner.config = SimpleNamespace(mission_name='旧都列车-内部', extra_task='刷满业绩点', extra_exit='2层业绩后退出')
    runner.run_record = SimpleNamespace(is_finished_by_day=Mock(return_value=False),
                                        is_finished_by_weekly_times=Mock(return_value=True), no_eval_point=False)
    board = SimpleNamespace(nodes=[SimpleNamespace(entry=SimpleNamespace(entry_name='业绩考察点空'), confidence=.98)],
                            contains_entry=lambda name: name == '业绩考察点空')
    op = GamepadWitheredStep(SimpleNamespace(controller=Mock()), runner)
    op.floor = 2
    op._after_round_wait = Mock()
    op.save_screenshot = Mock(return_value='空点')
    assert op._merit_stop(board).is_success
    assert op.empty_point_proof == '空点' and not runner.run_record.no_eval_point
    assert runner._check_extra_task_finished(None, board)
    assert runner.run_record.no_eval_point


def test_wait_for_first_board_on_every_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    from zzz_od.operation.gamepad import hollow_eval_board
    from zzz_od.operation.gamepad.withered_domain import GamepadWitheredStep

    step = GamepadWitheredStep(SimpleNamespace(controller=Mock()), None)
    step.handle_init()
    board = Mock()
    cells = {(0, -1): '门扉禁闭-侵蚀'}
    monkeypatch.setattr(hollow_eval_board, '_board_cells', lambda _: cells)
    step.floor = 1
    assert not step._board_settled(board)
    cells.update({(-1, 0): '未知', (1, 0): '临时拍档', (2, 0): '侵蚀'})
    assert not step._board_settled(board)
    assert step._board_settled(board)
    step.reset_move()
    step.floor = 1
    assert step._board_settled(board)
    step.floor = 2
    assert not step._board_settled(board)
    assert step._board_settled(board)
    step.ctx.controller.btn_tap.assert_not_called()


def test_period_limit_requires_notice_and_focused_confirm() -> None:
    ctx = SimpleNamespace(controller=Mock(), compendium_service=Mock())
    ctx.compendium_service.get_mission_list_data.return_value = []
    op = GamepadWitheredFinish(ctx, '旧都列车-内部')
    op._after_round_wait = Mock()
    path = Path(__file__).resolve().parents[3] / 'screens' / '零号空洞-事件' / '手柄-结算周期上限.webp'
    op.last_screenshot = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    image = op.last_screenshot[473:684, 640:1282]
    confirm = MatchResultList()
    confirm.append(MatchResult(1, 310, 140, 54, 26))
    words = {'确认': confirm}
    op.back_op.selector.navigation._read_area = Mock(
        side_effect=lambda _, area: (image, words) if area == '手柄-速刷退出弹窗' else None,
    )
    op.confirm()
    ctx.controller.btn_tap.assert_not_called()
    words['算奖励次数已到达上限，将无法继续获取常规奖励中'] = MatchResultList()
    op.confirm()
    op.confirm()
    ctx.controller.btn_tap.assert_called_once_with('south')
    assert op._proof is None


def test_empty_settlement_requires_all_eight_slots_and_two_frames(monkeypatch: pytest.MonkeyPatch) -> None:
    from zzz_od.operation.gamepad import withered_domain

    ctx = SimpleNamespace(controller=Mock(), compendium_service=Mock())
    ctx.compendium_service.get_mission_list_data.return_value = []
    op = GamepadWitheredFinish(ctx, '旧都列车-内部')
    op._after_round_wait = Mock()
    op.save_screenshot = Mock(return_value='通关空奖励')
    monkeypatch.setattr(withered_domain, 'completed_mission', Mock(return_value=op.mission))
    op.round_by_find_area = Mock(return_value=SimpleNamespace(is_success=False))
    slots = MatchResultList(only_best=False)
    op.back_op.selector.navigation._read_area = Mock(return_value=(None, {'EMPTY': slots}))
    for i in range(8):
        slots.append(MatchResult(1, 50 + 125 * (i % 4), 144 + 158 * (i // 4), 60, 20))
        op.confirm()
        ctx.controller.btn_tap.assert_not_called()
    op.confirm()
    ctx.controller.btn_tap.assert_called_once_with('east')
    assert op._reward is False

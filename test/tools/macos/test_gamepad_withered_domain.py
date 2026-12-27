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

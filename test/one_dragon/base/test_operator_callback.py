"""极短动作完成后，主循环和触发器均应释放执行计数。"""

from concurrent.futures import Future
from unittest.mock import Mock

import pytest

from one_dragon.base.conditional_operation.execution_info import ExecutionInfo
from one_dragon.base.conditional_operation.operation_executor import OperationExecutor
from one_dragon.base.conditional_operation.operator import ConditionalOperator
from one_dragon.base.conditional_operation.scene import Scene


@pytest.mark.parametrize('trigger', ['闪避识别-声音', None])
def test_immediate_completion(monkeypatch: pytest.MonkeyPatch, trigger: str | None) -> None:
    """模拟注册前已完成的动作，先检查锁以免旧代码挂住测试。"""
    operator = ConditionalOperator([], '测试', [], [], Mock())
    operator.is_running = True
    scene = Scene({'priority': 97})
    monkeypatch.setattr(scene, 'match_execution', Mock(return_value=ExecutionInfo([])))
    completed: Future[bool] = Future()
    completed.set_result(True)
    monkeypatch.setattr(OperationExecutor, 'run_async', Mock(return_value=completed))
    on_done = operator._on_task_done
    lock_states: list[bool] = []

    def record_completion(future: Future[bool]) -> None:
        operator.is_running = False
        lock_states.append(operator._task_lock.locked())
        if not lock_states[-1]:
            on_done(future)

    monkeypatch.setattr(operator, '_on_task_done', record_completion)
    if trigger is None:
        operator.normal_scene = scene
        operator._normal_scene_loop()
    else:
        operator.trigger_2_scene[trigger] = scene
        operator._trigger_scene(trigger)

    assert lock_states == [False]
    assert operator.running_executor_cnt.get() == 0

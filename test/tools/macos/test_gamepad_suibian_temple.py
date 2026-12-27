"""随便观只覆盖本轮托管分支的关键资源与状态边界。"""

from types import SimpleNamespace
from unittest.mock import Mock

from zzz_od.operation.gamepad.suibian_temple import (
    GamepadTempleAutoManage,
    validate_macos_temple_config,
)


def operation() -> GamepadTempleAutoManage:
    ctx = SimpleNamespace(controller=Mock(), run_context=Mock(), ocr=Mock())
    op = GamepadTempleAutoManage(ctx)
    op._after_round_wait = Mock()
    op._save_evidence = Mock(return_value='/tmp/evidence.png')
    op._pending_evidence = Mock(side_effect=lambda *args: op.round_fail('待条件'))
    op.last_screenshot = Mock()
    op.last_screenshot_time = 1
    return op


def test_config_rejects_manual_and_purchases_without_mutation() -> None:
    cfg = SimpleNamespace(auto_manage_enabled=True, good_goods_purchase_enabled=False, boo_box_purchase_enabled=False)
    assert validate_macos_temple_config(cfg) is None
    cfg.auto_manage_enabled = False
    assert validate_macos_temple_config(cfg)
    assert cfg.auto_manage_enabled is False
    cfg.auto_manage_enabled = True
    cfg.good_goods_purchase_enabled = True
    assert validate_macos_temple_config(cfg)
    assert cfg.good_goods_purchase_enabled is True


def test_completed_claim_is_sent_once_then_known_reward_confirmed() -> None:
    op = operation()
    op.ctx.ocr.run_ocr.return_value = {'经营日志自动托管已完成领取收益': []}
    op.manage()
    op.last_screenshot_time = 2
    op.manage()
    op.ctx.controller.btn_tap.assert_called_once_with('west')
    op.ctx.ocr.run_ocr.return_value = {'获得奖励云纹徽确认': []}
    op.last_screenshot_time = 3
    op.manage()
    op.last_screenshot_time = 4
    op.manage()
    assert [call.args[0] for call in op.ctx.controller.btn_tap.call_args_list] == ['west', 'south']
    assert op.claimed


def test_unrelated_reward_is_rejected_and_running_hosting_is_preserved() -> None:
    op = operation()
    op.ctx.ocr.run_ocr.return_value = {'获得奖励云纹徽确认': []}
    assert op.manage().is_fail
    op.ctx.controller.btn_tap.assert_not_called()
    op.ctx.ocr.run_ocr.return_value = {'经营日志自动托管停止托管': []}
    result = op.manage()
    assert result.is_success and result.data['pending_completion']
    op.ctx.controller.btn_tap.assert_not_called()
    op.ctx.ocr.run_ocr.return_value = {'邻里街坊自动托管中可关闭自动托管进行手动操作': []}
    result = op.manage()
    assert result.is_success and result.data['pending_completion']
    op.ctx.controller.btn_tap.assert_not_called()


def test_started_state_requires_running_marker() -> None:
    op = operation()
    op.ctx.ocr.run_ocr.return_value = {'经营日志自动托管开始托管': []}
    op.manage()
    op.ctx.controller.btn_tap.assert_called_once_with('west')
    op.ctx.ocr.run_ocr.return_value = {'经营日志自动托管停止托管剩余19时59分': []}
    op.last_screenshot_time = 2
    result = op.manage()
    assert result.is_success and result.data['claimed'] is False


def test_manual_entry_opens_log_once_and_respects_restart_flag() -> None:
    op = operation()
    op.ctx.ocr.run_ocr.return_value = dict.fromkeys(('经营方针', '派驻邦布', '经营', '游历', '邻里街坊'))
    op.restart = False
    assert op.manage().status == '未开启自动托管'
    op.ctx.controller.btn_tap.assert_not_called()
    op.restart = True
    op.manage()
    op.last_screenshot_time += 1
    op.manage()
    op.ctx.controller.btn_tap.assert_called_once_with('west')


def test_adventure_focus_and_difficulty_do_not_dispatch() -> None:
    from pathlib import Path

    import cv2

    from zzz_od.operation.gamepad.suibian_temple import GamepadTempleAdventureTarget

    ctx = operation().ctx
    op = GamepadTempleAdventureTarget(ctx, 'RESEARCH_3_4')
    op._after_round_wait = Mock()
    folder = Path(__file__).resolve().parents[3] / 'screens' / '随便观'
    op.last_screenshot = cv2.cvtColor(cv2.imread(str(folder / 'ios_manual_adventure.webp')), cv2.COLOR_BGR2RGB)
    matches = Mock()
    matches.__len__ = Mock(return_value=1)
    matches.max.center = SimpleNamespace(x=330, y=454)
    ctx.ocr.run_ocr.return_value = {'游历小队': [], '制造区1': matches}
    op.locate()
    op.locate()
    ctx.controller.btn_tap.assert_called_once_with('dpad_right')
    op._opened = True
    op.last_screenshot = cv2.cvtColor(cv2.imread(str(folder / 'ios_manual_advtier.webp')), cv2.COLOR_BGR2RGB)
    ctx.ocr.run_ocr.return_value = {'游历小队探索进程物资自动选择邦布派遣': []}
    assert op.locate().data == 'RESEARCH_3_4'
    op.mission = 'RESEARCH_3_2'
    op.locate()
    op.locate()
    assert [c.args[0] for c in ctx.controller.btn_tap.call_args_list] == ['dpad_right', 'left_shoulder']


def test_purchase_prompt_never_confirmed_or_dismissed() -> None:
    from zzz_od.operation.gamepad.suibian_temple import GamepadTempleCloseShop

    op = GamepadTempleCloseShop(operation().ctx)
    op._after_round_wait = Mock()
    op.last_screenshot = Mock()
    op.ctx.ocr.run_ocr.return_value = {'经营购置采集兑换返回确认购买': []}
    assert op.back().is_fail
    op.ctx.controller.btn_tap.assert_not_called()

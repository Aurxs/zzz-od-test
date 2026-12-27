"""用真实手册截图验证培养头像与副本标题关联。"""

from pathlib import Path
from types import SimpleNamespace

from one_dragon.base.matcher.ocr.onnx_ocr_matcher import OnnxOcrMatcher, OnnxOcrParam
from one_dragon.base.screen.profile_screen_context import ProfileScreenContext
from one_dragon.utils import cv2_utils
from zzz_od.operation.gamepad.agent_training import marked_training_targets


def test_training_markers_exclude_unmarked_patrol() -> None:
    """前两行有培养头像，第三行普通副本不能被当成目标。"""
    ocr = OnnxOcrMatcher(OnnxOcrParam(use_gpu=False, det_limit_side_len=1920))
    assert ocr.init_model()
    loader = ProfileScreenContext(defer_missing_screens=True)
    loader.reload()
    loader.apply_profile_patches()
    ctx = SimpleNamespace(ocr=ocr, screen_loader=loader)
    screen = cv2_utils.read_image(str(Path(__file__).resolve().parents[3] / 'screens/快捷手册/macos_training_patrol_markers.webp'))
    try:
        assert marked_training_targets(ctx, screen, '区域巡防') == ['机师与叛甲', '怪兽与怪客']
    finally:
        ocr.cleanup()


def test_resolved_training_plan_preserves_original_identity() -> None:
    """具体副本供本场使用，原培养配置和已完成次数不会被替换。"""
    from zzz_od.application.charge_plan.charge_plan_config import ChargePlanItem
    from zzz_od.operation.gamepad.agent_training import resolve_training_plan

    original = ChargePlanItem(category_name='区域巡防', mission_type_name='代理人方案培养', predefined_team_idx=6, plan_times=3, run_times=1)
    resolved = resolve_training_plan(original, '机师与叛甲')
    assert original.mission_type_name == '代理人方案培养'
    assert resolved.mission_type_name == '机师与叛甲'
    assert resolved.plan_id == original.plan_id
    assert (resolved.predefined_team_idx, resolved.plan_times, resolved.run_times) == (6, 3, 1)


def test_simulation_marker_belongs_to_title_row() -> None:
    """同一行只关联头像左侧标题，下排材料和邻卡编辑键不参与。"""
    from unittest.mock import Mock

    import numpy as np

    from one_dragon.base.geometry.rectangle import Rect
    from one_dragon.base.matcher.match_result import MatchResult, MatchResultList
    from zzz_od.operation.gamepad.agent_training import marked_simulation_presets

    image = np.zeros((195, 1730, 3), dtype=np.uint8)
    image[100:148, 232:280] = (200, 50, 20)
    image[35:82, 575:622] = (200, 50, 20)
    image[44:72, 245:273] = (10, 180, 20)
    ctx = Mock()
    ctx.screen_loader.get_area.return_value.rect = Rect(0, 0, 1730, 195)
    words = {}
    for x, name in [(42, '刚性测试'), (385, '升温测试'), (729, '冰结测试')]:
        words[name] = MatchResultList()
        words[name].append(MatchResult(1, x, 42, 104, 32))
    ctx.ocr.crop_and_run_ocr.return_value = words
    assert marked_simulation_presets(ctx, image, '代理人技能') == ['升温测试']
    assert marked_simulation_presets(ctx, image, '代理人晋升') == []
    image[35:82, 575:622] = 0
    assert marked_simulation_presets(ctx, image, '代理人技能') == []


def test_training_uses_resolved_preset_without_replacing_config() -> None:
    """原计划的卡数及身份保留，本场编辑器接收具体分类和专项。"""
    from unittest.mock import Mock, patch

    from zzz_od.application.charge_plan.charge_plan_config import ChargePlanItem
    from zzz_od.operation.gamepad import charge_plan as cp

    plan = ChargePlanItem(mission_type_name='代理人方案培养', mission_name='代理人方案培养', card_num='3')
    config = SimpleNamespace(plan_list=[plan], double_reward=False, restore_charge='不使用')
    assert cp.validate_macos_charge_plan(config) is None
    op = cp.GamepadChargePlan(Mock(), config, Mock())
    op.current_plan = plan
    op._after_round_wait = Mock()
    op.round_by_op_result = Mock()
    with (patch.object(cp, 'GamepadResolveTrainingTarget') as resolve,
          patch.object(cp, 'GamepadCloseTrainingHandbook'),
          patch.object(cp, 'GamepadTransportByCompendium'),
          patch.object(cp, 'GamepadResolveSimulationPreset') as preset,
          patch.object(cp, 'GamepadConfigureCards') as cards):
        resolve.return_value.execute.return_value.data = {'target': '代理人技能'}
        preset.return_value.execute.return_value.data = '升温测试'
        assert op.resolve_training().is_success
        op.configure_cards()
        cards.assert_called_once_with(op.ctx, 3, '升温测试', '代理人技能')
        assert op._simulation.plan.plan_id == plan.plan_id
        assert plan.is_agent_plan and plan.run_times == 0

"""功能导览焦点缺失时不盲发输入。"""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

from zzz_od.operation.gamepad.function_guide import GamepadOpenFunction


def test_animation_waits_are_bounded_without_input(monkeypatch):
    from zzz_od.operation.gamepad import function_guide

    ctx = SimpleNamespace(run_context=Mock(), controller=Mock())
    op = GamepadOpenFunction(ctx, '情报板')
    op._after_round_wait = Mock()
    op.round_by_find_area = Mock(return_value=SimpleNamespace(is_success=True))
    op._read_area = Mock(return_value=(Mock(), {}))
    op._text_rect = Mock(return_value=None)
    op._pending_evidence = Mock(return_value='failed')
    monkeypatch.setattr(function_guide, 'find_yellow_focus_frames', lambda *args, **kwargs: [])
    for _ in range(5):
        assert op.select_function() != 'failed'
    assert op.select_function() == 'failed'
    ctx.controller.btn_tap.assert_not_called()


def test_themed_guide_recognizes_split_footer():
    import numpy as np

    from zzz_od.operation.gamepad.function_guide import Rect

    target = Rect(150, 405, 182, 429)
    mock_target = MagicMock()
    mock_target.max.rect = target
    mock_target.__len__ = Mock(return_value=1)
    matcher = Mock()
    matcher.crop_and_run_ocr.side_effect = [
        {'COMMUNITY': None, '仓库': None, '个人主页': None, '情报板': mock_target},
        {'导览套件': None},
        {'选择': None, '返回': None},
    ]
    op = GamepadOpenFunction(SimpleNamespace(run_context=Mock(), controller=Mock(), ocr=matcher), '情报板')
    image = np.zeros((1080, 1920, 3), np.uint8)
    card = op._themed_card(image, '情报板')
    assert card is not None and card[1] == target
    for hints in (('A 选择 B 返回',), ('A 选择', 'B返回'), ('A选择', '返回'), ('选择', 'B返回')):
        matcher.crop_and_run_ocr.side_effect = [
            {'COMMUNITY': None, '仓库': None, '个人主页': None, '情报板': mock_target},
            {'导览套件': None},
            dict.fromkeys(hints),
        ]
        assert op._themed_card(image, '情报板')[1] == target
    matcher.crop_and_run_ocr.side_effect = [
        {'COMMUNITY': None, '仓库': None, '个人主页': None, '情报板': mock_target},
        {'导览套件': None},
        {'选择': None},
    ]
    assert op._themed_card(image, '情报板') is None


def test_themed_guide_rejoins_only_aligned_side_edge():
    import numpy as np

    from zzz_od.operation.gamepad import function_guide

    # This is a production-sized guide crop. Mimic an occluder splitting the right outline.
    mask = np.zeros((595, 575), np.uint8)
    mask[120:180, 14:18] = 255
    mask[176:180, 14:131] = 255
    mask[123:160, 133:140] = 255
    image = np.zeros((595, 575, 3), np.uint8)

    with patch.object(function_guide, 'highlight_mask', return_value=mask):
        assert len(function_guide.themed_intel_focus(image)) == 1
        mask[123:160, 133:140] = 0
        mask[98:113, 133:147] = 255  # NEW badge is not a side edge.
        assert function_guide.themed_intel_focus(image) == []


def test_themed_team_scans_only_with_focus_and_confirms_target_once(monkeypatch):
    from one_dragon.base.geometry.rectangle import Rect
    from zzz_od.operation.gamepad import function_guide

    ctx = SimpleNamespace(run_context=Mock(), controller=Mock())
    op = GamepadOpenFunction(ctx, '预备编队', scroll_to_missing=True)
    op._after_round_wait = Mock()
    op._save_evidence = Mock()
    op.round_by_find_area = Mock(return_value=SimpleNamespace(is_success=False))
    words = {'GENERAL': None}
    frames = []
    op._themed_grid = Mock(return_value=(Mock(), words))
    monkeypatch.setattr(function_guide, 'themed_intel_focus', lambda image: frames)
    op.select_function()
    ctx.controller.btn_tap.assert_not_called()
    frames.append(Rect(50, 100, 175, 175))
    op.select_function()
    frames[0] = Rect(51, 101, 174, 174)
    op.select_function()
    ctx.controller.btn_tap.assert_called_once_with('dpad_down')
    target = MagicMock()
    target.__len__.return_value = 1
    target.max.rect = Rect(65, 181, 155, 204)
    words['预备编队'] = target
    frames.append(Rect(210, 100, 335, 175))
    op.select_function()
    ctx.controller.btn_tap.assert_called_once_with('dpad_down')
    frames.pop()
    op.select_function()
    op.select_function()
    assert ctx.controller.btn_tap.call_count == 2
    ctx.controller.btn_tap.assert_called_with('south')

"""迷雾区域的模型标记与手柄交互文字须一致。"""
from pathlib import Path

from zzz_od.application.hollow_zero.lost_void.context.lost_void_detector import (
    LostVoidDetector,
)
from zzz_od.application.hollow_zero.lost_void.operation.interact.lost_void_interact_target_const import (
    match_interact_target,
)


def test_mist_entry(tmp_path: Path) -> None:
    (tmp_path / 'labels.csv').write_text('idx,name\n15,0015-迷雾\n', encoding='utf-8')
    detector = LostVoidDetector.__new__(LostVoidDetector)
    detector.idx_2_class = {}
    detector.class_2_idx = {}
    detector.category_2_idx = {}
    detector._load_detect_classes(str(tmp_path))
    target = match_interact_target(None, ' < 迷雾区域 > ')
    assert target is not None and target.is_entry and target.name == '迷雾区域'
    assert detector.class_2_idx == {f'0015-{target.name}': 15}
    assert detector.idx_2_class[15].class_name == f'0015-{target.name}'

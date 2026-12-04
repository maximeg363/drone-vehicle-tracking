import numpy as np
import pandas as pd

from tracking.analysis import box_iou, id_switches, match_sequence
from tracking.visdrone import Sequence


def test_box_iou():
    a = np.array([[0, 0, 10, 10], [0, 0, 10, 10]], dtype=float)
    b = np.array([[0, 0, 10, 10], [5, 0, 10, 10], [20, 20, 5, 5]], dtype=float)
    np.testing.assert_allclose(box_iou(a, b), [[1, 50 / 150, 0], [1, 50 / 150, 0]])


def make_sequence(tmp_path, gt_lines):
    ann = tmp_path / "seq.txt"
    ann.write_text("\n".join(gt_lines) + "\n")
    return Sequence("seq", [], ann)


def test_matching_keeps_the_previous_id_like_clear_mot(tmp_path):
    # One car in two frames. In frame 2 a second, slightly better box appears on it.
    seq = make_sequence(tmp_path, ["1,1,0,0,20,20,1,4,0,0", "2,1,0,0,20,20,1,4,0,0"])
    tracks = np.array([
        [1, 10, 0, 0, 20, 20, 0.9, -1, -1, -1],
        [2, 10, 2, 0, 20, 20, 0.9, -1, -1, -1],   # IoU 0.82, still valid
        [2, 11, 0, 0, 20, 20, 0.9, -1, -1, -1],   # IoU 1.0, but would be a switch
    ])
    boxes = match_sequence(seq, tracks, scale=1.0)
    assert boxes.track_id.tolist() == [10, 10]
    assert id_switches(boxes).empty


def test_missed_vehicles_and_sizes(tmp_path):
    seq = make_sequence(tmp_path, ["1,1,0,0,20,20,1,4,0,2", "1,2,100,100,8,8,1,4,0,0"])
    tracks = np.array([[1, 5, 0, 0, 20, 20, 0.9, -1, -1, -1]])
    boxes = match_sequence(seq, tracks, scale=0.5)
    assert boxes.found.tolist() == [True, False]
    assert boxes["size"].tolist() == [10.0, 4.0]
    assert boxes.occlusion.tolist() == [2, 0]


def test_id_switches_reports_the_gap():
    boxes = pd.DataFrame({
        "frame": [1, 2, 3, 6, 7],
        "gt_id": [1, 1, 1, 1, 1],
        "track_id": [4, 4, -1, 9, 9],
    })
    boxes["found"] = boxes.track_id >= 0
    events = id_switches(boxes)
    assert len(events) == 1
    row = events.iloc[0]
    assert (row.frame, row.old_id, row.new_id, row.gap) == (6, 4, 9, 3)

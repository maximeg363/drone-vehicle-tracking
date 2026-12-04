import numpy as np

from tracking.evaluation import (
    MOT_DISTRACTOR_CLASS,
    MOT_EVAL_CLASS,
    drop_ignored,
    fraction_inside,
    ignored_regions_by_frame,
    load_tracks,
    to_mot_ground_truth,
)


def test_ground_truth_marks_vehicles_and_distractors():
    ann = np.array([
        [1, 1, 10, 10, 20, 20, 1, 4, 0, 0],   # car
        [1, 2, 10, 10, 20, 20, 1, 7, 0, 0],   # tricycle -> distractor
        [1, 3, 10, 10, 20, 20, 1, 1, 0, 0],   # pedestrian -> dropped
        [1, 4, 10, 10, 20, 20, 0, 0, 0, 0],   # ignored region -> dropped
        [1, 5, 10, 10, 20, 20, 1, 11, 0, 0],  # others -> distractor
    ])
    gt = to_mot_ground_truth(ann)
    assert gt[:, 1].tolist() == [1, 2, 5]
    assert gt[:, 7].tolist() == [MOT_EVAL_CLASS, MOT_DISTRACTOR_CLASS, MOT_DISTRACTOR_CLASS]
    assert (gt[:, 6] == 1).all() and gt.shape[1] == 9


def test_fraction_inside_uses_the_best_covering_region():
    boxes = np.array([[0, 0, 10, 10], [100, 100, 10, 10]], dtype=float)
    regions = np.array([[5, 0, 10, 10], [0, 0, 3, 10]], dtype=float)
    np.testing.assert_allclose(fraction_inside(boxes, regions), [0.5, 0.0])


def test_drop_ignored_only_removes_boxes_in_their_own_frame():
    ann = np.array([[1, 0, 0, 0, 50, 50, 0, 0, 0, 0]])  # ignored region in frame 1
    tracks = np.array([
        [1, 7, 10, 10, 10, 10, 0.9, -1, -1, -1],   # inside, frame 1 -> dropped
        [2, 7, 10, 10, 10, 10, 0.9, -1, -1, -1],   # same place, frame 2 -> kept
        [1, 8, 45, 45, 10, 10, 0.9, -1, -1, -1],   # 25 % inside -> kept
    ])
    kept = drop_ignored(tracks, ignored_regions_by_frame(ann))
    assert kept[:, :2].tolist() == [[2, 7], [1, 8]]


def test_load_tracks_tolerates_missing_and_empty_files(tmp_path):
    assert load_tracks(tmp_path / "missing.txt").shape == (0, 10)
    (tmp_path / "empty.txt").write_text("")
    assert load_tracks(tmp_path / "empty.txt").shape == (0, 10)

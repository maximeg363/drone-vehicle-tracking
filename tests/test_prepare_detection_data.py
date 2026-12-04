import numpy as np

from prepare_detection_data import mask_ignored, yolo_labels


def test_yolo_labels_keep_vehicles_and_normalize():
    ann = np.array([
        [10, 20, 30, 40, 1, 4, 0, 0],   # car -> class 0
        [0, 0, 10, 10, 1, 9, 0, 0],     # bus -> class 3
        [0, 0, 10, 10, 1, 7, 0, 0],     # tricycle -> background
        [0, 0, 0, 10, 1, 4, 0, 0],      # degenerate box -> skipped
    ])
    lines = yolo_labels(ann, width=100, height=200)
    assert lines == ["0 0.250000 0.200000 0.300000 0.200000", "3 0.050000 0.025000 0.100000 0.050000"]


def test_mask_ignored_fills_only_ignored_regions():
    image = np.zeros((10, 10, 3), dtype=np.uint8)
    image[:, 5:] = 200
    ann = np.array([[0, 0, 2, 2, 0, 0, 0, 0], [6, 6, 2, 2, 1, 4, 0, 0]])
    out = mask_ignored(image, ann)
    assert (out[:2, :2] == 100).all()          # filled with the mean color
    assert (out[2:, :5] == 0).all() and (out[6:8, 6:8] == 200).all()
    assert (image[:2, :2] == 0).all()          # input is not modified

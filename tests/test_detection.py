import numpy as np
import pytest

from tracking.detection import box_iou_xyxy, merge_detections, nms, tile_grid, touches_inner_edge


def test_tile_grid_covers_the_frame_with_overlap():
    tiles = tile_grid(3840, 2160, tile=1280, overlap=0.2)
    xs = sorted({t[0] for t in tiles})
    ys = sorted({t[1] for t in tiles})
    assert xs == [0, 1024, 2048, 2560] and ys == [0, 880]
    assert all(x2 - x1 == 1280 and y2 - y1 == 1280 for x1, y1, x2, y2 in tiles)
    assert max(t[2] for t in tiles) == 3840 and max(t[3] for t in tiles) == 2160


def test_tile_grid_for_small_frames_is_the_frame():
    assert tile_grid(1000, 600, tile=1280, overlap=0.2) == [(0, 0, 1000, 600)]


@pytest.mark.parametrize("width,height", [(1360, 765), (1920, 1080), (2688, 1512), (3840, 2160)])
def test_every_pixel_is_in_some_tile(width, height):
    covered = np.zeros((height, width), dtype=bool)
    for x1, y1, x2, y2 in tile_grid(width, height, tile=1024, overlap=0.25):
        covered[y1:y2, x1:x2] = True
    assert covered.all()


def test_box_iou_xyxy():
    a = np.array([[0, 0, 10, 10]], dtype=float)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], dtype=float)
    np.testing.assert_allclose(box_iou_xyxy(a, b), [[1, 1 / 3, 0]])


def test_nms_keeps_the_best_of_overlapping_boxes():
    boxes = np.array([[0, 0, 10, 10], [1, 0, 11, 10], [50, 50, 60, 60]], dtype=float)
    keep = nms(boxes, np.array([0.5, 0.9, 0.3]), iou=0.5)
    assert keep.tolist() == [1, 2]


def test_boxes_cut_by_an_inner_tile_edge_are_flagged():
    tile = (1000, 0, 2280, 1280)
    boxes = np.array([
        [1001, 100, 1050, 150],   # touches the left edge, which lies inside the frame
        [1500, 100, 1550, 150],   # well inside
        [2200, 100, 2279, 150],   # touches the right edge, inside the frame
        [1500, 0, 1550, 40],      # touches the top edge, which is the frame border
    ], dtype=float)
    assert touches_inner_edge(boxes, tile, width=3840, height=2160).tolist() == [True, False, True, False]


def test_merge_detections_combines_full_frame_and_tiles():
    full = np.array([[0, 0, 100, 100, 0.8, 2]])
    tile = np.array([[2, 0, 100, 100, 0.6, 2], [500, 500, 520, 510, 0.4, 2]])
    merged = merge_detections([full, tile, np.zeros((0, 6))])
    assert merged[:, 4].tolist() == [0.8, 0.4]
    assert merge_detections([np.zeros((0, 6))]).shape == (0, 6)

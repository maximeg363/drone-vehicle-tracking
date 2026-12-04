"""Vehicle detection on full frames or on overlapping tiles, with a cache on disk.

Tracking experiments re-use the same detections many times (one detector, several trackers,
several tracker settings). Detecting once and caching the boxes per sequence makes every
additional tracker run a matter of seconds instead of a GPU pass over all frames.

Tiled inference (as in SAHI, Akyon et al. 2022) cuts a frame into overlapping tiles and runs
the detector on each tile at the same input size as the full frame, so every tile is enlarged.
A car that is 12 px wide after a 4K frame is shrunk to 1280 px is 72 px wide when a 640 px tile
of the original frame is enlarged to 1280 px. The full frame is detected as well, so large
vehicles that span several tiles are still found.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Columns of a cached detection row
FRAME, X1, Y1, X2, Y2, CONF, CLS = range(7)
VEHICLE_NAMES = {"car", "van", "truck", "bus"}


def tile_grid(width: int, height: int, tile: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """Top-left aligned tiles (x1, y1, x2, y2) of size tile x tile that cover the frame.

    Neighbouring tiles overlap by at least `overlap` of the tile size. The last tile of a row or
    column is shifted back so it ends exactly at the frame border instead of sticking out.
    """
    def starts(length: int) -> list[int]:
        if length <= tile:
            return [0]
        step = int(tile * (1 - overlap))
        n = int(np.ceil((length - tile) / step)) + 1
        return sorted({min(i * step, length - tile) for i in range(n)})

    return [(x, y, min(x + tile, width), min(y + tile, height)) for y in starts(height) for x in starts(width)]


def box_iou_xyxy(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box in a (N, 4) and b (M, 4) in x1, y1, x2, y2."""
    iw = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    ih = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = iw * ih
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-9)


def nms(boxes: np.ndarray, scores: np.ndarray, iou: float) -> np.ndarray:
    """Class-agnostic greedy non-maximum suppression. Returns the indices to keep, best first."""
    order = np.argsort(-scores)
    keep = []
    while len(order):
        best, rest = order[0], order[1:]
        keep.append(best)
        order = rest[box_iou_xyxy(boxes[best : best + 1], boxes[rest])[0] < iou]
    return np.array(keep, dtype=int)


def touches_inner_edge(boxes: np.ndarray, tile: tuple[int, int, int, int], width: int, height: int,
                       margin: float = 2.0) -> np.ndarray:
    """True for boxes (in frame coordinates) cut off by a tile edge that is not a frame edge.

    Such a box covers only part of a vehicle. The neighbouring tile or the full frame sees the
    whole vehicle, so the partial box is dropped before merging.
    """
    x1, y1, x2, y2 = tile
    cut = np.zeros(len(boxes), dtype=bool)
    if x1 > 0:
        cut |= boxes[:, 0] <= x1 + margin
    if y1 > 0:
        cut |= boxes[:, 1] <= y1 + margin
    if x2 < width:
        cut |= boxes[:, 2] >= x2 - margin
    if y2 < height:
        cut |= boxes[:, 3] >= y2 - margin
    return cut


def merge_detections(parts: list[np.ndarray], iou: float = 0.5) -> np.ndarray:
    """Merge (N, 6) arrays of x1, y1, x2, y2, conf, cls from the full frame and all tiles."""
    dets = np.concatenate([p for p in parts if len(p)]) if any(len(p) for p in parts) else np.zeros((0, 6))
    if len(dets) == 0:
        return dets
    return dets[nms(dets[:, :4], dets[:, 4], iou)]


class Detector:
    """Wraps an Ultralytics model and returns vehicle boxes for a frame, optionally tiled."""

    def __init__(self, model: str, imgsz: int, conf: float, device: str, tile: int = 0, overlap: float = 0.2,
                 merge_iou: float = 0.5):
        from ultralytics import YOLO

        self.model = YOLO(model)
        self.classes = [i for i, name in self.model.names.items() if name in VEHICLE_NAMES]
        if not self.classes:
            raise SystemExit(f"Model has none of the classes {sorted(VEHICLE_NAMES)}: {self.model.names}")
        self.imgsz, self.conf, self.device = imgsz, conf, device
        self.tile, self.overlap, self.merge_iou = tile, overlap, merge_iou

    def _predict(self, images: list[np.ndarray], imgsz: int) -> list[np.ndarray]:
        results = self.model.predict(images, imgsz=imgsz, conf=self.conf, classes=self.classes,
                                     device=self.device, verbose=False)
        return [r.boxes.data.cpu().numpy()[:, :6] for r in results]

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        """(N, 6) boxes x1, y1, x2, y2, conf, cls in frame pixels."""
        full = self._predict([frame], self.imgsz)[0]
        height, width = frame.shape[:2]
        if not self.tile or max(width, height) <= self.tile:
            return full

        tiles = tile_grid(width, height, self.tile, self.overlap)
        crops = [frame[y1:y2, x1:x2] for x1, y1, x2, y2 in tiles]
        parts = [full]
        for (x1, y1, x2, y2), boxes in zip(tiles, self._predict(crops, self.imgsz), strict=True):
            boxes = boxes.copy()
            boxes[:, [0, 2]] += x1
            boxes[:, [1, 3]] += y1
            parts.append(boxes[~touches_inner_edge(boxes, (x1, y1, x2, y2), width, height)])
        return merge_detections(parts, self.merge_iou)


def save_detections(path: Path, rows: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, rows.astype(np.float32))


def load_detections(path: Path) -> np.ndarray:
    """Cached rows of frame, x1, y1, x2, y2, conf, cls."""
    return np.load(path)

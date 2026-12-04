"""Detect vehicles in every frame and cache the boxes for track.py.

Writes results/detections/<name>/<seq>.npy with rows frame, x1, y1, x2, y2, conf, cls and a
speed summary in results/detections/<name>/speed.csv.

Usage:
    # Full frames at 1280 px, like run_tracking.py
    python detect.py --data-root data/VisDrone2019-MOT-val --name yolo11s_1280
    # Full frame plus overlapping 1280 px tiles of the original image
    python detect.py --data-root data/VisDrone2019-MOT-val --name yolo11s_tiled --tile 1280
    # Fine-tuned model
    python detect.py --data-root data/VisDrone2019-MOT-val --name visdrone_1280 \
        --model runs/detect/yolo11s_visdrone/weights/best.pt
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from run_tracking import pick_device
from tracking.detection import Detector, save_detections
from tracking.visdrone import list_sequences

DET_DIR = Path("results") / "detections"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--name", required=True, help="Output folder below results/detections/")
    parser.add_argument("--seq", nargs="*", help="Only these sequences (default: all)")
    parser.add_argument("--model", default="yolo11s.pt")
    parser.add_argument("--imgsz", type=int, default=1280, help="Input size for the full frame")
    parser.add_argument("--conf", type=float, default=0.1, help="Keep at or below the trackers' track_low_thresh")
    parser.add_argument("--tile", type=int, default=0, help="Tile size in original pixels (0 = no tiling)")
    parser.add_argument("--overlap", type=float, default=0.2, help="Overlap between neighbouring tiles")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--max-frames", type=int, default=0)
    args = parser.parse_args()

    detector = Detector(args.model, args.imgsz, args.conf, pick_device(args.device), args.tile, args.overlap)
    sequences = [s for s in list_sequences(args.data_root) if not args.seq or s.name in args.seq]
    out_dir = DET_DIR / args.name

    speed = []
    for seq in sequences:
        frames = seq.frame_paths[: args.max_frames] if args.max_frames else seq.frame_paths
        rows = []
        start = time.perf_counter()
        for i, path in enumerate(tqdm(frames, desc=seq.name), start=1):
            boxes = detector(cv2.imread(str(path)))
            rows.append(np.column_stack([np.full(len(boxes), i), boxes]))
        elapsed = time.perf_counter() - start
        save_detections(out_dir / f"{seq.name}.npy", np.concatenate(rows) if rows else np.zeros((0, 7)))
        speed.append({"sequence": seq.name, "frames": len(frames), "fps": len(frames) / elapsed})

    table = pd.DataFrame(speed)
    table.to_csv(out_dir / "speed.csv", index=False)
    print(table.to_string(index=False))
    print(f"\nDetections in {out_dir}")


if __name__ == "__main__":
    main()

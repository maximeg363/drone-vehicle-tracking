"""Run multi-object trackers on cached detections from detect.py.

Because the detections are fixed, differences between runs come from the tracker alone.
Supported: every tracker in Ultralytics that works on boxes only, e.g. bytetrack.yaml,
botsort.yaml, ocsort.yaml and deepocsort.yaml. Appearance features (ReID) are off by default and
can be switched on with a separate ReID model, e.g. --set with_reid=True model=yolo26s-reid.onnx.
Writes results/<detections>_<tracker>/tracks/<seq>.txt in MOTChallenge format.

Usage:
    python track.py --data-root data/VisDrone2019-MOT-val --detections yolo11s_1280 \
        --trackers bytetrack.yaml botsort.yaml ocsort.yaml
"""

import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

from tracking.detection import load_detections
from tracking.mot_format import MOTWriter
from tracking.visdrone import list_sequences

DET_DIR = Path("results") / "detections"


def make_tracker(config: str, overrides: dict):
    from ultralytics.trackers.track import TRACKER_MAP
    from ultralytics.utils import YAML, IterableSimpleNamespace
    from ultralytics.utils.checks import check_yaml

    cfg = YAML.load(check_yaml(config))
    cfg.update(overrides)
    cfg = IterableSimpleNamespace(**cfg)
    if hasattr(TRACKER_MAP[cfg.tracker_type], "setup_predictor"):
        raise SystemExit(f"{cfg.tracker_type} needs the detector's raw output and cannot run on cached boxes")
    if getattr(cfg, "with_reid", False) and getattr(cfg, "model", "auto") == "auto":
        raise SystemExit("ReID with model=auto reuses the detector's features; give a ReID model, e.g. model=yolo26s-reid.onnx")
    return TRACKER_MAP[cfg.tracker_type](args=cfg), cfg


def track_sequence(seq, detections: np.ndarray, config: str, overrides: dict, out: Path) -> None:
    from ultralytics.engine.results import Boxes

    tracker, cfg = make_tracker(config, overrides)
    # Camera motion compensation and appearance features (ReID) look at the image, everything else
    # only at the boxes.
    needs_image = getattr(cfg, "gmc_method", "none") not in (None, "none") or getattr(cfg, "with_reid", False)
    shape = cv2.imread(str(seq.frame_paths[0])).shape[:2]
    mot = MOTWriter(out)
    for i, path in enumerate(tqdm(seq.frame_paths, desc=f"{seq.name} {Path(config).stem}", leave=False), start=1):
        rows = detections[detections[:, 0] == i, 1:7]
        image = cv2.imread(str(path)) if needs_image else None
        tracks = tracker.update(Boxes(rows, shape), image)
        if len(tracks):
            x1, y1, x2, y2 = tracks[:, 0], tracks[:, 1], tracks[:, 2], tracks[:, 3]
            mot.add(i, tracks[:, 4].astype(int), np.column_stack([x1, y1, x2 - x1, y2 - y1]), tracks[:, 5])
    mot.close()


def parse_overrides(pairs: list[str]) -> dict:
    """key=value pairs for the tracker config, e.g. track_buffer=60 gmc_method=none."""
    import yaml

    return {k: yaml.safe_load(v) for k, v in (p.split("=", 1) for p in pairs)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--detections", required=True, help="Folder below results/detections/")
    parser.add_argument("--trackers", nargs="+", default=["bytetrack.yaml", "botsort.yaml"])
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="Override tracker settings")
    parser.add_argument("--suffix", default="", help="Appended to the run name, e.g. _buffer60")
    args = parser.parse_args()

    overrides = parse_overrides(args.set)
    for config in args.trackers:
        run = f"{args.detections}_{Path(config).stem}{args.suffix}"
        for seq in list_sequences(args.data_root):
            path = DET_DIR / args.detections / f"{seq.name}.npy"
            if path.exists():
                out = Path("results") / run / "tracks" / f"{seq.name}.txt"
                track_sequence(seq, load_detections(path), config, overrides, out)
        print(f"Wrote results/{run}/tracks")


if __name__ == "__main__":
    main()

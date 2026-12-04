"""Convert VisDrone-DET into a YOLO dataset with the four vehicle classes.

VisDrone-DET (train: 6,471 images, val: 548 images) is the image detection part of the benchmark
and does not contain the MOT validation sequences we evaluate tracking on.

Two details matter for drone images:

* Only car, van, truck and bus become labels. Everything else, tricycles included, is background.
* Ignored regions (category 0) contain vehicles nobody labelled, e.g. a far away parking lot.
  Training on them as background would teach the model to miss real vehicles, so they are
  filled with the mean image color before the image is written.

Usage:
    python prepare_detection_data.py --src data --out data/visdrone-det-vehicles
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

# VisDrone category -> YOLO class index. The names match run_tracking.py's VEHICLE_NAMES.
CLASSES = {4: 0, 5: 1, 6: 2, 9: 3}
NAMES = ["car", "van", "truck", "bus"]
SPLITS = {"train": "VisDrone2019-DET-train", "val": "VisDrone2019-DET-val"}


def yolo_labels(annotations: np.ndarray, width: int, height: int) -> list[str]:
    """Vehicle boxes as YOLO label lines: class, x_center, y_center, width, height (normalized)."""
    lines = []
    for x, y, w, h, _, category in annotations[:, :6]:
        if category not in CLASSES or w <= 0 or h <= 0:
            continue
        cx, cy = (x + w / 2) / width, (y + h / 2) / height
        lines.append(f"{CLASSES[category]} {cx:.6f} {cy:.6f} {w / width:.6f} {h / height:.6f}")
    return lines


def mask_ignored(image: np.ndarray, annotations: np.ndarray) -> np.ndarray:
    """Fill ignored regions with the mean color of the image."""
    regions = annotations[annotations[:, 5] == 0, :4]
    if len(regions) == 0:
        return image
    out = image.copy()
    fill = image.reshape(-1, 3).mean(axis=0)
    for x, y, w, h in regions:
        out[max(0, y): y + h, max(0, x): x + w] = fill
    return out


def convert(job: tuple[Path, Path, Path, Path]) -> int:
    image_path, ann_path, image_out, label_out = job
    image = cv2.imread(str(image_path))
    # DET annotations: left, top, width, height, score, category, truncation, occlusion.
    # A few lines end in a trailing comma, so only the first 8 columns are read.
    annotations = np.loadtxt(ann_path, delimiter=",", dtype=np.int64, ndmin=2, usecols=range(8))
    height, width = image.shape[:2]
    lines = yolo_labels(annotations, width, height)
    cv2.imwrite(str(image_out), mask_ignored(image, annotations), [cv2.IMWRITE_JPEG_QUALITY, 95])
    label_out.write_text("\n".join(lines) + ("\n" if lines else ""))
    return len(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", default="data", help="Folder with VisDrone2019-DET-train and VisDrone2019-DET-val")
    parser.add_argument("--out", default="data/visdrone-det-vehicles")
    args = parser.parse_args()

    out = Path(args.out).resolve()
    for split, folder in SPLITS.items():
        src = Path(args.src) / folder
        (out / "images" / split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / split).mkdir(parents=True, exist_ok=True)
        jobs = [
            (p, src / "annotations" / f"{p.stem}.txt", out / "images" / split / p.name, out / "labels" / split / f"{p.stem}.txt")
            for p in sorted((src / "images").glob("*.jpg"))
        ]
        with ProcessPoolExecutor() as pool:
            boxes = sum(pool.map(convert, jobs, chunksize=32))
        print(f"{split}: {len(jobs)} images, {boxes} vehicle boxes")

    yaml = out / "data.yaml"
    yaml.write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n"
                    + "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES)))
    print(f"Dataset config: {yaml}")


if __name__ == "__main__":
    main()

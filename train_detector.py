"""Fine-tune a COCO-pretrained YOLO detector on VisDrone-DET vehicles.

Start from the COCO weights, so the model keeps what it knows about vehicles and only has to
learn the drone viewpoint and the small object sizes. Prepare the data first with
prepare_detection_data.py.

Choices for drone images:
* imgsz 1280, the same input size the tracker runs at, so object sizes match at test time.
* No vertical flip by default in Ultralytics; from above, a vehicle flipped upside down still
  looks like a vehicle, so flipud is turned on.
* mosaic stays on, but is switched off for the last epochs (close_mosaic) so the model ends on
  full images like the ones it sees during tracking.

Usage:
    python train_detector.py --data data/visdrone-det-vehicles/data.yaml --epochs 12
    python train_detector.py --data data/visdrone-det-vehicles/data.yaml --hours 5
"""

import argparse
from pathlib import Path

from run_tracking import pick_device


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="data/visdrone-det-vehicles/data.yaml")
    parser.add_argument("--model", default="yolo11s.pt", help="Starting weights (COCO-pretrained)")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--hours", type=float, default=None, help="Time budget; overrides --epochs if set")
    parser.add_argument("--imgsz", type=int, default=1280)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--fraction", type=float, default=1.0, help="Use only part of the training set (quick tests)")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--name", default="yolo11s_visdrone")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(args.model)
    extra = {"time": args.hours} if args.hours else {}
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        fraction=args.fraction,
        device=pick_device(args.device),
        project=str(Path("runs").resolve() / "detect"),
        name=args.name,
        exist_ok=True,
        flipud=0.5,
        close_mosaic=3,
        cos_lr=True,
        patience=0,
        workers=4,
        plots=True,
        deterministic=False,  # the deterministic MPS kernels are much slower
        **extra,
    )


if __name__ == "__main__":
    main()

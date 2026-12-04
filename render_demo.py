"""Render a short animation of a tracking run for the README.

Reads the tracker output of one run (results/<run>/tracks/<seq>.txt), draws every box with its
track ID and a short trail of its recent centers, and writes a downscaled animation.
The format follows the file name: .webp (small, rendered by GitHub) or .gif.

Usage:
    python render_demo.py --data-root data/VisDrone2019-MOT-val --run yolo11s_botsort \
        --seq uav0000137_00458_v --frames 180 --step 3 --out docs/figures/demo.webp
"""

import argparse
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from tracking.drawing import color_for_id
from tracking.evaluation import load_tracks
from tracking.visdrone import list_sequences

TRAIL = 10  # frames of trail behind each vehicle


def render(frame: np.ndarray, rows: np.ndarray, trails: dict, scale: float) -> np.ndarray:
    out = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    for tid, points in trails.items():
        if len(points) > 1:
            pts = (np.array(points) * scale).astype(np.int32)
            cv2.polylines(out, [pts], False, color_for_id(tid), 1, cv2.LINE_AA)
    for _, tid, x, y, w, h, *_ in rows:
        x1, y1, x2, y2 = (int(v * scale) for v in (x, y, x + w, y + h))
        color = color_for_id(int(tid))
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, str(int(tid)), (x1, max(10, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--run", required=True, help="Folder below results/, e.g. yolo11s_botsort")
    parser.add_argument("--seq", required=True)
    parser.add_argument("--start", type=int, default=1, help="First frame (1-based)")
    parser.add_argument("--frames", type=int, default=120, help="Number of source frames to cover")
    parser.add_argument("--step", type=int, default=2, help="Keep every n-th frame")
    parser.add_argument("--width", type=int, default=800, help="Width of the GIF in pixels")
    parser.add_argument("--fps", type=float, default=12.5)
    parser.add_argument("--quality", type=int, default=70, help="WebP quality (0 to 100)")
    parser.add_argument("--out", default="docs/figures/demo.webp")
    args = parser.parse_args()

    seq = next((s for s in list_sequences(args.data_root) if s.name == args.seq), None)
    if seq is None:
        raise SystemExit(f"Sequence {args.seq} not found")
    tracks = load_tracks(Path("results") / args.run / "tracks" / f"{seq.name}.txt")

    trails: dict[int, deque] = defaultdict(lambda: deque(maxlen=TRAIL))
    images = []
    end = min(args.start + args.frames, seq.num_frames + 1)
    for f in range(args.start, end):
        frame = cv2.imread(str(seq.frame_paths[f - 1]))
        rows = tracks[tracks[:, 0] == f]
        for _, tid, x, y, w, h, *_ in rows:
            trails[int(tid)].append((x + w / 2, y + h / 2))
        for tid in set(trails) - set(rows[:, 1].astype(int)):
            del trails[tid]  # a lost track keeps no stale trail
        if (f - args.start) % args.step:
            continue
        scale = args.width / frame.shape[1]
        rgb = cv2.cvtColor(render(frame, rows, trails, scale), cv2.COLOR_BGR2RGB)
        images.append(Image.fromarray(rgb))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    duration = int(1000 / args.fps)
    if out.suffix == ".gif":
        images = [im.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for im in images]
        images[0].save(out, save_all=True, append_images=images[1:], duration=duration, loop=0, optimize=True)
    else:
        images[0].save(out, save_all=True, append_images=images[1:], duration=duration, loop=0, quality=args.quality, method=6)
    print(f"Wrote {out} ({len(images)} frames, {out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()

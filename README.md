# Drone Vehicle Tracking

[![CI](https://github.com/maximeg363-crypto/drone-vehicle-tracking/actions/workflows/ci.yml/badge.svg)](https://github.com/maximeg363-crypto/drone-vehicle-tracking/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-AGPL--3.0-green)

How well do YOLO detectors and multi-object trackers follow vehicles in drone footage, and what
actually limits them? This project benchmarks six trackers on
[VisDrone2019-MOT](https://github.com/VisDrone/VisDrone-Dataset), breaks their errors down by
object size, occlusion and camera motion, and then fixes the two biggest causes it finds:
small objects (tiled inference) and the top-down viewpoint (fine-tuning on VisDrone-DET).

<p align="center">
  <img src="docs/figures/demo.webp" alt="Vehicles tracked with BoT-SORT in a VisDrone sequence" width="800">
  <br><sub>Fine-tuned YOLO11s with tiled inference and BoT-SORT on uav0000137_00458_v. Each color is one track ID, the line behind each box is its recent path.</sub>
</p>

## Highlights

| | HOTA | IDF1 | Vehicles found |
|---|---|---|---|
| YOLO11s (COCO) + ByteTrack | 45.1 | 52.6 | 52% |
| YOLO11s (COCO) + BoT-SORT | 50.8 | 60.6 | 55% |
| Fine-tuned YOLO11s + tiles + BoT-SORT | **54.3** | **65.0** | **77%** |

* **Camera motion compensation is what separates the trackers.** BoT-SORT beats ByteTrack by
  5.7 HOTA. Switching off its global motion compensation brings it back to ByteTrack's level,
  and adding the same compensation to Deep OC-SORT gives that tracker almost the same gain.
* **Fine-tuning fixes the viewpoint.** A COCO model has hardly seen a car roof. In the sequence
  filmed straight down it finds 18% of the vehicles; after fine-tuning on drone images, 94%.
  HOTA in that sequence goes from 28.5 to 70.9.
* **Tiling fixes small objects.** In the 4K sequence HOTA rises from 33.0 to 49.1 and ID switches
  drop from 68 to 3. The cost is about ten times slower detection.
* **Honest caveat:** MOTA goes *down* with the better detectors. Most of the new "false
  positives" are real vehicles far away that the dataset does not label (see
  [below](#why-mota-drops-while-everything-else-improves)).

## Contents

* [Setup](#setup) and [data](#data)
* [Usage](#usage)
* [Results](#results)
  * [How the evaluation treats VisDrone](#how-the-evaluation-treats-visdrone)
  * [Tracker comparison](#tracker-comparison)
  * [Why BoT-SORT wins: camera motion](#why-bot-sort-wins-camera-motion)
  * [The detector is the bottleneck](#the-detector-is-the-bottleneck)
  * [Tiled inference for small vehicles](#tiled-inference-for-small-vehicles)
  * [Fine-tuning on drone images](#fine-tuning-on-drone-images)
  * [Why MOTA drops while everything else improves](#why-mota-drops-while-everything-else-improves)
* [Project structure](#project-structure) and [tests](#tests)

## Setup

Tested on macOS with Apple Silicon (PyTorch uses the GPU via MPS). Linux with CUDA works as well.
You need Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

With [uv](https://docs.astral.sh/uv/) you can get a suitable Python in one go:

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

## Data

The datasets are not part of this repository, since their license does not allow
redistribution. Download them from the [official VisDrone repository](https://github.com/VisDrone/VisDrone-Dataset)
(the zip files are also mirrored in the [Ultralytics assets release](https://github.com/ultralytics/assets/releases/tag/v0.0.0)
used by Ultralytics' `VisDrone.yaml`) and unpack them into `data/`:

```
data/
    VisDrone2019-MOT-val/        tracking benchmark, 7 sequences (about 1.5 GB)
        sequences/<sequence>/0000001.jpg ...
        annotations/<sequence>.txt
    VisDrone2019-DET-train/      only needed for fine-tuning (6,471 images)
    VisDrone2019-DET-val/        only needed for fine-tuning (548 images)
```

Only the four-wheeled vehicle classes are used: car, van, truck and bus. VisDrone-DET contains
different scenes than the MOT sequences, so fine-tuning never sees the test videos.

## Usage

Detection is the slow part, so it runs once and its boxes are cached. Every tracker then runs
on exactly the same detections in seconds, and differences between runs come from the tracker alone.

```bash
D=data/VisDrone2019-MOT-val

# 1. Detect vehicles in every frame, full frame or full frame plus overlapping tiles
python detect.py --data-root $D --name yolo11s_1280
python detect.py --data-root $D --name yolo11s_tiled960 --tile 960

# 2. Run trackers on the cached boxes; --set overrides tracker settings
python track.py --data-root $D --detections yolo11s_1280 --trackers bytetrack.yaml botsort.yaml ocsort.yaml
python track.py --data-root $D --detections yolo11s_1280 --trackers botsort.yaml --set gmc_method=none --suffix _nogmc

# 3. Score runs with TrackEval (HOTA, MOTA, IDF1)
python evaluate.py --data-root $D --runs yolo11s_1280_bytetrack yolo11s_1280_botsort

# 4. Break errors down by object size, occlusion and camera motion (charts in docs/figures/)
python analyze_errors.py --data-root $D --runs yolo11s_1280_bytetrack yolo11s_1280_botsort

# 5. Short animation of a run for the README
python render_demo.py --data-root $D --run yolo11s_1280_botsort --seq uav0000137_00458_v
```

Fine-tuning the detector:

```bash
python prepare_detection_data.py --src data --out data/visdrone-det-vehicles
python train_detector.py --data data/visdrone-det-vehicles/data.yaml --epochs 12
python detect.py --data-root $D --name visdrone_1280 --model runs/detect/yolo11s_visdrone/weights/best.pt
```

Other tools: `inspect_data.py` prints an overview of the sequences, `render_ground_truth.py`
renders the ground truth as a video, and `run_tracking.py` runs detector and tracker end to end
and can save a video of the result.

## Results

Unless stated otherwise: YOLO11s at input size 1280, detector threshold 0.1 (so the trackers
also get the low-confidence boxes they use to recover vehicles; new tracks still need 0.25),
default tracker settings of Ultralytics. Evaluated on the six VisDrone2019-MOT validation
sequences that contain vehicles (uav0000086_00000_v has none), about 40,000 vehicle boxes.
Speeds are measured on a MacBook Pro with Apple M5 and include reading the images.

### How the evaluation treats VisDrone

Car, van, truck and bus are merged into one vehicle class, since COCO has no van and there
are only 11 trucks and buses in the whole split. Tricycles and the "others" category look a lot
like small vehicles, so a box on one of them is removed instead of being counted as a false
positive. This is the same distractor rule MOTChallenge uses. Boxes that lie at least half
inside an ignored region are dropped before scoring, as in the official VisDrone toolkit.

### Tracker comparison

All trackers get the same cached COCO detections. Appearance features are off for every
tracker, so this compares motion models and association strategies only.

| Tracker | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN |
|---|---|---|---|---|---|---|---|---|
| ByteTrack | 45.1 | 36.7 | 56.8 | 36.0 | 52.6 | 360 | 6,046 | 19,384 |
| OC-SORT | 44.6 | 36.2 | 56.2 | 36.8 | 51.6 | 416 | 4,895 | 20,148 |
| Deep OC-SORT | 44.8 | 35.8 | 57.4 | 37.5 | 52.2 | 387 | **4,221** | 20,579 |
| FastTrack | 45.1 | 37.0 | 56.5 | 36.0 | 52.9 | 341 | 6,476 | 18,973 |
| **BoT-SORT** | **50.8** | **38.8** | **67.8** | 37.2 | **60.6** | **161** | 7,174 | **17,957** |
| BoT-SORT without GMC | 45.6 | 37.3 | 57.3 | 36.5 | 52.6 | 353 | 6,076 | 19,164 |
| Deep OC-SORT with GMC | 49.3 | 37.3 | 66.3 | **38.6** | 59.4 | 255 | 4,693 | 19,778 |

Detection accuracy (DetA) is almost the same for all of them. The difference is in association
(AssA). The ablation in the last two rows shows where it comes from: global motion
compensation (GMC). Without it, BoT-SORT is no better than ByteTrack. With it, Deep OC-SORT
gains 4.5 HOTA. A longer track buffer (60 instead of 30 frames) changes nothing.

### Why BoT-SORT wins: camera motion

Every tracker here predicts each box with a Kalman filter. A panning drone moves every object
in the image at once, so the prediction lands next to the vehicle and the track is lost.
BoT-SORT estimates this global motion with sparse optical flow and shifts all predictions
before matching. Splitting the ID switches by how much the whole image moves shows the effect:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/switches_by_motion_dark.png">
  <img src="docs/figures/switches_by_motion_light.png" alt="ID switches per 100 frames by camera motion" width="600">
</picture>

With a still camera both trackers behave about the same. When the drone pans, ByteTrack loses
track much more often (43 vs. 11 switches per 100 frames).

### The detector is the bottleneck

With COCO weights almost half of all vehicles are never detected. When YOLO does fire it is
mostly right (precision around 75%), so the problem is recall.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/recall_by_size_dark.png">
  <img src="docs/figures/recall_by_size_light.png" alt="Recall by object size" width="600">
</picture>

Size matters most. Vehicles smaller than 24 px at inference size make up 27% of the ground
truth, and fewer than one in five of them is found. In the 4K sequence uav0000268_05773_v the
image is shrunk by a factor of three before detection, and recall drops to 27%. Occlusion has a
similar effect: 71% of fully visible vehicles are found, 51% of partly occluded ones and only 8%
of heavily occluded ones.

Viewpoint is the other big factor. uav0000305_00000_v is filmed straight down, and even though
the cars there are large (median width over 60 px), only 18% of them are detected. The vehicles
the COCO model does pick up in that sequence sit at the image border, where they are seen
slightly from the side. A larger input size (1920 instead of 1280) does not help there at all
(18% to 17%), which points to the viewpoint and not the object size.

These findings lead to two fixes: tiled inference for small objects and fine-tuning for the viewpoint.

### Tiled inference for small vehicles

A simply larger input size helps only a little: at 1920 px HOTA rises by 0.3, because recall for
small vehicles goes up but so do false positives. Tiled inference, as in
[SAHI](https://github.com/obss/sahi), goes further. The frame is cut into overlapping 960 px
tiles, and each tile is enlarged to 1280 px before detection. A car that is 12 px wide after a 4K
frame is shrunk to 1280 px becomes about 48 px wide. The full frame is detected as well, so large
vehicles that span several tiles are still found. Boxes cut off by an inner tile edge are dropped,
and the rest are merged with non-maximum suppression ([`tracking/detection.py`](tracking/detection.py)).
Detection speeds for tiles were measured with the fine-tuned weights, which have the same architecture.

| BoT-SORT with COCO weights | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN | Detection FPS |
|---|---|---|---|---|---|---|---|---|---|
| Full frame, 1280 | 50.8 | 38.8 | 67.8 | **37.2** | 60.6 | 161 | **7,174** | 17,957 | **27 to 38** |
| Full frame, 1920 | 51.1 | 40.8 | 65.7 | 34.9 | 60.9 | 225 | 10,908 | 15,075 | 12 to 15 |
| Full frame + 960 px tiles | **53.4** | **41.9** | **69.8** | 34.8 | **65.1** | **114** | 12,545 | **13,619** | 1.4 to 10 |

The gain depends on the resolution. In the 4K sequence HOTA jumps from 33.0 to 49.1, recall from
27% to 51% and ID switches drop from 68 to 3. In the sequences around 1344 px wide a frame needs only
two tiles and little changes. In the 2.7K sequence uav0000117_02622_v the tiles find many
vehicles that are not labelled and MOTA drops from 51.5 to 18.2. Tiling also costs time: a 4K
frame needs 15 tiles, and detection slows from 27 to 1.4 frames per second.

### Fine-tuning on drone images

[`prepare_detection_data.py`](prepare_detection_data.py) converts VisDrone-DET into a YOLO
dataset with the four vehicle classes (6,471 training images, 188,623 boxes). Ignored regions
contain vehicles nobody labelled, so they are filled with the mean image color instead of being
used as background. [`train_detector.py`](train_detector.py) fine-tunes the COCO weights for
12 epochs at 1280 px with vertical flips (from above, a flipped car still looks like a car) and
mosaic switched off for the last 3 epochs. Training took 5.7 hours on the M5.

On VisDrone-DET val the model reaches **mAP50 0.632** and mAP50-95 0.451 (car 0.869, bus 0.681,
van 0.541, truck 0.435). Vans and trucks are the hard classes, since from above they look alike.
For tracking all four are merged into one class anyway.

| BoT-SORT | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN | Vehicles found |
|---|---|---|---|---|---|---|---|---|---|
| COCO | 50.8 | 38.8 | 67.8 | **37.2** | 60.6 | 161 | **7,174** | 17,957 | 55% |
| COCO + tiles | 53.4 | 41.9 | **69.8** | 34.8 | **65.1** | **114** | 12,545 | 13,619 | 66% |
| Fine-tuned | 53.6 | 42.7 | 68.8 | 31.9 | 63.9 | 195 | 15,721 | 11,532 | 71% |
| Fine-tuned + tiles | **54.3** | **44.2** | 68.5 | 31.3 | 65.0 | 140 | 18,304 | **9,228** | **77%** |

With ByteTrack the fine-tuned detector helps in the same way (HOTA 45.1 to 48.1, with tiles 50.0).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/detectors_recall_by_size_dark.png">
  <img src="docs/figures/detectors_recall_by_size_light.png" alt="Recall by object size for COCO and fine-tuned detectors, with and without tiles" width="600">
</picture>

The two fixes complement each other. Fine-tuning lifts recall for every vehicle of normal size
(24 px and up) to between 82% and 97%, but does nothing for the tiniest ones. Tiling is what finds
those. Heavily occluded vehicles benefit as well: recall rises from 8% to 27%.

The top-down sequence shows the effect of fine-tuning most clearly:

<table>
  <tr>
    <td align="center"><img src="docs/figures/topdown_coco.webp" alt="COCO model on the top-down sequence" width="420"><br><sub>COCO weights: 18% found, HOTA 28.5</sub></td>
    <td align="center"><img src="docs/figures/topdown_finetuned.webp" alt="Fine-tuned model on the top-down sequence" width="420"><br><sub>Fine-tuned: 94% found, HOTA 70.9</sub></td>
  </tr>
</table>

### Why MOTA drops while everything else improves

Recall goes from 55% to 77% and false negatives are almost halved, yet the number of false
positives more than doubles and MOTA falls by six points. Drawing the unmatched boxes on sample
frames of the affected sequences shows why: most of them sit on real vehicles far away near the horizon, which the
VisDrone-MOT annotators did not label and did not mark as ignored either. The COCO model
simply missed them, so it was never punished.

MOTA counts every such box as an error with the same weight as a missed vehicle. HOTA and IDF1
weigh detection and association more evenly and both improve. A fair reading is that the
better detectors are better, and that MOTA on VisDrone partly measures how closely a detector
matches the annotators' choice of which distant vehicles to label. A higher confidence threshold
for new tracks would win MOTA back at the cost of recall; it is not tuned here, so all detectors
are compared under the same settings.

The trade-off with ID switches is similar. The fine-tuned model finds more small and partly
hidden vehicles, which are also the hardest to keep, so the absolute number of switches rises
slightly (161 to 195 without tiles) while IDF1 improves.

## Project structure

```
tracking/
    visdrone.py      reading sequences and annotations
    detection.py     detector wrapper, tiled inference, NMS merging, detection cache
    mot_format.py    writing tracker output in MOTChallenge format
    drawing.py       boxes, track IDs, video export
    evaluation.py    ground truth conversion, distractors and ignored regions for TrackEval
    analysis.py      matching, ID switch events, camera motion
detect.py                    detection over all sequences, cached to results/detections/
track.py                     any box-based Ultralytics tracker on cached detections
evaluate.py                  TrackEval scores per run
analyze_errors.py            error breakdown and charts
prepare_detection_data.py    VisDrone-DET to YOLO format, vehicles only
train_detector.py            fine-tuning on VisDrone-DET
render_demo.py               animations for this README
run_tracking.py              detector and tracker end to end, with optional video
inspect_data.py              dataset overview
render_ground_truth.py       ground truth as a video
tests/                       unit tests
```

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest
```

The unit tests cover annotation parsing, ground truth conversion and ignored regions, the
MOTChallenge writer, matching and ID switch detection, the tile grid and NMS merging, and the
VisDrone-DET conversion. They need no GPU, no model weights and no dataset, and run on every
push with Python 3.10 and 3.12.

## Roadmap

- [x] Tracking pipeline with ByteTrack and BoT-SORT, evaluation with TrackEval
- [x] Failure analysis by object size, occlusion and camera motion
- [x] Detection cache and comparison of six trackers, GMC ablation
- [x] Tiled inference
- [x] Fine-tuning the detector on VisDrone-DET
- [ ] Appearance features (ReID) for re-identifying vehicles after long occlusions
- [ ] Tuning the track thresholds for the fine-tuned detector
- [ ] Evaluation on the VisDrone-MOT test-dev split

## License

AGPL-3.0, since the project builds on Ultralytics, which is licensed under AGPL-3.0.
The VisDrone data has its own non-commercial license and is not included.

## Acknowledgements

* Dataset: Zhu et al., *Detection and Tracking Meet Drones Challenge*, IEEE TPAMI 2021 ([VisDrone](https://github.com/VisDrone/VisDrone-Dataset))
* Detection and tracking: [Ultralytics](https://github.com/ultralytics/ultralytics), which implements [ByteTrack](https://github.com/ifzhang/ByteTrack), [BoT-SORT](https://github.com/NirAharon/BoT-SORT), [OC-SORT](https://github.com/noahcao/OC_SORT) and Deep OC-SORT
* Evaluation: [TrackEval](https://github.com/JonathonLuiten/TrackEval)
* Tiled inference: Akyon et al., *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection*, ICIP 2022 ([SAHI](https://github.com/obss/sahi))

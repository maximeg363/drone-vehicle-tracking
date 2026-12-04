# Drone Vehicle Tracking

[![CI](https://github.com/maximeg363/drone-vehicle-tracking/actions/workflows/ci.yml/badge.svg)](https://github.com/maximeg363/drone-vehicle-tracking/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-AGPL--3.0-green)

A drone films a busy street. Can a computer follow every single car through the video, and
give each car a number that stays the same from the first frame to the last? This project
measures how well current methods do that, finds out *why* they fail, fixes the biggest
problems, and checks the result on videos that played no part in any decision.

<p align="center">
  <img src="docs/figures/demo.webp" alt="Vehicles tracked in a drone video" width="800">
  <br><sub>Result of the final pipeline. Every vehicle gets a box with its own number (track ID) and a line showing where it came from. A good tracker keeps the same number on the same car for the whole video.</sub>
</p>

## The project in one minute

**The task.** Tracking vehicles works in two steps. A *detector* (here YOLO, a neural network)
looks at each video frame on its own and draws a box around every vehicle it sees. A *tracker*
then connects these boxes from frame to frame, so that "car 12" in one frame is still "car 12" in
the next. Both steps can fail: the detector can miss a car, and the tracker can mix two cars up.

**Why drones are hard.** Detectors are usually trained on photos taken from street level. From a
drone, cars are tiny (often just 10 to 20 pixels), seen from directly above, and the camera itself
keeps moving.

**What I did.**

1. Ran six well known trackers on the [VisDrone](https://github.com/VisDrone/VisDrone-Dataset)
   benchmark (drone videos where humans have drawn a box around every vehicle) and scored them
   against these human labels.
2. Broke the errors down to find their causes: Which cars are missed? When do cars get the wrong number?
3. Fixed the biggest causes and measured the improvement.
4. Checked everything on 16 separate test videos that were never used to choose a method or a
   setting, so the gains are not just tuned to a handful of videos.

**What I found.**

| Finding | In plain words | Fix | Effect |
|---|---|---|---|
| The drone's own movement confuses trackers | When the camera pans, every car seems to jump. Trackers that do not correct for this lose cars. | Use a tracker that estimates the camera movement (BoT-SORT) | 55% fewer mixed up cars than ByteTrack |
| Small cars are invisible to the detector | A 4K frame is shrunk to a third before detection, so distant cars shrink to a few pixels. | Cut the frame into tiles and enlarge each tile (*tiled inference*) | In the 4K video, found cars rise from 27% to 51% |
| The detector has never seen a car from above | From street level, cars look very different than from the roof. | Retrain the detector on 6,471 drone images (*fine-tuning*) | In the video filmed straight down, found cars rise from 18% to 94% |
| The better detector starts too many false tracks | It also sees many uncertain things, and each one can start a new, short lived track. | Only start a new track when the detector is at least 60% sure (instead of 25%) | ID switches drop from 195 to 42 |

Together, the overall tracking score (HOTA, see below) rises from 50.8 to 57.9 on the videos
used during development. On the 16 unseen test videos it rises from 55.4 to 61.1, and the share
of frames in which each vehicle keeps its correct ID (IDF1) from 70.4 to 79.4.

<table>
  <tr>
    <td align="center"><img src="docs/figures/topdown_coco.webp" alt="Standard detector on a top-down video" width="420"><br><sub><b>Before:</b> standard detector, trained on street-level photos</sub></td>
    <td align="center"><img src="docs/figures/topdown_finetuned.webp" alt="Fine-tuned detector on a top-down video" width="420"><br><sub><b>After:</b> the same detector retrained on drone images</sub></td>
  </tr>
</table>

## How it works

```mermaid
flowchart LR
    A[Drone video] --> B["<b>Detector</b><br/>YOLO11 finds vehicles<br/>in each frame"]
    B --> C["<b>Tracker</b><br/>links boxes over time,<br/>gives each car an ID"]
    C --> D["<b>Evaluation</b><br/>compare with the<br/>human labels"]
    D --> E["<b>Error analysis</b><br/>which cars are missed,<br/>when IDs switch"]
    E -. "fixes: tiling, fine-tuning,<br/>tracker settings" .-> B
```

The detector is the slow part, so its boxes are saved once and every tracker then runs on exactly
the same boxes. This makes the comparison fair (only the tracker differs) and each extra tracker
run takes seconds instead of minutes.

### Terms used below

| Term | Meaning |
|---|---|
| **Detection** | Finding the vehicles in a single image and drawing a box around each. |
| **Tracking** | Connecting the boxes over time so each vehicle keeps one ID. |
| **ID switch** | The tracker gives a car a new number, or swaps the numbers of two cars. |
| **Recall / vehicles found** | Share of all labelled vehicles that the system finds. |
| **False positive (FP)** | A box where the labels say there is no vehicle. |
| **False negative (FN)** | A labelled vehicle that was missed. |
| **HOTA** | The main score (0 to 100). It rewards finding vehicles *and* keeping their IDs right, in equal parts. Split into **DetA** (detection) and **AssA** (keeping IDs). |
| **MOTA** | An older score that mostly counts misses and false boxes. |
| **IDF1** | How long, on average, each vehicle keeps its correct ID. |
| **GMC** | Global motion compensation: estimating how the whole image moved between two frames, so the tracker can subtract the camera's movement. |
| **COCO** | A large photo dataset of everyday scenes. Standard YOLO models are trained on it. |
| **Fine-tuning** | Continuing to train an existing model on new, more specific images. |
| **ReID** | Re-identification: describing what a vehicle looks like, so the tracker can recognize it again after it was hidden. |
| **Validation / test split** | The validation videos are used while developing (to compare ideas and pick settings). The test videos are only used at the end, to check that the result holds on new data. |

## Highlights in numbers

| | HOTA (validation) | HOTA (test) | IDF1 (test) | MOTA (test) |
|---|---|---|---|---|
| YOLO11s (COCO) + ByteTrack | 45.1 | 49.0 | 60.8 | 52.0 |
| YOLO11s (COCO) + BoT-SORT | 50.8 | 55.4 | 70.4 | 55.1 |
| Fine-tuned YOLO11s + BoT-SORT, tuned | 57.9 | **61.1** | **79.4** | **67.3** |
| Fine-tuned YOLO11s + tiles + BoT-SORT, tuned | **58.0** | 61.0 | 79.2 | 64.9 |

Validation: 6 VisDrone2019-MOT val sequences (about 40,000 vehicle boxes), used for all decisions.
Test: 16 VisDrone2019-MOT test-dev sequences (about 126,000 vehicle boxes), used only once at the end.

* **Camera motion compensation is what separates the trackers.** BoT-SORT beats ByteTrack by
  5.7 HOTA. Switching off its global motion compensation brings it back to ByteTrack's level,
  and adding the same compensation to Deep OC-SORT gives that tracker almost the same gain.
* **Fine-tuning fixes the viewpoint.** In the sequence filmed straight down HOTA goes from 28.5 to 70.9.
* **Tiling fixes small objects, but only in high resolution video.** In the 4K sequence HOTA rises
  from 33.0 to 49.1 and ID switches drop from 68 to 3. Most test videos are 1360 px wide or less,
  so there tiling makes no difference while detection gets several times slower.
* **A better detector needs different tracker settings.** With the default settings MOTA even
  went *down* after fine-tuning, because the detector also finds distant vehicles nobody labelled
  and many of them start new tracks. Raising the threshold for new tracks fixes this
  (validation MOTA 31.9 to 49.8).
* **The results hold on unseen data.** Every decision was made on the validation videos. On the
  test videos the same pipeline gains 5.7 HOTA and 12.2 MOTA over the COCO baseline.
* **Negative result: appearance features (ReID) do not help here.** Two ReID models change HOTA
  by less than 0.1, because the remaining errors are mostly vehicles the detector misses for a long
  time, not vehicles that are mixed up.

## Contents

* [Detailed results](#detailed-results)
  * [How the evaluation treats VisDrone](#how-the-evaluation-treats-visdrone)
  * [Tracker comparison](#tracker-comparison)
  * [Why BoT-SORT wins: camera motion](#why-bot-sort-wins-camera-motion)
  * [The detector is the bottleneck](#the-detector-is-the-bottleneck)
  * [Tiled inference for small vehicles](#tiled-inference-for-small-vehicles)
  * [Fine-tuning on drone images](#fine-tuning-on-drone-images)
  * [Why MOTA drops while everything else improves](#why-mota-drops-while-everything-else-improves)
  * [Tuning the tracker for the new detector](#tuning-the-tracker-for-the-new-detector)
  * [Appearance features (ReID) do not help here](#appearance-features-reid-do-not-help-here)
  * [Results on unseen test videos](#results-on-unseen-test-videos)
* [Setup](#setup), [data](#data) and [usage](#usage)
* [Project structure](#project-structure) and [tests](#tests)

## Detailed results

Unless stated otherwise: YOLO11s at input size 1280, detector threshold 0.1 (so the trackers
also get the low-confidence boxes they use to recover vehicles; new tracks still need 0.25),
default tracker settings of Ultralytics. Evaluated on the six VisDrone2019-MOT validation
sequences that contain vehicles (uav0000086_00000_v has none), about 40,000 vehicle boxes.
All decisions below were made on these videos; the [last section](#results-on-unseen-test-videos)
checks them on the separate test split.
Speeds are measured on a MacBook Pro with Apple M5 and include reading the images.

### How the evaluation treats VisDrone

> **In short:** the system is only judged on cars, vans, trucks and buses, and it is not punished for boxes on tricycles or in areas the annotators left blank.


Car, van, truck and bus are merged into one vehicle class, since COCO has no van and there
are only 11 trucks and buses in the whole split. Tricycles and the "others" category look a lot
like small vehicles, so a box on one of them is removed instead of being counted as a false
positive. This is the same distractor rule MOTChallenge uses. Boxes that lie at least half
inside an ignored region are dropped before scoring, as in the official VisDrone toolkit.

### Tracker comparison

> **In short:** six trackers get exactly the same detector boxes. BoT-SORT is clearly best, and the experiment in the last two rows shows that its camera motion correction is the reason.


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

> **In short:** trackers guess where each car will be in the next frame. When the drone turns, every car appears to jump and the guess is wrong, unless the tracker subtracts the camera's own movement.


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

> **In short:** the tracker can only follow cars the detector finds, and the standard detector misses almost half of them: mostly small, hidden, or seen straight from above.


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

> **In short:** instead of shrinking the whole 4K frame, cut it into pieces, enlarge each piece and detect cars in every piece. Tiny cars become visible, at the cost of speed.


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

> **In short:** the detector was retrained on drone photos so it learns what cars look like from above. It now finds 71% of vehicles instead of 55%, and 77% together with tiling.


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

The before and after animation at the [top of this page](#the-project-in-one-minute) shows the top-down sequence.

### Why MOTA drops while everything else improves

> **In short:** the better detector also finds distant cars nobody labelled. The MOTA score counts these as mistakes, so it goes down even though the detector got better.


Recall goes from 55% to 77% and false negatives are almost halved, yet the number of false
positives more than doubles and MOTA falls by six points. Drawing the unmatched boxes on sample
frames of the affected sequences shows why: most of them sit on real vehicles far away near the horizon, which the
VisDrone-MOT annotators did not label and did not mark as ignored either. The COCO model
simply missed them, so it was never punished.

MOTA counts every such box as an error with the same weight as a missed vehicle. HOTA and IDF1
weigh detection and association more evenly and both improve. A fair reading is that the
better detectors are better, and that MOTA on VisDrone partly measures how closely a detector
matches the annotators' choice of which distant vehicles to label. All detectors above use the
same default tracker settings, so the comparison is fair. The next section shows that a higher
threshold for starting new tracks wins MOTA back.

The trade-off with ID switches is similar. The fine-tuned model finds more small and partly
hidden vehicles, which are also the hardest to keep, so the absolute number of switches rises
slightly (161 to 195 without tiles) while IDF1 improves.

### Tuning the tracker for the new detector

> **In short:** the tracker's default settings were made for a different detector. Starting a new track only for confident boxes removes most short false tracks, raises HOTA, MOTA and IDF1, and cuts the ID switches from 195 to 42.

A tracker uses detector boxes in two ways: to continue existing tracks and to start new ones. By
default a single box with a confidence of 0.25 is enough to start a new track. The fine-tuned
detector produces many more boxes than the COCO model (50,689 vs. 32,019 above 0.25 on the
validation videos), including distant unlabelled vehicles and duplicate boxes, and each of them can
start a short false track. Raising the thresholds for starting tracks and for the first matching
round fixes this. Weak boxes down to 0.1 are still used to *continue* tracks, so recall drops only a little.

| Fine-tuned detector, BoT-SORT | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN |
|---|---|---|---|---|---|---|---|---|
| Default: high 0.25, new track 0.25 | 53.6 | 42.7 | 68.8 | 31.9 | 63.9 | 195 | 15,721 | **11,532** |
| high 0.25, new track 0.4 | 55.1 | 44.5 | 69.7 | 38.9 | 66.6 | 126 | 12,602 | 11,870 |
| high 0.25, new track 0.5 | 56.5 | 45.8 | 71.1 | 44.2 | 69.3 | 81 | 10,100 | 12,297 |
| **high 0.5, new track 0.6** | **57.9** | **46.9** | 72.9 | 49.8 | **71.2** | 42 | 6,838 | 13,353 |
| high 0.5, new track 0.7 | 57.5 | 46.0 | **73.1** | **50.3** | 70.3 | 38 | 4,913 | 15,065 |
| high 0.5, new track 0.8 | 54.6 | 41.4 | 72.8 | 46.9 | 65.3 | **25** | **2,080** | 19,287 |

The best setting (high 0.5, new track 0.6) was then used unchanged for everything else. With
tiles it gives HOTA 58.0 and recall 74%. For the COCO detector the same setting barely changes
HOTA (50.8 with and without), since that model has far fewer uncertain boxes: tuning matters
because the detector changed. The setting is passed on the command line, so the tracker YAML
files stay untouched:

```bash
python track.py --data-root $D --detections visdrone_1280 --trackers botsort.yaml \
    --set track_high_thresh=0.5 new_track_thresh=0.6 --suffix _tuned
```

### Appearance features (ReID) do not help here

> **In short:** teaching the tracker what each car looks like was supposed to help it find cars again after they were hidden. It made no measurable difference, and the reason says something about where the remaining errors are.

BoT-SORT can compare an appearance vector of each vehicle in addition to its position. Two
encoders were tried on top of the tuned setting: the official Ultralytics ReID model
`yolo26s-reid` and the ImageNet classifier `yolo11n-cls`, which has seen many cars. A third idea,
using the backbone of the fine-tuned detector, was dropped because it took about 10 seconds per frame.

| Fine-tuned detector, BoT-SORT, tuned | HOTA | AssA | MOTA | IDF1 | ID switches |
|---|---|---|---|---|---|
| Without ReID | 57.9 | 72.9 | 49.8 | 71.2 | 42 |
| ReID with yolo26s-reid | 57.9 | 72.9 | 49.6 | 71.1 | 42 |
| ReID with yolo11n-cls | 57.9 | 72.9 | 49.8 | 71.2 | 42 |
| ReID with yolo11n-cls, looser matching | 57.9 | 72.9 | 49.7 | 71.1 | 42 |

There are three reasons. After tuning there are only 42 ID switches left in about 2,400 frames, so
there is little to fix. BoT-SORT only uses appearance for candidates that also overlap in position,
so it cannot bring back a car that reappears somewhere else after a long gap. And many vehicles
are 15 to 30 px wide; crops that small, enlarged to the encoder's input size, look much alike. The
remaining association errors are mostly vehicles the detector misses for longer than the track
buffer, which is a detection problem, not an appearance problem.

ReID can be switched on with `--set with_reid=True model=yolo26s-reid.onnx` (needs `onnxruntime`).

### Results on unseen test videos

> **In short:** every choice above was made on the same six videos. On 16 new videos the improvements hold: HOTA rises from 55.4 to 61.1, MOTA from 55.1 to 67.3.

The VisDrone2019-MOT test-dev split has 17 sequences, 16 of which contain vehicles (about 126,000
vehicle boxes). None of them was looked at before the final runs. All four detectors were run once,
with default and with tuned tracker settings, and nothing was changed afterwards.

| Test-dev | HOTA | DetA | AssA | MOTA | IDF1 | ID switches | FP | FN | Vehicles found |
|---|---|---|---|---|---|---|---|---|---|
| COCO + ByteTrack | 49.0 | 48.0 | 51.0 | 52.0 | 60.8 | 1,163 | 24,113 | 35,339 | 72% |
| COCO + BoT-SORT | 55.4 | 50.3 | 62.0 | 55.1 | 70.4 | 412 | 26,168 | 30,141 | 76% |
| COCO + tiles + BoT-SORT | 56.3 | 50.8 | 63.5 | 53.4 | 71.6 | 378 | 33,538 | 24,863 | 80% |
| Fine-tuned + BoT-SORT | 57.2 | 51.0 | 65.2 | 53.0 | 72.6 | 568 | 42,742 | **16,027** | **87%** |
| **Fine-tuned + BoT-SORT, tuned** | **61.1** | **56.4** | 67.2 | **67.3** | **79.4** | 207 | **20,109** | 20,976 | 83% |
| Fine-tuned + tiles + BoT-SORT, tuned | 61.0 | 55.7 | **67.9** | 64.9 | 79.2 | **189** | 25,752 | 18,335 | 86% |

What carries over and what does not:

* **BoT-SORT vs. ByteTrack** holds (+6.4 HOTA, 65% fewer ID switches).
* **Fine-tuning plus tuning** holds and is even larger than on validation for MOTA (+12.2) and IDF1 (+9.0).
* **Tiling** does not help on average. 10 of the 16 test videos are 1360 px wide or less, where a
  frame needs at most two tiles. It still gives the best result on the only 2.7K test video
  (HOTA 35.5 to 40.9). Tiling is worth its cost only for high resolution footage.
* **A weakness of fine-tuning:** in uav0000073_00600_v the only vehicle is a large van filmed from
  close up and cut off at the image border. The COCO model finds it, the fine-tuned model does not,
  since VisDrone-DET has few such close views. With 13 boxes this hardly affects the total, but it
  shows that fine-tuning trades some street-level ability for the drone view.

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
    VisDrone2019-MOT-test-dev/   final test, 17 sequences (about 2.1 GB), same layout
    VisDrone2019-DET-train/      only needed for fine-tuning (6,471 images)
    VisDrone2019-DET-val/        only needed for fine-tuning (548 images)
```

Only the four-wheeled vehicle classes are used: car, van, truck and bus. VisDrone-DET contains
different scenes than the MOT sequences, so fine-tuning never sees the test videos.
The MOT splits are only on Google Drive and Baidu; if Google Drive reports that the download
quota is exceeded, adding the file to your own Drive and downloading the copy usually works.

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
python track.py --data-root $D --detections yolo11s_1280 --trackers botsort.yaml --set with_reid=True model=yolo26s-reid.onnx --suffix _reid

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
- [x] Tuning the track thresholds for the fine-tuned detector
- [x] Appearance features (ReID), with a negative result
- [x] Evaluation on the VisDrone-MOT test-dev split
- [ ] Fine-tuning on the VisDrone-MOT train split (7.5 GB), which has the same kind of video as the test
- [ ] Choosing tiling automatically from the frame resolution

## License

AGPL-3.0, since the project builds on Ultralytics, which is licensed under AGPL-3.0.
The VisDrone data has its own non-commercial license and is not included.

## Acknowledgements

* Dataset: Zhu et al., *Detection and Tracking Meet Drones Challenge*, IEEE TPAMI 2021 ([VisDrone](https://github.com/VisDrone/VisDrone-Dataset))
* Detection and tracking: [Ultralytics](https://github.com/ultralytics/ultralytics), which implements [ByteTrack](https://github.com/ifzhang/ByteTrack), [BoT-SORT](https://github.com/NirAharon/BoT-SORT), [OC-SORT](https://github.com/noahcao/OC_SORT) and Deep OC-SORT
* Evaluation: [TrackEval](https://github.com/JonathonLuiten/TrackEval)
* Tiled inference: Akyon et al., *Slicing Aided Hyper Inference and Fine-tuning for Small Object Detection*, ICIP 2022 ([SAHI](https://github.com/obss/sahi))

# MultiCamVehicleTracking

Multi-camera vehicle tracking on CityFlow: follow each vehicle across several traffic cameras, give it one
global ID, and write a timestamped route file (camera, entry time, exit time). The project measures how much
a learned travel-time rule between cameras improves matching over appearance alone.

CS5330 Computer Vision course project, Northeastern University, Fall 2026 (Naga Pavithra Lagisetty).

## Pipeline

```
videos -> 1. YOLO11m + ByteTrack per camera -> 2. re-ID embedding per track (ResNet50 trained on VeRi-776)
       -> 3. travel-time windows + exit/entry sides between cameras (learned from training labels)
       -> 4. Hungarian matching per camera pair (modes: appearance, timing, both)
       -> 5. global IDs with union-find -> 6. routes.csv, AI City result file, IDF1
```

## Results

Cross-camera IDF1 on the held-out CityFlow test scenario S05 (all settings tuned on training scenarios
S01, S03, S04 only; only vehicles seen in 2+ cameras count, all cameras evaluated together):

| S05 cameras | appearance | timing | both (appearance + travel time) |
|---|---|---|---|
| all 19 cameras | 0.247 | 0.252 | **0.327** |

**Demo video** ([watch, 15 s](https://drive.google.com/file/d/1QdWQQbUWDAukcx_SPo8VjO5a-qq6po35/view?usp=sharing)):
**follow the green bus, ID G7, as it moves across cameras.** S05 cameras c033-c036 in a 2x2 grid with the
`both` mode's global IDs; the bus keeps the same ID as it leaves c033 and c034 and enters c035 (scenario
time 23-45 s, shown at about 1.5x speed).

Re-ID model on VeRi-776 (query vs test, 1,678 queries):

| Model | mAP | rank-1 | rank-5 |
|---|---|---|---|
| ResNet50, ImageNet weights only (no fine-tuning) | 0.097 | 0.345 | 0.504 |
| **ResNet50 fine-tuned on VeRi-776 (ours)** | **0.686** | **0.908** | **0.956** |

Every run, sweep and setting is recorded in `RESULTS.md`.

## Install

Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
```

## Model weights

| File | Size | Where |
|---|---|---|
| Re-ID model `model.pt` (ResNet50, trained on VeRi-776, mAP 0.686) | 95 MB | [Google Drive folder](https://drive.google.com/drive/folders/1h33oGh5NbMj6Szl9K_IlKDFeAlmAFDnb?usp=sharing) |
| YOLO11m `yolo11m.pt` (COCO) | 39 MB | downloaded automatically by ultralytics |

Download from the [Google Drive folder](https://drive.google.com/drive/folders/1h33oGh5NbMj6Szl9K_IlKDFeAlmAFDnb?usp=sharing). Put `model.pt` at `outputs/reid/main/model.pt`, or
pass its path with `--weights`. If the folder also has `camera_links.json` (travel-time windows learned from
the training labels), put it at `outputs/camera_links.json` to enable the travel-time rule in the
multi-camera demo; without it the demo matches by appearance only.

## Demo

The demo needs only a short traffic video (any format OpenCV reads) and `model.pt`. It does not need the
CityFlow folder layout.

```bash
python scripts/demo.py --video path/to/traffic.mp4 --weights path/to/model.pt --frames 100
```

It will:
1. Detect and track vehicles in the first 100 frames with YOLO11m + ByteTrack, and save three frames with
   boxes and track IDs to `outputs/demo/frames/`.
2. Take two crops far apart in time from each of the longest tracks (`outputs/demo/crops/`), embed them
   with the trained re-ID model, and save a similarity matrix to `outputs/demo/reid_similarity.png`.
   It prints, for every crop, the most similar other crop, and the share that is the same vehicle.

Example output on a CityFlow clip (100 frames):
```
10 vehicle tracks, 634 boxes
re-ID: 12 crops, 512-d embeddings
mean similarity, same vehicle: 0.73; different vehicles: 0.39
nearest other crop is the same vehicle for 83% of crops
```

Multi-camera (the full pipeline: same vehicle, same global ID in every camera). Give 2+ videos from
cameras that record at the same time:

```bash
python scripts/demo.py --videos path/to/S05/c033/vdo.avi path/to/S05/c034/vdo.avi --weights path/to/model.pt --frames 300
```

It tracks vehicles in each video, embeds every track, and matches tracks across cameras. If
`outputs/camera_links.json` (travel-time windows learned from training labels with
`scripts/learn_links.py`) covers the cameras, the travel-time rule is combined with appearance (mode
`both`); otherwise appearance only (`--mode` overrides). It prints every cross-camera match and saves one
image per vehicle seen in 2+ cameras to `outputs/demo/multicam/G<id>.jpg`: each camera side by side, the
vehicle highlighted in yellow with a zoomed crop. Videos from other sources that do not start at the same
time can be aligned with `--offsets`. On S05 c033 + c034 (300 frames each) it finds 3 vehicles in both
cameras, all correct, in about 1.5 minutes on an M-series Mac.

Re-ID only, on a folder of vehicle images (name them `<vehicle>_<anything>.jpg` to also get the
same-vehicle score, for example the `crops/` folder written above):

```bash
python scripts/demo.py --images outputs/demo/crops --weights path/to/model.pt
```

Run time: about 15 s on an Apple M-series Mac, about 35 s on CPU (`--device cpu`) for 100 frames, after a
one-time model download. Use `--frames` to make it shorter.

## Full pipeline

CityFlow (AI City Challenge) and VeRi-776 must be requested from their owners and downloaded manually; set
their paths in `configs/default.yaml`. Each stage has one script and reads the previous stage's files, so
stages can be rerun alone. Training scenarios are S01, S03, S04; the test scenario is S05.

```bash
# 1. tracking inside each camera -> outputs/<scenario>/<camera>/tracks.csv
for s in S01 S03 S04 S05; do python scripts/run_tracking.py --scenario $s; done
python scripts/eval_single_cam.py --scenario S01          # single-camera IDF1 vs gt

# 2. re-ID model (VeRi-776) and one embedding per track -> outputs/<scenario>/<camera>/embeddings.npz
python scripts/train_reid.py
python scripts/eval_reid.py                               # mAP / rank-1 on VeRi query/test
for s in S01 S03 S04 S05; do python scripts/embed_tracks.py --scenario $s; done

# 3. travel-time windows and exit/entry sides from training labels -> outputs/camera_links.json
python scripts/learn_links.py

# 4-5. cross-camera matching and global IDs, all three modes
python scripts/match.py --scenario S05 --mode all

# 6. route file, AI City result file and cross-camera IDF1 (appended to RESULTS.md)
python scripts/evaluate.py --scenario S05
```

All scripts take `--config configs/default.yaml` (the default). Add `--cameras c033 c034 c035 c036` to
`run_tracking.py`, `embed_tracks.py`, `match.py` and `evaluate.py` to run on a subset of cameras.

Outputs of the last step, in `outputs/S05/`:
- `routes.csv`: one row per vehicle visit, `global_id, camera, track_id, entry_time_s, exit_time_s,
  entry_frame, exit_frame` (times on the shared scenario clock).
- `matching/<mode>/aic_submission.txt`: AI City format, `camera_id obj_id frame_id xmin ymin width height
  xworld yworld` (world coordinates -1).
- `matching/<mode>/mtmc_metrics.json`: IDF1, IDP, IDR and more.

Tuning (training scenarios only): `sweep_min_track_len.py`, `sweep_matching.py`, `sweep_static.py`,
`sweep_grouping.py`. All thresholds live in `configs/default.yaml`.

Visual checks:
- `make_review_video.py --scenario S05 --cameras c033 c034 c035 c036 --seconds 60`: 2x2 video with global IDs.
- `show_global_ids.py --scenario S05 --cameras c033 c034 c035 c036 --filter right`: one image per global ID
  across cameras (`--filter wrong` for errors, labelled with gt).
- `show_matches.py`, `show_neighbours.py`, `plot_gaps.py`, `make_figures.py`: matched pairs, re-ID nearest
  neighbours, travel-time histograms, report figures.

Papers and ideas used are listed in `SOURCES.md`.

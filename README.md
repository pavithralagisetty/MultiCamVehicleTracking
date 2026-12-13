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

Result on the held-out CityFlow S05 subset (cameras c033-c036), cross-camera IDF1:
appearance 0.287, timing 0.250, **both 0.348**.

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
their paths in `configs/default.yaml`. Every stage reads the previous stage's files:

```bash
python scripts/run_tracking.py --config configs/default.yaml --scenario S01
python scripts/train_reid.py   --config configs/default.yaml
python scripts/eval_reid.py    --config configs/default.yaml
python scripts/embed_tracks.py --config configs/default.yaml --scenario S01
python scripts/learn_links.py  --config configs/default.yaml
python scripts/match.py        --config configs/default.yaml --scenario S05 --cameras c033 c034 c035 c036 --mode all
python scripts/evaluate.py     --config configs/default.yaml --scenario S05 --cameras c033 c034 c035 c036
```

All thresholds live in `configs/default.yaml` and were tuned on training scenarios S01, S03 and S04 only.
Results of every run are in `RESULTS.md`; papers and ideas used are in `SOURCES.md`.

## Tests

```bash
pytest
```

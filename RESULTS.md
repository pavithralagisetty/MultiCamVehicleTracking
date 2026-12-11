# Results

Numbers from every run (date, config, mode, IDF1, IDP, IDR).

## Single-camera tracking, S01 (2026-12-02)

Tracking: YOLO `yolo11m.pt`, imgsz 1280, det_conf 0.1, agnostic_nms True, box_source detection, ROI True, min_track_len 10, drop_static False. Eval: IoU 0.5, box_scale 1.0.

| camera | gt ids | our tracks | IDF1 | IDP | IDR | MOTA | ID switches | IDF1 gt-overlap only* |
|---|---|---|---|---|---|---|---|---|
| c001 | 77 | 77 | 0.378 | 0.235 | 0.960 | -2.162 | 0 | 0.621 |
| c002 | 75 | 112 | 0.560 | 0.398 | 0.943 | -0.474 | 1 | 0.762 |

\* Diagnostic only, not a real score: drops our tracks that never overlap a gt box. CityFlow MTMC gt labels only vehicles seen in 2+ cameras, so single-camera vehicles count as false positives and pull IDP down.

## min_track_len sweep, training cameras (2026-12-02)

Unfiltered tracks from the re-track; filter applied at load time. Mean over the 36 cameras of S01, S03, S04. IoU 0.5, box_scale 1.0.

| min_track_len | IDR | IDF1 | IDP |
|---|---|---|---|
| 1 | 0.9446 | 0.3656 | 0.2476 |
| 2 | 0.9445 | 0.3659 | 0.2479 |
| 3 | 0.9439 | 0.3666 | 0.2491 |
| 5 | 0.9421 | 0.3670 | 0.2504 |
| 7 | 0.9415 | 0.3673 | 0.2508 |
| 10 | 0.9325 | 0.3646 | 0.2514 |

Rule: largest length with mean IDR within 0.005 of the best -> **7** (provisional; IDF1 also peaks there). Short-visit cameras, IDR at 3 / 5 / 7 / 10: S04 c024 0.804 / 0.761 / 0.761 / 0.543, S04 c019 0.987 / 0.982 / 0.975 / 0.962. To revisit at step 10 with cross-camera IDF1.

## Re-ID on VeRi-776 (query vs test, same id + same camera excluded, flip TTA)

| date | model | dim | epochs | batch | mAP | rank-1 | rank-5 | queries |
|---|---|---|---|---|---|---|---|---|
| 2026-12-02 | ImageNet ResNet50, no re-ID training | 512 | - | - | 0.0965 | 0.3451 | 0.5042 | 1678 |
| 2026-12-02 | run `main` | 512 | 60 | P16xK4 | 0.6858 | 0.9076 | 0.9559 | 1678 |

## Cross-camera match diagnostics (step 9, S01 training; tracks labelled by gt overlap)

Pair precision = matches joining tracks of the same gt vehicle / all matches. Recall = (camera pair, gt vehicle)
links found / links possible. Config: min_track_len 7, min_sim 0.6, links from S01/S03/S04 (5-95 pct + 2 s).

| date | cameras | use_sides | mode | matches | precision | recall |
|---|---|---|---|---|---|---|
| 2026-12-02 | c001, c002 | true | appearance | 88 | 0.375 | 0.623 |
| 2026-12-02 | c001, c002 | true | timing | 61 | 0.213 | 0.245 |
| 2026-12-02 | c001, c002 | true | both | 47 | 0.553 | 0.491 |
| 2026-12-02 | c001, c002 | false | timing | 91 | 0.143 | 0.245 |
| 2026-12-02 | c001, c002 | false | both | 74 | 0.459 | 0.642 |
| 2026-12-02 | c001-c005 | true | appearance | 789 | 0.188 | 0.215 |
| 2026-12-02 | c001-c005 | true | timing | 840 | 0.213 | 0.261 |
| 2026-12-02 | c001-c005 | true | both | 452 | 0.564 | 0.371 |

## Cross-camera IDF1 (all cameras together, gt vehicles in 2+ cameras)

| date | scenario | mode | config | IDF1 | IDP | IDR |
|---|---|---|---|---|---|---|
| 2026-12-02 | S01 (5 cams) | appearance | min_track_len 7, min_sim 0.5, use_sides -, multi-cam preds only True | 0.2769 | 0.2023 | 0.4388 |
| 2026-12-02 | S01 (5 cams) | timing | min_track_len 7, min_sim -, use_sides True, multi-cam preds only True | 0.2981 | 0.2188 | 0.4676 |
| 2026-12-02 | S01 (5 cams) | both | min_track_len 7, min_sim 0.6, use_sides True, multi-cam preds only True | 0.4490 | 0.3764 | 0.5564 |
| 2026-12-02 | S03 (6 cams) | appearance | min_track_len 7, min_sim 0.5, use_sides -, multi-cam preds only True | 0.1339 | 0.0739 | 0.7108 |
| 2026-12-02 | S03 (6 cams) | timing | min_track_len 7, min_sim -, use_sides True, multi-cam preds only True | 0.1422 | 0.0882 | 0.3672 |
| 2026-12-02 | S03 (6 cams) | both | min_track_len 7, min_sim 0.6, use_sides True, multi-cam preds only True | 0.4225 | 0.5757 | 0.3336 |
| 2026-12-02 | S04 (25 cams) | appearance | min_track_len 7, min_sim 0.5, use_sides -, multi-cam preds only True | 0.1351 | 0.0803 | 0.4232 |
| 2026-12-02 | S04 (25 cams) | timing | min_track_len 7, min_sim -, use_sides True, multi-cam preds only True | 0.2509 | 0.1788 | 0.4205 |
| 2026-12-02 | S04 (25 cams) | both | min_track_len 7, min_sim 0.6, use_sides True, multi-cam preds only True | 0.3830 | 0.3111 | 0.4979 |

### Threshold sweep for matching (step 10, training scenarios only)

`scripts/sweep_matching.py`, mean cross-camera IDF1 over S01/S03/S04; full grid in `outputs/sweep_matching.csv`.
Grid: min_track_len {3,5,7,10} x min_sim {0.5,0.6,0.7,0.8} x use_sides {true,false} (only the knobs each mode uses).
The travel time windows were learned from these same scenarios, so timing/both are optimistic here (in-sample);
these rows only pick thresholds. Chosen: min_track_len 7 for all modes; appearance min_sim 0.5; timing use_sides true;
both min_sim 0.6, use_sides true.

| mode | best setting | mean IDF1 | S01 | S03 | S04 |
|---|---|---|---|---|---|
| appearance | len 7, min_sim 0.5 | 0.1819 | 0.277 | 0.134 | 0.135 |
| timing | len 7, use_sides true | 0.2304 | 0.298 | 0.142 | 0.251 |
| both | len 7, min_sim 0.6, use_sides true | 0.4181 | 0.449 | 0.422 | 0.383 |
| both | len 7, min_sim 0.6, use_sides false | 0.3230 | 0.339 | 0.363 | 0.266 |
| 2026-12-02 | S02 (4 cams) | appearance | min_track_len 7, min_sim 0.5, use_sides -, multi-cam preds only True | 0.1587 | 0.0968 | 0.4414 |
| 2026-12-03 | S05 (4 cams) | appearance | min_track_len 7, min_sim 0.5, use_sides -, multi-cam preds only True | 0.1492 | 0.0953 | 0.3430 |
| 2026-12-03 | S05 (4 cams) | timing | min_track_len 7, min_sim -, use_sides True, multi-cam preds only True | 0.2127 | 0.1427 | 0.4177 |
| 2026-12-03 | S05 (4 cams) | both | min_track_len 7, min_sim 0.6, use_sides True, multi-cam preds only True | 0.2339 | 0.1603 | 0.4324 |

## Single-camera tracking, S05 (2026-12-03)

Tracking: YOLO `yolo11m.pt`, imgsz 1280, det_conf 0.1, agnostic_nms True, box_source detection, ROI True, min_track_len 7, drop_static False. Eval: IoU 0.5, box_scale 1.0.

| camera | gt ids | our tracks | IDF1 | IDP | IDR | MOTA | ID switches | IDF1 gt-overlap only* |
|---|---|---|---|---|---|---|---|---|
| c033 | 203 | 357 | 0.507 | 0.344 | 0.957 | -0.795 | 40 | 0.656 |
| c034 | 168 | 369 | 0.251 | 0.149 | 0.785 | -3.675 | 6 | 0.473 |
| c035 | 189 | 309 | 0.445 | 0.313 | 0.767 | -0.906 | 8 | 0.529 |
| c036 | 114 | 416 | 0.271 | 0.160 | 0.872 | -3.612 | 50 | 0.494 |

\* Diagnostic only, not a real score: drops our tracks that never overlap a gt box. CityFlow MTMC gt labels only vehicles seen in 2+ cameras, so single-camera vehicles count as false positives and pull IDP down.

## Final three-mode comparison (step 11)

Test: S05 subset c033, c034, c035, c036 (chosen from training links only: every pair connected in S04, most
training vehicles, 2.1 GB of video). Run once with all thresholds fixed on S01/S03/S04. IDF1 counts only gt
vehicles seen in 2+ of these 4 cameras, so it is not comparable to full-S05 numbers. Training rows are
in-sample for the travel time windows (learned from the same gt). Figure: `outputs/figures/idf1_by_mode.png`.

| scenario | role | appearance | timing | both | both vs appearance |
|---|---|---|---|---|---|
| S01 (5 cams) | train | 0.277 | 0.298 | 0.449 | +0.172 |
| S03 (6 cams) | train | 0.134 | 0.142 | 0.422 | +0.288 |
| S04 (25 cams) | train | 0.135 | 0.251 | 0.383 | +0.248 |
| **S05 subset (4 cams)** | **test** | **0.149** | **0.213** | **0.234** | **+0.085** |
| S02 (4 cams) | test, appearance only | 0.159 | - | - | - |

## Parked-car filter sweep (2026-12-03, training only)

`scripts/sweep_static.py`: drop tracks whose box centre moves less than `min_displacement_px` over the
whole track (`tracking.drop_static`), each mode with its tuned matching settings. Mean cross-camera IDF1 over
S01/S03/S04 (in-sample travel time windows, so this picks the threshold; it is not a result).
Chosen: **150 px** (best for appearance and both; timing is within 0.003 of its best at 200).

| mode | off | 25 | 50 | 100 | 150 | 200 |
|---|---|---|---|---|---|---|
| appearance | 0.182 | 0.268 | 0.304 | 0.327 | **0.346** | 0.333 |
| timing | 0.230 | 0.275 | 0.300 | 0.323 | 0.340 | **0.343** |
| both | 0.418 | 0.436 | 0.452 | 0.457 | **0.461** | 0.459 |

Per scenario at 150 px vs off: appearance S01 0.277→0.313, S03 0.134→0.454, S04 0.135→0.271;
timing S01 0.298→0.331, S03 0.142→0.329, S04 0.251→0.361; both S01 0.449→0.461, S03 0.422→0.455,
S04 0.383→0.468. Gains come from precision (both: mean IDP 0.421→0.519, IDR 0.463→0.461).

### S05 subset, run 2 (after the training-tuned parked-car filter)

Second S05 run, done once after the filter was fixed on training data (user decision, 2026-12-03). Nothing
else changed. Run 1 (0.149 / 0.213 / 0.234, filter off) stays the first, untouched test result; its outputs
are kept in `outputs/S05_run1/`. Rows below: drop_static True, min_displacement_px 150.

| run | appearance | timing | both | both vs appearance |
|---|---|---|---|---|
| run 1, filter off | 0.149 | 0.213 | 0.234 | +0.085 |
| **run 2, filter 150 px** | **0.157** | **0.250** | **0.293** | **+0.137** |

| date | scenario | mode | config | IDF1 | IDP | IDR |
|---|---|---|---|---|---|---|
| 2026-12-03 | S05 (4 cams) | appearance | min_track_len 7, min_sim 0.5, use_sides -, multi-cam preds only True | 0.1567 | 0.1113 | 0.2646 |
| 2026-12-03 | S05 (4 cams) | timing | min_track_len 7, min_sim -, use_sides True, multi-cam preds only True | 0.2500 | 0.1864 | 0.3797 |
| 2026-12-03 | S05 (4 cams) | both | min_track_len 7, min_sim 0.6, use_sides True, multi-cam preds only True | 0.2934 | 0.2250 | 0.4214 |

## Per-camera centring and group check (2026-12-04, training only)

Two additions, each tuned by mean cross-camera IDF1 on S01/S03/S04 (`scripts/sweep_grouping.py`, parked-car
filter 150 px on). In-sample travel time windows, so this picks settings; it is not a result.

* `center_per_camera`: subtract each camera's mean track embedding, then re-normalize, before cosine similarity.
* `min_group_sim`: when two groups are about to merge, refuse if the mean similarity over all their track pairs
  is below this. Stops chains like A-B-C joining A and C when they look different (seen in S05 run 2, G197).

Timing mode keeps both off so it stays timing-only. Mean IDF1, best min_sim per cell:

| mode | before | + group check | + centring | + both |
|---|---|---|---|---|
| appearance | 0.346 (min_sim 0.5) | 0.396 (0.5, group 0.6) | 0.417 (0.5) | **0.435** (0.5, group 0.4) |
| both | 0.461 (min_sim 0.6) | 0.488 (0.3, group 0.5) | **0.504** (0.3) | 0.507 (0.2, group 0.3) |

Chosen: appearance {min_sim 0.5, centring, min_group_sim 0.4}; both {min_sim 0.3, centring, no group check,
since it adds only +0.003}. Re-tuning min_sim alone (no centring) already moves both from 0.461 to 0.483,
because 0.6 was picked before the parked-car filter existed.

Final training config (mean IDF1 / IDP / IDR): appearance 0.435 / 0.417 / 0.461; timing 0.340 / 0.295 / 0.410;
both 0.504 / 0.485 / 0.542 (S01 0.506, S03 0.460, S04 0.546). The gap between both and appearance on training
shrinks from +0.115 to +0.069. S05 not re-run with these settings.

### S05 subset, run 3 (final)

Final S05 run (user decision, 2026-12-04), all settings fixed on training above; nothing tuned on S05.
Run 2 outputs kept in `outputs/S05_run2/`, run 1 in `outputs/S05_run1/`. S05 is now closed.

| run | change (tuned on training) | appearance | timing | both | both vs appearance |
|---|---|---|---|---|---|
| run 1 | none | 0.149 | 0.213 | 0.234 | +0.085 |
| run 2 | + parked-car filter 150 px | 0.157 | 0.250 | 0.293 | +0.137 |
| **run 3** | **+ centring, group check (appearance), min_sim re-tuned** | **0.287** | **0.250** | **0.348** | **+0.061** |

Run 3 IDP / IDR: appearance 0.247 / 0.344, timing 0.186 / 0.380, both 0.311 / 0.395. Largest predicted
group: appearance 11 tracks (27 in run 2), both 7 (13 in run 2).

| date | scenario | mode | config | IDF1 | IDP | IDR |
|---|---|---|---|---|---|---|
| 2026-12-04 | S05 (4 cams) | appearance | min_track_len 7, min_sim 0.5, use_sides -, multi-cam preds only True | 0.2871 | 0.2465 | 0.3438 |
| 2026-12-04 | S05 (4 cams) | timing | min_track_len 7, min_sim -, use_sides True, multi-cam preds only True | 0.2500 | 0.1864 | 0.3797 |
| 2026-12-04 | S05 (4 cams) | both | min_track_len 7, min_sim 0.3, use_sides True, multi-cam preds only True | 0.3482 | 0.3114 | 0.3950 |
| 2026-12-11 | S05 (19 cams) | appearance | min_track_len 7, min_sim 0.5, use_sides -, multi-cam preds only True | 0.2465 | 0.1899 | 0.3515 |
| 2026-12-11 | S05 (19 cams) | timing | min_track_len 7, min_sim -, use_sides True, multi-cam preds only True | 0.2524 | 0.2154 | 0.3049 |
| 2026-12-11 | S05 (19 cams) | both | min_track_len 7, min_sim 0.3, use_sides True, multi-cam preds only True | 0.3268 | 0.3398 | 0.3147 |

### S05 full, all 19 cameras (2026-12-11)

Same frozen settings as run 3 (nothing tuned on S05); the 15 cameras not in the subset were tracked and
embedded for this run. Run 3 subset outputs kept in `outputs/S05_run3/`. Log: `outputs/logs/s05_full.log`.
IDF1 counts gt vehicles seen in 2+ of the 19 cameras (337 gt vehicles).

| cameras | appearance | timing | both | both vs appearance |
|---|---|---|---|---|
| 4 (c033-c036), run 3 | 0.287 | 0.250 | 0.348 | +0.061 |
| **19 (full S05)** | **0.247** | **0.252** | **0.327** | **+0.080** |

Full S05 IDP / IDR: appearance 0.190 / 0.352, timing 0.215 / 0.305, both 0.340 / 0.315. Largest predicted
group: appearance 77 tracks, timing 17, both 12. `routes.csv` (both): 274 vehicles, 1029 rows, up to 12 cameras.

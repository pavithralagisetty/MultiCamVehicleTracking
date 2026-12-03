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

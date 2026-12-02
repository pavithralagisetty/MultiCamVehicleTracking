# Results

Numbers from every run (date, config, mode, IDF1, IDP, IDR).

## Single-camera tracking, S01 (2026-12-02)

Tracking: YOLO `yolo11m.pt`, imgsz 1280, det_conf 0.1, agnostic_nms True, box_source detection, ROI True, min_track_len 10, drop_static False. Eval: IoU 0.5, box_scale 1.0.

| camera | gt ids | our tracks | IDF1 | IDP | IDR | MOTA | ID switches | IDF1 gt-overlap only* |
|---|---|---|---|---|---|---|---|---|
| c001 | 77 | 77 | 0.378 | 0.235 | 0.960 | -2.162 | 0 | 0.621 |
| c002 | 75 | 112 | 0.560 | 0.398 | 0.943 | -0.474 | 1 | 0.762 |

\* Diagnostic only, not a real score: drops our tracks that never overlap a gt box. CityFlow MTMC gt labels only vehicles seen in 2+ cameras, so single-camera vehicles count as false positives and pull IDP down.

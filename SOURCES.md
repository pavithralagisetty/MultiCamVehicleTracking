# Sources

Ideas, papers and repos used in this project, for citation in the report.

## Data
- CityFlow / AI City Challenge MTMC: Tang et al., "CityFlow: A City-Scale Benchmark for Multi-Target Multi-Camera Vehicle Tracking and Re-Identification", CVPR 2019. https://arxiv.org/abs/1903.09254
  (MTMC gt only labels vehicles that pass through 2+ cameras; explains low single-camera IDP.)

## Tracking (stage 1)
- YOLO detector via Ultralytics: https://github.com/ultralytics/ultralytics (library, COCO-pretrained YOLO11m).
- ByteTrack: Zhang et al., "ByteTrack: Multi-Object Tracking by Associating Every Detection Box", ECCV 2022. https://arxiv.org/abs/2110.06864 (Ultralytics' built-in implementation is used.)

## Evaluation
- IDF1 / IDP / IDR: Ristani et al., "Performance Measures and a Data Set for Multi-Target, Multi-Camera Tracking", ECCV Workshops 2016. https://arxiv.org/abs/1609.01775
- py-motmetrics (library): https://github.com/cheind/py-motmetrics

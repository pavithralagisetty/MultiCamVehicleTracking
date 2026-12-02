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

## Re-ID (stage 2)
- VeRi-776: Liu et al., "A Deep Learning-Based Approach to Progressive Vehicle Re-identification for Urban Surveillance", ECCV 2016. https://github.com/JDAI-CV/VeRidataset
- ResNet50 backbone (torchvision, ImageNet weights): He et al., "Deep Residual Learning for Image Recognition", CVPR 2016. https://arxiv.org/abs/1512.03385
- Batch-hard triplet loss and PK sampling: Hermans et al., "In Defense of the Triplet Loss for Person Re-Identification", 2017. https://arxiv.org/abs/1703.07737
- BNNeck (triplet before BatchNorm, CE after), label smoothing, random erasing, lr 3.5e-4 with step decay: Luo et al., "Bag of Tricks and A Strong Baseline for Deep Person Re-identification", CVPRW 2019. https://arxiv.org/abs/1903.07071
- Random erasing: Zhong et al., "Random Erasing Data Augmentation", AAAI 2020. https://arxiv.org/abs/1708.04896

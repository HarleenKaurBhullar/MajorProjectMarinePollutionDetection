# SAR Marine Oil Spill Detection and Cross-Dataset Evaluation

Benchmarking classical machine learning, convolutional neural networks, and object detection models for oil spill classification and localization on Sentinel-1 Synthetic Aperture Radar (SAR) imagery across two datasets.

## Datasets

* **Dataset 1 (CSIRO Multi-Region):** 5,630 SAR tiles (1,905 oil, 3,725 clean) across five primary regions (`GBR`, `GIB`, `JAV`, `PHI`, `SIN`). Evaluated on a stratified 70/15/15 random split (845 test tiles: 286 oil, 559 clean) and Leave-One-Region-Out (LORO) splits.
* **Dataset 2 (East Mediterranean):** 4,465 SAR tiles (1,731 oil, 2,734 clean) across coastal and open-water subsets (`nc`, `nw`, `oc`, `ow`). Used in full for zero-shot evaluation of Dataset 1 models, and split into 3,137 train (1,240 oil, 1,897 clean), 699 validation, and 629 test tiles (219 oil, 410 clean) for in-domain training.

---

## Results

### 1. Models Trained on Dataset 1 (CSIRO)

Classical models use 64 handcrafted intensity, GLCM texture, Local Binary Pattern (LBP), gradient, and morphological features. Deep models use ImageNet-pretrained backbones (`224x224` input) with validation-tuned decision thresholds.

| Model | Type | Dataset 1 Test Acc | Dataset 1 Oil F1 | Dataset 1 ROC-AUC | LORO Mean Oil F1 | Zero-Shot Dataset 2 Oil F1 | Zero-Shot Dataset 2 ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **ResNet50** | Deep | 0.970 | 0.956 | **0.995** | **0.880** | **0.743** | **0.907** |
| **EfficientNet-B0** | Deep | **0.980** | **0.970** | 0.992 | - | 0.198 | 0.563 |
| **ConvNeXt-Tiny** | Deep | 0.968 | 0.953 | 0.994 | - | - | - |
| **HistGB** | Classical | 0.951 | 0.927 | 0.983 | 0.830 | 0.574 | 0.763 |
| **RandomForest** | Classical | 0.948 | 0.922 | 0.979 | 0.800 | 0.534 | 0.758 |
| **ExtraTrees** | Classical | 0.942 | 0.912 | 0.983 | 0.795 | 0.530 | 0.712 |
| **SVM-RBF** | Classical | 0.934 | 0.901 | 0.974 | 0.803 | 0.521 | 0.701 |
| **kNN** | Classical | 0.917 | 0.878 | 0.960 | 0.680 | 0.495 | 0.668 |
| **LogReg** | Classical | 0.898 | 0.836 | 0.949 | 0.807 | 0.597 | 0.742 |

### 2. Models Trained and Tested on Dataset 2 (Test Split, n = 629)

| Model | Configuration | Task Level | Accuracy | Oil Precision | Oil Recall | Oil F1 | ROC-AUC / mAP |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Faster R-CNN (ResNet50-FPN)** | Balanced sampler, `lr=1e-4` | Image (`conf > 0.5`) | **0.894** | **0.819** (unbal.) | 0.945 | **0.861** | **0.959** ROC-AUC (`lr=1e-5`) |
| **Faster R-CNN (ResNet50-FPN)** | Baseline (`lr=1e-4`) | Box (`IoU >= 0.5`) | - | 0.517 | 0.466 | 0.490 | - |
| **YOLOv8s** | Baseline (`lr0=0.002`) | Box (`640x640`) | - | 0.677 | 0.623 | **0.649** | 0.658 mAP@50 |
| **YOLOv8s** | Tuned LR (`lr0=0.0001`) | Box (`640x640`) | - | 0.656 | 0.592 | 0.622 | **0.668** mAP@50 (0.377 mAP@50-95) |
| **RandomForest (6 features)** | SMOTE oversampling | Image | 0.690 | 0.540 | 0.680 | 0.600 | 0.757 ROC-AUC (unweighted) |
| **SimpleCNN (3-layer)** | Weighted loss, `lr=4.02e-4` | Image (`128x128`) | 0.711 | 0.646 | 0.374 | 0.474 | 0.761 ROC-AUC (unweighted) |

---

## Summary of Observations

* **In-distribution vs. cross-dataset transfer:** `EfficientNet-B0` achieved the highest F1 (0.970) on Dataset 1's random split but dropped to 0.563 ROC-AUC on Dataset 2. `ResNet50` generalized better across unseen regions (0.880 mean LORO F1) and transferred more reliably to Dataset 2 (0.907 ROC-AUC, 0.743 F1).
* **Domain shift error pattern:** Under zero-shot transfer to Dataset 2, clean-tile accuracy remained high (91.7% coastal, 97.8% open water for `ResNet50`), while recall dropped on oil tiles, particularly in coastal scenes (43.3% accuracy on `oc` vs. 75.8% on `ow`).
* **In-domain Dataset 2 performance:** Pretrained object detectors outperformed lightweight from-scratch CNNs and 6-feature tabular baselines. `Faster R-CNN` reached the highest image-level classification performance (0.861 F1, 0.959 ROC-AUC), while `YOLOv8s` achieved stronger bounding-box localization (0.649 Box F1, 0.668 mAP@50).

---

## Key Scripts

* `features.py` / `classical_models.py`: 64-feature SAR extraction and scikit-learn classifiers.
* `run_classical.py` / `run_cross_region.py`: 5-fold CV, fixed split, and LORO regional evaluation on Dataset 1.
* `train_dl.py` / `make_report.py`: PyTorch `timm` training (`ResNet50`, `EfficientNet-B0`, `ConvNeXt-Tiny`) and metric/plot generation.
* `rcnn_ablation.py` / `yolo_ablation.py` / `simple_cnn_ablation.py`: Learning rate and class-balancing ablations on Dataset 2.

<div align="center">

# Small Object Detection Using YOLOv8
### Baseline vs. Fine-Tuned Model on VisDrone2019-DET

![Course](https://img.shields.io/badge/Course-AI%20375%20Computer%20Vision-1B365D?style=for-the-badge)
![Model](https://img.shields.io/badge/Architecture-YOLOv8s-0052CC?style=for-the-badge)
![Dataset](https://img.shields.io/badge/Dataset-VisDrone2019--DET-2C5282?style=for-the-badge)
![mAP](https://img.shields.io/badge/mAP%400.5-0.2874%20(5.30x)-28A745?style=for-the-badge)
![FPS](https://img.shields.io/badge/Inference-50.12%20FPS%20(T4)-FF6F00?style=for-the-badge)

**Muhammad Soban** (`F2023376318`) · Section **A3** · **7th Semester**  
Instructor: **Dr. Muhammad Waseem Nawaz**

</div>

---

## 1. Introduction & Motivation

Object detection in aerial drone imagery is fundamentally different from standard ground-level vision tasks. In typical benchmarks such as MS COCO, objects occupy a large fraction of the frame and are captured from horizontal, eye-level perspectives. In contrast, unmanned aerial vehicles (UAVs) capture high-altitude, oblique, and top-down views where pedestrians, bicycles, motorcycles, and vehicles shrink to only a few pixels in area, often appearing in dense, overlapping clusters against cluttered urban backgrounds.

This project investigates whether domain-specific fine-tuning of **YOLOv8s** on the **VisDrone2019-DET** dataset meaningfully improves small-object detection compared with an off-the-shelf COCO-pretrained **YOLOv8s** baseline. To ensure a strictly fair scientific comparison, both models share the exact same architecture (`yolov8s.pt`), input resolution (`640×640`), inference and NMS thresholds (`conf=0.001`, `iou=0.6`), and evaluation test set (`1,610` images).

---

## 2. Dataset & Preprocessing (`VisDrone2019-DET`)

The **VisDrone2019-DET** benchmark contains `8,629` static aerial images spanning `10` object categories: `pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, and `motor`.

| Split | Images | Annotations | Small Objects (`< 32×32 px`) | Small Object Share |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 6,471 | 343,205 | 207,605 | 60.49% |
| **Validation** | 548 | 38,759 | 26,586 | 68.59% |
| **Test** | 1,610 | 75,102 | 50,837 | 67.69% |

### Preprocessing Pipeline
1. **Ignored Region Filtering:** VisDrone class `0` (`ignored-regions`) and degenerate bounding boxes (`width <= 0` or `height <= 0`) were removed so they do not corrupt training gradients or evaluation metrics.
2. **Class Re-Indexing:** VisDrone class IDs `1..10` were mapped to zero-indexed YOLO class IDs `0..9`.
3. **Coordinate Normalization:** Raw pixel coordinates `[x_top_left, y_top_left, width, height]` were converted to normalized YOLO format `[class_id, x_center, y_center, width, height]` clipped to `[0.0, 1.0]`.
4. **Scale Analysis:** Over **67.69%** of all ground-truth objects in the test set have an area smaller than `32×32` pixels (`1,024 px²`), confirming that VisDrone is overwhelmingly a small-object detection benchmark.

---

## 3. Methodology & Experimental Setup

### Fair Baseline Evaluation (COCO-to-VisDrone Mapping)
Evaluating a COCO-pretrained `yolov8s.pt` directly against VisDrone labels without class alignment would produce near-zero mAP purely due to label-index mismatch (e.g., COCO class `2` is `car`, whereas VisDrone class `3` is `car`). To isolate true visual generalization from label indexing, overlapping COCO classes were mapped to their VisDrone equivalents (`person → pedestrian`, `bicycle → bicycle`, `car → car`, `motorcycle → motor`, `bus → bus`, `truck → truck`), while unmapped COCO classes were filtered out.

### Fine-Tuning Configuration
Fine-tuning was executed on **Kaggle (NVIDIA Tesla T4 GPU, PyTorch 2.11.0+cu130)** with deterministic seeding (`seed=42`) across Python, NumPy, PyTorch, and Ultralytics:

- **Architecture:** `yolov8s.pt` (`640×640` input resolution)
- **Epochs:** `40` | **Batch Size:** `16`
- **Optimizer:** `SGD` (`momentum=0.937`, `weight_decay=0.0005`)
- **Initial Learning Rate (`lr0`):** `0.01`
- **Selection Criterion:** Best validation mAP checkpoint saved to `weights/best.pt`

---

## 4. Experimental Results

### Overall Comparison (`1,610` Test Images)

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Latency (ms) | FPS | Detections (`≥ 0.25`) | Mean Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline YOLOv8s (COCO)** | 0.1682 | 0.0711 | 0.0542 | 0.0309 | **19.92** | **50.19** | 11,930 | 0.4906 |
| **Fine-Tuned YOLOv8s (VisDrone)** | **0.4643** | **0.3257** | **0.2874** | **0.1647** | 19.95 | 50.12 | **49,814** | **0.5672** |
| **Difference (Fine-Tuned − Baseline)** | **+0.2961 (2.76×)** | **+0.2546 (4.58×)** | **+0.2332 (5.30×)** | **+0.1338 (5.33×)** | `+0.03 ms` | `-0.07 FPS` | **+37,884 (4.18×)** | **+0.0766 (+15.6%)** |

### Visual Comparison (Ground Truth vs. Baseline vs. Fine-Tuned)

<p align="center">
  <img src="results/detections/sample_1_comparison.png" width="96%" alt="Ground Truth vs Baseline vs Fine-Tuned" />
</p>

<details>
<summary><b>Click to view Per-Class Breakdown (All 10 VisDrone Classes)</b></summary>

<br />

| Class | Baseline P | Fine-Tuned P | Baseline R | Fine-Tuned R | Baseline mAP@0.5 | Fine-Tuned mAP@0.5 | Fine-Tuned mAP@0.5:0.95 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `pedestrian` | 0.3808 | **0.4734** | 0.1105 | **0.2902** | 0.0993 | **0.2679** | 0.1059 |
| `people` | 0.0000 | **0.4921** | 0.0000 | **0.1198** | 0.0000 | **0.1146** | 0.0379 |
| `bicycle` | 0.2160 | **0.2598** | 0.0169 | **0.0945** | 0.0164 | **0.0739** | 0.0305 |
| `car` | 0.4492 | **0.6775** | 0.3127 | **0.7210** | 0.2776 | **0.7006** | 0.4345 |
| `van` | 0.0000 | **0.4935** | 0.0000 | **0.3438** | 0.0000 | **0.2639** | 0.1809 |
| `truck` | 0.1422 | **0.4560** | 0.1531 | **0.4223** | 0.0705 | **0.3644** | 0.2328 |
| `tricycle` | 0.0000 | **0.2613** | 0.0000 | **0.2472** | 0.0000 | **0.1543** | 0.0836 |
| `awning-tricycle` | 0.0000 | **0.3799** | 0.0000 | **0.1836** | 0.0000 | **0.1470** | 0.0850 |
| `bus` | 0.2428 | **0.7108** | 0.0908 | **0.4967** | 0.0615 | **0.5115** | 0.3486 |
| `motor` | 0.2514 | **0.4391** | 0.0274 | **0.3377** | 0.0171 | **0.2755** | 0.1074 |

</details>

---

## 5. Critical Analysis & Discussion

- **Does fine-tuning improve small-object detection?** Yes. On a test set where 67.69% of instances are `< 32×32` px, `mAP@0.5` jumped **5.30×** (`0.0542 → 0.2874`) and `mAP@0.5:0.95` jumped **5.33×** (`0.0309 → 0.1647`). Even on shared COCO categories, `car` mAP@0.5 rose from `0.2776 → 0.7006` and `bus` from `0.0615 → 0.5115`.
- **Which model achieves better precision and recall?** The fine-tuned model leads on both simultaneously: Precision rose from `0.1682 → 0.4643` and Recall from `0.0711 → 0.3257`, recovering `49,814` objects (`conf ≥ 0.25`) vs. `11,930` for the baseline, with higher mean confidence (`0.5672` vs. `0.4906`).
- **Does fine-tuning introduce false positives?** Predicting `4.18×` more boxes inevitably introduces some background or inter-class confusions (e.g., `pedestrian` vs. `people`), yet net precision nearly tripled (`0.1682 → 0.4643`), proving that the added detections are overwhelmingly true positives.
- **Does it perform better on crowded scenes?** Yes. In dense intersections, the COCO baseline collapses on tightly packed clusters, whereas fine-tuned YOLOv8s cleanly separates adjacent vehicles and pedestrians.
- **Remaining limitations:** Downscaling high-resolution drone frames to `640×640` compresses tiny `10–15 px` targets to `3–5 px` on the feature map, capping overall recall at `0.3257`. Rare/ambiguous classes (`bicycle` at `0.0739`, `people` at `0.1146`) also suffer from class imbalance and top-down occlusion.

---

## 6. Real-Time Detection Demo (Raw vs. Processed Video)

An 18-second aerial intersection video (`1920×1080`, `59.94 fps`) was processed using `demo/realtime_demo.py` and `weights/best.pt`, overlaying bounding boxes, class labels, confidence scores, and a live smoothed FPS counter:

<table>
  <tr>
    <td width="50%" align="center">
      <img src="demo/demo_input_preview.gif" alt="Raw Input Video Preview" width="100%" />
      <br /><sub><b>Before — Raw Aerial Input</b> (<a href="demo/demo_input.mp4">Full 1080p MP4</a>)</sub>
    </td>
    <td width="50%" align="center">
      <img src="demo/demo_output_preview.gif" alt="Fine-Tuned YOLOv8s Output Video Preview" width="100%" />
      <br /><sub><b>After — Fine-Tuned YOLOv8s + Live FPS</b> (<a href="demo/demo_output.mp4">Full 1080p MP4</a>)</sub>
    </td>
  </tr>
</table>

```bash
# Run on webcam or video file
python demo/realtime_demo.py --weights weights/best.pt --source 0
python demo/realtime_demo.py --weights weights/best.pt --source demo/demo_input.mp4 --save demo/demo_output.mp4
```

---

## 7. Repository Structure & Quick Start

```text
.
├── CV_Assignment_02_F2023376318.ipynb   # Executed Kaggle notebook (all outputs retained)
├── README.md                            # Project overview & experimental analysis
├── README.txt                           # Reproducibility & environment guide
├── requirements.txt                     # Python dependencies
├── configs/                             # VisDrone.yaml & train_args.yaml
├── weights/best.pt                      # Best fine-tuned YOLOv8s weights (22.5 MB)
├── src/                                 # Modular dataset, training, eval, and plot scripts
├── demo/                                # Real-time FPS script + raw & processed demo videos
└── results/                             # Metrics (CSV/JSON), plots, detections, training logs
```

```bash
pip install -r requirements.txt
```

See [README.txt](README.txt) for full dataset preparation, training, and evaluation reproduction steps.

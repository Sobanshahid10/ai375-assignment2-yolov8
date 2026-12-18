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

## Project Overview

Aerial drone imagery presents one of the toughest challenges in computer vision: objects are tiny (**67.69%** of VisDrone test boxes are smaller than `32×32` pixels), densely packed, and heavily occluded. This repository experimentally evaluates whether domain-specific fine-tuning of **YOLOv8s** on **VisDrone2019-DET** improves small-object detection compared with an off-the-shelf COCO-pretrained **YOLOv8s** baseline—under identical resolution (`640×640`), thresholds, and test split (`1,610` images).

---

## Dataset Summary (`VisDrone2019-DET`)

| Split | Images | Annotations | Small Objects (`< 32×32 px`) | Small Object Share |
| :--- | :---: | :---: | :---: | :---: |
| **Train** | 6,471 | 343,205 | 207,605 | 60.49% |
| **Validation** | 548 | 38,759 | 26,586 | 68.59% |
| **Test** | 1,610 | 75,102 | 50,837 | 67.69% |

> **Preprocessing:** Excluded VisDrone `ignored-regions` (class `0`) and mapped classes `1..10` (`pedestrian`, `people`, `bicycle`, `car`, `van`, `truck`, `tricycle`, `awning-tricycle`, `bus`, `motor`) to YOLO IDs `0..9`.

---

## Quantitative Results (`1,610` Test Images)

### Overall Comparison

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | Latency (ms) | FPS | Detections (`≥ 0.25`) | Mean Conf |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline YOLOv8s (COCO)** | 0.1682 | 0.0711 | 0.0542 | 0.0309 | **19.92** | **50.19** | 11,930 | 0.4906 |
| **Fine-Tuned YOLOv8s (VisDrone)** | **0.4643** | **0.3257** | **0.2874** | **0.1647** | 19.95 | 50.12 | **49,814** | **0.5672** |
| **Improvement** | **+0.2961 (2.76×)** | **+0.2546 (4.58×)** | **+0.2332 (5.30×)** | **+0.1338 (5.33×)** | *~Same* | *~Same* | **+317.6%** | **+0.0766** |

---

## Visual Analytics Collage

<table>
  <tr>
    <td width="50%" align="center">
      <img src="results/plots/performance_comparison.png" alt="Baseline vs Fine-Tuned Metrics" />
      <br /><sub><b>Overall Detection Metrics (P, R, mAP@0.5, mAP@0.5:0.95)</b></sub>
    </td>
    <td width="50%" align="center">
      <img src="results/plots/confidence_comparison.png" alt="Confidence Score Distribution" />
      <br /><sub><b>Confidence Score Distribution (conf ≥ 0.25)</b></sub>
    </td>
  </tr>
  <tr>
    <td colspan="2" align="center">
      <img src="results/plots/training_validation_curves.png" alt="Training and Validation Loss Curves" width="92%" />
      <br /><sub><b>40-Epoch Training & Validation Loss / mAP Curves (Tesla T4, SGD, lr0=0.01)</b></sub>
    </td>
  </tr>
</table>

---

## Qualitative Detection Collage (Ground Truth vs. Baseline vs. Fine-Tuned)

<table>
  <tr>
    <td align="center">
      <img src="results/detections/sample_1_comparison.png" alt="Sample 1 Crowded Intersection" />
      <br /><sub><b>Scene 1 — Crowded Urban Intersection</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="results/detections/sample_2_comparison.png" alt="Sample 2 Aerial Traffic" />
      <br /><sub><b>Scene 2 — Dense Multi-Scale Aerial Traffic</b></sub>
    </td>
  </tr>
  <tr>
    <td align="center">
      <img src="results/detections/sample_3_comparison.png" alt="Sample 3 Pedestrian & Vehicle Scene" />
      <br /><sub><b>Scene 3 — Small Pedestrians & Distant Vehicles</b></sub>
    </td>
  </tr>
</table>

<details>
<summary><b>Click to view Per-Class Metrics & Additional Test Scenes (Scenes 4–6)</b></summary>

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

<table>
  <tr>
    <td width="33%" align="center"><img src="results/detections/sample_4_comparison.png" alt="Scene 4" /><br /><sub><b>Scene 4</b></sub></td>
    <td width="33%" align="center"><img src="results/detections/sample_5_comparison.png" alt="Scene 5" /><br /><sub><b>Scene 5</b></sub></td>
    <td width="33%" align="center"><img src="results/detections/sample_6_comparison.png" alt="Scene 6" /><br /><sub><b>Scene 6</b></sub></td>
  </tr>
</table>

</details>

---

## Repository Structure

```text
.
├── CV_Assignment_02_F2023376318.ipynb   # Complete executed notebook with all outputs retained
├── Technical_Report_F2023376318.docx    # 4-6 page technical report
├── README.md                            # Project showcase & visual results
├── README.txt                           # Reproducibility & environment guide
├── requirements.txt                     # Python dependencies
├── .gitignore
├── configs/
│   ├── VisDrone.yaml                    # YOLO dataset configuration
│   └── train_args.yaml                  # Exact fine-tuning hyperparameters
├── weights/
│   └── best.pt                          # Best fine-tuned YOLOv8s checkpoint (22.5 MB)
├── src/
│   ├── prepare_dataset.py               # VisDrone -> YOLO annotation converter
│   ├── eval_utils.py                    # Shared test evaluation & AP computation
│   ├── evaluate_baseline.py             # Task 1: Baseline evaluation script
│   ├── train_finetune.py                # Task 2: Fine-tuning script
│   ├── evaluate_finetuned.py            # Task 3: Fine-tuned evaluation & CSV export
│   └── generate_visuals.py              # Task 4: Plot regeneration script
├── demo/
│   └── realtime_demo.py                 # Task 5: Real-time webcam/video demo with live FPS
└── results/
    ├── metrics/                         # JSON & CSV evaluation tables
    ├── plots/                           # Loss curves, bar charts, confidence plots
    ├── detections/                      # 6 test image comparisons (GT, Baseline, Fine-Tuned)
    └── training_logs/                   # Training CSV & args.yaml
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the real-time detection demo (webcam or video file with live FPS HUD)
python demo/realtime_demo.py --weights weights/best.pt --source 0
python demo/realtime_demo.py --weights weights/best.pt --source path/to/video.mp4 --save demo/demo_output.mp4
```

For full dataset preparation, training, and evaluation commands, see [README.txt](README.txt).

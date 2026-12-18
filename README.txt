================================================================================
AI 375: COMPUTER VISION — ASSIGNMENT 2
Small Object Detection Using YOLOv8: Baseline vs Fine-Tuned Model
================================================================================

Student Name : Muhammad Soban
Student ID   : F2023376318
Section      : A3
Semester     : 7th
Course       : AI 375 - Computer Vision
Instructor   : Dr. Muhammad Waseem Nawaz

--------------------------------------------------------------------------------
1. DATASET DETAILS
--------------------------------------------------------------------------------
Dataset: VisDrone2019-DET
Sources:
  - Kaggle: https://www.kaggle.com/datasets/banuprasadb/visdrone-dataset/data
  - GitHub: https://github.com/VisDrone/VisDrone-Dataset

Splits Used:
  - Train : 6,471 images | 343,205 annotations (207,605 small objects < 32x32 px, 60.49%)
  - Val   :   548 images |  38,759 annotations ( 26,586 small objects < 32x32 px, 68.59%)
  - Test  : 1,610 images |  75,102 annotations ( 50,837 small objects < 32x32 px, 67.69%)

Classes (10):
  0: pedestrian, 1: people, 2: bicycle, 3: car, 4: van,
  5: truck, 6: tricycle, 7: awning-tricycle, 8: bus, 9: motor

--------------------------------------------------------------------------------
2. PREPROCESSING STEPS
--------------------------------------------------------------------------------
- Excluded VisDrone class 0 ("ignored-regions") and any invalid boxes (w <= 0 or h <= 0).
- Mapped VisDrone class IDs 1..10 to zero-indexed YOLO class IDs 0..9.
- Converted bounding boxes from pixel [x_top_left, y_top_left, width, height]
  to normalized YOLO format [class_id, x_center, y_center, width, height] clipped
  to [0.0, 1.0].
- Generated configs/VisDrone.yaml pointing to images/{train,val,test}.

--------------------------------------------------------------------------------
3. EXECUTION ENVIRONMENT & RANDOM SEED
--------------------------------------------------------------------------------
- Training/Evaluation Platform : Kaggle Notebook (NVIDIA Tesla T4 GPU)
- PyTorch Version              : 2.11.0+cu130 (CUDA enabled)
- Ultralytics YOLOv8           : >= 8.3.0
- Architecture                 : YOLOv8s (yolov8s.pt)
- Input Resolution             : 640 x 640
- Random Seed                  : 42 (Python random, NumPy, PyTorch, CUDA, YOLO deterministic=True)

--------------------------------------------------------------------------------
4. REQUIRED LIBRARIES
--------------------------------------------------------------------------------
Install dependencies via:
    pip install -r requirements.txt

Core packages:
  ultralytics>=8.3.0, torch>=2.1.0, torchvision>=0.16.0, opencv-python>=4.8.0,
  numpy>=1.24.0, pandas>=2.0.0, matplotlib>=3.7.0, Pillow>=10.0.0, PyYAML>=6.0

--------------------------------------------------------------------------------
5. INSTRUCTIONS TO REPRODUCE RESULTS
--------------------------------------------------------------------------------
Option A: End-to-End Jupyter Notebook (Recommended on GPU / Kaggle)
  1. Open CV_Assignment_02_F2023376318.ipynb.
  2. Attach the Kaggle VisDrone dataset (banuprasadb/visdrone-dataset) and enable GPU.
  3. Run all cells sequentially. All metrics, plots, detection comparisons, and
     weights/best.pt are reproduced deterministically with seed=42.

Option B: Modular CLI Scripts
  1. Prepare dataset:
     python src/prepare_dataset.py --raw-dir datasets/VisDrone_raw --out-dir datasets/VisDrone
  2. Evaluate Baseline (COCO-pretrained yolov8s.pt):
     python src/evaluate_baseline.py --images-dir datasets/VisDrone/images/test --labels-dir datasets/VisDrone/labels/test
  3. Fine-tune YOLOv8s:
     python src/train_finetune.py --data configs/VisDrone.yaml --epochs 40 --batch 16 --imgsz 640 --optimizer SGD --lr0 0.01 --seed 42
  4. Evaluate Fine-tuned Model (weights/best.pt):
     python src/evaluate_finetuned.py --weights weights/best.pt --images-dir datasets/VisDrone/images/test --labels-dir datasets/VisDrone/labels/test
  5. Regenerate Plots:
     python src/generate_visuals.py
  6. Run Real-Time Detection Demo (with live FPS overlay):
     python demo/realtime_demo.py --weights weights/best.pt --source 0
     (or pass a video file: --source path/to/video.mp4 --save demo/demo_output.mp4)

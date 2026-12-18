"""Task 1: Evaluate COCO-pretrained YOLOv8s baseline on VisDrone2019-DET test set."""

import argparse
from pathlib import Path

import torch
from eval_utils import COCO_TO_VISDRONE, evaluate_model_on_test


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate baseline YOLOv8s on VisDrone test set")
    parser.add_argument("--weights", type=str, default="yolov8s.pt")
    parser.add_argument("--images-dir", type=Path, default=Path("datasets/VisDrone/images/test"))
    parser.add_argument("--labels-dir", type=Path, default=Path("datasets/VisDrone/labels/test"))
    parser.add_argument("--out-json", type=Path, default=Path("results/metrics/baseline_metrics.json"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    res = evaluate_model_on_test(
        weights_path=args.weights,
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        model_name="Baseline YOLOv8s (COCO Pretrained)",
        class_map=COCO_TO_VISDRONE,
        imgsz=args.imgsz,
        device=args.device,
        output_json=args.out_json,
    )
    print(res)


if __name__ == "__main__":
    main()

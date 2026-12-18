"""Task 2: Fine-tune YOLOv8s on VisDrone2019-DET."""

import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8s on VisDrone2019-DET")
    parser.add_argument("--data", type=Path, default=Path("configs/VisDrone.yaml"))
    parser.add_argument("--weights", type=str, default="yolov8s.pt")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--optimizer", type=str, default="SGD")
    parser.add_argument("--lr0", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--project", type=Path, default=Path("runs"))
    parser.add_argument("--name", type=str, default="visdrone_finetune")
    parser.add_argument("--out-weights", type=Path, default=Path("weights/best.pt"))
    args = parser.parse_args()

    model = YOLO(args.weights)
    model.train(
        data=str(args.data),
        epochs=args.epochs,
        batch=args.batch,
        imgsz=args.imgsz,
        optimizer=args.optimizer,
        lr0=args.lr0,
        seed=args.seed,
        deterministic=True,
        device=args.device,
        project=str(args.project),
        name=args.name,
        exist_ok=True,
        plots=True,
    )

    best_src = args.project / args.name / "weights" / "best.pt"
    args.out_weights.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_src, args.out_weights)
    print(f"Saved best weights to {args.out_weights}")


if __name__ == "__main__":
    main()

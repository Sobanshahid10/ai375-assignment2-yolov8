"""Task 3: Evaluate fine-tuned YOLOv8s on VisDrone2019-DET test set and export comparison CSVs."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from eval_utils import CLASS_NAMES, evaluate_model_on_test


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned YOLOv8s on VisDrone test set")
    parser.add_argument("--weights", type=Path, default=Path("weights/best.pt"))
    parser.add_argument("--images-dir", type=Path, default=Path("datasets/VisDrone/images/test"))
    parser.add_argument("--labels-dir", type=Path, default=Path("datasets/VisDrone/labels/test"))
    parser.add_argument("--baseline-json", type=Path, default=Path("results/metrics/baseline_metrics.json"))
    parser.add_argument("--out-json", type=Path, default=Path("results/metrics/finetuned_metrics.json"))
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    ft_res = evaluate_model_on_test(
        weights_path=str(args.weights),
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        model_name="Fine-Tuned YOLOv8s (VisDrone)",
        class_map=None,
        imgsz=args.imgsz,
        device=args.device,
        output_json=args.out_json,
    )

    if args.baseline_json.exists():
        base_res = json.loads(args.baseline_json.read_text())
        rows = []
        for res in [base_res, ft_res]:
            rows.append({
                "Model": res["model"],
                "Precision": res["precision"],
                "Recall": res["recall"],
                "mAP@0.5": res["mAP50"],
                "mAP@0.5:0.95": res["mAP50_95"],
                "Inference Time (ms)": res["inference_time_ms"],
                "FPS": res["fps"],
                "Detections (conf>=0.25)": res["detections_conf_ge_025"],
                "Mean Confidence (conf>=0.25)": res["mean_conf_ge_025"],
            })
        comp_df = pd.DataFrame(rows)
        comp_df.to_csv(args.out_json.parent / "comparison_table.csv", index=False)
        print(comp_df.to_string(index=False))

        pc_rows = []
        for cls_name in CLASS_NAMES:
            b_c = base_res["per_class"].get(cls_name, {})
            f_c = ft_res["per_class"].get(cls_name, {})
            pc_rows.append({
                "Class": cls_name,
                "Baseline P": round(b_c.get("precision", 0.0), 4),
                "Fine-Tuned P": round(f_c.get("precision", 0.0), 4),
                "Baseline R": round(b_c.get("recall", 0.0), 4),
                "Fine-Tuned R": round(f_c.get("recall", 0.0), 4),
                "Baseline mAP@0.5": round(b_c.get("mAP50", 0.0), 4),
                "Fine-Tuned mAP@0.5": round(f_c.get("mAP50", 0.0), 4),
                "Baseline mAP@0.5:0.95": round(b_c.get("mAP50_95", 0.0), 4),
                "Fine-Tuned mAP@0.5:0.95": round(f_c.get("mAP50_95", 0.0), 4),
            })
        pd.DataFrame(pc_rows).to_csv(args.out_json.parent / "per_class_metrics.csv", index=False)


if __name__ == "__main__":
    main()

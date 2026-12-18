"""Shared evaluation utilities for VisDrone2019-DET YOLOv8 experiments."""

import json
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from ultralytics.utils.metrics import ap_per_class, box_iou

CLASS_NAMES = [
    "pedestrian",
    "people",
    "bicycle",
    "car",
    "van",
    "truck",
    "tricycle",
    "awning-tricycle",
    "bus",
    "motor",
]

# Overlapping COCO -> VisDrone class mapping for fair baseline evaluation
COCO_TO_VISDRONE = {
    0: 0,  # person -> pedestrian
    1: 2,  # bicycle -> bicycle
    2: 3,  # car -> car
    3: 9,  # motorcycle -> motor
    5: 8,  # bus -> bus
    7: 5,  # truck -> truck
}


def load_gt_boxes(label_path: Path, img_w: int, img_h: int) -> np.ndarray:
    """Load YOLO ground-truth boxes as (N, 5): [cls, x1, y1, x2, y2]."""
    if not label_path.exists():
        return np.zeros((0, 5), dtype=np.float32)
    rows = []
    with open(label_path, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) != 5:
                continue
            cls_id = int(parts[0])
            xc, yc, w, h = map(float, parts[1:])
            rows.append([
                cls_id,
                (xc - w / 2.0) * img_w,
                (yc - h / 2.0) * img_h,
                (xc + w / 2.0) * img_w,
                (yc + h / 2.0) * img_h,
            ])
    return np.array(rows, dtype=np.float32) if rows else np.zeros((0, 5), dtype=np.float32)


def evaluate_model_on_test(
    weights_path: str,
    images_dir: Path,
    labels_dir: Path,
    model_name: str,
    class_map: Optional[Dict[int, int]] = None,
    imgsz: int = 640,
    conf_thres: float = 0.001,
    iou_thres: float = 0.6,
    device: str = "0",
    output_json: Optional[Path] = None,
) -> dict:
    """Evaluate a YOLOv8 model on VisDrone test images and optionally save JSON metrics."""
    model = YOLO(weights_path)
    img_paths = sorted(images_dir.glob("*.jpg"))
    iou_v = torch.linspace(0.5, 0.95, 10)
    n_iou = iou_v.numel()

    for p in img_paths[:10]:
        _ = model.predict(source=str(p), imgsz=imgsz, conf=conf_thres, iou=iou_thres, device=device, verbose=False)
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    stats = []
    conf_scores_025 = []
    total_time_s = 0.0

    for img_path in img_paths:
        with Image.open(img_path) as im:
            w_img, h_img = im.size
        gt = load_gt_boxes(labels_dir / f"{img_path.stem}.txt", w_img, h_img)

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        res = model.predict(
            source=str(img_path),
            imgsz=imgsz,
            conf=conf_thres,
            iou=iou_thres,
            device=device,
            verbose=False,
        )[0]
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        total_time_s += time.perf_counter() - t0

        boxes_xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        clss = res.boxes.cls.cpu().numpy().astype(int)

        if class_map is not None:
            keep = np.array([c in class_map for c in clss], dtype=bool)
            boxes_xyxy = boxes_xyxy[keep]
            confs = confs[keep]
            clss = np.array([class_map[c] for c in clss[keep]], dtype=int)

        conf_scores_025.extend(confs[confs >= 0.25].tolist())

        tcls = gt[:, 0].astype(int) if len(gt) else np.zeros((0,), dtype=int)
        correct = np.zeros((len(boxes_xyxy), n_iou), dtype=bool)

        if len(boxes_xyxy) > 0 and len(gt) > 0:
            ious = box_iou(torch.from_numpy(gt[:, 1:5]).float(), torch.from_numpy(boxes_xyxy).float())
            for i, iou_thresh in enumerate(iou_v):
                matches = torch.nonzero(ious >= iou_thresh, as_tuple=False)
                if matches.shape[0] > 0:
                    same_cls = torch.from_numpy(tcls[matches[:, 0]] == clss[matches[:, 1]])
                    matches = matches[same_cls]
                if matches.shape[0] > 0:
                    order = np.argsort(-ious[matches[:, 0], matches[:, 1]].numpy())
                    m_np = matches.numpy()[order]
                    _, u_pred = np.unique(m_np[:, 1], return_index=True)
                    m_np = m_np[u_pred]
                    _, u_gt = np.unique(m_np[:, 0], return_index=True)
                    m_np = m_np[u_gt]
                    correct[m_np[:, 1], i] = True

        stats.append((
            torch.from_numpy(correct),
            torch.from_numpy(confs).float(),
            torch.from_numpy(clss).float(),
            torch.from_numpy(tcls).float(),
        ))

    tp, conf, pred_cls, target_cls = [torch.cat(x, 0).numpy() for x in zip(*stats)]
    _, _, p, r, _, ap, unique_classes = ap_per_class(
        tp, conf, pred_cls, target_cls, plot=False, names=dict(enumerate(CLASS_NAMES))
    )

    per_class = {}
    for idx, cls_id in enumerate(unique_classes.astype(int)):
        per_class[CLASS_NAMES[cls_id]] = {
            "precision": float(p[idx]),
            "recall": float(r[idx]),
            "mAP50": float(ap[idx, 0]),
            "mAP50_95": float(ap[idx].mean()),
        }

    summary = {
        "model": model_name,
        "num_test_images": len(img_paths),
        "imgsz": imgsz,
        "precision": round(float(np.mean([per_class[c]["precision"] if c in per_class else 0.0 for c in CLASS_NAMES])), 4),
        "recall": round(float(np.mean([per_class[c]["recall"] if c in per_class else 0.0 for c in CLASS_NAMES])), 4),
        "mAP50": round(float(np.mean([per_class[c]["mAP50"] if c in per_class else 0.0 for c in CLASS_NAMES])), 4),
        "mAP50_95": round(float(np.mean([per_class[c]["mAP50_95"] if c in per_class else 0.0 for c in CLASS_NAMES])), 4),
        "inference_time_ms": round((total_time_s / len(img_paths)) * 1000.0, 2),
        "fps": round(len(img_paths) / total_time_s, 2),
        "detections_conf_ge_025": len(conf_scores_025),
        "mean_conf_ge_025": round(float(np.mean(conf_scores_025)) if conf_scores_025 else 0.0, 4),
        "per_class": per_class,
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(summary, indent=2))
    return summary

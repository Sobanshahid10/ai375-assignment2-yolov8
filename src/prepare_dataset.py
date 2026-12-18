"""Convert raw VisDrone2019-DET splits into YOLO format and generate VisDrone.yaml."""

import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image

VISDRONE_CLASSES = {
    1: "pedestrian",
    2: "people",
    3: "bicycle",
    4: "car",
    5: "van",
    6: "truck",
    7: "tricycle",
    8: "awning-tricycle",
    9: "bus",
    10: "motor",
}
CLASS_NAMES = [VISDRONE_CLASSES[i] for i in range(1, 11)]


def find_visdrone_splits(raw_root: Path) -> dict:
    """Locate VisDrone2019-DET train, val, and test-dev folders under raw_root."""
    train_dirs = list(raw_root.rglob("VisDrone2019-DET-train"))
    val_dirs = list(raw_root.rglob("VisDrone2019-DET-val"))
    test_dirs = list(raw_root.rglob("VisDrone2019-DET-test-dev")) or list(raw_root.rglob("VisDrone2019-DET-test"))
    if not (train_dirs and val_dirs and test_dirs):
        raise FileNotFoundError(f"Could not locate all VisDrone2019-DET splits under {raw_root}")
    return {"train": train_dirs[0], "val": val_dirs[0], "test": test_dirs[0]}


def convert_split(raw_dir: Path, out_dir: Path, split: str, copy_images: bool = False) -> dict:
    """Convert one VisDrone split to YOLO format, excluding ignored-regions (class 0)."""
    src_imgs = raw_dir / "images"
    src_anns = raw_dir / "annotations"
    dst_imgs = out_dir / "images" / split
    dst_lbls = out_dir / "labels" / split
    dst_imgs.mkdir(parents=True, exist_ok=True)
    dst_lbls.mkdir(parents=True, exist_ok=True)

    img_files = sorted(src_imgs.glob("*.jpg"))
    kept_boxes = 0
    ignored_boxes = 0
    small_boxes = 0

    for img_path in img_files:
        dst_img = dst_imgs / img_path.name
        if not dst_img.exists():
            if copy_images:
                shutil.copy2(img_path, dst_img)
            else:
                try:
                    os.symlink(img_path.resolve(), dst_img)
                except OSError:
                    shutil.copy2(img_path, dst_img)

        with Image.open(img_path) as im:
            w_img, h_img = im.size

        ann_path = src_anns / f"{img_path.stem}.txt"
        yolo_lines = []
        if ann_path.exists():
            with open(ann_path, "r") as f:
                for line in f:
                    parts = line.strip().split(",")
                    if len(parts) < 6:
                        continue
                    x, y, w, h = map(float, parts[:4])
                    cls_id = int(parts[5])
                    if cls_id not in VISDRONE_CLASSES:
                        ignored_boxes += 1
                        continue
                    if w <= 0 or h <= 0:
                        continue
                    if w * h < 32 * 32:
                        small_boxes += 1

                    xc = float(np.clip((x + w / 2.0) / w_img, 0.0, 1.0))
                    yc = float(np.clip((y + h / 2.0) / h_img, 0.0, 1.0))
                    wn = float(np.clip(w / w_img, 0.0, 1.0))
                    hn = float(np.clip(h / h_img, 0.0, 1.0))
                    yolo_lines.append(f"{cls_id - 1} {xc:.6f} {yc:.6f} {wn:.6f} {hn:.6f}")
                    kept_boxes += 1

        (dst_lbls / f"{img_path.stem}.txt").write_text("\n".join(yolo_lines))

    return {
        "split": split,
        "images": len(img_files),
        "annotations": kept_boxes,
        "ignored_regions": ignored_boxes,
        "small_objects_lt_32px": small_boxes,
        "small_object_pct": round(100.0 * small_boxes / max(kept_boxes, 1), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare VisDrone2019-DET in YOLO format")
    parser.add_argument("--raw-dir", type=Path, default=Path("datasets/VisDrone_raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("datasets/VisDrone"))
    parser.add_argument("--yaml-out", type=Path, default=Path("configs/VisDrone.yaml"))
    parser.add_argument("--copy-images", action="store_true")
    args = parser.parse_args()

    splits = find_visdrone_splits(args.raw_dir)
    stats = [convert_split(splits[s], args.out_dir, s, copy_images=args.copy_images) for s in ["train", "val", "test"]]
    df = pd.DataFrame(stats)
    print(df.to_string(index=False))

    args.yaml_out.parent.mkdir(parents=True, exist_ok=True)
    cfg = {
        "path": str(args.out_dir.resolve()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": len(CLASS_NAMES),
        "names": {i: name for i, name in enumerate(CLASS_NAMES)},
    }
    args.yaml_out.write_text(yaml.safe_dump(cfg, sort_keys=False))
    print(f"Wrote {args.yaml_out}")


if __name__ == "__main__":
    main()

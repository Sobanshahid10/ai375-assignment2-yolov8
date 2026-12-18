"""Real-time YOLOv8 VisDrone object detection demo with live FPS overlay.

Usage:
    # Live webcam feed (default camera 0):
    python demo/realtime_demo.py --weights weights/best.pt --source 0

    # Video file or RTSP stream, optionally saving output:
    python demo/realtime_demo.py --weights weights/best.pt --source input_video.mp4 --save demo/demo_output.mp4
"""

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO


CLASS_COLORS = [
    (255, 99, 71),
    (60, 179, 113),
    (30, 144, 255),
    (255, 165, 0),
    (186, 85, 211),
    (0, 206, 209),
    (255, 215, 0),
    (220, 20, 60),
    (50, 205, 50),
    (100, 149, 237),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Real-time VisDrone YOLOv8 Detection Demo")
    parser.add_argument("--weights", type=str, default="weights/best.pt", help="Path to trained weights")
    parser.add_argument("--source", type=str, default="0", help="Camera index (e.g. 0) or video path/URL")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--save", type=str, default="", help="Optional output video path (.mp4)")
    parser.add_argument("--no-display", action="store_true", help="Disable GUI window (headless mode)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = YOLO(args.weights)

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video source: {args.source}")

    writer = None
    if args.save:
        out_path = Path(args.save)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(out_path), fourcc, fps_in, (w, h))

    smoothed_fps = 0.0
    print("Press 'q' to quit the real-time demo.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t0 = time.perf_counter()
            res = model.predict(
                source=frame,
                imgsz=args.imgsz,
                conf=args.conf,
                iou=args.iou,
                verbose=False,
            )[0]
            dt = max(time.perf_counter() - t0, 1e-6)
            inst_fps = 1.0 / dt
            smoothed_fps = inst_fps if smoothed_fps == 0.0 else 0.9 * smoothed_fps + 0.1 * inst_fps

            boxes = res.boxes.xyxy.cpu().numpy()
            confs = res.boxes.conf.cpu().numpy()
            clss = res.boxes.cls.cpu().numpy().astype(int)

            for (x1, y1, x2, y2), score, cls_id in zip(boxes, confs, clss):
                color = CLASS_COLORS[cls_id % len(CLASS_COLORS)]
                name = model.names.get(cls_id, str(cls_id))
                label = f"{name} {score:.2f}"
                cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                cv2.putText(
                    frame,
                    label,
                    (int(x1), max(int(y1) - 6, 14)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    2,
                    cv2.LINE_AA,
                )

            hud = f"FPS: {smoothed_fps:.1f} | Objects: {len(boxes)}"
            cv2.rectangle(frame, (10, 10), (310, 44), (0, 0, 0), -1)
            cv2.putText(frame, hud, (18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)

            if writer is not None:
                writer.write(frame)

            if not args.no_display:
                cv2.imshow("YOLOv8s VisDrone Real-Time Detection", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

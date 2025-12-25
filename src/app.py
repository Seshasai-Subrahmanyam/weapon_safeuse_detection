import argparse
import os
import sys
import time
from collections import deque
from typing import Optional

import cv2

from detectors.pose_mediapipe import PoseEstimator
from detectors.gun_yolo import GunDetector
from fusion.threat_classifier import ThreatClassifier, ThreatResult
from utils.drawing import draw_gun_boxes, draw_pose_landmarks, draw_threat_status


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Weapon safe-use detection (pose + gun)")
    parser.add_argument("--source", type=str, required=True, help="0 for webcam or path to video file")
    parser.add_argument("--yolo-weights", type=str, default=None, help="Path to YOLOv12 weights trained for gun detection")
    parser.add_argument("--conf", type=float, default=0.15, help="YOLO confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="YOLO NMS IoU threshold")
    parser.add_argument("--device", type=str, default=None, help="CUDA device like '0', or 'cpu'")
    parser.add_argument("--display", action="store_true", help="Display annotated frames")
    parser.add_argument("--save", type=str, default=None, help="Path to save annotated video")
    parser.add_argument("--smoothing", type=int, default=3, help="Temporal smoothing window size (frames)")
    parser.add_argument("--classes", type=str, default=None, help="Comma-separated class names or ids to keep; omit for all detections")
    return parser.parse_args()


def open_source(source_arg: str) -> cv2.VideoCapture:
    try:
        cam_idx = int(source_arg)
        cap = cv2.VideoCapture(cam_idx)
    except ValueError:
        # Check if file exists for video files
        if source_arg != "0" and not os.path.exists(source_arg):
            print(f"[ERROR] Video file does not exist: {source_arg}")
            sys.exit(1)
        cap = cv2.VideoCapture(source_arg)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {source_arg}")
        sys.exit(1)
    return cap


def build_writer(cap: cv2.VideoCapture, save_path: Optional[str]) -> Optional[cv2.VideoWriter]:
    if not save_path:
        return None
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(save_path, fourcc, fps, (width, height))
    if not writer.isOpened():
        print(f"[ERROR] Cannot open writer: {save_path}")
        sys.exit(1)
    return writer


def main() -> None:
    args = parse_args()

    cap = open_source(args.source)
    writer = build_writer(cap, args.save)

    # Prepare display window early and robustly
    display_ok = bool(args.display)
    if display_ok:
        try:
            cv2.namedWindow("Weapon Safe-use Detection", cv2.WINDOW_NORMAL)
            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
            if width > 0 and height > 0:
                cv2.resizeWindow("Weapon Safe-use Detection", width, height)
        except Exception as e:
            print(f"[WARN] OpenCV GUI not available: {e}. Running headless.")
            display_ok = False

    pose_estimator = PoseEstimator()
    gun_detector = GunDetector(weights_path=args.yolo_weights, conf=args.conf, iou=args.iou, device=args.device, classes_arg=args.classes)
    classifier = ThreatClassifier()

    smoothing_window = deque(maxlen=max(args.smoothing, 1))
    frame_count = 0

    print("[INFO] Starting video processing...")
    while True:
        ok, frame = cap.read()
        if not ok:
            print("[INFO] Video processing completed.")
            break
        frame_count += 1

        pose_result = pose_estimator.detect(frame)
        gun_boxes = gun_detector.detect(frame)

        # Debug output
        if frame_count == 1:
            print(f"[INFO] Pose landmarks detected: {len(pose_result.get('landmarks_px', [])) if pose_result.get('landmarks_px') else 0}")
            print(f"[INFO] Gun detections: {len(gun_boxes)}")

        threat_results = classifier.evaluate(frame.shape, pose_result, gun_boxes)
        any_threat = any(r.is_threat for r in threat_results)
        smoothing_window.append(1 if any_threat else 0)
        smoothed = sum(smoothing_window) >= max(1, len(smoothing_window) // 2 + 1)

        annotated = frame.copy()
        draw_pose_landmarks(annotated, pose_result)
        draw_gun_boxes(annotated, gun_boxes)
        draw_threat_status(annotated, threat_results, smoothed)

        if display_ok:
            try:
                cv2.imshow("Weapon Safe-use Detection", annotated)
                # Add a small delay for window to initialize
                if frame_count == 1:
                    time.sleep(0.5)
                key = cv2.waitKey(1)
                if key & 0xFF == ord('q'):
                    break
            except Exception as e:
                print(f"[WARN] imshow failed: {e}. Disabling display.")
                display_ok = False

        if writer is not None:
            writer.write(annotated)

    cap.release()
    if writer is not None:
        writer.release()
    if display_ok:
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass


if __name__ == "__main__":
    main()



# Weapon Safe-use Detection (Pose + Gun)

This project detects whether a person is pointing a gun towards a target direction opposite to them, using a combination of MediaPipe (pose/hand landmarks) and YOLOv12 for gun detection.

## Features
- MediaPipe pose + hand landmarks to estimate arm orientation
- YOLOv12 (Ultralytics) model for gun detection
- Fusion logic to classify when a gun is being aimed outward (threat state)
- Works with webcam or video files

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
python src/app.py --source 0  # webcam
python src/app.py --source /path/to/video.mp4
```

## How it works
- YOLO detects guns and returns bounding boxes.
- MediaPipe provides key landmarks (shoulder, elbow, wrist, index ) to compute forearm direction.
- We test whether the forearm vector points away from the torso line and roughly aligns towards the gun's forward direction.
- If a gun is detected in the hand region and arm orientation exceeds thresholds, we mark as "gun aiming outward".

## Notes
- You may need to download a YOLOv12 gun-detection model. Provide `--yolo-weights` to load a custom model.
- Thresholds can be tuned via CLI flags.



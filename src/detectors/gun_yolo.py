from typing import Any, Dict, List, Optional, Tuple, Union

import os
import warnings
import numpy as np
from ultralytics import YOLO


class GunDetector:
    def __init__(
        self,
        weights_path: Optional[str],
        conf: float = 0.15,
        iou: float = 0.25,
        device: Optional[str] = None,
        classes_arg: Optional[str] = "gun",
    ) -> None:
        if not weights_path:
            warnings.warn("No YOLO weights provided. Pass --yolo-weights with a gun-trained model.")
        self.model = self._load_model_with_fallback(weights_path)
        self.conf = conf
        self.iou = iou
        self.device = device
        self.classes_filter = self._parse_classes_arg(classes_arg)

    def _load_model_with_fallback(self, weights_path: Optional[str]) -> YOLO:
        candidates: List[str] = []
        if weights_path:
            candidates.append(weights_path)
        # Try common YOLO models in order of preference
        candidates.extend(["yolov8n.pt", "yolov5s.pt"])  # Use well-known models that download automatically
        last_err: Optional[Exception] = None
        for w in candidates:
            try:
                # If it's a local path and doesn't exist, skip to next
                if os.path.splitext(w)[1] and os.path.exists(w) is False and os.path.dirname(w):
                    print(f"[WARN] Weights file not found: {w}, trying next...")
                    continue
                print(f"[INFO] Loading YOLO model: {w}")
                return YOLO(w)
            except Exception as e:  # noqa: BLE001
                last_err = e
                print(f"[WARN] Failed to load {w}: {e}")
                continue
        raise RuntimeError(f"Failed to load any YOLO model from candidates: {candidates}. Last error: {last_err}")

    def _parse_classes_arg(self, classes_arg: Optional[str]) -> Optional[Union[List[int], List[str]]]:
        if classes_arg is None:
            return None
        items = [s.strip() for s in classes_arg.split(",") if s.strip()]
        if not items:
            return None
        try:
            return [int(x) for x in items]
        except ValueError:
            return items  # class names

    def _should_keep(self, cls_id: int, label: str) -> bool:
        if self.classes_filter is None:
            return True
        if isinstance(self.classes_filter[0], int):
            return cls_id in self.classes_filter  # type: ignore[index]
        return label in self.classes_filter  # type: ignore[return-value]

    def detect(self, frame_bgr) -> List[Dict[str, Any]]:
        results = self.model(
            source=frame_bgr,
            imgsz=640,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            verbose=False,
        )
        detections: List[Dict[str, Any]] = []
        res = results[0]
        names = res.names
        boxes = res.boxes
        if boxes is None:
            return detections
        xyxy = boxes.xyxy.cpu().numpy() if hasattr(boxes.xyxy, "cpu") else boxes.xyxy
        confs = boxes.conf.cpu().numpy() if hasattr(boxes.conf, "cpu") else boxes.conf
        clss = boxes.cls.cpu().numpy().astype(int) if hasattr(boxes.cls, "cpu") else boxes.cls.astype(int)
        for i, (x1, y1, x2, y2) in enumerate(xyxy):
            cls_id = int(clss[i])
            score = float(confs[i])
            label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
            if not self._should_keep(cls_id, label):
                continue
            detections.append(
                {
                    "bbox": (float(x1), float(y1), float(x2), float(y2)),
                    "conf": score,
                    "cls": cls_id,
                    "label": label,
                }
            )
        return detections



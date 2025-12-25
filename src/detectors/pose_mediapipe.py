from typing import Any, Dict, List, Optional, Tuple

import cv2
import mediapipe as mp


# Fixed indices to avoid importing enums at runtime in hot loops
LEFT_SHOULDER = 11
RIGHT_SHOULDER = 12
LEFT_ELBOW = 13
RIGHT_ELBOW = 14
LEFT_WRIST = 15
RIGHT_WRIST = 16
LEFT_HIP = 23
RIGHT_HIP = 24


class PoseEstimator:
    def __init__(self, model_complexity: int = 1, detection_confidence: float = 0.5, tracking_confidence: float = 0.5) -> None:
        self.pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=model_complexity,
            enable_segmentation=False,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

    def _landmarks_to_pixels(self, image_shape: Tuple[int, int, int], landmarks: List[Any]) -> List[Tuple[int, int, float]]:
        h, w = image_shape[:2]
        out: List[Tuple[int, int, float]] = []
        for lm in landmarks:
            x_px = int(lm.x * w)
            y_px = int(lm.y * h)
            out.append((x_px, y_px, lm.visibility))
        return out

    def detect(self, frame_bgr) -> Dict:
        image_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        result = self.pose.process(image_rgb)

        if not result.pose_landmarks:
            return {
                "landmarks_px": None,
                "visibility_threshold": 0.5,
                "index_map": {
                    "LEFT_SHOULDER": LEFT_SHOULDER,
                    "RIGHT_SHOULDER": RIGHT_SHOULDER,
                    "LEFT_ELBOW": LEFT_ELBOW,
                    "RIGHT_ELBOW": RIGHT_ELBOW,
                    "LEFT_WRIST": LEFT_WRIST,
                    "RIGHT_WRIST": RIGHT_WRIST,
                    "LEFT_HIP": LEFT_HIP,
                    "RIGHT_HIP": RIGHT_HIP,
                },
            }

        lm_px = self._landmarks_to_pixels(frame_bgr.shape, result.pose_landmarks.landmark)

        return {
            "landmarks_px": lm_px,
            "visibility_threshold": 0.5,
            "index_map": {
                "LEFT_SHOULDER": LEFT_SHOULDER,
                "RIGHT_SHOULDER": RIGHT_SHOULDER,
                "LEFT_ELBOW": LEFT_ELBOW,
                "RIGHT_ELBOW": RIGHT_ELBOW,
                "LEFT_WRIST": LEFT_WRIST,
                "RIGHT_WRIST": RIGHT_WRIST,
                "LEFT_HIP": LEFT_HIP,
                "RIGHT_HIP": RIGHT_HIP,
            },
        }



from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import math


@dataclass
class ThreatResult:
    is_threat: bool
    arm_side: Optional[str]
    reason: str
    gun_bbox: Optional[Tuple[float, float, float, float]]


def _vector(a: Tuple[int, int], b: Tuple[int, int]) -> Tuple[float, float]:
    return (b[0] - a[0], b[1] - a[1])


def _norm(v: Tuple[float, float]) -> float:
    return math.hypot(v[0], v[1])


def _angle_deg(v1: Tuple[float, float], v2: Tuple[float, float]) -> float:
    n1 = _norm(v1)
    n2 = _norm(v2)
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    dot = v1[0] * v2[0] + v1[1] * v2[1]
    val = max(-1.0, min(1.0, dot / (n1 * n2)))
    return math.degrees(math.acos(val))


class ThreatClassifier:
    def __init__(self, arm_extension_thresh_deg: float = 30.0, wrist_to_gun_dist_px: int = 60, torso_alignment_thresh_deg: float = 60.0, aim_alignment_thresh_deg: float = 30.0) -> None:
        self.arm_extension_thresh_deg = arm_extension_thresh_deg
        self.wrist_to_gun_dist_px = wrist_to_gun_dist_px
        self.torso_alignment_thresh_deg = torso_alignment_thresh_deg  # How much torso can deviate from target direction
        self.aim_alignment_thresh_deg = aim_alignment_thresh_deg

    def _get_point(self, landmarks_px, idx: int, vis_thresh: float) -> Optional[Tuple[int, int]]:
        if landmarks_px is None:
            return None
        x, y, vis = landmarks_px[idx]
        if vis < vis_thresh:
            return None
        return (x, y)

    def _arm_orientation(self, lm, idx_map, side: str, vis_thresh: float) -> Optional[Dict[str, Any]]:
        if side == "left":
            shoulder_idx, elbow_idx, wrist_idx = idx_map["LEFT_SHOULDER"], idx_map["LEFT_ELBOW"], idx_map["LEFT_WRIST"]
        else:
            shoulder_idx, elbow_idx, wrist_idx = idx_map["RIGHT_SHOULDER"], idx_map["RIGHT_ELBOW"], idx_map["RIGHT_WRIST"]

        shoulder = self._get_point(lm, shoulder_idx, vis_thresh)
        elbow = self._get_point(lm, elbow_idx, vis_thresh)
        wrist = self._get_point(lm, wrist_idx, vis_thresh)
        if not (shoulder and elbow and wrist):
            return None

        upper = _vector(shoulder, elbow)
        fore = _vector(elbow, wrist)
        elbow_angle = _angle_deg(upper, fore)
        return {
            "shoulder": shoulder,
            "elbow": elbow,
            "wrist": wrist,
            "fore": fore,
            "elbow_angle": elbow_angle,
        }

    def _closest_gun_to_point(self, guns: List[Dict[str, Any]], point: Tuple[int, int]) -> Optional[Dict[str, Any]]:
        best = None
        best_d2 = 1e18
        px, py = point
        for g in guns:
            x1, y1, x2, y2 = g["bbox"]
            gx = (x1 + x2) * 0.5
            gy = (y1 + y2) * 0.5
            d2 = (gx - px) ** 2 + (gy - py) ** 2
            if d2 < best_d2:
                best_d2 = d2
                best = g
        return best

    def evaluate(self, image_shape: Tuple[int, int, int], pose_result: Dict[str, Any], guns: List[Dict[str, Any]]) -> List[ThreatResult]:
        results: List[ThreatResult] = []
        lm = pose_result.get("landmarks_px")
        vis_thresh = pose_result.get("visibility_threshold", 0.5)
        idx_map = pose_result.get("index_map", {})
        if lm is None or not idx_map:
            return [ThreatResult(False, None, "no_pose", None)]

        # Compute torso orientation (vector from left to right shoulder)
        ls = self._get_point(lm, idx_map.get("LEFT_SHOULDER"), vis_thresh) if idx_map.get("LEFT_SHOULDER") is not None else None
        rs = self._get_point(lm, idx_map.get("RIGHT_SHOULDER"), vis_thresh) if idx_map.get("RIGHT_SHOULDER") is not None else None
        torso_vec: Optional[Tuple[float, float]] = None
        if ls and rs:
            torso_vec = _vector(ls, rs)  # Direction from left to right shoulder (toward right)

        # Target direction: assume target is to the right (positive x-axis)
        target_dir = (1.0, 0.0)

        for side in ("left", "right"):
            orient = self._arm_orientation(lm, idx_map, side, vis_thresh)
            if orient is None:
                results.append(ThreatResult(False, side, "arm_not_visible", None))
                continue

            elbow_angle = orient["elbow_angle"]
            wrist = orient["wrist"]
            fore = orient["fore"]

            if elbow_angle > (180 - self.arm_extension_thresh_deg):
                results.append(ThreatResult(False, side, "arm_folded", None))
                continue

            gun = self._closest_gun_to_point(guns, wrist) if guns else None
            if gun is None:
                results.append(ThreatResult(False, side, "no_gun", None))
                continue

            x1, y1, x2, y2 = gun["bbox"]
            gx = (x1 + x2) * 0.5
            gy = (y1 + y2) * 0.5
            wrist_to_gun = math.hypot(gx - wrist[0], gy - wrist[1])
            if wrist_to_gun > self.wrist_to_gun_dist_px:
                results.append(ThreatResult(False, side, "gun_not_in_hand", gun["bbox"]))
                continue

            # Threat logic: Person in shooting position but deviated from target
            aim_vec = fore

            # Check torso alignment with target (should be back to target, i.e., opposite direction)
            torso_aligned_with_target = False
            if torso_vec is not None:
                ang_torso = _angle_deg(torso_vec, target_dir)
                # Torso should be aligned opposite to target (back to target) within threshold
                torso_aligned_with_target = min(ang_torso, 180 - ang_torso) <= self.torso_alignment_thresh_deg

            # Check aim alignment with target direction
            ang_aim = _angle_deg(aim_vec, target_dir)
            aim_aligned_with_target = min(ang_aim, 180 - ang_aim) <= self.aim_alignment_thresh_deg

            # Threat if torso is back to target AND aim is toward target (shooting position toward target)
            is_threat = torso_aligned_with_target and aim_aligned_with_target

            reason = "threat" if is_threat else "not_threat"
            if not torso_aligned_with_target:
                reason = "torso_deviated"
            elif not aim_aligned_with_target:
                reason = "aim_deviated"

            results.append(ThreatResult(is_threat, side, reason, gun["bbox"]))

        return results



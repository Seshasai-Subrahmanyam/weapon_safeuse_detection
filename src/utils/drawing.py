from typing import Any, Dict, List, Tuple

import cv2


def draw_pose_landmarks(image, pose_result: Dict[str, Any]) -> None:
    lm = pose_result.get("landmarks_px")
    if lm is None:
        return
    vis_th = pose_result.get("visibility_threshold", 0.5)

    connections: List[Tuple[int, int]] = [
        (11, 12),  # shoulders
        (23, 24),  # hips
        (11, 23), (12, 24),
        (11, 13), (13, 15),
        (12, 14), (14, 16),
        (23, 25), (25, 27),
        (24, 26), (26, 28),
        (27, 29), (29, 31),
        (28, 30), (30, 32),
    ]

    for a, b in connections:
        if a < len(lm) and b < len(lm):
            x1, y1, v1 = lm[a]
            x2, y2, v2 = lm[b]
            if v1 >= vis_th and v2 >= vis_th:
                cv2.line(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)

    for x, y, vis in lm:
        if vis >= vis_th:
            cv2.circle(image, (int(x), int(y)), 3, (0, 255, 0), -1)


def draw_gun_boxes(image, gun_boxes: List[Dict[str, Any]]) -> None:
    for det in gun_boxes:
        x1, y1, x2, y2 = det["bbox"]
        cv2.rectangle(image, (int(x1), int(y1)), (int(x2), int(y2)), (0, 165, 255), 2)
        label = f"{det['label']} {det['conf']:.2f}"
        cv2.putText(image, label, (int(x1), int(y1) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1, cv2.LINE_AA)


def draw_threat_status(image, results, smoothed: bool) -> None:
    h, w = image.shape[:2]

    # Overall status based on smoothed result
    if smoothed:
        status = "THREAT"
        color = (0, 0, 255)  # Red
    else:
        status = "SAFE"
        color = (0, 200, 0)  # Green

    cv2.putText(image, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2, cv2.LINE_AA)

    # Detailed per-arm status
    y = 60
    for r in results:
        desc = f"{r.arm_side or 'na'}: {r.reason}"

        # Color based on reason
        if r.reason == "threat":
            text_color = (0, 0, 255)  # Red
        elif r.reason in ["torso_deviated", "aim_deviated"]:
            text_color = (0, 255, 255)  # Yellow
        else:
            text_color = (0, 200, 0)  # Green

        cv2.putText(image, desc, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, text_color, 1, cv2.LINE_AA)
        y += 22



"""Pose estimation on tracked player crops."""

from dataclasses import dataclass
import numpy as np
import mediapipe as mp


@dataclass
class PoseRecord:
    frame_id: int
    track_id: int
    keypoints: list[float]
    confidence: float


class PoseProcessor:
    """Runs MediaPipe BlazePose on cropped player regions."""

    def __init__(self, min_confidence: float = 0.5):
        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=True,
            model_complexity=1,
            min_detection_confidence=min_confidence,
        )

    def process_crop(
        self,
        frame_rgb: np.ndarray,
        frame_id: int,
        track_id: int,
        bbox: tuple[int, int, int, int],
    ) -> PoseRecord | None:
        """Extract pose from a player bounding box region.

        Args:
            frame_rgb: Full frame in RGB.
            frame_id: Current frame number.
            track_id: Player track ID.
            bbox: (x1, y1, x2, y2) bounding box.

        Returns:
            PoseRecord with keypoints mapped to full-frame coords, or None.
        """
        x1, y1, x2, y2 = bbox
        h, w = frame_rgb.shape[:2]
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        crop = frame_rgb[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        result = self.pose.process(crop)
        if not result.pose_landmarks:
            return None

        crop_h, crop_w = crop.shape[:2]
        keypoints = []
        total_vis = 0.0

        for lm in result.pose_landmarks.landmark:
            abs_x = lm.x * crop_w + x1
            abs_y = lm.y * crop_h + y1
            keypoints.extend([round(abs_x, 1), round(abs_y, 1), round(lm.visibility, 3)])
            total_vis += lm.visibility

        avg_vis = total_vis / 33

        return PoseRecord(
            frame_id=frame_id,
            track_id=track_id,
            keypoints=keypoints,
            confidence=round(avg_vis, 3),
        )

    def close(self):
        self.pose.close()

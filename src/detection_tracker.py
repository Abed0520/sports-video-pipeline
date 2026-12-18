"""Football detection + tracking using custom YOLO model with built-in BoT-SORT."""

from dataclasses import dataclass
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from sklearn.cluster import KMeans


MODEL_PATH = str(Path(__file__).resolve().parent.parent / "models" / "best.pt")
TRACKER_CFG = str(Path(__file__).resolve().parent.parent / "tracker_config.yaml")

CLASS_GOALKEEPER = 1
CLASS_PLAYER = 2

EDGE_MARGIN = 30


@dataclass
class TrackRecord:
    frame_id: int
    track_id: int
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float
    role: str = "player"
    team: int = 0


def _get_jersey_color(frame: np.ndarray, x1: int, y1: int, x2: int, y2: int) -> np.ndarray:
    """Extract dominant jersey color from the upper body."""
    h, w = frame.shape[:2]
    bx1, bx2 = max(0, x1), min(w, x2)
    top = max(0, y1 + int((y2 - y1) * 0.15))
    bot = min(h, y1 + int((y2 - y1) * 0.55))
    if bx2 <= bx1 or bot <= top:
        return np.array([0, 0, 0], dtype=np.float64)
    crop = frame[top:bot, bx1:bx2]
    pixels = crop.reshape(-1, 3).astype(np.float64)
    if len(pixels) < 10:
        return np.array([0, 0, 0], dtype=np.float64)
    km = KMeans(n_clusters=2, init="k-means++", n_init=1, max_iter=10)
    km.fit(pixels)
    corners = np.array([crop[0, 0], crop[0, -1], crop[-1, 0], crop[-1, -1]])
    bg_label = np.bincount(km.predict(corners.astype(np.float64))).argmax()
    return km.cluster_centers_[1 - bg_label]


class TeamAssigner:
    """Assigns players to teams based on jersey color."""

    def __init__(self):
        self.kmeans: KMeans | None = None
        self._cache: dict[int, int] = {}

    def fit(self, frame: np.ndarray, bboxes: list[np.ndarray]):
        colors = []
        for bb in bboxes:
            c = _get_jersey_color(frame, int(bb[0]), int(bb[1]), int(bb[2]), int(bb[3]))
            colors.append(c)
        if len(colors) < 2:
            return
        self.kmeans = KMeans(n_clusters=2, init="k-means++", n_init=10)
        self.kmeans.fit(np.array(colors))

    def assign(self, frame: np.ndarray, bbox: np.ndarray, track_id: int) -> int:
        if track_id in self._cache:
            return self._cache[track_id]
        if self.kmeans is None:
            return 0
        color = _get_jersey_color(frame, int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
        team = int(self.kmeans.predict(color.reshape(1, -1))[0]) + 1
        self._cache[track_id] = team
        return team


class DetectionTracker:
    """Custom football YOLO + built-in BoT-SORT tracker."""

    def __init__(self, weights: str = "", conf: float = 0.35, device: str = "", **_kwargs):
        model_path = weights if weights and weights != "yolov8m.pt" else MODEL_PATH
        self.model = YOLO(model_path)
        self.conf = conf
        self.device = device
        self.team_assigner = TeamAssigner()
        self._fitted = False
        self._id_map: dict[int, int] = {}
        self._next_id = 1

    def _remap_id(self, raw_id: int) -> int:
        """Map internal tracker IDs to clean sequential numbers."""
        if raw_id not in self._id_map:
            self._id_map[raw_id] = self._next_id
            self._next_id += 1
        return self._id_map[raw_id]

    def _is_on_pitch(self, x1: int, y1: int, x2: int, y2: int, frame_h: int, frame_w: int) -> bool:
        """Reject detections that touch the frame edges (off-court bystanders)."""
        if x1 < EDGE_MARGIN or x2 > frame_w - EDGE_MARGIN:
            return False
        if y2 > frame_h - EDGE_MARGIN or y1 < EDGE_MARGIN:
            return False
        return True

    def process_frame(self, frame: np.ndarray, frame_id: int) -> list[TrackRecord]:
        frame_h, frame_w = frame.shape[:2]

        tracked = self.model.track(
            frame, conf=self.conf, device=self.device,
            classes=[CLASS_GOALKEEPER, CLASS_PLAYER],
            persist=True, tracker=TRACKER_CFG, verbose=False,
        )

        records = []
        boxes = tracked[0].boxes
        if boxes is None or len(boxes) == 0 or boxes.id is None:
            return records

        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        ids = boxes.id.cpu().numpy().astype(int)

        valid = []
        for i in range(len(ids)):
            bb = xyxy[i].astype(int)
            if self._is_on_pitch(bb[0], bb[1], bb[2], bb[3], frame_h, frame_w):
                valid.append(i)

        valid_bboxes = [xyxy[i] for i in valid]
        if not self._fitted and len(valid_bboxes) >= 4:
            self.team_assigner.fit(frame, valid_bboxes)
            self._fitted = True

        for i in valid:
            tid = self._remap_id(int(ids[i]))
            bb = xyxy[i].astype(int)
            team = self.team_assigner.assign(frame, xyxy[i], tid)
            records.append(TrackRecord(
                frame_id=frame_id, track_id=tid,
                x1=bb[0], y1=bb[1], x2=bb[2], y2=bb[3],
                confidence=round(float(confs[i]), 3),
                team=team,
            ))

        return records

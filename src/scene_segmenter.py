"""Scene detection using PySceneDetect."""

from dataclasses import dataclass
from scenedetect import detect, ContentDetector, AdaptiveDetector
import cv2


@dataclass
class Scene:
    scene_id: int
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    duration: float


def detect_scenes(
    video_path: str,
    method: str = "content",
    threshold: float = 27.0,
    min_scene_len: int = 30,
) -> list[Scene]:
    """Detect scene boundaries in a video.

    Args:
        video_path: Path to the video file.
        method: Detection method ("content" or "adaptive").
        threshold: Sensitivity threshold.
        min_scene_len: Minimum frames per scene.

    Returns:
        List of Scene objects.
    """
    if method == "adaptive":
        detector = AdaptiveDetector(
            adaptive_threshold=threshold / 10,
            min_scene_len=min_scene_len,
        )
    else:
        detector = ContentDetector(
            threshold=threshold,
            min_scene_len=min_scene_len,
        )

    scene_list = detect(video_path, detector)

    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    scenes = []
    for i, (start, end) in enumerate(scene_list):
        sf = start.get_frames()
        ef = end.get_frames()
        st = sf / fps
        et = ef / fps
        scenes.append(Scene(
            scene_id=i,
            start_frame=sf,
            end_frame=ef,
            start_time=round(st, 3),
            end_time=round(et, 3),
            duration=round(et - st, 3),
        ))

    return scenes

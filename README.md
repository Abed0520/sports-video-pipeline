# Sports Video Pipeline

End-to-end pipeline for detecting, tracking, and analyzing football players in broadcast video. Runs scene segmentation, player detection with tracking, pose estimation, and serves the results through a query API.

## Why

Match analysis requires structured data: where every player is on every frame, which team they belong to, what pose they hold. Broadcast footage is unstructured video. This pipeline turns raw match footage into queryable, frame-level player data stored in an efficient columnar format, with a REST API on top.

## Features

- **Player detection**: custom YOLOv8 model trained on football data (player and goalkeeper classes) with edge-margin filtering to exclude off-pitch bystanders
- **Persistent tracking**: BoT-SORT with appearance re-identification (ReID), optical flow camera compensation, and a 300-frame lost-track buffer
- **Team assignment**: KMeans clustering on jersey color, fitted once on the first frame with enough players, cached per track ID
- **Sequential IDs**: internal tracker IDs remapped to clean 1, 2, 3... numbers
- **Scene segmentation**: PySceneDetect content-based scene boundary detection
- **Pose estimation**: MediaPipe BlazePose extracts 33 keypoints per tracked player crop, mapped back to full-frame coordinates
- **Query API**: FastAPI server with endpoints for summary, scenes, tracks, poses, and per-player timelines
- **Parquet storage**: all pipeline output stored in columnar format for fast filtering
- **Live preview**: real-time visualization with team-colored bounding boxes during processing

## How it works

1. **Scene segmentation.** PySceneDetect analyzes the video for content-based scene cuts and stores boundaries with start/end frames and timestamps.

2. **Detection + tracking.** Each frame passes through a custom YOLOv8 model. Detections near the frame edges are discarded. The remaining detections feed into ultralytics' BoT-SORT tracker, which uses Kalman prediction, IoU matching, and visual appearance (ReID) to maintain stable IDs across frames. A `tracker_config.yaml` controls buffer size, matching thresholds, and camera motion compensation.

3. **Team assignment.** On the first frame with 4+ valid detections, KMeans extracts dominant jersey colors from each player's upper body. A second KMeans with 2 clusters separates the two teams. Each new track ID is classified once and cached.

4. **Pose estimation.** For each tracked player, the bounding box crop is passed to MediaPipe BlazePose. The 33 keypoints are mapped back to full-frame coordinates and stored with the track ID.

5. **Query API.** FastAPI serves the Parquet files with filtering by player ID, frame range, and scene. Endpoints return JSON for integration with downstream tools.

## Tech stack

| Layer | Tools |
|---|---|
| Detection | YOLOv8 (custom football model) |
| Tracking | BoT-SORT with ReID (via Ultralytics) |
| Team assignment | scikit-learn KMeans |
| Scene segmentation | PySceneDetect |
| Pose estimation | MediaPipe BlazePose |
| API | FastAPI, Uvicorn |
| Storage | Parquet (PyArrow / Pandas) |
| Video I/O | OpenCV |

## How to run

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Place a YOLO model trained on football data at `models/best.pt`, or use the default YOLOv8m.

3. Process a video:
```bash
python main.py process --source match.mp4 --output output/ --show
```

4. Run specific stages only:
```bash
python main.py process --source match.mp4 --output output/ --stages scene,detect,track
```

5. Batch process a directory:
```bash
python main.py batch --source-dir videos/ --output output/
```

6. Start the query API:
```bash
python main.py serve --data output/ --port 8000
```

API endpoints:
- `GET /api/summary` pipeline run summary
- `GET /api/scenes` scene boundaries
- `GET /api/tracks?player_id=1&start_frame=0&end_frame=500` track records
- `GET /api/poses?player_id=1` pose keypoints
- `GET /api/player/1/timeline` single player movement timeline

## CLI flags

| Flag | Default | Purpose |
|---|---|---|
| `--source` | required | Input video path |
| `--output` | `output/` | Output directory |
| `--stages` | all | Comma-separated: scene, detect, track, pose |
| `--weights` | `yolov8m.pt` | YOLO model path (auto-detects `models/best.pt`) |
| `--conf` | 0.35 | Detection confidence threshold |
| `--device` | auto | Inference device (`cuda:0`, `cpu`) |
| `--show` | off | Live preview window |

## Tracker tuning (`tracker_config.yaml`)

| Parameter | Default | Purpose |
|---|---|---|
| `track_buffer` | 300 | Frames to keep lost tracks alive |
| `match_thresh` | 0.9 | Association strictness (higher = fewer ID swaps) |
| `new_track_thresh` | 0.6 | Confidence needed to start a new track |
| `with_reid` | true | Enable appearance-based re-identification |
| `gmc_method` | sparseOptFlow | Camera motion compensation method |

## Output format

All results stored as Parquet in the output directory:

- `scenes.parquet` scene_id, start/end frame and time, duration
- `tracks.parquet` frame_id, track_id, bounding box, confidence, role, team
- `poses.parquet` frame_id, track_id, 33 keypoints (x, y, visibility)
- `pipeline_meta.json` timing and counts for the run

## Project structure

```
sports-video-pipeline/
  main.py                  # CLI with process/batch/serve/demo commands
  tracker_config.yaml      # BoT-SORT parameters
  requirements.txt
  models/
    best.pt                # Football YOLO model (not in repo)
  src/
    detection_tracker.py   # YOLO detection + BoT-SORT tracking + team assignment
    scene_segmenter.py     # PySceneDetect scene boundary detection
    pose_processor.py      # MediaPipe BlazePose keypoint extraction
    storage.py             # Parquet read/write for all pipeline data
    query_api.py           # FastAPI query endpoints
```

# Sports Video Pipeline

End-to-end pipeline for detecting, tracking, and analyzing football players in broadcast video. Uses a custom-trained YOLOv5 model with BoT-SORT tracking, jersey-color team assignment, pose estimation, and scene segmentation.

## Features

- **Player detection**: Custom YOLO model trained on football footage (player, goalkeeper, ball classes)
- **Multi-object tracking**: BoT-SORT with appearance re-identification, optical flow camera compensation, and 300-frame lost-track buffer
- **Team assignment**: KMeans clustering on jersey color to split players into two teams
- **Sequential IDs**: Clean player numbering starting from 1, no random ID jumps
- **Edge filtering**: Automatically excludes off-pitch bystanders detected near frame borders
- **Live preview**: Real-time visualization with color-coded team bounding boxes (press Q to close)
- **Scene segmentation**: PySceneDetect for automatic scene boundary detection
- **Pose estimation**: MediaPipe BlazePose keypoint extraction per tracked player
- **Query API**: FastAPI server to query tracks, scenes, poses, and player timelines
- **Parquet storage**: All pipeline output stored in efficient columnar format

## Setup

```bash
pip install -r requirements.txt
```

### Model download

Download the custom football detection model and place it in `models/`:

```bash
mkdir models
pip install gdown
gdown "1DC2kCygbBWUKheQ_9cFziCsYVSRw6axK" -O models/best.pt
```

## Usage

### Process a video with live preview

```bash
python main.py process --source video.mp4 --output output/ --show --conf 0.2
```

### Process without preview

```bash
python main.py process --source video.mp4 --output output/ --conf 0.2
```

### Run specific stages only

```bash
python main.py process --source video.mp4 --output output/ --stages scene,detect,track
```

### Batch process a directory

```bash
python main.py batch --source-dir videos/ --output output/
```

### Start the query API

```bash
python main.py serve --data output/ --port 8000
```

API endpoints:
- `GET /api/summary` Pipeline run summary
- `GET /api/scenes` Scene boundaries
- `GET /api/tracks?player_id=1&start_frame=0&end_frame=500` Track records with filtering
- `GET /api/poses?player_id=1` Pose keypoints
- `GET /api/player/1/timeline` Single player movement timeline

## Configuration

### Tracker tuning (`tracker_config.yaml`)

| Parameter | Default | Purpose |
|---|---|---|
| `track_buffer` | 300 | Frames to keep lost tracks alive (~10s at 30fps) |
| `match_thresh` | 0.9 | Association strictness (higher = fewer ID swaps during overlap) |
| `new_track_thresh` | 0.6 | Confidence needed to start a new track |
| `proximity_thresh` | 0.7 | IoU gate before appearance matching kicks in |
| `with_reid` | true | Enable appearance-based re-identification |
| `gmc_method` | sparseOptFlow | Camera motion compensation method |

### CLI flags

| Flag | Default | Purpose |
|---|---|---|
| `--conf` | 0.35 | Detection confidence threshold (use 0.2 for more detections) |
| `--show` | off | Enable live preview window |
| `--device` | auto | Force cpu/cuda device |
| `--stages` | all | Comma-separated: scene, detect, track, pose |

## Project structure

```
sports-video-pipeline/
  main.py                  # CLI entrypoint with process/batch/serve/demo commands
  tracker_config.yaml      # BoT-SORT tracker parameters
  requirements.txt
  models/
    best.pt                # Custom YOLOv5 football detection model (not in repo)
  src/
    detection_tracker.py   # YOLO detection + BoT-SORT tracking + team assignment
    scene_segmenter.py     # PySceneDetect scene boundary detection
    pose_processor.py      # MediaPipe BlazePose keypoint extraction
    storage.py             # Parquet read/write for all pipeline data
    query_api.py           # FastAPI query endpoints
```

## Pipeline stages

1. **Scene segmentation**: Detects scene cuts in the video using content-based analysis
2. **Detection + tracking**: Runs the custom YOLO model per frame, feeds detections into BoT-SORT for persistent tracking across frames
3. **Team assignment**: On the first frame with enough players, clusters jersey colors into two teams using KMeans. Each new player is assigned to the nearest team.
4. **Pose estimation**: Runs MediaPipe BlazePose on each tracked player crop, maps keypoints back to full-frame coordinates

## Output format

All results are stored as Parquet files in the output directory:

- `scenes.parquet`: scene_id, start/end frame and time, duration
- `tracks.parquet`: frame_id, track_id, bounding box, confidence, role, team
- `poses.parquet`: frame_id, track_id, 33 keypoints (x, y, visibility), confidence
- `pipeline_meta.json`: timing and counts for the run

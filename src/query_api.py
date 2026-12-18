"""FastAPI query layer for pipeline results."""

from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
import pandas as pd

from . import storage

app = FastAPI(title="Sports Video Pipeline API", version="1.0.0")
_data_dir: str = ""


def create_app(data_dir: str) -> FastAPI:
    global _data_dir
    _data_dir = data_dir
    return app


@app.get("/api/scenes")
def get_scenes():
    df = storage.load_scenes(_data_dir)
    return df.to_dict(orient="records")


@app.get("/api/tracks")
def get_tracks(
    player_id: int | None = Query(None, description="Filter by track/player ID"),
    start_frame: int | None = Query(None),
    end_frame: int | None = Query(None),
    min_confidence: float = Query(0.0),
    limit: int = Query(1000, le=10000),
):
    df = storage.load_tracks(_data_dir)

    if player_id is not None:
        df = df[df["track_id"] == player_id]
    if start_frame is not None:
        df = df[df["frame_id"] >= start_frame]
    if end_frame is not None:
        df = df[df["frame_id"] <= end_frame]
    if min_confidence > 0:
        df = df[df["confidence"] >= min_confidence]

    return df.head(limit).to_dict(orient="records")


@app.get("/api/poses")
def get_poses(
    player_id: int | None = Query(None),
    min_confidence: float = Query(0.0),
    start_frame: int | None = Query(None),
    end_frame: int | None = Query(None),
    limit: int = Query(500, le=5000),
):
    df = storage.load_poses(_data_dir)
    if df.empty:
        return []

    if player_id is not None:
        df = df[df["track_id"] == player_id]
    if start_frame is not None:
        df = df[df["frame_id"] >= start_frame]
    if end_frame is not None:
        df = df[df["frame_id"] <= end_frame]
    if min_confidence > 0:
        df = df[df["confidence"] >= min_confidence]

    return df.head(limit).to_dict(orient="records")


@app.get("/api/summary")
def get_summary():
    scenes = storage.load_scenes(_data_dir)
    tracks = storage.load_tracks(_data_dir)
    poses = storage.load_poses(_data_dir)

    summary = {
        "total_scenes": len(scenes),
        "total_track_records": len(tracks),
        "unique_players": int(tracks["track_id"].nunique()) if not tracks.empty else 0,
        "total_frames_with_tracks": int(tracks["frame_id"].nunique()) if not tracks.empty else 0,
        "total_pose_records": len(poses),
        "avg_confidence": round(float(tracks["confidence"].mean()), 3) if not tracks.empty else 0,
    }

    if not scenes.empty:
        summary["total_duration"] = round(float(scenes["end_time"].max() - scenes["start_time"].min()), 2)

    return summary


@app.get("/api/player/{player_id}/timeline")
def player_timeline(player_id: int):
    tracks = storage.load_tracks(_data_dir)
    player = tracks[tracks["track_id"] == player_id]

    if player.empty:
        return JSONResponse(status_code=404, content={"error": f"Player {player_id} not found"})

    timeline = {
        "player_id": player_id,
        "first_frame": int(player["frame_id"].min()),
        "last_frame": int(player["frame_id"].max()),
        "total_frames": len(player),
        "avg_confidence": round(float(player["confidence"].mean()), 3),
        "positions": player[["frame_id", "x1", "y1", "x2", "y2"]].to_dict(orient="records"),
    }
    return timeline

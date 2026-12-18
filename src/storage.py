"""Parquet storage for pipeline results."""

from dataclasses import asdict
from pathlib import Path
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


SCENE_SCHEMA = pa.schema([
    ("scene_id", pa.int32()),
    ("start_frame", pa.int32()),
    ("end_frame", pa.int32()),
    ("start_time", pa.float64()),
    ("end_time", pa.float64()),
    ("duration", pa.float64()),
])

TRACK_SCHEMA = pa.schema([
    ("frame_id", pa.int32()),
    ("track_id", pa.int32()),
    ("x1", pa.int32()),
    ("y1", pa.int32()),
    ("x2", pa.int32()),
    ("y2", pa.int32()),
    ("confidence", pa.float32()),
    ("role", pa.string()),
    ("team", pa.int32()),
])


def save_scenes(scenes, output_dir: str):
    rows = [asdict(s) for s in scenes]
    table = pa.Table.from_pylist(rows, schema=SCENE_SCHEMA)
    pq.write_table(table, Path(output_dir) / "scenes.parquet")


def save_tracks(records: list, output_dir: str):
    rows = [asdict(r) for r in records]
    table = pa.Table.from_pylist(rows, schema=TRACK_SCHEMA)
    pq.write_table(table, Path(output_dir) / "tracks.parquet")


def save_poses(records: list, output_dir: str):
    rows = [asdict(r) for r in records]
    df = pd.DataFrame(rows)
    df.to_parquet(Path(output_dir) / "poses.parquet", index=False)


def load_scenes(data_dir: str) -> pd.DataFrame:
    return pd.read_parquet(Path(data_dir) / "scenes.parquet")


def load_tracks(data_dir: str) -> pd.DataFrame:
    return pd.read_parquet(Path(data_dir) / "tracks.parquet")


def load_poses(data_dir: str) -> pd.DataFrame:
    path = Path(data_dir) / "poses.parquet"
    if path.exists():
        return pd.read_parquet(path)
    return pd.DataFrame()

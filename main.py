"""Sports Video Data Pipeline — CLI entrypoint."""

import argparse
import json
import math
import random
import time
from pathlib import Path

import cv2
import numpy as np

from src.scene_segmenter import detect_scenes
from src.detection_tracker import DetectionTracker
from src.pose_processor import PoseProcessor
from src.storage import save_scenes, save_tracks, save_poses


VALID_STAGES = {"scene", "detect", "track", "pose"}

TEAM_COLORS = {
    1: (46, 204, 113),   # green for team 1
    2: (52, 152, 219),   # blue for team 2
}
UNKNOWN_COLOR = (200, 200, 200)


def draw_live_detections(frame, records, frame_id, total, fps_val=0.0):
    """Draw bounding boxes and info overlay on a frame for live preview."""
    vis = frame.copy()
    for r in records:
        team = getattr(r, "team", 0)
        color = TEAM_COLORS.get(team, UNKNOWN_COLOR)
        label = f"#{r.track_id}"

        cv2.rectangle(vis, (r.x1, r.y1), (r.x2, r.y2), color, 2)

        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(vis, (r.x1, r.y1 - th - 10), (r.x1 + tw + 8, r.y1), (0, 0, 0), -1)
        cv2.putText(vis, label, (r.x1 + 4, r.y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

    info = f"Frame {frame_id}/{total}  |  Players: {len(records)}  |  {fps_val:.1f} fps"
    cv2.rectangle(vis, (5, 5), (420, 40), (0, 0, 0), -1)
    cv2.putText(vis, info, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(vis, "Q = close preview", (10, 60),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (180, 180, 180), 1, cv2.LINE_AA)
    return vis


def cmd_process(args):
    """Process a single video through the pipeline."""
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    show_live = getattr(args, "show", False)
    stages = set(args.stages.split(",")) if args.stages else VALID_STAGES
    meta = {"source": args.source, "stages": list(stages), "timings": {}}

    if "scene" in stages:
        t0 = time.time()
        print("Stage: scene segmentation...")
        scenes = detect_scenes(args.source, threshold=args.scene_threshold)
        save_scenes(scenes, str(out))
        meta["timings"]["scene"] = round(time.time() - t0, 2)
        meta["scenes"] = len(scenes)
        print(f"  Found {len(scenes)} scenes")

    if "detect" in stages or "track" in stages:
        t0 = time.time()
        print("Stage: detection + tracking...")
        if show_live:
            print("  Live preview ON (press Q to close the window, processing continues)")
        roi = None
        if getattr(args, "roi", None):
            roi = tuple(float(x) for x in args.roi.split(","))

        tracker = DetectionTracker(
            weights=args.weights,
            conf=args.conf,
            device=args.device,
            min_height=getattr(args, "min_height", 50),
            min_area=getattr(args, "min_area", 2000),
            max_aspect=getattr(args, "max_aspect", 0.8),
            roi=roi,
        )

        cap = cv2.VideoCapture(args.source)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        all_track_records = []
        frame_id = 0
        preview_open = show_live
        fps_timer = time.time()
        fps_val = 0.0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_id += 1
            records = tracker.process_frame(frame, frame_id)
            all_track_records.extend(records)

            if frame_id % 10 == 0:
                now = time.time()
                fps_val = 10.0 / max(now - fps_timer, 1e-6)
                fps_timer = now

            if preview_open:
                vis = draw_live_detections(frame, records, frame_id, total, fps_val)
                cv2.imshow("Sports Video Pipeline - Live Detection", vis)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q") or key == ord("Q"):
                    preview_open = False
                    cv2.destroyAllWindows()

            if frame_id % 200 == 0:
                print(f"  Frame {frame_id}/{total}")

        cap.release()
        if preview_open:
            cv2.destroyAllWindows()
        save_tracks(all_track_records, str(out))
        meta["timings"]["detect_track"] = round(time.time() - t0, 2)
        meta["total_frames"] = frame_id
        meta["track_records"] = len(all_track_records)
        print(f"  Tracked {len(all_track_records)} player detections across {frame_id} frames")

    if "pose" in stages:
        t0 = time.time()
        print("Stage: pose estimation...")
        pose_proc = PoseProcessor(min_confidence=args.pose_conf)

        cap = cv2.VideoCapture(args.source)
        from src.storage import load_tracks
        import pandas as pd
        tracks_df = load_tracks(str(out))

        all_pose_records = []
        frame_id = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            frame_id += 1
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            frame_tracks = tracks_df[tracks_df["frame_id"] == frame_id]
            for _, row in frame_tracks.iterrows():
                pose = pose_proc.process_crop(
                    rgb, frame_id, int(row["track_id"]),
                    (int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"])),
                )
                if pose:
                    all_pose_records.append(pose)

            if frame_id % 200 == 0:
                print(f"  Frame {frame_id}")

        cap.release()
        pose_proc.close()
        save_poses(all_pose_records, str(out))
        meta["timings"]["pose"] = round(time.time() - t0, 2)
        meta["pose_records"] = len(all_pose_records)
        print(f"  Extracted {len(all_pose_records)} pose records")

    with open(out / "pipeline_meta.json", "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\nPipeline complete. Output in {out}")


def cmd_batch(args):
    """Batch process a directory of videos."""
    source_dir = Path(args.source_dir)
    out_base = Path(args.output)
    videos = sorted(source_dir.glob("*.mp4")) + sorted(source_dir.glob("*.avi"))

    print(f"Found {len(videos)} videos in {source_dir}")
    for i, vid in enumerate(videos):
        print(f"\n[{i + 1}/{len(videos)}] Processing {vid.name}")
        vid_out = out_base / vid.stem
        args_copy = argparse.Namespace(**vars(args))
        args_copy.source = str(vid)
        args_copy.output = str(vid_out)
        cmd_process(args_copy)


def generate_demo_video(output_path: str, width: int = 960, height: int = 540, fps: int = 30, duration: int = 10):
    """Generate a synthetic sports field video with moving player-like figures."""
    total_frames = fps * duration
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

    num_players = 8
    rng = random.Random(42)

    players = []
    team_colors = [(46, 204, 113), (231, 76, 60)]
    for i in range(num_players):
        players.append({
            "x": rng.randint(100, width - 100),
            "y": rng.randint(100, height - 100),
            "vx": rng.uniform(-3, 3),
            "vy": rng.uniform(-2, 2),
            "color": team_colors[i % 2],
            "id": i,
        })

    ball_x, ball_y = width // 2, height // 2
    ball_vx, ball_vy = 4.0, 2.5

    for frame_idx in range(total_frames):
        field = np.zeros((height, width, 3), dtype=np.uint8)
        field[:] = (34, 120, 50)

        for lx in range(0, width, 80):
            cv2.line(field, (lx, 0), (lx, height), (40, 130, 55), 1)
        for ly in range(0, height, 80):
            cv2.line(field, (0, ly), (width, ly), (40, 130, 55), 1)

        cv2.line(field, (width // 2, 0), (width // 2, height), (255, 255, 255), 2)
        cv2.circle(field, (width // 2, height // 2), 60, (255, 255, 255), 2)
        cv2.rectangle(field, (0, height // 4), (80, 3 * height // 4), (255, 255, 255), 2)
        cv2.rectangle(field, (width - 80, height // 4), (width, 3 * height // 4), (255, 255, 255), 2)

        if frame_idx == total_frames // 3 or frame_idx == 2 * total_frames // 3:
            field[:] = (20, 20, 20)
            cv2.putText(field, "SCENE CHANGE", (width // 2 - 120, height // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255, 255, 255), 2)
            writer.write(field)
            continue

        for p in players:
            p["vx"] += rng.uniform(-0.5, 0.5)
            p["vy"] += rng.uniform(-0.5, 0.5)
            p["vx"] = max(-5, min(5, p["vx"]))
            p["vy"] = max(-4, min(4, p["vy"]))
            p["x"] += p["vx"]
            p["y"] += p["vy"]
            p["x"] = max(30, min(width - 30, p["x"]))
            p["y"] = max(30, min(height - 30, p["y"]))

            px, py = int(p["x"]), int(p["y"])
            color = p["color"]

            cv2.ellipse(field, (px, py - 30), (12, 12), 0, 0, 360, (200, 180, 160), -1)
            cv2.rectangle(field, (px - 15, py - 18), (px + 15, py + 25), color, -1)
            leg_phase = math.sin(frame_idx * 0.3 + p["id"]) * 8
            cv2.line(field, (px - 5, py + 25), (px - 5 + int(leg_phase), py + 50), color, 3)
            cv2.line(field, (px + 5, py + 25), (px + 5 - int(leg_phase), py + 50), color, 3)
            arm_phase = math.sin(frame_idx * 0.3 + p["id"] + 1.5) * 10
            cv2.line(field, (px - 15, py - 10), (px - 25 + int(arm_phase), py + 5), color, 2)
            cv2.line(field, (px + 15, py - 10), (px + 25 - int(arm_phase), py + 5), color, 2)

        ball_x += ball_vx
        ball_y += ball_vy
        if ball_x <= 10 or ball_x >= width - 10:
            ball_vx *= -1
        if ball_y <= 10 or ball_y >= height - 10:
            ball_vy *= -1
        cv2.circle(field, (int(ball_x), int(ball_y)), 8, (255, 255, 255), -1)

        cv2.putText(field, f"Frame {frame_idx + 1}/{total_frames}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

        writer.write(field)

    writer.release()
    print(f"Generated demo video: {output_path} ({total_frames} frames, {duration}s)")
    return output_path


def cmd_demo(args):
    """Generate a synthetic video and run the pipeline on it."""
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)

    video_path = str(out / "demo_match.mp4")
    print("=== Step 1: Generating synthetic sports video ===\n")
    generate_demo_video(video_path, duration=args.duration)

    print("\n=== Step 2: Running pipeline (scene + detect + track) ===\n")
    demo_args = argparse.Namespace(
        source=video_path,
        output=str(out),
        stages="scene,detect,track",
        weights=args.weights,
        conf=0.25,
        device=args.device,
        scene_threshold=27.0,
        pose_conf=0.5,
        show=True,
    )
    cmd_process(demo_args)

    print("\n=== Step 3: Starting query API on port 8000 ===")
    print("Open http://localhost:8000/api/summary in your browser\n")

    import uvicorn
    from src.query_api import create_app
    create_app(str(out))
    uvicorn.run("src.query_api:app", host="127.0.0.1", port=8000, reload=False)


def cmd_serve(args):
    """Start the query API server."""
    import uvicorn
    from src.query_api import create_app

    create_app(args.data)
    print(f"Starting API server on port {args.port}, data from {args.data}")
    uvicorn.run("src.query_api:app", host="127.0.0.1", port=args.port, reload=False)


def main():
    parser = argparse.ArgumentParser(description="Sports Video Data Pipeline")
    sub = parser.add_subparsers(dest="command", required=True)

    proc = sub.add_parser("process", help="Process a single video")
    proc.add_argument("--source", required=True, help="Input video path")
    proc.add_argument("--output", default="output/", help="Output directory")
    proc.add_argument("--stages", default=None, help="Comma-separated: scene,detect,track,pose")
    proc.add_argument("--weights", default="yolov8m.pt")
    proc.add_argument("--conf", type=float, default=0.35)
    proc.add_argument("--device", default="")
    proc.add_argument("--scene-threshold", type=float, default=27.0)
    proc.add_argument("--pose-conf", type=float, default=0.5)
    proc.add_argument("--show", action="store_true", help="Show live detection preview window")
    proc.add_argument("--min-height", type=int, default=50, help="Min box height in pixels (filters small/far detections like fans)")
    proc.add_argument("--min-area", type=int, default=2000, help="Min box area in pixels (filters tiny detections)")
    proc.add_argument("--max-aspect", type=float, default=0.8, help="Max width/height ratio (players are taller than wide)")
    proc.add_argument("--roi", default=None, help="Field region of interest as x1,y1,x2,y2 ratios 0.0 to 1.0 (e.g. 0.05,0.3,0.95,0.95)")

    batch = sub.add_parser("batch", help="Batch process a directory")
    batch.add_argument("--source-dir", required=True)
    batch.add_argument("--output", default="output/")
    batch.add_argument("--stages", default=None)
    batch.add_argument("--weights", default="yolov8m.pt")
    batch.add_argument("--conf", type=float, default=0.35)
    batch.add_argument("--device", default="")
    batch.add_argument("--scene-threshold", type=float, default=27.0)
    batch.add_argument("--pose-conf", type=float, default=0.5)

    srv = sub.add_parser("serve", help="Start query API server")
    srv.add_argument("--data", required=True, help="Directory with pipeline output")
    srv.add_argument("--port", type=int, default=8000)

    demo = sub.add_parser("demo", help="Generate synthetic video and run full pipeline demo")
    demo.add_argument("--output", default="demo_output/", help="Output directory")
    demo.add_argument("--duration", type=int, default=10, help="Demo video duration in seconds")
    demo.add_argument("--weights", default="yolov8m.pt")
    demo.add_argument("--device", default="")

    args = parser.parse_args()
    {"process": cmd_process, "batch": cmd_batch, "serve": cmd_serve, "demo": cmd_demo}[args.command](args)


if __name__ == "__main__":
    main()

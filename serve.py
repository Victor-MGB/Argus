#!/usr/bin/env python3
"""Start Argus API server with a wired-up detection pipeline.

Usage:
    python serve.py                          # default: webcam 0
    python serve.py --source test_traffic.mp4
    python serve.py --source test_traffic.mp4 --target-fps 5
    python serve.py --source test_traffic.mp4 --watchlist-dir watchlist/ --log-file logs/detections.jsonl
"""
import argparse
import sys
import uvicorn

from argus.api import create_app
from argus.detection_pipeline import DetectionPipeline
from argus.frame_acquisition import FrameAcquisition


def main():
    parser = argparse.ArgumentParser(description="Argus dashboard server")
    parser.add_argument("--source", default="0", help="webcam index, RTSP URL, or video file")
    parser.add_argument("--target-fps", type=float, default=None)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--max-object-fps", type=float, default=None)
    parser.add_argument("--watchlist-dir", default=None)
    parser.add_argument("--log-file", default=None)
    parser.add_argument("--perf-log", default=None)
    parser.add_argument("--match-threshold", type=float, default=0.4)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    src = int(args.source) if args.source.isdigit() else args.source

    # face embedding / watchlist
    face_embedder = None
    watchlist_obj = None
    if args.watchlist_dir:
        from argus.face_embedding import FaceEmbedder
        from argus.watchlist import Watchlist
        face_embedder = FaceEmbedder()
        watchlist_obj = Watchlist(args.watchlist_dir)

    # logging
    log_obj = None
    if args.log_file:
        from argus.detection_logger import DetectionLogger
        log_obj = DetectionLogger(args.log_file)

    perf_log_obj = None
    if args.perf_log:
        from argus.pipeline_stats import PerfLogger
        perf_log_obj = PerfLogger(args.perf_log)

    # build pipeline
    acq = FrameAcquisition(src, target_fps=args.target_fps)
    acq.start()
    pipeline = DetectionPipeline.standard(
        acq,
        imgsz=args.imgsz,
        conf=args.conf,
        face_embedder=face_embedder,
        watchlist=watchlist_obj,
        detection_logger=log_obj,
        perf_logger=perf_log_obj,
        target_fps=args.target_fps,
    )
    if args.max_object_fps is not None:
        pipeline.max_fps["yolov8n"] = args.max_object_fps

    # wire into FastAPI
    create_app(pipeline=pipeline, detection_log_path=args.log_file)

    print(f"\n  Argus dashboard: http://localhost:{args.port}")
    print(f"  Source: {src}")
    print(f"  Press Ctrl+C to stop\n")

    try:
        uvicorn.run("argus.api:app", host=args.host, port=args.port, log_level="info")
    except KeyboardInterrupt:
        pass
    finally:
        acq.stop()


if __name__ == "__main__":
    main()

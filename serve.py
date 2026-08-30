#!/usr/bin/env python3
"""Start Argus API server with a wired-up detection pipeline.

Usage:
    python serve.py                          # default: webcam 0
    python serve.py --source test_traffic.mp4
    python serve.py --source test_traffic.mp4 --target-fps 5
    python serve.py --source test_traffic.mp4 --watchlist-dir watchlist/ --log-file logs/detections.jsonl
    python serve.py --source test_traffic.mp4 --loiter-zone 160,150,480,430 --cross-line 320,0,320,576
"""
import argparse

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
    parser.add_argument("--no-tracking", action="store_true",
                        help="disable SORT tracking + behaviour analytics")
    parser.add_argument("--loiter-zone", default=None,
                        help="pixel bbox x1,y1,x2,y2 to watch for loitering")
    parser.add_argument("--cross-line", default=None,
                        help="pixel endpoints x1,y1,x2,y2 to count crossings")
    parser.add_argument("--dwell-threshold", type=float, default=5.0,
                        help="seconds inside a zone before loitering fires")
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

    # notifications + alerts
    from argus.notifications import NotificationStore
    notification_store = NotificationStore()
    from argus.alerts import AlertAction, AlertManager, AlertRule, AlertTrigger
    alert_manager = AlertManager(store=notification_store)
    # default rule: unknown faces -> dashboard notification
    alert_manager.add_rule(AlertRule(
        name="unknown_face", action=AlertAction.CONSOLE,
        trigger=AlertTrigger.UNMATCHED, cooldown_s=60,
    ))

    # tracking + behaviour analytics
    from argus.alerts import Zone
    from argus.behaviour import BehaviourAnalytics, CrossingLine
    from argus.tracker import SORTTracker
    tracker = None
    behaviour = None
    if not args.no_tracking:
        acq_probe = FrameAcquisition(src, target_fps=args.target_fps)
        acq_probe.start()
        w, h = acq_probe.resolution()
        behaviour = BehaviourAnalytics(
            notification_store=notification_store,
            dwell_threshold_s=args.dwell_threshold,
        )
        if w and h:
            if args.loiter_zone:
                x1, y1, x2, y2 = [float(v) for v in args.loiter_zone.split(",")]
                behaviour.add_zone(Zone.from_pixels((x1, y1, x2, y2), (w, h), name="lobby"))
            if args.cross_line:
                x1, y1, x2, y2 = [float(v) for v in args.cross_line.split(",")]
                behaviour.add_line(CrossingLine(
                    p1=(x1 / w, y1 / h), p2=(x2 / w, y2 / h), name="door",
                ))
        acq_probe.stop()
        tracker = SORTTracker()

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
        tracker=tracker,
        behaviour=behaviour,
    )
    if args.max_object_fps is not None:
        pipeline.max_fps["yolov8n"] = args.max_object_fps

    # wire into FastAPI
    create_app(
        pipeline=pipeline,
        detection_log_path=args.log_file,
        alert_manager=alert_manager,
        notification_store=notification_store,
    )

    print(f"\n  Argus dashboard: http://localhost:{args.port}")
    print(f"  Source: {src}")
    print(f"  Tracking: {'on' if tracker else 'off'}   Behaviour: {'on' if behaviour else 'off'}")
    if behaviour and (behaviour.dwell_zones or behaviour.lines):
        print(f"  Zones: {[z.name for z in behaviour.dwell_zones] or 'none'}  "
              f"Lines: {[ln.name for ln in behaviour.lines] or 'none'}")
    print(f"  Press Ctrl+C to stop\n")

    try:
        uvicorn.run("argus.api:app", host=args.host, port=args.port, log_level="info")
    except KeyboardInterrupt:
        pass
    finally:
        acq.stop()


if __name__ == "__main__":
    main()
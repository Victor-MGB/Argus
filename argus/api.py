"""Lightweight FastAPI layer wrapping the Argus detection pipeline.

Endpoints
---------
* ``GET  /``          — self-contained monitoring dashboard
* ``GET  /health``    — liveness probe
* ``GET  /stats``     — live pipeline performance summary
* ``GET  /logs``      — tail recent detection events (JSONL)
* ``POST /detect``    — upload an image, return detections as JSON
* ``POST /upload``    — upload a video, process with detection pipeline
* ``POST /verify-face`` — upload an image + label, enroll face in watchlist
* ``GET  /alerts``    — recent alert events
* ``WS   /ws/stream`` — annotated JPEG frames at ~5 FPS

Usage::

    uvicorn argus.api:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import cv2
import numpy as np
from fastapi import Body, FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

from .detection import Frame
from .pipeline_stats import PipelineStats

log = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Application factory
# --------------------------------------------------------------------------- #

app = FastAPI(title="Argus", version="1.0.0")


@app.on_event("startup")
async def _auto_init_pipeline() -> None:
    """Create a default pipeline when launched bare (e.g. ``uvicorn argus.api:app``)."""
    global _pipeline, _stats
    if _pipeline is not None:
        return
    import os
    source = os.environ.get("ARGUS_SOURCE", "0")
    try:
        from .detection_pipeline import DetectionPipeline
        from .frame_acquisition import FrameAcquisition
        src = int(source) if source.isdigit() else source
        acq = FrameAcquisition(src)
        acq.start()
        import time as _time
        for _ in range(10):
            if acq.is_open:
                break
            await asyncio.sleep(0.1)
        if not acq.is_open:
            acq.stop()
            log.info("no video source available (%s) — upload a video or use camera mode", source)
            return
        pipeline = DetectionPipeline.standard(acq, imgsz=320, conf=0.25)
        _enable_analytics(pipeline, with_defaults=True)
        _pipeline = pipeline
        _stats = pipeline.stats
        log.info("auto-initialized pipeline with source %s", source)
    except Exception as exc:
        log.info("could not auto-initialize pipeline: %s — upload a video or use camera mode", exc)

# Mutable shared state
_pipeline: Optional[Any] = None
_stats: Optional[PipelineStats] = None
_detection_log_path: Optional[str] = None
_camera_manager: Optional[Any] = None
_alert_manager: Optional[Any] = None
_notification_store: Optional[Any] = None
_upload_lock = threading.Lock()
_current_upload: Optional[Dict[str, Any]] = None


def create_app(
    *,
    pipeline: Any = None,
    stats: Optional[PipelineStats] = None,
    detection_log_path: Optional[str] = None,
    camera_manager: Any = None,
    alert_manager: Any = None,
    notification_store: Any = None,
) -> FastAPI:
    """Build the app with injected dependencies (useful for testing)."""
    global _pipeline, _stats, _detection_log_path, _camera_manager, _alert_manager, _notification_store
    _pipeline = pipeline
    _stats = stats or (pipeline.stats if pipeline else PipelineStats())
    _detection_log_path = detection_log_path
    _camera_manager = camera_manager
    _alert_manager = alert_manager
    _notification_store = notification_store
    return app


def _detection_to_dict(det: Any) -> Dict[str, Any]:
    d: Dict[str, Any] = {
        "bbox": list(det.bbox),
        "confidence": round(det.confidence, 4),
        "label": det.label,
        "kind": det.kind,
        "source": det.source,
        "category": getattr(det, "category", "object"),
    }
    if getattr(det, "track_id", None) is not None:
        d["track_id"] = det.track_id
    else:
        d["track_id"] = None
    if det.match_label is not None:
        d["match_label"] = det.match_label
    if det.match_similarity is not None:
        d["match_similarity"] = round(det.match_similarity, 4)
    threat_level = getattr(det, "threat_level", "none")
    threat_reason = getattr(det, "threat_reason", "")
    if threat_level and threat_level != "none":
        d["threat_level"] = threat_level
        d["threat_reason"] = threat_reason
    return d


# --------------------------------------------------------------------------- #
# Behaviour analytics + notifications wiring
# --------------------------------------------------------------------------- #

def _enable_analytics(
    pipeline: Any,
    *,
    notification_store: Optional[Any] = None,
    with_defaults: bool = False,
) -> None:
    """Attach SORT tracking + behaviour analytics to an existing pipeline.

    ``with_defaults`` preloads a mid-frame crossing line and a central dwell
    zone so behaviour dashboards work out of the box for uploaded video.
    """
    if notification_store is not None:
        global _notification_store
        _notification_store = notification_store

    if getattr(pipeline, "tracker", None) is None:
        from .tracker import SORTTracker
        pipeline.tracker = SORTTracker()

    if getattr(pipeline, "behaviour", None) is None:
        from .behaviour import BehaviourAnalytics
        pipeline.behaviour = BehaviourAnalytics(
            notification_store=_ensure_notification_store(),
        )

    if with_defaults and not pipeline.behaviour.dwell_zones and not pipeline.behaviour.lines:
        from .behaviour import CrossingLine
        from .alerts import Zone
        # normalised coords — independent of source resolution
        pipeline.behaviour.add_zone(Zone(bbox=(0.25, 0.25, 0.75, 0.75), name="lobby"))
        pipeline.behaviour.add_line(CrossingLine(
            p1=(0.5, 0.05), p2=(0.5, 0.95), name="door",
        ))


def _frame_size() -> Optional[tuple]:
    """Best-effort (width, height) of the live source, if any."""
    if _pipeline is None or _pipeline.acquisition is None:
        return None
    try:
        return _pipeline.acquisition.resolution()
    except Exception:
        return None


def _ensure_notification_store() -> Any:
    global _notification_store
    if _notification_store is None:
        from .notifications import NotificationStore
        _notification_store = NotificationStore()
    return _notification_store


# --------------------------------------------------------------------------- #
# Core endpoints
# --------------------------------------------------------------------------- #

@app.get("/", response_class=HTMLResponse)
async def dashboard() -> HTMLResponse:
    from .dashboard import dashboard_html
    return HTMLResponse(dashboard_html())


@app.get("/health")
async def health() -> Dict[str, Any]:
    return {"status": "ok", "version": "1.0.0"}


@app.get("/stats")
async def stats() -> Dict[str, Any]:
    if _stats is None:
        return {"error": "no pipeline configured"}
    return _stats.summary()


@app.get("/logs")
async def logs(limit: int = 50) -> List[Dict[str, Any]]:
    if _detection_log_path is None or not Path(_detection_log_path).is_file():
        return []
    try:
        lines = Path(_detection_log_path).read_text().strip().split("\n")
        recent = lines[-limit:]
        return [json.loads(line) for line in recent if line.strip()]
    except Exception:
        return []


@app.post("/detect")
async def detect(
    file: UploadFile = File(...),
) -> Dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="empty upload")
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="invalid image")

    if _pipeline is not None:
        dets = _pipeline.process(frame)
        return {"detections": [_detection_to_dict(d) for d in dets]}

    try:
        from .detection_pipeline import DetectionPipeline
        from .frame_acquisition import FrameAcquisition
        with FrameAcquisition(0) as tmp_acq:
            pipe = DetectionPipeline.standard(tmp_acq, imgsz=320, conf=0.25)
            dets = pipe.process(frame)
            pipe.close()
            return {"detections": [_detection_to_dict(d) for d in dets]}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/process-frame")
async def process_frame(
    file: UploadFile = File(...),
) -> Dict[str, Any]:
    """Process a single camera frame and return annotated image + detections.

    Used by the browser camera: captures a frame, sends it here,
    gets back annotated JPEG + detection results.
    """
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="empty upload")
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="invalid image")

    # Use the pipeline if available, otherwise create a temporary one
    pipeline = _pipeline
    own_pipeline = False
    if pipeline is None:
        try:
            from .detection_pipeline import DetectionPipeline
            from .frame_acquisition import FrameAcquisition
            tmp_acq = FrameAcquisition(0)
            tmp_acq.start()
            pipeline = DetectionPipeline.standard(tmp_acq, imgsz=320, conf=0.25)
            own_pipeline = True
        except Exception as exc:
            raise HTTPException(status_code=503, detail=str(exc))

    try:
        detections = pipeline.process(frame)
        annotated = pipeline.annotate(frame.copy(), detections)
        if getattr(pipeline, "behaviour", None) is not None:
            pipeline.draw_behaviour_overlay(annotated)
        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
        if not ok:
            raise HTTPException(status_code=500, detail="failed to encode image")
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        threat_level = getattr(pipeline, "_last_threat_level", "none")
        threat_reason = getattr(pipeline, "_last_threat_reason", "")
        return {
            "image": b64,
            "detections": [_detection_to_dict(d) for d in detections],
            "fps": round(pipeline.stats.fps, 1),
            "threat_level": threat_level,
            "threat_reason": threat_reason,
        }
    finally:
        if own_pipeline:
            try:
                pipeline.close()
            except Exception:
                pass


# --------------------------------------------------------------------------- #
# Video upload
# --------------------------------------------------------------------------- #

@app.post("/upload")
async def upload_video(
    file: UploadFile = File(...),
) -> Dict[str, Any]:
    """Upload a video file. The pipeline will process it frame by frame."""
    global _pipeline, _stats, _current_upload

    if not file.filename:
        raise HTTPException(status_code=400, detail="no filename")

    ext = Path(file.filename).suffix.lower()
    if ext not in {".mp4", ".avi", ".mkv", ".mov", ".webm", ".flv", ".wmv", ".ts"}:
        raise HTTPException(status_code=400, detail=f"unsupported format: {ext}")

    raw = await file.read()
    if not raw or len(raw) < 100:
        raise HTTPException(status_code=400, detail="file too small or empty")

    max_size = 100 * 1024 * 1024  # 100MB
    if len(raw) > max_size:
        raise HTTPException(status_code=400, detail="file too large (max 100MB)")

    with _upload_lock:
        # stop previous pipeline
        if _pipeline is not None:
            try:
                _pipeline.acquisition.stop()
            except Exception:
                pass

        # save uploaded file
        tmp_dir = tempfile.mkdtemp(prefix="argus_")
        video_path = Path(tmp_dir) / f"upload{ext}"
        video_path.write_bytes(raw)

        # get video info
        cap = cv2.VideoCapture(str(video_path))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        duration = frame_count / fps if fps > 0 else 0
        cap.release()

        # build pipeline
        from .frame_acquisition import FrameAcquisition
        from .detection_pipeline import DetectionPipeline

        acq = FrameAcquisition(str(video_path), target_fps=2)
        acq.start()
        pipeline = DetectionPipeline.standard(acq, imgsz=320, conf=0.25)
        _enable_analytics(pipeline, with_defaults=True)
        _pipeline = pipeline
        _stats = pipeline.stats

        _current_upload = {
            "filename": file.filename,
            "path": str(video_path),
            "frame_count": frame_count,
            "fps": round(fps, 1),
            "resolution": f"{width}x{height}",
            "duration": round(duration, 1),
            "size_bytes": len(raw),
        }

    return {
        "ok": True,
        "video": _current_upload,
    }


@app.get("/upload/status")
async def upload_status() -> Dict[str, Any]:
    """Get current upload and processing status."""
    if _current_upload is None:
        return {"uploaded": False}
    stats_data = _stats.summary() if _stats else {}
    return {
        "uploaded": True,
        "video": _current_upload,
        "stats": stats_data,
    }


# --------------------------------------------------------------------------- #
# Face enrollment
# --------------------------------------------------------------------------- #

@app.post("/verify-face")
async def verify_face(
    file: UploadFile = File(...),
    label: str = Form(...),
    watchlist_dir: str = Form("~/.cache/argus/watchlist"),
) -> Dict[str, Any]:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="empty upload")
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(status_code=400, detail="invalid image")

    try:
        from .face_detection import FaceDetector
        from .face_embedding import FaceEmbedder
        from .watchlist import Watchlist
    except ImportError:
        raise HTTPException(status_code=503, detail="onnxruntime not installed")

    try:
        detector = FaceDetector()
        embedder = FaceEmbedder()
        wl = Watchlist(watchlist_dir)

        dets = detector.detect(frame)
        face_dets = [d for d in dets if d.kind == "face"]
        if not face_dets:
            detector.close()
            embedder.close()
            return {"enrolled": False, "reason": "no face detected"}

        embeds = embedder.embed(frame, face_dets)
        similarity_to_existing = None
        if len(wl) > 0:
            matches = wl.match(embeds[0][1], threshold=0.4, top_k=1)
            if matches:
                similarity_to_existing = matches[0].similarity

        wl.enroll(label, embeds[0][1], overwrite=True)
        detector.close()
        embedder.close()
        return {
            "enrolled": True,
            "label": label,
            "embedding_dim": int(embeds[0][1].shape[0]),
            "similarity_to_existing": similarity_to_existing,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# --------------------------------------------------------------------------- #
# Camera management
# --------------------------------------------------------------------------- #

@app.get("/cameras")
async def list_cameras() -> List[Dict[str, Any]]:
    if _camera_manager is None:
        return []
    return [
        {"id": c.id, "source": str(c.source), "name": c.name}
        for c in _camera_manager.list_cameras()
    ]


@app.post("/cameras")
async def add_camera(
    id: str = Form(...),
    source: str = Form(...),
    name: str = Form(""),
) -> Dict[str, Any]:
    if _camera_manager is None:
        raise HTTPException(status_code=503, detail="camera manager not available")
    from .camera_manager import CameraConfig
    try:
        config = CameraConfig(id=id, source=source, name=name)
        _camera_manager.add_camera(config)
    except KeyError as exc:
        raise HTTPException(status_code=409, detail=str(exc))
    return {"ok": True, "camera": {"id": id, "source": source, "name": name}}


@app.delete("/cameras/{camera_id}")
async def remove_camera(camera_id: str) -> Dict[str, Any]:
    if _camera_manager is None:
        raise HTTPException(status_code=503, detail="camera manager not available")
    try:
        _camera_manager.remove_camera(camera_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"ok": True, "removed": camera_id}


# --------------------------------------------------------------------------- #
# Alerts
# --------------------------------------------------------------------------- #

@app.get("/alerts")
async def get_alerts(limit: int = 50) -> List[Dict[str, Any]]:
    if _alert_manager is None:
        return []
    return [e.to_dict() for e in _alert_manager.recent(limit)]


# --------------------------------------------------------------------------- #
# Behaviour analytics
# --------------------------------------------------------------------------- #

@app.get("/behaviour")
async def get_behaviour() -> Dict[str, Any]:
    """Live behaviour summary: loitering + footfall + recent behaviour events."""
    if _pipeline is None or getattr(_pipeline, "behaviour", None) is None:
        return {
            "enabled": False,
            "message": "no analytics — upload a video or start the pipeline",
            "zones": [],
            "lines": [],
            "footfall": {},
            "recent_events": [],
            "active_loiterers": 0,
        }
    try:
        return _pipeline.behaviour.summary()
    except Exception as exc:
        return {"enabled": False, "error": str(exc)}


@app.post("/behaviour/config")
async def configure_behaviour(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Set dwell zones and crossing lines (pixel bbox unless ``normalized``).

    Body::

        {
          "zones": [{"name": "lobby", "bbox": [x1, y1, x2, y2]}],
          "lines": [{"name": "door", "p1": [x, y], "p2": [x, y], "inside_side": -1}],
          "normalized": false,
          "dwell_threshold_s": 5.0,
          "reset": false
        }
    """
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="no pipeline — upload a video first")
    _enable_analytics(_pipeline, notification_store=_notification_store)
    behaviour = _pipeline.behaviour
    if behaviour is None:
        raise HTTPException(status_code=503, detail="analytics unavailable")

    from .alerts import Zone
    from .behaviour import CrossingLine

    normalized = bool(payload.get("normalized", False))
    if payload.get("dwell_threshold_s") is not None:
        behaviour.dwell_threshold_s = float(payload["dwell_threshold_s"])

    if payload.get("reset"):
        behaviour.reset()

    w, h = _frame_size() or (0, 0)
    zones = payload.get("zones") or []
    lines = payload.get("lines") or []

    if zones:
        new_zones = []
        for z in zones:
            bbox = [float(v) for v in z["bbox"]]
            name = z.get("name", "zone")
            if normalized:
                new_zones.append(Zone(bbox=tuple(bbox), name=name))
            else:
                if not (w and h):
                    raise HTTPException(status_code=400, detail="no frame size for pixel coords")
                new_zones.append(Zone.from_pixels(tuple(bbox), (w, h), name=name))
        # if neither 'zones' nor 'lines' key present we keep existing; here we replace
        behaviour.set_zones(new_zones)
    if lines:
        new_lines = []
        for ln in lines:
            p1 = tuple(float(v) for v in ln["p1"])
            p2 = tuple(float(v) for v in ln["p2"])
            new_lines.append(CrossingLine(
                p1=p1, p2=p2,
                name=ln.get("name", "line"),
                inside_side=int(ln.get("inside_side", -1)),
            ))
        behaviour.set_lines(new_lines)

    return {"ok": True, "behaviour": behaviour.summary()}


@app.post("/behaviour/defaults")
async def behaviour_defaults() -> Dict[str, Any]:
    """Preload a default crossing line + central dwell zone (demo helper)."""
    if _pipeline is None:
        raise HTTPException(status_code=503, detail="no pipeline")
    _enable_analytics(_pipeline, notification_store=_notification_store, with_defaults=True)
    return {"ok": True, "behaviour": _pipeline.behaviour.summary()}


@app.post("/behaviour/reset")
async def reset_behaviour() -> Dict[str, Any]:
    """Reset counters, tracks and zone/line crossing state."""
    if _pipeline is not None:
        if getattr(_pipeline, "tracker", None) is not None:
            _pipeline.tracker.reset()
        if getattr(_pipeline, "behaviour", None) is not None:
            _pipeline.behaviour.reset()
    return {"ok": True}


# --------------------------------------------------------------------------- #
# Notifications (dashboard bell)
# --------------------------------------------------------------------------- #

@app.get("/notifications")
async def get_notifications(limit: int = 50) -> Dict[str, Any]:
    """Recent notifications plus the unread count (for the dashboard badge)."""
    if _notification_store is None:
        return {"items": [], "unread": 0}
    return {
        "items": _notification_store.recent(limit),
        "unread": _notification_store.unread_count(),
    }


@app.post("/notifications/read")
async def mark_notifications_read(ids: List[str] = Body(..., embed=True)) -> Dict[str, Any]:
    if not ids:
        count = 0
    else:
        count = _notification_store.mark_read(ids) if _notification_store else 0
    return {"ok": True, "marked": count}


@app.post("/notifications/read-all")
async def mark_notifications_read_all() -> Dict[str, Any]:
    count = _notification_store.mark_all_read() if _notification_store else 0
    return {"ok": True, "marked": count}


# --------------------------------------------------------------------------- #
# WebSocket live stream
# --------------------------------------------------------------------------- #

def _process_frame_sync(frame: Any) -> tuple:
    """Run pipeline process + annotate + encode in a thread to avoid blocking."""
    detections = _pipeline.process(frame)
    annotated = _pipeline.annotate(frame.copy(), detections)
    if getattr(_pipeline, "behaviour", None) is not None:
        _pipeline.draw_behaviour_overlay(annotated)
    ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 70])
    return detections, ok, buf


def _behaviour_payload() -> Dict[str, Any]:
    """Compact behaviour stats for stream/process-frame responses."""
    if _pipeline is None or getattr(_pipeline, "behaviour", None) is None:
        return {}
    try:
        b = _pipeline.behaviour
        fb = b.footfall()
        return {
            "tracks": len(_pipeline.tracks),
            "occupancy": fb["occupancy"],
            "footfall_in": fb["in"],
            "footfall_out": fb["out"],
            "active_loiterers": b.active_loiterers(),
            "events": [e.to_dict() for e in _pipeline.behaviour_events],
        }
    except Exception:
        return {}


@app.websocket("/ws/stream")
async def ws_stream(ws: WebSocket) -> None:
    await ws.accept()
    try:
        while True:
            if _pipeline is None:
                await ws.send_json({"error": "no pipeline — upload a video or start camera to begin"})
                await ws.close(code=1000, reason="no pipeline configured")
                return

            if _pipeline.acquisition is None:
                await ws.send_json({"error": "no video source configured"})
                await ws.close(code=1000, reason="no video source")
                return

            frame = _pipeline.acquisition.latest()
            if frame is None:
                await asyncio.sleep(0.1)
                continue

            detections, ok, buf = await asyncio.to_thread(_process_frame_sync, frame)
            if not ok:
                await asyncio.sleep(0.1)
                continue

            b64 = base64.b64encode(buf.tobytes()).decode("ascii")
            threat_level = getattr(_pipeline, "_last_threat_level", "none")
            threat_reason = getattr(_pipeline, "_last_threat_reason", "")
            payload = {
                "image": b64,
                "detections": [_detection_to_dict(d) for d in detections],
                "fps": round(_pipeline.stats.fps, 1),
                "threat_level": threat_level,
                "threat_reason": threat_reason,
                "behaviour": _behaviour_payload(),
            }
            await ws.send_json(payload)
            await asyncio.sleep(0.2)  # ~5 FPS cap
    except WebSocketDisconnect:
        pass

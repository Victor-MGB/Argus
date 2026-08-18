"""Multi-camera orchestration — manages N cameras, each in its own thread.

``CameraManager`` owns the lifecycle of multiple ``FrameAcquisition`` +
``DetectionPipeline`` pairs and optionally feeds detections into an
:class:`~argus.alerts.AlertManager`.
"""

from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from .detection_pipeline import DetectionPipeline
from .frame_acquisition import FrameAcquisition, Source
from .pipeline_stats import PipelineStats

log = logging.getLogger(__name__)


@dataclass
class CameraConfig:
    """Static configuration for one camera."""

    id: str
    source: str | int
    name: str = ""


@dataclass
class CameraState:
    """Runtime state for a managed camera."""

    config: CameraConfig
    acquisition: FrameAcquisition
    pipeline: DetectionPipeline
    thread: threading.Thread
    running: bool = False


class CameraManager:
    """Manage multiple cameras, each running in a background thread.

    Parameters
    ----------
    alert_manager
        Optional :class:`~argus.alerts.AlertManager` to evaluate detections
        against alert rules.
    """

    def __init__(self, alert_manager: Optional[Any] = None) -> None:
        self._cameras: Dict[str, CameraState] = {}
        self._alert_manager = alert_manager
        self._lock = threading.Lock()

    def add_camera(
        self,
        config: CameraConfig,
        *,
        face_model: Optional[str] = None,
        object_model: Optional[str] = None,
        imgsz: int = 320,
        conf: float = 0.25,
        target_fps: Optional[float] = None,
        watchlist: Optional[Any] = None,
        face_embedder: Optional[Any] = None,
        detection_logger: Optional[Any] = None,
        perf_logger: Optional[Any] = None,
    ) -> CameraState:
        """Create and start a camera pipeline in a background thread."""
        with self._lock:
            if config.id in self._cameras:
                raise KeyError(f"camera {config.id!r} already exists")

            src: Source = int(config.source) if isinstance(config.source, str) and config.source.isdigit() else config.source
            acq = FrameAcquisition(src, target_fps=target_fps)
            acq.start()

            pipeline = DetectionPipeline.standard(
                acq,
                face_model=face_model,
                object_model=object_model,
                imgsz=imgsz,
                conf=conf,
                face_embedder=face_embedder,
                watchlist=watchlist,
                detection_logger=detection_logger,
                perf_logger=perf_logger,
                target_fps=target_fps,
            )

            thread = threading.Thread(
                target=self._run_camera,
                args=(config.id,),
                daemon=True,
                name=f"argus-cam-{config.id}",
            )
            state = CameraState(
                config=config,
                acquisition=acq,
                pipeline=pipeline,
                thread=thread,
                running=True,
            )
            self._cameras[config.id] = state
            thread.start()
            return state

    def remove_camera(self, camera_id: str) -> None:
        """Stop and remove a camera."""
        with self._lock:
            state = self._cameras.pop(camera_id, None)
        if state is None:
            raise KeyError(f"camera {camera_id!r} not found")
        state.running = False
        state.pipeline.close()
        state.acquisition.stop()
        state.thread.join(timeout=5.0)

    def get_camera(self, camera_id: str) -> Optional[CameraState]:
        return self._cameras.get(camera_id)

    def list_cameras(self) -> List[CameraConfig]:
        return [s.config for s in self._cameras.values()]

    def _run_camera(self, camera_id: str) -> None:
        """Thread target: read frames, detect, optionally check alerts."""
        state = self._cameras.get(camera_id)
        if state is None:
            return

        while state.running:
            frame = state.acquisition.latest()
            if frame is None:
                time.sleep(0.05)
                continue

            detections = state.pipeline.process(frame)

            if self._alert_manager is not None and detections:
                try:
                    self._alert_manager.check(detections)
                except Exception as exc:
                    log.error("alert check failed for camera %s: %s", camera_id, exc)

            time.sleep(0.01)

    def aggregate_stats(self) -> Dict[str, Any]:
        """Merge stats from all cameras into a single summary."""
        merged: Dict[str, Any] = {
            "cameras": len(self._cameras),
            "total_fps": 0.0,
            "total_frames": 0,
            "per_camera": {},
        }
        for cid, state in self._cameras.items():
            s = state.pipeline.stats.summary()
            merged["total_fps"] += s.get("fps", 0.0)
            merged["total_frames"] += s.get("frames_total", 0)
            merged["per_camera"][cid] = {
                "name": state.config.name,
                "source": state.config.source,
                "running": state.running,
                "fps": s.get("fps", 0.0),
                "frames": s.get("frames_total", 0),
            }
        merged["total_fps"] = round(merged["total_fps"], 1)
        return merged

    def close(self) -> None:
        """Stop all cameras."""
        ids = list(self._cameras.keys())
        for cid in ids:
            try:
                self.remove_camera(cid)
            except Exception as exc:
                log.error("failed to stop camera %s: %s", cid, exc)

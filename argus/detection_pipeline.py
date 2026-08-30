"""Combined detection pipeline: runs several detectors on one frame stream.

``DetectionPipeline`` owns a :class:`argus.FrameAcquisition`, runs every
registered detector over the latest frame and draws a combined bounding-box
overlay. Because detectors can be very different in cost (YuNet ~20 ms vs
YOLOv8n ~1 s on weak CPUs), each detector may be rate-limited via
``max_fps``; throttled detectors reuse their most recent result so the live
feed never stalls while a slow detector works.

When a :class:`~argus.face_embedding.FaceEmbedder` and
:class:`~argus.watchlist.Watchlist` are provided, face detections are
enriched with embeddings and watchlist matches.  A
:class:`~argus.detection_logger.DetectionLogger` persists every detection
event (objects, animals, faces, embeddings, timestamps, confidence, bbox) to
structured JSONL or CSV for downstream consumption.

Every stage is instrumented with per-frame latency tracking via
:class:`~argus.pipeline_stats.PipelineStats`, and the live loop
automatically skips frames when the pipeline cannot keep up with the source
frame rate.

CLI: ``python -m argus.detection_pipeline --source 0``
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .detection import (
    Detection,
    Detector,
    draw_detections,
    detections_by_kind,
    assess_threat,
    Frame,
)
from .face_detection import FaceDetector
from .frame_acquisition import FrameAcquisition, Source
from .object_detection import ObjectDetector
from .pipeline_stats import PipelineStats, PerfLogger
from .tracker import SORTTracker, Track, attach_track_ids

DEFAULT_MAX_FPS = {"yolov8n": 5.0}  # others run every frame


class DetectionPipeline:
    """Run detectors over a shared frame stream and overlay the results.

    Parameters
    ----------
    acquisition
        Frame source (webcam, RTSP, file).
    detectors
        Detectors to run on every frame.  ``FaceDetector`` and
        ``ObjectDetector`` are the standard choices.
    max_fps
        Per-detector frame-rate caps.  Detectors not listed run every frame.
    face_embedder
        Optional face embedding extractor.  When provided together with
        ``watchlist``, face detections are enriched with match information.
    watchlist
        Optional watchlist of reference face embeddings.
    detection_logger
        Optional structured logger that persists all detection events.
    perf_logger
        Optional per-frame performance JSONL logger.
    target_fps
        If set, the pipeline skips frames when it cannot keep up.
    tracker
        Optional :class:`~argus.tracker.SORTTracker`. When provided, detections
        carry ``track_id`` values and ``self.tracks`` is refreshed per frame.
    behaviour
        Optional :class:`~argus.behaviour.BehaviourAnalytics`. When provided,
        tracked objects are evaluated for loitering / line crossing each frame.
    """

    def __init__(
        self,
        acquisition: FrameAcquisition,
        detectors: Optional[Sequence[Detector]] = None,
        max_fps: Optional[Dict[str, float]] = None,
        face_embedder: Optional["FaceEmbedder"] = None,
        watchlist: Optional["Watchlist"] = None,
        detection_logger: Optional["DetectionLogger"] = None,
        perf_logger: Optional[PerfLogger] = None,
        target_fps: Optional[float] = None,
        tracker: Optional[SORTTracker] = None,
        behaviour: Optional[Any] = None,
    ) -> None:
        self.acquisition = acquisition
        self.detectors: List[Detector] = list(detectors) if detectors else []
        rates = dict(DEFAULT_MAX_FPS)
        if max_fps:
            rates.update(max_fps)
        self.max_fps = rates
        self.face_embedder = face_embedder
        self.watchlist = watchlist
        self.detection_logger = detection_logger
        self.perf_logger = perf_logger
        self.target_fps = target_fps
        self.tracker = tracker
        self.behaviour = behaviour

        self._last_run: Dict[str, float] = {}
        self._results: Dict[str, List[Detection]] = {
            d.name: [] for d in self.detectors
        }
        self._run_counts: Dict[str, int] = {}
        self._fps_start: Dict[str, float] = {}
        self._fps: Dict[str, float] = {}
        self._frame_index: int = 0
        self.stats = PipelineStats()
        self._last_threat_level: str = "none"
        self._last_threat_reason: str = ""
        self._tracks: List[Track] = []
        self._behaviour_events: List[Any] = []

    @classmethod
    def standard(
        cls,
        acquisition: FrameAcquisition,
        *,
        face_model: Optional[str] = None,
        object_model: Optional[str] = None,
        animal_only: bool = False,
        include_person: bool = True,
        imgsz: int = 320,
        conf: float = 0.25,
        face_embedder: Optional["FaceEmbedder"] = None,
        watchlist: Optional["Watchlist"] = None,
        detection_logger: Optional["DetectionLogger"] = None,
        perf_logger: Optional[PerfLogger] = None,
        target_fps: Optional[float] = None,
        tracker: Optional[SORTTracker] = None,
        behaviour: Optional[Any] = None,
    ) -> "DetectionPipeline":
        """Build a pipeline with the default FaceDetector + ObjectDetector.

        Gracefully skips detectors whose models fail to load.
        """
        import logging as _log
        _logger = _log.getLogger(__name__)
        detectors: List[Detector] = []
        try:
            detectors.append(FaceDetector(face_model))
        except Exception as exc:
            _logger.warning("face detector unavailable, skipping: %s", exc)
        try:
            detectors.append(ObjectDetector(
                object_model,
                imgsz=imgsz,
                conf=conf,
                animal_only=animal_only,
                include_person=include_person,
            ))
        except Exception as exc:
            _logger.warning("object detector unavailable, skipping: %s", exc)
        if not detectors:
            raise RuntimeError("no detectors available — check model files")
        return cls(
            acquisition,
            detectors,
            face_embedder=face_embedder,
            watchlist=watchlist,
            detection_logger=detection_logger,
            perf_logger=perf_logger,
            target_fps=target_fps,
            tracker=tracker,
            behaviour=behaviour,
        )

    # ------------------------------------------------------------------ #
    # detection  (instrumented)
    # ------------------------------------------------------------------ #
    def process(self, frame: Frame) -> List[Detection]:
        """Run every due detector on ``frame`` and return the combined boxes.

        Each stage is timed and recorded in ``self.stats``.
        """
        t_total = time.time()
        now = t_total
        combined: List[Detection] = []
        detectors_due: Dict[str, bool] = {}

        for det in self.detectors:
            rate = self.max_fps.get(det.name)
            due = rate is None or now - self._last_run.get(det.name, 0.0) >= 1.0 / rate
            detectors_due[det.name] = due
            if due:
                self._last_run[det.name] = now
                self._record_run(det.name, now)
                t_det = time.time()
                try:
                    self._results[det.name] = det.detect(frame)
                except Exception:
                    self._results[det.name] = []
                self.stats.record(f"detect.{det.name}", time.time() - t_det)
            combined.extend(self._results[det.name])

        t_emb = time.time()
        combined = self._enrich_faces(frame, combined)
        self.stats.record("embed", time.time() - t_emb)

        # Track + behaviour analytics over the current frame's detections.
        t_track = time.time()
        if self.tracker is not None:
            self._tracks = self.tracker.update(combined)
            combined = attach_track_ids(combined, self._tracks)
            self.stats.record("track", time.time() - t_track)
            self._behaviour_events = []
            if self.behaviour is not None:
                t_beh = time.time()
                self._behaviour_events = self.behaviour.update(
                    self._tracks, (frame.shape[1], frame.shape[0])
                )
                self.stats.record("behaviour", time.time() - t_beh)
        else:
            self._tracks = []
            self._behaviour_events = []

        # Assess threat level
        threat_level, threat_reason = assess_threat(combined)
        self._last_threat_level = threat_level
        self._last_threat_reason = threat_reason

        t_log = time.time()
        self._log_event(combined)
        self.stats.record("log", time.time() - t_log)

        total_ms = (time.time() - t_total) * 1000
        self.stats.record("total", time.time() - t_total)
        self.stats.record_frame(time.time() - t_total)

        if self.perf_logger is not None:
            self.perf_logger.log_frame(
                self._frame_index - 1,
                self.stats,
                detectors_due=detectors_due,
            )

        return combined

    def latest_detections(self) -> List[Detection]:
        """Most recent per-detector results (whatever frame they came from)."""
        out: List[Detection] = []
        for det in self.detectors:
            out.extend(self._results[det.name])
        return out

    def annotate(self, frame: Frame, detections: Optional[List[Detection]] = None) -> Frame:
        """Draw the combined overlay onto ``frame`` (mutates the given frame)."""
        if detections is None:
            detections = self.latest_detections()
        return draw_detections(frame, detections, copy=False)

    @property
    def tracks(self) -> List[Track]:
        """Most recent set of tracked objects (from the last processed frame)."""
        return list(self._tracks)

    @property
    def behaviour_events(self) -> List[Any]:
        """Behaviour events emitted by the most recent processed frame."""
        return list(self._behaviour_events)

    def draw_behaviour_overlay(self, frame: Frame) -> Frame:
        """Draw configured dwell zones + crossing lines onto ``frame``."""
        if self.behaviour is None:
            return frame
        from .behaviour import draw_zones_lines
        draw_zones_lines(frame, self.behaviour.dwell_zones, self.behaviour.lines)
        return frame

    @property
    def detector_fps(self) -> Dict[str, float]:
        return dict(self._fps)

    # ------------------------------------------------------------------ #
    # live loop  (with frame-skipping)
    # ------------------------------------------------------------------ #
    def run(
        self,
        window_name: str = "Argus Detection",
        duration: Optional[float] = None,
    ) -> None:
        """Blocking loop: capture, detect, overlay and show until 'q' pressed.

        ``duration`` (seconds) optionally limits the loop for automated runs.

        When the pipeline cannot keep up with the source frame rate it
        automatically skips processing on intermediate frames, displaying the
        latest available detections until the pipeline catches up.
        """
        self.acquisition.start()
        target_interval = 1.0 / self.target_fps if self.target_fps else None
        skip_budget = 0  # frames to skip before processing again
        try:
            t0 = time.time()
            while duration is None or time.time() - t0 < duration:
                t_acquire = time.time()
                ok, frame, _ = self.acquisition.read()
                self.stats.record("acquire", time.time() - t_acquire)

                if not ok or frame is None:
                    time.sleep(0.01)
                    continue

                # ---- frame-skip logic ----
                if skip_budget > 0:
                    skip_budget -= 1
                    self.stats.skip_frame("behind")
                    self.annotate(frame, self.latest_detections())
                    self._draw_hud(frame, self.latest_detections())
                    cv2.imshow(window_name, frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    continue

                detections = self.process(frame)
                self.annotate(frame, detections)
                self._draw_hud(frame, detections)
                cv2.imshow(window_name, frame)

                # If we're behind schedule, skip the next N frames.
                if target_interval is not None:
                    frame_elapsed = time.time() - t_acquire
                    if frame_elapsed > target_interval * 1.5:
                        skip_budget = max(1, int(frame_elapsed / target_interval) - 1)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
        finally:
            cv2.destroyAllWindows()
            self.close()

    def close(self) -> None:
        for det in self.detectors:
            det.close()
        if self.face_embedder is not None:
            self.face_embedder.close()
        if self.detection_logger is not None:
            self.detection_logger.close()
        if self.perf_logger is not None:
            self.perf_logger.close()

    # ------------------------------------------------------------------ #
    # face enrichment + logging
    # ------------------------------------------------------------------ #
    def _enrich_faces(
        self, frame: Frame, detections: List[Detection]
    ) -> List[Detection]:
        """Extract embeddings and match against the watchlist for face detections.

        Returns a new list with face detections replaced by copies carrying
        ``embedding``, ``match_label`` and ``match_similarity`` fields.
        """
        if self.face_embedder is None:
            return detections

        enriched: List[Detection] = []
        for det in detections:
            if det.kind != "face":
                enriched.append(det)
                continue

            try:
                embeds = self.face_embedder.embed(frame, [det])
            except Exception:
                enriched.append(det)
                continue

            if not embeds:
                enriched.append(det)
                continue

            _, embedding = embeds[0]
            match_label: Optional[str] = None
            match_similarity: Optional[float] = None

            t_match = time.time()
            if self.watchlist is not None:
                matches = self.watchlist.match(embedding, threshold=0.4, top_k=1)
                if matches:
                    match_label = matches[0].label
                    match_similarity = matches[0].similarity
            self.stats.record("match", time.time() - t_match)

            enriched.append(
                Detection(
                    bbox=det.bbox,
                    confidence=det.confidence,
                    label=det.label,
                    kind=det.kind,
                    source=det.source,
                    embedding=embedding,
                    match_label=match_label,
                    match_similarity=match_similarity,
                )
            )
        return enriched

    def _log_event(self, detections: List[Detection]) -> None:
        """Persist the current frame's detections to the structured logger."""
        if self.detection_logger is None:
            return
        self.detection_logger.log_detections(
            detections,
            frame_index=self._frame_index,
        )
        self._frame_index += 1

    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    def _record_run(self, name: str, now: float) -> None:
        if name not in self._fps_start:
            self._fps_start[name] = now
            self._run_counts[name] = 0
        self._run_counts[name] += 1
        elapsed = now - self._fps_start[name]
        if elapsed >= 1.0:
            self._fps[name] = self._run_counts[name] / elapsed
            self._run_counts[name] = 0
            self._fps_start[name] = now

    def _draw_hud(self, frame: Frame, detections: List[Detection]) -> None:
        h, w = frame.shape[:2]
        counts = detections_by_kind(detections)
        matched = sum(1 for d in detections if d.match_label is not None)

        # ---- line 1: pipeline stats ----
        s = self.stats
        fps_str = f"pipeline {s.fps:5.1f} fps"
        parts = [fps_str]
        for stage in ("acquire", "total"):
            ss = s.stage(stage)
            if ss.calls > 0:
                parts.append(f"{stage[:5]} {ss.mean * 1000:5.1f}ms")
        line1 = "  ".join(parts)
        cv2.putText(
            frame, line1, (10, 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA,
        )

        # ---- line 2: per-detector latencies ----
        det_parts: list[str] = []
        for det in self.detectors:
            ss = s.stage(f"detect.{det.name}")
            if ss.calls > 0:
                det_parts.append(f"{det.name[:8]} {ss.mean * 1000:5.1f}ms")
        for stage_name in ("embed", "match"):
            ss = s.stage(stage_name)
            if ss.calls > 0:
                det_parts.append(f"{stage_name[:8]} {ss.mean * 1000:5.1f}ms")
        if s.frames_skipped:
            det_parts.append(f"skip {s.skip_rate * 100:4.1f}%")
        line2 = "  ".join(det_parts)
        if line2:
            cv2.putText(
                frame, line2, (10, 44),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA,
            )

        # ---- line 3: detection counts ----
        counts_text = (
            f"face:{counts.get('face', 0)}  animal:{counts.get('animal', 0)}  "
            f"object:{counts.get('object', 0)}"
        )
        if matched:
            counts_text += f"  matched:{matched}"
        cv2.putText(
            frame, counts_text, (10, 64),
            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 0), 1, cv2.LINE_AA,
        )

        # ---- line 4: tracking + behaviour ----
        if self.tracker is not None:
            bhv_parts = [f"tracks:{len(self._tracks)}"]
            if self.behaviour is not None:
                try:
                    fb = self.behaviour.footfall()
                    bhv_parts.append(f"occ:{fb['occupancy']}  in:{fb['in']}  out:{fb['out']}")
                    if self.behaviour.active_loiterers():
                        bhv_parts.append(f"loiter:{self.behaviour.active_loiterers()}")
                except Exception:
                    pass
            line4 = "  ".join(bhv_parts)
            cv2.putText(
                frame, line4, (10, 84),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 180, 80), 1, cv2.LINE_AA,
            )


def main() -> None:
    """CLI demo: python -m argus.detection_pipeline [--source 0] ..."""
    import argparse

    from .detection_logger import DetectionLogger
    from .watchlist import Watchlist

    parser = argparse.ArgumentParser(description="Argus detection pipeline demo")
    parser.add_argument("--source", default="0", help="webcam index or RTSP/file path")
    parser.add_argument("--target-fps", type=float, default=None)
    parser.add_argument("--face-model", default=None)
    parser.add_argument("--object-model", default=None)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--animal-only", action="store_true")
    parser.add_argument("--no-person", action="store_true")
    parser.add_argument("--max-object-fps", type=float, default=None)
    parser.add_argument("--duration", type=float, default=None, help="seconds")
    parser.add_argument("--watchlist-dir", default=None,
                        help="directory of enrolled face embeddings")
    parser.add_argument("--log-file", default=None,
                        help="path for structured detection log (JSONL or CSV)")
    parser.add_argument("--perf-log", default=None,
                        help="path for per-frame performance log (JSONL)")
    parser.add_argument("--match-threshold", type=float, default=0.4,
                        help="cosine similarity threshold for watchlist matches")
    parser.add_argument("--tracking", action="store_true",
                        help="enable SORT tracking + behaviour analytics")
    parser.add_argument("--loiter-zone", default=None,
                        help="pixel bbox x1,y1,x2,y2 to watch for loitering")
    parser.add_argument("--cross-line", default=None,
                        help="pixel endpoints x1,y1,x2,y2 to count crossings")
    parser.add_argument("--dwell-threshold", type=float, default=5.0,
                        help="seconds inside a zone before loitering fires")
    parser.add_argument("--api", action="store_true",
                        help="launch FastAPI server instead of live window")
    parser.add_argument("--host", default="0.0.0.0",
                        help="API server host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000,
                        help="API server port (default: 8000)")
    args = parser.parse_args()

    if args.api:
        import uvicorn
        from .api import create_app
        create_app(detection_log_path=args.log_file)
        uvicorn.run("argus.api:app", host=args.host, port=args.port)
        return

    # -- optional face embedding / watchlist --
    face_embedder = None
    watchlist_obj = None
    log_obj = None
    perf_log_obj = None

    if args.watchlist_dir:
        try:
            from .face_embedding import FaceEmbedder
            face_embedder = FaceEmbedder()
            watchlist_obj = Watchlist(args.watchlist_dir)
        except ImportError:
            print("onnxruntime not installed; watchlist matching disabled", flush=True)

    if args.log_file:
        log_obj = DetectionLogger(args.log_file)

    if args.perf_log:
        perf_log_obj = PerfLogger(args.perf_log)

    src: Source = int(args.source) if args.source.isdigit() else args.source
    with FrameAcquisition(src, target_fps=args.target_fps) as acq:
        pipeline = DetectionPipeline.standard(
            acq,
            face_model=args.face_model,
            object_model=args.object_model,
            animal_only=args.animal_only,
            include_person=not args.no_person,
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
        if args.tracking:
            _enable_tracking(pipeline, acq, args)
        pipeline.run(duration=args.duration)


def _enable_tracking(pipeline: "DetectionPipeline", acq: FrameAcquisition, args) -> None:
    """Attach a SORT tracker + behaviour analytics to ``pipeline`` (CLI helper)."""
    from .alerts import Zone
    from .behaviour import BehaviourAnalytics, CrossingLine
    from .tracker import SORTTracker

    pipeline.tracker = SORTTracker()
    behaviour = BehaviourAnalytics(dwell_threshold_s=args.dwell_threshold)

    w, h = acq.resolution()
    if w and h:
        if args.loiter_zone:
            x1, y1, x2, y2 = [float(v) for v in args.loiter_zone.split(",")]
            behaviour.add_zone(Zone.from_pixels((x1, y1, x2, y2), (w, h), name="zone"))
        if args.cross_line:
            x1, y1, x2, y2 = [float(v) for v in args.cross_line.split(",")]
            behaviour.add_line(CrossingLine(
                p1=(x1 / w, y1 / h), p2=(x2 / w, y2 / h), name="line",
            ))
    pipeline.behaviour = behaviour


if __name__ == "__main__":
    main()

"""Tests for PipelineStats, PerfLogger, frame-skipping, and per-stage latency."""

import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from argus.pipeline_stats import PerfLogger, PipelineStats, StageStats

W, H, FPS = 640, 480, 30


@pytest.fixture(scope="module")
def video_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("videos") / "synth.mp4"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H),
    )
    rng = np.random.default_rng(0)
    for _ in range(120):
        writer.write(rng.integers(0, 255, (H, W, 3), dtype=np.uint8))
    writer.release()
    return str(path)


# --------------------------------------------------------------------------- #
# PipelineStats
# --------------------------------------------------------------------------- #
class TestPipelineStats:
    def test_initial_state(self):
        s = PipelineStats()
        assert s.fps == 0.0
        assert s.frames_total == 0
        assert s.frames_skipped == 0
        assert s.skip_rate == 0.0

    def test_record_frame_increments_total(self):
        s = PipelineStats()
        s.record_frame(0.01)
        s.record_frame(0.01)
        assert s.frames_total == 2

    def test_fps_with_known_rate(self):
        s = PipelineStats(window=10)
        t = time.time()
        for i in range(10):
            s._frame_times.append(t + i * 0.1)  # 10 fps
        assert abs(s.fps - 10.0) < 0.5

    def test_stage_percentiles(self):
        s = PipelineStats(window=100)
        for i in range(100):
            s.record("detect.yolov8n", i * 0.001)  # 0ms to 99ms
        ss = s.stage("detect.yolov8n")
        assert ss.calls == 100
        assert ss.mean > 0
        assert ss.p50 < ss.p95
        assert ss.p95 < ss.p99

    def test_stage_empty_returns_zeros(self):
        s = PipelineStats()
        ss = s.stage("nonexistent")
        assert ss.mean == 0.0
        assert ss.calls == 0

    def test_skip_frame_increments_counters(self):
        s = PipelineStats()
        s.skip_frame("behind")
        s.skip_frame("behind")
        s.skip_frame("eof")
        assert s.frames_skipped == 3
        assert s.skip_rate > 0

    def test_summary_is_json_serialisable(self):
        s = PipelineStats()
        s.record("acquire", 0.002)
        s.record_frame(0.01)
        d = s.summary()
        json.dumps(d)  # should not raise

    def test_format_summary_contains_key_stages(self):
        s = PipelineStats()
        s.record("acquire", 0.002)
        s.record("total", 0.01)
        s.record_frame(0.01)
        text = s.format_summary()
        assert "fps=" in text
        assert "acquire" in text

    def test_reset_clears_everything(self):
        s = PipelineStats()
        s.record("x", 0.1)
        s.record_frame(0.1)
        s.skip_frame()
        s.reset()
        assert s.frames_total == 0
        assert s.frames_skipped == 0
        assert s.stage_names() == []

    def test_window_limits_samples(self):
        s = PipelineStats(window=10)
        for i in range(50):
            s.record("stage", i * 0.001)
        # Only last 10 samples should be kept
        assert len(s._stages["stage"]) == 10

    def test_uptime_increases(self):
        s = PipelineStats()
        t0 = s.uptime
        time.sleep(0.05)
        assert s.uptime > t0


# --------------------------------------------------------------------------- #
# PerfLogger
# --------------------------------------------------------------------------- #
class TestPerfLogger:
    def test_writes_jsonl(self, tmp_path):
        path = tmp_path / "perf.jsonl"
        stats = PipelineStats()
        stats.record("acquire", 0.002)
        stats.record_frame(0.01)

        with PerfLogger(path) as pl:
            pl.log_frame(0, stats)

        lines = path.read_text().strip().split("\n")
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["frame_index"] == 0
        assert "fps" in record

    def test_appends_multiple_frames(self, tmp_path):
        path = tmp_path / "perf.jsonl"
        stats = PipelineStats()
        with PerfLogger(path) as pl:
            for i in range(5):
                stats.record_frame(0.01)
                pl.log_frame(i, stats)
        lines = path.read_text().strip().split("\n")
        assert len(lines) == 5

    def test_includes_stage_latencies(self, tmp_path):
        path = tmp_path / "perf.jsonl"
        stats = PipelineStats()
        stats.record("acquire", 0.002)
        stats.record("total", 0.01)
        stats.record_frame(0.01)

        with PerfLogger(path) as pl:
            pl.log_frame(0, stats)

        record = json.loads(path.read_text().strip())
        assert "acquire" in record
        assert "total" in record
        assert record["acquire"]["mean_ms"] == pytest.approx(2.0, abs=0.1)

    def test_includes_detectors_due(self, tmp_path):
        path = tmp_path / "perf.jsonl"
        stats = PipelineStats()
        stats.record_frame(0.01)
        with PerfLogger(path) as pl:
            pl.log_frame(0, stats, detectors_due={"yunet": True, "yolov8n": False})
        record = json.loads(path.read_text().strip())
        assert record["detectors_due"]["yunet"] is True
        assert record["detectors_due"]["yolov8n"] is False


# --------------------------------------------------------------------------- #
# StageStats
# --------------------------------------------------------------------------- #
class TestStageStats:
    def test_to_dict(self):
        ss = StageStats(mean=0.05, p50=0.04, p95=0.08, p99=0.09, calls=100)
        d = ss.to_dict()
        assert d["mean_ms"] == 50.0
        assert d["calls"] == 100


# --------------------------------------------------------------------------- #
# Pipeline integration: process() records stats
# --------------------------------------------------------------------------- #
def test_process_records_per_stage_timing(video_file):
    from argus.detection_pipeline import DetectionPipeline
    from argus.frame_acquisition import FrameAcquisition

    with FrameAcquisition(video_file) as acq:
        pipeline = DetectionPipeline.standard(acq, imgsz=320, conf=0.25)
        time.sleep(0.3)
        frame = acq.latest()
        assert frame is not None
        pipeline.process(frame)

        # Stats should have timing for each detector
        names = pipeline.stats.stage_names()
        assert any("yunet" in n for n in names)
        assert any("yolov8n" in n for n in names)
        assert "total" in names

        # Calls count should be >= 1
        assert pipeline.stats.stage("total").calls >= 1
        pipeline.close()


def test_stats_fps_increases_with_frames(video_file):
    from argus.detection_pipeline import DetectionPipeline
    from argus.frame_acquisition import FrameAcquisition

    with FrameAcquisition(video_file) as acq:
        pipeline = DetectionPipeline.standard(acq, imgsz=320, conf=0.25)
        time.sleep(0.3)
        for _ in range(5):
            frame = acq.latest()
            if frame is not None:
                pipeline.process(frame)
        assert pipeline.stats.fps > 0
        pipeline.close()


def test_perf_log_writes_during_run(video_file, tmp_path):
    from argus.detection_pipeline import DetectionPipeline
    from argus.frame_acquisition import FrameAcquisition
    from argus.pipeline_stats import PerfLogger

    perf_path = tmp_path / "perf.jsonl"
    with FrameAcquisition(video_file) as acq:
        pl = PerfLogger(perf_path)
        pipeline = DetectionPipeline.standard(
            acq, imgsz=320, conf=0.25, perf_logger=pl
        )
        time.sleep(0.3)
        for _ in range(5):
            frame = acq.latest()
            if frame is not None:
                pipeline.process(frame)
        pipeline.close()

    assert perf_path.is_file()
    lines = perf_path.read_text().strip().split("\n")
    assert len(lines) >= 1
    record = json.loads(lines[0])
    assert "fps" in record

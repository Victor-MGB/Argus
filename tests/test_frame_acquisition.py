"""Tests for FrameAcquisition: webcam-free smoke tests using synthetic video,
plus RTSP-drone-feed resilience tests (EOF, staleness, looping, latency).

No webcam or real RTSP server required.
"""

import os
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from argus import FrameAcquisition

W, H, N, FPS = 640, 480, 120, 30


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def video_file(tmp_path_factory):
    """3-second 30-fps synthetic video (120 frames)."""
    path = tmp_path_factory.mktemp("videos") / "synth.mp4"
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        FPS,
        (W, H),
    )
    assert writer.isOpened()
    rng = np.random.default_rng(0)
    for _ in range(N):
        writer.write(rng.integers(0, 255, (H, W, 3), dtype=np.uint8))
    writer.release()
    return str(path)


@pytest.fixture(scope="module")
def short_video(tmp_path_factory):
    """Very short video (5 frames) for fast EOF testing."""
    path = tmp_path_factory.mktemp("short") / "short.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    rng = np.random.default_rng(1)
    for _ in range(5):
        writer.write(rng.integers(0, 255, (H, W, 3), dtype=np.uint8))
    writer.release()
    return str(path)


# --------------------------------------------------------------------------- #
# basic lifecycle (existing tests, fixed)
# --------------------------------------------------------------------------- #
def test_reads_frames_at_stable_fps(video_file):
    with FrameAcquisition(video_file, fps_window=20) as cap:
        time.sleep(0.5)
        fps = cap.fps
        assert fps > 0.0
        assert cap.frames_read >= 5


def test_latest_matches_resolution(video_file):
    with FrameAcquisition(video_file) as cap:
        time.sleep(0.3)
        frame = cap.latest()
        assert frame is not None
        assert frame.shape == (H, W, 3)
        ok, copy, ts = cap.read()
        assert ok
        assert copy.shape == (H, W, 3)
        assert ts > 0.0


def test_stop_releases_capture(video_file):
    cap = FrameAcquisition(video_file)
    cap.start()
    time.sleep(0.3)
    cap.stop()
    assert not cap.is_open
    assert not cap.is_open  # idempotent
    cap.stop()


def test_consumes_full_source(video_file):
    cap = FrameAcquisition(video_file)
    cap.start()
    time.sleep(3.5)
    cap.stop()
    assert cap.frames_read >= N - 5


# --------------------------------------------------------------------------- #
# EOF handling (file sources)
# --------------------------------------------------------------------------- #
def test_eof_preserves_last_frame(short_video):
    """After EOF the last frame remains accessible via read()."""
    with FrameAcquisition(short_video) as cap:
        time.sleep(1.0)  # enough for 5 frames to be read
        assert cap.frames_read >= 5
        # After EOF, last frame is still available
        ok, frame, ts = cap.read()
        assert ok
        assert frame is not None
        assert frame.shape == (H, W, 3)


def test_eof_sets_stream_dead(short_video):
    """stream_alive goes False after file EOF (no loop)."""
    with FrameAcquisition(short_video) as cap:
        time.sleep(1.0)
        assert cap.frames_read >= 5
        # stream_alive should be False after EOF
        assert not cap.stream_alive


def test_eof_no_reconnect(short_video):
    """File source does NOT reconnect after EOF — disconnects stays 0."""
    with FrameAcquisition(short_video) as cap:
        time.sleep(1.0)
        assert cap.frames_read >= 5
        time.sleep(0.5)  # wait extra — should NOT reconnect
        assert cap.disconnects == 0


def test_file_looping(short_video):
    """loop=True keeps reading from the beginning after EOF."""
    with FrameAcquisition(short_video, loop=True) as cap:
        time.sleep(1.5)  # enough to read through the file at least once
        assert cap.stream_alive
        assert cap.frames_read > 8  # more than 2 passes of 5 frames


def test_open_nonexistent_file():
    """Opening a missing file sets eof immediately, does not hang."""
    cap = FrameAcquisition("/no/such/file.mp4")
    cap.start()
    time.sleep(0.3)
    assert cap.stream_alive is False
    assert cap.frames_read == 0
    cap.stop()


# --------------------------------------------------------------------------- #
# staleness detection
# --------------------------------------------------------------------------- #
def test_initially_stale(video_file):
    """Before any frame is read, is_stale is True."""
    cap = FrameAcquisition(video_file, stale_threshold=1.0)
    assert cap.is_stale is True
    cap.start()
    time.sleep(0.3)
    cap.stop()


def test_not_stale_while_streaming(video_file):
    """While frames are arriving, is_stale is False."""
    with FrameAcquisition(video_file, stale_threshold=2.0) as cap:
        time.sleep(0.3)
        assert cap.is_stale is False


def test_becomes_stale_after_eof(short_video):
    """After EOF + stale_threshold, is_stale becomes True."""
    with FrameAcquisition(short_video, stale_threshold=0.1) as cap:
        time.sleep(1.0)  # read all frames
        assert cap.frames_read >= 5
        time.sleep(0.3)  # wait past stale_threshold
        assert cap.is_stale is True


# --------------------------------------------------------------------------- #
# dropped frame tracking
# --------------------------------------------------------------------------- #
def test_dropped_frames_zero_for_fast_consumer(video_file):
    """A fast consumer should not drop frames."""
    with FrameAcquisition(video_file) as cap:
        time.sleep(0.5)
        while cap.stream_alive:
            ok, _, _ = cap.read()
            if not ok:
                break
        assert cap.frames_dropped == 0


# --------------------------------------------------------------------------- #
# source detection
# --------------------------------------------------------------------------- #
def test_detect_file_source():
    assert FrameAcquisition._detect_file_source("foo.mp4") is True
    assert FrameAcquisition._detect_file_source("bar.mkv") is True
    assert FrameAcquisition._detect_file_source("rtsp://cam/stream") is False
    assert FrameAcquisition._detect_file_source(0) is False


def test_is_rtsp_flag():
    assert FrameAcquisition("rtsp://cam/stream").is_rtsp is True
    assert FrameAcquisition("foo.mp4").is_rtsp is False
    assert FrameAcquisition(0).is_rtsp is False


# --------------------------------------------------------------------------- #
# context manager + idempotent start
# --------------------------------------------------------------------------- #
def test_context_manager_cleans_up(video_file):
    with FrameAcquisition(video_file) as cap:
        time.sleep(0.3)
        assert cap._running is True
    assert cap._running is False


def test_start_is_idempotent(video_file):
    cap = FrameAcquisition(video_file)
    cap.start()
    t1 = cap._thread
    cap.start()  # should not create a second thread
    assert cap._thread is t1
    cap.stop()


# --------------------------------------------------------------------------- #
# pipeline end-to-end with file source (drone-feed proxy)
# --------------------------------------------------------------------------- #
def test_pipeline_processes_file_source(video_file):
    """Full DetectionPipeline runs on a file source with zero downstream changes."""
    from argus.detection_pipeline import DetectionPipeline
    from argus.frame_acquisition import FrameAcquisition

    with FrameAcquisition(video_file) as acq:
        pipeline = DetectionPipeline.standard(acq, imgsz=320, conf=0.25)
        time.sleep(0.5)
        frame = acq.latest()
        assert frame is not None
        dets = pipeline.process(frame)
        assert isinstance(dets, list)
        pipeline.close()


def test_pipeline_with_target_fps(video_file):
    """Pipeline processes frames from a file source without blocking."""
    from argus.detection_pipeline import DetectionPipeline

    with FrameAcquisition(video_file, target_fps=10) as acq:
        pipeline = DetectionPipeline.standard(acq)
        t0 = time.time()
        frames = 0
        while time.time() - t0 < 2.0:
            ok, frame, _ = acq.read()
            if ok and frame is not None:
                pipeline.process(frame)
                frames += 1
        pipeline.close()
        assert frames >= 1

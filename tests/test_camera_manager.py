"""Tests for argus.camera_manager — CameraManager, CameraConfig."""

from __future__ import annotations

import time

import cv2
import numpy as np
import pytest

from argus.alerts import AlertAction, AlertManager, AlertRule
from argus.camera_manager import CameraConfig, CameraManager
from argus.detection import Detection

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


class TestCameraManager:
    def test_add_and_list(self, video_file):
        mgr = CameraManager()
        cfg = CameraConfig(id="cam0", source=video_file, name="test")
        state = mgr.add_camera(cfg, imgsz=320, conf=0.25)
        assert state.running is True
        assert len(mgr.list_cameras()) == 1
        assert mgr.list_cameras()[0].id == "cam0"
        mgr.close()

    def test_get_camera(self, video_file):
        mgr = CameraManager()
        cfg = CameraConfig(id="cam1", source=video_file)
        mgr.add_camera(cfg, imgsz=320, conf=0.25)
        assert mgr.get_camera("cam1") is not None
        assert mgr.get_camera("nope") is None
        mgr.close()

    def test_remove_camera(self, video_file):
        mgr = CameraManager()
        cfg = CameraConfig(id="cam2", source=video_file)
        mgr.add_camera(cfg, imgsz=320, conf=0.25)
        assert len(mgr.list_cameras()) == 1
        mgr.remove_camera("cam2")
        assert len(mgr.list_cameras()) == 0

    def test_remove_nonexistent_raises(self):
        mgr = CameraManager()
        with pytest.raises(KeyError):
            mgr.remove_camera("nope")

    def test_duplicate_id_raises(self, video_file):
        mgr = CameraManager()
        cfg = CameraConfig(id="cam3", source=video_file)
        mgr.add_camera(cfg, imgsz=320, conf=0.25)
        with pytest.raises(KeyError):
            mgr.add_camera(cfg, imgsz=320, conf=0.25)
        mgr.close()

    def test_aggregate_stats(self, video_file):
        mgr = CameraManager()
        cfg = CameraConfig(id="cam4", source=video_file, name="stats_test")
        mgr.add_camera(cfg, imgsz=320, conf=0.25)
        time.sleep(1.0)
        agg = mgr.aggregate_stats()
        assert agg["cameras"] == 1
        assert "cam4" in agg["per_camera"]
        assert agg["per_camera"]["cam4"]["running"] is True
        mgr.close()

    def test_close_all(self, video_file):
        mgr = CameraManager()
        for i in range(3):
            cfg = CameraConfig(id=f"c{i}", source=video_file)
            mgr.add_camera(cfg, imgsz=320, conf=0.25)
        assert len(mgr.list_cameras()) == 3
        mgr.close()
        assert len(mgr.list_cameras()) == 0

    def test_alert_manager_integration(self, video_file):
        am = AlertManager()
        am.add_rule(AlertRule(
            name="test_alert", action=AlertAction.CONSOLE,
            threshold=0.3, cooldown_s=0,
        ))
        mgr = CameraManager(alert_manager=am)
        cfg = CameraConfig(id="cam_alert", source=video_file)
        mgr.add_camera(cfg, imgsz=320, conf=0.25)
        time.sleep(1.0)
        mgr.close()
        # Just verify it ran without crashing; no real faces in random noise

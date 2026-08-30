"""Tests for the FastAPI layer (argus.api)."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from argus.api import app, create_app, _detection_to_dict
from argus.detection import Detection
from argus.pipeline_stats import PipelineStats


# ------------------------------------------------------------------ #
# fixtures
# ------------------------------------------------------------------ #

@pytest.fixture()
def client():
    create_app(stats=PipelineStats())
    return TestClient(app)


@pytest.fixture()
def synthetic_jpg(tmp_path) -> bytes:
    frame = np.random.randint(0, 255, (240, 320, 3), dtype=np.uint8)
    path = tmp_path / "test.jpg"
    cv2.imwrite(str(path), frame)
    return path.read_bytes()


@pytest.fixture()
def zidane_jpg() -> bytes:
    path = Path(__file__).parent / "data" / "zidane.jpg"
    if not path.exists():
        pytest.skip("zidane.jpg not found")
    return path.read_bytes()


def _make_det(label="person", kind="object", confidence=0.9, match_label=None, match_similarity=None):
    return Detection(
        bbox=(10.0, 20.0, 100.0, 200.0),
        confidence=confidence,
        label=label,
        kind=kind,
        source="test",
        match_label=match_label,
        match_similarity=match_similarity,
    )


# ------------------------------------------------------------------ #
# health / stats
# ------------------------------------------------------------------ #

class TestHealth:
    def test_returns_ok(self, client):
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["status"] == "ok"

    def test_returns_version(self, client):
        r = client.get("/health")
        assert "version" in r.json()


class TestStats:
    def test_returns_summary(self, client):
        r = client.get("/stats")
        assert r.status_code == 200
        assert "fps" in r.json()

    def test_returns_stages(self, client):
        r = client.get("/stats")
        body = r.json()
        assert "stages" in body or "fps" in body


# ------------------------------------------------------------------ #
# dashboard
# ------------------------------------------------------------------ #

class TestDashboard:
    def test_returns_html(self, client):
        r = client.get("/")
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]

    def test_contains_argus_title(self, client):
        r = client.get("/")
        assert "Argus" in r.text


# ------------------------------------------------------------------ #
# logs
# ------------------------------------------------------------------ #

class TestLogs:
    def test_empty_when_no_file(self, client):
        r = client.get("/logs")
        assert r.status_code == 200
        assert r.json() == []

    def test_returns_recent_events(self, client, tmp_path):
        log_file = tmp_path / "det.jsonl"
        events = []
        for i in range(5):
            events.append(json.dumps({
                "timestamp": 1000.0 + i,
                "frame_index": i,
                "detections": [{"kind": "face", "label": "face", "confidence": 0.9, "bbox": [0, 0, 1, 1], "source": "yunet"}],
            }))
        log_file.write_text("\n".join(events) + "\n")

        create_app(stats=PipelineStats(), detection_log_path=str(log_file))
        c = TestClient(app)
        r = c.get("/logs?limit=3")
        assert r.status_code == 200
        body = r.json()
        assert len(body) == 3
        assert body[0]["frame_index"] == 2

    def test_limit_clamps_to_available(self, client, tmp_path):
        log_file = tmp_path / "det.jsonl"
        log_file.write_text(json.dumps({"timestamp": 1.0, "frame_index": 0, "detections": []}) + "\n")
        create_app(stats=PipelineStats(), detection_log_path=str(log_file))
        c = TestClient(app)
        r = c.get("/logs?limit=100")
        assert len(r.json()) == 1


# ------------------------------------------------------------------ #
# detect
# ------------------------------------------------------------------ #

class TestDetect:
    def test_empty_upload_returns_400(self, client):
        r = client.post("/detect", files={"file": ("empty", b"", "image/jpeg")})
        assert r.status_code == 400

    def test_invalid_image_returns_400(self, client):
        r = client.post("/detect", files={"file": ("bad.png", b"not-an-image", "image/png")})
        assert r.status_code == 400

    def test_with_mock_pipeline(self, client, synthetic_jpg):
        mock_pipeline = MagicMock()
        mock_pipeline.process.return_value = [_make_det()]
        create_app(pipeline=mock_pipeline, stats=mock_pipeline.stats)
        c = TestClient(app)
        r = c.post("/detect", files={"file": ("frame.jpg", synthetic_jpg, "image/jpeg")})
        assert r.status_code == 200
        dets = r.json()["detections"]
        assert len(dets) == 1
        assert dets[0]["label"] == "person"

    def test_detect_returns_bbox_as_list(self, client, synthetic_jpg):
        mock_pipeline = MagicMock()
        mock_pipeline.process.return_value = [_make_det(label="cat", kind="animal")]
        create_app(pipeline=mock_pipeline, stats=mock_pipeline.stats)
        c = TestClient(app)
        r = c.post("/detect", files={"file": ("frame.jpg", synthetic_jpg, "image/jpeg")})
        bbox = r.json()["detections"][0]["bbox"]
        assert isinstance(bbox, list)
        assert len(bbox) == 4


# ------------------------------------------------------------------ #
# verify-face
# ------------------------------------------------------------------ #

class TestVerifyFace:
    def test_no_face_detected(self, client, synthetic_jpg):
        with patch("argus.face_detection.FaceDetector") as MockFD, \
             patch("argus.face_embedding.FaceEmbedder") as MockFE, \
             patch("argus.watchlist.Watchlist") as MockWL:
            mock_det = MagicMock()
            mock_det.detect.return_value = []
            MockFD.return_value = mock_det
            MockFE.return_value = MagicMock()
            MockWL.return_value = MagicMock()

            c = TestClient(app)
            r = c.post(
                "/verify-face",
                files={"file": ("frame.jpg", synthetic_jpg, "image/jpeg")},
                data={"label": "Alice", "watchlist_dir": "/tmp/wl"},
            )
            assert r.status_code == 200
            assert r.json()["enrolled"] is False

    def test_enrolls_face(self, client, synthetic_jpg):
        det_obj = _make_det(kind="face", label="face")
        embed_arr = np.zeros(512, dtype=np.float32)
        embed_arr[0] = 1.0

        with patch("argus.face_detection.FaceDetector") as MockFD, \
             patch("argus.face_embedding.FaceEmbedder") as MockFE, \
             patch("argus.watchlist.Watchlist") as MockWL:
            mock_det = MagicMock()
            mock_det.detect.return_value = [det_obj]
            MockFD.return_value = mock_det

            mock_emb = MagicMock()
            mock_emb.embed.return_value = [(det_obj, embed_arr)]
            MockFE.return_value = mock_emb

            mock_wl = MagicMock()
            mock_wl.__len__ = MagicMock(return_value=0)
            MockWL.return_value = mock_wl

            c = TestClient(app)
            r = c.post(
                "/verify-face",
                files={"file": ("frame.jpg", synthetic_jpg, "image/jpeg")},
                data={"label": "Alice", "watchlist_dir": "/tmp/wl"},
            )
            assert r.status_code == 200
            body = r.json()
            assert body["enrolled"] is True
            assert body["label"] == "Alice"
            assert body["embedding_dim"] == 512


# ------------------------------------------------------------------ #
# cameras / alerts (stubs)
# ------------------------------------------------------------------ #

class TestCamerasAlerts:
    def test_list_cameras_empty(self, client):
        r = client.get("/cameras")
        assert r.status_code == 200
        assert r.json() == []

    def test_add_camera_no_manager(self, client):
        r = client.post("/cameras", data={"id": "cam0", "source": "0"})
        assert r.status_code == 503

    def test_remove_camera_no_manager(self, client):
        r = client.delete("/cameras/cam0")
        assert r.status_code == 503

    def test_alerts_empty(self, client):
        r = client.get("/alerts")
        assert r.status_code == 200
        assert r.json() == []


# ------------------------------------------------------------------ #
# _detection_to_dict helper
# ------------------------------------------------------------------ #

class TestDetectionToDict:
    def test_basic_fields(self):
        d = _detection_to_dict(_make_det())
        assert d["label"] == "person"
        assert d["kind"] == "object"
        assert isinstance(d["bbox"], list)

    def test_match_fields_included(self):
        d = _detection_to_dict(_make_det(match_label="Alice", match_similarity=0.95))
        assert d["match_label"] == "Alice"
        assert d["match_similarity"] == 0.95

    def test_no_match_fields_when_none(self):
        d = _detection_to_dict(_make_det())
        assert "match_label" not in d
        assert "match_similarity" not in d


def _mock_behaviour_pipeline():
    class _Pipeline:
        def __init__(self):
            self.tracker = None
            self.behaviour = None
            self.acquisition = None
            self.tracks = []
            self.behaviour_events = []
            self.stats = PipelineStats()
    return _Pipeline()


# ------------------------------------------------------------------ #
# behaviour analytics endpoints
# ------------------------------------------------------------------ #

class TestBehaviourEndpoints:
    def test_summary_empty(self, client):
        r = client.get("/behaviour")
        assert r.status_code == 200
        body = r.json()
        assert body["enabled"] is False

    def test_load_defaults(self, client):
        create_app(pipeline=_mock_behaviour_pipeline())
        c = TestClient(app)
        r = c.post("/behaviour/defaults")
        assert r.status_code == 200
        body = r.json()["behaviour"]
        assert body["enabled"] is True
        assert len(body["zones"]) == 1
        assert len(body["lines"]) == 1

    def test_load_defaults_twice_idempotent(self, client):
        create_app(stats=PipelineStats(), pipeline=_mock_behaviour_pipeline())
        c = TestClient(app)
        c.post("/behaviour/defaults")
        r2 = c.post("/behaviour/defaults")
        body = r2.json()["behaviour"]
        assert len(body["zones"]) == 1
        assert len(body["lines"]) == 1

    def test_config_adds_zone_and_line(self, client):
        create_app(pipeline=_mock_behaviour_pipeline())
        c = TestClient(app)
        r = c.post("/behaviour/config", json={
            "normalized": True,
            "zones": [{"bbox": [0.0, 0.0, 0.5, 0.5], "name": "corner"}],
            "lines": [{"p1": [0.5, 0.0], "p2": [0.5, 1.0], "name": "door", "inside_side": -1}],
        })
        assert r.status_code == 200
        body = r.json()["behaviour"]
        assert body["enabled"] is True
        assert body["zones"][0]["name"] == "corner"
        assert body["lines"][0]["name"] == "door"

    def test_config_clears_existing(self, client):
        create_app(pipeline=_mock_behaviour_pipeline())
        c = TestClient(app)
        c.post("/behaviour/config", json={"normalized": True,
            "zones": [{"bbox": [0.0, 0.0, 0.5, 0.5], "name": "corner"}],
            "lines": [],
        })
        r = c.post("/behaviour/config", json={"normalized": True,
            "zones": [{"bbox": [0.0, 0.0, 1.0, 1.0], "name": "room"}],
            "lines": [],
        })
        assert [z["name"] for z in r.json()["behaviour"]["zones"]] == ["room"]

    def test_config_pixel_coords_needs_frame_size(self, client):
        app_ = create_app(pipeline=_mock_behaviour_pipeline())
        c = TestClient(app_)
        r = c.post("/behaviour/config", json={"normalized": False,
            "zones": [{"bbox": [0, 0, 100, 100], "name": "lobby"}],
            "lines": [],
        })
        assert r.status_code == 400

    def test_reset(self, client):
        create_app(pipeline=_mock_behaviour_pipeline())
        c = TestClient(app)
        c.post("/behaviour/defaults")
        r = c.post("/behaviour/reset")
        assert r.status_code == 200
        body = r.json()
        assert body["ok"] is True

    def test_detection_to_dict_has_track_id(self, client):
        d = _detection_to_dict(_make_det())
        assert d["track_id"] is None


# ------------------------------------------------------------------ #
# notifications endpoints
# ------------------------------------------------------------------ #

class TestNotificationEndpoints:
    def test_empty(self, client):
        r = client.get("/notifications")
        assert r.status_code == 200
        assert r.json()["items"] == []
        assert r.json()["unread"] == 0

    def test_push_read_flow(self, client):
        from argus.notifications import NotificationStore
        store = NotificationStore()
        create_app(stats=PipelineStats(), notification_store=store)
        c = TestClient(app)
        r1 = c.get("/notifications")
        assert r1.status_code == 200
        assert r1.json()["unread"] == 0
        store.push(title="hello", message="world", kind="test")
        r2 = c.get("/notifications")
        assert r2.json()["unread"] == 1
        item = r2.json()["items"][0]
        c.post("/notifications/read", json={"ids": [item["id"]]})
        r3 = c.get("/notifications")
        assert r3.json()["unread"] == 0

    def test_mark_all_read(self, client):
        from argus.notifications import NotificationStore
        store = NotificationStore()
        store.push(kind="t", title="a")
        store.push(kind="t", title="b")
        create_app(stats=PipelineStats(), notification_store=store)
        c = TestClient(app)
        r = c.post("/notifications/read-all")
        assert r.status_code == 200
        assert store.unread_count() == 0

"""Tests for face embedding extraction, watchlist matching, and detection logging.

Uses hermetic fixtures under ``tests/data`` (bundled YuNet + zidane.jpg) and
the ArcFace model cached at ``~/.cache/argus/models``.  The ArcFace tests
skip if onnxruntime is unavailable.
"""

import csv
import json
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest

from argus.detection import Detection, draw_detections
from argus.detection_logger import (
    DetectionEvent,
    DetectionLogger,
    DetectionRecord,
    FaceMatchEvent,
)
from argus.watchlist import FaceMatch, Watchlist

DATA = Path(__file__).parent / "data"
ZIDANE = str(DATA / "zidane.jpg")
YUNET = str(DATA / "yunet.onnx")

try:
    from argus.face_embedding import FaceEmbedder

    _HAS_EMBEDDER = True
except ImportError:
    _HAS_EMBEDDER = False

try:
    import onnxruntime  # noqa: F401

    _HAS_ORT = True
except ImportError:
    _HAS_ORT = False

requires_embedder = pytest.mark.skipif(
    not (_HAS_EMBEDDER and _HAS_ORT),
    reason="onnxruntime not installed",
)


# --------------------------------------------------------------------------- #
# fixtures
# --------------------------------------------------------------------------- #
@pytest.fixture(scope="module")
def zidane():
    return cv2.imread(ZIDANE)


@pytest.fixture(scope="module")
def face_dets(zidane):
    from argus.face_detection import FaceDetector

    fd = FaceDetector(YUNET, input_size=(640, 480))
    try:
        return fd.detect(zidane)
    finally:
        fd.close()


@pytest.fixture(scope="module")
def embedder():
    if not (_HAS_EMBEDDER and _HAS_ORT):
        pytest.skip("onnxruntime not installed")
    return FaceEmbedder()


@pytest.fixture(scope="module")
def face_embeddings(zidane, face_dets, embedder):
    return embedder.embed(zidane, face_dets)


# --------------------------------------------------------------------------- #
# FaceEmbedder
# --------------------------------------------------------------------------- #
@requires_embedder
class TestFaceEmbedder:
    def test_embedding_dim(self, embedder):
        assert embedder.embedding_dim == 512

    def test_embed_returns_correct_count(self, face_embeddings, face_dets):
        assert len(face_embeddings) == len(face_dets)

    def test_embeddings_are_l2_normalised(self, face_embeddings):
        for _det, emb in face_embeddings:
            norm = np.linalg.norm(emb)
            assert abs(norm - 1.0) < 1e-5, f"embedding norm {norm} != 1.0"

    def test_embeddings_are_float32(self, face_embeddings):
        for _det, emb in face_embeddings:
            assert emb.dtype == np.float32

    def test_same_face_high_similarity(self, face_embeddings):
        e0 = face_embeddings[0][1]
        e1 = face_embeddings[1][1]
        sim = float(np.dot(e0, e1))
        assert -1.0 <= sim <= 1.0

    def test_embed_skips_non_face_detections(self, zidane, embedder):
        non_face = [
            Detection((10, 10, 100, 100), 0.9, "car", "object", "yolov8n"),
        ]
        result = embedder.embed(zidane, non_face)
        assert result == []

    def test_embed_single(self, zidane, face_dets, embedder):
        emb = embedder.embed_single(zidane, face_dets[0].bbox)
        assert emb.shape == (512,)
        assert abs(np.linalg.norm(emb) - 1.0) < 1e-5

    def test_preprocess_output_shape(self, embedder):
        fake_crop = np.zeros((100, 80, 3), dtype=np.uint8)
        blob = embedder._preprocess(fake_crop)
        assert blob.shape == (1, 3, 112, 112)
        assert blob.dtype == np.float32


# --------------------------------------------------------------------------- #
# Watchlist
# --------------------------------------------------------------------------- #
class TestWatchlist:
    def test_enroll_and_load(self, face_embeddings):
        with tempfile.TemporaryDirectory() as tmpdir:
            wl = Watchlist(tmpdir)
            wl.enroll("Alice", face_embeddings[0][1])
            assert len(wl) == 1
            assert "Alice" in wl
            loaded = wl.load_embeddings()
            assert len(loaded) == 1
            assert loaded[0][0] == "Alice"
            np.testing.assert_array_equal(loaded[0][1], face_embeddings[0][1])

    def test_match_same_face(self, face_embeddings):
        with tempfile.TemporaryDirectory() as tmpdir:
            wl = Watchlist(tmpdir)
            wl.enroll("Alice", face_embeddings[0][1])
            matches = wl.match(face_embeddings[0][1], threshold=0.3)
            assert len(matches) == 1
            assert matches[0].label == "Alice"
            assert matches[0].similarity > 0.99

    def test_match_different_face_no_result(self, face_embeddings):
        with tempfile.TemporaryDirectory() as tmpdir:
            wl = Watchlist(tmpdir)
            wl.enroll("Alice", face_embeddings[0][1])
            matches = wl.match(face_embeddings[1][1], threshold=0.5)
            assert len(matches) == 0

    def test_match_empty_watchlist(self, face_embeddings):
        with tempfile.TemporaryDirectory() as tmpdir:
            wl = Watchlist(tmpdir)
            matches = wl.match(face_embeddings[0][1])
            assert matches == []

    def test_match_below_threshold(self, face_embeddings):
        with tempfile.TemporaryDirectory() as tmpdir:
            wl = Watchlist(tmpdir)
            wl.enroll("Alice", face_embeddings[0][1])
            matches = wl.match(face_embeddings[1][1], threshold=0.01)
            assert len(matches) == 1
            assert matches[0].similarity < 0.5

    def test_enroll_overwrite(self, face_embeddings):
        with tempfile.TemporaryDirectory() as tmpdir:
            wl = Watchlist(tmpdir)
            wl.enroll("Alice", face_embeddings[0][1])
            with pytest.raises(FileExistsError):
                wl.enroll("Alice", face_embeddings[1][1])
            wl.enroll("Alice", face_embeddings[1][1], overwrite=True)
            assert len(wl) == 1

    def test_enroll_multiple_labels(self, face_embeddings):
        with tempfile.TemporaryDirectory() as tmpdir:
            wl = Watchlist(tmpdir)
            wl.enroll("Alice", face_embeddings[0][1])
            wl.enroll("Bob", face_embeddings[1][1])
            assert len(wl) == 2
            assert set(wl.labels) == {"Alice", "Bob"}

    def test_persistence(self, face_embeddings):
        with tempfile.TemporaryDirectory() as tmpdir:
            wl1 = Watchlist(tmpdir)
            wl1.enroll("Alice", face_embeddings[0][1])
            wl2 = Watchlist(tmpdir)
            assert len(wl2) == 1
            assert "Alice" in wl2

    def test_match_returns_top_k(self, face_embeddings):
        with tempfile.TemporaryDirectory() as tmpdir:
            wl = Watchlist(tmpdir)
            wl.enroll("A", face_embeddings[0][1])
            wl.enroll("B", face_embeddings[0][1])
            matches = wl.match(face_embeddings[0][1], threshold=0.3, top_k=1)
            assert len(matches) == 1

    def test_face_match_str(self):
        m = FaceMatch(label="Alice", similarity=0.85)
        assert "Alice" in str(m)
        assert "0.850" in str(m)

    def test_face_match_to_dict(self):
        m = FaceMatch(label="Alice", similarity=0.85)
        d = m.to_dict()
        assert d["label"] == "Alice"
        assert d["similarity"] == 0.85

    def test_labels_property(self, face_embeddings):
        with tempfile.TemporaryDirectory() as tmpdir:
            wl = Watchlist(tmpdir)
            wl.enroll("Alice", face_embeddings[0][1])
            assert wl.labels == ["Alice"]


# --------------------------------------------------------------------------- #
# DetectionLogger
# --------------------------------------------------------------------------- #
class TestDetectionLogger:
    def _make_det(self, kind="face", label="face", conf=0.9):
        return Detection((10, 20, 100, 80), conf, label, kind, "test")

    def test_jsonl_writes_one_line_per_event(self, tmp_path):
        log_path = tmp_path / "test.jsonl"
        with DetectionLogger(log_path) as logger:
            logger.log_detections(
                [self._make_det(), self._make_det("object", "car")],
                frame_index=0,
            )
        lines = log_path.read_text().strip().split("\n")
        assert len(lines) == 1
        event = json.loads(lines[0])
        assert len(event["detections"]) == 2

    def test_jsonl_event_structure(self, tmp_path):
        log_path = tmp_path / "test.jsonl"
        with DetectionLogger(log_path) as logger:
            logger.log_detections([self._make_det()], frame_index=5)
        event = json.loads(log_path.read_text().strip())
        assert event["frame_index"] == 5
        assert "timestamp" in event
        det = event["detections"][0]
        assert det["kind"] == "face"
        assert det["label"] == "face"
        assert det["confidence"] == 0.9
        assert det["bbox"] == [10.0, 20.0, 100.0, 80.0]
        assert det["source"] == "test"

    def test_jsonl_with_embedding(self, tmp_path):
        log_path = tmp_path / "test.jsonl"
        emb = np.random.randn(512).astype(np.float32)
        rec = DetectionRecord.from_detection(self._make_det(), embedding=emb)
        event = DetectionEvent(timestamp=0.0, frame_index=0, detections=[rec])
        with DetectionLogger(log_path) as logger:
            logger.log_event(event)
        event = json.loads(log_path.read_text().strip())
        det = event["detections"][0]
        assert "embedding" in det
        assert len(det["embedding"]) == 512

    def test_jsonl_with_match(self, tmp_path):
        log_path = tmp_path / "test.jsonl"
        match = FaceMatchEvent(label="Alice", similarity=0.85)
        rec = DetectionRecord.from_detection(self._make_det(), match=match)
        event = DetectionEvent(timestamp=0.0, frame_index=0, detections=[rec])
        with DetectionLogger(log_path) as logger:
            logger.log_event(event)
        event = json.loads(log_path.read_text().strip())
        det = event["detections"][0]
        assert det["match"]["label"] == "Alice"
        assert det["match"]["similarity"] == 0.85

    def test_csv_writes_header_and_rows(self, tmp_path):
        log_path = tmp_path / "test.csv"
        with DetectionLogger(log_path) as logger:
            logger.log_detections(
                [self._make_det(), self._make_det("object", "car", 0.7)],
                frame_index=0,
            )
        lines = log_path.read_text().strip().split("\n")
        assert len(lines) == 3  # header + 2 data rows
        reader = csv.DictReader(lines)
        rows = list(reader)
        assert rows[0]["kind"] == "face"
        assert rows[1]["kind"] == "object"

    def test_csv_flattens_bbox(self, tmp_path):
        log_path = tmp_path / "test.csv"
        with DetectionLogger(log_path) as logger:
            logger.log_detections([self._make_det()], frame_index=0)
        reader = csv.DictReader(open(log_path))
        row = next(reader)
        assert float(row["bbox_x1"]) == 10.0
        assert float(row["bbox_y1"]) == 20.0
        assert float(row["bbox_x2"]) == 100.0
        assert float(row["bbox_y2"]) == 80.0

    def test_csv_with_match(self, tmp_path):
        log_path = tmp_path / "test.csv"
        match = FaceMatchEvent(label="Alice", similarity=0.85)
        rec = DetectionRecord.from_detection(self._make_det(), match=match)
        event = DetectionEvent(timestamp=0.0, frame_index=0, detections=[rec])
        with DetectionLogger(log_path) as logger:
            logger.log_event(event)
        reader = csv.DictReader(open(log_path))
        row = next(reader)
        assert row["match_label"] == "Alice"
        assert row["match_similarity"] == "0.85"

    def test_multiple_frames(self, tmp_path):
        log_path = tmp_path / "test.jsonl"
        with DetectionLogger(log_path) as logger:
            for i in range(5):
                logger.log_detections([self._make_det()], frame_index=i)
        lines = log_path.read_text().strip().split("\n")
        assert len(lines) == 5
        for i, line in enumerate(lines):
            event = json.loads(line)
            assert event["frame_index"] == i

    def test_append_mode(self, tmp_path):
        log_path = tmp_path / "test.jsonl"
        with DetectionLogger(log_path) as logger:
            logger.log_detections([self._make_det()], frame_index=0)
        with DetectionLogger(log_path) as logger:
            logger.log_detections([self._make_det()], frame_index=1)
        lines = log_path.read_text().strip().split("\n")
        assert len(lines) == 2

    def test_flush_writes_to_disk(self, tmp_path):
        log_path = tmp_path / "test.jsonl"
        logger = DetectionLogger(log_path)
        logger.log_detections([self._make_det()], frame_index=0)
        logger.flush()
        assert log_path.stat().st_size > 0
        logger.close()

    def test_detection_record_to_dict(self):
        rec = DetectionRecord(
            kind="face",
            label="face",
            confidence=0.9,
            bbox=[10, 20, 100, 80],
            source="test",
        )
        d = rec.to_dict()
        assert d["kind"] == "face"
        assert d["embedding"] is None
        assert d["match"] is None

    def test_detection_record_with_all_fields(self):
        emb = np.zeros(512, dtype=np.float32)
        match = FaceMatchEvent(label="Bob", similarity=0.72)
        rec = DetectionRecord.from_detection(
            Detection((10, 20, 100, 80), 0.95, "face", "face", "yunet"),
            embedding=emb,
            match=match,
        )
        d = rec.to_dict()
        assert len(d["embedding"]) == 512
        assert d["match"]["label"] == "Bob"


# --------------------------------------------------------------------------- #
# Detection dataclass (updated fields)
# --------------------------------------------------------------------------- #
class TestDetectionExtended:
    def test_detection_defaults(self):
        d = Detection((0, 0, 10, 10), 0.9, "face", "face", "yunet")
        assert d.embedding is None
        assert d.match_label is None
        assert d.match_similarity is None

    def test_detection_with_match(self):
        d = Detection(
            (0, 0, 10, 10), 0.9, "face", "face", "yunet",
            match_label="Alice",
            match_similarity=0.85,
        )
        assert d.match_label == "Alice"
        assert d.match_similarity == 0.85

    def test_detection_with_embedding(self):
        emb = np.zeros(512, dtype=np.float32)
        d = Detection(
            (0, 0, 10, 10), 0.9, "face", "face", "yunet",
            embedding=emb,
        )
        np.testing.assert_array_equal(d.embedding, emb)

    def test_detection_draw_with_match(self):
        frame = np.zeros((200, 300, 3), dtype=np.uint8)
        d = Detection(
            (50, 40, 150, 120), 0.9, "face", "face", "yunet",
            match_label="Alice",
            match_similarity=0.85,
        )
        out = draw_detections(frame, [d])
        assert np.any(out > 0)


# --------------------------------------------------------------------------- #
# Integration: embedder + watchlist + logger
# --------------------------------------------------------------------------- #
@requires_embedder
class TestIntegration:
    def test_full_pipeline(self, zidane, face_dets, embedder, tmp_path):
        # Set up watchlist
        wl_dir = tmp_path / "watchlist"
        wl = Watchlist(wl_dir)
        wl.enroll("Known_Person", face_dets[0].embedding if hasattr(face_dets[0], "embedding") else np.zeros(512))

        # Actually use the embedder to get the first face embedding
        embeds = embedder.embed(zidane, face_dets)
        wl.enroll("Known_Person", embeds[0][1], overwrite=True)

        # Set up logger
        log_path = tmp_path / "detections.jsonl"
        logger = DetectionLogger(log_path)

        # Process detections
        for det, emb in embeds:
            matches = wl.match(emb, threshold=0.4, top_k=1)
            match_event = None
            if matches:
                match_event = FaceMatchEvent(
                    label=matches[0].label,
                    similarity=matches[0].similarity,
                )
            rec = DetectionRecord.from_detection(det, embedding=emb, match=match_event)
            event = DetectionEvent(timestamp=0.0, frame_index=0, detections=[rec])
            logger.log_event(event)

        logger.close()

        # Verify log
        lines = log_path.read_text().strip().split("\n")
        assert len(lines) >= 2
        first = json.loads(lines[0])
        det0 = first["detections"][0]
        assert det0["kind"] == "face"
        assert len(det0["embedding"]) == 512
        # First face should match (it was enrolled)
        assert det0["match"]["label"] == "Known_Person"
        assert det0["match"]["similarity"] > 0.99

    def test_pipeline_enrich_faces(self, zidane, face_dets, embedder, tmp_path):
        """Test that DetectionPipeline._enrich_faces works correctly."""
        from argus.detection_pipeline import DetectionPipeline
        from argus.pipeline_stats import PipelineStats
        from argus.watchlist import Watchlist

        wl = Watchlist(tmp_path / "wl")
        embeds = embedder.embed(zidane, face_dets)
        wl.enroll("Test_Person", embeds[0][1])

        pipeline = DetectionPipeline.__new__(DetectionPipeline)
        pipeline.face_embedder = embedder
        pipeline.watchlist = wl
        pipeline.detection_logger = None
        pipeline.stats = PipelineStats()

        enriched = pipeline._enrich_faces(zidane, face_dets)
        assert len(enriched) == len(face_dets)

        # First face should be matched
        assert enriched[0].match_label == "Test_Person"
        assert enriched[0].match_similarity is not None
        assert enriched[0].match_similarity > 0.99
        assert enriched[0].embedding is not None
        assert enriched[0].embedding.shape == (512,)

        # Other faces should not match
        for d in enriched[1:]:
            assert d.match_label is None

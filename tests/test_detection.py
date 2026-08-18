"""Tests for the detection layer: YuNet faces, YOLOv8n objects/animals, and
the combined overlay.

Real-model tests use hermetic fixtures under ``tests/data`` (a photo with two
visible faces, the YuNet ONNX weights, and YOLOv8n weights) so nothing needs
the network. The YOLO test skips if ``tests/data/yolov8n.pt`` is missing.
"""

import numpy as np
import pytest

from argus.detection import (
    Detection,
    Detector,
    draw_detections,
    detections_by_kind,
)
from argus.face_detection import FaceDetector
from argus.object_detection import ObjectDetector

DATA = __import__("pathlib").Path(__file__).parent / "data"
ZIDANE = str(DATA / "zidane.jpg")
YUNET = str(DATA / "yunet.onnx")
YOLO8N = str(DATA / "yolov8n.pt")


@pytest.fixture(scope="module")
def zidane():
    import cv2

    return cv2.imread(ZIDANE)


# --------------------------------------------------------------------------- #
# Detection value + overlay (no models needed)
# --------------------------------------------------------------------------- #
def test_detection_xyxy_rounds_to_int():
    d = Detection((10.4, 20.6, 210.2, 99.9), 0.9, "face", "face", "yunet")
    assert d.xyxy == (10, 21, 210, 100)
    assert d.confidence == 0.9
    assert d.label == "face"


def test_draw_detections_returns_copy_and_draws_boxes():
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    dets = [
        Detection((50, 40, 150, 120), 0.9, "face", "face", "yunet"),
        Detection((0, 0, 180, 180), 0.8, "dog", "animal", "yolov8n"),
        Detection((-5, -5, 20, 20), 0.5, "car", "object", "yolov8n"),
    ]
    out = draw_detections(frame, dets)
    assert out is not frame
    assert out.shape == frame.shape
    # clipped box does not paint outside the canvas
    assert not np.any(out[:, 200:] > 0)


def test_draw_detections_inplace_when_copy_false():
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    draw_detections(frame, [Detection((10, 10, 40, 40), 0.9, "a", "face", "x")], copy=False)
    assert np.any(frame > 0)


def test_detections_by_kind_counts():
    dets = [
        Detection((0, 0, 1, 1), 0.9, "face", "face", "a"),
        Detection((0, 0, 1, 1), 0.9, "dog", "animal", "b"),
        Detection((0, 0, 1, 1), 0.9, "car", "object", "b"),
    ]
    assert detections_by_kind(dets) == {"face": 1, "animal": 1, "object": 1}


def test_detector_is_abstract():
    with pytest.raises(TypeError):
        Detector()  # type: ignore[abstract]


# --------------------------------------------------------------------------- #
# FaceDetector (hermetic: bundled YuNet + zidane.jpg)
# --------------------------------------------------------------------------- #
def test_face_detector_finds_faces_in_zidane(zidane):
    detector = FaceDetector(YUNET, input_size=(640, 480))
    try:
        dets = detector.detect(zidane)
    finally:
        detector.close()
    assert len(dets) >= 2
    for d in dets:
        assert d.kind == "face"
        assert d.label == "face"
        assert d.source == "yunet"
        assert 0.0 < d.confidence <= 1.0
        x1, y1, x2, y2 = d.xyxy
        assert x2 > x1 and y2 > y1
        assert x1 >= 0 and y1 >= 0 and x2 <= zidane.shape[1] and y2 <= zidane.shape[0]


def test_face_detector_empty_on_noise():
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
    detector = FaceDetector(YUNET, input_size=(320, 240), score_threshold=0.9)
    try:
        assert detector.detect(frame) == []
    finally:
        detector.close()


def test_face_detector_resizes_back_to_source_coords(zidane):
    detector = FaceDetector(YUNET, input_size=(160, 120))  # smaller input size
    try:
        dets = detector.detect(zidane)
    finally:
        detector.close()
    assert len(dets) >= 1
    for d in dets:
        x1, y1, x2, y2 = d.xyxy
        assert 0 <= x1 < x2 <= zidane.shape[1]
        assert 0 <= y1 < y2 <= zidane.shape[0]


# --------------------------------------------------------------------------- #
# ObjectDetector (skips if yolov8n weights are absent)
# --------------------------------------------------------------------------- #
def test_object_detector_finds_persons_in_zidane(zidane):
    if not (DATA / "yolov8n.pt").is_file():
        pytest.skip("yolov8n.pt not available")
    detector = ObjectDetector(YOLO8N, imgsz=320, conf=0.25)
    try:
        dets = detector.detect(zidane)
    finally:
        detector.close()
    assert len(dets) >= 1
    assert any(d.label == "person" and d.kind == "object" for d in dets)


def test_animal_classification_mapping():
    detector = ObjectDetector(YOLO8N, imgsz=320)
    try:
        assert detector._kind_for(14) == "animal"   # bird
        assert detector._kind_for(15) == "animal"   # cat
        assert detector._kind_for(0) == "object"    # person
        assert detector._kind_for(2) == "object"    # car
    finally:
        detector.close()


def test_animal_only_mode_filters_objects():
    detector = ObjectDetector(YOLO8N, imgsz=320, animal_only=True, include_person=False)
    try:
        assert detector._kind_for(15) == "animal"
        assert detector._kind_for(0) == ""       # person filtered out
        assert detector._kind_for(2) == ""       # car filtered out
    finally:
        detector.close()

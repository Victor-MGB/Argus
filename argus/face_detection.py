"""Face detection with OpenCV's DNN-based YuNet model.

YuNet is a lightweight (232 KB) ONNX face detector distributed via the
opencv_zoo project. It runs through the plain ``cv2`` DNN backend, so no
extra dependency beyond opencv-python is required and it is fast enough to
run on every captured frame even on modest hardware.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np

from .detection import Detection, Detector, KIND_FACE, Frame, CATEGORY_PERSON
from .models import yunet_model_path

Faces = Union[Optional[np.ndarray], Tuple[int, Optional[np.ndarray]]]


class FaceDetector(Detector):
    """YOLOv8n-free face detector backed by the YuNet ONNX DNN model.

    Parameters
    ----------
    model_path
        Path to ``face_detection_yunet_2023mar.onnx``. Defaults to the shared
        Argus model cache (downloaded on first use).
    input_size
        ``(width, height)`` the model runs at. Frames are resized to this
        before inference and boxes are scaled back to source coordinates.
    score_threshold, nms_threshold, top_k
        YuNet confidence / NMS parameters.
    """

    name = "yunet"
    kind = KIND_FACE

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        input_size: Tuple[int, int] = (320, 240),
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
    ) -> None:
        if model_path is None:
            model_path = yunet_model_path()
        self.model_path = Path(model_path)
        self.input_size = input_size
        self._detector = cv2.FaceDetectorYN.create(
            str(self.model_path),
            "",
            input_size,
            score_threshold=score_threshold,
            nms_threshold=nms_threshold,
            top_k=top_k,
        )

    def detect(self, frame: Frame) -> List[Detection]:
        h, w = frame.shape[:2]
        if (w, h) != self.input_size:
            resized = cv2.resize(frame, self.input_size)
        else:
            resized = frame

        raw = self._detector.detect(resized)
        faces = raw[1] if isinstance(raw, tuple) else raw
        if faces is None or len(faces) == 0:
            return []

        sx, sy = w / self.input_size[0], h / self.input_size[1]
        out: List[Detection] = []
        for face in faces:
            x, y, fw, fh, score = float(face[0]), float(face[1]), float(face[2]), float(face[3]), float(face[14])
            bbox = (x * sx, y * sy, (x + fw) * sx, (y + fh) * sy)
            out.append(
                Detection(
                    bbox=bbox,
                    confidence=score,
                    label="face",
                    kind=KIND_FACE,
                    source=self.name,
                    category=CATEGORY_PERSON,
                )
            )
        return out

    def close(self) -> None:
        self._detector = None  # type: ignore[assignment]

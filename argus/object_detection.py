"""Object / animal detection with Ultralytics YOLOv8n.

Runs the small YOLOv8n model on CPU/GPU and maps COCO predictions into
``Detection`` records. Animal classes (COCO 14-23) are tagged with the
``animal`` kind, everything else with ``object``, so the overlay can colour
them distinctly. An ``animal_only`` mode restricts output to just animals
(optionally plus ``person``).
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Union

import numpy as np

from .detection import (
    ANIMAL_CLASSES,
    Detection,
    Detector,
    KIND_ANIMAL,
    KIND_OBJECT,
    Frame,
    categorize_detection,
)
from .models import yolo8n_model_path


class ObjectDetector(Detector):
    """YOLOv8n object/animal detector wrapping ``ultralytics.YOLO``.

    Parameters
    ----------
    model_path
        Path to ``yolov8n.pt``. Defaults to the shared Argus model cache
        (downloaded on first use).
    imgsz
        Inference resolution (square edge). Lower values are faster but less
        accurate; 320 is a good default for the live feed.
    conf
        Confidence threshold for a prediction to be kept.
    animal_only
        If True, only animal detections are returned (optionally plus
        ``person`` when ``include_person`` is set).
    include_person
        Only consulted when ``animal_only`` is True: keep ``person`` boxes.
    device
        Torch device string, e.g. ``"cpu"`` or ``"0"`` / ``"cuda"``.
    """

    name = "yolov8n"
    kind = KIND_OBJECT

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        imgsz: int = 320,
        conf: float = 0.25,
        animal_only: bool = False,
        include_person: bool = True,
        device: str = "cpu",
    ) -> None:
        from ultralytics import YOLO  # deferred: heavyweight import

        if model_path is None:
            model_path = yolo8n_model_path()
        self.model_path = Path(model_path)
        self.imgsz = imgsz
        self.conf = conf
        self.animal_only = animal_only
        self.include_person = include_person
        self.device = device
        self._model = YOLO(str(self.model_path))

    def _kind_for(self, class_id: int) -> str:
        if self.animal_only:
            if class_id in ANIMAL_CLASSES:
                return KIND_ANIMAL
            if self.include_person and class_id == 0:
                return KIND_OBJECT
            return ""  # filtered out
        return KIND_ANIMAL if class_id in ANIMAL_CLASSES else KIND_OBJECT

    def detect(self, frame: Frame) -> List[Detection]:
        result = self._model.predict(
            frame,
            imgsz=self.imgsz,
            conf=self.conf,
            device=self.device,
            verbose=False,
        )[0]
        names = result.names
        boxes = result.boxes
        if boxes is None or len(boxes) == 0:
            return []

        out: List[Detection] = []
        for box in boxes:
            class_id = int(box.cls[0])
            kind = self._kind_for(class_id)
            if not kind:
                continue
            x1, y1, x2, y2 = (float(v) for v in box.xyxy[0])
            label = str(names[class_id])
            category = categorize_detection(class_id, label)
            out.append(
                Detection(
                    bbox=(x1, y1, x2, y2),
                    confidence=float(box.conf[0]),
                    label=label,
                    kind=kind,
                    source=self.name,
                    category=category,
                )
            )
        return out

    def close(self) -> None:
        self._model = None  # type: ignore[assignment]

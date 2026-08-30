"""Shared detection types, detector interface and bounding-box overlay."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np

Frame = np.ndarray

KIND_FACE = "face"
KIND_OBJECT = "object"
KIND_ANIMAL = "animal"

# BGR colors per detection kind for the overlay.
COLOR_BY_KIND: Mapping[str, Tuple[int, int, int]] = {
    KIND_FACE: (0, 255, 0),
    KIND_OBJECT: (0, 0, 255),
    KIND_ANIMAL: (0, 165, 255),
}
DEFAULT_COLOR = (255, 255, 255)

# COCO class ids (YOLOv8) that correspond to animals.
ANIMAL_CLASSES = frozenset(range(14, 24))  # bird, cat, dog, horse, sheep, cow,
# elephant, bear, zebra, giraffe

# Smart categories for threat-aware surveillance
CATEGORY_PERSON = "person"
CATEGORY_ANIMAL = "animal"
CATEGORY_VEHICLE = "vehicle"
CATEGORY_WEAPON = "weapon"
CATEGORY_SUSPICIOUS = "suspicious"
CATEGORY_OBJECT = "object"

# COCO class IDs for vehicles
VEHICLE_CLASSES = frozenset({1, 2, 3, 4, 5, 6, 7, 8})  # bicycle, car, motorcycle, airplane, bus, train, truck, boat

# COCO class IDs that could indicate weapons or threats
WEAPON_CLASSES = frozenset({39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50})
# bottle, wine glass, cup, fork, knife, spoon, bowl, banana, apple, sandwich, orange, broccoli
# Note: knife (43) is the primary threat; others are contextual

# Suspicious items (backpack, handbag, suitcase near restricted areas)
SUSPICIOUS_CLASSES = frozenset({24, 25, 26, 27, 28, 29, 30, 31, 32})
# backpack, umbrella, handbag, tie, suitcase, frisbee, skis, snowboard, sports ball

# Human-readable category labels
CATEGORY_LABELS = {
    CATEGORY_PERSON: "PERSON",
    CATEGORY_ANIMAL: "ANIMAL",
    CATEGORY_VEHICLE: "VEHICLE",
    CATEGORY_WEAPON: "WEAPON",
    CATEGORY_SUSPICIOUS: "SUSPICIOUS",
    CATEGORY_OBJECT: "OBJECT",
}

# Threat level colors (BGR for OpenCV)
THREAT_COLORS = {
    "none": (200, 200, 200),      # gray
    "low": (0, 200, 0),           # green
    "medium": (0, 165, 255),      # orange
    "high": (0, 0, 255),          # red
    "critical": (0, 0, 150),      # dark red
}


@dataclass(frozen=True)
class Detection:
    """A single bounding-box detection, in source-frame pixel coordinates.

    ``bbox`` is ``(x1, y1, x2, y2)`` (top-left, bottom-right, exclusive-ish).

    Optional fields ``embedding`` and ``match_label`` / ``match_similarity``
    are populated downstream by the face embedder and watchlist matcher.
    """

    bbox: Tuple[float, float, float, float]
    confidence: float
    label: str
    kind: str
    source: str
    embedding: Optional[np.ndarray] = field(default=None, repr=False, compare=False)
    match_label: Optional[str] = field(default=None)
    match_similarity: Optional[float] = field(default=None)
    track_id: Optional[int] = field(default=None, compare=False)
    category: str = field(default=CATEGORY_OBJECT)
    threat_level: str = field(default="none")
    threat_reason: str = field(default="")

    @property
    def xyxy(self) -> Tuple[int, int, int, int]:
        return (
            int(round(self.bbox[0])),
            int(round(self.bbox[1])),
            int(round(self.bbox[2])),
            int(round(self.bbox[3])),
        )


class Detector(ABC):
    """Base class for detectors that turn a frame into a list of Detection."""

    name: str = "detector"
    kind: str = KIND_OBJECT

    @abstractmethod
    def detect(self, frame: Frame) -> List[Detection]:
        """Run inference on ``frame`` and return zero or more detections."""

    def close(self) -> None:
        """Release any held resources. Default: no-op."""


def draw_detections(
    frame: Frame,
    detections: Sequence[Detection],
    *,
    copy: bool = True,
    thickness: int = 2,
) -> Frame:
    """Return ``frame`` with all detections drawn as labeled boxes.

    Each box uses the colour matching its ``kind`` and carries a label of the
    form ``kind:label conf``. Out-of-bounds boxes are clipped to the frame.
    """
    out = frame.copy() if copy else frame
    h, w = out.shape[:2]
    for det in detections:
        x1, y1, x2, y2 = det.xyxy
        x1 = min(max(x1, 0), w - 1)
        y1 = min(max(y1, 0), h - 1)
        x2 = min(max(x2, 0), w - 1)
        y2 = min(max(y2, 0), h - 1)
        if x2 <= x1 or y2 <= y1:
            continue
        color = COLOR_BY_KIND.get(det.kind, DEFAULT_COLOR)
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)

        text = f"{det.kind}:{det.label} {det.confidence:.2f}"
        if det.match_label is not None:
            text += f" [{det.match_label} {det.match_similarity:.2f}]"
        if det.track_id is not None:
            text += f" #{det.track_id}"
        (tw, th), baseline = cv2.getTextSize(
            text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
        )
        y_top = max(0, y1 - th - baseline - 4)
        cv2.rectangle(
            out,
            (x1, y_top),
            (min(x1 + tw + 4, w - 1), y1),
            color,
            -1,
        )
        cv2.putText(
            out,
            text,
            (x1 + 2, y1 - baseline - 2),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    return out


def detections_by_kind(
    detections: Sequence[Detection],
) -> Mapping[str, int]:
    """Count detections per kind, e.g. ``{"face": 2, "animal": 1}``."""
    counts = {}
    for det in detections:
        counts[det.kind] = counts.get(det.kind, 0) + 1
    return counts


def categorize_detection(class_id: int, label: str) -> str:
    """Assign a smart category to a COCO class ID."""
    if class_id == 0:
        return CATEGORY_PERSON
    if class_id in ANIMAL_CLASSES:
        return CATEGORY_ANIMAL
    if class_id in VEHICLE_CLASSES:
        return CATEGORY_VEHICLE
    if class_id == 43:  # knife
        return CATEGORY_WEAPON
    if class_id in SUSPICIOUS_CLASSES:
        return CATEGORY_SUSPICIOUS
    return CATEGORY_OBJECT


def assess_threat(detections: Sequence[Detection]) -> Tuple[str, str]:
    """Assess overall threat level from a set of detections.

    Returns (threat_level, reason) tuple.
    """
    categories = [d.category for d in detections]
    labels = [d.label.lower() for d in detections]
    confidences = {d.label.lower(): d.confidence for d in detections}

    # Critical: weapons detected with high confidence
    if CATEGORY_WEAPON in categories:
        knife_conf = confidences.get("knife", 0)
        if knife_conf > 0.7:
            return "critical", f"weapon detected (knife: {knife_conf:.0%} confidence)"
        return "high", "weapon detected"

    # High: multiple people + suspicious items
    person_count = categories.count(CATEGORY_PERSON)
    if person_count >= 3 and CATEGORY_SUSPICIOUS in categories:
        return "high", f"{person_count} persons with suspicious items"

    # Medium: many people or unmatched faces
    if person_count >= 5:
        return "medium", f"large group detected ({person_count} persons)"

    # Check for unmatched faces (unknown persons)
    unmatched = [d for d in detections if d.kind == "face" and d.match_label is None]
    if len(unmatched) >= 2:
        return "medium", f"{len(unmatched)} unknown faces detected"

    # Low: vehicles or animals
    if CATEGORY_VEHICLE in categories:
        return "low", "vehicles detected"
    if CATEGORY_ANIMAL in categories:
        return "low", "animals detected"

    return "none", "no significant activity"

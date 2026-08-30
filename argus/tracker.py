"""Lightweight IoU-based multi-object tracking (SORT style).

Maintains persistent identities for detections across frames so downstream
analytics (dwell / loitering, line-crossing footfall, occupancy) can reason
about *objects over time* rather than per-frame boxes.

Based on the classic SORT association approach (greedy IoU matching with
age-based dropout), implemented with pure NumPy — no scipy/filterpy needed.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple

from .detection import Detection

BBox = Tuple[float, float, float, float]


@dataclass
class Track:
    """A persistent identity associated with a moving detection.

    ``bbox`` is always the most recent observation in pixel coordinates
    ``(x1, y1, x2, y2)``. ``missed`` counts consecutive frames with no
    observation; tracks are dropped once ``missed > max_age``.
    """

    id: int
    bbox: BBox
    label: str
    kind: str
    confidence: float
    source: str = ""
    first_seen: float = 0.0
    last_seen: float = 0.0
    hits: int = 1
    missed: int = 0
    age: int = 1

    @property
    def centre(self) -> Tuple[float, float]:
        return ((self.bbox[0] + self.bbox[2]) / 2.0, (self.bbox[1] + self.bbox[3]) / 2.0)

    def to_dict(self) -> Dict[str, object]:
        d: Dict[str, object] = {
            "id": self.id,
            "bbox": list(self.bbox),
            "label": self.label,
            "kind": self.kind,
            "confidence": round(self.confidence, 4),
            "source": self.source,
            "hits": self.hits,
            "missed": self.missed,
            "age": self.age,
        }
        if self.first_seen:
            d["first_seen"] = round(self.first_seen, 3)
        if self.last_seen:
            d["last_seen"] = round(self.last_seen, 3)
        return d


def iou(a: BBox, b: BBox) -> float:
    """Intersection-over-union of two pixel bboxes."""
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def attach_track_ids(
    detections: Sequence[Detection],
    tracks: Sequence[Track],
    iou_threshold: float = 0.3,
) -> List[Detection]:
    """Return copies of ``detections`` carrying the best-matching ``track_id``.

    Each detection is paired with the track whose bbox has the highest IoU
    (above ``iou_threshold``); unmatched detections keep ``track_id=None``.
    """
    out: List[Detection] = []
    for det in detections:
        best: Optional[Track] = None
        best_iou = 0.0
        for trk in tracks:
            score = iou(det.bbox, trk.bbox)
            if score > best_iou:
                best_iou = score
                best = trk
        tid = best.id if (best is not None and best_iou >= iou_threshold) else None
        out.append(replace(det, track_id=tid))
    return out


class SORTTracker:
    """Greedy-IoU multi-object tracker.

    Parameters
    ----------
    max_age
        Frames a track survives with no matching detection before being dropped.
    min_hits
        Minimum observations before a track is returned as active (kills
        one-shot false positives).
    iou_threshold
        Minimum IoU for a detection to be considered the same target.
    """

    def __init__(
        self,
        max_age: int = 30,
        min_hits: int = 1,
        iou_threshold: float = 0.3,
    ) -> None:
        self.max_age = max_age
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self._tracks: Dict[int, Track] = {}
        self._next_id = 1

    # ------------------------------------------------------------------ #
    # main entry
    # ------------------------------------------------------------------ #
    def update(
        self,
        detections: Sequence[Detection],
        ts: Optional[float] = None,
    ) -> List[Track]:
        """Update tracks with the latest frame's detections.

        Returns the list of *active* tracks (satisfying ``min_hits`` and not
        expired). Expired candidate tracks are pruned internally.
        """
        now = ts if ts is not None else time.time()
        matched, unmatched_dets = self._match(detections)

        # update matched tracks
        for tid, det_idx in matched.items():
            det = detections[det_idx]
            trk = self._tracks[tid]
            trk.bbox = det.bbox
            trk.label = det.label
            trk.kind = det.kind
            trk.confidence = det.confidence
            trk.source = det.source
            trk.last_seen = now
            trk.hits += 1
            trk.missed = 0
            trk.age += 1

        # age unmatched tracks
        matched_ids = set(matched)
        for tid, trk in self._tracks.items():
            if tid in matched_ids:
                continue
            trk.missed += 1
            trk.age += 1

        # spawn tracks for unmatched detections
        for det_idx in unmatched_dets:
            det = detections[det_idx]
            trk = Track(
                id=self._next_id,
                bbox=det.bbox,
                label=det.label,
                kind=det.kind,
                confidence=det.confidence,
                source=det.source,
                first_seen=now,
                last_seen=now,
            )
            self._tracks[trk.id] = trk
            self._next_id += 1

        # prune expired candidates
        for tid in [tid for tid, trk in self._tracks.items() if trk.missed > self.max_age]:
            del self._tracks[tid]

        return self.active_tracks()

    def _match(self, detections: Sequence[Detection]) -> Tuple[Dict[int, int], List[int]]:
        """Greedy IoU assignment between candidate tracks and detections.

        Returns ``(matched, unmatched_det_idxs)`` where ``matched`` maps a
        track id to a detection index.
        """
        candidates = [trk for trk in self._tracks.values() if trk.missed <= self.max_age]
        # build (iou, track, det_idx) list, descending IoU
        pairs: List[Tuple[float, int, int]] = []
        for trk in candidates:
            for idx, det in enumerate(detections):
                score = iou(trk.bbox, det.bbox)
                if score >= self.iou_threshold:
                    pairs.append((score, trk.id, idx))
        pairs.sort(key=lambda p: p[0], reverse=True)

        matched: Dict[int, int] = {}
        used_dets: set[int] = set()
        for score, tid, didx in pairs:
            if tid in matched or didx in used_dets:
                continue
            matched[tid] = didx
            used_dets.add(didx)

        unmatched = [i for i in range(len(detections)) if i not in used_dets]
        return matched, unmatched

    # ------------------------------------------------------------------ #
    # queries
    # ------------------------------------------------------------------ #
    def active_tracks(self) -> List[Track]:
        """Current tracks that have met ``min_hits``."""
        return [
            trk for trk in self._tracks.values()
            if trk.hits >= self.min_hits and trk.missed <= self.max_age
        ]

    def reset(self) -> None:
        self._tracks.clear()
        self._next_id = 1
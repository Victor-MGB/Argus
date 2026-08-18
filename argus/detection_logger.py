"""Structured detection logger: persist every detection event as JSONL or CSV.

The logger captures the complete record a downstream tracker would consume:
timestamp, frame number, detector kind, label, confidence, bounding box,
and (for faces) the embedding vector plus any watchlist match.  Two output
formats are supported — JSONL (one JSON object per line, recommended) and
CSV (one row per detection, flattened).
"""

from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import asdict, dataclass, field
from io import TextIOWrapper
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np

from .detection import Detection

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# serialisable event types
# ------------------------------------------------------------------ #
@dataclass
class FaceMatchEvent:
    """Lightweight serialisable representation of a watchlist match."""

    label: str
    similarity: float

    def to_dict(self) -> Dict[str, Any]:
        return {"label": self.label, "similarity": round(self.similarity, 4)}


@dataclass
class DetectionRecord:
    """A single detection event flattened for serialisation."""

    kind: str
    label: str
    confidence: float
    bbox: List[float]
    source: str
    embedding: Optional[List[float]] = None
    match: Optional[FaceMatchEvent] = None

    @classmethod
    def from_detection(
        cls,
        det: Detection,
        embedding: Optional[np.ndarray] = None,
        match: Optional[FaceMatchEvent] = None,
    ) -> "DetectionRecord":
        return cls(
            kind=det.kind,
            label=det.label,
            confidence=round(det.confidence, 4),
            bbox=[round(v, 2) for v in det.bbox],
            source=det.source,
            embedding=[round(float(v), 6) for v in embedding.tolist()] if embedding is not None else None,
            match=match,
        )

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "kind": self.kind,
            "label": self.label,
            "confidence": self.confidence,
            "bbox": self.bbox,
            "source": self.source,
            "embedding": self.embedding,
            "match": self.match.to_dict() if self.match is not None else None,
        }
        return d


@dataclass
class DetectionEvent:
    """Top-level serialisation unit — one frame's worth of detections."""

    timestamp: float
    frame_index: int
    detections: List[DetectionRecord] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "frame_index": self.frame_index,
            "detections": [d.to_dict() for d in self.detections],
        }


# ------------------------------------------------------------------ #
# logger
# ------------------------------------------------------------------ #
_CSV_FIELDS = [
    "timestamp",
    "frame_index",
    "kind",
    "label",
    "confidence",
    "bbox_x1",
    "bbox_y1",
    "bbox_x2",
    "bbox_y2",
    "source",
    "match_label",
    "match_similarity",
]


class DetectionLogger:
    """Append detection events to a JSONL or CSV file.

    Parameters
    ----------
    path
        Output file path.  The format is inferred from the extension
        (``.jsonl`` / ``.json`` for newline-delimited JSON, ``.csv`` for
        CSV).  Defaults to ``.jsonl`` when no extension is given.
    """

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

        suffix = self.path.suffix.lower()
        self._format = "csv" if suffix == ".csv" else "jsonl"

        self._fh: TextIOWrapper = open(self.path, "a", newline="")
        self._csv_writer: Optional[csv.DictWriter] = None
        if self._format == "csv":
            self._csv_writer = csv.DictWriter(self._fh, fieldnames=_CSV_FIELDS)
            # write header only when file is empty
            if self.path.stat().st_size == 0:
                self._csv_writer.writeheader()

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    def log_event(self, event: DetectionEvent) -> None:
        """Write a complete frame event (all its detections) to disk."""
        if self._format == "jsonl":
            self._write_jsonl(event)
        else:
            self._write_csv(event)

    def log_detections(
        self,
        detections: Sequence[Detection],
        *,
        frame_index: int,
        timestamp: Optional[float] = None,
        embeddings: Optional[Dict[int, np.ndarray]] = None,
        matches: Optional[Dict[int, FaceMatchEvent]] = None,
    ) -> None:
        """Convenience wrapper — build the event from raw arguments."""
        ts = timestamp if timestamp is not None else time.time()
        embeddings = embeddings or {}
        matches = matches or {}
        records = [
            DetectionRecord.from_detection(
                det,
                embedding=embeddings.get(i),
                match=matches.get(i),
            )
            for i, det in enumerate(detections)
        ]
        self.log_event(DetectionEvent(timestamp=ts, frame_index=frame_index, detections=records))

    def flush(self) -> None:
        """Force buffered writes to disk."""
        self._fh.flush()

    def close(self) -> None:
        """Flush and close the underlying file handle."""
        self._fh.flush()
        self._fh.close()

    def __enter__(self) -> "DetectionLogger":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------
    # internal writers
    # ------------------------------------------------------------------
    def _write_jsonl(self, event: DetectionEvent) -> None:
        line = json.dumps(event.to_dict())
        self._fh.write(line + "\n")
        self._fh.flush()

    def _write_csv(self, event: DetectionEvent) -> None:
        assert self._csv_writer is not None
        for rec in event.detections:
            row: Dict[str, Any] = {
                "timestamp": event.timestamp,
                "frame_index": event.frame_index,
                "kind": rec.kind,
                "label": rec.label,
                "confidence": rec.confidence,
                "source": rec.source,
            }
            if rec.bbox and len(rec.bbox) == 4:
                row["bbox_x1"] = rec.bbox[0]
                row["bbox_y1"] = rec.bbox[1]
                row["bbox_x2"] = rec.bbox[2]
                row["bbox_y2"] = rec.bbox[3]
            if rec.match is not None:
                row["match_label"] = rec.match.label
                row["match_similarity"] = rec.match.similarity
            self._csv_writer.writerow(row)
        self._fh.flush()

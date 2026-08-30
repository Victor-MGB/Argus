"""Behaviour analytics over tracked objects — dwell, loitering, footfall.

This module turns raw tracks from :class:`~argus.tracker.SORTTracker` into the
behavioural signals that argus's "video intelligence" story is built on:

* **Loitering / dwell** — an object staying inside a :class:`Zone` (from
  :mod:`argus.alerts`) longer than ``dwell_threshold_s`` seconds.
* **Line crossing / footfall** — an object crossing a :class:`CrossingLine`
  (a door, gate or aisle), counted per direction with a running occupancy.

Every emitted :class:`BehaviourEvent` can be routed to a
:class:`~argus.notifications.NotificationStore` for the dashboard bell.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .alerts import Zone
from .tracker import Track

NormPt = Tuple[float, float]  # normalised coordinates [0, 1]


@dataclass
class CrossingLine:
    """A line in normalised coordinates that tracks cross to trigger footfall.

    ``p1`` and ``p2`` are normalised ``(x, y)`` endpoints. ``inside_side``
    (+1 or -1) selects which side of the line is treated as "inside": a track
    moving *onto* that side counts as ``in``, moving *off* it counts as ``out``.
    """

    p1: NormPt
    p2: NormPt
    name: str = ""
    inside_side: int = -1

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "p1": list(self.p1),
            "p2": list(self.p2),
            "inside_side": self.inside_side,
        }
        if self.name:
            d["name"] = self.name
        return d


@dataclass
class BehaviourEvent:
    """A single behavioural signal (dwell/loitering or a line crossing)."""

    timestamp: float
    kind: str  # "loitering" | "crossing"
    track_id: int
    label: str
    zone_name: str = ""
    line_name: str = ""
    direction: str = ""  # "in" | "out" for crossings
    dwell_s: float = 0.0
    footfall_in: int = 0
    footfall_out: int = 0
    occupancy: int = 0
    active_loiterers: int = 0
    position: Optional[Tuple[float, float]] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "timestamp": round(self.timestamp, 3),
            "kind": self.kind,
            "track_id": self.track_id,
            "label": self.label,
        }
        if self.zone_name:
            d["zone_name"] = self.zone_name
        if self.line_name:
            d["line_name"] = self.line_name
        if self.direction:
            d["direction"] = self.direction
        d["footfall_in"] = self.footfall_in
        d["footfall_out"] = self.footfall_out
        d["occupancy"] = self.occupancy
        d["active_loiterers"] = self.active_loiterers
        if self.dwell_s:
            d["dwell_s"] = round(self.dwell_s, 1)
        if self.position is not None:
            d["position"] = [round(self.position[0], 4), round(self.position[1], 4)]
        return d


def _line_side(line: CrossingLine, cx: float, cy: float) -> int:
    """Oriented side of ``(cx, cy)`` relative to the crossing line."""
    (x1, y1) = line.p1
    (x2, y2) = line.p2
    v = (x2 - x1) * (cy - y1) - (y2 - y1) * (cx - x1)
    return 1 if v > 0 else (-1 if v < 0 else 0)


class BehaviourAnalytics:
    """Detect loitering and line-crossing behaviour from tracked objects.

    Parameters
    ----------
    dwell_zones
        List of :class:`Zone` (normalised) where loitering is measured.
    lines
        List of :class:`CrossingLine` where footfall is counted.
    dwell_threshold_s
        Seconds inside a zone before a ``loitering`` event fires.
    cooldown_s
        Minimum seconds before the same (track, zone) may fire again.
    min_hits
        A track must have this many observations before behaviour is evaluated.
    notification_store
        Optional :class:`~argus.notifications.NotificationStore` to route
        emitted events to the dashboard notification centre.
    """

    def __init__(
        self,
        dwell_zones: Optional[Sequence[Zone]] = None,
        lines: Optional[Sequence[CrossingLine]] = None,
        dwell_threshold_s: float = 5.0,
        cooldown_s: float = 30.0,
        min_hits: int = 3,
        notification_store: Optional[Any] = None,
    ) -> None:
        self.dwell_zones: List[Zone] = list(dwell_zones) if dwell_zones else []
        self.lines: List[CrossingLine] = list(lines) if lines else []
        self.dwell_threshold_s = dwell_threshold_s
        self.cooldown_s = cooldown_s
        self.min_hits = min_hits
        self._store = notification_store

        # track_id -> zone name -> entry timestamp
        self._dwell_in: Dict[Tuple[int, str], float] = {}
        self._dwell_fired: Dict[Tuple[int, str], float] = {}
        # track_id -> line name -> last side (+1/-1/0)
        self._line_side: Dict[Tuple[int, str], int] = {}
        # line name -> counters
        self._footfall_in: Dict[str, int] = {}
        self._footfall_out: Dict[str, int] = {}
        self._occupancy: Dict[str, int] = {}

        self._recent: List[BehaviourEvent] = []
        self._max_recent = 100
        self._events_this_update: List[BehaviourEvent] = []
        self._last_shape: Optional[Tuple[int, int]] = None

    # ------------------------------------------------------------------ #
    # configuration
    # ------------------------------------------------------------------ #
    def set_zones(self, zones: Sequence[Zone]) -> None:
        self.dwell_zones = list(zones)
        self._dwell_in.clear()
        self._dwell_fired.clear()

    def set_lines(self, lines: Sequence[CrossingLine]) -> None:
        self.lines = list(lines)
        self._line_side.clear()

    def add_zone(self, zone: Zone) -> None:
        self.dwell_zones.append(zone)

    def add_line(self, line: CrossingLine) -> None:
        self.lines.append(line)

    def reset(self) -> None:
        self._dwell_in.clear()
        self._dwell_fired.clear()
        self._line_side.clear()
        self._footfall_in.clear()
        self._footfall_out.clear()
        self._occupancy.clear()
        self._recent.clear()

    # ------------------------------------------------------------------ #
    # per-frame update
    # ------------------------------------------------------------------ #
    def update(
        self,
        tracks: Sequence[Track],
        frame_size: Tuple[int, int],
        ts: Optional[float] = None,
    ) -> List[BehaviourEvent]:
        """Evaluate behaviour for the latest set of tracks.

        ``frame_size`` is the ``(width, height)`` of the source frame so
        normalised zones/lines can be checked against pixel bboxes.
        """
        now = ts if ts is not None else time.time()
        self._last_shape = frame_size
        self._events_this_update = []
        w, h = frame_size

        eligible = [t for t in tracks if t.hits >= self.min_hits]
        active_ids = {t.id for t in eligible}
        total_active = sum(
            1 for (track_id, _) in self._dwell_in if track_id in active_ids
        )

        # ---- loitering / dwell ----
        for zone in self.dwell_zones:
            for trk in eligible:
                if not zone.contains_pixel(trk.bbox, frame_size):
                    continue
                key = (trk.id, zone.name)
                if key not in self._dwell_in:
                    self._dwell_in[key] = now
                dwell = now - self._dwell_in[key]
                last_fired = self._dwell_fired.get(key)
                if dwell >= self.dwell_threshold_s and (
                    last_fired is None or now - last_fired >= self.cooldown_s
                ):
                    ev = BehaviourEvent(
                        timestamp=now,
                        kind="loitering",
                        track_id=trk.id,
                        label=trk.label,
                        zone_name=zone.name,
                        dwell_s=round(dwell, 1),
                        active_loiterers=total_active + 1,
                        position=(round(trk.centre[0] / w, 4), round(trk.centre[1] / h, 4)),
                    )
                    self._dwell_fired[key] = now
                    self._record(ev)

        # ---- line crossing / footfall ----
        for line in self.lines:
            for trk in eligible:
                cx, cy = trk.centre
                side = _line_side(line, cx / w, cy / h)
                key = (trk.id, line.name)
                last = self._line_side.get(key)
                if side != 0 and last is not None and last != 0 and side != last:
                    direction = "in" if side == line.inside_side else "out"
                    self._footfall_in[line.name] = self._footfall_in.get(line.name, 0) + (1 if direction == "in" else 0)
                    self._footfall_out[line.name] = self._footfall_out.get(line.name, 0) + (1 if direction == "out" else 0)
                    new_occ = self._occupancy.get(line.name, 0) + (1 if direction == "in" else -1)
                    self._occupancy[line.name] = max(0, new_occ)
                    ev = BehaviourEvent(
                        timestamp=now,
                        kind="crossing",
                        track_id=trk.id,
                        label=trk.label,
                        line_name=line.name,
                        direction=direction,
                        footfall_in=self._footfall_in[line.name],
                        footfall_out=self._footfall_out[line.name],
                        occupancy=self._occupancy[line.name],
                        position=(round(cx / w, 4), round(cy / h, 4)),
                    )
                    self._record(ev)
                if side != 0:
                    self._line_side[key] = side

        # ---- prune state for tracks that left a zone or vanished ----
        present = set()
        for zone in self.dwell_zones:
            for trk in eligible:
                if zone.contains_pixel(trk.bbox, frame_size):
                    present.add((trk.id, zone.name))
        for key in [k for k in self._dwell_in if k not in present]:
            self._dwell_in.pop(key, None)
        for key in [k for k in self._dwell_fired if k not in present]:
            self._dwell_fired.pop(key, None)
        for key in [k for k in self._line_side if k[0] not in active_ids]:
            self._line_side.pop(key, None)

        return self._events_this_update

    def _record(self, event: BehaviourEvent) -> None:
        self._events_this_update.append(event)
        self._recent.append(event)
        if len(self._recent) > self._max_recent:
            self._recent = self._recent[-self._max_recent:]
        if self._store is not None:
            try:
                self._store.push_behaviour(event)
            except Exception:  # notifications must never break analytics
                pass

    # ------------------------------------------------------------------ #
    # queries
    # ------------------------------------------------------------------ #
    def recent_events(self, limit: int = 50) -> List[BehaviourEvent]:
        return self._recent[-limit:]

    def active_loiterers(self) -> int:
        if self._last_shape is None:
            return 0
        return len(self._dwell_in)

    def footfall(self, name: str = "") -> Dict[str, int]:
        if name:
            return {
                "in": self._footfall_in.get(name, 0),
                "out": self._footfall_out.get(name, 0),
                "occupancy": self._occupancy.get(name, 0),
            }
        return {
            "in": sum(self._footfall_in.values()),
            "out": sum(self._footfall_out.values()),
            "occupancy": sum(self._occupancy.values()),
        }

    def summary(self) -> Dict[str, Any]:
        """Serialisable summary for ``GET /behaviour``."""
        lines_out: Dict[str, Any] = {}
        for line in self.lines:
            name = line.name or f"line_{self.lines.index(line)}"
            lines_out[name] = self.footfall(line.name)
        zones_out: List[Dict[str, Any]] = []
        for zone in self.dwell_zones:
            z = zone.to_dict()
            z["name"] = zone.name or "zone"
            zones_out.append(z)
        return {
            "enabled": len(self.dwell_zones) > 0 or len(self.lines) > 0,
            "dwell_threshold_s": self.dwell_threshold_s,
            "active_loiterers": self.active_loiterers(),
            "total_footfall_in": sum(self._footfall_in.values()),
            "total_footfall_out": sum(self._footfall_out.values()),
            "zones": zones_out,
            "lines": [{"name": l.name or f"line_{i}", **l.to_dict()}
                      for i, l in enumerate(self.lines)],
            "footfall": lines_out,
            "recent_events": [e.to_dict() for e in self.recent_events(20)],
        }


def draw_zones_lines(
    frame: np.ndarray,
    zones: Sequence[Zone],
    lines: Sequence[CrossingLine],
) -> np.ndarray:
    """Draw behaviour primitives onto ``frame`` (mutates the array).

    Zones render as translucent overlays with labels; crossing lines as thick
    coloured lines with directional "IN/OUT" markers at their midpoints.
    """
    h, w = frame.shape[:2]

    for zone in zones:
        x1 = int(zone.bbox[0] * w)
        y1 = int(zone.bbox[1] * h)
        x2 = int(zone.bbox[2] * w)
        y2 = int(zone.bbox[3] * h)
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 165, 255), -1)
        cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 165, 255), 2)
        label = zone.name or "zone"
        cv2.putText(frame, label, (x1 + 4, y1 + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 165, 255), 1, cv2.LINE_AA)

    for line in lines:
        p1 = (int(line.p1[0] * w), int(line.p1[1] * h))
        p2 = (int(line.p2[0] * w), int(line.p2[1] * h))
        cv2.line(frame, p1, p2, (200, 80, 200), 3)
        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        cv2.putText(frame, "IN", (mid[0] + 8, mid[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 80, 200), 2, cv2.LINE_AA)
        name = line.name or "line"
        cv2.putText(frame, name, (mid[0] - 40, mid[1] + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 80, 200), 1, cv2.LINE_AA)
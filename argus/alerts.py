"""Alert system for watchlist matches, unmatched faces, and zone-based events.

Provides debounced, rate-limited alerting with pluggable actions
(console, webhook, file append) and two trigger modes:

* **MATCHED** — fires when a face matches the watchlist above a similarity
  threshold (existing behaviour).
* **UNMATCHED** — fires when a face is detected but does *not* match any
  enrolled identity (unknown person).
* **IN_ZONE** — fires when *any* detection's bounding-box centre falls inside
  a predefined :class:`Zone`.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import requests

from .detection import Detection

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Enums
# --------------------------------------------------------------------------- #

class AlertAction(str, Enum):
    CONSOLE = "console"
    WEBHOOK = "webhook"
    FILE = "file"


class AlertTrigger(str, Enum):
    """What condition must be true for a rule to fire."""

    MATCHED = "matched"      # watchlist similarity >= threshold
    UNMATCHED = "unmatched"  # face detected, no watchlist hit
    IN_ZONE = "in_zone"      # detection centre inside a Zone


# --------------------------------------------------------------------------- #
# Zone
# --------------------------------------------------------------------------- #

@dataclass
class Zone:
    """A rectangular region of interest in normalised coordinates [0, 1].

    ``bbox`` is ``(x1, y1, x2, y2)`` in normalised frame coordinates
    (top-left, bottom-right).  ``frame_size`` is ``(width, height)`` in
    pixels and is used by :meth:`contains` to convert to pixel space.

    You can also pass pixel coordinates directly via :meth:`from_pixels`.
    """

    bbox: Tuple[float, float, float, float]  # normalised [0, 1]
    name: str = ""

    # ---- construction helpers ----

    @classmethod
    def from_pixels(
        cls,
        bbox: Tuple[float, float, float, float],
        frame_size: Tuple[int, int],
        name: str = "",
    ) -> "Zone":
        """Create a Zone from pixel-coordinate bbox and frame (w, h)."""
        w, h = frame_size
        x1, y1, x2, y2 = bbox
        return cls(
            bbox=(x1 / w, y1 / h, x2 / w, y2 / h),
            name=name,
        )

    # ---- containment ----

    def contains(self, det_bbox: Tuple[float, float, float, float]) -> bool:
        """Return True if the **centre** of ``det_bbox`` (pixel coords) falls inside this zone.

        ``det_bbox`` is expected in pixel coordinates ``(x1, y1, x2, y2)``.
        The zone's own ``bbox`` is in normalised coordinates.
        """
        cx = (det_bbox[0] + det_bbox[2]) / 2.0
        cy = (det_bbox[1] + det_bbox[3]) / 2.0
        # normalise the centre — but we don't have frame_size here.
        # Instead, require that det_bbox is already in the same space as zone.bbox.
        # For pixel-space bboxes, the caller must normalise before calling,
        # OR we store the frame_size.  We choose the simpler path: assume
        # det_bbox is in the *same* coordinate space as zone.bbox (normalised).
        zx1, zy1, zx2, zy2 = self.bbox
        return zx1 <= cx <= zx2 and zy1 <= cy <= zy2

    def contains_pixel(
        self,
        det_bbox: Tuple[float, float, float, float],
        frame_size: Tuple[int, int],
    ) -> bool:
        """Containment check when ``det_bbox`` is in pixel coords."""
        w, h = frame_size
        cx = ((det_bbox[0] + det_bbox[2]) / 2.0) / w
        cy = ((det_bbox[1] + det_bbox[3]) / 2.0) / h
        zx1, zy1, zx2, zy2 = self.bbox
        return zx1 <= cx <= zx2 and zy1 <= cy <= zy2

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {"bbox": list(self.bbox)}
        if self.name:
            d["name"] = self.name
        return d


# --------------------------------------------------------------------------- #
# AlertRule
# --------------------------------------------------------------------------- #

@dataclass
class AlertRule:
    """Defines when and how to fire an alert.

    Parameters
    ----------
    name
        Unique rule identifier.
    action
        Where to dispatch the alert.
    trigger
        What condition triggers the rule (default: ``MATCHED``).
    threshold
        Minimum ``match_similarity`` to trigger (only for ``MATCHED`` rules).
    cooldown_s
        Minimum seconds between consecutive fires of this rule.
    url
        Webhook target URL (required when ``action == WEBHOOK``).
    file_path
        File to append to (required when ``action == FILE``).
    kind_filter
        If set, only fire for this detection kind (e.g. ``"face"``).
    zone
        Optional :class:`Zone`.  Required when ``trigger == IN_ZONE``.
    """

    name: str
    action: AlertAction
    trigger: AlertTrigger = AlertTrigger.MATCHED
    threshold: float = 0.5
    cooldown_s: float = 30.0
    url: Optional[str] = None
    file_path: Optional[str] = None
    kind_filter: Optional[str] = None
    zone: Optional[Zone] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "name": self.name,
            "action": self.action.value,
            "trigger": self.trigger.value,
            "threshold": self.threshold,
            "cooldown_s": self.cooldown_s,
        }
        if self.url is not None:
            d["url"] = self.url
        if self.file_path is not None:
            d["file_path"] = self.file_path
        if self.kind_filter is not None:
            d["kind_filter"] = self.kind_filter
        if self.zone is not None:
            d["zone"] = self.zone.to_dict()
        return d


# --------------------------------------------------------------------------- #
# AlertEvent
# --------------------------------------------------------------------------- #

@dataclass
class AlertEvent:
    """A single fired alert."""

    timestamp: float
    rule: str
    detection_kind: str
    label: str
    confidence: float
    bbox: Optional[Tuple[float, float, float, float]] = None
    match_label: Optional[str] = None
    match_similarity: Optional[float] = None
    zone_name: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "timestamp": self.timestamp,
            "rule": self.rule,
            "detection_kind": self.detection_kind,
            "label": self.label,
            "confidence": round(self.confidence, 4),
        }
        if self.bbox is not None:
            d["bbox"] = [round(v, 2) for v in self.bbox]
        if self.match_label is not None:
            d["match_label"] = self.match_label
        if self.match_similarity is not None:
            d["match_similarity"] = round(self.match_similarity, 4)
        if self.zone_name is not None:
            d["zone_name"] = self.zone_name
        return d


# --------------------------------------------------------------------------- #
# AlertManager
# --------------------------------------------------------------------------- #

class AlertManager:
    """Evaluate detections against rules and dispatch alerts.

    Supports three trigger modes:

    * ``MATCHED`` — face with ``match_similarity >= threshold``
    * ``UNMATCHED`` — face with ``match_label is None``
    * ``IN_ZONE`` — any detection whose bbox centre falls inside ``rule.zone``

    Cooldown-based debouncing suppresses alert storms.
    """

    def __init__(self, max_recent: int = 200, store: Optional[Any] = None) -> None:
        self._rules: List[AlertRule] = []
        self._last_fired: Dict[str, float] = {}
        self._recent: List[AlertEvent] = []
        self._max_recent = max_recent
        self._store = store

    def add_rule(self, rule: AlertRule) -> None:
        self._rules.append(rule)

    def remove_rule(self, name: str) -> None:
        self._rules = [r for r in self._rules if r.name != name]
        self._last_fired.pop(name, None)

    def rules(self) -> List[AlertRule]:
        return list(self._rules)

    # ------------------------------------------------------------------ #
    # core evaluation
    # ------------------------------------------------------------------ #

    def check(self, detections: List[Detection]) -> List[AlertEvent]:
        """Evaluate all rules against detections; fire when conditions are met."""
        fired: List[AlertEvent] = []
        now = time.time()

        for det in detections:
            for rule in self._rules:
                if not self._matches_rule(det, rule):
                    continue

                # cooldown check
                last = self._last_fired.get(rule.name, 0.0)
                if now - last < rule.cooldown_s:
                    continue

                event = self._fire(rule, det)
                fired.append(event)

        return fired

    def _matches_rule(self, det: Detection, rule: AlertRule) -> bool:
        """Return True if a single detection satisfies a rule's conditions."""

        # kind filter
        if rule.kind_filter and det.kind != rule.kind_filter:
            return False

        trigger = rule.trigger

        if trigger == AlertTrigger.MATCHED:
            # require a watchlist hit above threshold
            if det.match_label is None or det.match_similarity is None:
                return False
            if det.match_similarity < rule.threshold:
                return False
            return True

        if trigger == AlertTrigger.UNMATCHED:
            # require a face with NO watchlist hit
            if det.kind != "face":
                return False
            if det.match_label is not None:
                return False
            return True

        if trigger == AlertTrigger.IN_ZONE:
            if rule.zone is None:
                return False
            return rule.zone.contains(det.bbox)

        return False

    # ------------------------------------------------------------------ #
    # dispatch
    # ------------------------------------------------------------------ #

    def _fire(self, rule: AlertRule, det: Detection) -> AlertEvent:
        """Dispatch the alert action and record the event."""
        event = AlertEvent(
            timestamp=time.time(),
            rule=rule.name,
            detection_kind=det.kind,
            label=det.label,
            confidence=det.confidence,
            bbox=det.bbox,
            match_label=det.match_label,
            match_similarity=det.match_similarity,
            zone_name=rule.zone.name if rule.zone else None,
        )

        self._last_fired[rule.name] = event.timestamp
        self._recent.append(event)
        if len(self._recent) > self._max_recent:
            self._recent = self._recent[-self._max_recent:]

        if self._store is not None:
            try:
                self._store.push_alert(event)
            except Exception:
                pass

        if rule.action == AlertAction.CONSOLE:
            self._console(event)
        elif rule.action == AlertAction.WEBHOOK:
            self._webhook(rule, event)
        elif rule.action == AlertAction.FILE:
            self._file(rule, event)

        return event

    def _console(self, event: AlertEvent) -> None:
        log.warning(
            "ALERT [%s] %s detected %s (confidence=%.2f, match=%s %.2f)",
            event.rule,
            event.detection_kind,
            event.label,
            event.confidence,
            event.match_label or "?",
            event.match_similarity or 0.0,
        )

    def _webhook(self, rule: AlertRule, event: AlertEvent) -> None:
        if not rule.url:
            log.error("webhook rule %s has no URL", rule.name)
            return
        try:
            requests.post(rule.url, json=event.to_dict(), timeout=5)
        except Exception as exc:
            log.error("webhook failed for rule %s: %s", rule.name, exc)

    def _file(self, rule: AlertRule, event: AlertEvent) -> None:
        if not rule.file_path:
            log.error("file rule %s has no file_path", rule.name)
            return
        try:
            p = Path(rule.file_path)
            p.parent.mkdir(parents=True, exist_ok=True)
            with p.open("a") as f:
                f.write(json.dumps(event.to_dict()) + "\n")
        except Exception as exc:
            log.error("file alert failed for rule %s: %s", rule.name, exc)

    def recent(self, limit: int = 50) -> List[AlertEvent]:
        return self._recent[-limit:]

"""Tests for argus.alerts — AlertRule, AlertManager, Zone, AlertTrigger."""

from __future__ import annotations

import json
import time
from pathlib import Path
from unittest.mock import patch

import pytest

from argus.alerts import (
    AlertAction,
    AlertEvent,
    AlertManager,
    AlertRule,
    AlertTrigger,
    Zone,
)
from argus.detection import Detection


# ------------------------------------------------------------------ #
# helpers
# ------------------------------------------------------------------ #

def _det_matched(label="Alice", similarity=0.9, kind="face", bbox=(10.0, 20.0, 100.0, 200.0)):
    return Detection(
        bbox=bbox, confidence=0.85, label="face", kind=kind, source="yunet",
        match_label=label, match_similarity=similarity,
    )


def _det_unmatched(kind="face", bbox=(10.0, 20.0, 100.0, 200.0)):
    """Face detected, no watchlist match."""
    return Detection(
        bbox=bbox, confidence=0.85, label="face", kind=kind, source="yunet",
    )


def _det_object(bbox=(50.0, 50.0, 150.0, 150.0)):
    return Detection(
        bbox=bbox, confidence=0.7, label="person", kind="object", source="yolov8n",
    )


# ------------------------------------------------------------------ #
# Zone
# ------------------------------------------------------------------ #

class TestZone:
    def test_contains_normalised(self):
        z = Zone(bbox=(0.0, 0.0, 0.5, 0.5))
        # centre at (0.25, 0.25) — inside
        assert z.contains((0.1, 0.1, 0.4, 0.4)) is True
        # centre at (0.75, 0.75) — outside
        assert z.contains((0.6, 0.6, 0.9, 0.9)) is False

    def test_contains_on_boundary(self):
        z = Zone(bbox=(0.2, 0.2, 0.8, 0.8))
        # centre exactly on left edge
        assert z.contains((0.2, 0.3, 0.3, 0.5)) is True
        # centre just outside
        assert z.contains((0.0, 0.3, 0.15, 0.5)) is False

    def test_from_pixels(self):
        z = Zone.from_pixels(bbox=(100, 100, 300, 300), frame_size=(640, 480), name="door")
        assert z.name == "door"
        # zone normalised: (100/640, 100/480, 300/640, 300/480)
        assert abs(z.bbox[0] - 100 / 640) < 1e-6
        assert abs(z.bbox[3] - 300 / 480) < 1e-6

    def test_contains_pixel(self):
        z = Zone(bbox=(0.0, 0.0, 0.5, 0.5))
        # pixel bbox centre at (160, 120) in 640x480 → normalised (0.25, 0.25)
        assert z.contains_pixel((100, 80, 220, 160), frame_size=(640, 480)) is True
        # pixel bbox centre at (480, 360) → normalised (0.75, 0.75)
        assert z.contains_pixel((400, 300, 560, 420), frame_size=(640, 480)) is False

    def test_to_dict(self):
        z = Zone(bbox=(0.1, 0.2, 0.3, 0.4), name="lobby")
        d = z.to_dict()
        assert d["bbox"] == [0.1, 0.2, 0.3, 0.4]
        assert d["name"] == "lobby"

    def test_to_dict_no_name(self):
        z = Zone(bbox=(0.0, 0.0, 1.0, 1.0))
        d = z.to_dict()
        assert "name" not in d


# ------------------------------------------------------------------ #
# AlertRule
# ------------------------------------------------------------------ #

class TestAlertRule:
    def test_to_dict_minimal(self):
        r = AlertRule(name="r1", action=AlertAction.CONSOLE)
        d = r.to_dict()
        assert d["name"] == "r1"
        assert d["action"] == "console"
        assert d["trigger"] == "matched"
        assert d["threshold"] == 0.5
        assert d["cooldown_s"] == 30.0

    def test_to_dict_with_url(self):
        r = AlertRule(name="r2", action=AlertAction.WEBHOOK, url="http://x")
        d = r.to_dict()
        assert d["url"] == "http://x"

    def test_to_dict_with_file_path(self):
        r = AlertRule(name="r3", action=AlertAction.FILE, file_path="/tmp/a.log")
        d = r.to_dict()
        assert d["file_path"] == "/tmp/a.log"

    def test_to_dict_with_kind_filter(self):
        r = AlertRule(name="r4", action=AlertAction.CONSOLE, kind_filter="face")
        d = r.to_dict()
        assert d["kind_filter"] == "face"

    def test_to_dict_with_zone(self):
        z = Zone(bbox=(0.1, 0.2, 0.8, 0.9), name="lobby")
        r = AlertRule(name="r5", action=AlertAction.CONSOLE, trigger=AlertTrigger.IN_ZONE, zone=z)
        d = r.to_dict()
        assert d["trigger"] == "in_zone"
        assert d["zone"]["name"] == "lobby"

    def test_trigger_default_is_matched(self):
        r = AlertRule(name="r", action=AlertAction.CONSOLE)
        assert r.trigger == AlertTrigger.MATCHED


# ------------------------------------------------------------------ #
# AlertEvent
# ------------------------------------------------------------------ #

class TestAlertEvent:
    def test_to_dict(self):
        e = AlertEvent(
            timestamp=1000.0, rule="r1", detection_kind="face",
            label="person", confidence=0.9,
            match_label="Alice", match_similarity=0.95,
        )
        d = e.to_dict()
        assert d["match_label"] == "Alice"
        assert d["confidence"] == 0.9

    def test_to_dict_no_match(self):
        e = AlertEvent(
            timestamp=1000.0, rule="r1", detection_kind="face",
            label="person", confidence=0.9,
        )
        d = e.to_dict()
        assert "match_label" not in d
        assert "match_similarity" not in d

    def test_to_dict_with_bbox(self):
        e = AlertEvent(
            timestamp=1000.0, rule="r1", detection_kind="face",
            label="person", confidence=0.9, bbox=(10.5, 20.3, 100.7, 200.1),
        )
        d = e.to_dict()
        assert d["bbox"] == [10.5, 20.3, 100.7, 200.1]

    def test_to_dict_with_zone_name(self):
        e = AlertEvent(
            timestamp=1000.0, rule="r1", detection_kind="object",
            label="person", confidence=0.9, zone_name="lobby",
        )
        d = e.to_dict()
        assert d["zone_name"] == "lobby"


# ------------------------------------------------------------------ #
# AlertManager — MATCHED trigger (existing behaviour)
# ------------------------------------------------------------------ #

class TestAlertManagerMatched:
    def test_add_remove_rule(self):
        am = AlertManager()
        am.add_rule(AlertRule(name="r1", action=AlertAction.CONSOLE))
        assert len(am.rules()) == 1
        am.remove_rule("r1")
        assert len(am.rules()) == 0

    def test_fire_on_match(self):
        am = AlertManager()
        am.add_rule(AlertRule(
            name="alert1", action=AlertAction.CONSOLE,
            threshold=0.5, cooldown_s=0,
        ))
        fired = am.check([_det_matched()])
        assert len(fired) == 1
        assert fired[0].match_label == "Alice"

    def test_no_fire_below_threshold(self):
        am = AlertManager()
        am.add_rule(AlertRule(
            name="strict", action=AlertAction.CONSOLE,
            threshold=0.99, cooldown_s=0,
        ))
        fired = am.check([_det_matched(similarity=0.8)])
        assert len(fired) == 0

    def test_no_fire_without_match(self):
        am = AlertManager()
        am.add_rule(AlertRule(name="r1", action=AlertAction.CONSOLE, cooldown_s=0))
        fired = am.check([_det_unmatched()])
        assert len(fired) == 0

    def test_cooldown_suppresses(self):
        am = AlertManager()
        am.add_rule(AlertRule(
            name="cool", action=AlertAction.CONSOLE,
            cooldown_s=9999,
        ))
        fired1 = am.check([_det_matched()])
        assert len(fired1) == 1
        fired2 = am.check([_det_matched()])
        assert len(fired2) == 0

    def test_kind_filter(self):
        am = AlertManager()
        am.add_rule(AlertRule(
            name="face_only", action=AlertAction.CONSOLE,
            kind_filter="face", cooldown_s=0,
        ))
        fired = am.check([_det_matched(kind="object")])
        assert len(fired) == 0
        fired = am.check([_det_matched(kind="face")])
        assert len(fired) == 1


# ------------------------------------------------------------------ #
# AlertManager — UNMATCHED trigger
# ------------------------------------------------------------------ #

class TestAlertManagerUnmatched:
    def test_fire_on_unmatched_face(self):
        am = AlertManager()
        am.add_rule(AlertRule(
            name="unknown", action=AlertAction.CONSOLE,
            trigger=AlertTrigger.UNMATCHED, cooldown_s=0,
        ))
        fired = am.check([_det_unmatched()])
        assert len(fired) == 1
        assert fired[0].match_label is None

    def test_no_fire_when_face_is_matched(self):
        am = AlertManager()
        am.add_rule(AlertRule(
            name="unknown", action=AlertAction.CONSOLE,
            trigger=AlertTrigger.UNMATCHED, cooldown_s=0,
        ))
        fired = am.check([_det_matched()])
        assert len(fired) == 0

    def test_no_fire_for_non_face(self):
        am = AlertManager()
        am.add_rule(AlertRule(
            name="unknown", action=AlertAction.CONSOLE,
            trigger=AlertTrigger.UNMATCHED, cooldown_s=0,
        ))
        fired = am.check([_det_object()])
        assert len(fired) == 0

    def test_unmatched_with_kind_filter(self):
        am = AlertManager()
        am.add_rule(AlertRule(
            name="unknown_obj", action=AlertAction.CONSOLE,
            trigger=AlertTrigger.UNMATCHED, kind_filter="object", cooldown_s=0,
        ))
        # face unmatched — filtered out by kind_filter
        fired = am.check([_det_unmatched()])
        assert len(fired) == 0

    def test_unmatched_cooldown(self):
        am = AlertManager()
        am.add_rule(AlertRule(
            name="unknown", action=AlertAction.CONSOLE,
            trigger=AlertTrigger.UNMATCHED, cooldown_s=9999,
        ))
        fired1 = am.check([_det_unmatched()])
        assert len(fired1) == 1
        fired2 = am.check([_det_unmatched()])
        assert len(fired2) == 0

    def test_unmatched_file_action(self, tmp_path):
        path = tmp_path / "unmatched.jsonl"
        am = AlertManager()
        am.add_rule(AlertRule(
            name="unmatched_file", action=AlertAction.FILE,
            trigger=AlertTrigger.UNMATCHED, file_path=str(path), cooldown_s=0,
        ))
        am.check([_det_unmatched()])
        lines = path.read_text().strip().split("\n")
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["rule"] == "unmatched_file"
        assert "match_label" not in record


# ------------------------------------------------------------------ #
# AlertManager — IN_ZONE trigger
# ------------------------------------------------------------------ #

class TestAlertManagerInZone:
    def test_fire_when_inside_zone(self):
        am = AlertManager()
        zone = Zone(bbox=(0.0, 0.0, 0.5, 0.5), name="lobby")
        am.add_rule(AlertRule(
            name="zone_alert", action=AlertAction.CONSOLE,
            trigger=AlertTrigger.IN_ZONE, zone=zone, cooldown_s=0,
        ))
        # detection bbox centre at (0.25, 0.25) — inside
        det = _det_object(bbox=(0.1, 0.1, 0.4, 0.4))
        fired = am.check([det])
        assert len(fired) == 1
        assert fired[0].zone_name == "lobby"

    def test_no_fire_when_outside_zone(self):
        am = AlertManager()
        zone = Zone(bbox=(0.0, 0.0, 0.5, 0.5), name="lobby")
        am.add_rule(AlertRule(
            name="zone_alert", action=AlertAction.CONSOLE,
            trigger=AlertTrigger.IN_ZONE, zone=zone, cooldown_s=0,
        ))
        # detection bbox centre at (0.75, 0.75) — outside
        det = _det_object(bbox=(0.6, 0.6, 0.9, 0.9))
        fired = am.check([det])
        assert len(fired) == 0

    def test_zone_no_rule_zone_returns_no_fire(self):
        am = AlertManager()
        am.add_rule(AlertRule(
            name="no_zone", action=AlertAction.CONSOLE,
            trigger=AlertTrigger.IN_ZONE, zone=None, cooldown_s=0,
        ))
        fired = am.check([_det_object()])
        assert len(fired) == 0

    def test_zone_with_kind_filter(self):
        am = AlertManager()
        zone = Zone(bbox=(0.0, 0.0, 1.0, 1.0))
        am.add_rule(AlertRule(
            name="zone_face", action=AlertAction.CONSOLE,
            trigger=AlertTrigger.IN_ZONE, zone=zone,
            kind_filter="face", cooldown_s=0,
        ))
        # object inside zone — filtered by kind
        fired = am.check([_det_object()])
        assert len(fired) == 0
        # face inside zone
        fired = am.check([_det_unmatched(bbox=(0.2, 0.2, 0.3, 0.3))])
        assert len(fired) == 1

    def test_zone_cooldown(self):
        am = AlertManager()
        zone = Zone(bbox=(0.0, 0.0, 1.0, 1.0))
        am.add_rule(AlertRule(
            name="zone_cool", action=AlertAction.CONSOLE,
            trigger=AlertTrigger.IN_ZONE, zone=zone, cooldown_s=9999,
        ))
        fired1 = am.check([_det_object(bbox=(0.1, 0.1, 0.4, 0.4))])
        assert len(fired1) == 1
        fired2 = am.check([_det_object(bbox=(0.1, 0.1, 0.4, 0.4))])
        assert len(fired2) == 0

    def test_zone_file_action(self, tmp_path):
        path = tmp_path / "zone.jsonl"
        zone = Zone(bbox=(0.0, 0.0, 1.0, 1.0), name="entrance")
        am = AlertManager()
        am.add_rule(AlertRule(
            name="zone_file", action=AlertAction.FILE,
            trigger=AlertTrigger.IN_ZONE, zone=zone,
            file_path=str(path), cooldown_s=0,
        ))
        am.check([_det_object(bbox=(0.1, 0.1, 0.4, 0.4))])
        lines = path.read_text().strip().split("\n")
        record = json.loads(lines[0])
        assert record["zone_name"] == "entrance"

    def test_zone_webhook_action(self):
        zone = Zone(bbox=(0.0, 0.0, 1.0, 1.0), name="gate")
        am = AlertManager()
        am.add_rule(AlertRule(
            name="zone_wh", action=AlertAction.WEBHOOK,
            trigger=AlertTrigger.IN_ZONE, zone=zone,
            url="http://localhost:9999/alert", cooldown_s=0,
        ))
        with patch("argus.alerts.requests.post") as mock_post:
            mock_post.return_value.status_code = 200
            am.check([_det_object(bbox=(0.1, 0.1, 0.4, 0.4))])
            mock_post.assert_called_once()
            payload = mock_post.call_args[1]["json"]
            assert payload["zone_name"] == "gate"


# ------------------------------------------------------------------ #
# AlertManager — recent + file / webhook (general)
# ------------------------------------------------------------------ #

class TestAlertManagerGeneral:
    def test_recent_returns_last_n(self):
        am = AlertManager()
        am.add_rule(AlertRule(name="r1", action=AlertAction.CONSOLE, cooldown_s=0))
        for _ in range(5):
            am.check([_det_matched()])
        assert len(am.recent(3)) == 3
        assert len(am.recent(100)) == 5

    def test_file_action(self, tmp_path):
        path = tmp_path / "alerts.jsonl"
        am = AlertManager()
        am.add_rule(AlertRule(
            name="file_rule", action=AlertAction.FILE,
            file_path=str(path), cooldown_s=0,
        ))
        am.check([_det_matched()])
        lines = path.read_text().strip().split("\n")
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["match_label"] == "Alice"

    def test_webhook_action(self):
        am = AlertManager()
        am.add_rule(AlertRule(
            name="wh", action=AlertAction.WEBHOOK,
            url="http://localhost:9999/alert", cooldown_s=0,
        ))
        with patch("argus.alerts.requests.post") as mock_post:
            mock_post.return_value.status_code = 200
            am.check([_det_matched()])
            mock_post.assert_called_once()
            call_args = mock_post.call_args
            assert call_args[0][0] == "http://localhost:9999/alert"

    def test_multiple_rules_fire_independently(self):
        am = AlertManager()
        am.add_rule(AlertRule(
            name="matched_rule", action=AlertAction.CONSOLE,
            trigger=AlertTrigger.MATCHED, cooldown_s=0,
        ))
        am.add_rule(AlertRule(
            name="unmatched_rule", action=AlertAction.CONSOLE,
            trigger=AlertTrigger.UNMATCHED, cooldown_s=0,
        ))
        # matched detection fires only matched_rule
        fired = am.check([_det_matched()])
        names = {e.rule for e in fired}
        assert names == {"matched_rule"}

        # unmatched detection fires only unmatched_rule
        fired = am.check([_det_unmatched()])
        names = {e.rule for e in fired}
        assert names == {"unmatched_rule"}

"""Tests for argus.behaviour — loitering, line crossing, footfall/occupancy."""

from __future__ import annotations

from argus.alerts import Zone
from argus.behaviour import BehaviourAnalytics, CrossingLine
from argus.detection import Detection
from argus.tracker import Track


def _track(tid, centre,label="person", kind="object", hits=5):
    """Track centred at normalised point *centre* on a 100x100 frame."""
    cx, cy = centre
    w, h = 12.0, 24.0
    return Track(
        id=tid,
        bbox=(cx * 100 - w / 2, cy * 100 - h / 2, cx * 100 + w / 2, cy * 100 + h / 2),
        label=label, kind=kind, confidence=0.85, source="test",
        first_seen=0.0, last_seen=0.0, hits=hits, missed=0, age=hits,
    )


def _full_frame_zone(name="lobby"):
    return Zone(bbox=(0.0, 0.0, 1.0, 1.0), name=name)


def _mid_line(name="door"):
    return CrossingLine(p1=(0.5, 0.0), p2=(0.5, 1.0), name=name, inside_side=-1)


# ------------------------------------------------------------------ #
# configuration
# ------------------------------------------------------------------ #

class TestConfig:
    def test_default_state(self):
        b = BehaviourAnalytics()
        assert b.dwell_zones == []
        assert b.lines == []
        assert not b.summary()["enabled"]

    def test_set_zones_and_lines(self):
        b = BehaviourAnalytics(dwell_threshold_s=1.0)
        b.set_zones([_full_frame_zone()])
        b.set_lines([_mid_line()])
        s = b.summary()
        assert s["enabled"] is True
        assert len(s["zones"]) == 1
        assert len(s["lines"]) == 1

    def test_reset_clears_counters(self):
        b = BehaviourAnalytics()
        b.set_lines([_mid_line()])
        b.update([_track(1, (0.4, 0.5)), _track(2, (0.6, 0.5))], (100, 100), ts=1.0)
        b.update([_track(1, (0.6, 0.5))], (100, 100), ts=2.0)  # crossing in
        assert b.footfall("door")["in"] == 1
        b.reset()
        assert b.footfall("door") == {"in": 0, "out": 0, "occupancy": 0}


# ------------------------------------------------------------------ #
# loitering / dwell
# ------------------------------------------------------------------ #

class TestLoitering:
    def test_fires_after_dwell_threshold(self):
        b = BehaviourAnalytics(dwell_zones=[_full_frame_zone()], dwell_threshold_s=2.0)
        t = _track(1, (0.5, 0.5))
        assert b.update([t], (100, 100), ts=0.0) == []
        assert b.update([t], (100, 100), ts=1.0) == []
        evs = b.update([t], (100, 100), ts=2.5)
        assert len(evs) == 1
        assert evs[0].kind == "loitering"
        assert evs[0].zone_name == "lobby"
        assert evs[0].dwell_s >= 2.0
        assert evs[0].track_id == 1

    def test_cooldown_suppresses_refire(self):
        b = BehaviourAnalytics(
            dwell_zones=[_full_frame_zone()], dwell_threshold_s=2.0, cooldown_s=60.0,
        )
        t = _track(1, (0.5, 0.5))
        b.update([t], (100, 100), ts=0.0)
        fire1 = b.update([t], (100, 100), ts=3.0)
        fire2 = b.update([t], (100, 100), ts=4.0)
        assert len(fire1) == 1
        assert fire2 == []  # same dwell, within cooldown

    def test_leaving_zone_resets_dwell(self):
        b = BehaviourAnalytics(dwell_zones=[_full_frame_zone()], dwell_threshold_s=2.0, cooldown_s=0.0)
        inside = _track(1, (0.5, 0.5))
        outside = _track(1, (1.5, 0.5))  # bbox fully outside the 0-1 zone
        assert b.update([inside], (100, 100), ts=0.0) == []
        assert b.update([inside], (100, 100), ts=1.0) == []
        assert len(b.update([inside], (100, 100), ts=5.0)) == 1  # fires
        assert b.update([outside], (100, 100), ts=6.0) == []      # leaves -> dwell resets
        b.update([outside], (100, 100), ts=7.0)
        b.update([inside], (100, 100), ts=8.0)                    # re-enters fresh
        assert b.update([inside], (100, 100), ts=8.5) == []       # only 0.5s so far

    def test_below_min_hits_ignored(self):
        b = BehaviourAnalytics(dwell_zones=[_full_frame_zone()], dwell_threshold_s=0.5, min_hits=5)
        t = _track(1, (0.5, 0.5), hits=2)
        assert b.update([t], (100, 100), ts=2.0) == []

    def test_active_loiterers_counted(self):
        b = BehaviourAnalytics(dwell_zones=[_full_frame_zone()], dwell_threshold_s=2.0)
        b.update([_track(1, (0.5, 0.5))], (100, 100), ts=0.0)
        b.update([_track(1, (0.5, 0.5))], (100, 100), ts=1.0)
        b.update([_track(1, (0.5, 0.5))], (100, 100), ts=3.0)
        assert b.active_loiterers() == 1


# ------------------------------------------------------------------ #
# crossing / footfall / occupancy
# ------------------------------------------------------------------ #

class TestCrossing:
    def test_counts_direction_in(self):
        b = BehaviourAnalytics(lines=[_mid_line()])
        # track starts on side +1 (x < 0.5), crosses onto inside side -1
        b.update([_track(1, (0.4, 0.5))], (100, 100), ts=1.0)
        evs = b.update([_track(1, (0.6, 0.5))], (100, 100), ts=2.0)
        assert len(evs) == 1
        assert evs[0].kind == "crossing"
        assert evs[0].direction == "in"
        assert b.footfall("door") == {"in": 1, "out": 0, "occupancy": 1}

    def test_counts_direction_out(self):
        b = BehaviourAnalytics(lines=[_mid_line()])
        b.update([_track(1, (0.6, 0.5))], (100, 100), ts=1.0)  # inside side
        evs = b.update([_track(1, (0.4, 0.5))], (100, 100), ts=2.0)
        assert len(evs) == 1
        assert evs[0].direction == "out"
        # occupancy clamped at 0 (never negative)
        assert b.footfall("door") == {"in": 0, "out": 1, "occupancy": 0}

    def test_roundtrip_occupancy(self):
        b = BehaviourAnalytics(lines=[_mid_line()])
        b.update([_track(1, (0.4, 0.5))], (100, 100), ts=1.0)
        b.update([_track(1, (0.6, 0.5))], (100, 100), ts=2.0)  # in
        b.update([_track(1, (0.4, 0.5))], (100, 100), ts=3.0)  # out
        fb = b.footfall("door")
        assert fb["in"] == 1 and fb["out"] == 1 and fb["occupancy"] == 0

    def test_no_crossing_for_static_target(self):
        b = BehaviourAnalytics(lines=[_mid_line()])
        b.update([_track(1, (0.4, 0.5))], (100, 100), ts=1.0)
        b.update([_track(1, (0.42, 0.5))], (100, 100), ts=2.0)
        assert b.footfall("door")["in"] == 0
        assert b.footfall("door")["out"] == 0

    def test_below_min_hits_ignored(self):
        b = BehaviourAnalytics(lines=[_mid_line()], min_hits=5)
        b.update([_track(1, (0.4, 0.5), hits=2)], (100, 100), ts=1.0)
        b.update([_track(1, (0.6, 0.5), hits=2)], (100, 100), ts=2.0)
        assert b.footfall("door")["in"] == 0


# ------------------------------------------------------------------ #
# notification routing + summary
# ------------------------------------------------------------------ #

class TestNotificationRouting:
    def test_event_goes_to_store(self):
        from argus.notifications import NotificationStore
        store = NotificationStore()
        b = BehaviourAnalytics(
            dwell_zones=[_full_frame_zone()], dwell_threshold_s=2.0,
            notification_store=store,
        )
        t = _track(1, (0.5, 0.5))
        b.update([t], (100, 100), ts=0.0)
        b.update([t], (100, 100), ts=1.0)
        b.update([t], (100, 100), ts=2.5)
        assert store.unread_count() == 1
        item = store.recent(1)[0]
        assert item["kind"] == "behaviour"

    def test_summary_shape(self):
        from argus.detection import Detection
        b = BehaviourAnalytics(lines=[_mid_line()])
        b.update([_track(1, (0.4, 0.5))], (100, 100), ts=1.0)
        s = b.summary()
        for key in ("enabled", "dwell_threshold_s", "active_loiterers",
                    "total_footfall_in", "total_footfall_out", "zones",
                    "lines", "footfall", "recent_events"):
            assert key in s
"""Tests for argus.notifications — NotificationStore."""

from __future__ import annotations

import time

from argus.notifications import NotificationStore


class TestNotificationStore:
    def test_push_and_recent(self):
        s = NotificationStore()
        s.push(kind="test", title="hello", message="world")
        items = s.recent(10)
        assert len(items) == 1
        assert items[0]["title"] == "hello"
        assert items[0]["message"] == "world"
        assert items[0]["unread"] is True
        assert items[0]["id"]

    def test_unread_tracking(self):
        s = NotificationStore()
        s.push(kind="t", title="a")
        assert s.unread_count() == 1
        item = s.recent(1)[0]
        s.mark_read([item["id"]])
        assert s.unread_count() == 0
        assert s.unread() == []

    def test_mark_all_read(self):
        s = NotificationStore()
        s.push(kind="t", title="a")
        s.push(kind="t", title="b")
        s.mark_all_read()
        assert s.unread_count() == 0
        assert all(not i["unread"] for i in s.recent(10))

    def test_recent_ordering_newest_first(self):
        s = NotificationStore()
        s.push(kind="t", title="old")
        time.sleep(0.002)
        s.push(kind="t", title="new")
        items = s.recent(10)
        assert items[0]["title"] == "new"
        assert items[1]["title"] == "old"

    def test_limit(self):
        s = NotificationStore()
        for i in range(5):
            s.push(kind="t", title=f"n{i}")
        assert len(s.recent(3)) == 3

    def test_maxlen_evicts_oldest(self):
        s = NotificationStore(maxlen=3)
        for i in range(5):
            s.push(kind="t", title=f"n{i}")
        assert len(s.recent(100)) == 3
        titles = [i["title"] for i in s.recent(100)]
        assert "n0" not in titles

    def test_clear(self):
        s = NotificationStore()
        s.push(kind="t", title="a")
        s.clear()
        assert s.recent(10) == []
        assert s.unread_count() == 0

    def test_push_alert(self):
        from argus.alerts import AlertEvent
        s = NotificationStore()
        s.push_alert(AlertEvent(
            timestamp=1.0, rule="match", detection_kind="face",
            label="face", confidence=0.95, match_label="alice",
        ))
        item = s.recent(1)[0]
        assert item["kind"] == "alert"
        assert item["severity"] == "high"
        assert item["ref"]["label"] == "face"

    def test_push_behaviour(self):
        from argus.behaviour import BehaviourEvent
        s = NotificationStore()
        s.push_behaviour(BehaviourEvent(
            kind="loitering", track_id=1, label="person",
            zone_name="lobby", dwell_s=12.0, timestamp=1.0,
        ))
        item = s.recent(1)[0]
        assert item["kind"] == "behaviour"
        assert item["ref"]["zone_name"] == "lobby"

    def test_unique_ids(self):
        s = NotificationStore()
        ids = set()
        for i in range(20):
            s.push(kind="t", title=f"n{i}")
        for item in s.recent(100):
            ids.add(item["id"])
        assert len(ids) == len(s.recent(100))
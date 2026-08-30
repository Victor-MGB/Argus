"""Tests for argus.tracker — IoU helper, SORTTracker, attach_track_ids."""

from __future__ import annotations

from argus.detection import Detection
from argus.tracker import SORTTracker, Track, attach_track_ids, iou


def _det(bbox, label="person", kind="object", confidence=0.9):
    return Detection(bbox=bbox, confidence=confidence, label=label, kind=kind, source="test")


def _track(tid, bbox, hits=1, missed=0):
    return Track(
        id=tid, bbox=bbox, label="person", kind="object", confidence=0.9,
        source="test", first_seen=0.0, last_seen=0.0, hits=hits, missed=missed,
    )


# ------------------------------------------------------------------ #
# iou
# ------------------------------------------------------------------ #

class TestIoU:
    def test_overlapping(self):
        a = (0.0, 0.0, 10.0, 10.0)
        b = (5.0, 0.0, 15.0, 10.0)
        assert abs(iou(a, b) - (50.0 / 150.0)) < 1e-9

    def test_identical(self):
        a = (0.0, 0.0, 10.0, 10.0)
        assert iou(a, a) == 1.0

    def test_disjoint(self):
        a = (0.0, 0.0, 10.0, 10.0)
        b = (100.0, 100.0, 110.0, 110.0)
        assert iou(a, b) == 0.0

    def test_zero_area(self):
        assert iou((0.0, 0.0, 0.0, 0.0), (0.0, 0.0, 10.0, 10.0)) == 0.0


# ------------------------------------------------------------------ #
# SORTTracker
# ------------------------------------------------------------------ #

class TestSORTTracker:
    def test_creates_tracks_for_new_detections(self):
        trk = SORTTracker()
        tracks = trk.update([_det((0.0, 0.0, 10.0, 10.0))], ts=1.0)
        assert len(tracks) == 1
        assert tracks[0].id == 1
        assert tracks[0].hits == 1

    def test_reuses_id_for_persistent_target(self):
        trk = SORTTracker()
        t1 = trk.update([_det((0.0, 0.0, 10.0, 10.0))], ts=1.0)
        t2 = trk.update([_det((1.0, 1.0, 11.0, 11.0))], ts=2.0)
        assert len(t2) == 1
        assert t2[0].id == t1[0].id
        assert t2[0].hits == 2

    def test_new_id_for_new_target(self):
        trk = SORTTracker()
        trk.update([_det((0.0, 0.0, 10.0, 10.0))], ts=1.0)
        t2 = trk.update([_det((100.0, 100.0, 110.0, 110.0))], ts=2.0)
        ids = {t.id for t in t2}
        assert ids == {1, 2}

    def test_drops_track_after_max_age(self):
        trk = SORTTracker(max_age=3)
        trk.update([_det((0.0, 0.0, 10.0, 10.0))], ts=1.0)
        # coasting: no detections, track is re-emitted while missed <= max_age
        for i in range(3):
            out = trk.update([], ts=2.0 + i)
            assert {t.id for t in out} == {1}
        # final frame exceeds max_age -> pruned
        assert trk.update([], ts=5.0) == []
        # candidate pruned — next detection gets a fresh id
        t = trk.update([_det((0.0, 0.0, 10.0, 10.0))], ts=6.0)
        assert t[0].id == 2

    def test_min_hits_filters_early(self):
        trk = SORTTracker(min_hits=3)
        assert trk.update([_det((0.0, 0.0, 10.0, 10.0))], ts=1.0) == []
        assert trk.update([_det((0.0, 0.0, 10.0, 10.0))], ts=2.0) == []
        t = trk.update([_det((0.0, 0.0, 10.0, 10.0))], ts=3.0)
        assert len(t) == 1
        assert t[0].hits == 3

    def test_missed_increments(self):
        trk = SORTTracker()
        trk.update([_det((0.0, 0.0, 10.0, 10.0))], ts=1.0)
        # missed frames are counted on coasted re-emissions
        assert trk.update([], ts=2.0) [0].missed == 1
        assert trk.update([], ts=3.0) [0].missed == 2
        # re-detection resets missed
        t2 = trk.update([_det((0.0, 0.0, 10.0, 10.0))], ts=4.0)
        matched = [x for x in t2 if x.id == 1]
        assert matched and matched[0].missed == 0
        assert matched[0].hits == 2

    def test_assigns_highest_iou_match(self):
        trk = SORTTracker(max_age=30)
        trk.update([_det((0.0, 0.0, 10.0, 10.0))], ts=1.0)  # id 1 near origin
        # two targets: one overlapping track 1, one far away
        trk.update([
            _det((1.0, 1.0, 11.0, 11.0)),
            _det((200.0, 200.0, 210.0, 210.0)),
        ], ts=2.0)
        # track 1 should follow the overlapping box, new track for the far box
        ids = {t.id for t in trk.active_tracks()}
        assert 1 in ids and 2 in ids

    def test_reset_clears(self):
        trk = SORTTracker()
        trk.update([_det((0.0, 0.0, 10.0, 10.0))], ts=1.0)
        trk.reset()
        assert trk.active_tracks() == []
        t = trk.update([_det((0.0, 0.0, 10.0, 10.0))], ts=1.0)
        assert t[0].id == 1


# ------------------------------------------------------------------ #
# Track / attach_track_ids
# ------------------------------------------------------------------ #

class TestTrack:
    def test_centre(self):
        t = _track(1, (10.0, 20.0, 30.0, 40.0))
        assert t.centre == (20.0, 30.0)

    def test_to_dict(self):
        d = _track(1, (0.0, 0.0, 10.0, 10.0)).to_dict()
        assert d["id"] == 1
        assert d["bbox"] == [0.0, 0.0, 10.0, 10.0]


class TestAttachTrackIds:
    def test_attaches_matching_track(self):
        dets = [_det((0.0, 0.0, 10.0, 10.0))]
        tracks = [_track(7, (1.0, 1.0, 11.0, 11.0))]
        out = attach_track_ids(dets, tracks)
        assert out[0].track_id == 7

    def test_leaves_unmatched_none(self):
        dets = [_det((0.0, 0.0, 10.0, 10.0))]
        tracks = [_track(7, (500.0, 500.0, 510.0, 510.0))]
        out = attach_track_ids(dets, tracks)
        assert out[0].track_id is None

    def test_returns_new_objects(self):
        dets = [_det((0.0, 0.0, 10.0, 10.0))]
        tracks = [_track(7, (0.0, 0.0, 10.0, 10.0))]
        out = attach_track_ids(dets, tracks)
        assert out[0] is not dets[0]
        assert out[0].track_id == 7
        assert dets[0].track_id is None
"""In-memory notification store backing the dashboard bell icon.

``NotificationStore`` collects events from both the alert system
(:class:`~argus.alerts.AlertManager`) and the behaviour analytics module
(:class:`~argus.behaviour.BehaviourAnalytics`) so a single endpoint
(``GET /notifications``) powers the dashboard notification centre.

Items are plain dicts, appended to a bounded deque. Older items are dropped
once ``maxlen`` is reached.
"""

from __future__ import annotations

import itertools
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Sequence

_SEQ = itertools.count(1)


class NotificationStore:
    """Bounded store of notification items with unread tracking."""

    def __init__(self, maxlen: int = 200) -> None:
        self._items: Deque[Dict[str, Any]] = deque(maxlen=maxlen)
        self._maxlen = maxlen

    # ------------------------------------------------------------------ #
    # push
    # ------------------------------------------------------------------ #
    def push(
        self,
        *,
        kind: str,
        title: str,
        message: str = "",
        severity: str = "info",
        ref: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Create and store a notification item. Returns the stored item."""
        import time
        item: Dict[str, Any] = {
            "id": f"{int(time.time() * 1000)}-{next(_SEQ)}",
            "ts": time.time(),
            "kind": kind,
            "title": title,
            "message": message,
            "severity": severity,
            "unread": True,
            "ref": ref,
        }
        self._items.append(item)
        return item

    def push_alert(self, event: Any) -> Optional[Dict[str, Any]]:
        """Store a notification derived from an :class:`~argus.alerts.AlertEvent`."""
        data = event.to_dict()
        parts = [f"Kind: {data.get('label', 'unknown')}"]
        if data.get("match_label"):
            parts.append(f"match: {data['match_label']}")
        if data.get("zone_name"):
            parts.append(f"zone: {data['zone_name']}")
        severity = "high" if data.get("match_label") else "medium"
        return self.push(
            kind="alert",
            title=f"Alert · {data.get('rule', 'rule')}",
            message=" · ".join(parts),
            severity=severity,
            ref=data,
        )

    def push_behaviour(self, event: Any) -> Optional[Dict[str, Any]]:
        """Store a notification derived from a :class:`~argus.behaviour.BehaviourEvent`."""
        data = event.to_dict()
        if data["kind"] == "loitering":
            title = f"Loitering · {data.get('zone_name') or 'zone'}"
            message = (
                f"track #{data['track_id']} ({data['label']}) "
                f"in '{data.get('zone_name', '')}' for {data.get('dwell_s', 0)}s"
            )
            severity = "medium"
        else:
            title = f"Crossing · {data.get('line_name') or 'line'}"
            message = (
                f"track #{data['track_id']} ({data['label']}) crossed "
                f"({data.get('direction', '?')})"
            )
            severity = "info"
        return self.push(
            kind="behaviour",
            title=title,
            message=message,
            severity=severity,
            ref=data,
        )

    # ------------------------------------------------------------------ #
    # queries
    # ------------------------------------------------------------------ #
    def recent(self, limit: int = 50) -> List[Dict[str, Any]]:
        """Most recent items (newest first), each with a live ``unread`` flag."""
        items = list(self._items)[-limit:]
        items.reverse()
        return items

    def unread(self) -> List[Dict[str, Any]]:
        return [item for item in self._items if item["unread"]]

    def unread_count(self) -> int:
        return len(self.unread())

    # ------------------------------------------------------------------ #
    # read/acknowledgement
    # ------------------------------------------------------------------ #
    def mark_read(self, ids: Sequence[str]) -> int:
        """Mark the given ids as read. Returns how many were newly read."""
        wanted = set(ids)
        count = 0
        for item in self._items:
            if item["id"] in wanted and item["unread"]:
                item["unread"] = False
                count += 1
        return count

    def mark_all_read(self) -> int:
        count = 0
        for item in self._items:
            if item["unread"]:
                item["unread"] = False
                count += 1
        return count

    def clear(self) -> None:
        self._items.clear()
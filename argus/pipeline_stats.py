"""Rolling-window performance statistics for the detection pipeline.

Tracks per-stage latency (acquire, detect.<name>, embed, match, log),
overall FPS, and frame-skip counts with mean / p50 / p95 / p99 over a
configurable sliding window.  Designed for the "what number does the
surveillance-system CEO actually ask about" conversation.
"""

from __future__ import annotations

import json
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Sequence, Union


def _percentile(sorted_vals: Sequence[float], p: float) -> float:
    """Return the *p*-th percentile from a pre-sorted sequence."""
    if not sorted_vals:
        return 0.0
    idx = int(len(sorted_vals) * p / 100)
    return sorted_vals[min(idx, len(sorted_vals) - 1)]


@dataclass
class StageStats:
    """Aggregated latency for one pipeline stage."""

    mean: float = 0.0
    p50: float = 0.0
    p95: float = 0.0
    p99: float = 0.0
    calls: int = 0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "mean_ms": round(self.mean * 1000, 2),
            "p50_ms": round(self.p50 * 1000, 2),
            "p95_ms": round(self.p95 * 1000, 2),
            "p99_ms": round(self.p99 * 1000, 2),
            "calls": self.calls,
        }


class PipelineStats:
    """Rolling-window performance tracker for each pipeline stage.

    Parameters
    ----------
    window
        Number of recent samples retained per stage.  Percentiles and means
        are computed over this window.
    """

    def __init__(self, window: int = 120) -> None:
        self._window = window
        self._stages: Dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=window)
        )
        self._stage_counts: Dict[str, int] = defaultdict(int)
        self._frame_times: Deque[float] = deque(maxlen=window)
        self._frames_total: int = 0
        self._frames_skipped: int = 0
        self._skip_reasons: Dict[str, int] = defaultdict(int)
        self._t_start: float = time.time()

    # ------------------------------------------------------------------ #
    # recording
    # ------------------------------------------------------------------ #
    def record(self, stage: str, duration: float) -> None:
        """Record a single timing sample for *stage* (seconds)."""
        self._stages[stage].append(duration)
        self._stage_counts[stage] += 1

    def record_frame(self, total_time: float) -> None:
        """Record the wall-clock time for one complete frame cycle."""
        self._frame_times.append(time.time())
        self._frames_total += 1

    def skip_frame(self, reason: str = "behind") -> None:
        """Mark a frame as skipped."""
        self._frames_skipped += 1
        self._skip_reasons[reason] += 1

    # ------------------------------------------------------------------ #
    # queries
    # ------------------------------------------------------------------ #
    def stage(self, name: str) -> StageStats:
        """Aggregated stats for one stage."""
        vals = sorted(self._stages.get(name, ()))
        n = len(vals)
        return StageStats(
            mean=sum(vals) / n if n else 0.0,
            p50=_percentile(vals, 50),
            p95=_percentile(vals, 95),
            p99=_percentile(vals, 99),
            calls=self._stage_counts.get(name, 0),
        )

    @property
    def fps(self) -> float:
        """Measured end-to-end FPS over the rolling window."""
        ts = self._frame_times
        if len(ts) < 2:
            return 0.0
        dt = ts[-1] - ts[0]
        n = len(ts) - 1
        return n / dt if dt > 0 else 0.0

    @property
    def frames_total(self) -> int:
        return self._frames_total

    @property
    def frames_skipped(self) -> int:
        return self._frames_skipped

    @property
    def skip_rate(self) -> float:
        return self._frames_skipped / max(1, self._frames_total)

    @property
    def uptime(self) -> float:
        return time.time() - self._t_start

    def stage_names(self) -> List[str]:
        """All stage names that have been recorded."""
        return sorted(self._stages.keys())

    def summary(self) -> Dict[str, Any]:
        """Full summary dict suitable for JSON serialisation."""
        out: Dict[str, Any] = {
            "fps": round(self.fps, 2),
            "frames_total": self._frames_total,
            "frames_skipped": self._frames_skipped,
            "skip_rate_pct": round(self.skip_rate * 100, 2),
            "uptime_s": round(self.uptime, 1),
        }
        for name in self.stage_names():
            out[name] = self.stage(name).to_dict()
        return out

    def format_summary(self) -> str:
        """One-line human-readable summary for logging / CLI output."""
        parts = [f"fps={self.fps:5.1f}"]
        for name in ("acquire", "total"):
            s = self.stage(name)
            if s.calls > 0:
                parts.append(f"{name}={s.mean * 1000:6.1f}ms")
        for name in self.stage_names():
            if name.startswith("detect."):
                s = self.stage(name)
                if s.calls > 0:
                    short = name.split(".", 1)[1]
                    parts.append(f"{short}={s.mean * 1000:6.1f}ms")
        for name in ("embed", "match"):
            s = self.stage(name)
            if s.calls > 0:
                parts.append(f"{name}={s.mean * 1000:6.1f}ms")
        if self._frames_skipped:
            parts.append(f"skip={self.skip_rate * 100:4.1f}%")
        return "  ".join(parts)

    def reset(self) -> None:
        """Clear all recorded data."""
        self._stages.clear()
        self._stage_counts.clear()
        self._frame_times.clear()
        self._frames_total = 0
        self._frames_skipped = 0
        self._skip_reasons.clear()
        self._t_start = time.time()


# ------------------------------------------------------------------ #
# per-frame JSONL performance log
# ------------------------------------------------------------------ #
class PerfLogger:
    """Append one JSON line per frame with per-stage latencies.

    Output is designed for offline analysis (pandas, grafana, etc.).
    """

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh = open(self.path, "a")

    def log_frame(
        self,
        frame_index: int,
        stats: PipelineStats,
        *,
        frame_ts: float = 0.0,
        detectors_due: Optional[Dict[str, bool]] = None,
    ) -> None:
        """Write one JSON line for the current frame."""
        record: Dict[str, Any] = {
            "ts": frame_ts or time.time(),
            "frame_index": frame_index,
            "fps": round(stats.fps, 2),
        }
        if detectors_due:
            record["detectors_due"] = detectors_due

        for name in stats.stage_names():
            s = stats.stage(name)
            if s.calls > 0:
                record[name] = {
                    "mean_ms": s.mean * 1000,
                    "p50_ms": s.p50 * 1000,
                    "p95_ms": s.p95 * 1000,
                }
        self._fh.write(json.dumps(record) + "\n")
        self._fh.flush()

    def close(self) -> None:
        self._fh.flush()
        self._fh.close()

    def __enter__(self) -> "PerfLogger":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

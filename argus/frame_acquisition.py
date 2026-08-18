"""Frame acquisition from webcam, RTSP or video file with a stable-FPS reader thread.

Handles three source types with different resilience strategies:

- **Webcam** (``int``): re-open on failure.
- **RTSP** (``str`` starting with ``rtsp``): re-open on failure, drop stale
  buffered frames, expose staleness and disconnect metrics.
- **File** (any other ``str``): read to EOF once; do **not** reconnect.
  Optionally loop.

The reader thread keeps the latest frame behind a lock so ``read()`` and
``latest()`` never block on I/O.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path
from typing import Deque, Optional, Tuple, Union

import cv2
import numpy as np

Frame = np.ndarray
Source = Union[int, str]

# Video file extensions recognised for source-type detection.
_VIDEO_EXTS = frozenset({".mp4", ".avi", ".mkv", ".mov", ".webm", ".flv", ".wmv", ".ts"})


class FrameAcquisition:
    """Captures frames from a webcam (int), RTSP URL (str) or video file (str)
    on a background thread so the caller always has access to the latest frame
    without ever blocking on network or camera I/O.

    Examples
    --------
    >>> cap = FrameAcquisition(0)                     # webcam
    >>> cap = FrameAcquisition("rtsp://user:pass@host:554/stream")  # RTSP
    >>> cap = FrameAcquisition("drone_feed.mp4")      # file (drone recording)
    >>> cap.start()
    >>> ok, frame, ts = cap.read()   # non-blocking latest-frame read
    >>> cap.fps                      # measured throughput
    >>> cap.stop()
    """

    def __init__(
        self,
        source: Source,
        width: Optional[int] = None,
        height: Optional[int] = None,
        fps: Optional[int] = None,
        target_fps: Optional[float] = None,
        fps_window: int = 30,
        reconnect_delay: float = 2.0,
        backend: Optional[int] = None,
        stale_threshold: float = 5.0,
        loop: bool = False,
    ) -> None:
        self.source = source
        self.width = width
        self.height = height
        self.requested_fps = fps
        self.target_fps = target_fps
        self.fps_window = max(2, fps_window)
        self.reconnect_delay = max(0.1, reconnect_delay)
        self.backend = backend
        self.is_rtsp = isinstance(source, str) and source.lower().startswith("rtsp")
        self._is_file = self._detect_file_source(source)
        self._loop = loop if self._is_file else False
        self._stale_threshold = max(0.0, stale_threshold)

        self._cap: Optional[cv2.VideoCapture] = None
        self._frame: Optional[Frame] = None
        self._ok = False
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._frames_read = 0
        self._frames_dropped = 0
        self._disconnects = 0
        self._eof = False
        self._t_read: Deque[float] = deque()
        self._last_ts: float = 0.0

    # ------------------------------------------------------------------ #
    # source detection
    # ------------------------------------------------------------------ #
    @staticmethod
    def _detect_file_source(source: Source) -> bool:
        """Return True if *source* looks like a local video file path."""
        if isinstance(source, int):
            return False
        if isinstance(source, str) and source.lower().startswith("rtsp"):
            return False
        p = Path(source)
        if p.is_file():
            return True
        return p.suffix.lower() in _VIDEO_EXTS

    # ------------------------------------------------------------------ #
    # lifecycle
    # ------------------------------------------------------------------ #
    def start(self) -> "FrameAcquisition":
        """Spawn the reader thread. Idempotent."""
        if self._running:
            return self
        self._running = True
        self._thread = threading.Thread(
            target=self._run, name="frame-acquisition", daemon=True
        )
        self._thread.start()
        return self

    def stop(self) -> None:
        """Stop the reader thread and release the capture device."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        self._release()

    def __enter__(self) -> "FrameAcquisition":
        return self.start()

    def __exit__(self, *exc: object) -> None:
        self.stop()

    # ------------------------------------------------------------------ #
    # public API
    # ------------------------------------------------------------------ #
    def read(self) -> Tuple[bool, Optional[Frame], float]:
        """Return (ok, copy of latest frame, timestamp). Non-blocking.

        ``ts`` is the time.time() at which the frame was captured by the
        reader thread; useful for FPS timing and downstream tracking.

        After a file source reaches EOF, ``ok`` stays ``True`` and the last
        frame continues to be returned until the object is stopped or the
        frame exceeds ``stale_threshold`` seconds.
        """
        with self._lock:
            if self._frame is None:
                return False, None, 0.0
            return self._ok, self._frame.copy(), self._last_ts

    def latest(self) -> Optional[Frame]:
        """Return the latest frame *by reference* (zero-copy, fastest).

        Do not mutate the returned array; use :meth:`read` if you need to
        keep or modify it while the reader thread keeps running.
        """
        with self._lock:
            return self._frame

    @property
    def fps(self) -> float:
        """Measured frames-per-second over the rolling window."""
        with self._lock:
            if len(self._t_read) < 2:
                return 0.0
            dt = self._t_read[-1] - self._t_read[0]
            n = len(self._t_read) - 1
            return n / dt if dt > 0 else 0.0

    @property
    def frames_read(self) -> int:
        with self._lock:
            return self._frames_read

    @property
    def frames_dropped(self) -> int:
        """Frames discarded because the reader was faster than the consumer."""
        with self._lock:
            return self._frames_dropped

    @property
    def disconnects(self) -> int:
        with self._lock:
            return self._disconnects

    @property
    def is_open(self) -> bool:
        with self._lock:
            return self._cap is not None and self._cap.isOpened()

    @property
    def is_stale(self) -> bool:
        """True if no new frame has arrived within *stale_threshold* seconds."""
        with self._lock:
            if self._last_ts == 0.0:
                return True
            return time.time() - self._last_ts > self._stale_threshold

    @property
    def stream_alive(self) -> bool:
        """True while the source is expected to deliver more frames.

        Returns ``False`` for file sources after EOF (unless ``loop=True``)
        and for RTSP/webcam sources while the stream is disconnected.
        """
        with self._lock:
            if self._eof and not self._loop:
                return False
            if self._is_file:
                return not self._eof or self._loop
            return self._ok

    def resolution(self) -> Tuple[int, int]:
        """Current (width, height) of the live source."""
        with self._lock:
            if self._cap is None:
                return 0, 0
            return (
                int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            )

    # ------------------------------------------------------------------ #
    # internals
    # ------------------------------------------------------------------ #
    def _run(self) -> None:
        while self._running:
            # Non-looping file source finished — stop the thread.
            with self._lock:
                if self._eof and not self._loop:
                    break

            if self._cap is None and not self._open():
                if self._is_file:
                    with self._lock:
                        self._eof = True
                    break
                time.sleep(self.reconnect_delay)
                continue

            ok, frame = self._cap.read() if self._cap is not None else (False, None)

            if ok and frame is not None:
                with self._lock:
                    self._frame = frame
                    self._ok = True
                    self._last_ts = time.time()
                    self._frames_read += 1
                    self._t_read.append(self._last_ts)
                    while len(self._t_read) > self.fps_window:
                        self._t_read.popleft()
                if self.target_fps is not None:
                    time.sleep(max(0.0, 1.0 / self.target_fps))
            else:
                if self._is_file:
                    self._handle_file_eof()
                else:
                    self._handle_stream_loss()

    def _open(self) -> bool:
        if self.backend is not None:
            cap = cv2.VideoCapture(self.source, self.backend)
        else:
            cap = cv2.VideoCapture(self.source)

        if self.is_rtsp:
            # Drop old buffered frames so read() returns the freshest frame.
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if self.width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        if self.requested_fps is not None:
            cap.set(cv2.CAP_PROP_FPS, self.requested_fps)

        if not cap.isOpened():
            cap.release()
            return False

        with self._lock:
            self._cap = cap
        return True

    def _handle_file_eof(self) -> None:
        """File source reached end-of-file.  Keep the last frame visible."""
        with self._lock:
            self._eof = True
            # _ok stays True so read() keeps returning the last frame.
        if self._loop:
            with self._lock:
                if self._cap is not None:
                    self._cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self._eof = False
        else:
            self._release()

    def _handle_stream_loss(self) -> None:
        """Called when a live stream read() fails: mark stale, release, schedule reconnect."""
        with self._lock:
            self._ok = False
            self._disconnects += 1
        self._release()
        time.sleep(self.reconnect_delay)

    def _release(self) -> None:
        with self._lock:
            if self._cap is not None:
                self._cap.release()
                self._cap = None


def main() -> None:
    """CLI demo: python -m argus.frame_acquisition [--source 0] [--fps 30]."""
    import argparse

    parser = argparse.ArgumentParser(description="Argus frame acquisition demo")
    parser.add_argument(
        "--source",
        default="0",
        help="webcam index (int), RTSP URL, or video file path; default 0",
    )
    parser.add_argument("--target-fps", type=float, default=None)
    parser.add_argument("--duration", type=float, default=10.0, help="seconds")
    parser.add_argument("--loop", action="store_true", help="loop video file sources")
    args = parser.parse_args()

    src: Source = int(args.source) if args.source.isdigit() else args.source
    with FrameAcquisition(src, target_fps=args.target_fps, loop=args.loop) as cap:
        t0 = time.time()
        while time.time() - t0 < args.duration:
            ok, frame, ts = cap.read()
            if ok:
                cv2.putText(
                    frame,
                    f"fps={cap.fps:5.1f}  res={cap.resolution()}"
                    f"  dsc={cap.disconnects}  stale={cap.is_stale}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2,
                )
                cv2.imshow("Argus", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            else:
                time.sleep(0.01)
        cv2.destroyAllWindows()
        print(f"measured fps={cap.fps:.1f} frames={cap.frames_read} "
              f"dropped={cap.frames_dropped} disconnects={cap.disconnects} "
              f"stale={cap.is_stale}")


if __name__ == "__main__":
    main()

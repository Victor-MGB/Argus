"""Model file management: cached downloads for the detector backends.

Face detection (YuNet) and object detection (YOLOv8n) both need a weights
file on first use. This module downloads them on demand into a single cache
directory (``$ARGUS_MODEL_DIR`` or ``~/.cache/argus/models``) so all
detectors share one location and can be used offline after the first run.
"""

from __future__ import annotations

import os
import sys
import urllib.request
from pathlib import Path
from typing import Optional

YUNET_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

YOLO8N_FILENAME = "yolov8n.pt"
YOLO8N_URL = (
    "https://github.com/ultralytics/assets/releases/download/"
    "v8.3.0/yolov8n.pt"
)


def model_dir() -> Path:
    """Return the model cache directory, creating it if needed."""
    path = Path(os.environ.get("ARGUS_MODEL_DIR", Path.home() / ".cache" / "argus" / "models"))
    path.mkdir(parents=True, exist_ok=True)
    return path


def ensure_model(filename: str, url: str, cache_dir: Optional[Path] = None) -> Path:
    """Return the local path for ``filename``, downloading it if missing.

    Downloads are skipped when the file already exists so repeated runs are
    fully offline once the weights have been fetched once.
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else model_dir()
    path = cache_dir / filename
    if path.is_file() and path.stat().st_size > 0:
        return path

    print(f"downloading {url} -> {path}", file=sys.stderr)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    try:
        with urllib.request.urlopen(url) as resp, open(tmp, "wb") as fh:
            total = int(resp.headers.get("Content-Length", 0))
            written = 0
            while True:
                chunk = resp.read(1 << 16)
                if not chunk:
                    break
                fh.write(chunk)
                written += len(chunk)
                if total:
                    pct = 100.0 * written / total
                    print(f"\r  {filename}: {pct:5.1f}%", end="", file=sys.stderr)
        print(f"\r  {filename}: done           ", file=sys.stderr)
        tmp.replace(path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return path


def yunet_model_path(cache_dir: Optional[Path] = None) -> Path:
    """Path to the YuNet face-detection ONNX model, downloading if needed."""
    return ensure_model(YUNET_FILENAME, YUNET_URL, cache_dir)


def yolo8n_model_path(cache_dir: Optional[Path] = None) -> Path:
    """Path to the YOLOv8n weights, downloading if needed."""
    return ensure_model(YOLO8N_FILENAME, YOLO8N_URL, cache_dir)

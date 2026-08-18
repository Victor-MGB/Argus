"""Face embedding extraction using ArcFace (ONNX) via onnxruntime.

Crops detected face regions, resizes and normalises them, and extracts
L2-normalized 512-D embeddings through a MobileFaceNet ArcFace ONNX model.
The embeddings are suitable for cosine-similarity matching in a watchlist.

Requires the ``onnxruntime`` package and an ArcFace ONNX model.  The
recommended model is ``w600k_mbf.onnx`` from the InsightFace ``buffalo_sc``
package; see :meth:`arcface_model_path` for the default download URL.
"""

from __future__ import annotations

import io
import logging
import zipfile
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np

from .detection import Detection, Frame

logger = logging.getLogger(__name__)

_ARCFACE_FILENAME = "w600k_mbf.onnx"
_BUFFALO_SC_URL = (
    "https://github.com/deepinsight/insightface/releases/download/"
    "v0.7/buffalo_sc.zip"
)

# ArcFace preprocessing constants.
_MEAN = np.array([127.5, 127.5, 127.5], dtype=np.float32)
_STD = np.array([128.0, 128.0, 128.0], dtype=np.float32)


def arcface_model_path(cache_dir: Optional[Path] = None) -> Path:
    """Return (and download if needed) the ArcFace ONNX model path.

    Downloads the InsightFace ``buffalo_sc`` package and extracts the
    ``w600k_mbf.onnx`` recognition model from it.
    """
    from .models import ensure_model, model_dir

    target_dir = cache_dir or model_dir()
    model_path = target_dir / _ARCFACE_FILENAME
    if model_path.is_file() and model_path.stat().st_size > 0:
        return model_path

    import sys
    import urllib.request

    print(f"downloading {_BUFFALO_SC_URL} -> {target_dir}", file=sys.stderr)
    tmp = target_dir / "buffalo_sc.zip.part"
    target_dir.mkdir(parents=True, exist_ok=True)
    try:
        with urllib.request.urlopen(_BUFFALO_SC_URL) as resp, open(tmp, "wb") as fh:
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
                    print(f"\r  buffalo_sc.zip: {pct:5.1f}%", end="", file=sys.stderr)
        print(f"\r  buffalo_sc.zip: done           ", file=sys.stderr)

        with zipfile.ZipFile(tmp) as zf:
            for name in zf.namelist():
                if name.endswith(_ARCFACE_FILENAME):
                    data = zf.read(name)
                    with open(model_path, "wb") as out:
                        out.write(data)
                    break
            else:
                raise FileNotFoundError(
                    f"{_ARCFACE_FILENAME} not found inside buffalo_sc.zip; "
                    f"contents: {zf.namelist()}"
                )
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    finally:
        tmp.unlink(missing_ok=True)

    return model_path


class FaceEmbedder:
    """Extract L2-normalised embeddings for detected face regions.

    Parameters
    ----------
    model_path
        Path to an ArcFace ONNX model.  Defaults to the cached InsightFace
        ``w600k_mbf`` model (downloaded on first use).
    input_size
        ``(width, height)`` expected by the model.  ArcFace models typically
        expect ``(112, 112)``.
    pad_ratio
        Fractional padding applied around each face bbox before cropping to
        capture more facial context.  0.2 means 20 % expansion on each side.
    """

    name = "arcface"

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        input_size: Tuple[int, int] = (112, 112),
        pad_ratio: float = 0.2,
    ) -> None:
        try:
            import onnxruntime as ort  # type: ignore[import-untyped]
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for face embedding extraction.  "
                "Install it with: pip install onnxruntime"
            ) from exc

        if model_path is None:
            model_path = arcface_model_path()
        self.model_path = Path(model_path)
        self.input_size = input_size
        self.pad_ratio = pad_ratio

        self._session = ort.InferenceSession(
            str(self.model_path), providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        self._embedding_dim: Optional[int] = None

    # ------------------------------------------------------------------
    # public API
    # ------------------------------------------------------------------
    @property
    def embedding_dim(self) -> int:
        """Dimensionality of the output embedding vector."""
        if self._embedding_dim is None:
            dummy = np.zeros(
                (1, 3, self.input_size[1], self.input_size[0]), dtype=np.float32
            )
            out = self._session.run(None, {self._input_name: dummy})[0]
            self._embedding_dim = int(out.shape[1])
        return self._embedding_dim

    def embed(
        self,
        frame: Frame,
        detections: List[Detection],
    ) -> List[Tuple[Detection, np.ndarray]]:
        """Return ``(detection, embedding)`` pairs for every face detection.

        Only face-kind detections are processed; others are silently skipped.
        If the embedder fails on an individual face it is dropped from the
        result rather than raising.
        """
        results: List[Tuple[Detection, np.ndarray]] = []
        for det in detections:
            if det.kind != "face":
                continue
            try:
                crop = self._crop_face(frame, det)
                preprocessed = self._preprocess(crop)
                embedding = self._run_inference(preprocessed)
                embedding = self._normalize(embedding)
                results.append((det, embedding))
            except Exception:
                logger.debug("embedding failed for detection %s", det, exc_info=True)
        return results

    def embed_single(
        self, frame: Frame, bbox: Tuple[float, float, float, float]
    ) -> np.ndarray:
        """Extract an embedding for a single bounding box (used for enrollment)."""
        crop = self._crop_face_from_bbox(frame, bbox)
        preprocessed = self._preprocess(crop)
        embedding = self._run_inference(preprocessed)
        return self._normalize(embedding)

    def close(self) -> None:
        """Release the ONNX session."""
        self._session = None  # type: ignore[assignment]

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------
    def _crop_face(self, frame: Frame, det: Detection) -> np.ndarray:
        return self._crop_face_from_bbox(frame, det.bbox)

    def _crop_face_from_bbox(
        self, frame: Frame, bbox: Tuple[float, float, float, float]
    ) -> np.ndarray:
        """Crop a padded region around ``bbox`` and return the BGR crop."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        pad_x, pad_y = bw * self.pad_ratio, bh * self.pad_ratio
        cx1 = max(0, int(x1 - pad_x))
        cy1 = max(0, int(y1 - pad_y))
        cx2 = min(w, int(x2 + pad_x))
        cy2 = min(h, int(y2 + pad_y))
        crop = frame[cy1:cy2, cx1:cx2]
        if crop.size == 0:
            raise ValueError("empty face crop")
        return crop

    def _preprocess(self, face_bgr: np.ndarray) -> np.ndarray:
        """Resize to ``input_size``, convert BGR->RGB, normalise, CHW."""
        resized = cv2.resize(
            face_bgr, self.input_size, interpolation=cv2.INTER_LINEAR
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32)
        blob = (blob - _MEAN) / _STD
        blob = blob.transpose(2, 0, 1)  # HWC -> CHW
        return np.expand_dims(blob, axis=0)  # add batch dim

    def _run_inference(self, blob: np.ndarray) -> np.ndarray:
        """Run a single forward pass and return the raw embedding."""
        outputs = self._session.run(None, {self._input_name: blob})
        return outputs[0].flatten().astype(np.float32)

    @staticmethod
    def _normalize(embedding: np.ndarray) -> np.ndarray:
        """L2-normalise the embedding so cosine similarity == dot product."""
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding = embedding / norm
        return embedding

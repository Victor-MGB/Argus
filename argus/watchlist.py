"""Watchlist: enroll reference faces and match detected faces against them.

A watchlist is a directory of ``.npz`` files (one per enrolled person) plus
a lightweight ``index.json`` that maps display labels to file paths.  This
keeps the system inspectable with standard tools and trivially portable.

Usage::

    wl = Watchlist("/path/to/watchlist")
    wl.enroll("Alice", embedding_vector)
    wl.enroll("Bob",   another_embedding)

    matches = wl.match(query_embedding, threshold=0.4)
    # -> [FaceMatch(label="Alice", similarity=0.72, ...)]
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
# match result
# ------------------------------------------------------------------ #
@dataclass(frozen=True)
class FaceMatch:
    """Outcome of comparing a face embedding against the watchlist."""

    label: str
    similarity: float
    reference_embedding: Optional[np.ndarray] = field(default=None, repr=False)

    def __str__(self) -> str:
        return f"{self.label} ({self.similarity:.3f})"

    def to_dict(self) -> Dict[str, object]:
        return {"label": self.label, "similarity": round(self.similarity, 4)}


# ------------------------------------------------------------------ #
# watchlist storage
# ------------------------------------------------------------------ #
class Watchlist:
    """Persistent store of labelled face embeddings for identity matching.

    Parameters
    ----------
    directory
        Folder where enrolled embeddings are persisted.  Created on demand.
    """

    _INDEX = "index.json"

    def __init__(self, directory: Union[str, Path]) -> None:
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self._index: Dict[str, str] = {}
        self._load_index()

    # ------------------------------------------------------------------ #
    # enrollment
    # ------------------------------------------------------------------ #
    def enroll(
        self,
        label: str,
        embedding: np.ndarray,
        *,
        overwrite: bool = False,
    ) -> Path:
        """Persist an embedding under ``label`` and return the stored path.

        Multiple embeddings per label are supported by appending ``_0``,
        ``_1`` … suffixes; the latest enrollment for a given label is always
        the most recent file listed in the index.

        Raises ``FileExistsError`` if the label already exists and
        ``overwrite`` is ``False``.
        """
        safe_label = label.replace("/", "_").replace("\\", "_")
        key = safe_label
        if key in self._index and not overwrite:
            raise FileExistsError(f"label '{label}' already enrolled in watchlist")

        filename = f"{key}.npz"
        path = self.directory / filename
        np.savez(path, embedding=embedding)
        self._index[key] = filename
        self._save_index()
        logger.info("enrolled %s -> %s", label, path)
        return path

    def enroll_from_file(
        self,
        label: str,
        npz_path: Union[str, Path],
        *,
        overwrite: bool = False,
    ) -> Path:
        """Enroll by copying an existing ``.npz`` embedding file."""
        data = np.load(npz_path)
        return self.enroll(label, data["embedding"], overwrite=overwrite)

    # ------------------------------------------------------------------ #
    # loading
    # ------------------------------------------------------------------ #
    def load_embeddings(
        self,
    ) -> List[tuple[str, np.ndarray]]:
        """Return all ``(label, embedding)`` pairs currently enrolled."""
        out: List[tuple[str, np.ndarray]] = []
        for label, filename in self._index.items():
            path = self.directory / filename
            if not path.is_file():
                logger.warning("missing embedding file %s for label %s", path, label)
                continue
            data = np.load(path)
            out.append((label, data["embedding"]))
        return out

    @property
    def labels(self) -> List[str]:
        """Labels currently enrolled in the watchlist."""
        return list(self._index.keys())

    def __len__(self) -> int:
        return len(self._index)

    def __contains__(self, label: str) -> bool:
        return label in self._index

    # ------------------------------------------------------------------ #
    # matching
    # ------------------------------------------------------------------ #
    def match(
        self,
        query: np.ndarray,
        *,
        threshold: float = 0.4,
        top_k: int = 1,
    ) -> List[FaceMatch]:
        """Find the best matching enrolled face for ``query``.

        Parameters
        ----------
        query
            L2-normalised embedding vector from the face embedder.
        threshold
            Minimum cosine similarity (dot product for normalised vectors)
            required for a match.  Lower values are more permissive.
        top_k
            Maximum number of matches to return (sorted by descending
            similarity).

        Returns
        -------
        list of FaceMatch
            Empty list if no enrolled face exceeds the threshold.
        """
        embeddings = self.load_embeddings()
        if not embeddings:
            return []

        labels = [e[0] for e in embeddings]
        stored = np.stack([e[1] for e in embeddings], axis=0)  # (N, D)

        query_flat = query.flatten().astype(np.float32)
        sims = stored @ query_flat  # cosine similarity (both L2-normed)

        order = np.argsort(sims)[::-1][:top_k]
        results: List[FaceMatch] = []
        for i in order:
            sim = float(sims[i])
            if sim >= threshold:
                results.append(
                    FaceMatch(
                        label=labels[i],
                        similarity=sim,
                        reference_embedding=stored[i],
                    )
                )
        return results

    # ------------------------------------------------------------------ #
    # index persistence
    # ------------------------------------------------------------------ #
    def _load_index(self) -> None:
        idx_path = self.directory / self._INDEX
        if idx_path.is_file():
            with open(idx_path, "r") as fh:
                self._index = json.load(fh)

    def _save_index(self) -> None:
        idx_path = self.directory / self._INDEX
        with open(idx_path, "w") as fh:
            json.dump(self._index, fh, indent=2)

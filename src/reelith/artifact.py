"""Artifact triplet loader: embeddings.bin + films.sidecar.parquet + meta.json.

The binary format is the only data contract between `reelith.prep` and the Rust
engine, so parsing lives here once and both sides read the same rules.
"""

from __future__ import annotations

import json
import re
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

MAGIC = b"LREC"
VERSION = 1
HEADER = struct.Struct("<4sIII")  # magic, version, n_rows, dim


class ArtifactError(RuntimeError):
    """Raised when the artifact triplet is missing, corrupt, or inconsistent."""


def normalize_title(title: str) -> str:
    """Case/punctuation-insensitive key for title matching (years are separate)."""
    return re.sub(r"[^a-z0-9]+", "", title.lower())


@dataclass(frozen=True)
class Film:
    film_id: int
    row: int
    slug: str
    title: str
    year: int | None
    runtime_minutes: int | None
    director: str | None
    genres: tuple[str, ...]
    themes: tuple[str, ...]
    hilbert_rank: int


class Artifact:
    """Memory-mapped embedding matrix plus metadata lookups."""

    def __init__(self, directory: str | Path) -> None:
        self.dir = Path(directory)
        self.embeddings, self.films = self._load()

    # -- loading ---------------------------------------------------------
    def _load(self) -> tuple[np.ndarray, list[Film]]:
        bin_path = self.dir / "embeddings.bin"
        sidecar = self.dir / "films.sidecar.parquet"
        for p in (bin_path, sidecar):
            if not p.exists():
                raise ArtifactError(
                    f"missing {p.name} in {self.dir}. Build one with: "
                    "python -m reelith.prep build  (or 'prep fixture' for tests)"
                )

        raw = bin_path.read_bytes()
        if len(raw) < HEADER.size:
            raise ArtifactError(f"{bin_path.name} is truncated (no header)")
        magic, version, n_rows, dim = HEADER.unpack_from(raw, 0)
        if magic != MAGIC:
            raise ArtifactError(f"{bin_path.name}: bad magic {magic!r}, expected {MAGIC!r}")
        if version != VERSION:
            raise ArtifactError(f"{bin_path.name}: unsupported format version {version}")
        expected = HEADER.size + n_rows * dim * 4
        if len(raw) != expected:
            raise ArtifactError(
                f"{bin_path.name}: size {len(raw)} != expected {expected} for {n_rows}x{dim}"
            )

        matrix = np.frombuffer(raw, dtype="<f4", count=n_rows * dim, offset=HEADER.size)
        self.matrix = matrix.reshape(n_rows, dim).astype(np.float32, copy=False)

        table = pq.read_table(sidecar).to_pydict()
        films = [
            Film(
                film_id=int(table["film_id"][i]),
                row=i,
                slug=table["slug"][i],
                title=table["title"][i],
                year=table["year"][i],
                runtime_minutes=table["runtime_minutes"][i],
                director=table["director"][i],
                genres=tuple(table["genres"][i] or ()),
                themes=tuple(table["themes"][i] or ()),
                hilbert_rank=int(table["hilbert_rank"][i]),
            )
            for i in range(len(table["film_id"]))
        ]
        if len(films) != n_rows:
            raise ArtifactError(f"{sidecar.name} has {len(films)} rows, matrix has {n_rows}")
        return self.matrix, films

    # -- lookups ---------------------------------------------------------
    @property
    def rows(self) -> int:
        return self.matrix.shape[0]

    @property
    def dim(self) -> int:
        return self.matrix.shape[1]

    def vector(self, row: int) -> np.ndarray:
        return self.matrix[row]

    def by_slug(self, slug: str) -> Film | None:
        return self._slug_index().get(slug.lower())

    def by_film_id(self, film_id: int) -> Film | None:
        """One film by its id — the id `query_embedding_space` hands out."""
        return self._id_index().get(int(film_id))

    def by_title(self, title: str, year: int | None = None) -> Film | None:
        key = normalize_title(title)
        candidates = self._title_index().get(key, [])
        if not candidates:
            # Fall back to a prefix match so "Alien" finds "Alien (1979)".
            candidates = self._prefix_candidates(key)
        if not candidates:
            return None
        if year is not None:
            # A known year must not silently bind to a different film: the 2026
            # "Sense and Sensibility" is not the 1995 one, and treating it as
            # such would mask the wrong film and poison the centroid.
            same_year = [f for f in candidates if f.year == year]
            if same_year:
                return same_year[0]
            # Undated data is only usable when nothing contradicts it. If dated
            # rivals exist and none matches, the title is ambiguous -> miss.
            if any(f.year is not None for f in candidates):
                return None
            return candidates[0]
        return candidates[0]

    def fuzzy_title(self, title: str, cutoff: float = 0.9) -> Film | None:
        """Closest title by normalized similarity, or None.

        Uses difflib's C-level `get_close_matches` over the normalized-title
        keys instead of scoring every film: 138k titles took ~1.5 s per anchor,
        this is ~40 ms.

        Two tie-breaks matter. `get_close_matches` orders equal scores by
        string, but the full scan this replaces kept the first best-scoring
        title in insertion order; and it only returns the top `n`, so a wide
        tie can hide the earlier title. Both are re-resolved here to keep the
        same answer as the original scan.
        """
        import difflib

        target = normalize_title(title)
        if not target:
            return None
        index = self._title_index()
        # n must cover the whole tie set, so take every candidate above the
        # cutoff and pick among them.
        matches = difflib.get_close_matches(target, index, n=len(index), cutoff=cutoff)
        if not matches:
            return None
        pos = self._title_pos()
        best = max(
            matches,
            key=lambda k: (difflib.SequenceMatcher(None, target, k).ratio(), -pos[k]),
        )
        return index[best][0] if index[best] else None

    def _slug_index(self) -> dict[str, Film]:
        if not hasattr(self, "_slugs"):
            self._slugs = {f.slug.lower(): f for f in self.films}
        return self._slugs

    def _id_index(self) -> dict[int, Film]:
        if not hasattr(self, "_ids"):
            self._ids = {f.film_id: f for f in self.films}
        return self._ids

    def _title_index(self) -> dict[str, list[Film]]:
        if not hasattr(self, "_titles"):
            idx: dict[str, list[Film]] = {}
            for f in self.films:
                idx.setdefault(normalize_title(f.title), []).append(f)
            self._titles = idx
        return self._titles

    def _sorted_title_keys(self) -> list[str]:
        if not hasattr(self, "_sorted_keys"):
            self._sorted_keys = sorted(self._title_index())
        return self._sorted_keys

    def _title_pos(self) -> dict[str, int]:
        """Insertion position of each normalized title (first appearance).

        The cache attribute is named `_positions`, not `_title_pos`: an
        attribute with the same name as the method would shadow it, and
        `hasattr` would then always be true.
        """
        if not hasattr(self, "_positions"):
            self._positions = {k: i for i, k in enumerate(self._title_index())}
        return self._positions

    def _prefix_candidates(self, key: str) -> list[Film]:
        """Films whose normalized title starts with `key`.

        The original scanned every title and kept the first prefix hit in
        insertion order; bisect over the sorted keys finds the same candidates
        in O(log n) instead of O(138k) per lookup. Normalized titles are
        [a-z0-9] only, so `key + "\\uffff"` bounds the range above it.
        """
        import bisect

        keys = self._sorted_title_keys()
        lo = bisect.bisect_left(keys, key)
        hi = bisect.bisect_left(keys, key + "\uffff")
        if lo >= hi:
            return []
        pos = self._title_pos()
        best = min(keys[lo:hi], key=lambda k: pos[k])
        return self._title_index()[best]

    def rows_matching(
        self,
        director: str | None = None,
        year_min: int | None = None,
        year_max: int | None = None,
        runtime_max: int | None = None,
    ) -> np.ndarray:
        """Rows passing the hard metadata filters the LLM supplies."""
        out = []
        d = director.casefold() if director else None
        for f in self.films:
            if d and (not f.director or d not in f.director.casefold()):
                continue
            if year_min is not None and (f.year is None or f.year < year_min):
                continue
            if year_max is not None and (f.year is None or f.year > year_max):
                continue
            if runtime_max is not None and (
                f.runtime_minutes is None or f.runtime_minutes > runtime_max
            ):
                continue
            out.append(f.row)
        return np.asarray(out, dtype=np.int64)

    def meta(self) -> dict:
        return json.loads((self.dir / "meta.json").read_text())

    @staticmethod
    def load(directory: str | Path) -> Artifact:
        return Artifact(directory)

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

    def by_title(self, title: str, year: int | None = None) -> Film | None:
        key = normalize_title(title)
        candidates = self._title_index().get(key, [])
        if not candidates:
            # Fall back to a prefix match so "Alien" finds "Alien (1979)".
            for k, films in self._title_index().items():
                if k.startswith(key):
                    candidates = films
                    break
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

    def _slug_index(self) -> dict[str, Film]:
        if not hasattr(self, "_slugs"):
            self._slugs = {f.slug.lower(): f for f in self.films}
        return self._slugs

    def _title_index(self) -> dict[str, list[Film]]:
        if not hasattr(self, "_titles"):
            idx: dict[str, list[Film]] = {}
            for f in self.films:
                idx.setdefault(normalize_title(f.title), []).append(f)
            self._titles = idx
        return self._titles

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

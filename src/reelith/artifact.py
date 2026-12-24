"""Artifact triplet loader: embeddings.bin + films.sidecar.parquet + meta.json.

The binary format is the only data contract between `reelith.prep` and the Rust
engine, so parsing lives here once and both sides read the same rules.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

MAGIC = b"LREC"
VERSION = 1
HEADER = struct.Struct("<4sIII")  # magic, version, n_rows, dim
DELTA_NAME = "delta.parquet"
MERGED_BIN = "embeddings.merged.bin"
# ponytail: a slug suffix past this is part of the title ("Blade Runner 2049"), not a
# release year. Goes away once the index carries real years.
LAST_RELEASE_YEAR = 2030
GENRE_ALIASES = {"sci-fi": "science fiction", "scifi": "science fiction", "sf": "science fiction"}


class ArtifactError(RuntimeError):
    """Raised when the artifact triplet is missing, corrupt, or inconsistent."""


def normalize_title(title: str) -> str:
    """Case/punctuation-insensitive key for title matching (years are separate)."""
    folded = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "", folded.lower())


def slug_film_id(slug: str) -> int:
    """Stable 63-bit positive integer id derived from a film's Letterboxd slug."""
    digest = hashlib.blake2b(slug.strip().lower().encode("utf-8"), digest_size=8).digest()
    return (int.from_bytes(digest, "big") & ((1 << 63) - 1)) or 1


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
    imdb_id: str | None = None
    rating_count: int | None = None
    cast: tuple[str, ...] = ()
    tmdb_id: int | None = None


class Artifact:
    """Memory-mapped embedding matrix plus metadata lookups."""

    def __init__(self, directory: str | Path, *, include_delta: bool = True) -> None:
        self.dir = Path(directory)
        self.embeddings_path = self.dir / "embeddings.bin"
        self.delta_count = 0
        self._include_delta = include_delta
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
        n = len(table["film_id"])
        imdb_ids = table.get("imdb_id")
        rating_counts = table.get("rating_count")
        casts = table.get("cast")
        tmdb_ids = table.get("tmdb_id")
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
                imdb_id=imdb_ids[i] if imdb_ids is not None else None,
                rating_count=(
                    int(rating_counts[i])
                    if rating_counts is not None and rating_counts[i] is not None
                    else None
                ),
                cast=tuple(casts[i] or ()) if casts is not None else (),
                tmdb_id=(
                    int(tmdb_ids[i]) if tmdb_ids is not None and tmdb_ids[i] is not None else None
                ),
            )
            for i in range(n)
        ]
        if len(films) != n_rows:
            raise ArtifactError(f"{sidecar.name} has {len(films)} rows, matrix has {n_rows}")

        delta_path = self.dir / DELTA_NAME
        if self._include_delta and delta_path.exists():
            self.matrix, films = self._apply_delta(bin_path, delta_path, self.matrix, films)
        return self.matrix, films

    def _apply_delta(
        self,
        bin_path: Path,
        delta_path: Path,
        base_matrix: np.ndarray,
        base_films: list[Film],
    ) -> tuple[np.ndarray, list[Film]]:
        """Append non-duplicate folded-in rows from `delta.parquet` and cache merged binary."""
        from reelith.prep.hilbert import hilbert_ranks

        table = pq.read_table(delta_path).to_pydict()
        n_delta = len(table.get("film_id") or ())
        if n_delta == 0:
            return base_matrix, base_films

        base_slugs = {f.slug.lower() for f in base_films}
        base_tmdb = {f.tmdb_id for f in base_films if f.tmdb_id is not None}
        base_imdb = {f.imdb_id.lower() for f in base_films if f.imdb_id}
        dim = base_matrix.shape[1]

        new_rows: list[Film] = []
        new_vecs: list[np.ndarray] = []
        base_n = len(base_films)
        for i in range(n_delta):
            slug = table["slug"][i]
            tmdb_id = int(table["tmdb_id"][i]) if table["tmdb_id"][i] is not None else None
            imdb_id = table["imdb_id"][i]
            if (
                slug.lower() in base_slugs
                or (tmdb_id is not None and tmdb_id in base_tmdb)
                or (imdb_id and imdb_id.lower() in base_imdb)
            ):
                continue
            vec = np.asarray(table["embedding"][i], dtype=np.float32)
            if vec.shape != (dim,) or not np.isfinite(vec).all():
                continue
            norm = float(np.linalg.norm(vec))
            if norm <= 1e-8:
                continue
            new_vecs.append((vec / norm).astype("<f4"))
            base_slugs.add(slug.lower())
            if tmdb_id is not None:
                base_tmdb.add(tmdb_id)
            if imdb_id:
                base_imdb.add(imdb_id.lower())
            rc = table["rating_count"][i]
            new_rows.append(
                Film(
                    film_id=int(table["film_id"][i]),
                    row=base_n + len(new_rows),
                    slug=slug,
                    title=table["title"][i],
                    year=table["year"][i],
                    runtime_minutes=table["runtime_minutes"][i],
                    director=table["director"][i],
                    genres=tuple(table["genres"][i] or ()),
                    themes=tuple(table["themes"][i] or ()),
                    hilbert_rank=0,
                    imdb_id=imdb_id,
                    rating_count=int(rc) if rc is not None else None,
                    cast=tuple(table["cast"][i] or ()),
                    tmdb_id=tmdb_id,
                )
            )

        if not new_rows:
            return base_matrix, base_films

        combined = np.vstack([base_matrix, np.asarray(new_vecs, dtype=np.float32)]).astype(
            "<f4", copy=False
        )
        ranks = hilbert_ranks(combined)
        all_films = [
            Film(
                film_id=f.film_id,
                row=f.row,
                slug=f.slug,
                title=f.title,
                year=f.year,
                runtime_minutes=f.runtime_minutes,
                director=f.director,
                genres=f.genres,
                themes=f.themes,
                hilbert_rank=int(ranks[idx]),
                imdb_id=f.imdb_id,
                rating_count=f.rating_count,
                cast=f.cast,
                tmdb_id=f.tmdb_id,
            )
            for idx, f in enumerate([*base_films, *new_rows])
        ]

        merged = self.dir / MERGED_BIN
        if self._needs_merged_write(merged, bin_path, delta_path, combined.shape):
            header = HEADER.pack(MAGIC, VERSION, combined.shape[0], combined.shape[1])
            tmp = merged.with_suffix(".bin.part")
            tmp.write_bytes(header + combined.tobytes())
            tmp.replace(merged)
        self.embeddings_path = merged
        self.delta_count = len(new_rows)
        return combined, all_films

    @staticmethod
    def _needs_merged_write(
        merged: Path, bin_path: Path, delta_path: Path, shape: tuple[int, int]
    ) -> bool:
        if not merged.exists():
            return True
        m_mtime = merged.stat().st_mtime
        if m_mtime < bin_path.stat().st_mtime or m_mtime < delta_path.stat().st_mtime:
            return True
        expected = HEADER.size + shape[0] * shape[1] * 4
        if merged.stat().st_size != expected:
            return True
        with merged.open("rb") as f:
            raw = f.read(HEADER.size)
        if len(raw) < HEADER.size:
            return True
        magic, version, n_rows, dim = HEADER.unpack_from(raw, 0)
        return (magic, version, n_rows, dim) != (MAGIC, VERSION, shape[0], shape[1])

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

    def by_imdb_id(self, imdb_id: str) -> Film | None:
        key = imdb_id.strip().lower()
        return self._imdb_index().get(key) if key else None

    def by_tmdb_id(self, tmdb_id: int) -> Film | None:
        return self._tmdb_index().get(int(tmdb_id))

    def by_title(self, title: str, year: int | None = None) -> Film | None:
        """The film a person means by `title`.

        Without a year, the most-watched film of that name wins. The shipped
        index is ordered by rating count, so that is the lowest row.
        """
        key = normalize_title(title)
        if not key:
            # A non-Latin title normalizes to "", which prefixes every film.
            return None
        exact = self._title_index().get(key, [])
        # "Parasite 2019" is also "Parasite".
        aliases = self._year_alias_index().get(key, [])
        if year is None:
            heads = [*exact[:1], *aliases[:1]]
            if heads:
                return min(heads, key=lambda f: f.row)
        # Fall back to a prefix match for a partial title.
        candidates = exact or ([] if aliases else self._prefix_candidates(key))
        if year is None:
            return candidates[0] if candidates else None
        # A known year must not silently bind to a different film: the 2026
        # "Sense and Sensibility" is not the 1995 one, and treating it as
        # such would mask the wrong film and poison the centroid.
        same_year = [f for f in (*candidates, *aliases) if f.year == year]
        if same_year:
            return same_year[0]
        # Undated data is only usable when nothing contradicts it. A number the
        # caller typed as part of the title ("Blade Runner 2049") is no year.
        if any(f.year is not None and not key.endswith(str(f.year)) for f in candidates):
            return None
        return candidates[0] if candidates else None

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

    def _imdb_index(self) -> dict[str, Film]:
        if not hasattr(self, "_imdb_ids"):
            idx: dict[str, Film] = {}
            for f in self.films:
                if f.imdb_id:
                    idx.setdefault(f.imdb_id.strip().lower(), f)
            self._imdb_ids = idx
        return self._imdb_ids

    def _tmdb_index(self) -> dict[int, Film]:
        if not hasattr(self, "_tmdb_ids"):
            idx: dict[int, Film] = {}
            for f in self.films:
                if f.tmdb_id is not None:
                    idx.setdefault(f.tmdb_id, f)
            self._tmdb_ids = idx
        return self._tmdb_ids

    def _title_index(self) -> dict[str, list[Film]]:
        if not hasattr(self, "_titles"):
            idx: dict[str, list[Film]] = {}
            for f in self.films:
                idx.setdefault(normalize_title(f.title), []).append(f)
            self._titles = idx
        return self._titles

    def _year_alias_index(self) -> dict[str, list[Film]]:
        """Films whose title ends in their own year, filed without it, in row order."""
        if not hasattr(self, "_aliases"):
            idx: dict[str, list[Film]] = {}
            for f in self.films:
                if f.year is None or f.year > LAST_RELEASE_YEAR:
                    continue
                key = normalize_title(f.title)
                base = key.removesuffix(str(f.year))
                if base and base != key:
                    idx.setdefault(base, []).append(f)
            self._aliases = idx
        return self._aliases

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
        genre: str | None = None,
    ) -> np.ndarray:
        """Rows passing the hard metadata filters the LLM supplies."""
        out = []
        d = director.casefold() if director else None
        g = genre.casefold().strip() if genre else None
        g_terms = (g, GENRE_ALIASES[g]) if g in GENRE_ALIASES else ((g,) if g else ())
        for f in self.films:
            if d and (not f.director or d not in f.director.casefold()):
                continue
            if g_terms and not any(t in fg.casefold() for fg in f.genres for t in g_terms):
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

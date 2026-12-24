"""data-v2 prep pipeline: schema checks, sidecar v2 metadata, sampled build, v1 compat."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from reelith.artifact import Artifact, slug_film_id
from reelith.prep import v2


def _write_v2_raw(raw_dir: Path, n_films: int = 24, n_users: int = 20) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    films_rows = {
        "film_slug": [f"film-{i:02d}" for i in range(n_films)],
        "title": [f"Film {i:02d} ({1990 + i})" for i in range(n_films)],
        "year": [1990 + i for i in range(n_films)],
        "runtime_minutes": [90 + i for i in range(n_films)],
        "directors": [
            [{"name": "Director A", "slug": "dir-a"}, {"name": "Director B", "slug": "dir-b"}]
            if i % 2 == 0
            else [{"name": "Director C", "slug": "dir-c"}]
            for i in range(n_films)
        ],
        "actors": [
            [{"name": f"Actor {j}", "slug": f"a-{j}"} for j in range(8)] for _ in range(n_films)
        ],
        "genres": [
            ["Drama", "Thriller"] if i < n_films // 2 else ["Sci-Fi"] for i in range(n_films)
        ],
        "themes": [["moody"] for _ in range(n_films)],
        "imdb_id": [f"tt{2000000 + i}" for i in range(n_films)],
        "tmdb_id": [50000 + i for i in range(n_films)],
        "num_ratings": [500 - i * 10 for i in range(n_films)],
    }
    pq.write_table(pa.table(films_rows), raw_dir / "films.parquet")

    rng = np.random.default_rng(7)
    users, slugs, ratings = [], [], []
    # Leave the last two films completely unrated to verify fallback-vector handling.
    for u in range(n_users):
        pool = range(0, n_films // 2) if u < n_users // 2 else range(n_films // 2, n_films - 2)
        for f in pool:
            users.append(f"user-{u}")
            slugs.append(f"film-{f:02d}")
            ratings.append(float(rng.choice([1.0, 4.0, 5.0])))
    pq.write_table(
        pa.table({"user_id": users, "film_slug": slugs, "rating": ratings}),
        raw_dir / "ratings.parquet",
    )
    return raw_dir


def test_fetch_v2_is_cached(tmp_dir, monkeypatch):
    calls: list[str] = []

    def fake_fetch(url, dest, *, log=None):
        calls.append(dest.name)
        dest.write_bytes(b"ok")

    monkeypatch.setattr(v2, "_fetch", fake_fetch)
    v2.fetch_v2(tmp_dir / "raw", log=lambda _: None)
    assert calls == ["films.parquet", "ratings.parquet"]
    v2.fetch_v2(tmp_dir / "raw", log=lambda _: None)
    assert len(calls) == 2


def test_inspect_v2_reports_coverage_and_names_missing_columns(tmp_dir):
    raw = _write_v2_raw(tmp_dir / "raw")
    summary = v2.inspect_v2(raw)
    assert summary["unique_films"] == 24
    assert summary["coverage"]["imdb_id"] == 24
    assert summary["coverage"]["tmdb_id"] == 24
    assert summary["coverage"]["cast"] == 24

    bad = tmp_dir / "bad"
    bad.mkdir()
    pq.write_table(pa.table({"wrong_col": ["x"]}), bad / "films.parquet")
    pq.write_table(
        pa.table({"user_id": [1], "film_slug": ["x"], "rating": [4.0]}), bad / "ratings.parquet"
    )
    with pytest.raises(v2.SchemaError, match="wrong_col"):
        v2.inspect_v2(bad)


def test_build_v2_roundtrips_metadata_and_sampled_users(tmp_dir):
    raw = _write_v2_raw(tmp_dir / "raw")
    out = tmp_dir / "art"
    meta = v2.build_v2(raw, out, dim=6, min_ratings=2, sample_users=14, seed=42, verbose=False)
    assert meta["films"] == 24
    assert meta["users"] == 14
    assert meta["sampled"] is True
    assert meta["license"] == "CC BY-NC 4.0"

    art = Artifact(out)
    assert art.rows == 24 and art.dim == 6
    assert np.allclose(np.linalg.norm(art.matrix, axis=1), 1.0, atol=1e-5)
    assert sorted(f.hilbert_rank for f in art.films) == list(range(24))

    f0 = art.by_slug("film-00")
    assert f0 is not None
    assert f0.film_id == slug_film_id("film-00")
    assert f0.title == "Film 00"  # trailing (1990) stripped
    assert f0.year == 1990
    assert f0.director == "Director A, Director B"
    assert len(f0.cast) == v2.MAX_CAST
    assert f0.imdb_id == "tt2000000"
    assert f0.tmdb_id == 50000
    assert f0.rating_count == 500
    # Unrated film still exists in sidecar with a unit vector.
    unrated = art.by_slug("film-23")
    assert unrated is not None and np.isclose(np.linalg.norm(art.matrix[unrated.row]), 1.0)


def test_v1_sidecar_without_v2_columns_still_loads(tmp_dir):
    """Backwards compatibility: data-v1 sidecars lack imdb_id/rating_count/cast."""
    art_dir = tmp_dir / "v1"
    art_dir.mkdir()
    toy = Path("fixtures/toy")
    (art_dir / "embeddings.bin").write_bytes((toy / "embeddings.bin").read_bytes())
    (art_dir / "meta.json").write_bytes((toy / "meta.json").read_bytes())
    t = pq.read_table(toy / "films.sidecar.parquet").drop_columns(
        ["imdb_id", "rating_count", "cast", "tmdb_id"]
    )
    pq.write_table(t, art_dir / "films.sidecar.parquet")

    loaded = Artifact(art_dir)
    assert loaded.films[0].imdb_id is None
    assert loaded.films[0].tmdb_id is None
    assert loaded.films[0].rating_count is None
    assert loaded.films[0].cast == ()

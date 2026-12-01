"""Prep pipeline tests: Hilbert ordering, ALS, reduction, export, fetch, build."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from reelith.artifact import Artifact
from reelith.prep import als, build, fetch, hilbert, umap_reduce
from reelith.prep.export import write_artifact


# -- Hilbert ---------------------------------------------------------------
def test_hilbert_2d_traverses_the_gray_cycle():
    """In 2-d on a 1-bit grid the curve visits the 4 corners in Gray-cycle order."""
    pts = np.array([[0, 0], [0, 1], [1, 1], [1, 0]], dtype=np.float64)
    keys = hilbert.hilbert_keys(pts)
    assert len(set(keys.tolist())) == 4, "keys must be distinct"
    # Sorting by key must reproduce the cycle (0,0) -> (0,1) -> (1,1) -> (1,0).
    assert [tuple(pts[i]) for i in np.argsort(keys)] == [(0, 0), (0, 1), (1, 1), (1, 0)]


def test_hilbert_ranks_unique_dense_deterministic():
    rng = np.random.default_rng(3)
    m = rng.normal(size=(120, 64))
    ranks = hilbert.hilbert_ranks(m)
    assert sorted(ranks.tolist()) == list(range(120))
    assert np.array_equal(ranks, hilbert.hilbert_ranks(m))


def test_hilbert_preserves_locality():
    """Points close on the curve in input space should not be far apart on it."""
    rng = np.random.default_rng(11)
    m = rng.normal(size=(64, 8))
    ranks = hilbert.hilbert_ranks(m)
    # The nearest input-space neighbour of each point should be within a
    # generous rank window most of the time.
    unit = m / np.linalg.norm(m, axis=1, keepdims=True)
    sims = unit @ unit.T
    np.fill_diagonal(sims, -np.inf)
    nn = sims.argmax(axis=1)
    gaps = np.abs(ranks - ranks[nn])
    assert np.median(gaps) < 32


def test_hilbert_rejects_high_dimension():
    with pytest.raises(ValueError, match="u64"):
        hilbert.hilbert_keys(np.zeros((5, 65)))


def test_hilbert_rejects_non_2d():
    with pytest.raises(ValueError, match="2-D"):
        hilbert.hilbert_keys(np.zeros(5))


# -- ALS -------------------------------------------------------------------
def test_als_learns_structured_factors():
    """Users in two disjoint groups should get distinguishable factors."""
    rng = np.random.default_rng(0)
    n_users, n_items = 20, 12
    present = np.zeros((n_users, n_items), dtype=bool)
    present[:10, :6] = True
    present[10:, 6:] = True
    stars = np.where(present, rng.uniform(3.0, 5.0, present.shape), 0.0)

    item_factors, user_factors = als.als_fit(
        present, stars, factors=8, regularization=0.05, iterations=8, seed=1
    )
    assert item_factors.shape == (n_items, 8)
    assert np.isfinite(item_factors).all() and np.isfinite(user_factors).all()

    # Group-A users should point at group-A films.
    a = user_factors[:10].mean(axis=0)
    films_a = item_factors[:6].mean(axis=0)
    films_b = item_factors[6:].mean(axis=0)

    def cos(x, y):
        return float(x @ y / (np.linalg.norm(x) * np.linalg.norm(y)))

    assert cos(a, films_a) > cos(a, films_b)


def test_als_is_deterministic_for_seed():
    rng = np.random.default_rng(1)
    present = rng.random((6, 5)) > 0.5
    stars = np.where(present, 4.0, 0.0)
    a, _ = als.als_fit(present, stars, factors=4, iterations=3, seed=7)
    b, _ = als.als_fit(present, stars, factors=4, iterations=3, seed=7)
    assert np.allclose(a, b)


def test_als_validates_shapes():
    with pytest.raises(ValueError, match="shape mismatch"):
        als.als_fit(np.zeros((2, 3), dtype=bool), np.zeros((3, 2)))


def test_confidence_weights_ratings():
    low = als.confidence(np.array([1.0]))
    high = als.confidence(np.array([5.0]))
    assert high[0] > low[0] > 1.0


# -- reduction -------------------------------------------------------------
def test_projection_preserves_neighbourhoods():
    rng = np.random.default_rng(5)
    base = rng.normal(size=(80, 32))
    reduced = umap_reduce.project(base, out_dim=16, seed=2)

    def unit(m):
        return m / np.linalg.norm(m, axis=1, keepdims=True)

    sims_hi = unit(base) @ unit(base).T
    sims_lo = unit(reduced) @ unit(reduced).T
    np.fill_diagonal(sims_hi, 0)
    np.fill_diagonal(sims_lo, 0)
    corr = np.corrcoef(sims_hi.ravel(), sims_lo.ravel())[0, 1]
    assert corr > 0.4, f"structure lost: corr={corr}"


def test_projection_is_deterministic():
    m = np.random.default_rng(9).normal(size=(20, 16))
    assert np.allclose(umap_reduce.project(m, 8, seed=3), umap_reduce.project(m, 8, seed=3))


def test_reduce_falls_back_without_umap():
    m = np.random.default_rng(4).normal(size=(10, 12))
    out = umap_reduce.reduce_umap(m, out_dim=6, seed=1)
    assert out.shape == (10, 6)


# -- export ----------------------------------------------------------------
def test_export_roundtrip(tmp_dir):
    matrix = np.random.default_rng(1).normal(size=(10, 8))
    films = [
        {"film_id": i, "slug": f"f{i}", "title": f"Film {i}", "year": 2000 + i} for i in range(10)
    ]
    write_artifact(tmp_dir / "a", matrix, films, meta={"k": "v"})
    art = Artifact(tmp_dir / "a")
    assert art.rows == 10 and art.dim == 8
    assert np.allclose(np.linalg.norm(art.matrix, axis=1), 1.0, atol=1e-5)
    assert sorted(f.hilbert_rank for f in art.films) == list(range(10))
    assert art.meta() == {"k": "v"}


def test_export_rejects_row_count_mismatch(tmp_dir):
    with pytest.raises(ValueError, match="but matrix has"):
        write_artifact(tmp_dir / "b", np.zeros((3, 4)), [{"film_id": 1, "slug": "s", "title": "t"}])


def test_export_rejects_non_finite(tmp_dir):
    m = np.zeros((2, 4))
    m[0, 0] = np.nan
    films = [{"film_id": i, "slug": f"s{i}", "title": f"t{i}"} for i in range(2)]
    with pytest.raises(ValueError, match="NaN"):
        write_artifact(tmp_dir / "c", m, films)


# -- fetch -----------------------------------------------------------------
def _write_raw(directory: Path, ratings, films) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table(
            {
                "userId": [r[0] for r in ratings],
                "movieId": [r[1] for r in ratings],
                "rating": [r[2] for r in ratings],
            }
        ),
        directory / fetch.RATINGS_FILE,
    )
    cols = {
        "id": [f["id"] for f in films],
        "title": [f["title"] for f in films],
    }
    if any("year" in f for f in films):
        cols["year"] = [f.get("year") for f in films]
    pq.write_table(pa.table(cols), directory / fetch.FILMS_FILE)


def test_load_ratings_and_films(tmp_dir):
    _write_raw(
        tmp_dir,
        [(1, 10, 4.0), (1, 11, 5.0), (2, 10, 3.0)],
        [{"id": 10, "title": "Ten", "year": 1990}, {"id": 11, "title": "Eleven", "year": 1991}],
    )
    u, m, r = fetch.load_ratings(tmp_dir)
    assert list(u) == [1, 1, 2]
    assert list(m) == [10, 11, 10]
    assert list(r) == [4.0, 5.0, 3.0]
    films = fetch.load_films(tmp_dir)
    assert [f["title"] for f in films] == ["Ten", "Eleven"]
    assert films[0]["year"] == 1990


def test_load_ratings_names_missing_columns(tmp_dir):
    tmp_dir.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        pa.table({"user": [1], "movie": [2], "stars": [3.0]}), tmp_dir / fetch.RATINGS_FILE
    )
    with pytest.raises(fetch.DatasetError, match="missing column"):
        fetch.load_ratings(tmp_dir)


def test_fetch_is_cached(tmp_dir, monkeypatch):
    pytest.importorskip("huggingface_hub", reason="optional prep dependency")
    calls = []

    def fake_download(**kw):
        calls.append(kw["filename"])
        (Path(kw["local_dir"]) / kw["filename"]).write_bytes(b"")
        return ""

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_download)
    fetch.fetch("org/ds", tmp_dir)
    assert sorted(calls) == [fetch.FILMS_FILE, fetch.RATINGS_FILE]
    fetch.fetch("org/ds", tmp_dir)  # second call: nothing to download
    assert len(calls) == 2


# -- build -----------------------------------------------------------------
def test_build_end_to_end(tmp_dir, monkeypatch):
    raw = tmp_dir / "raw" / "org__tiny"
    _write_raw(
        raw,
        [(1, 10, 5.0), (1, 11, 4.0), (2, 11, 2.0), (3, 12, 5.0)],
        [
            {"id": 10, "title": "Ten", "year": 1990},
            {"id": 11, "title": "Eleven", "year": 1991},
            {"id": 12, "title": "Twelve", "year": 1992},
        ],
    )
    monkeypatch.setattr(fetch, "fetch", lambda dataset, dest: raw)

    out = tmp_dir / "artifact"
    meta = build.build("org/tiny", out, seed=1, factors=4)
    art = Artifact(out)
    assert art.rows == 3
    assert art.dim == umap_reduce.TARGET_DIM
    assert np.allclose(np.linalg.norm(art.matrix, axis=1), 1.0, atol=1e-5)
    assert sorted(f.hilbert_rank for f in art.films) == [0, 1, 2]
    assert meta["films"] == 3
    assert meta["ratings"] == 4


def test_toy_fixture_is_byte_deterministic(tmp_dir):
    """Criterion 8: rebuilding the committed fixture must reproduce it exactly."""
    import hashlib

    from reelith.prep.fixture_gen import build_fixture

    build_fixture(tmp_dir / "toy")
    committed = Path(__file__).resolve().parents[2] / "fixtures" / "toy"
    for name in ("embeddings.bin", "films.sidecar.parquet", "meta.json"):
        rebuilt = (tmp_dir / "toy" / name).read_bytes()
        original = (committed / name).read_bytes()
        assert hashlib.sha256(rebuilt).digest() == hashlib.sha256(original).digest(), name

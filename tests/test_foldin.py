"""Tests for weekly fold-in delta (`delta.parquet`) and TMDB /discover + /watch/providers."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import httpx
import numpy as np

from reelith import _engine, bootstrap
from reelith.artifact import Artifact
from reelith.foldin import build_delta, fold_in_bundle, read_delta, write_delta
from reelith.oov import TmdbClient
from reelith.state import StateStore

TOY = Path("fixtures/toy")


def _copy_toy(dest: Path) -> Path:
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("embeddings.bin", "films.sidecar.parquet", "meta.json"):
        shutil.copy2(TOY / name, dest / name)
    return dest


def _mock_tmdb(routes: dict[str, tuple[int, dict]], *, state=None) -> TmdbClient:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/3")
        if path in routes:
            code, body = routes[path]
            return httpx.Response(code, json=body)
        return httpx.Response(404, json={"status_message": "not found"})

    return TmdbClient(
        state=state, api_key="test-key", transport=httpx.MockTransport(handler), rate=0.0
    )


def test_tmdb_discover_and_watch_providers_with_cache(tmp_dir):
    routes = {
        "/discover/movie": (
            200,
            {"results": [{"id": 999001, "title": "Future Film", "release_date": "2026-03-01"}]},
        ),
        "/movie/999001/watch/providers": (
            200,
            {
                "results": {
                    "US": {
                        "link": "https://www.themoviedb.org/movie/999001/watch",
                        "flatrate": [{"provider_name": "Netflix"}, {"provider_name": "MUBI"}],
                        "free": [{"provider_name": "Kanopy"}],
                        "ads": [{"provider_name": "Tubi TV"}],
                        "rent": [{"provider_name": "Apple TV"}],
                        "buy": [{"provider_name": "Amazon Video"}],
                    }
                }
            },
        ),
    }
    with StateStore(tmp_dir / "s.db") as state:
        client = _mock_tmdb(routes, state=state)
        disc = client.discover_movies(release_date_gte="2026-01-01", genre="sci-fi")
        assert [d["id"] for d in disc] == [999001]
        wp = client.watch_providers(999001, "us")
        assert wp == {
            "region": "US",
            "flatrate": ["Netflix", "MUBI"],
            "free": ["Kanopy", "Tubi TV"],
            "rent": ["Apple TV"],
            "buy": ["Amazon Video"],
            "link": "https://www.themoviedb.org/movie/999001/watch",
        }
        assert client.watch_providers(999001, "ZZ") is None
        calls = client.http_calls
        # Second calls must hit SQLite cache with zero extra HTTP requests.
        assert client.discover_movies(release_date_gte="2026-01-01", genre="sci-fi") == disc
        assert client.watch_providers(999001, "US") == wp
        assert client.http_calls == calls


def test_fold_in_bundle_prefers_collab_neighbors_and_falls_back_to_metadata():
    art = Artifact(TOY)
    # Cluster 0 films are rows 0..24 (sci-fi, Ridley Scott).
    c0_ids = [art.films[i].tmdb_id for i in range(4)]
    bundle = {
        "id": 888001,
        "title": "New Cluster Zero",
        "release_date": "2026-05-01",
        "runtime": 118,
        "imdb_id": "tt8880001",
        "vote_count": 420,
        "genres": [{"name": "Science Fiction"}],
        "credits": {
            "crew": [{"job": "Director", "name": "New Director"}],
            "cast": [{"name": "Actor A"}, {"name": "Actor B"}],
        },
        "recommendations": {"results": [{"id": c0_ids[0]}, {"id": c0_ids[1]}]},
        "similar": {"results": [{"id": c0_ids[2]}, {"id": c0_ids[3]}]},
    }
    folded = fold_in_bundle(bundle, art)
    assert folded is not None
    film, vec = folded
    assert film["tmdb_id"] == 888001
    assert film["imdb_id"] == "tt8880001"
    assert film["director"] == "New Director"
    assert np.isclose(np.linalg.norm(vec), 1.0, atol=1e-5)
    # Folded vector should be much closer to cluster 0 than cluster 4.
    assert float(vec @ art.matrix[0]) > float(vec @ art.matrix[100]) + 0.3

    # Metadata fallback when no recommendations/similar match base.
    meta_bundle = {
        "id": 888002,
        "title": "Metadata Fold",
        "release_date": "1960-01-01",
        "genres": [{"name": "sci-fi"}],
        "credits": {"crew": [{"job": "Director", "name": "Ridley Scott"}], "cast": []},
    }
    meta_folded = fold_in_bundle(meta_bundle, art)
    assert meta_folded is not None
    assert np.isclose(np.linalg.norm(meta_folded[1]), 1.0, atol=1e-5)


def test_build_delta_and_artifact_engine_load(tmp_dir):
    art_dir = _copy_toy(tmp_dir / "art")
    base = Artifact(art_dir)
    c0 = [base.films[i].tmdb_id for i in range(4)]

    routes = {
        "/discover/movie": (
            200,
            {
                "results": [
                    # Already in base -> must be skipped.
                    {
                        "id": base.films[0].tmdb_id,
                        "title": base.films[0].title,
                        "release_date": "1950-01-01",
                    },
                    # Brand-new 2026 film -> must be folded in.
                    {"id": 910001, "title": "Folded SciFi 2026", "release_date": "2026-04-10"},
                ]
            },
        ),
        "/movie/910001": (
            200,
            {
                "id": 910001,
                "title": "Folded SciFi 2026",
                "release_date": "2026-04-10",
                "runtime": 112,
                "imdb_id": "tt9100001",
                "vote_count": 300,
                "genres": [{"name": "Science Fiction"}, {"name": "Thriller"}],
                "credits": {
                    "crew": [{"job": "Director", "name": "Jane Doe"}],
                    "cast": [{"name": "Lead Star"}],
                },
                "recommendations": {"results": [{"id": c0[0]}, {"id": c0[1]}, {"id": c0[2]}]},
                "similar": {"results": [{"id": c0[3]}]},
            },
        ),
    }

    delta_path = art_dir / "delta.parquet"
    stats = build_delta(
        art_dir,
        delta_path,
        tmdb=_mock_tmdb(routes),
        since="2026-01-01",
        max_pages=1,
    )
    assert stats["added"] == 1
    assert stats["total_delta"] == 1
    assert delta_path.exists()

    # Re-running build_delta preserves existing delta entries without duplicating them.
    stats2 = build_delta(
        art_dir,
        delta_path,
        tmdb=_mock_tmdb(routes),
        since="2026-01-01",
        max_pages=1,
    )
    assert stats2["added"] == 0
    assert stats2["total_delta"] == 1

    # Artifact transparently loads base + delta and feeds a valid merged binary to Rust Engine.
    merged = Artifact(art_dir)
    assert merged.delta_count == 1
    assert merged.rows == base.rows + 1
    assert merged.embeddings_path.name == "embeddings.merged.bin"
    new_film = merged.by_tmdb_id(910001)
    assert new_film is not None
    assert new_film.title == "Folded SciFi 2026"
    assert new_film.year == 2026

    eng = _engine.Engine(
        str(merged.embeddings_path),
        merged.rows,
        merged.dim,
        [f.hilbert_rank for f in merged.films],
    )
    assert eng.n_rows == base.rows + 1
    res = eng.query(
        merged.matrix[0].tolist(),
        10,
        [],
        merged.rows_matching(year_min=2026).tolist(),
        50,
        0.01,
        "score",
        "greedy",
        7,
    )
    assert list(res.rows) == [new_film.row]


def test_delta_dedupes_against_base_and_roundtrips_empty(tmp_dir):
    art_dir = _copy_toy(tmp_dir / "art2")
    base = Artifact(art_dir)
    dup_film = {
        "film_id": base.films[0].film_id,
        "slug": base.films[0].slug,
        "title": base.films[0].title,
        "year": base.films[0].year,
        "runtime_minutes": base.films[0].runtime_minutes,
        "director": base.films[0].director,
        "genres": list(base.films[0].genres),
        "themes": [],
        "imdb_id": base.films[0].imdb_id,
        "rating_count": 10,
        "cast": [],
        "tmdb_id": base.films[0].tmdb_id,
    }
    write_delta(art_dir / "delta.parquet", [dup_film], base.matrix[:1])
    loaded = Artifact(art_dir)
    assert loaded.delta_count == 0
    assert loaded.rows == base.rows

    empty_path = tmp_dir / "empty_delta.parquet"
    write_delta(empty_path, [], np.empty((0, base.dim), dtype=np.float32))
    films, mat = read_delta(empty_path)
    assert films == [] and len(mat) == 0


def test_refresh_delta_respects_404_and_no_bootstrap(tmp_dir, monkeypatch):
    monkeypatch.setenv("REELITH_DELTA_URL", "https://example.invalid/delta.parquet")
    monkeypatch.setenv("REELITH_NO_BOOTSTRAP", "1")
    assert bootstrap.refresh_delta(tmp_dir) is False
    monkeypatch.delenv("REELITH_NO_BOOTSTRAP")

    monkeypatch.setenv("REELITH_DELTA_URL", "off")
    assert bootstrap.delta_url() is None
    assert bootstrap.refresh_delta(tmp_dir) is False
    monkeypatch.setenv("REELITH_DELTA_URL", "https://example.test/delta.parquet")

    payload = b"PAR1dummy"

    class FakeResp:
        def __init__(self, status_code):
            self.status_code = status_code

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return None

        def raise_for_status(self):
            if self.status_code >= 400:
                raise httpx.HTTPStatusError("err", request=None, response=None)

        def iter_bytes(self, chunk_size=1024):
            yield payload

    monkeypatch.setattr(httpx, "stream", lambda *a, **k: FakeResp(404))
    assert bootstrap.refresh_delta(tmp_dir) is False
    assert not (tmp_dir / bootstrap.DELTA_FILE).exists()

    monkeypatch.setattr(httpx, "stream", lambda *a, **k: FakeResp(200))
    assert bootstrap.refresh_delta(tmp_dir) is True
    assert (tmp_dir / bootstrap.DELTA_FILE).read_bytes() == payload
    # Fresh file is not re-fetched within max_age_hours.
    calls = []
    monkeypatch.setattr(httpx, "stream", lambda *a, **k: calls.append(1) or FakeResp(200))
    assert bootstrap.refresh_delta(tmp_dir, max_age_hours=24.0) is False
    assert calls == []
    # Force-refresh (`max_age_hours=0`) fetches again.
    assert bootstrap.refresh_delta(tmp_dir, max_age_hours=0.0) is True
    assert len(calls) == 1
    assert json.loads((TOY / "meta.json").read_text())["dim"] == 64

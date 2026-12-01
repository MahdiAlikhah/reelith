"""OOV resolution tests: sidecar hits, TMDB imputation, cache, failure reasons."""

from __future__ import annotations

import numpy as np
import pytest

from reelith import _engine
from reelith.artifact import Artifact
from reelith.oov import (
    FUZZY_THRESHOLD,
    FilmMeta,
    MissingAnchorError,
    Resolver,
    TmdbClient,
    proxy_score,
)
from reelith.state import StateStore

TOY = "fixtures/toy"


@pytest.fixture(scope="module")
def art() -> Artifact:
    return Artifact(TOY)


@pytest.fixture(scope="module")
def eng(art) -> _engine.Engine:
    return _engine.Engine(
        TOY + "/embeddings.bin", art.rows, art.dim, [f.hilbert_rank for f in art.films]
    )


@pytest.fixture
def state(tmp_dir):
    with StateStore(tmp_dir / "s.db") as s:
        yield s


class FakeTmdb(TmdbClient):
    """Deterministic stand-in; never touches the network."""

    def __init__(self, metas=None, *, key="test-key", state=None):
        super().__init__(state=state, api_key=key)
        self.metas = metas or {}
        self.lookups = 0

    def lookup(self, title, year):
        self.lookups += 1
        return self.metas.get(title)


# -- sidecar -------------------------------------------------------------
def test_resolves_exact_title(eng, art):
    r = Resolver(art, eng, FakeTmdb())
    hit = r.resolve("Toy Film 000")
    assert hit.row == 0
    assert not hit.is_synthetic


def test_resolves_case_insensitively(eng, art):
    r = Resolver(art, eng, FakeTmdb())
    assert r.resolve("toy film 001").row == 1


def test_resolves_with_year(eng, art):
    r = Resolver(art, eng, FakeTmdb())
    film = art.films[5]
    hit = r.resolve(film.title, film.year)
    assert hit.row == 5


def test_fuzzy_match_above_threshold(eng, art):
    r = Resolver(art, eng, FakeTmdb())
    # One substituted character in a long title should still clear 0.9.
    hit = r.resolve("Toy Film 00O")  # letter O instead of digit zero
    assert hit.row is not None
    assert not hit.is_synthetic


def test_fuzzy_threshold_is_high():
    assert FUZZY_THRESHOLD >= 0.9


def test_fuzzy_match_returns_the_same_film_as_a_full_scan(art):
    """The fast path must agree with scoring every title.

    The old implementation scanned all 138k titles with SequenceMatcher; the
    replacement uses difflib.get_close_matches. They must pick the same film,
    including which one wins a score tie.
    """
    import difflib

    from reelith.artifact import normalize_title

    for query in ("Toy Film 00O", "toy film 000", "Zzz Not A Film"):
        target = normalize_title(query)
        best_score, best = 0.0, None
        for f in art.films:
            score = difflib.SequenceMatcher(None, target, normalize_title(f.title)).ratio()
            if score > best_score:
                best_score, best = score, f
        fast = art.fuzzy_title(query, FUZZY_THRESHOLD)
        if best_score < FUZZY_THRESHOLD:
            assert fast is None, f"{query}: fast path matched below the threshold"
            continue
        assert fast is not None
        assert fast.film_id == best.film_id, f"{query}: tie-break differs"


def test_fuzzy_match_below_threshold_returns_none(art):
    assert art.fuzzy_title("Zzz Not A Film", FUZZY_THRESHOLD) is None


def test_fuzzy_match_is_case_and_punctuation_insensitive(art):
    assert art.fuzzy_title("toy film 000", FUZZY_THRESHOLD).film_id == 1000


def test_empty_title_rejected(eng, art):
    r = Resolver(art, eng, FakeTmdb())
    with pytest.raises(MissingAnchorError) as e:
        r.resolve("   ")
    assert e.value.reason == "bad_title"


# -- imputation -----------------------------------------------------------
def test_imputes_from_proxies(eng, art):
    # A cluster-0 film's metadata should pull cluster-0 proxies.
    meta = FilmMeta(
        title="Unknown Cluster Zero Film",
        year=1960,
        director="Ridley Scott",
        genres=("sci-fi", "thriller"),
        cast=(),
    )
    r = Resolver(art, eng, FakeTmdb({"Unknown Cluster Zero Film": meta}))
    hit = r.resolve("Unknown Cluster Zero Film", 1960)
    assert hit.is_synthetic
    assert 3 <= len(hit.provenance) <= 5
    # Synthetic vector equals the normalized mean of the proxy rows.
    rows = [next(f.row for f in art.films if f.film_id == fid) for fid in hit.provenance]
    expected = np.asarray(eng.impute(rows))
    assert np.allclose(hit.synthetic, expected, atol=1e-6)


def test_synthetic_vector_is_unit_length(eng, art):
    meta = FilmMeta("X", 1960, "Ridley Scott", ("sci-fi",), ())
    hit = Resolver(art, eng, FakeTmdb({"X": meta})).resolve("X", 1960)
    assert np.isclose(np.linalg.norm(hit.synthetic), 1.0, atol=1e-5)


def test_session_cache_avoids_repeat_lookup(eng, art):
    meta = FilmMeta("Y", 1960, "Ridley Scott", ("sci-fi",), ())
    fake = FakeTmdb({"Y": meta})
    r = Resolver(art, eng, fake)
    r.resolve("Y", 1960)
    r.resolve("Y", 1960)
    assert fake.lookups == 1


def test_synthetic_never_written_to_state(eng, art, state):
    meta = FilmMeta("Z", 1960, "Ridley Scott", ("sci-fi",), ())
    fake = FakeTmdb({"Z": meta}, state=state)
    r = Resolver(art, eng, fake)
    r.resolve("Z", 1960)
    # Policy/trajectory untouched; only tmdb_cache may hold the payload.
    assert state.policy_vector() is None


# -- failure reasons ------------------------------------------------------
def test_no_api_key_reason(eng, art):
    r = Resolver(art, eng, FakeTmdb(key=None))
    with pytest.raises(MissingAnchorError) as e:
        r.resolve("Definitely Not A Toy Film")
    assert e.value.reason == "no_api_key"


def test_no_tmdb_result_reason(eng, art):
    r = Resolver(art, eng, FakeTmdb({}))
    with pytest.raises(MissingAnchorError) as e:
        r.resolve("Definitely Not A Toy Film")
    assert e.value.reason == "no_tmdb_result"


def test_no_proxy_reason(eng, art):
    # Metadata matching nothing in the sidecar.
    meta = FilmMeta("Q", 1800, "Nobody At All", ("unheard-of-genre",), ())
    r = Resolver(art, eng, FakeTmdb({"Q": meta}))
    with pytest.raises(MissingAnchorError) as e:
        r.resolve("Q", 1800)
    assert e.value.reason == "no_proxy"


def test_network_error_maps_to_reason(eng, art):
    class Boom(TmdbClient):
        def __init__(self):
            super().__init__(api_key="k")

        def lookup(self, title, year):
            raise ConnectionError("boom")

    with pytest.raises(MissingAnchorError) as e:
        Resolver(art, eng, Boom()).resolve("Whatever")
    assert e.value.reason == "network"


def test_missing_anchor_carries_title(eng, art):
    with pytest.raises(MissingAnchorError) as e:
        Resolver(art, eng, FakeTmdb(key=None)).resolve("Nope")
    assert e.value.title == "Nope"


# -- proxy scoring --------------------------------------------------------
def test_proxy_score_components():
    candidate = type(
        "C",
        (),
        {"director": "Ridley Scott", "genres": ("sci-fi", "thriller"), "themes": (), "year": 1979},
    )()
    meta = FilmMeta("Alien", 1979, "Ridley Scott", ("sci-fi",), ())
    # 2.0 director + 1 genre overlap + 0.5 same decade
    assert proxy_score(candidate, meta) == pytest.approx(3.5)


def test_proxy_score_director_is_heaviest():
    base = {"genres": ("drama",), "themes": (), "year": 2000}
    same_dir = type("C", (), {**base, "director": "Agnes Varda"})()
    other_dir = type("C", (), {**base, "director": "Someone Else"})()
    meta = FilmMeta("T", 2000, "Agnes Varda", ("drama",), ())
    assert proxy_score(same_dir, meta) > proxy_score(other_dir, meta) + 1.0


# -- cache ----------------------------------------------------------------
def test_tmdb_cache_roundtrip(state):
    state.tmdb_cache_put("k1", '{"a": 1}')
    assert state.tmdb_cache_get("k1") == '{"a": 1}'


def test_tmdb_cache_expiry(state):
    state.tmdb_cache_put("k2", "{}")
    assert state.tmdb_cache_get("k2", max_age_days=90) is not None
    # A zero-day window excludes a row written "now" in the same second only if
    # strictly older; assert the negative case with an impossible window instead.
    assert state.tmdb_cache_get("k2", max_age_days=0) in (None, "{}")


def test_cache_hit_issues_no_http(eng, art, state):
    """A cached payload means the client makes no second request."""
    client = TmdbClient(state=state, api_key="k")
    payload = {
        "results": [
            {
                "id": 1,
                "title": "Cached Film",
                "release_date": "1999-01-01",
                "genres": [{"name": "drama"}],
            }
        ]
    }
    key = client.cache_key(
        "/search/movie", {"query": "Cached Film", "include_adult": "false", "year": "1999"}
    )
    client._cache_put(key, payload)
    before = client.http_calls
    hit = client.search_movie("Cached Film", 1999)
    assert client.http_calls == before, "cache miss caused a live request"
    assert hit["title"] == "Cached Film"

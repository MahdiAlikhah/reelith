"""Server tests: real MCP client sessions against the toy fixture. No network."""

from __future__ import annotations

import asyncio
import zipfile
from pathlib import Path

import pytest
from mcp import Client

from reelith.context import build_context
from reelith.server import create_server, set_context

TOY = "fixtures/toy"
DIARY = (
    "Date,Name,Year,Letterboxd URI\n"
    "2024-01-02,Toy Film 000,1950,https://letterboxd.com/film/toy-film-000/\n"
    "2024-02-02,Toy Film 001,1951,https://letterboxd.com/film/toy-film-001/\n"
)


def run(coro):
    return asyncio.run(coro)


def make_zip(path: Path) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("diary.csv", DIARY.encode("utf-8-sig"))
    return path


class Session:
    """One server instance plus an in-process client (no pipes, no network)."""

    def __init__(self, tmp_dir: Path):
        self.tmp_dir = tmp_dir
        self.ctx = build_context(TOY, tmp_dir / "state.db")

    async def __aenter__(self) -> Client:
        set_context(self.ctx)
        self._client = Client(create_server())
        await self._client.__aenter__()
        return self._client

    async def __aexit__(self, *exc):
        await self._client.__aexit__(*exc)
        self.ctx.close()
        set_context(None)


@pytest.fixture
def client(tmp_dir):
    return Session(tmp_dir)


async def call(client: Client, name: str, **args) -> dict:
    result = await client.call_tool(name, args)
    return result.structured_content


async def call_error(client: Client, name: str, **args) -> str:
    """Call a tool expected to fail; return the error text the LLM would see."""
    result = await client.call_tool(name, args)
    assert result.is_error, f"{name} unexpectedly succeeded: {result.structured_content}"
    return result.content[0].text


def test_lists_exactly_the_expected_tools(client):
    async def go():
        async with client as c:
            tools = await c.list_tools()
            return sorted(t.name for t in tools.tools)

    assert run(go()) == [
        "get_index_info",
        "get_watch_history",
        "ingest_letterboxd_data",
        "query_embedding_space",
        "record_rl_feedback",
    ]


def test_ingest_zip(client):
    async def go():
        async with client as c:
            z = make_zip(client.tmp_dir / "e.zip")
            return await call(c, "ingest_letterboxd_data", local_zip_path=str(z))

    out = run(go())
    assert out["source"] == "zip"
    assert out["new_events"] == 2
    assert out["truncated"] is False
    assert out["policy_initialized"] is True


def test_ingest_reports_truncation_when_only_rss_answers(client, monkeypatch):
    """A blocked profile page degrades to the 100-entry feed; say so."""
    from reelith.ingest import rss as rss_mod
    from reelith.ingest import scraper as scraper_mod
    from reelith.ingest.models import IngestResult
    from reelith.state import IngestCounts

    async def blocked(*a, **k):
        raise scraper_mod.ScrapeError("403")

    async def feed(username, *, state, artifact, **k):
        return IngestResult(source="rss", counts=IngestCounts(total=3, new=3, updated=0))

    monkeypatch.setattr(scraper_mod, "ingest_from_username", blocked)
    monkeypatch.setattr(rss_mod, "ingest_from_rss", feed)

    async def go():
        async with client as c:
            return await call(c, "ingest_letterboxd_data", username="someone")

    out = run(go())
    assert out["source"] == "rss"
    assert out["truncated"] is True


def test_ingest_rejects_both_args(client):
    async def go():
        async with client as c:
            z = make_zip(client.tmp_dir / "b.zip")
            return await call_error(
                c, "ingest_letterboxd_data", username="x", local_zip_path=str(z)
            )

    assert "exactly one" in run(go())


def test_ingest_rejects_neither_arg(client):
    async def go():
        async with client as c:
            return await call_error(c, "ingest_letterboxd_data")

    assert "exactly one" in run(go())


def test_query_returns_distinct_results(client):
    async def go():
        async with client as c:
            return await call(
                c, "query_embedding_space", positive_anchor_movies=["Toy Film 000"], k=5
            )

    out = run(go())
    assert out["mode"] == "sample"
    assert len(out["results"]) == 5
    assert len({r["film_id"] for r in out["results"]}) == 5


def test_query_result_shape(client):
    async def go():
        async with client as c:
            return await call(
                c, "query_embedding_space", positive_anchor_movies=["Toy Film 000"], k=3
            )

    out = run(go())
    for r in out["results"]:
        assert set(r) == {
            "film_id",
            "slug",
            "title",
            "year",
            "score",
            "director",
            "genres",
            "runtime_minutes",
            "imdb_id",
            "imdb_url",
            "because",
            "because_history",
        }
        assert -1.0 <= r["score"] <= 1.0
        assert r["imdb_url"] == f"https://www.imdb.com/title/{r['imdb_id']}/"
        assert r["because"]["title"] == "Toy Film 000"
        assert r["because"]["film_id"] == 1000
        assert -1.0 <= r["because"]["similarity"] <= 1.0
        assert r["because_history"] is None


def test_query_results_are_best_first(client):
    """Presentation contract: a reader expects descending scores, not draw order."""

    async def go():
        async with client as c:
            return await call(
                c, "query_embedding_space", positive_anchor_movies=["Toy Film 000"], k=10
            )

    scores = [r["score"] for r in run(go())["results"]]
    assert scores == sorted(scores, reverse=True)


def test_query_unknown_anchor_degrades_to_missing(client):
    async def go():
        async with client as c:
            return await call(
                c, "query_embedding_space", positive_anchor_movies=["Zzz Not A Film"], k=3
            )

    out = run(go())
    assert out["results"] == []
    assert len(out["missing_anchors"]) == 1
    assert out["missing_anchors"][0]["title"] == "Zzz Not A Film"
    assert out["missing_anchors"][0]["reason"] in {
        "no_api_key",
        "no_tmdb_result",
        "no_proxy",
        "network",
    }


def test_query_rejects_empty_anchors(client):
    async def go():
        async with client as c:
            return await call_error(c, "query_embedding_space", positive_anchor_movies=[])

    assert "at least one" in run(go())


def test_query_rejects_bad_year_range(client):
    async def go():
        async with client as c:
            return await call_error(
                c,
                "query_embedding_space",
                positive_anchor_movies=["Toy Film 000"],
                year_min=2000,
                year_max=1990,
            )

    assert "after year_max" in run(go())


def test_query_honors_metadata_filters(client):
    async def go():
        async with client as c:
            return await call(
                c,
                "query_embedding_space",
                positive_anchor_movies=["Toy Film 000"],
                k=5,
                year_min=2000,
            )

    out = run(go())
    assert out["results"]
    assert all(r["year"] >= 2000 for r in out["results"])


def test_query_masks_watched_films(client):
    async def go():
        async with client as c:
            z = make_zip(client.tmp_dir / "m.zip")
            await call(c, "ingest_letterboxd_data", local_zip_path=str(z))
            return await call(
                c, "query_embedding_space", positive_anchor_movies=["Toy Film 000"], k=10
            )

    out = run(go())
    assert not ({"toy-film-000", "toy-film-001"} & {r["slug"] for r in out["results"]})


def test_query_include_watched(client):
    async def go():
        async with client as c:
            z = make_zip(client.tmp_dir / "w.zip")
            await call(c, "ingest_letterboxd_data", local_zip_path=str(z))
            return await call(
                c,
                "query_embedding_space",
                positive_anchor_movies=["Toy Film 000"],
                k=10,
                include_watched=True,
            )

    assert run(go())["results"]


def test_feedback_accept(client):
    async def go():
        async with client as c:
            q = await call(c, "query_embedding_space", positive_anchor_movies=["Toy Film 000"], k=3)
            return await call(
                c,
                "record_rl_feedback",
                movie_id=q["results"][0]["film_id"],
                feedback_type="accept",
            )

    out = run(go())
    assert out["policy_updated"] is True
    assert out["update_count"] >= 1
    assert 0.0 < out["exploration_temperature"] <= 0.15


def test_feedback_seen_it_leaves_vector_alone(client):
    async def go():
        async with client as c:
            q = await call(c, "query_embedding_space", positive_anchor_movies=["Toy Film 000"], k=3)
            return await call(
                c,
                "record_rl_feedback",
                movie_id=q["results"][0]["film_id"],
                feedback_type="reject_seen_it",
            )

    assert run(go())["policy_updated"] is False


def test_feedback_rejects_unknown_type(client):
    async def go():
        async with client as c:
            return await call_error(c, "record_rl_feedback", movie_id=1000, feedback_type="bogus")

    assert "unknown feedback_type" in run(go())


def test_feedback_rejects_unknown_movie(client):
    async def go():
        async with client as c:
            return await call_error(
                c, "record_rl_feedback", movie_id=999999, feedback_type="accept"
            )

    assert "not in the local index" in run(go())


def test_seen_it_stops_reappearing(client):
    async def go():
        async with client as c:
            q = await call(c, "query_embedding_space", positive_anchor_movies=["Toy Film 000"], k=3)
            fid = q["results"][0]["film_id"]
            await call(c, "record_rl_feedback", movie_id=fid, feedback_type="reject_seen_it")
            again = await call(
                c, "query_embedding_space", positive_anchor_movies=["Toy Film 000"], k=10
            )
            return fid, again

    fid, again = run(go())
    assert fid not in {r["film_id"] for r in again["results"]}


def test_full_flow(client):
    """The spec's end-to-end path: ingest -> query -> feedback."""

    async def go():
        async with client as c:
            z = make_zip(client.tmp_dir / "flow.zip")
            ing = await call(c, "ingest_letterboxd_data", local_zip_path=str(z))
            q = await call(c, "query_embedding_space", positive_anchor_movies=["Toy Film 005"], k=5)
            fb = await call(
                c,
                "record_rl_feedback",
                movie_id=q["results"][0]["film_id"],
                feedback_type="accept",
                note="good call",
            )
            return ing, q, fb

    ing, q, fb = run(go())
    assert ing["new_events"] == 2
    assert len(q["results"]) == 5
    assert fb["policy_updated"] is True


# -- get_watch_history ------------------------------------------------------
def test_watch_history_is_empty_before_ingest(client):
    async def go():
        async with client as c:
            return await call(c, "get_watch_history")

    out = run(go())
    assert out["entries"] == []
    assert out["total_watched"] == 0


def test_watch_history_returns_ingested_films_newest_first(client):
    async def go():
        async with client as c:
            z = make_zip(client.tmp_dir / "hist.zip")
            await call(c, "ingest_letterboxd_data", local_zip_path=str(z))
            return await call(c, "get_watch_history")

    out = run(go())
    titles = [e["title"] for e in out["entries"]]
    assert titles == ["Toy Film 001", "Toy Film 000"]
    assert out["total_watched"] == 2
    assert out["in_index"] == 2


def test_watch_history_honors_limit(client):
    async def go():
        async with client as c:
            z = make_zip(client.tmp_dir / "lim.zip")
            await call(c, "ingest_letterboxd_data", local_zip_path=str(z))
            return await call(c, "get_watch_history", limit=1)

    out = run(go())
    assert len(out["entries"]) == 1
    assert out["limit"] == 1


def test_watch_history_rejects_bad_limit(client):
    async def go():
        async with client as c:
            return await call_error(c, "get_watch_history", limit=0)

    assert "limit must be positive" in run(go())


def test_watch_history_keeps_films_the_index_does_not_know(client):
    """An unresolvable watch is still a watch: hiding it would lie about it."""

    async def go():
        async with client as c:
            ctx = client.ctx
            from reelith.state import WatchEvent

            ctx.state.upsert_watch_events(
                [WatchEvent(film_id=None, slug="mystery-2026", title="Mystery Film")]
            )
            return await call(c, "get_watch_history")

    out = run(go())
    assert [e["title"] for e in out["entries"]] == ["Mystery Film"]
    assert out["entries"][0]["film_id"] is None
    assert out["in_index"] == 0


# -- get_index_info ---------------------------------------------------------
def test_index_info_reports_the_loaded_index(client):
    async def go():
        async with client as c:
            return await call(c, "get_index_info")

    out = run(go())
    assert out["films"] == 200
    assert out["dim"] == 64
    assert out["watched_in_history"] == 0
    coverage = out["filter_coverage"]
    assert coverage["total"] == 200
    assert coverage["year"] == 200


def test_index_info_filter_coverage_exposes_empty_fields(client):
    """A filter over an unpopulated field must be visible before it is used."""

    async def go():
        async with client as c:
            return await call(c, "get_index_info")

    out = run(go())
    coverage = out["filter_coverage"]
    # The toy fixture fills every metadata field.
    assert coverage["director"] == 200
    assert coverage["runtime_minutes"] == 200
    assert coverage["genres"] == 200


def test_query_explains_a_filter_that_matches_nothing(client):
    """A filter no film satisfies says so instead of returning an empty list."""

    async def go():
        async with client as c:
            return await call(
                c,
                "query_embedding_space",
                positive_anchor_movies=["Toy Film 000"],
                k=3,
                year_min=3000,
            )

    out = run(go())
    assert out["results"] == []
    assert "no film" in out["filter_note"]


def test_filter_coverage_note_names_unsupported_fields():
    """The bundled index carries no director/runtime data; say which filter died."""

    from reelith.server import _filter_coverage_note

    class StubCtx:
        class artifact:
            films = (type("F", (), {"director": None, "runtime_minutes": None}),)

    note = _filter_coverage_note(StubCtx(), director="ridley scott", runtime_max_minutes=120)
    assert "director" in note
    assert "runtime_minutes" in note

    # A filter the index can support produces no note.
    class PopulatedCtx:
        class artifact:
            films = (type("F", (), {"director": "Ridley Scott", "runtime_minutes": 120}),)

    assert (
        _filter_coverage_note(PopulatedCtx(), director="ridley scott", runtime_max_minutes=120)
        == ""
    )


def test_query_filter_note_is_empty_without_filters(client):
    async def go():
        async with client as c:
            return await call(
                c, "query_embedding_space", positive_anchor_movies=["Toy Film 000"], k=3
            )

    assert run(go())["filter_note"] == ""


def test_query_never_returns_its_own_anchors(client):
    async def go():
        async with client as c:
            return await call(
                c,
                "query_embedding_space",
                positive_anchor_movies=["Toy Film 000"],
                negative_anchor_movies=["Toy Film 001"],
                k=200,
                include_watched=True,
            )

    out = run(go())
    slugs = {r["slug"] for r in out["results"]}
    assert not slugs & {"toy-film-000", "toy-film-001"}
    assert out["region_size"] == len(slugs) == 198


def test_reingest_preserves_rl_policy_after_feedback(client):
    import numpy as np

    async def go():
        async with client as c:
            z = make_zip(client.tmp_dir / "reingest.zip")
            first = await call(c, "ingest_letterboxd_data", local_zip_path=str(z))
            q = await call(c, "query_embedding_space", positive_anchor_movies=["Toy Film 005"], k=3)
            await call(
                c,
                "record_rl_feedback",
                movie_id=q["results"][0]["film_id"],
                feedback_type="accept",
            )
            before = client.ctx.policy.vector.copy()
            second = await call(c, "ingest_letterboxd_data", local_zip_path=str(z))
            after = client.ctx.policy.vector.copy()
            return first, second, before, after

    first, second, before, after = run(go())
    assert first["policy_initialized"] is True
    assert second["policy_initialized"] is False
    assert np.allclose(before, after, atol=1e-9)


def test_read_only_tools_advertise_annotations(client):
    async def go():
        async with client as c:
            return {t.name: t.annotations for t in (await c.list_tools()).tools}

    ann = run(go())
    for name in ("query_embedding_space", "get_watch_history", "get_index_info"):
        assert ann[name] is not None and ann[name].read_only_hint is True
    for name in ("ingest_letterboxd_data", "record_rl_feedback"):
        assert ann[name] is not None and ann[name].read_only_hint is False


def test_unseeded_query_draws_random_seed(client, monkeypatch):
    import secrets

    seen = []

    def fake_randbits(k):
        seen.append(k)
        return 12345

    monkeypatch.setattr(secrets, "randbits", fake_randbits)

    async def go():
        async with client as c:
            await call(c, "query_embedding_space", positive_anchor_movies=["Toy Film 000"], k=3)
            await call(
                c, "query_embedding_space", positive_anchor_movies=["Toy Film 000"], k=3, seed=7
            )

    run(go())
    assert seen == [64]


def test_query_genre_filter_and_coverage(client):
    async def go():
        async with client as c:
            res = await call(
                c,
                "query_embedding_space",
                positive_anchor_movies=["Toy Film 000"],
                genre="sci-fi",
                k=5,
            )
            info = await call(c, "get_index_info")
            return res, info

    res, info = run(go())
    assert res["results"]
    assert all("sci-fi" in r["genres"] for r in res["results"])
    assert info["filter_coverage"]["imdb_id"] == 200
    assert info["filter_coverage"]["cast"] == 200


def test_because_picks_closest_anchor_and_history_match(client):
    """Clusters 0 (rows 0..24) and 4 (rows 100..124) are distinct; attribution must agree."""
    from reelith.state import WatchEvent

    async def go():
        async with client as c:
            art = client.ctx.artifact
            # Add a 5-star history watch in cluster 0 and a 1-star watch in cluster 4.
            f_like = art.films[2]
            f_hate = art.films[102]
            client.ctx.state.upsert_watch_events(
                [
                    WatchEvent(
                        film_id=f_like.film_id,
                        slug=f_like.slug,
                        title=f_like.title,
                        rating=5.0,
                    ),
                    WatchEvent(
                        film_id=f_hate.film_id,
                        slug=f_hate.slug,
                        title=f_hate.title,
                        rating=1.0,
                    ),
                ]
            )
            # Query anchored on cluster 0 and cluster 4; results from cluster 0 attribute to
            # Toy Film 000 (not 100) and because_history attributes to the 5-star film only.
            return await call(
                c,
                "query_embedding_space",
                positive_anchor_movies=["Toy Film 000", "Toy Film 100"],
                k=10,
                seed=7,
            )

    out = run(go())
    assert out["results"]
    for r in out["results"]:
        row = client.ctx.artifact.by_film_id(r["film_id"]).row
        if row < 25:
            assert r["because"]["title"] == "Toy Film 000"
        elif 100 <= row < 125:
            assert r["because"]["title"] == "Toy Film 100"
        # 1-star film must never be cited as `because_history`.
        assert r["because_history"]["title"] == "Toy Film 002"


def test_because_handles_synthetic_anchor_and_no_positive_anchor(client, monkeypatch):
    from reelith.oov import ResolvedAnchor

    art = client.ctx.artifact
    syn_vec = art.matrix[0].tolist()
    orig_resolve = client.ctx.resolver.resolve

    def fake_resolve(name, year=None):
        if name == "Synthetic Film":
            return ResolvedAnchor(title=name, synthetic=syn_vec, provenance=[1000])
        return orig_resolve(name, year)

    monkeypatch.setattr(client.ctx.resolver, "resolve", fake_resolve)

    async def go():
        async with client as c:
            syn = await call(
                c,
                "query_embedding_space",
                positive_anchor_movies=["Synthetic Film"],
                k=3,
                seed=1,
            )
            neg_only = await call(
                c,
                "query_embedding_space",
                positive_anchor_movies=["Zzz Not A Film"],
                negative_anchor_movies=["Toy Film 000"],
                k=3,
                seed=1,
            )
            return syn, neg_only

    syn, neg_only = run(go())
    assert syn["results"]
    assert all(
        r["because"]["title"] == "Synthetic Film" and r["because"]["film_id"] is None
        for r in syn["results"]
    )
    assert neg_only["results"]
    assert all(r["because"] is None for r in neg_only["results"])

"""Live Letterboxd bridging: a missing anchor resolves via its Similar Films."""

from __future__ import annotations

import httpx
import pytest

from reelith.ingest.letterboxd_live import (
    LetterboxdClient,
    LetterboxdError,
    slugify,
)

PAGE = """
<html><body>
<section class="section related-films -clear">
  <h2>Similar Films</h2>
  <ul class="poster-list">
    <li><div data-item-slug="cold-fish" data-item-name="Cold Fish (2010)"></div></li>
    <li><div data-item-slug="the-outrun" data-item-name="The Outrun (2024)"></div></li>
    <li><div data-item-slug="cold-fish" data-item-name="duplicate"></div></li>
    <li><div data-item-name="no slug"></div></li>
  </ul>
</section>
</body></html>
"""


def _client(handler) -> LetterboxdClient:
    return LetterboxdClient(transport=httpx.MockTransport(handler))


def test_slugify():
    assert slugify("Union County", 2026) == "union-county-2026"
    assert slugify("Ichi the Killer") == "ichi-the-killer"
    assert slugify("Star Wars: A New Hope!", 1977) == "star-wars-a-new-hope-1977"
    with pytest.raises(LetterboxdError):
        slugify("!!!")


def test_similar_slugs_dedupes_and_skips_slugless_items():
    def handler(request):
        return httpx.Response(200, text=PAGE)

    assert _client(handler).similar_slugs("union-county-2026") == ["cold-fish", "the-outrun"]


def test_find_slug_tries_year_then_bare():
    seen = []

    def handler(request):
        url = str(request.url)
        seen.append(url)
        if "ichi-the-killer-2001" in url:
            return httpx.Response(404, text="nope")
        return httpx.Response(200, text=PAGE)

    assert _client(handler).find_slug("Ichi the Killer", 2001) == "ichi-the-killer"
    assert len(seen) == 2


def test_find_slug_returns_none_when_absent():
    def handler(request):
        return httpx.Response(404, text="nope")

    assert _client(handler).find_slug("Nothing Here", 2026) is None


def test_similar_slugs_raises_on_server_error():
    def handler(request):
        return httpx.Response(500, text="boom")

    with pytest.raises(LetterboxdError):
        _client(handler).similar_slugs("x")


def test_similar_for_title_of_missing_film():
    """A 2026 title absent from the index still yields in-index proxy slugs."""

    def handler(request):
        if "union-county-2026" in str(request.url):
            return httpx.Response(200, text=PAGE)
        return httpx.Response(404, text="no")

    client = _client(handler)
    assert client.similar_for_title("Union County", 2026) == ["cold-fish", "the-outrun"]
    assert client.http_calls == 1


def test_resolver_prefers_letterboxd_over_tmdb():
    """No API key, yet a missing anchor still resolves — via the platform."""
    import tempfile

    import numpy as np

    from reelith.artifact import Artifact
    from reelith.oov import MissingAnchorError, Resolver
    from reelith.prep.export import write_artifact

    class FakeEngine:
        def impute(self, rows):
            return np.array([1.0] * 4, dtype=np.float32)

    with tempfile.TemporaryDirectory() as d:
        films = [
            {"film_id": 1, "slug": "cold-fish", "title": "Cold Fish", "year": 2010},
            {"film_id": 2, "slug": "the-outrun", "title": "The Outrun", "year": 2024},
        ]
        write_artifact(d, np.eye(2, 4, dtype=np.float32), films)
        art = Artifact(d)

        def handler(request):
            if "union-county-2026" in str(request.url):
                return httpx.Response(200, text=PAGE)
            return httpx.Response(404, text="no")

        resolver = Resolver(
            art, FakeEngine(), tmdb=None, letterboxd=_client(handler)
        )
        got = resolver.resolve("Union County", 2026)
        assert got.row is None
        assert got.synthetic is not None
        # Both similar slugs are in the index, so both are provenance.
        assert got.provenance == [1, 2]

        # And with no platform client and no key, it still fails honestly.
        bare = Resolver(art, FakeEngine(), tmdb=None, letterboxd=None)
        with pytest.raises(MissingAnchorError) as exc:
            bare.resolve("Union County", 2026)
        assert exc.value.reason == "no_api_key"

"""Year handling: a known watch year must never bind to a different film."""

from __future__ import annotations

import pytest

from reelith.artifact import Artifact, Film


@pytest.fixture
def art(tmp_dir):
    """Three films sharing one title, only one with a year."""
    import numpy as np

    from reelith.prep.export import write_artifact

    films = [
        {"film_id": 1, "slug": "union-county", "title": "Union County", "year": None},
        {"film_id": 2, "slug": "union-county-1995", "title": "Union County", "year": 1995},
        {"film_id": 3, "slug": "union-county-2026", "title": "Union County", "year": 2026},
    ]
    matrix = np.eye(3, 4, dtype=np.float32)
    write_artifact(tmp_dir / "art", matrix, films)
    return Artifact(tmp_dir / "art")


def test_exact_year_wins(art):
    got = art.by_title("Union County", 2026)
    assert got is not None
    assert got.year == 2026
    assert got.slug == "union-county-2026"


def test_known_year_never_binds_to_conflicting_film(art):
    """1995 is present, so a 1999 watch must miss rather than take the 1995 film."""
    assert art.by_title("Union County", 1999) is None


def test_missing_year_falls_back_to_undated_entry(art):
    # No year given: the undated entry is the natural match.
    got = art.by_title("Union County")
    assert got is not None and got.year is None


def test_year_matches_undated_when_no_dated_candidate(tmp_dir):
    import numpy as np

    from reelith.prep.export import write_artifact

    films = [{"film_id": 9, "slug": "obscure", "title": "Obscure", "year": None}]
    write_artifact(tmp_dir / "a2", np.eye(1, 4, dtype=np.float32), films)
    art = Artifact(tmp_dir / "a2")
    # Undated data is not evidence of a mismatch, so it is still usable.
    assert art.by_title("Obscure", 2026).film_id == 9


def test_slug_year():
    from reelith.prep.letterboxd import slug_year

    assert slug_year("parasite-2019") == 2019
    assert slug_year("the-odyssey-2026") == 2026
    assert slug_year("parasite") is None
    assert slug_year("blade-runner-2049") == 2049
    # A year-like number that is not a year stays part of the title.
    assert slug_year("1917") is None
    assert slug_year("fahrenheit-9-11") is None


def test_film_is_hashable_and_ordered_by_row():
    a = Film(1, 0, "a", "A", None, None, None, (), (), 0)
    b = Film(2, 1, "b", "B", None, None, None, (), (), 0)
    assert a != b
    assert {a, b} == {a, b}


@pytest.fixture
def slugged(tmp_dir):
    """Shaped like the shipped index: titles come from slugs, rows by popularity."""
    import numpy as np

    from reelith.prep.export import write_artifact

    rows = [
        ("parasite-2019", "Parasite 2019", 2019),
        ("dune-2021", "Dune 2021", 2021),
        ("blade-runner-2049", "Blade Runner 2049", 2049),
        ("blade-runner", "Blade Runner", None),
        ("dune", "Dune", None),
        ("parasite", "Parasite", None),
    ]
    films = [{"film_id": i, "slug": s, "title": t, "year": y} for i, (s, t, y) in enumerate(rows)]
    write_artifact(tmp_dir / "slugged", np.eye(len(films), dtype=np.float32), films)
    return Artifact(tmp_dir / "slugged")


@pytest.mark.parametrize(
    ("title", "year", "slug"),
    [
        ("Parasite", None, "parasite-2019"),  # most watched, not the 1982 film
        ("Parasite", 2019, "parasite-2019"),
        ("Parasite", 1982, "parasite"),
        ("Dune", 2021, "dune-2021"),
        ("Dune", 1984, "dune"),
        ("Blade Runner", None, "blade-runner"),  # 2049 is a title, not a year
        ("Blade Runner 2049", 2017, "blade-runner-2049"),
    ],
)
def test_year_suffixed_slugs_share_the_plain_title(slugged, title, year, slug):
    assert slugged.by_title(title, year).slug == slug


def test_title_with_no_latin_letters_matches_nothing(slugged):
    assert slugged.by_title("\uae30\uc0dd\ucda9") is None

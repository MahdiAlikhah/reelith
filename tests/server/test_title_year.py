"""Anchor titles may carry a year; it must reach the resolver."""

from __future__ import annotations

import pytest

from reelith.server import split_title_year


@pytest.mark.parametrize(
    ("text", "title", "year"),
    [
        ("Union County (2026)", "Union County", 2026),
        ("Ichi the Killer (2001)", "Ichi the Killer", 2001),
        ("Blade Runner 2049", "Blade Runner 2049", None),
        ("1917", "1917", None),
        ("Parasite", "Parasite", None),
        ("  Parasite  ", "Parasite", None),
        ("Amelie (2001) ", "Amelie", 2001),
        ("A Film (not a year)", "A Film (not a year)", None),
    ],
)
def test_split_title_year(text, title, year):
    assert split_title_year(text) == (title, year)

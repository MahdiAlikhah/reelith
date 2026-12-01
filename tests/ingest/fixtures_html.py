"""Synthetic Letterboxd HTML fixtures.

These reproduce Letterboxd's published markup conventions (`rated-N` classes
where N = 2 x stars, `col-day`/`col-film`/`col-year` diary cells, poster
containers on the ratings grid). They could NOT be recorded from the live site:
this environment has no network. Treat them as a parser contract, not proof that
today's HTML matches. When live access is available, capture one real page of
each type and reconcile — `tests/ingest/test_scraper.py` will then prove the
parser against reality.
"""

from __future__ import annotations

DIARY_PAGE_1 = """<!DOCTYPE html>
<html><body>
<table class="table diary">
  <tr>
    <td class="col-day"><a href="#">Jan 02, 2024</a><time datetime="2024-01-02"></time></td>
    <td class="col-film">
      <a href="/film/parasite-2019/" class="film-link" data-film-name="Parasite">
        <span class="film-title">Parasite</span>
      </a>
    </td>
    <td class="col-year">2019</td>
    <td class="col-rating"><span class="rating rated-10">★★★★★</span></td>
  </tr>
  <tr class="has-icon-like">
    <td class="col-day"><a href="#">Feb 14, 2024</a><time datetime="2024-02-14"></time></td>
    <td class="col-film">
      <a href="/film/portrait-of-a-lady-on-fire-2019/" class="film-link">
        <span class="film-title">Portrait of a Lady on Fire</span>
      </a>
    </td>
    <td class="col-year">2019</td>
    <td class="col-rating"><span class="rating rated-9">★★★★½</span></td>
    <td><span class="icon-liked"></span></td>
  </tr>
</table>
</body></html>
"""

DIARY_PAGE_2 = """<!DOCTYPE html>
<html><body>
<table class="table diary">
  <tr>
    <td class="col-day"><time datetime="2024-03-01"></time></td>
    <td class="col-film">
      <a href="/film/oldboy-2003/" class="film-link">
        <span class="film-title">Oldboy</span>
      </a>
    </td>
    <td class="col-year">2003</td>
    <td class="col-rating"><span class="rating rated-7">★★★½</span></td>
  </tr>
</table>
</body></html>
"""

DIARY_EMPTY = """<!DOCTYPE html><html><body><div class="empty-diary"></div></body></html>"""

RATINGS_PAGE_1 = """<!DOCTYPE html>
<html><body>
<ul class="poster-list">
  <li class="poster-container" data-film-name="Parasite">
    <img alt="Parasite (2019)" src="/img/parasite.jpg" />
    <a href="/film/parasite-2019/"><span class="rating rated-10"></span></a>
  </li>
  <li class="poster-container" data-film-name="Oldboy">
    <img alt="Oldboy (2003)" src="/img/oldboy.jpg" />
    <a href="/film/oldboy-2003/"><span class="rating rated-7"></span></a>
  </li>
</ul>
</body></html>
"""

RATINGS_PAGE_2 = """<!DOCTYPE html>
<html><body>
<ul class="poster-list">
  <li class="poster-container" data-film-name="In the Mood for Love">
    <img alt="In the Mood for Love (2000)" src="/img/mood.jpg" />
    <a href="/film/in-the-mood-for-love-2000/"><span class="rating rated-10"></span></a>
  </li>
  <li class="poster-container" data-film-name="Unrated Film">
    <img alt="Unrated Film (2021)" src="/img/unrated.jpg" />
    <a href="/film/unrated-film-2021/"></a>
  </li>
</ul>
</body></html>
"""

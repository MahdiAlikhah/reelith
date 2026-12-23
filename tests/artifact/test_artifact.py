import shutil
from pathlib import Path

import numpy as np
import pytest

from reelith.artifact import Artifact, ArtifactError, normalize_title
from reelith.prep.fixture_gen import build_fixture
from reelith.prep.hilbert import hilbert_ranks

_TOY = Path(__file__).resolve().parent.parent / "_tmp" / "toy-artifact"


@pytest.fixture(scope="module")
def toy() -> Artifact:
    build_fixture(_TOY)
    return Artifact(_TOY)


def test_fixture_loads_and_is_unit_norm(toy):
    assert toy.rows == 200
    assert toy.dim == 64
    assert np.allclose(np.linalg.norm(toy.matrix, axis=1), 1.0, atol=1e-5)


def test_hilbert_ranks_are_unique_and_dense(toy):
    ranks = sorted(f.hilbert_rank for f in toy.films)
    assert ranks == list(range(len(ranks)))


def test_hilbert_rank_is_deterministic():
    rng = np.random.default_rng(7)
    m = rng.normal(size=(50, 8))
    assert np.array_equal(hilbert_ranks(m), hilbert_ranks(m))


def test_nearest_neighbor_is_same_cluster(toy):
    # Fixture is laid out 25 films per cluster in row order.
    row = 3
    cluster = [f.row for f in toy.films if f.row // 25 == 0]
    sims = toy.matrix[cluster] @ toy.matrix[row]
    assert cluster[int(np.argmax(sims))] // 25 == row // 25


def test_lookup_by_slug_and_title(toy):
    f = toy.by_slug("toy-film-000")
    assert f is not None and f.film_id == 1000
    assert toy.by_title("Toy Film 000") == f
    assert toy.by_slug("nope") is None


def test_lookup_by_film_id(toy):
    f = toy.by_slug("toy-film-000")
    assert toy.by_film_id(f.film_id) == f
    assert toy.by_film_id(999999) is None


def test_prefix_lookup_finds_a_longer_title(toy):
    """A partial title must still find the film it prefixes."""
    hit = toy.by_title("Toy Film 00")
    assert hit is not None
    assert hit.title.startswith("Toy Film 00")


def test_prefix_lookup_returns_none_when_nothing_matches(toy):
    assert toy.by_title("Zzz") is None


def test_fuzzy_title_finds_a_near_miss(toy):
    hit = toy.fuzzy_title("Toy Film 00O")
    assert hit is not None
    assert hit.title.startswith("Toy Film 00")


def test_fuzzy_title_picks_the_first_equal_scoring_title(toy):
    """Ties resolve to the earliest title, not the alphabetically last one."""
    hit = toy.fuzzy_title("Toy Film 00O")
    assert hit.title == "Toy Film 000"


def test_fuzzy_title_rejects_a_distant_miss(toy):
    assert toy.fuzzy_title("Zzz Not A Film", 0.9) is None


def test_normalize_title_ignores_case_and_punctuation():
    assert normalize_title("Amelie!") == normalize_title("amelie")
    assert normalize_title("Am\u00e9lie") == normalize_title("amelie")
    assert normalize_title("Spider-Man: No Way Home") == normalize_title("spider man no way home")


def test_metadata_filters(toy):
    rows = toy.rows_matching(year_min=2000)
    assert len(rows) > 0
    assert all(toy.films[r].year >= 2000 for r in rows)
    assert len(toy.rows_matching(runtime_max=1)) == 0
    assert len(toy.rows_matching(genre="sci-fi")) > 0


def test_rejects_bad_magic(tmp_dir):
    dst = tmp_dir / "bad"
    shutil.copytree(_TOY, dst)
    raw = bytearray((dst / "embeddings.bin").read_bytes())
    raw[:4] = b"XXXX"
    (dst / "embeddings.bin").write_bytes(raw)
    with pytest.raises(ArtifactError, match="magic"):
        Artifact(dst)


def test_rejects_truncated(tmp_dir):
    dst = tmp_dir / "short"
    shutil.copytree(_TOY, dst)
    raw = (dst / "embeddings.bin").read_bytes()
    (dst / "embeddings.bin").write_bytes(raw[:-100])
    with pytest.raises(ArtifactError, match="size"):
        Artifact(dst)


def test_missing_artifact_message(tmp_dir):
    with pytest.raises(ArtifactError, match="missing"):
        Artifact(tmp_dir / "nope")

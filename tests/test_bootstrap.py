"""First-run bootstrap: a bare install must never hit a startup error."""

from __future__ import annotations

import json

import httpx
import pytest

from reelith import bootstrap


@pytest.fixture(autouse=True)
def _no_ambient_artifact(monkeypatch):
    for k in ("REELITH_ARTIFACT_DIR", "REELITH_NO_BOOTSTRAP", "REELITH_BUNDLE_URL"):
        monkeypatch.delenv(k, raising=False)


def write_artifact(d, *, films=2, dim=4, sizes=None):
    """A minimally valid artifact on disk."""
    (d).mkdir(parents=True, exist_ok=True)
    (d / "meta.json").write_text(json.dumps({"films": films, "dim": dim}))
    (d / "embeddings.bin").write_bytes(b"\0" * (films * dim * 4))
    (d / "films.sidecar.parquet").write_bytes(b"\0" * 8)
    if sizes:
        for name, n in sizes.items():
            (d / name).write_bytes(b"\0" * n)
    return d


def test_is_complete_requires_all_three_files(tmp_dir):
    assert not bootstrap.is_complete(tmp_dir)
    (tmp_dir / "embeddings.bin").write_bytes(b"x")
    (tmp_dir / "films.sidecar.parquet").write_bytes(b"x")
    assert not bootstrap.is_complete(tmp_dir)
    (tmp_dir / "meta.json").write_text("{}")
    assert bootstrap.is_complete(tmp_dir)


def test_bundle_files_are_exactly_the_runtime_set():
    """train.parquet is a build input and must never be fetched at runtime."""
    assert bootstrap.BUNDLE_FILES == ("embeddings.bin", "films.sidecar.parquet", "meta.json")
    assert "train.parquet" not in bootstrap.BUNDLE_FILES


def test_looks_valid_accepts_a_good_artifact(tmp_dir):
    write_artifact(tmp_dir / "a")
    assert bootstrap.looks_valid(tmp_dir / "a")


def test_looks_valid_rejects_truncated_embeddings(tmp_dir):
    """A half-downloaded embeddings.bin must not pass for a usable index."""
    write_artifact(tmp_dir / "a", films=10, dim=8)
    (tmp_dir / "a" / "embeddings.bin").write_bytes(b"\0" * 10)
    assert not bootstrap.looks_valid(tmp_dir / "a")


def test_looks_valid_rejects_corrupt_meta(tmp_dir):
    write_artifact(tmp_dir / "a")
    (tmp_dir / "a" / "meta.json").write_text("not json")
    assert not bootstrap.looks_valid(tmp_dir / "a")


def test_existing_artifact_is_left_alone(tmp_dir, monkeypatch):
    write_artifact(tmp_dir)

    def boom(*a, **k):
        raise AssertionError("must not touch an existing artifact")

    monkeypatch.setattr(bootstrap, "_try_bundle", boom)
    monkeypatch.setattr(bootstrap, "_build_from_dataset", boom)
    assert bootstrap.build_if_missing(tmp_dir) == tmp_dir


def test_opt_out_fails_with_actionable_message(tmp_dir, monkeypatch):
    monkeypatch.setenv("REELITH_NO_BOOTSTRAP", "1")
    with pytest.raises(RuntimeError) as exc:
        bootstrap.build_if_missing(tmp_dir)
    msg = str(exc.value)
    assert "REELITH_NO_BOOTSTRAP" in msg
    assert "letterboxd" in msg


def test_bundle_is_tried_before_the_dataset(tmp_dir, monkeypatch):
    """The 40MB bundle must be preferred over the 107MB rebuild."""
    calls = []

    def fake_bundle(target, *, log):
        calls.append("bundle")
        write_artifact(target)
        return True

    def fake_dataset(target, *, log):
        calls.append("dataset")

    monkeypatch.setattr(bootstrap, "_try_bundle", fake_bundle)
    monkeypatch.setattr(bootstrap, "_build_from_dataset", fake_dataset)
    bootstrap.build_if_missing(tmp_dir / "art")
    assert calls == ["bundle"]


def test_falls_back_to_dataset_when_bundle_unavailable(tmp_dir, monkeypatch):
    calls = []

    def fake_bundle(target, *, log):
        calls.append("bundle")
        return False

    def fake_dataset(target, *, log):
        calls.append("dataset")
        write_artifact(target)

    monkeypatch.setattr(bootstrap, "_try_bundle", fake_bundle)
    monkeypatch.setattr(bootstrap, "_build_from_dataset", fake_dataset)
    bootstrap.build_if_missing(tmp_dir / "art")
    assert calls == ["bundle", "dataset"]


def test_bundle_that_fails_its_check_is_not_accepted(tmp_dir, monkeypatch):
    """A bundle which downloads but is truncated must fall through, not pass."""

    def short_bundle(target, *, log):
        write_artifact(target, films=10, dim=8)
        (target / "embeddings.bin").write_bytes(b"\0" * 4)
        return True

    def fake_dataset(target, *, log):
        write_artifact(target)

    monkeypatch.setattr(bootstrap, "_try_bundle", short_bundle)
    monkeypatch.setattr(bootstrap, "_build_from_dataset", fake_dataset)
    bootstrap.build_if_missing(tmp_dir / "art")
    assert bootstrap.looks_valid(tmp_dir / "art")


def test_failure_names_both_manual_commands(tmp_dir, monkeypatch):
    def fake_bundle(target, *, log):
        return False

    def fake_dataset(target, *, log):
        raise OSError("no network")

    monkeypatch.setattr(bootstrap, "_try_bundle", fake_bundle)
    monkeypatch.setattr(bootstrap, "_build_from_dataset", fake_dataset)
    with pytest.raises(RuntimeError) as exc:
        bootstrap.build_if_missing(tmp_dir / "art")
    msg = str(exc.value)
    assert "no network" in msg
    assert "fetch-letterboxd" in msg
    assert "letterboxd --outdir" in msg


def test_bootstrap_disabled_env_parsing(monkeypatch):
    for value in ("1", "true", "YES", " true "):
        monkeypatch.setenv("REELITH_NO_BOOTSTRAP", value)
        assert bootstrap.bootstrap_disabled()
    for value in ("", "0", "false"):
        monkeypatch.setenv("REELITH_NO_BOOTSTRAP", value)
        assert not bootstrap.bootstrap_disabled()


def test_default_artifact_dir_honours_home(tmp_dir, monkeypatch):
    monkeypatch.setenv("REELITH_HOME", str(tmp_dir))
    assert bootstrap.default_artifact_dir() == tmp_dir / "artifact"


def test_bundle_url_can_be_overridden(monkeypatch):
    monkeypatch.setenv("REELITH_BUNDLE_URL", "http://127.0.0.1:9/index/")
    assert bootstrap.bundle_url() == "http://127.0.0.1:9/index"


def test_progress_bar_is_determinate_with_total():
    bar = bootstrap.progress_bar(55_000_000, 110_000_000)
    assert "50%" in bar
    assert "55/110 MB" in bar
    assert "-" in bar and "#" in bar


def test_progress_bar_handles_unknown_total():
    bar = bootstrap.progress_bar(46_000_000, None)
    assert "46 MB" in bar
    assert "%" not in bar


def test_progress_bar_never_overflows():
    bar = bootstrap.progress_bar(200_000_000, 100_000_000)
    assert "100%" in bar
    assert bar.count("#") == bootstrap.BAR_WIDTH


def test_unpublished_repo_falls_back_to_rebuild(tmp_dir, monkeypatch):
    """Every bundle file 404s (repo not published yet) -> must rebuild, not crash."""

    def handler(request):
        return httpx.Response(404, content=b"not found")

    mock_stream(monkeypatch, handler)
    monkeypatch.setenv("REELITH_BUNDLE_URL", "https://example.invalid/resolve/main")

    built = []

    def fake_dataset(target, *, log):
        built.append(True)
        write_artifact(target)

    monkeypatch.setattr(bootstrap, "_build_from_dataset", fake_dataset)
    target = tmp_dir / "art"
    assert bootstrap.build_if_missing(target, log=lambda m: None) == target
    assert built == [True]
    assert bootstrap.looks_valid(target)


def test_bundle_download_is_resumable_across_files(tmp_dir, monkeypatch):
    """A file already present must not be re-downloaded (partial progress survives)."""
    target = tmp_dir / "art"
    target.mkdir()
    (target / "embeddings.bin").write_bytes(b"\0" * 32)  # pretend already fetched

    fetched = []

    def handler(request):
        path = str(request.url).split(":9")[-1]
        fetched.append(path)
        if path.endswith("meta.json"):
            body = json.dumps({"films": 2, "dim": 4}).encode()
        else:
            body = b"\0" * 8
        return httpx.Response(200, headers={"content-length": str(len(body))}, content=body)

    mock_stream(monkeypatch, handler)
    monkeypatch.setenv("REELITH_BUNDLE_URL", "http://127.0.0.1:9")
    bootstrap._try_bundle(target, log=lambda m: None)
    assert not any("embeddings.bin" in f for f in fetched)


def test_progress_bar_shows_bytes_for_small_files():
    """meta.json is ~300 B; "0/0 MB" would look like a broken bar."""
    bar = bootstrap.progress_bar(300, 300)
    assert "300/300 B" in bar
    assert "MB" not in bar


def test_progress_logs_to_stderr_not_stdout(capsys):
    """stdout is the MCP protocol channel; a stray print corrupts the wire."""
    bootstrap.default_log("hello")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "hello" in captured.err


def mock_stream(monkeypatch, handler):
    """Point httpx.stream at a MockTransport, so no test touches the network."""
    monkeypatch.setattr(
        httpx,
        "stream",
        lambda method, url, **k: httpx.Client(
            transport=httpx.MockTransport(handler)
        ).stream(method, url),
    )


def test_unreachable_bundle_is_not_fatal(tmp_dir, monkeypatch):
    """A dead bundle host must be reported and skipped, not raised."""

    def handler(request):
        raise httpx.ConnectError("refused")

    mock_stream(monkeypatch, handler)
    messages = []
    assert bootstrap._try_bundle(tmp_dir / "a", log=messages.append) is False
    assert any("unavailable" in m for m in messages)


def test_truncated_download_is_rejected(tmp_dir, monkeypatch):
    """A short read must not become a silently corrupt index."""

    def handler(request):
        return httpx.Response(200, headers={"content-length": "1000"}, content=b"x" * 10)

    mock_stream(monkeypatch, handler)
    dest = tmp_dir / "embeddings.bin"
    with pytest.raises(RuntimeError) as exc:
        bootstrap._fetch("http://example/embeddings.bin", dest, log=lambda m: None)
    assert "truncated" in str(exc.value)
    assert not dest.exists()
    assert not dest.with_suffix(".bin.part").exists()


def test_full_bundle_download_writes_all_three_files(tmp_dir, monkeypatch):
    """End-to-end of the bundle path over a mock HTTP server."""
    payloads = {
        "/embeddings.bin": b"\0" * 32,
        "/films.sidecar.parquet": b"\0" * 8,
        "/meta.json": json.dumps({"films": 2, "dim": 4}).encode(),
    }

    def handler(request):
        body = payloads[str(request.url).split(":9")[-1]]
        return httpx.Response(200, headers={"content-length": str(len(body))}, content=body)

    mock_stream(monkeypatch, handler)
    monkeypatch.setenv("REELITH_BUNDLE_URL", "http://127.0.0.1:9")

    target = tmp_dir / "art"
    assert bootstrap.build_if_missing(target, log=lambda m: None) == target
    for name in bootstrap.BUNDLE_FILES:
        assert (target / name).exists()
    assert bootstrap.looks_valid(target)

"""`reelith doctor` must diagnose, not crash, and return a usable exit code."""

from __future__ import annotations

from reelith import bootstrap, doctor


def test_doctor_reports_ready_index(tmp_dir, monkeypatch, capsys):
    import json

    monkeypatch.setenv("REELITH_HOME", str(tmp_dir))
    art = tmp_dir / "artifact"
    art.mkdir()
    (art / "meta.json").write_text(json.dumps({"films": 4, "dim": 2}))
    (art / "embeddings.bin").write_bytes(b"\0" * (4 * 2 * 4))
    (art / "films.sidecar.parquet").write_bytes(b"\0" * 8)

    # Bundle host is irrelevant here; keep the test offline.
    monkeypatch.setattr(doctor, "run", doctor.run)
    monkeypatch.setattr(
        "httpx.get", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("offline"))
    )
    code = doctor.run()
    out = capsys.readouterr().out
    assert "index ready: 4 films x 2 dims" in out
    assert code == 0


def test_doctor_flags_truncated_index(tmp_dir, monkeypatch, capsys):
    import json

    monkeypatch.setenv("REELITH_HOME", str(tmp_dir))
    art = tmp_dir / "artifact"
    art.mkdir()
    (art / "meta.json").write_text(json.dumps({"films": 10, "dim": 8}))
    (art / "embeddings.bin").write_bytes(b"\0" * 8)  # truncated
    (art / "films.sidecar.parquet").write_bytes(b"\0" * 8)

    monkeypatch.setattr(
        "httpx.get", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("offline"))
    )
    code = doctor.run()
    out = capsys.readouterr().out
    assert "looks truncated" in out
    assert code == 1


def test_doctor_warns_when_no_index_and_bootstrap_disabled(tmp_dir, monkeypatch, capsys):
    monkeypatch.setenv("REELITH_HOME", str(tmp_dir))
    monkeypatch.setenv("REELITH_NO_BOOTSTRAP", "1")
    monkeypatch.setattr(
        "httpx.get", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("offline"))
    )
    code = doctor.run()
    out = capsys.readouterr().out
    assert "REELITH_NO_BOOTSTRAP" in out
    assert code == 1


def test_doctor_suggests_uvx_when_healthy(tmp_dir, monkeypatch, capsys):
    import json

    monkeypatch.setenv("REELITH_HOME", str(tmp_dir))
    art = tmp_dir / "artifact"
    art.mkdir()
    (art / "meta.json").write_text(json.dumps({"films": 2, "dim": 2}))
    (art / "embeddings.bin").write_bytes(b"\0" * (2 * 2 * 4))
    (art / "films.sidecar.parquet").write_bytes(b"\0" * 8)
    monkeypatch.setattr(
        "httpx.get", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("offline"))
    )
    doctor.run()
    out = capsys.readouterr().out
    assert "uvx" in out and "mcpServers" in out
    assert "Looks good" in out


def test_doctor_does_not_claim_ready_with_no_index(tmp_dir, monkeypatch, capsys):
    """An empty install that will bootstrap is usable, but must not say 'good'."""
    monkeypatch.setenv("REELITH_HOME", str(tmp_dir))

    class R:
        status_code = 200

    monkeypatch.setattr("httpx.get", lambda *a, **k: R())
    code = doctor.run()
    out = capsys.readouterr().out
    assert "Looks good" not in out
    assert "first request will download it" in out
    assert code == 0


def test_doctor_treats_401_as_unpublished(tmp_dir, monkeypatch, capsys):
    """A private or absent repo answers 401; that is 'not published', not 'broken'."""
    monkeypatch.setenv("REELITH_HOME", str(tmp_dir))

    class R:
        status_code = 401

    monkeypatch.setattr("httpx.get", lambda *a, **k: R())
    doctor.run()
    out = capsys.readouterr().out
    assert "not published (401)" in out
    assert "107 MB" in out


def test_server_main_routes_doctor(monkeypatch):
    """`reelith doctor` must not start an MCP server."""
    import sys

    import reelith.server as srv

    called = []
    monkeypatch.setattr(sys, "argv", ["reelith", "doctor"])
    monkeypatch.setattr("reelith.doctor.main", lambda: called.append(True))
    srv.main()
    assert called == [True]


def test_server_main_explains_itself_on_a_terminal(tmp_dir, monkeypatch, capsys):
    """Typing `reelith` in a shell used to download the index then hang forever.

    stdio serving blocks on stdin, so a human sees nothing. It must print what it
    is and how to wire it up instead.
    """
    import sys

    import reelith.server as srv

    ctx = type("C", (), {"close": lambda self: None})()
    monkeypatch.setattr(sys, "argv", ["reelith"])
    monkeypatch.setattr(srv, "build_context", lambda *a, **k: ctx)
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    started = []
    monkeypatch.setattr(srv, "create_server", lambda: type(
        "S", (), {"run": lambda self, mode: started.append(mode)}
    )())

    srv.main()

    assert started == [], "must not block on stdin when a human is watching"
    err = capsys.readouterr().err
    assert "MCP server" in err
    assert "mcpServers" in err
    assert "doctor" in err


def test_bootstrap_files_are_what_doctor_expects():
    assert bootstrap.BUNDLE_FILES == ("embeddings.bin", "films.sidecar.parquet", "meta.json")


def test_doctor_fetch_downloads_missing_index(tmp_dir, monkeypatch, capsys):
    import json

    monkeypatch.setenv("REELITH_HOME", str(tmp_dir))
    fetched = []

    def fake_fetch(target):
        fetched.append(target)
        target.mkdir(parents=True, exist_ok=True)
        (target / "meta.json").write_text(json.dumps({"films": 2, "dim": 2}))
        (target / "embeddings.bin").write_bytes(b"\0" * (2 * 2 * 4))
        (target / "films.sidecar.parquet").write_bytes(b"\0" * 8)
        return target

    monkeypatch.setattr(bootstrap, "build_if_missing", fake_fetch)
    monkeypatch.setattr(bootstrap, "refresh_delta", lambda *a, **k: False)
    monkeypatch.setattr(
        "httpx.get", lambda *a, **k: (_ for _ in ()).throw(ConnectionError("offline"))
    )
    code = doctor.run(fetch=True)
    out = capsys.readouterr().out
    assert fetched == [tmp_dir / "artifact"]
    assert "Looks good" in out
    assert code == 0

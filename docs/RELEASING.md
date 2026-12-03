# Releasing

Two independent things get published. They are versioned separately on purpose.

| What | Where | When |
|---|---|---|
| the package (code + prebuilt wheels) | PyPI | every version tag |
| the index bundle (42 MB, 3 files) | GitHub release `data-vN` | when the index changes |

Keeping them apart means a code-only release never breaks the data URL that every
existing install points at.

## 1. Prepare the repo (once)

Owner, package name and URLs are already filled in: `MahdiAlikhah/reelith`,
publisher `reelith`. Remaining one-time steps:

1. On PyPI, add a **Trusted Publisher** at
   <https://pypi.org/manage/account/publishing/>:

   | Field | Value |
   |---|---|
   | PyPI project | `reelith` |
   | Owner | `MahdiAlikhah` |
   | Repository | `reelith` |
   | Workflow | `release.yml` |
   | Environment | `pypi` |

   No API token or secret is needed — the workflow authenticates with OIDC.
   Submit it *before* the first tag push: the publisher must exist or the
   upload is rejected.
2. On GitHub, create an environment named `pypi` (Settings → Environments).
   Optional: add required reviewers to gate publishing.

## 2. Publish the index bundle (once per data change)

The index is not built in CI: it needs the 107 MB ratings dataset and a few
seconds of CPU, and it changes far less often than the code.

```bash
python -m reelith.prep fetch-letterboxd
python -m reelith.prep letterboxd --outdir bundle
gh release create data-v1 bundle/embeddings.bin bundle/films.sidecar.parquet \
  bundle/meta.json --title "Index v1" --notes "138016 films, 64 dims"
```

`bootstrap.py` then fetches:

```
https://github.com/<you>/reelith/releases/download/data-v1/embeddings.bin
```

To move to a new index later, publish `data-v2`, update `BUNDLE_URL`, and ship a
code release. Old installs keep working against `data-v1` until they upgrade.

## 3. Publish the package

```bash
# bump the version in pyproject.toml and Cargo.toml (workspace.package.version)
git commit -am "release v0.1.0"
git tag v0.1.0
# push only the new tag: --tags would re-push old ones and start failing publishes
git push origin main v0.1.0
```

The tag triggers `.github/workflows/release.yml`:

- builds 4 wheels — linux x86_64, windows x86_64, macOS x86_64, macOS arm64
  (abi3-py311, so no per-interpreter matrix)
- builds an sdist
- asserts the tag matches the package version, then publishes to PyPI

## 4. Verify

```bash
uvx reelith doctor
```

Run it on a machine that has never used reelith. It should report the index
fetching from your bundle, then print the client entry.

## Local check before tagging

```bash
uv build                                 # wheel + sdist in dist/
uv tool install dist/*.whl               # does the console script work?
reelith doctor
pip install dist/*.tar.gz                # needs Rust; tests the source path
```

## Shortcuts and limits

<!-- shortcut: only these four platforms are built; add win-arm64 or linux-aarch64
     to the matrix when someone asks. -->
<!-- shortcut: no index checksum. The size check in bootstrap catches truncation,
     not corruption; add a SHA256SUMS asset and verify it when the bundle is
     large enough that a corrupt download is likely. -->

# Legacy reference snippets (pre-spec prototype, handed over 2026-11-30)

Preserved verbatim from the owner's earlier work so the adopt/reject/fix decisions
recorded in the module specs are auditable. **This code does not build as-is** —
known defects are listed per artifact below and in `spec/SPEC-vector-engine.md`,
`spec/SPEC-local-state.md`, `spec/SPEC-letterboxd-ingest.md`, `spec/SPEC-mcp-server.md`.
It is reference material, not part of the V1 build.

## Triage summary

| Artifact | Verdict | Notes |
|---|---|---|
| `unranking.rs` Fenwick/unrank core | **Adopt with fixes** | Init bug (`tree[i] = 1` must be `+= 1` — find_kth then returns OOB); `thread_rng` → seeded `StdRng`; add f64 weighted Fenwick as default mode |
| `lib.rs` (v1) | **Adopt pattern** | `#[pyfunction]` wrappers around plain core fns |
| `lib.rs` (v2 update) | **Reject** | Registers plain fns via `wrap_pyfunction!` — cannot compile |
| `indexer.rs` EmbeddingIndex | **Adopt with changes** | LREC magic+version header replaces bare `[N, dim]`; single mmap `unsafe` gets a SAFETY comment |
| `Cargo.toml` | **Reject deps** | `faiss-sys` (heavy system ANN dep for a 40 MB brute-force problem), `numpy`/`ndarray` crates (unneeded at our FFI sizes); `rand` kept |
| `pyproject.toml` | **Reject deps** | `sqlite3` pip line (broken — stdlib instead); `litellm` (V2, client-side); `mcp` kept (pin `>=1.2,<2`) |
| `ingest.py` | **Adopt pieces** | Slug extraction + column names adopted; `utf-8-sig` fix; `force_rebuild=True` on ingest rejected (destroys RL state); table split rejected (masking leak) |

---

## Cargo.toml

```toml
[package]
name = "letterboxd_agent_core"
version = "0.1.0"
edition = "2021"

[lib]
name = "letterboxd_agent_core"
crate-type = ["cdylib"]

[dependencies]
pyo3 = { version = "0.20", features = ["extension-module", "abi3-py311"] }
numpy = "0.20"
ndarray = "0.15"
# For the quantized embedding space (can swap for hnsw_rs if preferred)
faiss-sys = "0.11"
rand = "0.8"
```

## pyproject.toml

```toml
[build-system]
requires = ["maturin>=1.4,<2.0"]
build-backend = "maturin"

[project]
name = "letterboxd-mcp-agent"
version = "0.1.0"
requires-python = ">=3.11"
dependencies = [
    "mcp>=0.1.0",
    "litellm>=1.0.0",
    "numpy>=1.24",
    "sqlite3",
]

[tool.maturin]
features = ["pyo3/extension-module"]
```

## src/unranking.rs

```rust
use rand::Rng;

/// A Fenwick Tree (Binary Indexed Tree) to track available indices
/// for O(N log N) Lehmer unranking.
pub struct FenwickTree {
    tree: Vec<usize>,
    size: usize,
}

impl FenwickTree {
    pub fn new(size: usize) -> Self {
        let mut tree = vec![0; size + 1];
        // Initialize tree such that every element is initially available (count = 1)
        for i in 1..=size {
            tree[i] = 1;
            let parent = i + (i & (!i + 1)); // i + LSB
            if parent <= size {
                let val = tree[i];
                tree[parent] += val;
            }
        }
        Self { tree, size }
    }

    /// Add `delta` to the frequency at `index` (1-based)
    pub fn add(&mut self, mut index: usize, delta: isize) {
        while index <= self.size {
            if delta > 0 {
                self.tree[index] += delta as usize;
            } else {
                self.tree[index] -= (-delta) as usize;
            }
            index += index & (!index + 1);
        }
    }

    /// Find the 1-based index that corresponds to the `k`-th available element
    pub fn find_kth(&self, mut k: usize) -> usize {
        let mut index = 0;
        let bit_mask = self.size.next_power_of_two();
        let mut step = bit_mask;

        while step > 0 {
            let next_index = index + step;
            if next_index <= self.size && self.tree[next_index] < k {
                index = next_index;
                k -= self.tree[index];
            }
            step >>= 1;
        }
        index + 1
    }
}

/// Unranks a Lehmer code (a sequence of indices) into a specific subset/permutation
/// of size `k` from `n` items, ensuring no repetition and O(N log N) complexity.
pub fn unrank_subset(n: usize, k: usize, lehmer_code: &[usize]) -> Vec<usize> {
    assert_eq!(lehmer_code.len(), k, "Lehmer code length must match subset size k");

    let mut tree = FenwickTree::new(n);
    let mut subset = Vec::with_capacity(k);

    for &code_val in lehmer_code {
        // Lehmer code values are 0-based; we need the (code_val + 1)-th available item
        let selected_1_based = tree.find_kth(code_val + 1);

        // Remove the selected item from the available pool
        tree.add(selected_1_based, -1);

        // Store as 0-based index for the embedding space
        subset.push(selected_1_based - 1);
    }

    subset
}

/// Generates a valid random Lehmer code for selecting `k` items from `n`.
pub fn generate_random_lehmer(n: usize, k: usize) -> Vec<usize> {
    let mut rng = rand::thread_rng();
    let mut code = Vec::with_capacity(k);
    for i in 0..k {
        // At step i, there are (n - i) available choices
        code.push(rng.gen_range(0..(n - i)));
    }
    code
}
```

## src/lib.rs (v1 — adopted pattern)

```rust
use pyo3::prelude::*;
use pyo3::exceptions::PyValueError;

mod unranking;

#[pyfunction]
#[pyo3(signature = (n, k, lehmer_code))]
fn unrank_subset(n: usize, k: usize, lehmer_code: Vec<usize>) -> PyResult<Vec<usize>> {
    if k > n {
        return Err(PyValueError::new_err("k cannot be strictly greater than n."));
    }
    if lehmer_code.len() != k {
        return Err(PyValueError::new_err("The length of the Lehmer code must exactly match k."));
    }
    let subset = unranking::unrank_subset(n, k, &lehmer_code);
    Ok(subset)
}

#[pyfunction]
#[pyo3(signature = (n, k))]
fn generate_random_lehmer(n: usize, k: usize) -> PyResult<Vec<usize>> {
    if k > n {
        return Err(PyValueError::new_err("k cannot be strictly greater than n."));
    }
    Ok(unranking::generate_random_lehmer(n, k))
}

#[pymodule]
fn letterboxd_agent_core(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(unrank_subset, m)?)?;
    m.add_function(wrap_pyfunction!(generate_random_lehmer, m)?)?;
    Ok(())
}
```

## src/lib.rs (v2 — rejected, does not compile: plain fns passed to wrap_pyfunction!)

```rust
mod unranking;
mod indexer;

use pyo3::prelude::*;
use indexer::EmbeddingIndex;

#[pymodule]
fn letterboxd_agent_core(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_class::<EmbeddingIndex>()?;
    m.add_function(wrap_pyfunction!(unranking::unrank_subset, m)?)?;
    m.add_function(wrap_pyfunction!(unranking::generate_random_lehmer, m)?)?;
    Ok(())
}
```

## src/indexer.rs

```rust
use pyo3::prelude::*;
use pyo3::exceptions::{PyIOError, PyIndexError};
use memmap2::Mmap;
use std::fs::File;
use std::convert::TryInto;

#[pyclass]
pub struct EmbeddingIndex {
    mmap: Mmap,
    #[pyo3(get)]
    pub num_items: usize,
    #[pyo3(get)]
    pub dim: usize,
}

#[pymethods]
impl EmbeddingIndex {
    #[new]
    pub fn new(path: &str) -> PyResult<Self> {
        let file = File::open(path).map_err(|e| PyIOError::new_err(e.to_string()))?;
        let mmap = unsafe { Mmap::map(&file).map_err(|e| PyIOError::new_err(e.to_string()))? };

        if mmap.len() < 8 {
            return Err(PyIOError::new_err("Embedding file too small to contain header."));
        }

        let num_items = u32::from_le_bytes(mmap[0..4].try_into().unwrap()) as usize;
        let dim = u32::from_le_bytes(mmap[4..8].try_into().unwrap()) as usize;

        let expected_len = 8 + (num_items * dim * 4);
        if mmap.len() < expected_len {
            return Err(PyIOError::new_err("Embedding file size does not match header dimensions."));
        }

        Ok(Self { mmap, num_items, dim })
    }

    pub fn get_vector(&self, index: usize) -> PyResult<Vec<f32>> {
        if index >= self.num_items {
            return Err(PyIndexError::new_err(format!("Movie index {} out of bounds", index)));
        }
        let start = 8 + (index * self.dim * 4);
        let end = start + (self.dim * 4);
        let bytes = &self.mmap[start..end];
        let mut vec = Vec::with_capacity(self.dim);
        for chunk in bytes.chunks_exact(4) {
            vec.push(f32::from_le_bytes(chunk.try_into().unwrap()));
        }
        Ok(vec)
    }
}
```

## letterboxd_agent/ingest.py

```python
import sqlite3
import csv
import zipfile
import os
from pathlib import Path
from typing import Optional

DB_PATH = Path("data/user_state.db")


def init_db(force_rebuild: bool = False):
    """Initializes the local SQLite database for the MDP state."""
    os.makedirs(DB_PATH.parent, exist_ok=True)

    if force_rebuild and DB_PATH.exists():
        os.remove(DB_PATH)

    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS watch_history (
            movie_id TEXT PRIMARY KEY,
            title TEXT,
            watch_date DATE,
            source TEXT
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS explicit_ratings (
            movie_id TEXT PRIMARY KEY,
            rating REAL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS rl_trajectory_logs (
            interaction_id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            recommended_movie_id TEXT,
            feedback_type TEXT,
            contextual_reward REAL
        )
    """)

    conn.commit()
    return conn


def ingest_from_zip(zip_path: str) -> dict:
    """Parses a local Letterboxd export .zip and populates the DB."""
    conn = init_db(force_rebuild=True)
    cursor = conn.cursor()

    stats = {"diary_entries": 0, "ratings": 0}

    with zipfile.ZipFile(zip_path, "r") as z:
        if "diary.csv" in z.namelist():
            with z.open("diary.csv") as f:
                reader = csv.DictReader(f.read().decode("utf-8").splitlines())
                for row in reader:
                    movie_id = row["Letterboxd URI"].split("/")[-2]
                    cursor.execute(
                        """
                        INSERT OR IGNORE INTO watch_history (movie_id, title, watch_date, source)
                        VALUES (?, ?, ?, 'zip')
                    """,
                        (movie_id, row["Name"], row["Watched Date"]),
                    )
                    stats["diary_entries"] += 1

        if "ratings.csv" in z.namelist():
            with z.open("ratings.csv") as f:
                reader = csv.DictReader(f.read().decode("utf-8").splitlines())
                for row in reader:
                    movie_id = row["Letterboxd URI"].split("/")[-2]
                    cursor.execute(
                        """
                        INSERT OR REPLACE INTO explicit_ratings (movie_id, rating)
                        VALUES (?, ?)
                    """,
                        (movie_id, float(row["Rating"])),
                    )
                    stats["ratings"] += 1

    conn.commit()
    conn.close()
    return stats


def ingest_from_username(username: str) -> dict:
    """Scrapes the public Letterboxd profile. (Mocked structure.)"""
    conn = init_db(force_rebuild=True)
    conn.close()
    return {"status": "Scraping initiated", "username": username}
```

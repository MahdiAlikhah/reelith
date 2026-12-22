//! Vector engine over the LREC artifact: mmap'd matrix, centroids, greedy top-k.

use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

pub const MAGIC: &[u8; 4] = b"LREC";
pub const VERSION: u32 = 1;
pub const HEADER_SIZE: usize = 16;

#[derive(Debug)]
pub enum EngineError {
    Io(String),
    BadMagic([u8; 4]),
    BadVersion(u32),
    SizeMismatch { expected: usize, actual: usize },
    HeaderMismatch { expected_rows: usize, expected_dim: usize, got_rows: usize, got_dim: usize },
    Empty(String),
    OutOfRange { row: usize, n_rows: usize },
}

impl std::fmt::Display for EngineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Io(e) => write!(f, "cannot read artifact: {e}"),
            Self::BadMagic(m) => write!(f, "bad artifact magic {m:?}, expected {MAGIC:?}"),
            Self::BadVersion(v) => write!(f, "unsupported artifact version {v}"),
            Self::SizeMismatch { expected, actual } => {
                write!(f, "artifact size {actual} != expected {expected}")
            }
            Self::HeaderMismatch { expected_rows, expected_dim, got_rows, got_dim } => write!(
                f,
                "artifact header is {got_rows}x{got_dim}, caller expected {expected_rows}x{expected_dim}"
            ),
            Self::Empty(what) => write!(f, "cannot compute {what} of an empty row set"),
            Self::OutOfRange { row, n_rows } => {
                write!(f, "row {row} out of range (n_rows={n_rows})")
            }
        }
    }
}

impl std::error::Error for EngineError {}

/// Read-only view of a loaded artifact. Cheap to clone by reference, not data.
pub struct Engine {
    mmap: Mmap,
    n_rows: usize,
    dim: usize,
    /// sequence position (Hilbert rank) -> row index
    order: Vec<usize>,
}

impl Engine {
    /// Open and validate the artifact against the caller's expected shape.
    ///
    /// `hilbert_rank[row]` is the rank from the sidecar; it defines the 1-D
    /// ordering the sampler walks.
    pub fn open(
        path: &Path,
        n_rows: usize,
        dim: usize,
        hilbert_rank: &[u64],
    ) -> Result<Self, EngineError> {
        let file = File::open(path).map_err(|e| EngineError::Io(e.to_string()))?;
        // SAFETY: the mapping is read-only and the file is opened immutable; the
        // mapping lives as long as `self`. Contents are validated immediately below.
        let mmap = unsafe { Mmap::map(&file) }.map_err(|e| EngineError::Io(e.to_string()))?;

        if mmap.len() < HEADER_SIZE {
            return Err(EngineError::SizeMismatch {
                expected: HEADER_SIZE,
                actual: mmap.len(),
            });
        }
        let magic: [u8; 4] = mmap[0..4].try_into().unwrap();
        if &magic != MAGIC {
            return Err(EngineError::BadMagic(magic));
        }
        let version = u32::from_le_bytes(mmap[4..8].try_into().unwrap());
        if version != VERSION {
            return Err(EngineError::BadVersion(version));
        }
        let got_rows = u32::from_le_bytes(mmap[8..12].try_into().unwrap()) as usize;
        let got_dim = u32::from_le_bytes(mmap[12..16].try_into().unwrap()) as usize;

        let expected = HEADER_SIZE + got_rows * got_dim * 4;
        if mmap.len() != expected {
            return Err(EngineError::SizeMismatch {
                expected,
                actual: mmap.len(),
            });
        }
        if (got_rows, got_dim) != (n_rows, dim) {
            return Err(EngineError::HeaderMismatch {
                expected_rows: n_rows,
                expected_dim: dim,
                got_rows,
                got_dim,
            });
        }
        if hilbert_rank.len() != n_rows {
            return Err(EngineError::OutOfRange {
                row: hilbert_rank.len(),
                n_rows,
            });
        }

        let mut order = vec![0usize; n_rows];
        for (row, &rank) in hilbert_rank.iter().enumerate() {
            match order.get_mut(rank as usize) {
                Some(slot) => *slot = row,
                None => {
                    return Err(EngineError::OutOfRange {
                        row: rank as usize,
                        n_rows,
                    })
                }
            }
        }

        Ok(Self {
            mmap,
            n_rows,
            dim,
            order,
        })
    }

    pub fn n_rows(&self) -> usize {
        self.n_rows
    }

    pub fn dim(&self) -> usize {
        self.dim
    }

    pub fn order(&self) -> &[usize] {
        &self.order
    }

    fn data(&self) -> &[f32] {
        // SAFETY: header validated above; byte length is exactly n_rows*dim*4, and
        // the start offset (16) is 4-byte aligned inside a page-aligned mapping.
        unsafe {
            std::slice::from_raw_parts(
                self.mmap.as_ptr().add(HEADER_SIZE) as *const f32,
                self.n_rows * self.dim,
            )
        }
    }

    pub fn row(&self, i: usize) -> &[f32] {
        let start = i * self.dim;
        &self.data()[start..start + self.dim]
    }

    /// L2-normalized mean of `rows`; unweighted (flat) when `weights` is None.
    pub fn centroid(&self, rows: &[usize], weights: Option<&[f64]>) -> Result<Vec<f32>, EngineError> {
        if rows.is_empty() {
            return Err(EngineError::Empty("centroid".into()));
        }
        if let Some(w) = weights {
            if w.len() != rows.len() {
                return Err(EngineError::Empty("centroid (weights length)".into()));
            }
        }
        let mut acc = vec![0.0f64; self.dim];
        for (i, &r) in rows.iter().enumerate() {
            if r >= self.n_rows {
                return Err(EngineError::OutOfRange {
                    row: r,
                    n_rows: self.n_rows,
                });
            }
            let w = weights.map_or(1.0, |ws| ws[i]);
            for (d, &v) in self.row(r).iter().enumerate() {
                acc[d] += w * v as f64;
            }
        }
        if acc.iter().map(|x| x * x).sum::<f64>() == 0.0 {
            return Err(EngineError::Empty("weighted centroid".into()));
        }
        Ok(normalize(&acc))
    }

    /// Synthetic vector for an out-of-vocabulary film: normalized mean of proxies.
    pub fn impute(&self, proxy_rows: &[usize]) -> Result<Vec<f32>, EngineError> {
        self.centroid(proxy_rows, None)
    }

    /// Cosine similarity of `query` against every row (rows are unit norm).
    pub fn scores(&self, query: &[f32]) -> Result<Vec<f32>, EngineError> {
        if query.len() != self.dim {
            return Err(EngineError::HeaderMismatch {
                expected_rows: query.len(),
                expected_dim: self.dim,
                got_rows: query.len(),
                got_dim: self.dim,
            });
        }
        let q = normalize(&query.iter().map(|&v| v as f64).collect::<Vec<_>>());
        let data = self.data();
        let mut out = vec![0.0f32; self.n_rows];
        for (i, slot) in out.iter_mut().enumerate() {
            let row = &data[i * self.dim..(i + 1) * self.dim];
            *slot = row
                .iter()
                .zip(q.iter())
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum::<f64>() as f32;
        }
        Ok(out)
    }
}

pub fn normalize(v: &[f64]) -> Vec<f32> {
    let norm = v.iter().map(|x| x * x).sum::<f64>().sqrt();
    if norm == 0.0 {
        return vec![0.0; v.len()];
    }
    v.iter().map(|x| (x / norm) as f32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_artifact(path: &Path, rows: &[Vec<f32>]) {
        let n = rows.len();
        let dim = rows[0].len();
        let mut f = File::create(path).unwrap();
        f.write_all(MAGIC).unwrap();
        f.write_all(&VERSION.to_le_bytes()).unwrap();
        f.write_all(&(n as u32).to_le_bytes()).unwrap();
        f.write_all(&(dim as u32).to_le_bytes()).unwrap();
        for r in rows {
            for v in r {
                f.write_all(&v.to_le_bytes()).unwrap();
            }
        }
    }

    fn unit(v: Vec<f32>) -> Vec<f32> {
        let n = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        v.into_iter().map(|x| x / n).collect()
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join("reelith-engine-tests");
        std::fs::create_dir_all(&dir).unwrap();
        dir.join(name)
    }

    #[test]
    fn opens_and_reads_rows() {
        let rows = vec![unit(vec![1.0, 0.0, 0.0]), unit(vec![0.0, 1.0, 0.0])];
        let p = tmp("basic.bin");
        write_artifact(&p, &rows);
        let e = Engine::open(&p, 2, 3, &[0, 1]).unwrap();
        assert_eq!(e.n_rows(), 2);
        assert_eq!(e.dim(), 3);
        assert!((e.row(0)[0] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn rejects_bad_magic() {
        let p = tmp("badmagic.bin");
        let mut rows = [vec![1.0f32, 0.0, 0.0]];
        rows[0][0] = 1.0;
        let mut f = File::create(&p).unwrap();
        f.write_all(b"XXXX").unwrap();
        f.write_all(&VERSION.to_le_bytes()).unwrap();
        f.write_all(&1u32.to_le_bytes()).unwrap();
        f.write_all(&3u32.to_le_bytes()).unwrap();
        for v in &rows[0] {
            f.write_all(&v.to_le_bytes()).unwrap();
        }
        assert!(matches!(
            Engine::open(&p, 1, 3, &[0]),
            Err(EngineError::BadMagic(_))
        ));
    }

    #[test]
    fn rejects_header_mismatch() {
        let rows = vec![unit(vec![1.0, 0.0])];
        let p = tmp("mismatch.bin");
        write_artifact(&p, &rows);
        assert!(matches!(
            Engine::open(&p, 5, 2, &[0]),
            Err(EngineError::HeaderMismatch { .. })
        ));
    }

    #[test]
    fn flat_centroid_is_normalized_mean() {
        let rows = vec![unit(vec![1.0, 0.0]), unit(vec![1.0, 1.0])];
        let p = tmp("centroid.bin");
        write_artifact(&p, &rows);
        let e = Engine::open(&p, 2, 2, &[0, 1]).unwrap();
        let c = e.centroid(&[0, 1], None).unwrap();
        let norm = (c[0] * c[0] + c[1] * c[1]).sqrt();
        assert!((norm - 1.0).abs() < 1e-5);
        assert!(c[0] > c[1], "mean leans toward the first axis");
    }

    #[test]
    fn weighted_centroid_favors_heavier_row() {
        let rows = vec![unit(vec![1.0, 0.0]), unit(vec![0.0, 1.0])];
        let p = tmp("wcentroid.bin");
        write_artifact(&p, &rows);
        let e = Engine::open(&p, 2, 2, &[0, 1]).unwrap();
        let c = e.centroid(&[0, 1], Some(&[3.0, 1.0])).unwrap();
        assert!(c[0] > c[1]);
    }

    #[test]
    fn signed_weights_summing_to_zero_still_point_away_from_negative() {
        let rows = vec![unit(vec![1.0, 0.0]), unit(vec![0.0, 1.0])];
        let p = tmp("signed_centroid.bin");
        write_artifact(&p, &rows);
        let e = Engine::open(&p, 2, 2, &[0, 1]).unwrap();
        let c = e.centroid(&[0, 1], Some(&[2.0, -2.0])).unwrap();
        assert!(c[0] > 0.7 && c[1] < -0.7);
    }

    #[test]
    fn empty_rows_error() {
        let rows = vec![unit(vec![1.0, 0.0])];
        let p = tmp("empty.bin");
        write_artifact(&p, &rows);
        let e = Engine::open(&p, 1, 2, &[0]).unwrap();
        assert!(matches!(
            e.centroid(&[], None),
            Err(EngineError::Empty(_))
        ));
        assert!(matches!(e.impute(&[]), Err(EngineError::Empty(_))));
    }

    #[test]
    fn out_of_range_row_errors() {
        let rows = vec![unit(vec![1.0, 0.0])];
        let p = tmp("oob.bin");
        write_artifact(&p, &rows);
        let e = Engine::open(&p, 1, 2, &[0]).unwrap();
        assert!(matches!(
            e.centroid(&[99], None),
            Err(EngineError::OutOfRange { .. })
        ));
    }

    #[test]
    fn impute_equals_normalized_mean_of_proxies() {
        let rows = vec![
            unit(vec![1.0, 0.0]),
            unit(vec![0.0, 1.0]),
            unit(vec![1.0, 1.0]),
        ];
        let p = tmp("impute.bin");
        write_artifact(&p, &rows);
        let e = Engine::open(&p, 3, 2, &[0, 1, 2]).unwrap();
        let got = e.impute(&[0, 1]).unwrap();
        let expect = e.centroid(&[0, 1], None).unwrap();
        assert_eq!(got, expect);
    }

    #[test]
    fn scores_prefer_aligned_rows() {
        let rows = vec![unit(vec![1.0, 0.0]), unit(vec![0.0, 1.0])];
        let p = tmp("scores.bin");
        write_artifact(&p, &rows);
        let e = Engine::open(&p, 2, 2, &[0, 1]).unwrap();
        let s = e.scores(&[1.0, 0.0]).unwrap();
        assert!(s[0] > 0.99 && s[1].abs() < 0.01);
    }

    #[test]
    fn order_inverts_hilbert_rank() {
        let rows = vec![
            unit(vec![1.0, 0.0]),
            unit(vec![0.0, 1.0]),
            unit(vec![1.0, 1.0]),
        ];
        let p = tmp("order.bin");
        write_artifact(&p, &rows);
        // rank 2 belongs to row 0, rank 0 to row 2, rank 1 to row 1
        let e = Engine::open(&p, 3, 2, &[2, 1, 0]).unwrap();
        assert_eq!(e.order(), &[2, 1, 0]);
    }
}

//! PyO3 surface: the Python-facing `Engine`, `MissingAnchor`, `QueryResult`.

use std::path::PathBuf;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use crate::engine::Engine as CoreEngine;
use crate::sampler;

pyo3::create_exception!(_engine, MissingAnchor, PyRuntimeError);

fn to_py_err(e: crate::engine::EngineError) -> PyErr {
    use crate::engine::EngineError::*;
    match e {
        Empty(_) | OutOfRange { .. } | HeaderMismatch { .. } => PyValueError::new_err(e.to_string()),
        _ => PyRuntimeError::new_err(e.to_string()),
    }
}

/// One recommendation: row index plus its cosine score.
#[pyclass(module = "reelith._engine", get_all)]
#[derive(Clone)]
pub struct QueryResult {
    pub rows: Vec<usize>,
    pub scores: Vec<f32>,
}

#[pymethods]
impl QueryResult {
    fn __repr__(&self) -> String {
        format!("QueryResult(rows={:?})", &self.rows[..self.rows.len().min(5)])
    }
}

#[pyclass(module = "reelith._engine")]
pub struct Engine {
    inner: CoreEngine,
}

#[pymethods]
impl Engine {
    #[new]
    fn new(path: PathBuf, n_rows: usize, dim: usize, hilbert_rank: Vec<u64>) -> PyResult<Self> {
        let inner =
            CoreEngine::open(&path, n_rows, dim, &hilbert_rank).map_err(to_py_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_rows(&self) -> usize {
        self.inner.n_rows()
    }

    #[getter]
    fn dim(&self) -> usize {
        self.inner.dim()
    }

    #[pyo3(signature = (rows, weights=None))]
    fn centroid(&self, rows: Vec<usize>, weights: Option<Vec<f64>>) -> PyResult<Vec<f32>> {
        self.inner
            .centroid(&rows, weights.as_deref())
            .map_err(to_py_err)
    }

    fn impute(&self, proxy_rows: Vec<usize>) -> PyResult<Vec<f32>> {
        self.inner.impute(&proxy_rows).map_err(to_py_err)
    }

    fn scores(&self, query: Vec<f32>) -> PyResult<Vec<f32>> {
        self.inner.scores(&query).map_err(to_py_err)
    }

    #[pyo3(signature = (
        query,
        k,
        exclude_rows=Vec::new(),
        restrict_rows=None,
        m=50,
        temperature=0.07,
        weighting="score",
        mode="sample",
        seed=0,
    ))]
    #[allow(clippy::too_many_arguments)]
    fn query(
        &self,
        py: Python<'_>,
        query: Vec<f32>,
        k: usize,
        exclude_rows: Vec<usize>,
        restrict_rows: Option<Vec<usize>>,
        m: usize,
        temperature: f64,
        weighting: &str,
        mode: &str,
        seed: u64,
    ) -> PyResult<QueryResult> {
        py.allow_threads(|| {
            sampler::query(
                &self.inner,
                &query,
                sampler::QueryParams {
                    k,
                    exclude_rows,
                    restrict_rows,
                    m,
                    temperature,
                    weighting,
                    mode,
                    seed,
                },
            )
        })
        .map_err(to_py_err)
    }
}

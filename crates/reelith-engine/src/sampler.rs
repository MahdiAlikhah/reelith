//! Query modes over the Hilbert-ordered sequence.
//!
//! `greedy`: highest cosine first — the baseline kept for tests and A/B only.
//! `sample`: the default. Take the top-`m` region by score, order it along the
//!   Hilbert curve, then draw `k` distinct rows weighted by `exp(score/τ)` via the
//!   Fenwick order-statistic tree. As τ→0⁺ this collapses to greedy; τ→∞ (or
//!   `weighting="uniform"`) is exploration. Pure uniform sampling over the whole
//!   145k sequence is deliberately *not* offered — it is noise, not a recommendation.

use crate::engine::{Engine, EngineError};
use crate::fenwick::Fenwick;
use crate::python::QueryResult;
use crate::rng::Rng;

pub struct QueryParams<'a> {
    pub k: usize,
    pub exclude_rows: Vec<usize>,
    pub restrict_rows: Option<Vec<usize>>,
    pub m: usize,
    pub temperature: f64,
    pub weighting: &'a str,
    pub mode: &'a str,
    pub seed: u64,
}

pub fn query(engine: &Engine, query: &[f32], p: QueryParams<'_>) -> Result<QueryResult, EngineError> {
    let scores = engine.scores(query)?;
    let n = engine.n_rows();

    let mut allowed = vec![true; n];
    for &r in &p.exclude_rows {
        if r < n {
            allowed[r] = false;
        }
    }
    if let Some(restrict) = &p.restrict_rows {
        let mut keep = vec![false; n];
        for &r in restrict {
            if r < n {
                keep[r] = true;
            }
        }
        for i in 0..n {
            allowed[i] &= keep[i];
        }
    }
    let candidates: Vec<usize> = (0..n).filter(|&i| allowed[i]).collect();
    if candidates.is_empty() {
        return Err(EngineError::Empty("query (no candidate rows)".into()));
    }

    let k = p.k.min(candidates.len());
    if k == 0 {
        return Ok(QueryResult {
            rows: Vec::new(),
            scores: Vec::new(),
        });
    }

    if p.mode == "greedy" {
        return Ok(greedy(&scores, &candidates, k));
    }
    if p.mode != "sample" {
        return Err(EngineError::Empty(format!(
            "unknown mode {:?} (expected 'sample' or 'greedy')",
            p.mode
        )));
    }
    sample(engine, &scores, &candidates, k, &p)
}

/// Top-k by score, stable on ties by row index.
fn greedy(scores: &[f32], candidates: &[usize], k: usize) -> QueryResult {
    let mut ordered = candidates.to_vec();
    ordered.sort_unstable_by(|&a, &b| {
        scores[b]
            .partial_cmp(&scores[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then(a.cmp(&b))
    });
    ordered.truncate(k);
    QueryResult {
        scores: ordered.iter().map(|&r| scores[r]).collect(),
        rows: ordered,
    }
}

fn sample(
    engine: &Engine,
    scores: &[f32],
    candidates: &[usize],
    k: usize,
    p: &QueryParams<'_>,
) -> Result<QueryResult, EngineError> {
    // 1. Candidate region: top-m by score, m floored at k.
    let m = p.m.max(k).min(candidates.len());
    let by_score = {
        let mut ord = candidates.to_vec();
        ord.sort_unstable_by(|&a, &b| {
            scores[b]
                .partial_cmp(&scores[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        ord.truncate(m);
        ord
    };

    // 2. Order the region along the Hilbert curve (sequence position).
    let mut ordered = by_score.clone();
    ordered.sort_unstable_by_key(|&r| engine.order()[r]);

    // 3. Weights over sequence order.
    let weights: Vec<f64> = match p.weighting {
        "uniform" => vec![1.0; ordered.len()],
        "score" => {
            let tau = p.temperature.max(1e-6);
            let max = ordered
                .iter()
                .map(|&r| scores[r] as f64)
                .fold(f64::NEG_INFINITY, f64::max);
            // Shift by max before exp: identical distribution, no overflow.
            ordered
                .iter()
                .map(|&r| ((scores[r] as f64 - max) / tau).exp())
                .collect()
        }
        other => {
            return Err(EngineError::Empty(format!(
                "unknown weighting {other:?} (expected 'score' or 'uniform')"
            )))
        }
    };

    // 4. Weighted draws without replacement.
    let mut fenwick = Fenwick::from_weights(&weights);
    let mut rng = Rng::new(p.seed);
    let mut picks = fenwick.sample_without_replacement(k, &mut rng);

    // 5. Fill shortfalls in score order. At τ→0 the weights of everything below
    //    the maximum underflow to exactly 0, so the draw can only return the top
    //    row; topping up by score is what makes the small-τ limit equal greedy
    //    top-k rather than a truncated list.
    if picks.len() < k {
        let taken: std::collections::HashSet<usize> =
            picks.iter().map(|&i| ordered[i - 1]).collect();
        for &row in &by_score {
            if picks.len() >= k {
                break;
            }
            if !taken.contains(&row) {
                picks.push(
                    ordered
                        .iter()
                        .position(|&r| r == row)
                        .expect("region row present")
                        + 1,
                );
            }
        }
    }

    let rows: Vec<usize> = picks.iter().map(|&i| ordered[i - 1]).collect();
    Ok(QueryResult {
        scores: rows.iter().map(|&r| scores[r]).collect(),
        rows,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn greedy_orders_by_score() {
        let scores = [0.1f32, 0.9, 0.5];
        let r = greedy(&scores, &[0, 1, 2], 2);
        assert_eq!(r.rows, vec![1, 2]);
    }

    #[test]
    fn greedy_respects_the_candidate_subset() {
        let scores = [0.1f32, 0.9, 0.5];
        let r = greedy(&scores, &[0, 2], 5);
        assert_eq!(r.rows, vec![2, 0]);
    }
}

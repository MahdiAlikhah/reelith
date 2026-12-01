//! Fenwick (binary indexed) tree: prefix sums and order-statistic selection.
//!
//! Two users of this structure:
//! - unweighted, for Lehmer-style rank selection over the Hilbert-ordered sequence;
//! - weighted (f64), for score-weighted sampling without replacement (mode="sample").
//!
//! The legacy `unranking.rs` initialised the tree with `tree[i] = 1`, which is
//! wrong for every interior node (for n=4 it produced [1,1,1,1] instead of
//! [1,2,1,4], making `find_kth(3)` walk off the end). `new` here uses the
//! correct lowbit initialisation.

#[derive(Debug, Clone)]
pub struct Fenwick {
    tree: Vec<f64>,
    n: usize,
}

impl Fenwick {
    /// Tree over `n` present unit weights: tree[i] = lowbit(i).
    pub fn new(n: usize) -> Self {
        let mut tree = vec![0.0; n + 1];
        for (i, slot) in tree.iter_mut().enumerate().skip(1) {
            *slot = (i & i.wrapping_neg()) as f64;
        }
        Self { tree, n }
    }

    /// Tree over arbitrary non-negative weights; zeros are "absent".
    pub fn from_weights(weights: &[f64]) -> Self {
        let n = weights.len();
        let mut tree = vec![0.0; n + 1];
        for (i, &w) in weights.iter().enumerate() {
            tree[i + 1] = w;
        }
        for i in 1..=n {
            let parent = i + (i & i.wrapping_neg());
            if parent <= n {
                tree[parent] += tree[i];
            }
        }
        Self { tree, n }
    }

    pub fn len(&self) -> usize {
        self.n
    }

    pub fn is_empty(&self) -> bool {
        self.n == 0
    }

    /// 1-based point update; use a negative delta to remove weight.
    pub fn add(&mut self, i: usize, delta: f64) {
        assert!(i >= 1 && i <= self.n, "index {i} out of range 1..={}", self.n);
        let mut x = i;
        while x <= self.n {
            self.tree[x] += delta;
            x += x & x.wrapping_neg();
        }
    }

    pub fn prefix(&self, i: usize) -> f64 {
        let mut x = i.min(self.n);
        let mut sum = 0.0;
        while x > 0 {
            sum += self.tree[x];
            x -= x & x.wrapping_neg();
        }
        sum
    }

    pub fn total(&self) -> f64 {
        self.prefix(self.n)
    }

    /// Weight currently held at 1-based index `i`.
    pub fn weight(&self, i: usize) -> f64 {
        self.prefix(i) - self.prefix(i.saturating_sub(1))
    }

    /// Smallest index whose prefix sum reaches `target` (1..=n), or None.
    pub fn find_kth(&self, target: f64) -> Option<usize> {
        if target <= 0.0 || target > self.total() {
            return None;
        }
        let mut bit = if self.n == 0 {
            0
        } else {
            1usize << (usize::BITS - 1 - self.n.leading_zeros())
        };
        let mut idx = 0usize;
        let mut rem = target;
        while bit > 0 {
            let next = idx + bit;
            if next <= self.n && self.tree[next] < rem {
                idx = next;
                rem -= self.tree[next];
            }
            bit >>= 1;
        }
        if idx >= self.n {
            None
        } else {
            Some(idx + 1)
        }
    }

    /// Draw `k` distinct indices with weights `w`, removing each as it is taken.
    /// Returns 1-based indices in draw order.
    pub fn sample_without_replacement(&mut self, k: usize, rng: &mut crate::rng::Rng) -> Vec<usize> {
        let mut out = Vec::with_capacity(k.min(self.n));
        for _ in 0..k.min(self.n) {
            let total = self.total();
            if total <= 0.0 {
                break;
            }
            let target = rng.next_f64() * total;
            let Some(idx) = self.find_kth(target.max(f64::MIN_POSITIVE)) else {
                break;
            };
            out.push(idx);
            let w = self.weight(idx);
            self.add(idx, -w);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::Fenwick;
    use crate::rng::Rng;

    fn brute_force_kth(present: &[bool], k: usize) -> Option<usize> {
        let mut seen = 0;
        for (i, &p) in present.iter().enumerate() {
            if p {
                seen += 1;
                if seen == k {
                    return Some(i + 1);
                }
            }
        }
        None
    }

    #[test]
    fn all_ones_init_is_lowbit_not_ones() {
        // The legacy bug: [1,1,1,1] instead of [1,2,1,4].
        let f = Fenwick::new(4);
        assert_eq!(f.prefix(1), 1.0);
        assert_eq!(f.prefix(2), 2.0);
        assert_eq!(f.prefix(3), 3.0);
        assert_eq!(f.total(), 4.0);
        assert_eq!(f.find_kth(3.0), Some(3));
    }

    #[test]
    fn kth_matches_brute_force_after_removals() {
        let n = 64;
        let mut f = Fenwick::new(n);
        let mut present = vec![true; n];
        // Remove a deterministic scatter of entries.
        for i in (1..=n).rev() {
            if i % 3 == 0 {
                f.add(i, -1.0);
                present[i - 1] = false;
            }
        }
        let remaining = present.iter().filter(|&&p| p).count();
        for k in 1..=remaining {
            assert_eq!(f.find_kth(k as f64), brute_force_kth(&present, k), "k={k}");
        }
        assert_eq!(f.find_kth(remaining as f64 + 1.0), None);
    }

    #[test]
    fn randomized_brute_force_comparison() {
        let mut rng = Rng::new(99);
        for trial in 0..20 {
            let n = 1 + (rng.next_u64() % 1000) as usize;
            let mut f = Fenwick::new(n);
            let mut present = vec![true; n];
            for i in 1..=n {
                if rng.next_f64() < 0.4 {
                    f.add(i, -1.0);
                    present[i - 1] = false;
                }
            }
            let remaining = present.iter().filter(|&&p| p).count();
            assert_eq!(f.total(), remaining as f64, "trial {trial}");
            for k in 1..=remaining {
                assert_eq!(f.find_kth(k as f64), brute_force_kth(&present, k));
            }
        }
    }

    #[test]
    fn edge_cases_do_not_panic() {
        let empty = Fenwick::new(0);
        assert_eq!(empty.total(), 0.0);
        assert_eq!(empty.find_kth(1.0), None);

        let single = Fenwick::new(1);
        assert_eq!(single.find_kth(1.0), Some(1));
        assert_eq!(single.find_kth(0.0), None);
        assert_eq!(single.find_kth(2.0), None);

        // Selecting more than is available stops cleanly.
        let mut f = Fenwick::new(3);
        let mut rng = Rng::new(5);
        let picks = f.sample_without_replacement(10, &mut rng);
        assert_eq!(picks.len(), 3);
        assert_eq!(f.total(), 0.0);
    }

    #[test]
    fn weighted_distribution_matches_analytic() {
        let weights = [1.0, 2.0, 3.0, 4.0];
        let total: f64 = weights.iter().sum();
        let draws = 40_000;
        let mut counts = [0usize; 4];
        for seed in 0..draws {
            let mut f = Fenwick::from_weights(&weights);
            let mut rng = Rng::new(seed as u64);
            let picks = f.sample_without_replacement(1, &mut rng);
            counts[picks[0] - 1] += 1;
        }
        for i in 0..4 {
            let observed = counts[i] as f64 / draws as f64;
            let expected = weights[i] / total;
            assert!(
                (observed - expected).abs() < 0.02,
                "i={i} observed={observed} expected={expected}"
            );
        }
    }

    #[test]
    fn sampling_without_replacement_returns_distinct() {
        let mut rng = Rng::new(2026);
        let weights: Vec<f64> = (1..=50).map(|i| i as f64).collect();
        let mut f = Fenwick::from_weights(&weights);
        let picks = f.sample_without_replacement(10, &mut rng);
        assert_eq!(picks.len(), 10);
        let mut sorted = picks.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), 10);
    }

    #[test]
    fn zero_weights_are_never_selected() {
        let weights = [0.0, 0.0, 5.0];
        for seed in 0..100 {
            let mut f = Fenwick::from_weights(&weights);
            let mut rng = Rng::new(seed);
            let picks = f.sample_without_replacement(5, &mut rng);
            assert_eq!(picks, vec![3]);
        }
    }

    #[test]
    fn is_deterministic_under_seed() {
        let weights: Vec<f64> = (1..=32).map(|i| (i as f64).sin().abs() + 0.1).collect();
        let draw = |seed: u64| {
            let mut f = Fenwick::from_weights(&weights);
            let mut rng = Rng::new(seed);
            f.sample_without_replacement(5, &mut rng)
        };
        assert_eq!(draw(1234), draw(1234));
        assert_ne!(draw(1234), draw(9999));
    }
}

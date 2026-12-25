"""Minimal PPO-style single-user policy: user vector, query blend, temperature.

Deliberately swappable — `initialize_from_history / build_query / update` is the
entire surface `mcp-server` depends on, so a V2 Stable-Baselines3 policy can
replace this class without touching callers.

Honest note on the "PPO" label: with one user and one action per step the clipped
surrogate objective degenerates to the bounded additive move implemented here. The
ratio/clip scaffolding is kept as explicit parameters so real batch PPO can slot in.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np

ETA = 0.1
EPS_CLIP = 0.2
ALPHA_DEFAULT = 0.7
TAU_BASE = 0.15
TAU_FLOOR = 0.03
TAU_DECAY_PER_ACCEPT = 10.0
RATING_PIVOT = 3.0
LIKED_ONLY_WEIGHT = 1.0  # equivalent to 4★ on the centered scale
UNRATED_WEIGHT = 1.0
NEGATIVE_WEIGHT = 0.5


class FeedbackType(StrEnum):
    ACCEPT = "accept"
    REJECT_DISLIKE = "reject_dislike"
    REJECT_SEEN_IT = "reject_seen_it"


@dataclass(frozen=True)
class PolicyUpdateInfo:
    feedback_type: str
    update_count: int
    temperature: float
    cosine_to_action: float
    step_norm: float


def _unit(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    return v if norm == 0.0 else v / norm


class Policy:
    """The learned user vector `s_t` plus its exploration temperature."""

    def __init__(self, dim: int, state) -> None:
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        self.dim = dim
        self._state = state
        snap = state.policy_snapshot() if hasattr(state, "policy_snapshot") else None
        if snap is not None:
            stored, temp, updates, accepts = snap
            if stored.shape[0] != dim:
                raise ValueError(f"stored policy has dim {stored.shape[0]}, expected {dim}")
            self._s = _unit(np.asarray(stored, dtype=np.float64))
            self._updates = updates
            # Trajectory counts accepts in server runs; invert temp when updated directly.
            inferred = (
                int(np.ceil(-TAU_DECAY_PER_ACCEPT * np.log(TAU_FLOOR / TAU_BASE)))
                if temp <= TAU_FLOOR
                else max(0, round(-TAU_DECAY_PER_ACCEPT * np.log(min(temp, TAU_BASE) / TAU_BASE)))
            )
            self._accepts = max(accepts, inferred)
        else:
            stored = state.policy_vector()
            if stored is not None:
                if stored.shape[0] != dim:
                    raise ValueError(f"stored policy has dim {stored.shape[0]}, expected {dim}")
                self._s = _unit(np.asarray(stored, dtype=np.float64))
            else:
                self._s = _unit(np.ones(dim, dtype=np.float64))
            self._accepts = 0
            self._updates = 0

    # -- state -----------------------------------------------------------
    @property
    def vector(self) -> np.ndarray:
        return self._s.copy()

    @property
    def update_count(self) -> int:
        return self._updates

    def initialize_from_history(self, rows, engine, weights=None) -> None:
        """S₀ from the watch history; flat centroid when nothing is rated."""
        self._s = compute_history_vector(rows, engine, weights)
        self._persist()

    def build_query(
        self,
        pos_rows,
        neg_rows,
        engine=None,
        alpha: float = ALPHA_DEFAULT,
        pos_vecs=None,
        neg_vecs=None,
    ):
        """Blend anchor positives/negatives with the learned user vector.

        `engine` is optional: pass it to use real film vectors. `pos_vecs`/
        `neg_vecs` carry synthetic (imputed) anchor vectors, which have no row.
        Without an engine and without synthetic vectors, `s_t` is returned.
        """
        pos_rows = list(pos_rows or [])
        neg_rows = list(neg_rows or [])
        pos_vecs = [np.asarray(v, dtype=np.float64) for v in (pos_vecs or [])]
        neg_vecs = [np.asarray(v, dtype=np.float64) for v in (neg_vecs or [])]

        if engine is None and not pos_vecs and not neg_vecs:
            return _unit(self._s).astype(np.float32).tolist()

        pos_parts = list(pos_vecs)
        neg_parts = list(neg_vecs)
        if engine is not None and pos_rows:
            pos_parts.append(np.asarray(engine.centroid(pos_rows, None), dtype=np.float64))
        if engine is not None and neg_rows:
            neg_parts.append(np.asarray(engine.centroid(neg_rows, None), dtype=np.float64))

        if not pos_parts and not neg_parts:
            return _unit(self._s).astype(np.float32).tolist()

        merged = [*pos_parts, *(-NEGATIVE_WEIGHT * v for v in neg_parts)]
        anchor = _unit(np.sum(merged, axis=0))
        blended = alpha * anchor + (1.0 - alpha) * _unit(self._s)
        return _unit(blended).astype(np.float32).tolist()

    def temperature(self) -> float:
        """τ_t = max(0.03, 0.15 · exp(−n_accept/10)); starts hot, decays."""
        return max(TAU_FLOOR, TAU_BASE * np.exp(-self._accepts / TAU_DECAY_PER_ACCEPT))

    def update(self, film_row, film_vec, feedback_type) -> PolicyUpdateInfo:
        """Apply one feedback event. Trajectory row is written before the move."""
        fb = FeedbackType(feedback_type)
        e_a = _unit(np.asarray(film_vec, dtype=np.float64))
        if e_a.shape[0] != self.dim:
            raise ValueError(f"action vector has dim {e_a.shape[0]}, expected {self.dim}")

        before = self._s.copy()
        cosine_before = float(np.dot(e_a, before))

        if fb is FeedbackType.ACCEPT:
            step = _unit(e_a - before)
            # clip the step so no single accept can dominate (bounded move)
            scale = min(ETA, EPS_CLIP)
            self._s = _unit(before + scale * step)
            self._accepts += 1
        elif fb is FeedbackType.REJECT_DISLIKE:
            away = _unit(before - e_a)
            self._s = _unit(before + ETA * away)
        # REJECT_SEEN_IT: no vector change; masking is the caller's job.

        self._updates += 1
        self._persist()
        return PolicyUpdateInfo(
            feedback_type=fb.value,
            update_count=self._updates,
            temperature=self.temperature(),
            cosine_to_action=cosine_before,
            step_norm=float(np.linalg.norm(self._s - before)),
        )

    # -- persistence -----------------------------------------------------
    def _persist(self) -> None:
        self._state.set_policy_vector(self._s, self.temperature(), self._updates)


def _is_flat(weights) -> bool:
    return all(w == UNRATED_WEIGHT for w in weights)


def compute_history_vector(rows, engine, weights=None) -> np.ndarray:
    """Compute a unit-normalized taste vector S₀ from history rows and optional signed weights."""
    rows = list(rows)
    if not rows:
        raise ValueError("cannot initialize from an empty history")
    if weights is None:
        weights = [UNRATED_WEIGHT] * len(rows)
    if len(weights) != len(rows):
        raise ValueError(f"{len(weights)} weights for {len(rows)} rows")
    try:
        computed = (
            engine.centroid(rows, None) if _is_flat(weights) else engine.centroid(rows, weights)
        )
    except ValueError:
        computed = engine.centroid(rows, None)
    return _unit(np.asarray(computed, dtype=np.float64))


def least_misery_score(
    candidate_vecs: np.ndarray,
    profile_vecs: list[np.ndarray],
    anchor_vec: np.ndarray | None = None,
    alpha: float = ALPHA_DEFAULT,
) -> tuple[np.ndarray, np.ndarray]:
    """Score candidates for a group: `0.5 * mean(s_i·v) + 0.5 * min(s_i·v)`, optionally with mood.

    Returns `(combined_scores, per_person_scores)` where `per_person_scores` has shape
    `(n_candidates, n_profiles)`.
    """
    cands = np.asarray(candidate_vecs, dtype=np.float64)
    pmat = np.asarray([_unit(np.asarray(v, dtype=np.float64)) for v in profile_vecs])
    per_person = cands @ pmat.T
    group_taste = 0.5 * per_person.mean(axis=1) + 0.5 * per_person.min(axis=1)
    if anchor_vec is not None:
        anc = _unit(np.asarray(anchor_vec, dtype=np.float64))
        combined = alpha * (cands @ anc) + (1.0 - alpha) * group_taste
    else:
        combined = group_taste
    return combined, per_person


def history_weights(ratings: list[float | None], liked: list[bool]) -> list[float]:
    """Signed S₀ weights: >=3.5★ pulls, <=2★ softly repels, middle/unrated stays neutral.

    Falls back to flat 1.0 weights when nothing carries a non-zero signal
    (purely unrated history or all 2.5–3★ ratings).
    """
    out: list[float] = []
    for rating, is_liked in zip(ratings, liked, strict=True):
        if rating is None:
            out.append(LIKED_ONLY_WEIGHT if is_liked else 0.0)
        elif rating >= 3.5:
            out.append(float(rating) - RATING_PIVOT + (0.5 if is_liked else 0.0))
        elif rating <= 2.0:
            out.append(0.5 * (float(rating) - 2.5))
        else:
            out.append(0.5 if is_liked else 0.0)
    return out if any(w != 0.0 for w in out) else [UNRATED_WEIGHT] * len(out)

# Spec: rl-policy — V1

> Module `rl-policy` · Map: [capability-map.md](capability-map.md) · Shared
> conventions: [../SPEC.md](../SPEC.md) §7.

## Objective

Decision 4a: the minimal PPO-style single-user policy. Owns the user vector `s_t`
(persisted via `local-state.policy_state`), the query blend, the exploration
temperature, and the coordinate updates driven by feedback. numpy only — no torch.

## Interface

```python
class Policy:
    def __init__(self, dim: int, state: StateStore) -> None
    def initialize_from_history(self, rows: list[int], engine: Engine,
                                weights: list[float] | None) -> None   # post-ingest
    def build_query(self, pos_rows: list[int], neg_rows: list[int],
                    alpha: float = 0.7) -> list[float]                   # unit vector
    def temperature(self) -> float
    def update(self, film_row: int, film_vec: list[float],
               feedback_type: FeedbackType) -> PolicyUpdateInfo
```

The class is deliberately swappable: `initialize_from_history / build_query /
update` is the whole surface, so a V2 drop-in (e.g. a Stable-Baselines3 policy, per the
owner's note) replaces the class without touching `mcp-server`.

## Behavior (pinned)

- **S₀ (spec §4):** unrated+unliked history → flat unweighted centroid
  (`engine.centroid(rows, weights=None)`). Mixed history (pinned extension):
  `weight = rating` if rated, `4.0` if liked-only, else `1.0`.
- **Query blend:** `q = normalize(alpha · anchor_vec + (1-alpha) · s_t)`, default
  `alpha=0.7`; anchors_vec = normalized mean of positives minus `0.5 ×` mean of negatives.
- **Updates:** accept (r=+1): `s ← normalize(s + η·clip·(e_a − s))`;
  reject_dislike (r=−1): `s ← normalize(s − η·(e_a − s))`; reject_seen_it: no vector
  change — mask fix (`add_to_history`) + trajectory row only.
  `η=0.1`, `ε_clip=0.2`. Honest note: with one user and one action per step, the
  clipped-surrogate objective degenerates to this bounded additive move; the
  ratio/clip scaffolding is kept in code so batch PPO/SB3 can slot in later.
- **Exploration (spec §4):** `τ_t = max(0.03, 0.15 · exp(−n_accept / 10))` — high
  variance (unrated history) starts hot and decays as feedback accrues. τ is the
  `temperature` handed to `engine.query`.
- Every update appends a trajectory row first (spec §6), then moves `s_t` and
  persists it.

## Testing

`tests/rl/`: hand-vector unit tests (accept raises cosine(e_a, s) with ‖s‖=1;
bounded step ≤ η·(1+ε); reject moves away; temperature decays); integration:
ingest → query (greedy mode, deterministic) → accept top → re-query → the accepted
film's neighborhood measurably rises.

## Success criteria (maps to ../SPEC.md §7.8 #4)

- Unrated history initializes at the flat centroid; accept shifts subsequent
  rankings; temperature decays monotonically with accepts.

## Boundaries (delta)

- No new math dependencies; numpy only.

## Out of scope (deferred)

- Stable-Baselines3/torch policy, GAE, value nets, multi-epoch batches,
  offline training runs.

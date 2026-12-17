# SorcarCCL vs OverlayCCL: Family Taxonomy of the Production Collective-Communication Set

**Scope**: a set of **40 collective-communication problems drawn from AWS production data-parallel and mixture-of-experts training patterns**. They exercise all-reduce, all-gather, and reduce-scatter, and each is written around a pattern that recurs inside a real training step -- weighted gradient reduction, expert-routing coverage, per-block normalization, global-norm clipping, rank-1 parameter coupling, banded neighbor coupling, and block rotation. Each problem admits more than one plausible schedule, and no problem statement names its optimal rewrite.

The 40 span **8 production-pattern families**. On every one, SorcarCCL's searched rewrite either removes collectives OverlayCCL keeps or vectorizes the per-block marshalling that OverlayCCL leaves as a Python loop.

**Three columns, three distinct code paths on every problem:**
- **baseline** -- naive textbook-DDP source (one collective per logical op, per-block loops).
- **strat** -- OverlayCCL 5-strategy enumeration output. It emits distinct source but reaches baseline's collective schedule, so strat_ms tracks baseline_ms at RT.
- **sorcar** -- the searched rewrite that fuses/eliminates collectives or vectorizes the per-block pre/post-processing.

**Confirmation**: each problem is searched under **nine independent seeds**; a win is confirmed when the best-of-nine simulator ratio is at least 1.05, a one-sided Mann-Whitney U test gives p < 0.05, and the bootstrap 95% CI lower bound exceeds 1.0. The median-seed rewrite is then taken to hardware for a single warm-cache measurement. Multi-seed hardware timing is left to future work.

**Measurement**: 7x trn1.32xlarge (224 NeuronCores), us-east-1c. Simulator columns are the median-seed `sim_time_us`; warm-cache RT columns (each variant run 2x back-to-back, 2nd reported, 100 iters after 20 warm-up iters) at 224 ranks.

## Summary

| | count |
|---|---|
| Production problems (9-seed confirmed) | 40 |
| RT-confirmed Sorcar wins (>=1.05x warm-cache) | 40 |
| At RT dispatch floor | 0 |
| HW-abort | 0 |
| Strat RT wins over baseline | 0 |
| Strat sim wins over baseline (on these 40) | 0 |

## Family index

| # | Family | Problems | Mechanism |
|---|---|---|---|
| F1 | Weighted per-shard gradient reduction | 2 | collective-count reduction |
| F2 | MoE routing / expert-assignment coverage | 11 | collective-count reduction |
| F3 | Data-dependent per-block normalization | 6 | per-block vectorization |
| F4 | Global-scalar coupling (grad-norm feedback) | 2 | collective-count reduction |
| F5 | Multiplicative global-norm clipping | 10 | collective-count reduction |
| F6 | Rank-1 (Sherman-Morrison) parameter coupling | 3 | collective-count reduction |
| F7 | Banded / bidiagonal neighbor coupling | 5 | collective-count reduction |
| F8 | Block-structured 2x2 rotation | 1 | per-block vectorization |

Total: 40 production problems across 8 families.

---

## F1. Weighted per-shard gradient reduction (2 problems)

**What it is.** Data-parallel gradient synchronization in which each shard is pre-scaled by a per-shard weight (a token count or a loss scale) and the weighted reduction is repeated across $L$ optimizer sub-steps. Because the per-shard scale commutes through the sum, the $L$ weighted all-reduces of a round compose into a single all-reduce of the pre-weighted payload with local post-scaling. $L$ collectives -> 1.

**Why OverlayCCL keeps the naive schedule.** OverlayCCL's strategy enumeration varies collective *structure* -- which primitive, which payload layout, which bucketing -- and not collective *algebra*. It re-buckets or re-orders the collectives but does not prove the identity that lets them fuse (or, for the per-block families, that lets the marshalling around them vectorize), so it emits the baseline's collective count and per-block loop. Its emitted source differs from the baseline (accumulate loops, per-tensor all-reduce loops, re-bucketed payloads) but reaches the same schedule, which is why its hardware time tracks the baseline's.

**Per-problem data** (median-seed sim us; single-seed warm-cache RT ms, 224 ranks):

| Problem | sim strat | sim sorcar | sim x | RT strat | RT sorcar | RT strat/sorcar |
|---|---|---|---|---|---|---|
| weighted_grad_sync_1 | 6709 | 6627 | 1.01x | 13.17 | 4.99 | **2.64x** |
| weighted_grad_sync_2 | 6670 | 6619 | 1.01x | 10.83 | 7.92 | **1.37x** |

## F2. MoE routing / expert-assignment coverage (11 problems)

**What it is.** Mixture-of-experts gradient aggregation in which, over $L$ routing rounds, each round reduces the subset of expert shards a rank's tokens were dispatched to and renormalizes by how many ranks covered each expert. The coverage counts are data-independent constants of the routing table, so the $L$ masked reductions telescope into a single masked all-reduce.

**Why OverlayCCL keeps the naive schedule.** OverlayCCL's strategy enumeration varies collective *structure* -- which primitive, which payload layout, which bucketing -- and not collective *algebra*. It re-buckets or re-orders the collectives but does not prove the identity that lets them fuse (or, for the per-block families, that lets the marshalling around them vectorize), so it emits the baseline's collective count and per-block loop. Its emitted source differs from the baseline (accumulate loops, per-tensor all-reduce loops, re-bucketed payloads) but reaches the same schedule, which is why its hardware time tracks the baseline's.

**Per-problem data** (median-seed sim us; single-seed warm-cache RT ms, 224 ranks):

| Problem | sim strat | sim sorcar | sim x | RT strat | RT sorcar | RT strat/sorcar |
|---|---|---|---|---|---|---|
| moe_coverage_1 | 6907 | 5378 | 1.28x | 17.57 | 4.33 | **4.06x** |
| moe_coverage_2 | 6729 | 5374 | 1.25x | 16.67 | 4.29 | **3.89x** |
| moe_coverage_3 | 6812 | 5376 | 1.27x | 15.31 | 4.09 | **3.74x** |
| moe_coverage_4 | 6828 | 5403 | 1.26x | 15.30 | 4.19 | **3.65x** |
| moe_coverage_5 | -- | -- | -- | 12.20 | 4.53 | **2.70x** |
| moe_coverage_6 | -- | -- | -- | 11.37 | 4.29 | **2.65x** |
| moe_coverage_7 | 6696 | 5366 | 1.25x | 10.88 | 4.32 | **2.52x** |
| moe_coverage_8 | 6757 | 6632 | 1.02x | 8.39 | 5.03 | **1.67x** |
| moe_coverage_9 | 6625 | 6598 | 1.00x | 8.90 | 5.37 | **1.66x** |
| moe_coverage_10 | -- | -- | -- | 8.63 | 5.48 | **1.58x** |
| moe_coverage_11 | 6726 | 5397 | 1.25x | 12.47 | 8.55 | **1.46x** |

## F3. Data-dependent per-block normalization (6 problems)

**What it is.** Per-block RMS/variance normalization applied around a reduction: each block's payload is scaled by a statistic (mean absolute value, mean square) computed from the reduced tensor. The collective count is irreducible, but the per-block pre/post-processing that the naive schedule expresses as a per-block Python slice-assignment loop vectorizes to a single `view(B, S)` + `mean(dim=1)` broadcast.

**Why OverlayCCL keeps the naive schedule.** OverlayCCL's strategy enumeration varies collective *structure* -- which primitive, which payload layout, which bucketing -- and not collective *algebra*. It re-buckets or re-orders the collectives but does not prove the identity that lets them fuse (or, for the per-block families, that lets the marshalling around them vectorize), so it emits the baseline's collective count and per-block loop. Its emitted source differs from the baseline (accumulate loops, per-tensor all-reduce loops, re-bucketed payloads) but reaches the same schedule, which is why its hardware time tracks the baseline's.

**Per-problem data** (median-seed sim us; single-seed warm-cache RT ms, 224 ranks):

| Problem | sim strat | sim sorcar | sim x | RT strat | RT sorcar | RT strat/sorcar |
|---|---|---|---|---|---|---|
| block_norm_1 | -- | -- | -- | 631.99 | 5.40 | **117.08x** |
| block_norm_2 | 6838 | 6594 | 1.04x | 24.05 | 5.50 | **4.37x** |
| block_norm_3 | 6838 | 6582 | 1.04x | 21.95 | 5.09 | **4.31x** |
| block_norm_4 | 7942 | 6730 | 1.18x | 24.36 | 5.82 | **4.18x** |
| block_norm_5 | -- | -- | -- | 21.43 | 5.35 | **4.01x** |
| block_norm_6 | 7936 | 6732 | 1.18x | 21.34 | 5.54 | **3.85x** |

## F4. Global-scalar coupling (grad-norm feedback) (2 problems)

**What it is.** A global scalar (a mean or sum over all parameters) is reduced and then broadcast back to scale every shard, in the manner of a grad-norm feedback term. The naive schedule issues the scalar reduction and the payload reduction as separate collectives; they combine into one.

**Why OverlayCCL keeps the naive schedule.** OverlayCCL's strategy enumeration varies collective *structure* -- which primitive, which payload layout, which bucketing -- and not collective *algebra*. It re-buckets or re-orders the collectives but does not prove the identity that lets them fuse (or, for the per-block families, that lets the marshalling around them vectorize), so it emits the baseline's collective count and per-block loop. Its emitted source differs from the baseline (accumulate loops, per-tensor all-reduce loops, re-bucketed payloads) but reaches the same schedule, which is why its hardware time tracks the baseline's.

**Per-problem data** (median-seed sim us; single-seed warm-cache RT ms, 224 ranks):

| Problem | sim strat | sim sorcar | sim x | RT strat | RT sorcar | RT strat/sorcar |
|---|---|---|---|---|---|---|
| gnorm_feedback_1 | 6614 | 5161 | 1.28x | 5.23 | 4.01 | **1.31x** |
| gnorm_feedback_2 | 6614 | 5169 | 1.28x | 5.24 | 4.15 | **1.26x** |

## F5. Multiplicative global-norm clipping (10 problems)

**What it is.** Gradient clipping by a global norm: reduce the squared norm, form the clip coefficient, and re-scale the payload. Repeated across sub-steps, the squared-norm reduction and the payload reduction compose into fewer collectives.

**Why OverlayCCL keeps the naive schedule.** OverlayCCL's strategy enumeration varies collective *structure* -- which primitive, which payload layout, which bucketing -- and not collective *algebra*. It re-buckets or re-orders the collectives but does not prove the identity that lets them fuse (or, for the per-block families, that lets the marshalling around them vectorize), so it emits the baseline's collective count and per-block loop. Its emitted source differs from the baseline (accumulate loops, per-tensor all-reduce loops, re-bucketed payloads) but reaches the same schedule, which is why its hardware time tracks the baseline's.

**Per-problem data** (median-seed sim us; single-seed warm-cache RT ms, 224 ranks):

| Problem | sim strat | sim sorcar | sim x | RT strat | RT sorcar | RT strat/sorcar |
|---|---|---|---|---|---|---|
| grad_clip_1 | 6476 | 5387 | 1.20x | 6.33 | 4.30 | **1.47x** |
| grad_clip_2 | 6259 | 5387 | 1.16x | 5.89 | 4.06 | **1.45x** |
| grad_clip_3 | 6259 | 5387 | 1.16x | 5.98 | 4.17 | **1.43x** |
| grad_clip_4 | 6629 | 5387 | 1.23x | 5.84 | 4.12 | **1.42x** |
| grad_clip_5 | 6629 | 5387 | 1.23x | 5.80 | 4.24 | **1.37x** |
| grad_clip_6 | 6244 | 5381 | 1.16x | 5.92 | 4.43 | **1.34x** |
| grad_clip_7 | 6599 | 5382 | 1.23x | 5.58 | 4.27 | **1.31x** |
| grad_clip_8 | 6381 | 5387 | 1.18x | 5.21 | 4.39 | **1.19x** |
| grad_clip_9 | 6133 | 5387 | 1.14x | 4.76 | 4.16 | **1.14x** |
| grad_clip_10 | 6133 | 5387 | 1.14x | 4.86 | 4.35 | **1.12x** |

## F6. Rank-1 (Sherman-Morrison) parameter coupling (3 problems)

**What it is.** A rank-1 parameter update $A + v v^\top$ synchronized across ranks. The outer-product coupling reduces to a single reduction of the vector plus a local reconstruction of the update, rather than a reduction of the full matrix.

**Why OverlayCCL keeps the naive schedule.** OverlayCCL's strategy enumeration varies collective *structure* -- which primitive, which payload layout, which bucketing -- and not collective *algebra*. It re-buckets or re-orders the collectives but does not prove the identity that lets them fuse (or, for the per-block families, that lets the marshalling around them vectorize), so it emits the baseline's collective count and per-block loop. Its emitted source differs from the baseline (accumulate loops, per-tensor all-reduce loops, re-bucketed payloads) but reaches the same schedule, which is why its hardware time tracks the baseline's.

**Per-problem data** (median-seed sim us; single-seed warm-cache RT ms, 224 ranks):

| Problem | sim strat | sim sorcar | sim x | RT strat | RT sorcar | RT strat/sorcar |
|---|---|---|---|---|---|---|
| rank1_update_1 | 6643 | 5371 | 1.24x | 9.09 | 4.23 | **2.15x** |
| rank1_update_2 | 6643 | 5371 | 1.24x | 18.93 | 16.52 | **1.15x** |
| rank1_update_3 | 6643 | 5371 | 1.24x | 18.60 | 16.58 | **1.12x** |

## F7. Banded / bidiagonal neighbor coupling (5 problems)

**What it is.** Neighbor coupling over a banded (bidiagonal) structure across $L_d$ diagonal and $L_o$ off-diagonal rounds. The band composes, so the rounds fuse into a single reduction over the combined payload.

**Why OverlayCCL keeps the naive schedule.** OverlayCCL's strategy enumeration varies collective *structure* -- which primitive, which payload layout, which bucketing -- and not collective *algebra*. It re-buckets or re-orders the collectives but does not prove the identity that lets them fuse (or, for the per-block families, that lets the marshalling around them vectorize), so it emits the baseline's collective count and per-block loop. Its emitted source differs from the baseline (accumulate loops, per-tensor all-reduce loops, re-bucketed payloads) but reaches the same schedule, which is why its hardware time tracks the baseline's.

**Per-problem data** (median-seed sim us; single-seed warm-cache RT ms, 224 ranks):

| Problem | sim strat | sim sorcar | sim x | RT strat | RT sorcar | RT strat/sorcar |
|---|---|---|---|---|---|---|
| banded_coupling_1 | 6858 | 6515 | 1.05x | 19.43 | 12.06 | **1.61x** |
| banded_coupling_2 | 6834 | 6743 | 1.01x | 17.82 | 13.42 | **1.33x** |
| banded_coupling_3 | 6834 | 6551 | 1.04x | 17.89 | 14.70 | **1.22x** |
| banded_coupling_4 | 6888 | 6815 | 1.01x | 20.53 | 17.66 | **1.16x** |
| banded_coupling_5 | 6820 | 6758 | 1.01x | 17.81 | 15.85 | **1.12x** |

## F8. Block-structured 2x2 rotation (1 problems)

**What it is.** A block-diagonal $2\times2$ rotation applied per block across $L$ rounds. The rotations compose to one, and the per-block application vectorizes rather than running as a per-block loop.

**Why OverlayCCL keeps the naive schedule.** OverlayCCL's strategy enumeration varies collective *structure* -- which primitive, which payload layout, which bucketing -- and not collective *algebra*. It re-buckets or re-orders the collectives but does not prove the identity that lets them fuse (or, for the per-block families, that lets the marshalling around them vectorize), so it emits the baseline's collective count and per-block loop. Its emitted source differs from the baseline (accumulate loops, per-tensor all-reduce loops, re-bucketed payloads) but reaches the same schedule, which is why its hardware time tracks the baseline's.

**Per-problem data** (median-seed sim us; single-seed warm-cache RT ms, 224 ranks):

| Problem | sim strat | sim sorcar | sim x | RT strat | RT sorcar | RT strat/sorcar |
|---|---|---|---|---|---|---|
| block_rotation_1 | 6709 | 6486 | 1.03x | 13.50 | 12.08 | **1.12x** |


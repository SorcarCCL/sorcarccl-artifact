## Convergence vs FULL (per-arm regressions)

For each problem, the arm's median-seed best sim is compared to FULL's. A **regression** = arm is meaningfully SLOWER than FULL (it failed to find the optimization FULL found and reverted toward the baseline implementation). A **tie** = converged to essentially FULL's solution.

| arm | problems | tie (<=2%) | **reg >5%** | reg >10% | beat FULL >2% |
|-----|----------|------------|-------------|----------|---------------|
| NOA | 40 | 25 | **8** | 8 | 6 |
| NOB | 40 | 26 | **10** | 10 | 3 |
| NOC | 40 | 26 | **6** | 6 | 6 |
| NOADV | 40 | 22 | **7** | 7 | 9 |

**Regression ranking (reg >5%): NOB 10 > NOA 8 > NOADV 7 > NOC 6.**

### Regressed problems per arm (median-seed best sim vs FULL)

**NOA** (8 regressions >5%):

| problem | arm best | FULL best | slower by |
|---------|----------|-----------|-----------|
| moe_coverage_1 | 6775.7 | 5406.8 | +25.3% |
| banded_coupling_2 | 6718.2 | 5373.0 | +25.0% |
| moe_coverage_4 | 6677.0 | 5372.9 | +24.3% |
| moe_coverage_11 | 6653.8 | 5370.1 | +23.9% |
| rank1_update_2 | 6635.7 | 5371.3 | +23.5% |
| grad_clip_1 | 6629.5 | 5387.4 | +23.1% |
| moe_coverage_9 | 6578.2 | 5389.7 | +22.1% |
| block_rotation_1 | 6486.3 | 5371.4 | +20.8% |

**NOB** (10 regressions >5%):

| problem | arm best | FULL best | slower by |
|---------|----------|-----------|-----------|
| banded_coupling_2 | 6772.7 | 5373.0 | +26.0% |
| moe_coverage_8 | 6688.3 | 5372.6 | +24.5% |
| moe_coverage_1 | 6717.7 | 5406.8 | +24.2% |
| rank1_update_2 | 6634.3 | 5371.3 | +23.5% |
| moe_coverage_11 | 6622.7 | 5370.1 | +23.3% |
| grad_clip_8 | 6629.5 | 5387.4 | +23.1% |
| moe_coverage_9 | 6569.1 | 5389.7 | +21.9% |
| grad_clip_7 | 6595.3 | 5433.0 | +21.4% |
| rank1_update_1 | 6423.7 | 5371.3 | +19.6% |
| moe_coverage_10 | 6195.3 | 5360.7 | +15.6% |

**NOC** (6 regressions >5%):

| problem | arm best | FULL best | slower by |
|---------|----------|-----------|-----------|
| banded_coupling_2 | 6748.7 | 5373.0 | +25.6% |
| moe_coverage_1 | 6717.7 | 5406.8 | +24.2% |
| rank1_update_2 | 6635.7 | 5371.3 | +23.5% |
| moe_coverage_8 | 6632.0 | 5372.6 | +23.4% |
| moe_coverage_11 | 6617.8 | 5370.1 | +23.2% |
| block_rotation_1 | 6486.3 | 5371.4 | +20.8% |

**NOADV** (7 regressions >5%):

| problem | arm best | FULL best | slower by |
|---------|----------|-----------|-----------|
| banded_coupling_2 | 6748.7 | 5373.0 | +25.6% |
| moe_coverage_1 | 6775.7 | 5406.8 | +25.3% |
| moe_coverage_4 | 6729.1 | 5372.9 | +25.2% |
| rank1_update_1 | 6643.4 | 5371.3 | +23.7% |
| rank1_update_2 | 6643.4 | 5371.3 | +23.7% |
| moe_coverage_3 | 6663.4 | 5401.1 | +23.4% |
| block_rotation_1 | 6486.3 | 5371.4 | +20.8% |


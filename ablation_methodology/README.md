# SorcarCCL methodology ablation (5-arm, sim search)

This directory contains the 5-arm methodology ablation for SorcarCCL: it measures how
much each stage of the Sorcar research loop contributes to code-generation quality,
by disabling one stage at a time and re-running the search on the paper's 40-problem set.

> **Provenance of the committed results.** `results.jsonl`, `arm_summary.md`,
> `regression_table.md` and `code/` come from the original campaign, which ran the loop
> inside the KISS Sorcar agent (Claude Sonnet 4.5 on Amazon Bedrock) and removed a stage by
> swapping that agent's system prompt (`system_variants/`, kept as a record). The
> repository now ships a standalone loop (`sorcar_agent/`) in which each arm switches a
> stage off in code (`harness/run_sorcar_search.py --disable <stage>`), and
> `scripts/launch.sh` runs the arms with it. Claude Sonnet 4.5 was retired on 2026-11-30, so
> a rerun uses a newer model (default `claude-sonnet-4-6`) and is not expected to
> reproduce the committed numbers exactly.

- **Search**: sim-only (Neuron cost-model simulator, CPU; no Trainium HW, no HW gate).
- **Model**: identical across all arms (original campaign: Claude Sonnet 4.5 on Amazon Bedrock).
- **Scale in the prompt**: `world_size=224`, `num_nodes=7` (TP=32 × DP=7).
- **Seeds**: 3 per (arm, problem). A "seed" is a repeated run relying on model
  nondeterminism; the median-by-sim seed is used for all reported per-problem numbers.
- **Grid**: 5 arms × 40 problems × 3 seeds = **600 runs** (all completed, 0 errors).

## The 5 arms

`FULL` is the complete methodology; each ablated arm removes one stage.

| arm     | stage removed                   | standalone loop (`--disable`) | original prompt change |
|---------|---------------------------------|-------------------------------|----------------------|
| `FULL`  | — (complete methodology)        | (none)                        | `SYSTEM_FULL.md` |
| `NOA`   | research / ideation stage       | `ideation`: implement directly, no idea batch or pairwise judging | `SYSTEM_NOA.md` (`A_research_ideation.diff`) |
| `NOB`   | select / iterate stage          | `iterate`: one round, no ledger feedback | `SYSTEM_NOB.md` (`B_select_iterate.diff`) |
| `NOC`   | convergence-check stage         | `convergence`: no plateau stop, run to the round or dollar cap | `SYSTEM_NOC.md` (`C_convergence.diff`) |
| `NOADV` | adversarial-review stage        | `adversarial`: no adversarial tests or repairs | `SYSTEM_NOADV.md` (`noadv_adversarial.diff`) |

## Headline result

Roughly 55–65% of problems **converge to FULL's solution regardless of arm** — on those,
every arm emits the identical optimal program (the easy problems Sonnet one-shots).
The methodology's value is a **tail of hard problems** where an ablated arm fails to find
the optimization and reverts toward the baseline implementation (a *regression*).

**Primary classification — symmetric ±20% band vs FULL (median seed; `scripts/classify_band.py`).**
Wins and losses are counted on equal footing: `tie` = arm within ±20% of FULL, `WIN` = arm
>20% faster, `LOSE` = arm >20% slower. The signal is `net = LOSE − WIN`.

| arm | tie (±20%) | WIN (>20% faster) | LOSE (>20% slower) | **net (LOSE − WIN)** |
|-----|-----------|-------------------|--------------------|----------------------|
| NOB | 31 | 1 | 8 | **+7** (clearly worse) |
| NOA | 31 | 1 | 8 | **+7** (clearly worse) |
| NOADV | 32 | 1 | 7 | **+6** (worse) |
| NOC | 33 | 1 | 6 | **+5** (worse) |

**Net-of-noise ranking: NOB (+7) = NOA (+7) > NOADV (+6) > NOC (+5)** — every arm is
net-negative (loses more than it wins) and monotone. NOB and NOA are tied as the two most
load-bearing stages; NOADV and NOC follow.

See `regression_table.md` for the full per-problem lists and `arm_summary.md` for
arm-level geomean speedup and search cost.

### Why symmetric, and why the WINs are noise (`scripts/beat_full.py`)

The `WIN` cells are **not** evidence that removing a stage helps; they are the mirror image
of the losses. On this catalog, whichever arm's 3 seeds happen to find a collective-collapse
"wins" that cell and whichever misses it "loses". Verified two ways:

- **13 of the 24 ablated-beats-FULL cases (at the loose 2% threshold) are pure median luck** —
  FULL reaches the identical sim on one of its own 3 seeds (`scripts/beat_full.py`).
- The rest reach an optimum **FULL also finds on sibling instances** (e.g. `grad_clip`:
  the 1-all_reduce collapse to ~5181 that NOC found on `grad_clip_10` is exactly what FULL emits on
  `grad_clip_1`). No arm discovered a solution FULL's methodology cannot reach; a couple
  (e.g. `banded_coupling_4`) are the *same* suboptimal algorithm with ~4% loop-unroll/branch jitter.

The symmetric ±20% band is chosen because the two effects live on opposite sides of it: every
structural regression is a ~20–25% collapse toward baseline (well past 20%), while essentially
all the stochastic wins are sub-20% jitter. A 20% cut therefore isolates the real
collapse-to-baseline losses and drops nearly all the noise — the `WIN` column collapses to
exactly **1 per arm** (the symmetric mirror: the one instance where an arm's lucky seed found
a collapse FULL's median missed), so `net ≈ LOSE`. Net result: **NOB and NOA are the clearly
load-bearing stages (+7 each); NOADV and NOC are consistently net-worse (+6, +5).** The absolute
net values are still small relative to 3-seed noise — the 6–9 seed extension (not run here)
would tighten them. (At the tighter ±10% band the ranking spreads out —
NOB +8 > NOA +5 > NOADV +2 > NOC +1 — because more sub-20% jitter is still counted as wins;
re-run with `classify_band.py --band 0.10` to reproduce.)

### Regressions are structural, not noise

The regressions were verified by reading the emitted code (`code/<ARM>/<problem>.py`).
On the tail problems, FULL discovers that an iterated-collective structure collapses
algebraically to **2 all_reduces**, while the ablated arm emits the literal iterated form
with **one collective per iteration (~7 collectives ≈ baseline)**. Examples:

- `banded_coupling_2`: FULL recognizes the 6-iteration back-substitution loop
  cancels → 2 all_reduce (5373 µs); NOB keeps the full 6-iteration solve loop → ~7
  all_reduce (6773 µs ≈ baseline 6834).
- `moe_coverage_11`: FULL collapses the 3-level aggregation → 2 all_reduce (5370 µs);
  NOB keeps a 7-iteration count-scaling loop (6623 µs ≈ baseline 6726).

On tie problems (e.g. `moe_coverage_7`) both arms emit the identical 2-collective program.
The collapse gets harder to find as the routing window grows: among `moe_coverage_7`, `_11`,
`_8`, and `_3` (windows of 2, 3, 4, and 5 blocks), the window-2 problem converges for every arm
while the wider windows regress — difficulty-gated, not random.

### Caveats

- **Search cost is flat** across arms (≤6% on score calls / wall / tokens; see
  `arm_summary.md`). On this sim set the arms separate on *quality tail*, not on cost.
- **3-seed noise**: the "beat FULL >2%" column (3–9 per arm) is a noise artifact — FULL
  drew an unlucky median seed on those problems. More seeds (6–9) would wash these out and
  sharpen the regression counts; the regressing problem *set* is already stable across arms.

## Reproduce

### 1. Environment
- Python 3.12 with `torch` (CPU), `numpy`, `scipy`, `anthropic` (and `boto3` for Bedrock); no
  Trainium is needed, the search is simulator-only.
- Credentials: `ANTHROPIC_API_KEY` for the Anthropic API, or `SORCAR_LLM_BACKEND=bedrock` with
  `SORCAR_BEDROCK_MODEL=<model id>` and AWS credentials for Amazon Bedrock.
- Optional global spending cap across all runs: `SORCAR_SPEND_LEDGER=<file>` and
  `SORCAR_SPEND_CAP_USD=<dollars>` (each run also has `MAX_BUDGET`, default 5 USD).

### 2. Run the search
`scripts/launch.sh` runs the arms one after another and fans out problems × seeds in
parallel via `xargs -P`; each run starts its own scorer subprocess, so runs are independent.
```
SEEDS="0 1 2" PAR=8 bash scripts/launch.sh
```
Output tree: `ablation_run/<ARM>/<problem>/seed_<S>/{best_code.py,summary.json,ledger.jsonl,llm_calls.jsonl,run.log}`.
To extend seeds, re-run with `SEEDS="3 4 5"`.

### 3. Collect + analyze
```
python3 scripts/collect_results.py --run ablation_run --out .      # -> results.jsonl + code/<ARM>/<problem>.py
python3 scripts/analyze.py --results results.jsonl --section arm        > arm_summary.md
python3 scripts/analyze.py --results results.jsonl --section regression > regression_table.md
python3 scripts/classify_band.py --band 0.20                            # the ±20% band table above
ABLATION_RUN=ablation_run python3 scripts/dump_code.py <problem...>     # ARMS="FULL NOB"; median-seed code side by side
```
`collect_results.py` and `dump_code.py` also read the original campaign's layout
(`kiss_summary.json`, `tokens.jsonl`).

## Files

```
ablation_methodology/
  README.md              this file
  results.jsonl          600 rows (arm, problem, seed, baseline/best sim, best_name, calls, wall, tokens)
  arm_summary.md         generated arm-level table (geomean speedup + search cost)
  regression_table.md    generated convergence/regression table + per-problem lists
  code/<ARM>/<problem>.py median-by-sim seed's emitted program (200 files)
  scripts/               launch.sh, collect_results.py, analyze.py, classify_band.py,
                         beat_full.py, dump_code.py
  system_variants/       original campaign: SYSTEM_{FULL,NOA,NOB,NOC,NOADV}.md + *.diff
                         (per-stage prompt deletions; kept as a record)
```

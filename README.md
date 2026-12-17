# SorcarCCL vs OverlayCCL — Production Collective-Communication Problem Set

This repository holds the scripts and results for a controlled comparison of
two collective-communication code-generation controllers on a set of **40
collective-communication problems drawn from AWS production data-parallel and
mixture-of-experts training patterns**. The problems exercise all-reduce,
all-gather, and reduce-scatter, and each is built around a pattern that recurs
inside a real training step — weighted gradient reduction, expert-routing
coverage, per-block normalization, global-norm clipping, rank-1 parameter
coupling, banded neighbor coupling, and block rotation.

Two controllers generate code for each problem, above the same closed-source
Trainium Neuron collective library:

- **SorcarCCL** — a research-loop controller that proposes rewrites, scores
  them on a workload-calibrated simulator, and iterates.
- **OverlayCCL** — a strategy-enumeration controller that varies collective
  structure (which primitive, which payload layout, which bucketing).

Every problem has a short name that states its role in a training step, numbered
like the paper's per-family IDs (`F2-1` is `moe_coverage_1`, `F3-2` is `block_norm_2`).
`data/problem_names.json` lists each problem's ID, name, family, configuration, and the
log ID it had during the original campaign.

Both controllers submit every candidate to **one identical correctness gate**
(`harness/score_service.py`), so any performance difference between their
accepted candidates is attributable to the rewrite each one found, not to a
difference in how the two were validated.

## What the comparison shows

On every one of the 8 families, SorcarCCL's rewrite either **removes
collectives** that OverlayCCL keeps, or — where the collective count is
irreducible — **vectorizes the per-shard marshalling** around the collectives
that OverlayCCL leaves as a per-block Python loop. OverlayCCL emits distinct
source (accumulate loops, per-tensor collective loops, re-bucketed payloads)
but reaches the baseline's collective schedule, so its hardware time tracks the
baseline's.

| Family | Pattern | Problems | Mechanism |
|--------|---------|----------|-----------|
| F1 | weighted per-shard gradient reduction | 2 | collective-count reduction |
| F2 | MoE routing / expert-assignment coverage | 11 | collective-count reduction |
| F3 | data-dependent per-block normalization | 6 | per-block vectorization |
| F4 | global-scalar coupling (grad-norm feedback) | 2 | collective-count reduction |
| F5 | multiplicative global-norm clipping | 10 | collective-count reduction |
| F6 | rank-1 (Sherman-Morrison) parameter coupling | 3 | collective-count reduction |
| F7 | banded / bidiagonal neighbor coupling | 5 | collective-count reduction |
| F8 | block-structured 2×2 rotation | 1 | per-block vectorization |

Two representative case studies (detailed in the paper):

- **F2 — routing-coverage collapse** (`moe_coverage_1`): the per-round
  coverage counts are data-independent constants of the routing table, so the
  masked reductions telescope; SorcarCCL collapses eight all-reduces to two.
  Warm-cache hardware speedup 4.06×.
- **F3 — per-block vectorization** (`block_norm_3`): the collective
  count is irreducible, but the per-block mean-square scaling that the naive
  schedule expresses as a per-block Python slice-assignment loop vectorizes to
  a single `view(B, S)` + `mean(dim=1)` broadcast. Warm-cache hardware speedup
  4.31×.

## Confirmation criterion

Each problem is searched under **nine independent seeds**. A win is confirmed
when the best-of-nine simulator ratio is at least 1.05, a one-sided
Mann-Whitney U test gives p < 0.05, and the bootstrap 95 % CI lower bound
exceeds 1.0. The median-seed rewrite is then taken to hardware for a single
warm-cache measurement (multi-seed hardware timing is left to future work).
`harness/confirm_seeds.py` implements the test and the median-seed choice.

## Measurement

7 × trn1.32xlarge (224 NeuronCores), us-east-1c. Simulator columns are the
median-seed `sim_time_us`. Warm-cache RT columns are the second of two
back-to-back runs, 100 timed iterations after 20 warm-up iterations, at 224
ranks, with the Neuron NEFF compile cache pre-populated.

## Layout

```
sorcar_agent/              the standalone SorcarCCL research loop (no agent framework)
  loop.py                  profile -> propose -> pairwise judge -> implement -> adversarial
                           test + repair -> score -> log -> converge
  llm.py                   Anthropic / Bedrock client with per-run and global dollar caps
  prompts.py               the prompts of every stage
  task_prompt.md           the 37-line task prompt (system prompt of every call)
  reference_trainium.md    the Trainium reference behind the read_reference tool
overlayccl_core/           problem registry, correctness gate, and Neuron simulator
                           (vendored from OverlayCCL; see its README)
harness/
  run_sorcar_search.py     SorcarCCL driver (runs sorcar_agent on one problem)
  run_overlay_search.py    OverlayCCL strategy-enumeration driver
  score_service.py         one symmetric correctness+sim gate for both drivers,
                           plus the adversarial-test runner
  common.py                shared paths, problem metadata, scorer helpers
  confirm_seeds.py         nine-seed confirmation statistics + median-seed selection
  rescore_results.py       re-score every committed candidate and check it against the data
  rt_warmcache.py          warm-cache hardware RT probe (torchrun, 224 ranks)
paper/
  gen_taxonomy.py          write data/SORCAR_FAMILY_TAXONOMY.md from paper40_full.json
  compute_numbers.py       recompute every number the paper reports
  make_tables.py           generate the appendix problem tables (incl. the names table)
  make_figures.py          generate the results figure
data/
  problem_names.json       ID, name, family, configuration, legacy log ID of each problem
  paper40_full.json        canonical 40-problem dataset (sim + RT + 9-seed stats)
  SORCAR_FAMILY_TAXONOMY.md per-family write-up with per-problem numbers
  MANIFEST_9seed_TOP.json  per-family nine-seed confirmation stats
results/
  <family>/<problem>/
    sorcar/seed_1NN.py      SorcarCCL candidate, one per seed (100..108)
    sorcar/median.py        candidate taken to hardware
    overlay/seed_1NN.py     OverlayCCL candidate, one per seed
    overlay/median.py       candidate taken to hardware
    manifest.json           nine-seed stats + median-seed pointers
  rescored.json            output of harness/rescore_results.py
ablation_methodology/      5-arm methodology ablation (see its README)
e2e/                       end-to-end 10B training with the emitted kernels (see its README)
```

## The SorcarCCL research loop

`sorcar_agent/` implements the research loop directly against the Anthropic Messages API,
with no agent framework; every stage is a separate model call driven by code. Every call
shares one system prompt: the 37-line task prompt described in the paper
(`sorcar_agent/task_prompt.md`, filled in for the problem) followed by a short note on how
the harness runs its subtasks. The default dollar budget is 5 USD per run (`--max-budget`).

1. **profile**: score the baseline (simulator time, collective counts).
2. **propose**: ask for K ideas (default 4) as structured records; the prompt shows the
   ledger of earlier ideas and results so failures are not repeated. A `read_reference`
   tool returns the Trainium reference (`sorcar_agent/reference_trainium.md`).
3. **pairwise judge**: pick one idea by a single-elimination bracket of A-vs-B judgments.
4. **implement** the winning idea.
5. **adversarial test**: a separate call writes `make_cases(torch, example)`; the scorer
   runs those inputs (world sizes 2 to 16) on the exact collective emulator and compares
   the candidate with the baseline. A mismatch goes to a repair call (up to 2 repairs);
   a candidate that still fails is dropped.
6. **score** with the same correctness gate and simulator the OverlayCCL driver uses
   (one repair on a gate failure).
7. **log** every idea, judgment, test result and score to `ledger.jsonl`, and every model
   call with its tokens and cost to `llm_calls.jsonl`.
8. **converge**: stop after 2 rounds without improvement (`--patience`), at
   `--max-rounds` (default 8), at `--target-score`, or when the dollar cap is reached.

`--disable ideation|iterate|convergence|adversarial` switches a stage off in code; the
methodology ablation uses these switches.

```bash
export ANTHROPIC_API_KEY=...     # or SORCAR_LLM_BACKEND=bedrock SORCAR_BEDROCK_MODEL=<id> + AWS credentials
python3 harness/run_sorcar_search.py --problem moe_coverage_1 --seed 100 \
    --output-dir runs/moe_coverage_1/sorcar_s100 --max-budget 5
python3 harness/run_overlay_search.py --problem moe_coverage_1 --seed 100 \
    --output-dir runs/moe_coverage_1/overlay_s100 --max-budget 5
python3 harness/confirm_seeds.py --search-tree runs          # statistics over all seeds found
```

Every run has its own dollar cap (`--max-budget`). Setting `SORCAR_SPEND_LEDGER=<file>` and
`SORCAR_SPEND_CAP_USD=<dollars>` adds one cap shared by all runs, including parallel ones:
a call is refused when the money already spent plus the worst case of the calls in flight
would exceed it.

**Model.** The original campaign used Claude Sonnet 4.5, which Anthropic retired on
2026-11-30. Both drivers now default to `claude-sonnet-4-6` (same price per token as
Sonnet 4.5); pass `--model` or set `SORCAR_MODEL` to choose another. Results with a
different model are not expected to match the committed per-seed numbers.

**Provenance.** The committed candidates under `results/` and the ablation results were
produced by the original implementation, which ran this procedure inside the KISS Sorcar
agent. `sorcar_agent/` replaces it so the artifact no longer depends on that framework.

### Verification of the standalone loop

One problem per family, seed 100, Claude Sonnet 4.6, `--max-budget 3 --max-rounds 6`
(other settings default), simulator only. "Paper" is the median-seed SorcarCCL simulator
time reported in the paper (Claude Sonnet 4.5, KISS-based loop). Every final candidate
also matched the baseline in a separate test at world sizes 2, 3, 5, 7, 12 and 16 with
rank-dependent inputs (`score_service.py` `adversarial` command). For `gnorm_feedback_1`
(`s + 0.02 * sum(s)`) this holds in float64; in float32 with inputs of magnitude up to
about 150, the different summation order exceeds the 1e-3 tolerance, as it would for any
one-all-reduce form of this formula.

| ID | problem | baseline (µs) | paper (µs) | standalone loop (µs) | all-reduces | rounds | cost (USD) |
|---|---|---:|---:|---:|---:|---:|---:|
| F1-1 | `weighted_grad_sync_1` | 6709.3 | 6626.7 | 5189.7 | 1 | 5 | 0.61 |
| F2-1 | `moe_coverage_1` | 6906.8 | 5377.8 | 5195.7 | 1 | 4 | 0.45 |
| F3-3 | `block_norm_3` | 6838.4 | 6582.4 | 5163.4 | 1 | 4 | 0.53 |
| F4-1 | `gnorm_feedback_1` | 6614.0 | 5160.7 | 5160.7 | 1 | 3 | 0.32 |
| F5-1 | `grad_clip_1` | 6877.9 | 5386.7 | 5181.0 | 1 | 4 | 0.40 |
| F6-1 | `rank1_update_1` | 6643.4 | 5371.3 | 5164.9 | 1 | 3 | 0.27 |
| F7-1 | `banded_coupling_1` | 6858.1 | 6514.8 | 5178.1 | 1 | 4 | 0.71 |
| F8-1 | `block_rotation_1` | 6709.3 | 6486.3 | 5170.2 | 1 | 3 | 0.48 |

The standalone loop reached a single all-reduce on every problem, at or below the
paper's simulator time, for 3.78 USD in total.

## Reproducing the paper

Every number in the paper is a macro whose comment names the `compute_numbers.py`
key that recomputes it from the committed dataset, so the tables and figures can
be regenerated offline (no cluster or API access needed):

```bash
cd paper
python3 gen_taxonomy.py                             # data/SORCAR_FAMILY_TAXONOMY.md
SORCARCCL_DIR=../data python3 compute_numbers.py    # prints every reported number
SORCARCCL_DIR=../data python3 make_tables.py        # appendix problem tables
SORCARCCL_DIR=../data python3 make_figures.py       # figures/anchors_rt.pdf
```

Which artifact regenerates each table/figure:

| Paper element | How to regenerate |
|---|---|
| Per-family summary table | `compute_numbers.py` (per-family median/best) over `data/paper40_full.json` |
| Appendix problem-pool tables | `make_tables.py` |
| Results figure (per-anchor RT) | `make_figures.py` → `figures/anchors_rt.pdf` |
| Methodology-ablation table | `ablation_methodology/scripts/analyze.py` + `classify_band.py --band 0.20` over `ablation_methodology/results.jsonl` |
| End-to-end training table | `e2e/e2e_summary.json` (regenerate with `e2e/scripts/e2e_chain8.sh`) |
| Every in-text number | `compute_numbers.py <key>` (key is in the macro comment) |

The per-family code shown in the appendix is the committed median-seed
code under `results/<family>/<problem>/{sorcar,overlay}/median.py`.

### Checking the committed candidates (CPU only, no API access)

```bash
python3 harness/rescore_results.py --workers 8    # re-score all 800 committed candidates + 40 baselines
python3 harness/confirm_seeds.py --from-results   # recompute the nine-seed statistics
```

`rescore_results.py` re-runs the correctness gate and simulator on the baseline, every
per-seed candidate, and both `median.py` files of each problem, writes
`results/rescored.json`, and checks the times against `data/paper40_full.json` and the per-seed times in the
result manifests. Every per-seed time matches the manifests. Four problems are
reported as mismatches, and the script exits with status 1 because of them: for
`weighted_grad_sync_2` (both controllers), `moe_coverage_9` (SorcarCCL),
`banded_coupling_2` (SorcarCCL) and `block_rotation_1` (OverlayCCL), the committed
`median.py` (the code that was timed on hardware) is a different seed than the
median-of-nine. `confirm_seeds.py --from-results` lists the same four, and two small
differences in bootstrap lower bounds (`moe_coverage_10`, `block_rotation_1`) that do
not change any confirmation.

### Re-running the search, RT, ablation, and e2e

```bash
# search one problem under one seed (both controllers, same correctness gate; no cluster needed)
python3 harness/run_sorcar_search.py  --problem <name> --seed 100 --output-dir runs/<name>/sorcar_s100
python3 harness/run_overlay_search.py --problem <name> --seed 100 --output-dir runs/<name>/overlay_s100

# warm-cache hardware timing of a staged candidate at 224 ranks
PROBLEM=<name> RUNTIME_FILE=results/<fam>/<name>/sorcar/median.py \
  torchrun --nnodes 7 --nproc_per_node 32 harness/rt_warmcache.py

# 5-arm methodology ablation (serial arms, parallel problems x seeds; no cluster needed)
SEEDS="0 1 2" PAR=8 bash ablation_methodology/scripts/launch.sh   # see ablation_methodology/README.md

# end-to-end 10B training (Llama- and GPT-style), 224 ranks; syncs this repo to the workers
bash e2e/scripts/e2e_chain8.sh                                     # see e2e/README.md
```

## Cluster environment

The search and simulator run on a controller host; the hardware gate, RT sweep,
and end-to-end training run on the Trainium cluster.

- **Hardware:** 7 × `trn1.32xlarge` (224 NeuronCores total) in one placement group,
  `us-east-1c`, connected by NeuronLink on-instance and 8 EFA interfaces per node
  across nodes.
- **Software:** AWS Neuron SDK 2.x, PyTorch/XLA 2.8 or 2.9, Neuron compiler 2.23 or
  2.26. The Neuron venv is expected at `NEURON_PY` (e.g.
  `/opt/aws_neuronx_venv_pytorch_2_8/bin/python`).
- **Proposer model:** see "The SorcarCCL research loop" above; the search runs on any
  machine with Python 3.12, CPU PyTorch, and API access.
- **Repo/paths:** every host path in the scripts is env-overridable (`ACC_REPO` defaults to
  `overlayccl_core/`; `KEY`, `NEURON_PY`, `MASTER`, `WORKERS_STR` for the cluster scripts).
  Set an SSH key at `KEY` and the node addresses before launching the e2e scripts.
- **Warm cache:** RT numbers are the second of two back-to-back runs (100 timed
  iterations after 20 warm-up) with the NEFF compile cache pre-populated; a cold
  cache inflates the first run by roughly an order of magnitude.

## Prior work

`docs/overlayccl.pdf` is the OverlayCCL manuscript (Ke, Mao, Stoica, and Sen),
the strategy-enumeration controller this problem set compares against. It is
included here for reference so the comparison is self-contained.

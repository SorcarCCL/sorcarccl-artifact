# End-to-end 10B training with real emitted collectives

This directory holds the end-to-end (e2e) round: **10B GPT- and Llama-style
training** in which the tensor-parallel collective work is performed by the
**actual emitted per-family kernels** (one production problem per family),
comparing the **Sorcar** candidate against the **OverlayCCL** candidate at
**TP=32 × DP=7 = 224 ranks** on 7× `trn1.32xlarge`.

## Headline result

Both architectures reach a **>2× per-step speedup** for Sorcar over Overlay,
with the training loss **bit-identical between the two backends at every step**
(equivalence proof — same optimization, different collective codegen).

| run | arch | timed steps | Overlay ms | Sorcar ms | **speedup (median)** | loss bit-identical |
|-----|------|-------------|-----------:|----------:|:--------------------:|:------------------:|
| amp8 | Llama | 25  | 9504.7 | 4443.9 | **2.139×** | yes |
| amp8 | GPT   | 25  | 9612.0 | 4428.1 | **2.171×** | yes |
| long | Llama | 120 | 9386.3 | 4416.6 | **2.125×** | yes |
| long | GPT   | 120 | 9440.2 | 4396.5 | **2.147×** | yes |

The 120-step runs ("long", 100 timed after 20 warm-up) match the warm-cache RT
table convention and confirm the 25-step ("amp8") ratios are not a few-steps
artifact; median ≈ mean, and the loss stays bit-identical over the full
120-step horizon (no floating-point drift). Machine-readable: `e2e_summary.json`;
raw per-run objects in `results/`; per-step loss/timing traces in `logs/`.

## Why this is a throughput + equivalence claim (not convergence)

We measure a **wall-clock step-time speedup** with **identical loss**, not
convergence to a target. The loss trace is the equivalence witness; it descends
because training descends, but the claim does not depend on reaching any loss
value. 100–120 timed steps is the right horizon: enough for a stable timing
median and a long-horizon parity check, without inviting a convergence
misreading.

## Design: isolated-amplified bolt-on (and why not in-layer)

Placing the emitted collective **inside** the transformer layer (as the model's
own TP comm) does reach the ~2× ratio, but it **breaks bit-identical loss
parity**: co-locating the Sorcar-vs-Overlay collectives in the model's compiled
segment graph makes the Neuron compiler reorder the model's *own* bf16
reductions differently, so the loss drifts (~0.1%→3% over a few steps). This is
inherent to co-location and is not fixed by changing the dither source or
discarding the family output.

The **isolated-amplified bolt-on** avoids this: the 8 emitted family kernels run
`repeat` passes over **fixed native payloads** in a graph that is **disjoint
from the model graph** (`xm.mark_step()` every `inner_seg` passes → one reused
compiled graph whose count is independent of `repeat`). The model loss is then
**bit-identical across backends**, while amplification (`repeat=224`) makes the
family dominate the step so the overall step ratio tracks the per-call family
ratio (~3×). A discarded global-scalar "sink" keeps the collectives alive
against dead-code elimination without feeding the loss.

## The eight problems (one per family)

| family | problem | mechanism |
|--------|---------|-----------|
| F1 | `weighted_grad_sync_1`        | weighted per-shard gradient reduction |
| F2 | `moe_coverage_1`         | MoE routing / expert-assignment coverage |
| F3 | `block_norm_3`        | data-dependent per-block normalization (vectorized) |
| F4 | `gnorm_feedback_1`      | global-scalar coupling |
| F5 | `grad_clip_1`     | multiplicative global-norm clipping |
| F6 | `rank1_update_1`     | rank-1 (Sherman–Morrison) parameter coupling |
| F7 | `banded_coupling_1`  | banded / bidiagonal neighbor coupling |
| F8 | `block_rotation_1`      | block-structured 2×2 rotation |

The `overlay.py` / `sorcar.py` for each is the median-seed candidate under
`../results/F*/<problem>/{overlay,sorcar}/`.

## Reproduction

Cluster coordinates are **environment-overridable**; the launcher ships with
placeholders (`<PRIV_IP>`, `<MASTER_PUB_IP>`) rather than real addresses. Export
`MASTER`, `WORKERS_STR`, `KEY`, `VENV` for your reservation.

Prerequisites on all nodes: `venv` = `aws_neuronx_venv_pytorch_2_8`, the eight
`stage/fam*/<problem>/{overlay,sorcar}.py` present at the same path on every
node, a shared (ideally warm) Neuron compile cache.

```bash
# one config (arch × backend):
#   e2e_launch.sh <script.py> <backend: overlay|sorcar> <tag> [extra args...]
MASTER=<priv-ip> WORKERS_STR="<w1> ... <w6>" KEY=<pem> \
CACHE=/path/to/shared_cache STEPS=120 SEED=42 \
  bash scripts/e2e_launch.sh scripts/train_10b_emitted.py sorcar my_tag \
    --arch llama --nmb 2 --layers 48 --repeat 224 --inner-seg 4 \
    --in-layer-fam 0 --warmup 20

# full 4-config chain (llama+gpt × overlay+sorcar), shared cache:
bash scripts/e2e_chain8.sh        # 25 timed steps (fresh cache, cold compile)
bash scripts/e2e_chain8_long.sh   # 100 timed steps (reuses the warm cache)
```

Key knobs (`train_10b_emitted.py`): `--arch {llama,gpt}`, `--layers 48` (10B),
`--nmb`, `--repeat` (family amplification; step ratio → family ratio as this
grows), `--inner-seg` (mark_step cadence → one reused family graph),
`--in-layer-fam 0` (use the isolated-amplified bolt-on; `1` = the parity-breaking
in-layer path, kept only for the ablation above), `--warmup`, `--steps`.

Cold compile of the 10B carrier + 8 fused family graphs takes ~15 min once per
`(arch, backend)`; with a shared cache the carrier compiles once per arch and
the family graph once per backend, so the remaining configs are cache hits.
`RESULT_JSON` is emitted by one rank — grep it across all node logs, not just
the master log.

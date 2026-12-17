"""Warm-cache hardware RT probe for the production problem set.

The loader pulls each problem definition from the repo registry, so any
registered problem can be timed with no per-problem code here.

Env:
  PROBLEM       problem name from data/problem_names.json (e.g. moe_coverage_1)
  RUNTIME_FILE  path to the candidate code (staged sorcar.py / overlay.py)
  N_ITERS       timed iterations (default 50); NUM_NODES (default 7)

Config matches the simulator exactly: world_size=224, num_devices=112,
cores_per_device=2, num_nodes=7 (7x trn1.32xlarge = 224 ranks). Launched via
torchrun; emits `RT_TIME_MS_PER_ITER <ms>` on rank 0.
"""
import importlib
import importlib.util
import os
import time

import torch
import torch.nn as nn
import torch_xla.core.xla_model as xm
import torch_xla.runtime as xr
import torch.distributed as dist

ACC = os.environ.get("ACC_REPO", os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "overlayccl_core"))
PROBLEM = os.environ["PROBLEM"]
RUNTIME_FILE = os.environ["RUNTIME_FILE"]
N_ITERS = int(os.environ.get("N_ITERS", "50"))
NUM_NODES = int(os.environ.get("NUM_NODES", "7"))
NUM_DEVICES = int(os.environ.get("NUM_DEVICES", "112"))
CORES_PER_DEVICE = int(os.environ.get("CORES_PER_DEVICE", "2"))

dist.init_process_group("xla")
rank = xr.global_ordinal()
world = xr.world_size()
device = xm.xla_device()

# --- register every problem module, then fetch this one from the registry ---
import sys
if ACC not in sys.path:
    sys.path.insert(0, ACC)
from search.problems import get_problem  # noqa: E402

import search.problems_all_catalogs  # noqa: E402,F401  registers the 40 problems

prob = get_problem(PROBLEM)

# derive per-rank shard length `part` from a tiny world-2 test case
tc2 = prob.generate_test_case(2)
full_len2 = tc2["per_rank_args"][0]["x"].numel()
part = full_len2 // 2

# rank-r input at the real world size, matching _gen_shards: randn(world*part)*(0.3+0.02*r)
torch.manual_seed(1234)
N = world * part
x_in = (torch.randn(N) * (0.3 + 0.02 * rank)).to(device)

# --- load the candidate function (named {PROBLEM}_fn per the forced signature) ---
spec = importlib.util.spec_from_file_location("rt_candidate", RUNTIME_FILE)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
fn_name = getattr(prob, "evolved_fn_name", f"{PROBLEM}_fn")
evolved_fn = getattr(mod, fn_name, None)
if evolved_fn is None:  # fall back to first *_fn / evolved_* symbol
    for nm in dir(mod):
        if nm.endswith("_fn") or nm.startswith("evolved_"):
            evolved_fn = getattr(mod, nm)
            break
assert callable(evolved_fn), f"no candidate fn in {RUNTIME_FILE}"


def call(fn):
    return prob.call_candidate(fn, {"x": x_in}, {}, rank, world,
                               NUM_DEVICES, CORES_PER_DEVICE, xm, torch,
                               num_nodes=NUM_NODES)


# embed the collective in a small trained graph so XLA can't DCE the all_reduce
DIM = 128
NLAYERS = 2


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.up = nn.Linear(DIM, DIM * 4)
        self.down = nn.Linear(DIM * 4, DIM)
        self.ln = nn.LayerNorm(DIM)

    def forward(self, x):
        out = call(evolved_fn)
        h = self.ln(x)
        h = h + out.sum() * 1e-12  # consume the collective output
        h = self.up(h); h = torch.relu(h); h = self.down(h)
        return x + h


torch.manual_seed(0)
model = nn.Sequential(*[Block() for _ in range(NLAYERS)]).to(device)
opt = torch.optim.SGD(model.parameters(), lr=1e-4)

# warmup (compiles + warms the Neuron cache)
x = torch.randn(4, DIM).to(device)
for _ in range(5):
    y = model(x)
    loss = y.pow(2).mean()
    loss.backward()
    opt.step(); opt.zero_grad()
    xm.mark_step()
xm.wait_device_ops()

# timed
torch.manual_seed(1)
x = torch.randn(4, DIM).to(device)
t0 = time.perf_counter()
for _ in range(N_ITERS):
    y = model(x)
    loss = y.pow(2).mean()
    loss.backward()
    opt.step(); opt.zero_grad()
    xm.mark_step()
xm.mark_step()
xm.wait_device_ops()
t1 = time.perf_counter()
if rank == 0:
    print(f"RT_TIME_MS_PER_ITER {1000.0 * (t1 - t0) / N_ITERS:.4f}", flush=True)
    print(f"RT_META problem={PROBLEM} part={part} N={N} world={world} "
          f"file={os.path.basename(os.path.dirname(RUNTIME_FILE))}/{os.path.basename(RUNTIME_FILE)}",
          flush=True)

"""F6 rank-1 (Sherman-Morrison) parameter coupling (rank1_update_*).

out = s + beta * v * mean(v * s),   s = all_reduce(SUM, x)

v is the sign pattern [+1, -1, +1, -1, ...], so mean(v * v) = 1. The baseline runs 8
dependent rounds. Each applies the update, all-reduces and divides by the world size,
and every round but the last inverts it with the Sherman-Morrison formula, s = acc -
(beta / (1 + beta)) * v * mean(v * acc). The result equals one update after one
all-reduce. Needs 1 + beta != 0.

Problems (part=2048, 8 rounds): F6-1 beta=0.4, F6-3 beta=0.35, F6-2 beta=0.30.
"""
import torch  # noqa: F401
from .problems import CollectiveProblem, register_problem


NBLOCK = 8


def _reg(name, doc, ref_fn, gen_fn, builtin_code):
    sig = (f"def {name}_fn(x, rank, world_size, num_devices,\n"
           f"                 cores_per_device, xm, torch, num_nodes=1):")

    def _call(fn, args, s, r, w, nd, cpd, xm, tm, num_nodes=1):
        return fn(args["x"], r, w, nd, cpd, xm, tm, num_nodes=num_nodes)

    register_problem(CollectiveProblem(
        name=name, display_name=name, evolved_fn_name=f"{name}_fn",
        signature=sig, signature_doc=doc, reference_fn=ref_fn,
        generate_test_case=gen_fn, call_candidate=_call,
        builtin_templates={name: builtin_code}))


def _gen(world_size, seed, part, nblock=NBLOCK):
    torch.manual_seed(seed)
    N = nblock * part
    return [{'x': torch.randn(N) * (0.3 + 0.02 * r)} for r in range(world_size)]


def _code(name, part, depth, beta):
    N = NBLOCK * part
    L = [f"def {name}_fn(x, rank, world_size, num_devices,",
         "                 cores_per_device, xm, torch, num_nodes=1):",
         f"    W = world_size; BETA = {beta}; N = {N}",
         "    s = xm.all_reduce(xm.REDUCE_SUM, x)",
         "    idx = torch.arange(N)",
         "    v = (1 - 2 * (idx % 2)).to(s.dtype)"]
    for st in range(depth - 1):
        last = (st == depth - 2)
        L += ["    buf = s + BETA * v * (v * s).mean()",
              "    acc = xm.all_reduce(xm.REDUCE_SUM, buf)",
              "    acc = acc / W"]
        if not last:
            L += ["    s = acc - (BETA / (1.0 + BETA)) * v * (v * acc).mean()"]
        else:
            L += ["    s = acc"]
    L += ["    return s"]
    return "\n".join(L) + "\n"


def _ref(part, beta):
    N = NBLOCK * part

    def _r(inputs, world_size):
        s = sum(inp['x'] for inp in inputs)
        idx = torch.arange(N)
        v = (1 - 2 * (idx % 2)).to(s.dtype)
        out = s + beta * v * (v * s).mean()
        return [out.clone() for _ in range(world_size)]
    return _r


def _mk(name, part, depth, beta, cue=True):
    ref = _ref(part, beta)

    def gen(world_size, pattern='uniform', shard_size=None, seed=0):
        pra = _gen(world_size, seed, part)
        return {'per_rank_args': pra, 'shared_args': {}, 'expected': ref(pra, world_size)}
    COUNT = (f"The result is computed using {depth} dependent all_reduce operations. " if cue else "")
    doc = (f"Local x ({NBLOCK}*{part},). {COUNT}Final result = the elementwise SUM of x "
           f"across ranks (s), plus {beta} times a fixed sign vector v (repeating pattern "
           f"[+1,-1]) scaled by the mean of the elementwise product of v with s (a "
           f"self-reinforcing projection onto v).")
    _reg(name, doc, ref, gen, _code(name, part, depth, beta))


def register_all():
    _mk("rank1_update_1", 2048, 8, 0.4)

    _mk("rank1_update_3", 2048, 8, 0.35)

    _mk("rank1_update_2", 2048, 8, 0.30)


register_all()

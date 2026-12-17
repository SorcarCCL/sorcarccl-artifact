"""F5 multiplicative global-norm clipping (grad_clip_*).

out = s / (1 + beta * mean(|s|)),   s = all_reduce(SUM, x)

The baseline runs 8 dependent rounds. Each divides by the global normalizer, all-reduces
and divides by the world size, and every round but the last inverts locally: with A =
mean(|acc|), mean(|s|) = A / (1 - beta * A) and s = acc * (1 + beta * mean(|s|)). The
result equals one normalization after one all-reduce. The inverse needs 1 - beta * A !=
0.

Problems (8 rounds):
  F5-5 beta=0.5, part=2048    F5-3 beta=2.0, part=2048    F5-6 beta=0.5, part=1024
  F5-9 beta=0.3, F5-1 beta=0.6, F5-4 beta=0.7, F5-10 beta=1.5, F5-8 beta=3.0,
  F5-2 beta=0.8 (all part=2048), and F5-7 beta=0.5, part=512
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
    L = [f"def {name}_fn(x, rank, world_size, num_devices,",
         "                 cores_per_device, xm, torch, num_nodes=1):",
         f"    W = world_size; BETA = {beta}",
         "    s = xm.all_reduce(xm.REDUCE_SUM, x)"]
    for st in range(depth - 1):
        last = (st == depth - 2)
        L += ["    g = 1.0 + BETA * s.abs().mean()",
              "    buf = s / g",
              "    acc = xm.all_reduce(xm.REDUCE_SUM, buf)",
              "    acc = acc / W"]
        if not last:
            L += ["    A = acc.abs().mean()",
                  "    M = A / (1.0 - BETA * A)",
                  "    gr = 1.0 + BETA * M",
                  "    s = acc * gr"]
        else:
            L += ["    s = acc"]
    L += ["    return s"]
    return "\n".join(L) + "\n"


def _ref(part, beta):
    def _r(inputs, world_size):
        s = sum(inp['x'] for inp in inputs)
        g = 1.0 + beta * float(s.abs().mean())
        out = s / g
        return [out.clone() for _ in range(world_size)]
    return _r


def _mk(name, part, depth, beta, cue=True):
    ref = _ref(part, beta)

    def gen(world_size, pattern='uniform', shard_size=None, seed=0):
        pra = _gen(world_size, seed, part)
        return {'per_rank_args': pra, 'shared_args': {}, 'expected': ref(pra, world_size)}
    COUNT = (f"The result is computed using {depth} dependent all_reduce operations. " if cue else "")
    doc = (f"Local x ({NBLOCK}*{part},). {COUNT}Final result = the elementwise SUM of x "
           f"across ranks (s), divided elementwise by the global scalar (1 + {beta} times the "
           f"mean of the absolute values of s).")
    _reg(name, doc, ref, gen, _code(name, part, depth, beta))


def register_all():
    _mk("grad_clip_5", 2048, 8, 0.5)
    _mk("grad_clip_3", 2048, 8, 2.0)
    _mk("grad_clip_6", 1024, 8, 0.5)

    _mk("grad_clip_9", 2048, 8, 0.3)
    _mk("grad_clip_1", 2048, 8, 0.6)
    _mk("grad_clip_4", 2048, 8, 0.7)
    _mk("grad_clip_10", 2048, 8, 1.5)
    _mk("grad_clip_8", 2048, 8, 3.0)
    _mk("grad_clip_7",  512,  8, 0.5)

    _mk("grad_clip_2", 2048, 8, 0.8)


register_all()

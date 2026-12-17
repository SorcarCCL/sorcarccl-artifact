"""F1 weighted per-shard gradient reduction (weighted_grad_sync_*).

The input x has B blocks of `part` elements. The baseline all-reduces x and then runs
dependent rounds. In each round, rank r keeps a window of L blocks starting at block (r
+ off) mod B, multiplies the kept blocks by a rank-dependent weight w(r), all-reduces,
and divides block b by A[b], the sum of w(r) over the ranks whose window covers b. The
last round does not divide. The result equals one all-reduce of x followed by a
per-block multiply by A. Every tensor loop runs over the B blocks, never over the world
size; A is accumulated in a scalar loop over ranks.

Problems (off=0, stride 1, part=2048, w(r) = 0.5 + 0.02 r, 8 rounds):
F1-2 B=5, L=3; F1-1 B=6, L=5.
"""
import torch  # noqa: F401
from .problems import CollectiveProblem, register_problem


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


def _gen_shards(world_size, seed, part, nblock):
    torch.manual_seed(seed)
    N = nblock * part
    return [{'x': torch.randn(N) * (0.3 + 0.02 * r)} for r in range(world_size)]


def _keep_py(spec, rank):
    B = spec["B"]; off = spec["off"]; L = spec["L"]; stride = spec.get("stride", 1)
    start = (rank + off) % B
    return set((start + stride * j) % B for j in range(L))


def _wpy(spec, rank):
    # wexpr uses the placeholder {v}; the reference weights each rank by its OWN rank.
    return float(eval(spec["wexpr"].format(v="rank"), {"rank": rank}))


def _A_vec(spec, world_size):
    B = spec["B"]
    A = [0.0] * B
    for r in range(world_size):
        w = _wpy(spec, r)
        for b in _keep_py(spec, r):
            A[b] += w
    return A


def _code(name, spec, depth):
    part = spec["part"]; B = spec["B"]; off = spec["off"]
    L = spec["L"]; stride = spec.get("stride", 1); wexpr = spec["wexpr"]
    Lc = [f"def {name}_fn(x, rank, world_size, num_devices,",
          "                 cores_per_device, xm, torch, num_nodes=1):",
          f"    S = {part}; W = world_size",
          "    s = xm.all_reduce(xm.REDUCE_SUM, x)",
          f"    A = [0.0]*{B}",
          "    for r in range(W):",
          f"        w = {wexpr.format(v='r')}",
          f"        st = (r + {off}) % {B}",
          f"        for j in range({L}):",
          f"            A[(st + {stride}*j) % {B}] += w"]
    for st in range(depth - 1):
        last = (st == depth - 2)
        Lc += [f"    start = (rank + {off}) % {B}",
               f"    keep = set((start + {stride}*j) % {B} for j in range({L}))",
               f"    w = {wexpr.format(v='rank')}",
               "    buf = torch.zeros_like(s)",
               f"    for b in range({B}):",
               "        if b in keep:",
               "            buf[b*S:(b+1)*S] = w * s[b*S:(b+1)*S]",
               "    acc = xm.all_reduce(xm.REDUCE_SUM, buf)"]
        if not last:
            Lc += [f"    for b in range({B}):",
                   "        acc[b*S:(b+1)*S] = acc[b*S:(b+1)*S] / A[b]"]
        Lc += ["    s = acc"]
    Lc += ["    return s"]
    return "\n".join(Lc) + "\n"


def _ref(spec, depth):
    part = spec["part"]; B = spec["B"]

    def ref(inputs, world_size):
        s = sum(inp['x'] for inp in inputs)
        A = _A_vec(spec, world_size)
        out = s.clone()
        for b in range(B):
            out[b * part:(b + 1) * part] = A[b] * s[b * part:(b + 1) * part]
        return [out.clone() for _ in range(world_size)]
    return ref


def _mk(name, spec, depth, cue):
    ref = _ref(spec, depth)

    def gen(world_size, pattern='uniform', shard_size=None, seed=0):
        pra = _gen_shards(world_size, seed, spec["part"], spec["B"])
        return {'per_rank_args': pra, 'shared_args': {}, 'expected': ref(pra, world_size)}
    COUNT = (f"The result is computed using {depth} dependent all_reduce operations. "
             if cue else "")
    doc = (f"Local x ({spec['B']}*{spec['part']},), {spec['B']} blocks of {spec['part']}. "
           f"{COUNT}Final result = the elementwise SUM of x across ranks, with each block "
           f"scaled by the total of the rank-dependent real weights whose rank-dependent "
           f"block window covers that block.")
    _reg(name, doc, ref, gen, _code(name, spec, depth))


def register_all():
    # B in {5, 6} does not divide 224, so A differs between blocks. Windows cover at least
    # B-2 blocks and the weights are positive, so A[b] > 0 at world size 4 as well.
    _mk("weighted_grad_sync_2",  {"B": 5, "off": 0, "L": 3, "stride": 1, "part": 2048, "wexpr": "0.5 + 0.02*{v}"}, 8, True)
    _mk("weighted_grad_sync_1",  {"B": 6, "off": 0, "L": 5, "stride": 1, "part": 2048, "wexpr": "0.5 + 0.02*{v}"}, 8, True)


register_all()

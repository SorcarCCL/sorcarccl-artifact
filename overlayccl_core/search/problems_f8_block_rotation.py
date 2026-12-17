"""F8 block-structured permutation and scaling (block_rotation_*).

The input x has B blocks of `part` elements. The result block b is A[b] * s[sigma(b)],
where s = all_reduce(SUM, x), sigma(b) = (a*b + c) mod B is a fixed permutation (gcd(a,
B) = 1), and A[b] is the sum of the rank-dependent weights over ranks whose window
covers block b. The baseline all-reduces x and then runs dependent rounds (8 all-reduces
in total). In each round, rank r writes w(r) * s[sigma(b)] into the blocks b of its
window, and the all-reduce sums these pieces into A[b] * s[sigma(b)]. Every round but
the last inverts the map locally (rec[sigma(b)] = acc[b] / A[b]). The result equals one
all-reduce of x followed by one application of the map. Tensor loops run over the B
blocks only.

Problems: B=6, part=2048, a=5, c=3, off=1, L=5, w(r) = 0.45 + 0.02 (r mod 4).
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


def _sigma(spec):
    B = spec["B"]; a = spec["a"]; c = spec["c"]
    return [(a * b + c) % B for b in range(B)]


def _keep_py(spec, rank):
    B = spec["B"]; off = spec["off"]; L = spec["L"]; stride = spec.get("stride", 1)
    start = (rank + off) % B
    return set((start + stride * j) % B for j in range(L))


def _A_vec(spec, world_size):
    B = spec["B"]
    A = [0.0] * B
    for r in range(world_size):
        w = float(eval(spec["wexpr"].format(v="rank"), {"rank": r}))
        for b in _keep_py(spec, r):
            A[b] += w
    return A


def _code(name, spec, depth):
    part = spec["part"]; B = spec["B"]; off = spec["off"]
    L = spec["L"]; stride = spec.get("stride", 1); wexpr = spec["wexpr"]
    sig = _sigma(spec)
    Lc = [f"def {name}_fn(x, rank, world_size, num_devices,",
          "                 cores_per_device, xm, torch, num_nodes=1):",
          f"    S = {part}; W = world_size",
          f"    SIG = {sig}",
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
               "            jb = SIG[b]",
               "            buf[b*S:(b+1)*S] = w * s[jb*S:(jb+1)*S]",
               "    acc = xm.all_reduce(xm.REDUCE_SUM, buf)"]
        if not last:
            # invert the monomial map: rec[sigma(b)] = acc[b]/A[b]
            Lc += ["    rec = acc.clone()",
                   f"    for b in range({B}):",
                   "        jb = SIG[b]",
                   "        rec[jb*S:(jb+1)*S] = acc[b*S:(b+1)*S] / A[b]",
                   "    s = rec"]
        else:
            Lc += ["    s = acc"]
    Lc += ["    return s"]
    return "\n".join(Lc) + "\n"


def _ref(spec, depth):
    part = spec["part"]; B = spec["B"]
    sig = _sigma(spec)

    def ref(inputs, world_size):
        s = sum(inp['x'] for inp in inputs)
        A = _A_vec(spec, world_size)
        out = s.clone()
        for b in range(B):
            jb = sig[b]
            out[b * part:(b + 1) * part] = A[b] * s[jb * part:(jb + 1) * part]
        return [out.clone() for _ in range(world_size)]
    return ref


def _mk(name, spec, depth, cue):
    ref = _ref(spec, depth)

    def gen(world_size, pattern='uniform', shard_size=None, seed=0):
        pra = _gen_shards(world_size, seed, spec["part"], spec["B"])
        return {'per_rank_args': pra, 'shared_args': {}, 'expected': ref(pra, world_size)}
    COUNT = (f"The result is computed using {depth} dependent all_reduce operations. "
             if cue else "")
    sig = _sigma(spec)
    doc = (f"Local x ({spec['B']}*{spec['part']},), {spec['B']} blocks of {spec['part']}. "
           f"{COUNT}Final result = a per-block MONOMIAL map of the elementwise SUM of x "
           f"across ranks: block b = A[b]*s[sigma(b)] with the fixed block permutation "
           f"sigma = {sig}, where A[b] is the total of the rank-dependent real weights "
           f"whose rank-dependent block window covers block b.")
    _reg(name, doc, ref, gen, _code(name, spec, depth))


def register_all():
    # sigma(b) = (a*b + c) mod B is a permutation because gcd(a, B) = 1. Windows cover at
    # least B-1 blocks, so A[b] > 0 at world size 4 as well.
    _mk("block_rotation_1",
        {"B": 6, "part": 2048, "a": 5, "c": 3, "off": 1, "L": 5, "wexpr": "0.45 + 0.02*({v} % 4)"}, 8, True)


register_all()

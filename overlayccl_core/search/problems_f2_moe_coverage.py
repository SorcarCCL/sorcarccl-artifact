"""F2 MoE routing / expert-assignment coverage (moe_coverage_*).

The input x has B blocks of `part` elements. The baseline all-reduces x, then runs
further dependent rounds. In each round, rank r keeps a window of L blocks, zeroes the
other blocks, all-reduces that masked buffer, and divides each block b by c[b], the
number of ranks whose window covers block b. The last round does not divide. Before
every masked round all ranks hold the same sum s, so a round returns c[b] * s[b] and the
division restores s. The result therefore equals one all-reduce of x followed by a
per-block multiply by c, where c depends only on the world size, B, L and the window
placement.

Several generator versions are kept (suffixes _v1, _v2, _v3). They differ in the window
shapes they support and in the wording of the specification. Each problem is built with
the version it was created with, so its specification text and baseline code are
unchanged.

Problems (8 rounds unless noted):
  F2-10  B=8,  L=3, off=2, part=256, 6 rounds   (_v1)
  F2-6   B=8,  L=3, off=2, part=256              (_v1)
  F2-7   B=8,  L=2, off=2, part=2048             (_v1)
  F2-5   B=9,  L=3, off=2, part=256              (_v2)
  F2-9   B=5,  L=2, off=0, part=256              (_v3)
  F2-11  B=9,  L=3, off=2, part=2048             (_v3)
  F2-8   B=10, L=4, off=2, part=2048             (_v3)
  F2-3   B=12, L=5, off=2, part=2048             (_v3)
  F2-2   B=10, L=5, off=2, part=2048             (_v3)
  F2-4   B=13, L=4, off=2, part=2048             (_v3)
  F2-1   B=16, L=5, off=2, part=2048             (_v3)
The window of rank r starts at block (r + off) mod B. When B divides the world size (224),
every block has the same count c.
"""
import torch  # noqa: F401
from .problems import CollectiveProblem, register_problem


NBLOCK = 8


def _reg_v1(name, doc, ref_fn, gen_fn, builtin_code):
    sig = (f"def {name}_fn(x, rank, world_size, num_devices,\n"
           f"                 cores_per_device, xm, torch, num_nodes=1):")

    def _call(fn, args, s, r, w, nd, cpd, xm, tm, num_nodes=1):
        return fn(args["x"], r, w, nd, cpd, xm, tm, num_nodes=num_nodes)

    register_problem(CollectiveProblem(
        name=name, display_name=name, evolved_fn_name=f"{name}_fn",
        signature=sig, signature_doc=doc, reference_fn=ref_fn,
        generate_test_case=gen_fn, call_candidate=_call,
        builtin_templates={name: builtin_code}))


def _gen_shards_v1(world_size, seed, part):
    torch.manual_seed(seed)
    N = NBLOCK * part
    return [{'x': torch.randn(N) * (0.3 + 0.02 * r)} for r in range(world_size)]


def _count_vec_v1(world_size, L, off):
    """c[b] = number of ranks whose length-L window (start (r+off)%B) covers block b."""
    B = NBLOCK
    c = [0] * B
    for r in range(world_size):
        start = (r + off) % B
        for j in range(L):
            c[(start + j) % B] += 1
    return c


def _route_code_v1(name, part, depth, L, off):
    L_lines = [
        f"def {name}_fn(x, rank, world_size, num_devices,",
        "                 cores_per_device, xm, torch, num_nodes=1):",
        f"    S = {part}; B = {NBLOCK}; W = world_size; L = {L}; OFF = {off}",
        "    s = xm.all_reduce(xm.REDUCE_SUM, x)",
        "    # per-block overlap count c[b] = #ranks whose window covers block b",
        "    c = [0]*B",
        "    for r in range(W):",
        "        st = (r + OFF) % B",
        "        for j in range(L):",
        "            c[(st + j) % B] += 1",
    ]
    for st in range(depth - 1):
        last = (st == depth - 2)
        L_lines += [
            "    # rank-indexed routing: THIS rank masks its own length-L window",
            "    start = (rank + OFF) % B",
            "    keep = set((start + j) % B for j in range(L))",
            "    buf = torch.zeros_like(s)",
            "    for b in range(B):",
            "        if b in keep:",
            "            buf[b*S:(b+1)*S] = s[b*S:(b+1)*S]",
            "    acc = xm.all_reduce(xm.REDUCE_SUM, buf)",
        ]
        if not last:
            L_lines += [
                "    for b in range(B):",
                "        acc[b*S:(b+1)*S] = acc[b*S:(b+1)*S] / c[b]",
            ]
        L_lines += ["    s = acc"]
    L_lines += ["    return s"]
    return "\n".join(L_lines) + "\n"


def _route_ref_v1(part, depth, L, off):
    def _ref(inputs, world_size):
        s = sum(inp['x'] for inp in inputs)
        c = _count_vec_v1(world_size, L, off)
        B = NBLOCK
        out = s.clone()
        for b in range(B):
            out[b * part:(b + 1) * part] = c[b] * s[b * part:(b + 1) * part]
        return [out.clone() for _ in range(world_size)]
    return _ref


def _mk_v1(name, part, depth, L, off, count_cue):
    ref = _route_ref_v1(part, depth, L, off)

    def gen(world_size, pattern='uniform', shard_size=None, seed=0):
        pra = _gen_shards_v1(world_size, seed, part)
        return {'per_rank_args': pra, 'shared_args': {},
                'expected': ref(pra, world_size)}

    COUNT = (f"The result is computed using {depth} dependent all_reduce operations. "
             if count_cue else "")
    RES = (f"Final result = the elementwise SUM of x across ranks, with each of the "
           f"{NBLOCK} blocks scaled by the number of ranks whose length-{L} contiguous "
           f"window (window start = (rank+{off}) mod {NBLOCK}) covers that block.")
    doc = f"Local x ({NBLOCK}*{part},), {NBLOCK} blocks of {part}. {COUNT}{RES}"
    _reg_v1(name, doc, ref, gen, _route_code_v1(name, part, depth, L, off))


def _reg_v2(name, doc, ref_fn, gen_fn, builtin_code):
    sig = (f"def {name}_fn(x, rank, world_size, num_devices,\n"
           f"                 cores_per_device, xm, torch, num_nodes=1):")

    def _call(fn, args, s, r, w, nd, cpd, xm, tm, num_nodes=1):
        return fn(args["x"], r, w, nd, cpd, xm, tm, num_nodes=num_nodes)

    register_problem(CollectiveProblem(
        name=name, display_name=name, evolved_fn_name=f"{name}_fn",
        signature=sig, signature_doc=doc, reference_fn=ref_fn,
        generate_test_case=gen_fn, call_candidate=_call,
        builtin_templates={name: builtin_code}))


def _gen_shards_v2(world_size, seed, part, nblock):
    torch.manual_seed(seed)
    N = nblock * part
    return [{'x': torch.randn(N) * (0.3 + 0.02 * r)} for r in range(world_size)]


def _window_blocks(start, L, B, stride):
    """The set of block indices this rank keeps: L blocks from `start`, step `stride`."""
    return set((start + stride * j) % B for j in range(L))


def _count_vec_v2(world_size, B, L, off, stride):
    """c[b] = #ranks whose (start=(r+off)%B, step=stride, len=L) window covers b."""
    c = [0] * B
    for r in range(world_size):
        for b in _window_blocks((r + off) % B, L, B, stride):
            c[b] += 1
    return c


def _route_code_v2(name, part, depth, B, L, off, stride):
    Ls = [
        f"def {name}_fn(x, rank, world_size, num_devices,",
        "                 cores_per_device, xm, torch, num_nodes=1):",
        f"    S = {part}; B = {B}; W = world_size; L = {L}; OFF = {off}; STR = {stride}",
        "    s = xm.all_reduce(xm.REDUCE_SUM, x)",
        "    # per-block overlap count c[b] = #ranks whose window covers block b",
        "    c = [0]*B",
        "    for r in range(W):",
        "        st = (r + OFF) % B",
        "        for j in range(L):",
        "            c[(st + STR*j) % B] += 1",
    ]
    for st in range(depth - 1):
        last = (st == depth - 2)
        Ls += [
            "    # rank-indexed routing: THIS rank masks its own length-L window",
            "    start = (rank + OFF) % B",
            "    keep = set((start + STR*j) % B for j in range(L))",
            "    buf = torch.zeros_like(s)",
            "    for b in range(B):",
            "        if b in keep:",
            "            buf[b*S:(b+1)*S] = s[b*S:(b+1)*S]",
            "    acc = xm.all_reduce(xm.REDUCE_SUM, buf)",
        ]
        if not last:
            Ls += [
                "    for b in range(B):",
                "        acc[b*S:(b+1)*S] = acc[b*S:(b+1)*S] / c[b]",
            ]
        Ls += ["    s = acc"]
    Ls += ["    return s"]
    return "\n".join(Ls) + "\n"


def _route_ref_v2(part, depth, B, L, off, stride):
    def _ref(inputs, world_size):
        s = sum(inp['x'] for inp in inputs)
        c = _count_vec_v2(world_size, B, L, off, stride)
        out = s.clone()
        for b in range(B):
            out[b * part:(b + 1) * part] = c[b] * s[b * part:(b + 1) * part]
        return [out.clone() for _ in range(world_size)]
    return _ref


def _mk_v2(name, part, depth, B, L, off, stride, count_cue):
    ref = _route_ref_v2(part, depth, B, L, off, stride)

    def gen(world_size, pattern='uniform', shard_size=None, seed=0):
        pra = _gen_shards_v2(world_size, seed, part, B)
        return {'per_rank_args': pra, 'shared_args': {},
                'expected': ref(pra, world_size)}

    COUNT = (f"The result is computed using {depth} dependent all_reduce operations. "
             if count_cue else "")
    topo = ("contiguous" if stride == 1 else f"stride-{stride}")
    RES = (f"Final result = the elementwise SUM of x across ranks, with each of the "
           f"{B} blocks scaled by the number of ranks whose length-{L} {topo} "
           f"window (window start = (rank+{off}) mod {B}) covers that block.")
    doc = f"Local x ({B}*{part},), {B} blocks of {part}. {COUNT}{RES}"
    _reg_v2(name, doc, ref, gen, _route_code_v2(name, part, depth, B, L, off, stride))


OFF = 2


def _reg_v3(name, doc, ref_fn, gen_fn, builtin_code):
    sig = (f"def {name}_fn(x, rank, world_size, num_devices,\n"
           f"                 cores_per_device, xm, torch, num_nodes=1):")

    def _call(fn, args, s, r, w, nd, cpd, xm, tm, num_nodes=1):
        return fn(args["x"], r, w, nd, cpd, xm, tm, num_nodes=num_nodes)

    register_problem(CollectiveProblem(
        name=name, display_name=name, evolved_fn_name=f"{name}_fn",
        signature=sig, signature_doc=doc, reference_fn=ref_fn,
        generate_test_case=gen_fn, call_candidate=_call,
        builtin_templates={name: builtin_code}))


def _gen_shards_v3(world_size, seed, part, nblock):
    torch.manual_seed(seed)
    N = nblock * part
    return [{'x': torch.randn(N) * (0.3 + 0.02 * r)} for r in range(world_size)]


# We keep code + reference in lock-step by generating both from one spec dict.
def _emit_keep(spec):
    """Emit python lines building set `keep` from `rank`, using B/off/L/etc."""
    B = spec["B"]; off = spec["off"]
    L = spec["L"]; stride = spec.get("stride", 1)
    shape = spec["shape"]
    lines = [f"    B = {B}; OFF = {off}"]
    if shape == "spread":
        lines += [f"    start = (2*rank + OFF) % B"]
    elif shape == "reverse":
        lines += [f"    start = (OFF - rank) % B"]
    else:
        lines += [f"    start = (rank + OFF) % B"]
    if shape == "double":
        L2 = spec["L2"]
        lines += [f"    keep = set((start + j) % B for j in range({L2}))",
                  f"    keep |= set((start + B//2 + j) % B for j in range({L2}))"]
    elif shape == "varL":
        lines += [f"    Lr = {spec['lmin']} + (rank % {spec['lspan']})",
                  f"    keep = set((start + {stride}*j) % B for j in range(Lr))"]
    else:  # contiguous(stride=1) / strided(stride>1) / spread / reverse
        lines += [f"    keep = set((start + {stride}*j) % B for j in range({L}))"]
    return lines


def _keep_py(spec, rank):
    B = spec["B"]; off = spec["off"]; L = spec["L"]; stride = spec.get("stride", 1)
    shape = spec["shape"]
    if shape == "spread":
        start = (2 * rank + off) % B
    elif shape == "reverse":
        start = (off - rank) % B
    else:
        start = (rank + off) % B
    if shape == "double":
        L2 = spec["L2"]
        keep = set((start + j) % B for j in range(L2))
        keep |= set((start + B // 2 + j) % B for j in range(L2))
    elif shape == "varL":
        Lr = spec["lmin"] + (rank % spec["lspan"])
        keep = set((start + stride * j) % B for j in range(Lr))
    else:
        keep = set((start + stride * j) % B for j in range(L))
    return keep


def _count_vec_v3(spec, world_size):
    B = spec["B"]
    c = [0] * B
    for r in range(world_size):
        for b in _keep_py(spec, r):
            c[b] += 1
    return c


def _route_code_v3(name, spec, depth):
    part = spec["part"]; B = spec["B"]
    L = [f"def {name}_fn(x, rank, world_size, num_devices,",
         "                 cores_per_device, xm, torch, num_nodes=1):",
         f"    S = {part}; W = world_size",
         "    s = xm.all_reduce(xm.REDUCE_SUM, x)",
         f"    c = [0]*{B}",
         "    for r in range(W):"]
    # build count via the same keep-set logic, indented under the r-loop
    keep_lines_r = _emit_keep({**spec, }) if False else None
    # inline count builder (rank -> r)
    off = spec["off"]; stride = spec.get("stride", 1); shape = spec["shape"]
    if shape == "spread":
        L += ["        st = (2*r + OFF0) % B0".replace("OFF0", str(off)).replace("B0", str(B))]
    elif shape == "reverse":
        L += ["        st = (OFF0 - r) % B0".replace("OFF0", str(off)).replace("B0", str(B))]
    else:
        L += ["        st = (r + OFF0) % B0".replace("OFF0", str(off)).replace("B0", str(B))]
    if shape == "double":
        L2 = spec["L2"]
        L += [f"        ks = set((st + j) % {B} for j in range({L2}))",
              f"        ks |= set((st + {B}//2 + j) % {B} for j in range({L2}))"]
    elif shape == "varL":
        L += [f"        Lr = {spec['lmin']} + (r % {spec['lspan']})",
              f"        ks = set((st + {stride}*j) % {B} for j in range(Lr))"]
    else:
        L += [f"        ks = set((st + {stride}*j) % {B} for j in range({spec['L']}))"]
    L += ["        for b in ks:",
          "            c[b] += 1"]
    for st in range(depth - 1):
        last = (st == depth - 2)
        L += _emit_keep(spec)
        L += ["    buf = torch.zeros_like(s)",
              f"    for b in range({B}):",
              "        if b in keep:",
              "            buf[b*S:(b+1)*S] = s[b*S:(b+1)*S]",
              "    acc = xm.all_reduce(xm.REDUCE_SUM, buf)"]
        if not last:
            L += [f"    for b in range({B}):",
                  "        acc[b*S:(b+1)*S] = acc[b*S:(b+1)*S] / c[b]"]
        L += ["    s = acc"]
    L += ["    return s"]
    return "\n".join(L) + "\n"


def _route_ref_v3(spec, depth):
    part = spec["part"]; B = spec["B"]

    def _ref(inputs, world_size):
        s = sum(inp['x'] for inp in inputs)
        c = _count_vec_v3(spec, world_size)
        out = s.clone()
        for b in range(B):
            out[b * part:(b + 1) * part] = c[b] * s[b * part:(b + 1) * part]
        return [out.clone() for _ in range(world_size)]
    return _ref


def _mk_v3(name, spec, depth, cue):
    ref = _route_ref_v3(spec, depth)

    def gen(world_size, pattern='uniform', shard_size=None, seed=0):
        pra = _gen_shards_v3(world_size, seed, spec["part"], spec["B"])
        return {'per_rank_args': pra, 'shared_args': {}, 'expected': ref(pra, world_size)}
    COUNT = (f"The result is computed using {depth} dependent all_reduce operations. "
             if cue else "")
    doc = (f"Local x ({spec['B']}*{spec['part']},), {spec['B']} blocks of {spec['part']}. "
           f"{COUNT}Final result = the elementwise SUM of x across ranks, with each block "
           f"scaled by the number of ranks whose rank-dependent block window covers it.")
    _reg_v3(name, doc, ref, gen, _route_code_v3(name, spec, depth))


def _spec(B, L, part=2048, off=2, stride=1):
    return {"shape": "contig", "B": B, "off": off, "L": L, "stride": stride, "part": part}


def register_all():
    # Windows start at block (rank + 2) mod B unless noted; every block is covered (c[b] > 0).
    _mk_v1("moe_coverage_10", 256, 6, 3, 2, True)
    _mk_v1("moe_coverage_6", 256, 8, 3, 2, True)
    _mk_v1("moe_coverage_7", 2048, 8, 2, 2, True)

    _mk_v2("moe_coverage_5", 256, 8, 9, 3, 2, 1, True)

    # B=5 with the window starting at block rank mod B.
    _mk_v3("moe_coverage_9", _spec(5, 2, part=256, off=0), 8, True)
    _mk_v3("moe_coverage_11", _spec(9, 3), 8, True)
    _mk_v3("moe_coverage_8", _spec(10, 4), 8, True)
    _mk_v3("moe_coverage_3", _spec(12, 5), 8, True)
    _mk_v3("moe_coverage_2", _spec(10, 5), 8, True)
    _mk_v3("moe_coverage_4", _spec(13, 4), 8, True)
    _mk_v3("moe_coverage_1", _spec(16, 5), 8, True)


register_all()

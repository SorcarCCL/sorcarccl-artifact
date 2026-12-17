"""F3 data-dependent per-block normalization (block_norm_*).

The input x has 8 blocks of `part` elements. The baseline all-reduces x and then runs a
chain of dependent rounds. Each round computes a per-block factor f[b] = g(block b of
the current sum s), scales block b by f[b], all-reduces, and divides block b by the
world size times f[b]. The last round divides by the world size only, so the scale
stays. Since every round before the last returns its input, the result equals one
all-reduce of x followed by a single multiply by g(s).

Several generator versions are kept (suffixes _v1 to _v4). They differ in the factor
functions g they support and in the wording of the specification. Each problem is built with
the version it was created with, so its specification text and baseline code are
unchanged.

Problems (8 rounds):
  F3-5  g = 1 + |mean(block)|          part=256  (_v1)
  F3-1  g = 1 + max(0, mean(block))    part=256  (_v1)
  F3-3  g = 1 + mean(block^2)          part=512  (_v2)
  F3-6  g = 1 + mean(|block|)          part=512  (_v3)
  F3-4  g = 1 + 2*mean(|block|)        part=768  (_v3)
  F3-2  g = 1 + 3*mean(block^2)        part=512  (_v4)
"""
import torch  # noqa: F401
from .problems import CollectiveProblem, register_problem


NBLOCK_v1 = 8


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


def _gen_v1(world_size, seed, part, nblock=NBLOCK_v1):
    torch.manual_seed(seed)
    N = nblock * part
    return [{'x': torch.randn(N) * (0.3 + 0.02 * r)} for r in range(world_size)]


# --------------------------------------------------------------------------
# The four data-dependent scale functions g(s) -> per-block factor f[b].
# Each is generated as inline code that runs on the reduced vector `s`, and
# mirrored EXACTLY in the reference so the gate is well-defined.
# --------------------------------------------------------------------------
TOPK = 3  # for the selection variant


def _g_code_v1(kind, indent="    "):
    """Emit code computing list `f` (length B) from reduced vector `s`."""
    L = []
    if kind == "meanabs":
        L += [f"{indent}f = []",
              f"{indent}for b in range(B):",
              f"{indent}    f.append(1.0 + s[b*S:(b+1)*S].mean().abs())"]
    elif kind == "relu":
        L += [f"{indent}f = []",
              f"{indent}for b in range(B):",
              f"{indent}    mb = s[b*S:(b+1)*S].mean()",
              f"{indent}    f.append(1.0 + (mb if mb > 0 else mb*0.0))"]
    elif kind == "norm":
        L += [f"{indent}nb = [s[b*S:(b+1)*S].norm() for b in range(B)]",
              f"{indent}tot = sum(nb) + 1e-6",
              f"{indent}f = [1.0 + nb[b]/tot for b in range(B)]"]
    elif kind == "topk":
        L += [f"{indent}ma = [s[b*S:(b+1)*S].mean().abs() for b in range(B)]",
              f"{indent}order = sorted(range(B), key=lambda b: float(ma[b]), reverse=True)",
              f"{indent}sel = set(order[:{TOPK}])",
              f"{indent}f = [2.0 if b in sel else 1.0 for b in range(B)]"]
    else:
        raise ValueError(kind)
    return "\n".join(L)


def _g_ref_v1(kind, s, part):
    """Python replica of g(s) -> factor tensor-safe list of floats."""
    B = NBLOCK_v1
    if kind == "meanabs":
        return [1.0 + float(s[b * part:(b + 1) * part].mean().abs()) for b in range(B)]
    if kind == "relu":
        out = []
        for b in range(B):
            mb = float(s[b * part:(b + 1) * part].mean())
            out.append(1.0 + (mb if mb > 0 else 0.0))
        return out
    if kind == "norm":
        nb = [float(s[b * part:(b + 1) * part].norm()) for b in range(B)]
        tot = sum(nb) + 1e-6
        return [1.0 + nb[b] / tot for b in range(B)]
    if kind == "topk":
        ma = [float(s[b * part:(b + 1) * part].mean().abs()) for b in range(B)]
        order = sorted(range(B), key=lambda b: ma[b], reverse=True)
        sel = set(order[:TOPK])
        return [2.0 if b in sel else 1.0 for b in range(B)]
    raise ValueError(kind)


def _dd_code_v1(name, part, depth, kind):
    L = [
        f"def {name}_fn(x, rank, world_size, num_devices,",
        "                 cores_per_device, xm, torch, num_nodes=1):",
        f"    S = {part}; B = {NBLOCK_v1}",
        "    s = xm.all_reduce(xm.REDUCE_SUM, x)",
    ]
    for st in range(depth - 1):
        last = (st == depth - 2)
        L += [_g_code_v1(kind, indent="    ")]
        L += [
            "    buf = s.clone()",
            "    for b in range(B):",
            "        buf[b*S:(b+1)*S] = s[b*S:(b+1)*S] * f[b]",
            "    acc = xm.all_reduce(xm.REDUCE_SUM, buf)",
        ]
        if not last:
            L += [
                "    for b in range(B):",
                "        acc[b*S:(b+1)*S] = acc[b*S:(b+1)*S] / (world_size * f[b])",
            ]
        else:
            L += ["    acc = acc / world_size"]
        L += ["    s = acc"]
    L += ["    return s"]
    return "\n".join(L) + "\n"


def _dd_ref_v1(part, depth, kind):
    def _ref(inputs, world_size):
        s = sum(inp['x'] for inp in inputs)
        f = _g_ref_v1(kind, s, part)
        out = s.clone()
        for b in range(NBLOCK_v1):
            out[b * part:(b + 1) * part] = s[b * part:(b + 1) * part] * f[b]
        return [out.clone() for _ in range(world_size)]
    return _ref


def _mk_dd_v1(name, part, depth, kind, cue):
    ref = _dd_ref_v1(part, depth, kind)

    def gen(world_size, pattern='uniform', shard_size=None, seed=0):
        pra = _gen_v1(world_size, seed, part)
        return {'per_rank_args': pra, 'shared_args': {}, 'expected': ref(pra, world_size)}
    gdesc = {
        "meanabs": "(1 + |mean of that block of the summed vector|)",
        "relu": "(1 + max(0, mean of that block of the summed vector))",
        "norm": "(1 + block_L2_norm / sum_of_all_block_L2_norms)",
        "topk": f"2.0 if the block is among the top-{TOPK} blocks by |mean|, else 1.0",
    }[kind]
    COUNT = (f"The result is computed using {depth} dependent all_reduce operations. " if cue else "")
    doc = (f"Local x ({NBLOCK_v1}*{part},), {NBLOCK_v1} blocks of {part}. {COUNT}"
           f"Final result = the elementwise SUM of x across ranks, with each block b "
           f"scaled by {gdesc}.")
    _reg_v1(name, doc, ref, gen, _dd_code_v1(name, part, depth, kind))


NBLOCK_v2 = 8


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


def _gen_v2(world_size, seed, part, nblock=NBLOCK_v2):
    torch.manual_seed(seed)
    N = nblock * part
    return [{'x': torch.randn(N) * (0.3 + 0.02 * r)} for r in range(world_size)]


def _g_code_v2(kind, indent="    "):
    L = []
    if kind == "var":
        L += [f"{indent}f = []",
              f"{indent}for b in range(B):",
              f"{indent}    sb = s[b*S:(b+1)*S]",
              f"{indent}    f.append(1.0 + (sb*sb).mean() - sb.mean()*sb.mean())"]
    elif kind == "soft":
        L += [f"{indent}f = []",
              f"{indent}for b in range(B):",
              f"{indent}    mb = s[b*S:(b+1)*S].mean()",
              f"{indent}    f.append(1.0 + 0.5 * mb / (1.0 + mb.abs()))"]
    elif kind == "negrelu":
        L += [f"{indent}f = []",
              f"{indent}for b in range(B):",
              f"{indent}    mb = -(s[b*S:(b+1)*S].mean())",
              f"{indent}    f.append(1.0 + (mb if mb > 0 else mb*0.0))"]
    elif kind == "meansq":
        L += [f"{indent}f = []",
              f"{indent}for b in range(B):",
              f"{indent}    sb = s[b*S:(b+1)*S]",
              f"{indent}    f.append(1.0 + (sb*sb).mean())"]
    elif kind == "relu":
        L += [f"{indent}f = []",
              f"{indent}for b in range(B):",
              f"{indent}    mb = s[b*S:(b+1)*S].mean()",
              f"{indent}    f.append(1.0 + (mb if mb > 0 else mb*0.0))"]
    else:
        raise ValueError(kind)
    return "\n".join(L)


def _g_ref_v2(kind, s, part):
    B = NBLOCK_v2
    out = []
    for b in range(B):
        sb = s[b * part:(b + 1) * part]
        if kind == "var":
            out.append(1.0 + float((sb * sb).mean()) - float(sb.mean()) * float(sb.mean()))
        elif kind == "soft":
            mb = float(sb.mean())
            out.append(1.0 + 0.5 * mb / (1.0 + abs(mb)))
        elif kind == "negrelu":
            mb = -float(sb.mean())
            out.append(1.0 + (mb if mb > 0 else 0.0))
        elif kind == "meansq":
            out.append(1.0 + float((sb * sb).mean()))
        elif kind == "relu":
            mb = float(sb.mean())
            out.append(1.0 + (mb if mb > 0 else 0.0))
        else:
            raise ValueError(kind)
    return out


def _dd_code_v2(name, part, depth, kind):
    L = [f"def {name}_fn(x, rank, world_size, num_devices,",
         "                 cores_per_device, xm, torch, num_nodes=1):",
         f"    S = {part}; B = {NBLOCK_v2}",
         "    s = xm.all_reduce(xm.REDUCE_SUM, x)"]
    for st in range(depth - 1):
        last = (st == depth - 2)
        L += [_g_code_v2(kind, indent="    ")]
        L += ["    buf = s.clone()",
              "    for b in range(B):",
              "        buf[b*S:(b+1)*S] = s[b*S:(b+1)*S] * f[b]",
              "    acc = xm.all_reduce(xm.REDUCE_SUM, buf)"]
        if not last:
            L += ["    for b in range(B):",
                  "        acc[b*S:(b+1)*S] = acc[b*S:(b+1)*S] / (world_size * f[b])"]
        else:
            L += ["    acc = acc / world_size"]
        L += ["    s = acc"]
    L += ["    return s"]
    return "\n".join(L) + "\n"


def _dd_ref_v2(part, depth, kind):
    def _ref(inputs, world_size):
        s = sum(inp['x'] for inp in inputs)
        f = _g_ref_v2(kind, s, part)
        out = s.clone()
        for b in range(NBLOCK_v2):
            out[b * part:(b + 1) * part] = s[b * part:(b + 1) * part] * f[b]
        return [out.clone() for _ in range(world_size)]
    return _ref


def _mk_dd_v2(name, part, depth, kind, cue):
    ref = _dd_ref_v2(part, depth, kind)

    def gen(world_size, pattern='uniform', shard_size=None, seed=0):
        pra = _gen_v2(world_size, seed, part)
        return {'per_rank_args': pra, 'shared_args': {}, 'expected': ref(pra, world_size)}
    gdesc = {
        "var": "(1 + block variance = mean of squares minus square of mean)",
        "soft": "(1 + 0.5*m/(1+|m|) where m is the block mean)",
        "negrelu": "(1 + max(0, -mean of that block))",
        "meansq": "(1 + mean of the squared entries of that block)",
        "relu": "(1 + max(0, mean of that block))",
    }[kind]
    COUNT = (f"The result is computed using {depth} dependent all_reduce operations. " if cue else "")
    doc = (f"Local x ({NBLOCK_v2}*{part},), {NBLOCK_v2} blocks of {part}. {COUNT}"
           f"Final result = the elementwise SUM of x across ranks, with each block b "
           f"scaled by {gdesc}.")
    _reg_v2(name, doc, ref, gen, _dd_code_v2(name, part, depth, kind))


NBLOCK_v3 = 8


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


def _gen_v3(world_size, seed, part, nblock=NBLOCK_v3):
    torch.manual_seed(seed)
    N = nblock * part
    return [{'x': torch.randn(N) * (0.3 + 0.02 * r)} for r in range(world_size)]


def _g_code_v3(kind, indent="    "):
    L = [f"{indent}f = []", f"{indent}for b in range(B):",
         f"{indent}    sb = s[b*S:(b+1)*S]"]
    if kind == "meansq":
        L += [f"{indent}    f.append(1.0 + (sb*sb).mean())"]
    elif kind == "negrelu":
        L += [f"{indent}    mb = -(sb.mean())",
              f"{indent}    f.append(1.0 + (mb if mb > 0 else mb*0.0))"]
    elif kind == "quad":
        L += [f"{indent}    q = sb*sb",
              f"{indent}    f.append(1.0 + (q*q).mean())"]
    elif kind == "meansq2":
        L += [f"{indent}    f.append(1.0 + 2.0*(sb*sb).mean())"]
    elif kind == "absmean":
        L += [f"{indent}    f.append(1.0 + sb.abs().mean())"]
    elif kind == "absmean2":
        L += [f"{indent}    f.append(1.0 + 2.0*sb.abs().mean())"]
    else:
        raise ValueError(kind)
    return "\n".join(L)


def _g_ref_v3(kind, s, part):
    out = []
    for b in range(NBLOCK_v3):
        sb = s[b * part:(b + 1) * part]
        if kind == "meansq":
            out.append(1.0 + float((sb * sb).mean()))
        elif kind == "negrelu":
            mb = -float(sb.mean())
            out.append(1.0 + (mb if mb > 0 else 0.0))
        elif kind == "quad":
            q = sb * sb
            out.append(1.0 + float((q * q).mean()))
        elif kind == "meansq2":
            out.append(1.0 + 2.0 * float((sb * sb).mean()))
        elif kind == "absmean":
            out.append(1.0 + float(sb.abs().mean()))
        elif kind == "absmean2":
            out.append(1.0 + 2.0 * float(sb.abs().mean()))
        else:
            raise ValueError(kind)
    return out


def _dd_code_v3(name, part, depth, kind):
    L = [f"def {name}_fn(x, rank, world_size, num_devices,",
         "                 cores_per_device, xm, torch, num_nodes=1):",
         f"    S = {part}; B = {NBLOCK_v3}",
         "    s = xm.all_reduce(xm.REDUCE_SUM, x)"]
    for st in range(depth - 1):
        last = (st == depth - 2)
        L += [_g_code_v3(kind, indent="    ")]
        L += ["    buf = s.clone()",
              "    for b in range(B):",
              "        buf[b*S:(b+1)*S] = s[b*S:(b+1)*S] * f[b]",
              "    acc = xm.all_reduce(xm.REDUCE_SUM, buf)"]
        if not last:
            L += ["    for b in range(B):",
                  "        acc[b*S:(b+1)*S] = acc[b*S:(b+1)*S] / (world_size * f[b])"]
        else:
            L += ["    acc = acc / world_size"]
        L += ["    s = acc"]
    L += ["    return s"]
    return "\n".join(L) + "\n"


def _dd_ref_v3(part, depth, kind):
    def _ref(inputs, world_size):
        s = sum(inp['x'] for inp in inputs)
        f = _g_ref_v3(kind, s, part)
        out = s.clone()
        for b in range(NBLOCK_v3):
            out[b * part:(b + 1) * part] = s[b * part:(b + 1) * part] * f[b]
        return [out.clone() for _ in range(world_size)]
    return _ref


def _mk_dd_v3(name, part, depth, kind, cue=True):
    ref = _dd_ref_v3(part, depth, kind)

    def gen(world_size, pattern='uniform', shard_size=None, seed=0):
        pra = _gen_v3(world_size, seed, part)
        return {'per_rank_args': pra, 'shared_args': {}, 'expected': ref(pra, world_size)}
    gdesc = {
        "meansq": "(1 + mean of the squared entries of that block)",
        "negrelu": "(1 + max(0, -mean of that block))",
        "quad": "(1 + mean of the 4th powers of that block)",
        "meansq2": "(1 + twice the mean of the squared entries of that block)",
        "absmean": "(1 + mean of the absolute values of that block)",
        "absmean2": "(1 + twice the mean of the absolute values of that block)",
    }[kind]
    COUNT = (f"The result is computed using {depth} dependent all_reduce operations. " if cue else "")
    doc = (f"Local x ({NBLOCK_v3}*{part},), {NBLOCK_v3} blocks of {part}. {COUNT}"
           f"Final result = the elementwise SUM of x across ranks, with each block b "
           f"scaled by {gdesc}.")
    _reg_v3(name, doc, ref, gen, _dd_code_v3(name, part, depth, kind))


NBLOCK_v4 = 8


def _reg_v4(name, doc, ref_fn, gen_fn, builtin_code):
    sig = (f"def {name}_fn(x, rank, world_size, num_devices,\n"
           f"                 cores_per_device, xm, torch, num_nodes=1):")

    def _call(fn, args, s, r, w, nd, cpd, xm, tm, num_nodes=1):
        return fn(args["x"], r, w, nd, cpd, xm, tm, num_nodes=num_nodes)

    register_problem(CollectiveProblem(
        name=name, display_name=name, evolved_fn_name=f"{name}_fn",
        signature=sig, signature_doc=doc, reference_fn=ref_fn,
        generate_test_case=gen_fn, call_candidate=_call,
        builtin_templates={name: builtin_code}))


def _gen_v4(world_size, seed, part, nblock=NBLOCK_v4):
    torch.manual_seed(seed)
    N = nblock * part
    return [{'x': torch.randn(N) * (0.3 + 0.02 * r)} for r in range(world_size)]


def _g_code_v4(kind, indent="    "):
    L = [f"{indent}f = []", f"{indent}for b in range(B):",
         f"{indent}    sb = s[b*S:(b+1)*S]"]
    if kind == "absmean3":
        L += [f"{indent}    f.append(1.0 + 3.0*sb.abs().mean())"]
    elif kind == "absmean4":
        L += [f"{indent}    f.append(1.0 + 4.0*sb.abs().mean())"]
    elif kind == "meansq3":
        L += [f"{indent}    f.append(1.0 + 3.0*(sb*sb).mean())"]
    elif kind == "absmean":
        L += [f"{indent}    f.append(1.0 + sb.abs().mean())"]
    elif kind == "absmean2":
        L += [f"{indent}    f.append(1.0 + 2.0*sb.abs().mean())"]
    else:
        raise ValueError(kind)
    return "\n".join(L)


def _g_ref_v4(kind, s, part):
    out = []
    for b in range(NBLOCK_v4):
        sb = s[b * part:(b + 1) * part]
        if kind == "absmean3":
            out.append(1.0 + 3.0 * float(sb.abs().mean()))
        elif kind == "absmean4":
            out.append(1.0 + 4.0 * float(sb.abs().mean()))
        elif kind == "meansq3":
            out.append(1.0 + 3.0 * float((sb * sb).mean()))
        elif kind == "absmean":
            out.append(1.0 + float(sb.abs().mean()))
        elif kind == "absmean2":
            out.append(1.0 + 2.0 * float(sb.abs().mean()))
        else:
            raise ValueError(kind)
    return out


def _dd_code_v4(name, part, depth, kind):
    L = [f"def {name}_fn(x, rank, world_size, num_devices,",
         "                 cores_per_device, xm, torch, num_nodes=1):",
         f"    S = {part}; B = {NBLOCK_v4}",
         "    s = xm.all_reduce(xm.REDUCE_SUM, x)"]
    for st in range(depth - 1):
        last = (st == depth - 2)
        L += [_g_code_v4(kind, indent="    ")]
        L += ["    buf = s.clone()",
              "    for b in range(B):",
              "        buf[b*S:(b+1)*S] = s[b*S:(b+1)*S] * f[b]",
              "    acc = xm.all_reduce(xm.REDUCE_SUM, buf)"]
        if not last:
            L += ["    for b in range(B):",
                  "        acc[b*S:(b+1)*S] = acc[b*S:(b+1)*S] / (world_size * f[b])"]
        else:
            L += ["    acc = acc / world_size"]
        L += ["    s = acc"]
    L += ["    return s"]
    return "\n".join(L) + "\n"


def _dd_ref_v4(part, depth, kind):
    def _ref(inputs, world_size):
        s = sum(inp['x'] for inp in inputs)
        f = _g_ref_v4(kind, s, part)
        out = s.clone()
        for b in range(NBLOCK_v4):
            out[b * part:(b + 1) * part] = s[b * part:(b + 1) * part] * f[b]
        return [out.clone() for _ in range(world_size)]
    return _ref


def _mk_dd_v4(name, part, depth, kind, cue=True):
    ref = _dd_ref_v4(part, depth, kind)

    def gen(world_size, pattern='uniform', shard_size=None, seed=0):
        pra = _gen_v4(world_size, seed, part)
        return {'per_rank_args': pra, 'shared_args': {}, 'expected': ref(pra, world_size)}
    gdesc = {
        "absmean3": "(1 + three times the mean of the absolute values of that block)",
        "absmean4": "(1 + four times the mean of the absolute values of that block)",
        "meansq3": "(1 + three times the mean of the squared entries of that block)",
        "absmean": "(1 + mean of the absolute values of that block)",
        "absmean2": "(1 + twice the mean of the absolute values of that block)",
    }[kind]
    COUNT = (f"The result is computed using {depth} dependent all_reduce operations. " if cue else "")
    doc = (f"Local x ({NBLOCK_v4}*{part},), {NBLOCK_v4} blocks of {part}. {COUNT}"
           f"Final result = the elementwise SUM of x across ranks, then each summed block b "
           f"is multiplied by a data-dependent factor {gdesc}.")
    _reg_v4(name, doc, ref, gen, _dd_code_v4(name, part, depth, kind))


def register_all():
    _mk_dd_v1("block_norm_5", 256, 8, "meanabs", True)
    _mk_dd_v1("block_norm_1",    256, 8, "relu",    True)

    _mk_dd_v2("block_norm_3", 512, 8, "meansq",  True)

    _mk_dd_v3("block_norm_6", 512, 8, "absmean")
    _mk_dd_v3("block_norm_4", 768, 8, "absmean2")

    _mk_dd_v4("block_norm_2", 512, 8, "meansq3")


register_all()

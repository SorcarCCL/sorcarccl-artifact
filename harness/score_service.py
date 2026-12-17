"""Symmetric scorer service: one IDENTICAL correctness gate for BOTH
controllers (OverlayCCL strategy-enumeration and SorcarCCL research-loop).

Both controllers submit candidate code to this single service, so the
correctness gate they must pass is provably the same. Any difference in
the accepted candidates is then attributable to the rewrite each
controller found, not to a difference in how the two were validated.
GATE_MODE selects which symmetric gate to apply:

  GATE_MODE=fp32       -> test_xla_candidate_generic only (atol=1e-5)
  GATE_MODE=fp32_bf16  -> also require test_xla_candidate_bf16 (atol=0.1)

The production problem set is scored under a fixed GATE_MODE for both sides.

Wire protocol: one JSON request per line in, one JSON response per line out.
  {"code": ...}                         score a candidate (correctness gate + simulator)
  {"cmd": "adversarial", "code": ...,   run caller-supplied test inputs through the
   "tests": ...}                        same CPU collective emulator the gate uses and
                                        compare the candidate against the problem's
                                        baseline implementation (used by the research
                                        loop's adversarial-testing stage; it never
                                        changes how a candidate is scored)
  {"cmd": "quit"}
Every request is bounded by SCORE_TIMEOUT_S seconds (default 300).
"""
import contextlib
import json
import os
import signal
import sys
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ACC = os.environ.get("ACC_REPO", os.path.join(os.path.dirname(HERE), "overlayccl_core"))
sys.path.insert(0, ACC)

# Pin every BLAS/torch backend to a single thread. Each scorer is one CPU-bound
# worker; without this a torch process defaults to ~ncore threads, so a few
# concurrent scorers burst to dozens of threads contending for 10 cores. That
# thread-thrash (not raw concurrency) is what tipped the Apple SoC into the
# async-abort reboot. One thread per scorer keeps peak core usage == MAX_PAR,
# so we can safely raise MAX_PAR for ~2-3x throughput on this Bedrock-bound work.
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

PROBLEM = os.environ["SCORE_PROBLEM"]
PATTERN = os.environ["SCORE_PATTERN"]
NUM_NODES = int(os.environ.get("SCORE_NUM_NODES", "7"))
GATE_MODE = os.environ.get("GATE_MODE", "fp32")  # fp32 | fp32_bf16

with contextlib.redirect_stdout(sys.stderr):
    import torch as _torch
    _torch.set_num_threads(1)
    import experiments.run_search as RS
    from search.problems import get_problem
    import search.problems_all_catalogs  # noqa: register all catalogs
    from search.template_evolution import TemplateEvolution
    from search.contention_analysis import ContentionAnalyzer
    from search.correctness_test import (
        test_xla_candidate_generic, test_xla_candidate_bf16,
        benchmark_xla_candidate_generic,
        CollectiveSimulator, TorchOpCounter, MockXM, MockTorch,
        _wrap_rank_args, _unwrap_generic, _get_patterns_for_problem,
    )

    agent_sim, topology, dispatch_overhead = RS.phase1_profiling(
        use_llm=False, llm_model="sonnet", num_nodes=NUM_NODES, verbose=False)
    world = topology.num_cores
    send_counts = RS.make_send_counts(PATTERN, world=world)
    problem = get_problem(PROBLEM)

    op_costs = RS._extract_op_costs(agent_sim)
    _HM = RS._HARDWARE_MEASUREMENTS or {}
    _comp_info = _HM.get("compilation_cost_us", {}) or {}
    _comp_samples = _comp_info.get("samples", [])
    _load_events = _comp_info.get("load_events_per_run", 2)
    _amortize = _comp_info.get("typical_training_steps", 5000)
    _glo = _HM.get("graph_launch_overhead_us", {}) or {}
    _glo_us = _glo.get("per_mark_step_us", 0.0)
    _train_scale = RS._problem_train_scale_multiplier(problem)
    _memcpy_bps, _memcpy_seq_bps = RS._extract_memcpy_bw(agent_sim)
    _mc = _HM.get("memcpy_throughput", {}) or {}
    if _memcpy_bps == 0.0:
        _memcpy_bps = float(_mc.get("strided_gbps", 0.0)) * 1000.0
    if _memcpy_seq_bps == 0.0:
        _memcpy_seq_bps = float(_mc.get("sequential_gbps", 0.0)) * 1000.0
    _a1 = getattr(agent_sim.config, "pipeline_amort_alpha1", 0.30)
    _a2 = getattr(agent_sim.config, "pipeline_amort_alpha2", 0.10)
    _a3 = getattr(agent_sim.config, "pipeline_amort_alpha3", 0.02)
    unsupported = list(getattr(agent_sim.config, "unsupported_primitives", []) or [])

    BENCH_KW = dict(
        op_costs=op_costs,
        dispatch_overhead_us=dispatch_overhead,
        graph_launch_overhead_us=_glo_us,
        compilation_cost_samples=_comp_samples,
        compilation_load_events_per_run=_load_events,
        compilation_amortize_steps=_amortize,
        pipeline_amort_alpha1=_a1,
        pipeline_amort_alpha2=_a2,
        pipeline_amort_alpha3=_a3,
        training_scale_bytes_multiplier=_train_scale,
        memcpy_bytes_per_us=_memcpy_bps,
        memcpy_seq_bytes_per_us=_memcpy_seq_bps,
    )
    te = TemplateEvolution(topology, send_counts, agent_sim,
                           ContentionAnalyzer(topology, send_counts),
                           model="sonnet", problem=problem,
                           unsupported_primitives=unsupported)

SCORE_TIMEOUT_S = int(os.environ.get("SCORE_TIMEOUT_S", "300"))
MAX_ADV_CASES, MAX_ADV_WORLD = 8, 16


class _Timeout(Exception):
    pass


def _on_alarm(signum, frame):
    raise _Timeout()


signal.signal(signal.SIGALRM, _on_alarm)


def _emulate(fn, per_rank_args, shared_args, ws):
    """Run fn on every rank of a ws-rank world with the gate's two-phase collective
    emulator (identical to test_xla_candidate_generic) and return per-rank outputs."""
    num_devices, cpd = max(ws // 2, 1), 2
    sim = CollectiveSimulator(ws)
    for _pass in range(8):
        sim.set_phase("collect")
        for rank in range(ws):
            counter = TorchOpCounter()
            problem.call_candidate(
                fn, _wrap_rank_args(per_rank_args[rank], counter), shared_args, rank, ws,
                num_devices, cpd, MockXM(sim, rank, counter, unsupported_primitives=unsupported),
                MockTorch(counter), num_nodes=NUM_NODES)
        sim.resolve()
    sim.set_phase("resolve")
    outs = []
    for rank in range(ws):
        counter = TorchOpCounter()
        out = problem.call_candidate(
            fn, _wrap_rank_args(per_rank_args[rank], counter), shared_args, rank, ws,
            num_devices, cpd, MockXM(sim, rank, counter, unsupported_primitives=unsupported),
            MockTorch(counter), num_nodes=NUM_NODES)
        outs.append(_unwrap_generic(out))
    return outs


_BASELINE_FN = None


def _adversarial(code, tests_src):
    """Compare candidate vs baseline on the inputs produced by tests_src.make_cases."""
    global _BASELINE_FN
    if _BASELINE_FN is None:
        _BASELINE_FN = te._sandbox_exec(next(iter(problem.builtin_templates.values())), is_nki=False)
    fn = te._sandbox_exec(code, is_nki=False)
    if fn is None:
        return {"ok": False, "error": "candidate does not define the required function"}
    pattern = _get_patterns_for_problem(problem)[0]
    example = problem.generate_test_case(4, pattern, 32, seed=0)
    ns = {"torch": _torch}
    try:
        exec(compile(tests_src, "<adversarial_tests>", "exec"), ns)
        cases = ns["make_cases"](_torch, {"world_size": 4, "per_rank_args": example["per_rank_args"]})
    except Exception:
        return {"ok": False, "error": "make_cases failed: " + traceback.format_exc()[-600:],
                "tests_invalid": True}
    report, n_fail = [], 0
    for i, case in enumerate(list(cases)[:MAX_ADV_CASES]):
        try:
            ws = int(case["world_size"])
            pra = case["per_rank_args"]
            if not (2 <= ws <= MAX_ADV_WORLD) or len(pra) != ws:
                report.append({"case": i, "status": "invalid", "why": "world_size must be 2..16 "
                               "with one per_rank_args entry per rank"})
                continue
            shared = problem.generate_test_case(ws, pattern, 32, seed=0)["shared_args"]
            ref = _emulate(_BASELINE_FN, pra, shared, ws)
            if any(not _torch.isfinite(r).all() for r in ref):
                report.append({"case": i, "status": "invalid", "why": "baseline output not finite"})
                continue
        except Exception:
            report.append({"case": i, "status": "invalid", "why": traceback.format_exc()[-300:]})
            continue
        try:
            out = _emulate(fn, pra, shared, ws)
        except Exception:
            n_fail += 1
            report.append({"case": i, "world_size": ws, "status": "crash",
                           "why": traceback.format_exc()[-400:]})
            continue
        bad = None
        for rank, (o, r) in enumerate(zip(out, ref)):
            if o.shape != r.shape:
                bad = {"rank": rank, "why": f"shape {tuple(o.shape)} != {tuple(r.shape)}"}
                break
            err = (o.double() - r.double()).abs()
            tol = 1e-3 + 1e-3 * r.double().abs()
            if not bool((err <= tol).all()):
                j = int((err - tol).argmax())
                bad = {"rank": rank, "index": j, "got": float(o.flatten()[j]),
                       "expected": float(r.flatten()[j]), "max_abs_err": float(err.max())}
                break
        if bad:
            n_fail += 1
            report.append({"case": i, "world_size": ws, "status": "mismatch", **bad})
        else:
            report.append({"case": i, "world_size": ws, "status": "pass"})
    n_valid = sum(r["status"] != "invalid" for r in report)
    return {"ok": n_fail == 0 and n_valid > 0, "n_cases": len(report), "n_valid": n_valid,
            "n_fail": n_fail, "cases": report}


print(f"[score_service] ready for {PROBLEM}/{PATTERN}/nn={NUM_NODES} "
      f"gate={GATE_MODE}", file=sys.stderr, flush=True)

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
    except Exception:
        sys.stdout.write(json.dumps({"ok": False, "error": "bad json"}) + "\n")
        sys.stdout.flush()
        continue
    if req.get("cmd") == "quit":
        break
    code = req.get("code", "")
    if req.get("cmd") == "adversarial":
        with contextlib.redirect_stdout(sys.stderr):
            signal.alarm(SCORE_TIMEOUT_S)
            try:
                out = _adversarial(code, req.get("tests", ""))
            except _Timeout:
                out = {"ok": False, "error": f"timeout after {SCORE_TIMEOUT_S}s"}
            except Exception:
                out = {"ok": False, "error": traceback.format_exc()[-500:]}
            finally:
                signal.alarm(0)
        sys.stdout.write(json.dumps(out) + "\n")
        sys.stdout.flush()
        continue
    with contextlib.redirect_stdout(sys.stderr):
        signal.alarm(SCORE_TIMEOUT_S)
        try:
            fn = te._sandbox_exec(code, is_nki=False)
            if fn is None:
                out = {"ok": False, "error": "sandbox_exec returned None"}
            else:
                passed, details = test_xla_candidate_generic(
                    problem, fn, num_nodes=NUM_NODES,
                    unsupported_primitives=unsupported)
                if not passed:
                    out = {"ok": False,
                           "error": f"correctness fail: {str(details)[:200]}"}
                elif GATE_MODE == "fp32_bf16":
                    bf16_ok, bf16_details = test_xla_candidate_bf16(
                        problem, fn, num_nodes=NUM_NODES,
                        unsupported_primitives=unsupported)
                    if not bf16_ok:
                        out = {"ok": False,
                               "error": f"bf16 fail: {str(bf16_details)[:200]}"}
                    else:
                        out = None
                else:
                    out = None
                if out is None:
                    bench = benchmark_xla_candidate_generic(
                        problem, fn, topology, send_counts, world,
                        num_nodes=NUM_NODES, **BENCH_KW)
                    sim_us = float(bench.get("sim_time_us", 0))
                    n_ag = int(bench.get("num_all_gather", 0))
                    n_ar = int(bench.get("num_all_reduce", 0))
                    n_cp = int(bench.get("num_collective_permute", 0))
                    n_rs = int(bench.get("num_reduce_scatter", 0) or 0)
                    n_coll = n_ag + n_ar + n_cp + n_rs
                    # SYMMETRIC scorer-artifact guard (applies to BOTH
                    # pipelines identically): every problem in this study
                    # requires genuine cross-rank communication, so a
                    # CORRECT candidate cannot cost below the single-
                    # collective floor (~5160us). The known
                    # reduce_scatter+all_gather pattern is mis-traced by the
                    # cost model to sim_time_us ~= 0 with zeroed op/collective
                    # counts -- a scorer bug, not a real optimum. Left
                    # unguarded it hands a spurious win to whichever controller
                    # stumbles into it. Reject anything under a conservative
                    # 1000us physical floor rather than let it win. (No
                    # legitimate candidate here lands there.)
                    if sim_us < 1000.0:
                        out = {"ok": False,
                               "error": (f"scorer artifact: sim={sim_us:.1f}us "
                                         f"below physical floor with n_coll="
                                         f"{n_coll}; rejected symmetrically")}
                    else:
                        out = {"ok": True, "sim_time_us": sim_us,
                               "num_ops": int(bench.get("local_ops", 0) or 0),
                               "num_all_gather": n_ag, "num_all_reduce": n_ar,
                               "num_collective_permute": n_cp,
                               "num_reduce_scatter": n_rs}
        except _Timeout:
            out = {"ok": False, "error": f"timeout after {SCORE_TIMEOUT_S}s"}
        except Exception:
            out = {"ok": False, "error": traceback.format_exc()[-500:]}
        finally:
            signal.alarm(0)
    sys.stdout.write(json.dumps(out) + "\n")
    sys.stdout.flush()

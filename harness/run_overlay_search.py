"""OverlayCCL (strategy-enumeration) driver against the symmetric scorer.

Faithful to search/strategy_enumerate_phase3.py's search shape:
  1 enumerate (K=5 structural strategies)
  -> implement each (K calls)
  -> sim-rank valid ones, take top-2
  -> refine each top-2 for R rounds with sim-score + dominant-term feedback.

Correctness+sim scoring goes through score_service.py (GATE_MODE-controlled),
the SAME service the SorcarCCL driver uses, so both controllers face the
identical correctness gate. Uses the verbatim ENUMERATION/IMPLEMENT/REFINE
prompts and _parse_strategies/_extract_code from the vendored OverlayCCL code
(overlayccl_core/search/strategy_enumerate_phase3.py). Model calls go through the
same budget-capped client as the SorcarCCL driver (sorcar_agent/llm.py); the
current Anthropic SDK no longer accepts a sampling temperature, so every call uses
the API default (1.0) where the original used 0.8 for enumeration and 1.0 otherwise.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
import common  # noqa: E402
sys.path.insert(0, common.CORE)

from search.strategy_enumerate_phase3 import (  # noqa: E402
    ENUMERATION_PROMPT, IMPLEMENT_PROMPT, REFINE_PROMPT_HEADER,
    _parse_strategies, _extract_code,
)
from sorcar_agent.llm import LLM, BudgetExceeded, DEFAULT_MODEL, text_of  # noqa: E402

LLM_CLIENT = None


def _invoke_anthropic(prompt, model=None, temperature=None, max_tokens=4000):
    """Single-turn call with the original signature (model/temperature ignored)."""
    resp = LLM_CLIENT.create("overlay", [], [{"role": "user", "content": prompt}],
                             max_tokens=max_tokens)
    return text_of(resp)


def start_scorer(problem, pattern, num_nodes, gate_mode):
    return common.start_scorer(problem, pattern, num_nodes, gate_mode)


def score(p, code):
    return common.score(p, code)


def get_meta(problem):
    return common.problem_meta(problem)


MODEL = "sonnet"  # label passed through to the verbatim call sites; see --model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--pattern", default="moe")
    ap.add_argument("--num-nodes", type=int, default=7)
    ap.add_argument("--gate", default="fp32", choices=["fp32", "fp32_bf16"])
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--seed", type=int, default=100, help="label of this repeated run")
    ap.add_argument("--model", default=os.environ.get("SORCAR_MODEL", DEFAULT_MODEL))
    ap.add_argument("--max-budget", type=float, default=5.0, help="USD cap for this run")
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    global LLM_CLIENT
    LLM_CLIENT = LLM(args.model, args.max_budget,
                     log_path=os.path.join(args.output_dir, "llm_calls.jsonl"))

    meta = get_meta(args.problem)
    world = args.num_nodes * 32
    ref_block = "\n\n".join(f"### {n}:\n```python\n{c}\n```"
                            for n, c in meta["templates"].items())
    hints = meta.get("hints") or "(use only xm collectives; minimize dispatches)"

    p = start_scorer(args.problem, args.pattern, args.num_nodes, args.gate)
    base_code = next(iter(meta["templates"].values()))
    base_sc = score(p, base_code)
    base = base_sc.get("sim_time_us")

    log = {"pipeline": "overlay", "problem": args.problem, "gate": args.gate,
           "baseline_sim": base, "strategies": [], "candidates": [],
           "n_llm_calls": 0, "final_sim": None, "final_code": base_code}

    # Stage 1: enumerate K strategies.
    enum_prompt = ENUMERATION_PROMPT.format(
        world_size=world, display_name=meta["display_name"],
        signature=meta["signature"], signature_doc=meta["signature_doc"],
        reference_implementations=ref_block, optimization_hints=hints, k=args.k)
    enum_resp = _invoke_anthropic(enum_prompt, model=MODEL, temperature=0.8,
                                  max_tokens=4000)
    log["n_llm_calls"] += 1
    strategies = _parse_strategies(enum_resp, args.k)
    log["strategies"] = [{"name": n, "desc": d} for n, d in strategies]

    # Stage 2: implement each strategy, score under the fair gate.
    cands = []
    for name, desc in strategies:
        ip = IMPLEMENT_PROMPT.format(
            display_name=meta["display_name"], strategy_name=name,
            strategy_description=desc, signature=meta["signature"],
            signature_doc=meta["signature_doc"], optimization_hints=hints,
            reference_implementations=ref_block,
            evolved_fn_name=meta["evolved_fn_name"])
        resp = _invoke_anthropic(ip, model=MODEL, temperature=1.0, max_tokens=4000)
        log["n_llm_calls"] += 1
        code = _extract_code(resp)
        sc = score(p, code) if code else {"ok": False, "error": "no code"}
        sim = sc.get("sim_time_us") if sc.get("ok") else None
        cands.append({"name": name, "code": code, "sim": sim,
                      "ok": bool(sc.get("ok"))})
        log["candidates"].append({"stage": "impl", "name": name, "sim": sim,
                                  "ok": bool(sc.get("ok")),
                                  "err": None if sc.get("ok") else str(sc.get("error"))[:120]})

    # Stage 3: refine top-2 valid by sim.
    valid = [c for c in cands if c["ok"] and c["sim"] is not None]
    valid.sort(key=lambda c: c["sim"])
    top2 = valid[:2]
    for c in top2:
        cur_code, cur_sim = c["code"], c["sim"]
        for rnd in range(args.rounds):
            rp = REFINE_PROMPT_HEADER.format(
                display_name=meta["display_name"], current_code=cur_code,
                sim_us=cur_sim, num_collective_permute="?", num_all_gather="?",
                num_all_reduce="?", local_ops="?",
                dominant_term="collective dispatch / local op count",
                breakdown_text="(reduce the dominant cost term)", history="")
            resp = _invoke_anthropic(rp, model=MODEL, temperature=1.0, max_tokens=4000)
            log["n_llm_calls"] += 1
            nc = _extract_code(resp)
            if not nc:
                continue
            sc = score(p, nc)
            if sc.get("ok") and sc.get("sim_time_us") is not None:
                ns = sc["sim_time_us"]
                log["candidates"].append({"stage": f"refine:{c['name']}",
                                          "round": rnd + 1, "sim": ns})
                if ns < cur_sim:
                    cur_code, cur_sim = nc, ns
        c["refined_sim"] = cur_sim
        c["refined_code"] = cur_code

    # Pick overall best VALID candidate; if none valid, fall back to baseline.
    finals = [(c.get("refined_sim", c["sim"]), c.get("refined_code", c["code"]))
              for c in top2]
    if finals:
        finals.sort(key=lambda t: t[0])
        log["final_sim"], log["final_code"] = finals[0]
    else:
        # No valid candidate survived the gate -> ship baseline (real fallback).
        log["final_sim"], log["final_code"] = base, base_code
        log["fell_back_to_baseline"] = True

    common.stop_scorer(p)
    log.update(seed=args.seed, model=args.model, usd=round(LLM_CLIENT.spent, 4),
               tokens=LLM_CLIENT.tokens)

    with open(os.path.join(args.output_dir, "overlay.json"), "w") as f:
        json.dump(log, f, indent=2)
    with open(os.path.join(args.output_dir, "best_code.py"), "w") as f:
        f.write(log["final_code"])
    print(json.dumps({"pipeline": "overlay", "problem": args.problem,
                      "gate": args.gate, "baseline": base,
                      "n_strategies": len(strategies),
                      "n_llm_calls": log["n_llm_calls"],
                      "impl_sims": [c["sim"] for c in cands],
                      "final_sim": log["final_sim"],
                      "fell_back": log.get("fell_back_to_baseline", False)},
                     indent=2))


if __name__ == "__main__":
    main()

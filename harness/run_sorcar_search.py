#!/usr/bin/env python3
"""SorcarCCL search driver: runs the standalone research loop (sorcar_agent/) on one
problem against the symmetric scorer (harness/score_service.py), the same correctness
gate and simulator the OverlayCCL driver uses.

Writes <output-dir>/{summary.json, best_code.py, ledger.jsonl, llm_calls.jsonl}.

Credentials: ANTHROPIC_API_KEY (or SORCAR_LLM_BACKEND=bedrock with AWS credentials).
Optional global spend cap shared by parallel runs:
    SORCAR_SPEND_LEDGER=/path/spend.json SORCAR_SPEND_CAP_USD=30

Example:
    python3 harness/run_sorcar_search.py --problem moe_coverage_1 --seed 100 \\
        --output-dir runs/moe_coverage_1/sorcar_s100
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

import common  # noqa: E402
from sorcar_agent import LLM, ResearchLoop, STAGES, DEFAULT_MODEL  # noqa: E402


class Scorer:
    """Adapter that exposes the scorer service to the research loop."""

    def __init__(self, problem: str, pattern: str, num_nodes: int, gate: str):
        self.p = common.start_scorer(problem, pattern, num_nodes, gate)

    def score(self, code: str) -> dict:
        """Correctness gate + simulator."""
        return common.score(self.p, code)

    def adversarial(self, code: str, tests: str) -> dict:
        """Run make_cases-generated inputs; compare candidate with the baseline."""
        return common.adversarial(self.p, code, tests)

    def close(self) -> None:
        """Stop the scorer process."""
        common.stop_scorer(self.p)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True)
    ap.add_argument("--seed", type=int, default=100,
                    help="label of this repeated run (the search is stochastic through the model)")
    ap.add_argument("--pattern", default="moe")
    ap.add_argument("--num-nodes", type=int, default=7)
    ap.add_argument("--gate", default="fp32", choices=["fp32", "fp32_bf16"])
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model", default=os.environ.get("SORCAR_MODEL", DEFAULT_MODEL))
    ap.add_argument("--max-budget", type=float, default=5.0, help="USD cap for this run")
    ap.add_argument("--max-rounds", type=int, default=8)
    ap.add_argument("--ideas", type=int, default=4, help="ideas proposed per round")
    ap.add_argument("--patience", type=int, default=2,
                    help="stop after this many rounds without improvement")
    ap.add_argument("--max-repairs", type=int, default=2)
    ap.add_argument("--target-score", type=float, default=None,
                    help="stop once sim_time_us <= this value")
    ap.add_argument("--disable", default="",
                    help=f"comma-separated stages to switch off (ablation): {','.join(STAGES)}")
    args = ap.parse_args()

    disable = {s for s in args.disable.split(",") if s}
    if disable - set(STAGES):
        ap.error(f"unknown stage(s) {sorted(disable - set(STAGES))}; choose from {STAGES}")
    os.makedirs(args.output_dir, exist_ok=True)
    meta = common.problem_meta(args.problem)
    scorer = Scorer(args.problem, args.pattern, args.num_nodes, args.gate)
    llm = LLM(args.model, args.max_budget, log_path=os.path.join(args.output_dir, "llm_calls.jsonl"))
    try:
        loop = ResearchLoop(meta, scorer, llm, args.output_dir, common.WORLD,
                            k_ideas=args.ideas, max_rounds=args.max_rounds,
                            patience=args.patience, max_repairs=args.max_repairs,
                            target_sim=args.target_score, disable=disable)
        summary = loop.run()
    finally:
        scorer.close()
    summary.update(seed=args.seed, gate=args.gate)
    with open(os.path.join(args.output_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

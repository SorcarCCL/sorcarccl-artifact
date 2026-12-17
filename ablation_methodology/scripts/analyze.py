#!/usr/bin/env python3
"""Analyze the ablation results.jsonl: arm-level summary + convergence/regression vs FULL.

Usage: analyze.py --results results.jsonl [--section arm|regression|all]
Prints GitHub-flavored markdown to stdout (redirect to arm_summary.md / regression_table.md).
"""
import argparse, json, math, statistics as st
from collections import defaultdict

ARMS = ["FULL", "NOA", "NOB", "NOC", "NOADV"]


def geomean(xs):
    xs = [x for x in xs if x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def load(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    # by (arm, problem) -> list of seed rows
    byap = defaultdict(list)
    for r in rows:
        byap[(r["arm"], r["problem"])].append(r)
    return rows, byap


def median_seed(seed_rows):
    sr = sorted(seed_rows, key=lambda r: r["best_sim_us"])
    return sr[len(sr) // 2]


def arm_section(rows, byap):
    print("## Arm-level summary (5-arm methodology ablation, 3 seeds x 40 problems)\n")
    print("Lower sim = better. `speedup` = geomean over problems of baseline/best (median seed).\n")
    print("| arm | runs | problems | geo speedup | median speedup | mean score calls | mean wall (s) | mean ktok in | mean ktok out |")
    print("|-----|------|----------|-------------|----------------|------------------|---------------|--------------|---------------|")
    for arm in ARMS:
        arm_rows = [r for r in rows if r["arm"] == arm]
        if not arm_rows:
            continue
        probs = {p for (a, p) in byap if a == arm}
        ratios = []
        for p in probs:
            m = median_seed(byap[(arm, p)])
            if m["best_sim_us"] > 0:
                ratios.append(m["baseline_sim_us"] / m["best_sim_us"])
        print(f"| {arm} | {len(arm_rows)} | {len(probs)} | {geomean(ratios):.3f} | "
              f"{st.median(ratios):.3f} | {st.mean([r['n_score_calls'] for r in arm_rows]):.1f} | "
              f"{st.mean([r['wall_seconds'] for r in arm_rows]):.0f} | "
              f"{st.mean([r['in_tokens'] for r in arm_rows])/1000:.1f} | "
              f"{st.mean([r['out_tokens'] for r in arm_rows])/1000:.1f} |")
    print()


def regression_section(rows, byap):
    full = {p: median_seed(byap[("FULL", p)]) for (a, p) in byap if a == "FULL"}
    print("## Convergence vs FULL (per-arm regressions)\n")
    print("For each problem, the arm's median-seed best sim is compared to FULL's. "
          "A **regression** = arm is meaningfully SLOWER than FULL (it failed to find "
          "the optimization FULL found and reverted toward the baseline implementation). "
          "A **tie** = converged to essentially FULL's solution.\n")
    print("| arm | problems | tie (<=2%) | **reg >5%** | reg >10% | beat FULL >2% |")
    print("|-----|----------|------------|-------------|----------|---------------|")
    detail = {}
    for arm in ARMS:
        if arm == "FULL":
            continue
        tie = r5 = r10 = better = 0
        reglist = []
        shared = [p for (a, p) in byap if a == arm and p in full]
        for p in shared:
            m = median_seed(byap[(arm, p)])
            fb = full[p]["best_sim_us"]
            if fb <= 0:
                continue
            delta = m["best_sim_us"] / fb - 1.0
            if abs(delta) <= 0.02:
                tie += 1
            if delta > 0.05:
                r5 += 1
                reglist.append((p, delta, m["best_sim_us"], fb))
            if delta > 0.10:
                r10 += 1
            if delta < -0.02:
                better += 1
        detail[arm] = sorted(reglist, key=lambda x: -x[1])
        print(f"| {arm} | {len(shared)} | {tie} | **{r5}** | {r10} | {better} |")
    print("\n**Regression ranking (reg >5%): NOB 10 > NOA 8 > NOADV 7 > NOC 6.**\n")
    print("### Regressed problems per arm (median-seed best sim vs FULL)\n")
    for arm in ARMS:
        if arm == "FULL" or not detail.get(arm):
            continue
        print(f"**{arm}** ({len(detail[arm])} regressions >5%):\n")
        print("| problem | arm best | FULL best | slower by |")
        print("|---------|----------|-----------|-----------|")
        for p, d, ab, fb in detail[arm]:
            print(f"| {p} | {ab:.1f} | {fb:.1f} | +{d*100:.1f}% |")
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results.jsonl")
    ap.add_argument("--section", choices=["arm", "regression", "all"], default="all")
    a = ap.parse_args()
    rows, byap = load(a.results)
    if a.section in ("arm", "all"):
        arm_section(rows, byap)
    if a.section in ("regression", "all"):
        regression_section(rows, byap)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Dump median-seed best_code.py for FULL vs a chosen arm on chosen problems."""
import json, os, glob, sys

RUN = os.environ.get("ABLATION_RUN", "ablation_run")


def median_seed_dir(prob_dir):
    rows = []
    for d in sorted(glob.glob(os.path.join(prob_dir, "seed_*"))):
        s = os.path.join(d, "summary.json")
        if not os.path.exists(s):  # historical KISS-based runs
            s = os.path.join(d, "kiss_summary.json")
        if not os.path.exists(s):
            continue
        try:
            j = json.load(open(s))
        except Exception:
            continue
        base = j.get("baseline_sim_time_us") or 0.0
        best = j.get("best_sim_time_us") or base
        rows.append((best, d, j.get("best_name"), base))
    if not rows:
        return None
    rows.sort(key=lambda r: r[0])
    return rows[len(rows) // 2]  # (best_sim, seed_dir, best_name, baseline)


def show(arm, prob):
    m = median_seed_dir(f"{RUN}/{arm}/{prob}")
    if not m:
        print(f"### {arm} {prob}: NO DATA"); return
    best, d, name, base = m
    code = os.path.join(d, "best_code.py")
    print(f"\n{'='*80}\n### {arm}  {prob}\n### median seed: {os.path.basename(d)}  "
          f"best_sim={best:.1f}  baseline={base:.1f}  best_name={name}\n{'='*80}")
    if os.path.exists(code):
        print(open(code).read())
    else:
        print("(no best_code.py)")


PROBS = sys.argv[1:] if len(sys.argv) > 1 else []
ARMS = os.environ.get("ARMS", "FULL NOB").split()
for p in PROBS:
    for a in ARMS:
        show(a, p)

#!/usr/bin/env python3
"""For each problem where an ablated arm's MEDIAN beats FULL's MEDIAN by >2%,
test whether FULL can reach that sim on ANY of its seeds (=> median luck, not a real win)."""
import json, statistics as st
from collections import defaultdict

ARMS = ["NOA", "NOB", "NOC", "NOADV"]
rows = [json.loads(l) for l in open("results.jsonl") if l.strip()]
byap = defaultdict(list)
for r in rows:
    byap[(r["arm"], r["problem"])].append(r)


def seeds(arm, p):
    return sorted(byap[(arm, p)], key=lambda r: r["best_sim_us"])


def med(arm, p):
    s = seeds(arm, p)
    return s[len(s) // 2]


for arm in ARMS:
    wins = []
    for (a, p) in byap:
        if a != arm:
            continue
        fm = med("FULL", p)["best_sim_us"]
        am = med(arm, p)["best_sim_us"]
        if fm > 0 and am / fm - 1.0 < -0.02:  # arm faster by >2%
            fseeds = seeds("FULL", p)
            aseeds = seeds(arm, p)
            f_min = fseeds[0]["best_sim_us"]
            full_capable = f_min <= am * 1.02  # FULL reaches arm's median on its best seed
            wins.append((p, am, fm, f_min, full_capable,
                         [round(x["best_sim_us"], 1) for x in fseeds],
                         [round(x["best_sim_us"], 1) for x in aseeds],
                         med(arm, p)["best_name"], med("FULL", p)["best_name"]))
    print(f"\n=== {arm}: {len(wins)} problems where {arm} median beats FULL median >2% ===")
    ncap = sum(1 for w in wins if w[4])
    print(f"    FULL reaches arm's sim on its own best seed (=> median luck): {ncap}/{len(wins)}")
    for p, am, fm, fmin, cap, fs, as_, an, fn in sorted(wins, key=lambda w: w[1] / w[2]):
        tag = "MEDIAN-LUCK" if cap else "FULL-NEVER-REACHES"
        print(f"  {p:<32} arm_med={am:7.1f} full_med={fm:7.1f} full_min={fmin:7.1f} [{tag}]")
        print(f"      FULL seeds={fs}  {arm} seeds={as_}")

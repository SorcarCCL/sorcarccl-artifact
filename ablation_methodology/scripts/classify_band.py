#!/usr/bin/env python3
"""Symmetric +/-band classification of each ablated arm vs FULL (median seed).
Usage: classify_band.py [--results results.jsonl] [--band 0.20]
  tie  = arm within +/-band of FULL     WIN = arm >band faster     LOSE = arm >band slower
  net  = LOSE - WIN  (the noise-symmetric signal; positive => arm worse than FULL)
"""
import argparse, json
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="results.jsonl")
ap.add_argument("--band", type=float, default=0.20)
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.results) if l.strip()]
byap = defaultdict(list)
for r in rows:
    byap[(r["arm"], r["problem"])].append(r)


def med(arm, p):
    s = sorted(byap[(arm, p)], key=lambda r: r["best_sim_us"])
    return s[len(s) // 2]["best_sim_us"]


T = a.band
print("symmetric +/-%d%% band: tie=within band, WIN=arm >%d%% faster than FULL, LOSE=arm >%d%% slower"
      % (T * 100, T * 100, T * 100))
print("%-6s %4s %4s %4s %14s" % ("arm", "tie", "WIN", "LOSE", "net(LOSE-WIN)"))
res = {}
for arm in ["NOB", "NOA", "NOADV", "NOC"]:
    tie = win = lose = 0
    for (aa, p) in byap:
        if aa != arm:
            continue
        fm = med("FULL", p)
        am = med(arm, p)
        if fm <= 0:
            continue
        d = am / fm - 1.0
        if d > T:
            lose += 1
        elif d < -T:
            win += 1
        else:
            tie += 1
    res[arm] = (tie, win, lose, lose - win)
    print("%-6s %4d %4d %4d %14d" % (arm, tie, win, lose, lose - win))
order = sorted(res.items(), key=lambda kv: -kv[1][3])
print("\nnet-of-noise ranking (most load-bearing first): "
      + " > ".join("%s(%+d)" % (k, v[3]) for k, v in order))

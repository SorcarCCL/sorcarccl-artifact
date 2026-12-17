#!/usr/bin/env python3
"""Nine-seed confirmation statistics and median-seed selection.

A SorcarCCL win on a problem is confirmed when, over the seeds of both controllers,
  * the best-of-N ratio  min(OverlayCCL sims) / min(SorcarCCL sims) >= 1.05,
  * a one-sided Mann-Whitney U test (SorcarCCL smaller) gives p < 0.05, and
  * the bootstrap 95% CI of median(OverlayCCL) / median(SorcarCCL) has lower bound > 1.0.
The median-sim seed of each controller is the candidate taken to hardware.

Two modes:

  --search-tree DIR   read search output written by run_sorcar_search.py /
                      run_overlay_search.py, laid out as
                      DIR/<problem>/{sorcar,overlay}_s<seed>/{summary.json|overlay.json, best_code.py};
                      print the statistics and, with --write-results OUT, write
                      OUT/<family>/<problem>/{sorcar,overlay}/{seed_<seed>.py, median.py} + manifest.json

  --from-results      recompute the statistics from results/rescored.json (written by
                      rescore_results.py from the committed candidates) and compare them with
                      the committed results/<family>/<problem>/manifest.json files
"""
import argparse
import glob
import json
import math
import os
import shutil
import sys
from collections import Counter
from statistics import median

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

PROMOTE = 1.05


def mannwhitney_p(a: list, b: list):
    """One-sided Mann-Whitney U p-value that `a` is stochastically smaller than `b`
    (normal approximation with tie correction), rounded to 4 places."""
    n1, n2 = len(a), len(b)
    if not n1 or not n2:
        return None
    allv = sorted([(v, 0) for v in a] + [(v, 1) for v in b])
    ranks, i = [0.0] * len(allv), 0
    while i < len(allv):
        j = i
        while j + 1 < len(allv) and allv[j + 1][0] == allv[i][0]:
            j += 1
        for k in range(i, j + 1):
            ranks[k] = (i + j) / 2.0 + 1.0
        i = j + 1
    u1 = sum(r for r, (_, g) in zip(ranks, allv) if g == 0) - n1 * (n1 + 1) / 2.0
    n = n1 + n2
    tie = sum(t ** 3 - t for t in Counter(v for v, _ in allv).values())
    sigma = ((n1 * n2 / 12.0) * ((n + 1) - tie / (n * (n - 1)))) ** 0.5 if n > 1 else 0.0
    if sigma == 0:
        return None
    z = (u1 - n1 * n2 / 2.0) / sigma
    return round(0.5 * math.erfc(-z / math.sqrt(2)), 4)


def bootstrap_ci(ov: list, ks: list, iters: int = 2000):
    """Bootstrap 95% CI of median(ov)/median(ks) with a fixed-seed LCG (high bits)."""
    if not ov or not ks:
        return None, None
    seed = 12345

    def rnd(n):
        nonlocal seed
        seed = (1103515245 * seed + 12345) & 0x7FFFFFFF
        return (seed >> 16) % n
    ratios = []
    for _ in range(iters):
        bo = [ov[rnd(len(ov))] for _ in range(len(ov))]
        bk = [ks[rnd(len(ks))] for _ in range(len(ks))]
        if median(bk) > 0:
            ratios.append(median(bo) / median(bk))
    ratios.sort()
    return round(ratios[int(0.025 * len(ratios))], 4), round(ratios[int(0.975 * len(ratios))], 4)


def median_seed(seed_sims: dict):
    """Return the seed whose sim is closest to the median (lower sim on ties)."""
    if not seed_sims:
        return None
    m = median(seed_sims.values())
    return min(seed_sims, key=lambda s: (abs(seed_sims[s] - m), seed_sims[s], s))


def stats(ks: dict, ov: dict) -> dict:
    """Confirmation statistics for one problem from per-seed sims {seed: sim}."""
    k, o = list(ks.values()), list(ov.values())
    best = round(min(o) / min(k), 3) if (k and o) else None
    med = round(median(o) / median(k), 3) if (k and o) else None
    p = mannwhitney_p(k, o)
    lo, hi = bootstrap_ci(o, k)
    return {"n_sorcar": len(k), "n_overlay": len(o), "best_ratio": best, "median_ratio": med,
            "mannwhitney_p": p, "ci95": [lo, hi],
            "confirmed": bool(best and best >= PROMOTE and p is not None and p < 0.05
                              and lo is not None and lo > 1.0),
            "sorcar_median_seed": median_seed(ks), "overlay_median_seed": median_seed(ov)}


def _read_tree(tree: str, problem: str):
    out = {"sorcar": {}, "overlay": {}}
    for side, fname, key in (("sorcar", "summary.json", "best_sim_time_us"),
                             ("overlay", "overlay.json", "final_sim")):
        for d in sorted(glob.glob(os.path.join(tree, problem, f"{side}_s*"))):
            f = os.path.join(d, fname)
            if os.path.exists(f) and os.path.exists(os.path.join(d, "best_code.py")):
                sim = json.load(open(f)).get(key)
                if isinstance(sim, (int, float)):
                    out[side][int(d.rsplit("_s", 1)[1])] = (float(sim), os.path.join(d, "best_code.py"))
    return out


def from_tree(tree: str, write_to: str | None) -> None:
    """Statistics (and optionally a results/ tree) from search output."""
    probs = sorted(d for d in os.listdir(tree) if os.path.isdir(os.path.join(tree, d)))
    for prob in probs:
        runs = _read_tree(tree, prob)
        ks = {s: v[0] for s, v in runs["sorcar"].items()}
        ov = {s: v[0] for s, v in runs["overlay"].items()}
        st = stats(ks, ov) if (ks and ov) else {}
        print(f"{prob:22s} sorcar n={len(ks)} overlay n={len(ov)} " + (
            f"best={st['best_ratio']} median={st['median_ratio']} p={st['mannwhitney_p']} "
            f"ci={st['ci95']} confirmed={st['confirmed']}" if st else "(needs both controllers)"))
        if write_to and st:
            pdir = os.path.join(write_to, common.problem_family(prob), prob)
            for side, sims in (("sorcar", runs["sorcar"]), ("overlay", runs["overlay"])):
                os.makedirs(os.path.join(pdir, side), exist_ok=True)
                for seed, (_, code) in sims.items():
                    shutil.copy2(code, os.path.join(pdir, side, f"seed_{seed}.py"))
                shutil.copy2(sims[st[f"{side}_median_seed"]][1], os.path.join(pdir, side, "median.py"))
            with open(os.path.join(pdir, "manifest.json"), "w") as f:
                json.dump({"prob": prob, "sorcar_sims": ks, "overlay_sims": ov, **st}, f, indent=2)


def from_results() -> int:
    """Recompute committed manifests' statistics from results/rescored.json."""
    res = json.load(open(os.path.join(common.REPO, "results", "rescored.json")))
    n_bad = 0
    print(f"{'problem':22s} {'best':>6s} {'median':>7s} {'p':>7s}  {'ci95':17s} median seeds (ks/ov)  check")
    for row in common.problem_table():
        n = row["name"]
        r = res[n]
        ks = {int(s): v["sim_time_us"] for s, v in r["sorcar"]["seeds"].items() if v.get("ok")}
        ov = {int(s): v["sim_time_us"] for s, v in r["overlay"]["seeds"].items() if v.get("ok")}
        st = stats(ks, ov)
        man = json.load(open(os.path.join(common.REPO, "results", row["family"], n, "manifest.json")))
        diffs = []
        for mine, theirs in (("best_ratio", "best"), ("median_ratio", "med"), ("mannwhitney_p", "p")):
            if man.get(theirs) is not None and abs(st[mine] - man[theirs]) > 6e-4:
                diffs.append(f"{theirs} {man[theirs]} vs {st[mine]}")
        if man.get("ci") and any(abs(a - b) > 6e-4 for a, b in zip(st["ci95"], man["ci"])):
            diffs.append(f"ci {man['ci']} vs {st['ci95']}")
        for side, key in (("sorcar", "sorcar_median_seed"), ("overlay", "overlay_median_seed")):
            seeds = {int(s): v["sim_time_us"] for s, v in r[side]["seeds"].items()}
            if man.get(key) is not None and abs(seeds[man[key]] - seeds[st[key]]) > 0.05:
                diffs.append(f"{side} median.py is seed {man[key]} (sim {seeds[man[key]]:.1f}), "
                             f"median of nine is {seeds[st[key]]:.1f}")
        n_bad += bool(diffs) or not st["confirmed"]
        print(f"{n:22s} {st['best_ratio']:6.3f} {st['median_ratio']:7.3f} {st['mannwhitney_p']:7.4f}  "
              f"[{st['ci95'][0]:.3f}, {st['ci95'][1]:.3f}]  {st['sorcar_median_seed']}/{st['overlay_median_seed']}"
              f"{'' if st['confirmed'] else '  NOT CONFIRMED'}  {'; '.join(diffs) or 'ok'}")
    print(f"\n{n_bad} problem(s) with a difference from the committed manifests")
    return 1 if n_bad else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--search-tree")
    g.add_argument("--from-results", action="store_true")
    ap.add_argument("--write-results", default=None)
    a = ap.parse_args()
    if a.from_results:
        return from_results()
    from_tree(a.search_tree, a.write_results)
    return 0


if __name__ == "__main__":
    sys.exit(main())

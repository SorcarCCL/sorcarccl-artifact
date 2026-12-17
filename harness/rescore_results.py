#!/usr/bin/env python3
"""Re-score every committed candidate under results/ with the vendored simulator.

For each of the 40 problems this scores the baseline, all nine SorcarCCL and nine
OverlayCCL seed candidates, and both median-seed candidates through the same
correctness gate + simulator the searches used (harness/score_service.py), then
checks the result against the committed data:

  * each median.py reproduces the median-seed simulator time in data/paper40_full.json;
  * the nine per-seed times of each controller reproduce the per-seed times recorded
    in results/<family>/<problem>/manifest.json, where present (compared as multisets,
    since the manifests list them in the order the search jobs finished).

CPU only; no cluster or API access. Writes results/rescored.json.

Usage:  python3 harness/rescore_results.py [--problems a,b,...] [--workers 6]
"""
import argparse
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

TOL_US = 0.05  # simulator output is deterministic; allow float formatting noise only


def rescore_problem(name: str) -> dict:
    """Score baseline + every committed candidate of one problem."""
    fam = common.problem_family(name)
    pdir = os.path.join(common.REPO, "results", fam, name)
    meta = common.problem_meta(name)
    p = common.start_scorer(name)
    try:
        out = {"family": fam, "baseline": common.score(p, next(iter(meta["templates"].values())))}
        for side in ("sorcar", "overlay"):
            seeds = {}
            for f in sorted(glob.glob(os.path.join(pdir, side, "seed_*.py"))):
                seed = int(os.path.basename(f)[5:-3])
                seeds[seed] = common.score(p, open(f).read())
            out[side] = {"seeds": seeds,
                         "median": common.score(p, open(os.path.join(pdir, side, "median.py")).read())}
    finally:
        common.stop_scorer(p)
    return out


def manifest_seed_sims() -> dict:
    """problem -> (sorcar per-seed sims, overlay per-seed sims) from the result manifests."""
    out = {}
    for path in glob.glob(os.path.join(common.REPO, "results", "F*", "*", "manifest.json")):
        m = json.load(open(path))
        if "sorcar_sims_by_seed" in m and "overlay_sims_by_seed" in m:
            out[m["prob"]] = (m["sorcar_sims_by_seed"], m["overlay_sims_by_seed"])
    return out


def _sim(r: dict):
    return r.get("sim_time_us") if r.get("ok") else None


def _same_multiset(a: list, b: list) -> bool:
    if len(a) != len(b):
        return False
    return all(abs(x - y) <= TOL_US for x, y in zip(sorted(a), sorted(b)))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", default="")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    names = [r["name"] for r in common.problem_table()]
    if args.problems:
        names = [n for n in args.problems.split(",") if n]
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        res = dict(zip(names, ex.map(rescore_problem, names)))

    paper40 = {r["prob"]: r for r in json.load(open(os.path.join(common.REPO, "data", "paper40_full.json")))}
    ledger = manifest_seed_sims()
    n_bad = 0
    print(f"{'problem':22s} {'baseline':>9s} {'ov_med':>9s} {'ks_med':>9s}  median-check  seed-check")
    for n in names:
        r = res[n]
        ov_med, ks_med = _sim(r["overlay"]["median"]), _sim(r["sorcar"]["median"])
        ref = paper40.get(n, {})
        if ref.get("ov_sim") is None or ref.get("ks_sim") is None:
            med_ok, med_msg = True, "n/a"  # no median-seed sim recorded (hardware-only row)
        else:
            med_ok = (ov_med is not None and ks_med is not None
                      and abs(ov_med - ref["ov_sim"]) <= TOL_US
                      and abs(ks_med - ref["ks_sim"]) <= TOL_US)
            med_msg = "ok" if med_ok else "MISMATCH"
        if n in ledger:
            ks_l, ov_l = ledger[n]
            ks_r = [_sim(x) for x in r["sorcar"]["seeds"].values()]
            ov_r = [_sim(x) for x in r["overlay"]["seeds"].values()]
            seed_ok = (None not in ks_r + ov_r and _same_multiset(ks_r, ks_l)
                       and _same_multiset(ov_r, ov_l))
            seed_msg = "ok" if seed_ok else "MISMATCH"
        else:
            seed_ok, seed_msg = True, "n/a (no per-seed times)"
        n_bad += (not med_ok) + (not seed_ok)
        print(f"{n:22s} {_sim(r['baseline']) or float('nan'):9.1f} {ov_med or float('nan'):9.1f} "
              f"{ks_med or float('nan'):9.1f}  {med_msg:12s}  {seed_msg}")
    with open(os.path.join(common.REPO, "results", "rescored.json"), "w") as f:
        json.dump(res, f, indent=1, sort_keys=True)
    print(f"\n{len(names)} problems re-scored; {n_bad} check(s) failed -> results/rescored.json")
    return 1 if n_bad else 0


if __name__ == "__main__":
    sys.exit(main())

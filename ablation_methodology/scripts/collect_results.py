#!/usr/bin/env python3
"""Collect the 5-arm ablation run tree into a single results.jsonl + per-arm median code.

Usage: collect_results.py --run <ablation_run dir> --out <artifact dir>
Emits:  <out>/results.jsonl                       (one row per arm x problem x seed)
        <out>/code/<ARM>/<problem>.py             (median-by-sim seed's best_code.py)
"""
import argparse, json, os, glob, shutil

ARMS = ["FULL", "NOA", "NOB", "NOC", "NOADV"]


def token_totals(run_dir):
    """Token totals of one run: llm_calls.jsonl (standalone loop) or tokens.jsonl
    (historical KISS-based runs)."""
    itok = otok = 0
    tl = os.path.join(run_dir, "llm_calls.jsonl")
    if os.path.exists(tl):
        for line in open(tl):
            r = json.loads(line)
            itok += r["input"] + r["cache_read"] + r["cache_write"]
            otok += r["output"]
        return itok, otok
    tl = os.path.join(run_dir, "tokens.jsonl")
    if os.path.exists(tl):
        for line in open(tl):
            try:
                r = json.loads(line)
                itok += int(r.get("input_tokens", 0)) + int(r.get("cache_read_input_tokens", 0)) + \
                        int(r.get("cache_creation_input_tokens", 0))
                otok += int(r.get("output_tokens", 0))
            except Exception:
                pass
    return itok, otok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.environ.get("ABLATION_RUN", "ablation_run"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = []
    for arm in ARMS:
        for pd in sorted(glob.glob(f"{a.run}/{arm}/*")):
            if not os.path.isdir(pd):
                continue
            prob = os.path.basename(pd)
            seed_rows = []
            for d in sorted(glob.glob(os.path.join(pd, "seed_*"))):
                s = os.path.join(d, "summary.json")
                if not os.path.exists(s):  # historical KISS-based runs
                    s = os.path.join(d, "kiss_summary.json")
                if not os.path.exists(s):
                    continue
                try:
                    j = json.load(open(s))
                except Exception:
                    continue
                itok, otok = token_totals(d)
                base = j.get("baseline_sim_time_us") or 0.0
                best = j.get("best_sim_time_us") or base
                row = dict(arm=arm, problem=prob,
                           seed=int(os.path.basename(d).split("_")[1]),
                           baseline_sim_us=base, best_sim_us=best,
                           best_name=j.get("best_name"),
                           n_score_calls=int(j.get("n_score_calls", 0) or 0),
                           wall_seconds=float(j.get("wall_seconds", 0) or 0),
                           in_tokens=itok, out_tokens=otok,
                           code_dir=d)
                seed_rows.append(row)
                rows.append(row)
            # copy the median-by-sim seed's code
            if seed_rows:
                sr = sorted(seed_rows, key=lambda r: r["best_sim_us"])
                med = sr[len(sr) // 2]
                src = os.path.join(med["code_dir"], "best_code.py")
                if os.path.exists(src):
                    dst_dir = os.path.join(a.out, "code", arm)
                    os.makedirs(dst_dir, exist_ok=True)
                    shutil.copyfile(src, os.path.join(dst_dir, prob + ".py"))
    # strip local code_dir before writing jsonl (keep it portable)
    with open(os.path.join(a.out, "results.jsonl"), "w") as f:
        for r in rows:
            r = {k: v for k, v in r.items() if k != "code_dir"}
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows to {a.out}/results.jsonl")


if __name__ == "__main__":
    main()

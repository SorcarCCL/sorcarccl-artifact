"""Shared helpers for the search drivers and the offline re-scoring tools.

Every candidate, from either controller, is scored by one long-running
`score_service.py` process per problem (same correctness gate, same simulator).
The OverlayCCL simulator and the 40 problem definitions are vendored in
`overlayccl_core/`, so nothing outside this repository is needed.
"""
import json
import os
import subprocess
import sys

HARNESS = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HARNESS)
CORE = os.environ.get("ACC_REPO", os.path.join(REPO, "overlayccl_core"))
SCORE_PY = os.environ.get("SCORE_PY", os.path.join(HARNESS, "score_service.py"))
PY = sys.executable
NAMES_JSON = os.path.join(REPO, "data", "problem_names.json")

# Scale every search is configured for: 7 x trn1.32xlarge = 224 ranks.
WORLD = {"world_size": 224, "num_devices": 112, "cores_per_device": 2,
         "num_nodes": 7, "ranks_per_node": 32}


def problem_table() -> list[dict]:
    """Return the 40 production problems: id, name, family, configuration, legacy_id."""
    with open(NAMES_JSON) as f:
        return json.load(f)


def problem_family(name: str) -> str:
    """Return the family label (F1..F8) of a production problem."""
    for row in problem_table():
        if row["name"] == name:
            return row["family"]
    raise KeyError(f"unknown problem {name!r}; see data/problem_names.json")


def start_scorer(problem: str, pattern: str = "moe", num_nodes: int = 7,
                 gate_mode: str = "fp32") -> subprocess.Popen:
    """Start a scorer service for one problem and wait until it is ready."""
    env = os.environ.copy()
    env.update(SCORE_PROBLEM=problem, SCORE_PATTERN=pattern,
               SCORE_NUM_NODES=str(num_nodes), GATE_MODE=gate_mode,
               ACC_REPO=CORE, PYTHONPATH=CORE)
    p = subprocess.Popen([PY, SCORE_PY], stdin=subprocess.PIPE,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                         env=env, text=True, bufsize=1)
    tail = []
    while True:
        line = p.stderr.readline()
        if not line:
            raise RuntimeError("scorer died: " + "".join(tail[-20:]) + (p.stderr.read() or ""))
        tail.append(line)
        if "[score_service] ready" in line:
            break
    # Drain stderr in the background so a chatty scorer can never block on a full pipe.
    import threading
    threading.Thread(target=_drain, args=(p.stderr,), daemon=True).start()
    return p


def _drain(stream) -> None:
    for _ in stream:
        pass


def score(p: subprocess.Popen, code: str) -> dict:
    """Score one candidate: correctness gate, then simulator. Returns the service JSON."""
    p.stdin.write(json.dumps({"code": code}) + "\n")
    p.stdin.flush()
    line = p.stdout.readline()
    return json.loads(line) if line else {"ok": False, "error": "scorer EOF"}


def stop_scorer(p: subprocess.Popen) -> None:
    """Ask the scorer to exit and reap it."""
    try:
        p.stdin.write(json.dumps({"cmd": "quit"}) + "\n")
        p.stdin.flush()
        p.wait(timeout=30)
    except Exception:
        p.kill()


def problem_meta(problem: str) -> dict:
    """Return the prompt-facing fields of a registered problem (run in a subprocess
    so the caller does not need torch)."""
    code = ("import sys, json; sys.path.insert(0, %r);"
            "import search.problems_all_catalogs;"
            "from search.problems import get_problem;"
            "p = get_problem(%r);"
            "print(json.dumps({'name': p.name, 'signature': p.signature,"
            "'signature_doc': p.signature_doc, 'evolved_fn_name': p.evolved_fn_name,"
            "'display_name': p.display_name,"
            "'hints': getattr(p, 'optimization_hints', ''),"
            "'templates': p.builtin_templates,"
            "'arg_shapes': {k: (list(v.shape), str(v.dtype)) if hasattr(v, 'shape') else repr(v)"
            " for k, v in p.generate_test_case(4, 'uniform', 32, seed=0)"
            "['per_rank_args'][0].items()}}))") % (CORE, problem)
    r = subprocess.run([PY, "-c", code], capture_output=True, text=True, timeout=120,
                       env={**os.environ, "PYTHONPATH": CORE})
    if r.returncode != 0:
        raise RuntimeError(f"problem lookup failed for {problem}: {r.stderr[-400:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def adversarial(p: subprocess.Popen, code: str, tests: str) -> dict:
    """Run caller-written test inputs (a `make_cases(torch, example)` function) through
    the gate's CPU emulator and compare the candidate against the baseline."""
    p.stdin.write(json.dumps({"cmd": "adversarial", "code": code, "tests": tests}) + "\n")
    p.stdin.flush()
    line = p.stdout.readline()
    return json.loads(line) if line else {"ok": False, "error": "scorer EOF"}

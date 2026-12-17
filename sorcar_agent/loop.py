"""The SorcarCCL research loop, standalone.

One run optimizes one problem. The loop is driven by this module, not by a prompt,
so every stage runs (or is disabled) deterministically:

  profile    score the baseline and record it in the ledger
  propose    the model proposes K new ideas, seeing the ledger (successes and failures)
  judge      ideas meet in a single-elimination bracket of pairwise comparisons
  implement  the model writes the winning idea on top of the current best code
  adversary  a separate model call writes test inputs meant to break the candidate; they run
             on the correctness oracle's CPU collective emulator against the baseline, and a
             failure triggers a repair call (at most `max_repairs` times)
  score      the candidate goes through the shared correctness gate + simulator
  log        the outcome (improved / no gain / rejected, with the reason) is appended to the
             ledger; an improvement becomes the new best, so later ideas compose with it
  converge   stop after `patience` rounds without improvement, at `max_rounds`, when the
             target is reached, or when the next request could exceed the budget

The stages can be switched off one at a time for the methodology ablation
(`disable={"ideation", "iterate", "convergence", "adversarial"}`).
"""
import json
import os
import re
import time

from . import prompts as P
from .llm import LLM, BudgetExceeded, text_of

STAGES = ("ideation", "iterate", "convergence", "adversarial")


def _coll(r: dict) -> str:
    if not r.get("ok"):
        return "n/a"
    parts = [f"{r.get(k, 0)} {k[4:]}" for k in
             ("num_all_reduce", "num_all_gather", "num_reduce_scatter", "num_collective_permute")
             if r.get(k)]
    return ", ".join(parts) or "none"


def extract_code(text: str, fn: str) -> str | None:
    """Return the last ```python block that defines `fn`."""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, flags=re.S)
    for b in reversed(blocks):
        if re.search(rf"def\s+{re.escape(fn)}\s*\(", b):
            return b.strip() + "\n"
    return None


def _ideas(text: str) -> list[dict]:
    m = re.search(r"<ideas>(.*?)</ideas>", text, flags=re.S)
    raw = m.group(1) if m else text
    m2 = re.search(r"\[.*\]", raw, flags=re.S)
    try:
        items = json.loads(m2.group(0)) if m2 else []
    except json.JSONDecodeError:
        items = []
    return [i for i in items if isinstance(i, dict) and i.get("title")]


def _idea_text(i: dict) -> str:
    return (f"{i.get('title')}\n- mechanism: {i.get('mechanism', '')}\n"
            f"- why exact: {i.get('why_exact', '')}\n- expected gain: {i.get('expected_gain', '')}")


class ResearchLoop:
    """Run the research loop for one problem against a scorer service."""

    def __init__(self, meta: dict, scorer, llm: LLM, out_dir: str, world: dict,
                 k_ideas: int = 4, max_rounds: int = 8, patience: int = 2, max_repairs: int = 2,
                 target_sim: float | None = None, disable: set | None = None):
        """meta: problem fields from common.problem_meta; scorer: object with
        score(code) -> dict and adversarial(code, tests) -> dict."""
        self.meta, self.scorer, self.llm, self.out = meta, scorer, llm, out_dir
        self.world, self.k, self.max_rounds = world, k_ideas, max_rounds
        self.patience, self.max_repairs, self.target = patience, max_repairs, target_sim
        self.disable = set(disable or ())
        unknown = self.disable - set(STAGES)
        if unknown:
            raise ValueError(f"unknown stages to disable: {sorted(unknown)}")
        self.fn = meta["evolved_fn_name"]
        self.ledger: list[dict] = []
        self.n_score = self.n_ok = 0
        self.system: list | None = None

    # ---------------------------------------------------------------- bookkeeping
    def _log(self, **entry) -> None:
        entry["t"] = round(time.time() - self.t0, 1)
        self.ledger.append(entry)
        with open(f"{self.out}/ledger.jsonl", "a") as f:
            f.write(json.dumps(entry) + "\n")

    def _ledger_text(self) -> str:
        rows = [e for e in self.ledger if e["stage"] in ("profile", "result")]
        if len(rows) <= 1:
            return "(no ideas explored yet)"
        lines = []
        for e in rows:
            if e["stage"] == "profile":
                lines.append(f"- baseline: sim_time_us={e['sim']:.1f} ({e['collectives']})")
            else:
                sim = f"{e['sim']:.1f}" if e.get("sim") else "-"
                lines.append(f"- round {e['round']}: \"{e['idea']}\" -> {e['outcome']} "
                             f"(sim_time_us={sim}){': ' + e['note'] if e.get('note') else ''}")
        return "\n".join(lines)

    def _score(self, code: str) -> dict:
        r = self.scorer.score(code)
        self.n_score += 1
        self.n_ok += bool(r.get("ok"))
        return r

    # ---------------------------------------------------------------- model calls
    def _ask(self, stage: str, user: str, max_tokens: int, reference: bool = True) -> str:
        """One model turn, allowing read_reference tool calls (at most 2)."""
        messages = [{"role": "user", "content": user}]
        tools = [P.READ_REFERENCE_TOOL] if reference else None
        for _ in range(3):
            resp = self.llm.create(stage, self.system, messages, max_tokens=max_tokens, tools=tools)
            if resp.stop_reason != "tool_use":
                return text_of(resp)
            messages.append({"role": "assistant",
                             "content": [b.model_dump(exclude_none=True) for b in resp.content]})
            messages.append({"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": b.id, "content": P.REFERENCE}
                for b in resp.content if b.type == "tool_use"]})
            tools = None if len(messages) >= 5 else tools  # second lookup is the last
        return text_of(resp)

    def propose(self, best: dict) -> list[dict]:
        """Stage: propose K new ideas, conditioned on the ledger."""
        ledger = self._ledger_text() if "iterate" not in self.disable else "(not shown)"
        text = self._ask("propose", P.PROPOSE.format(
            ledger=ledger, best_sim=best["sim"], best_coll=best["coll"],
            best_code=best["code"], k=self.k), max_tokens=4000)
        return _ideas(text)[: self.k]

    def judge(self, ideas: list[dict], best: dict) -> tuple[dict, list]:
        """Stage: single-elimination bracket of pairwise comparisons."""
        bracket, games = list(ideas), []
        while len(bracket) > 1:
            nxt = []
            for a, b in zip(bracket[0::2], bracket[1::2]):
                text = self._ask("judge", P.JUDGE.format(best_sim=best["sim"], a=_idea_text(a),
                                                         b=_idea_text(b)),
                                 max_tokens=400, reference=False)
                m = re.search(r"<winner>\s*([AB])\s*</winner>", text)
                w = b if (m and m.group(1) == "B") else a
                games.append({"a": a["title"], "b": b["title"], "winner": w["title"]})
                nxt.append(w)
            if len(bracket) % 2:
                nxt.append(bracket[-1])
            bracket = nxt
        return bracket[0], games

    def adversarial(self, code: str, rnd: int) -> tuple[str | None, str]:
        """Stage: adversarial tests + repair. Returns (code or None, note)."""
        shapes = self.meta["arg_shapes"]
        tests, why = None, ""
        for attempt in range(2):
            prompt = P.ADVERSARY.format(candidate=code, arg_shapes=shapes)
            if why:
                prompt += "\n\n" + P.ADVERSARY_RETRY.format(why=why)
            text = self._ask("adversary", prompt, max_tokens=4000, reference=False)
            tests = extract_code(text, "make_cases")
            if tests is None:
                why = "no ```python block defining make_cases was found in the reply"
                continue
            with open(os.path.join(self.out, f"adversary_r{rnd}_a{attempt}.py"), "w") as f:
                f.write(tests)
            r = self.scorer.adversarial(code, tests)
            if r.get("tests_invalid") or (not r.get("ok") and r.get("n_valid", 1) == 0):
                inv = [c.get("why", "") for c in r.get("cases", []) if c.get("status") == "invalid"]
                why = (r.get("error") or (inv[0] if inv else "no valid case"))[-600:]
                tests = None
                continue
            break
        if tests is None:
            self._log(stage="adversary", round=rnd, status="no valid tests", why=why[-300:])
            return code, "adversarial tests unavailable"
        for rep in range(self.max_repairs + 1):
            r = self.scorer.adversarial(code, tests)
            failed = [c for c in r.get("cases", []) if c["status"] in ("mismatch", "crash")]
            self._log(stage="adversary", round=rnd, repair=rep, ok=bool(r.get("ok")),
                      n_cases=r.get("n_cases"), n_fail=r.get("n_fail"), error=r.get("error"))
            if r.get("ok"):
                return code, f"passed {r['n_valid']} adversarial cases"
            if rep == self.max_repairs:
                break
            report = json.dumps(failed[:3] or r.get("error"), indent=1)[:1500]
            fixed = extract_code(self._ask("repair", P.REPAIR.format(
                what="adversarial tests (compared with the baseline)", report=report,
                candidate=code, fn=self.fn), max_tokens=4000), self.fn)
            if fixed is None:
                break
            code = fixed
        return None, "failed adversarial tests after repairs"

    # ---------------------------------------------------------------- the loop
    def run(self) -> dict:
        """Run the loop and return the summary dict (also written to summary.json)."""
        self.t0 = time.time()
        m, w = self.meta, self.world
        base_code = next(iter(m["templates"].values()))
        base = self._score(base_code)
        if not base.get("ok"):
            raise RuntimeError(f"baseline does not pass the gate: {base}")
        self.system = [{"type": "text", "cache_control": {"type": "ephemeral"},
                        "text": P.system_prompt(
                            self.fn, m["signature"], m["signature_doc"], base_code,
                            base["sim_time_us"], w)}]
        best = {"code": base_code, "sim": base["sim_time_us"], "coll": _coll(base),
                "name": "baseline"}
        self._log(stage="profile", sim=base["sim_time_us"], collectives=_coll(base))
        stop, stale, rnd = "max_rounds", 0, 0
        max_rounds = 1 if "iterate" in self.disable else self.max_rounds
        try:
            for rnd in range(1, max_rounds + 1):
                if "ideation" in self.disable:
                    idea = {"title": "direct improvement", "mechanism": "", "why_exact": "",
                            "expected_gain": ""}
                    text = self._ask("implement", P.IMPLEMENT_DIRECT.format(
                        best_sim=best["sim"], best_code=best["code"], fn=self.fn), 4000)
                else:
                    ideas = self.propose(best)
                    if not ideas:
                        self._log(stage="result", round=rnd, idea="(no parsable ideas)",
                                  outcome="skipped")
                        stale += 1
                        if "convergence" not in self.disable and stale >= self.patience:
                            stop = "converged"
                            break
                        continue
                    idea, games = self.judge(ideas, best)
                    self._log(stage="ideas", round=rnd, ideas=ideas, games=games,
                              winner=idea["title"])
                    text = self._ask("implement", P.IMPLEMENT.format(
                        idea=_idea_text(idea), best_sim=best["sim"], best_code=best["code"],
                        fn=self.fn), 4000)
                code = extract_code(text, self.fn)
                outcome, note, sim = "rejected", "", None
                if code is None:
                    note = "no code block defining the function"
                elif code.strip() == best["code"].strip():
                    outcome, note = "no change", "identical to current best"
                else:
                    if "adversarial" not in self.disable:
                        code, note = self.adversarial(code, rnd)
                    if code is not None:
                        r = self._score(code)
                        if not r.get("ok"):
                            # one repair attempt with the gate's own message
                            fixed = extract_code(self._ask("repair", P.REPAIR.format(
                                what="the correctness gate", report=str(r.get("error"))[:1200],
                                candidate=code, fn=self.fn), 4000), self.fn)
                            if fixed is not None:
                                code, r = fixed, self._score(fixed)
                        if r.get("ok"):
                            sim = r["sim_time_us"]
                            if sim < best["sim"] - 1e-6:
                                outcome = "improved"
                                best = {"code": code, "sim": sim, "coll": _coll(r),
                                        "name": f"round_{rnd}"}
                            else:
                                outcome = "no gain"
                            note = f"{_coll(r)}; {note}".strip("; ")
                        else:
                            note = f"gate: {str(r.get('error'))[:200]}"
                self._log(stage="result", round=rnd, idea=idea["title"], outcome=outcome,
                          sim=sim, note=note)
                stale = 0 if outcome == "improved" else stale + 1
                if self.target is not None and best["sim"] <= self.target:
                    stop = "target reached"
                    break
                if "convergence" not in self.disable and stale >= self.patience:
                    stop = "converged"
                    break
        except BudgetExceeded as e:
            stop = f"budget: {e}"
        summary = {
            "pipeline": "sorcar", "problem": m["name"], "model": self.llm.model,
            "disabled_stages": sorted(self.disable),
            "baseline_sim_time_us": base["sim_time_us"], "best_sim_time_us": best["sim"],
            "best_name": best["name"], "best_collectives": best["coll"],
            "rounds": rnd, "stop_reason": stop, "n_score_calls": self.n_score,
            "n_ok": self.n_ok, "llm_calls": self.llm.calls, "usd": round(self.llm.spent, 4),
            "tokens": self.llm.tokens, "wall_seconds": round(time.time() - self.t0, 1)}
        with open(f"{self.out}/best_code.py", "w") as f:
            f.write(best["code"])
        with open(f"{self.out}/summary.json", "w") as f:
            json.dump(summary, f, indent=2)
        return summary

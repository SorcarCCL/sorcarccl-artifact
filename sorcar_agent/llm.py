"""Thin Claude client with token accounting and hard spend caps.

Two caps are enforced before every request, using the worst case for that request
(full input price + `max_tokens` of output):

* a per-run cap (`max_budget_usd`, the paper's per-problem budget), and
* an optional cross-process cap shared through a JSON ledger file
  (`SORCAR_SPEND_LEDGER` + `SORCAR_SPEND_CAP_USD`), so that a batch of parallel
  searches can never spend more than a fixed total.

A request that could cross either cap is not sent; `BudgetExceeded` is raised.
Backends: the Anthropic API (default, `ANTHROPIC_API_KEY`) or Amazon Bedrock
(`SORCAR_LLM_BACKEND=bedrock`, model id from `SORCAR_BEDROCK_MODEL`).
"""
import fcntl
import json
import os
import time

import anthropic

# USD per million tokens: input, output, cache write (5 min), cache read.
PRICES = {
    "claude-sonnet-4-6": (3.00, 15.00, 3.75, 0.30),
    "claude-sonnet-4-5-20250929": (3.00, 15.00, 3.75, 0.30),
    "claude-sonnet-5-5": (2.00, 10.00, 2.50, 0.10),
    "claude-sonnet-5": (2.00, 10.00, 2.50, 0.20),
    "claude-opus-5-5": (4.00, 20.00, 5.00, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
}
DEFAULT_MODEL = "claude-sonnet-4-6"
CHARS_PER_TOKEN = 3.0  # conservative (over-)estimate of input tokens for the pre-check


class BudgetExceeded(RuntimeError):
    """Raised instead of sending a request that could exceed a spend cap."""


class SpendLedger:
    """Cross-process spend total kept in a JSON file guarded by an flock."""

    def __init__(self, path: str, cap_usd: float):
        self.path, self.cap = path, cap_usd
        if not os.path.exists(path):
            with open(path, "w") as f:
                json.dump({"spent_usd": 0.0, "reserved_usd": 0.0, "calls": 0}, f)

    def _update(self, fn):
        with open(self.path, "r+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                state = json.load(f)
                result = fn(state)
                f.seek(0)
                f.truncate()
                json.dump(state, f)
                return result
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    def reserve(self, usd: float) -> None:
        """Reserve the worst-case cost of one request, or raise BudgetExceeded."""
        def fn(s):
            if s["spent_usd"] + s["reserved_usd"] + usd > self.cap:
                raise BudgetExceeded(
                    f"global cap ${self.cap:.2f}: spent ${s['spent_usd']:.4f} + reserved "
                    f"${s['reserved_usd']:.4f} + this request <= ${usd:.4f}")
            s["reserved_usd"] += usd
        self._update(fn)

    def settle(self, reserved: float, actual: float) -> None:
        """Replace a reservation with the request's actual cost."""
        def fn(s):
            s["reserved_usd"] = max(0.0, s["reserved_usd"] - reserved)
            s["spent_usd"] += actual
            s["calls"] += 1
        self._update(fn)

    def spent(self) -> float:
        """Return the total actual spend recorded so far."""
        with open(self.path) as f:
            return json.load(f)["spent_usd"]


class LLM:
    """Claude Messages client used by every stage of the research loop."""

    def __init__(self, model: str = DEFAULT_MODEL, max_budget_usd: float = 5.0,
                 log_path: str | None = None):
        if model not in PRICES:
            raise ValueError(f"no price entry for {model!r}; add it to sorcar_agent/llm.py PRICES")
        self.model = model
        self.price = PRICES[model]
        self.max_budget = max_budget_usd
        self.spent = 0.0
        self.calls = 0
        self.tokens = {"input": 0, "output": 0, "cache_write": 0, "cache_read": 0}
        self.log_path = log_path
        backend = os.environ.get("SORCAR_LLM_BACKEND", "anthropic")
        # A request that outlives this is treated as a dropped connection and retried.
        # The longest stage writes at most 4,000 tokens, well under a minute and a half.
        timeout = float(os.environ.get("SORCAR_LLM_TIMEOUT_S", "300"))
        if backend == "bedrock":
            self.client = anthropic.AnthropicBedrock(
                aws_region=os.environ.get("AWS_REGION", "us-east-1"),
                timeout=timeout, max_retries=4)
            self.wire_model = os.environ.get("SORCAR_BEDROCK_MODEL", model)
        else:
            self.client = anthropic.Anthropic(timeout=timeout, max_retries=4)
            self.wire_model = model
        cap = os.environ.get("SORCAR_SPEND_CAP_USD")
        ledger = os.environ.get("SORCAR_SPEND_LEDGER")
        self.ledger = SpendLedger(ledger, float(cap)) if (cap and ledger) else None

    def _cost(self, u) -> float:
        p_in, p_out, p_cw, p_cr = self.price
        return (u.input_tokens * p_in + u.output_tokens * p_out
                + (u.cache_creation_input_tokens or 0) * p_cw
                + (u.cache_read_input_tokens or 0) * p_cr) / 1e6

    def _worst_case(self, system: list, messages: list, tools: list | None, max_tokens: int) -> float:
        chars = sum(len(json.dumps(x, default=str)) for x in (system, messages, tools or []))
        p_in, p_out, p_cw, _ = self.price
        return (chars / CHARS_PER_TOKEN * max(p_in, p_cw) + max_tokens * p_out) / 1e6

    def create(self, stage: str, system: list, messages: list, max_tokens: int = 4096,
               tools: list | None = None):
        """Send one Messages request after both budget checks; return the response."""
        worst = self._worst_case(system, messages, tools, max_tokens)
        if self.spent + worst > self.max_budget:
            raise BudgetExceeded(f"run cap ${self.max_budget:.2f}: spent ${self.spent:.4f}, "
                                 f"next request <= ${worst:.4f}")
        if self.ledger:
            self.ledger.reserve(worst)
        actual = 0.0
        t0 = time.time()
        try:
            kw = {"tools": tools} if tools else {}
            if system:
                kw["system"] = system
            resp = self.client.messages.create(model=self.wire_model, max_tokens=max_tokens,
                                               messages=messages, **kw)
            actual = self._cost(resp.usage)
        finally:
            if self.ledger:
                self.ledger.settle(worst, actual)
        self.spent += actual
        self.calls += 1
        u = resp.usage
        self.tokens["input"] += u.input_tokens
        self.tokens["output"] += u.output_tokens
        self.tokens["cache_write"] += u.cache_creation_input_tokens or 0
        self.tokens["cache_read"] += u.cache_read_input_tokens or 0
        if self.log_path:
            with open(self.log_path, "a") as f:
                f.write(json.dumps({"stage": stage, "model": self.model, "usd": round(actual, 6),
                                    "input": u.input_tokens, "output": u.output_tokens,
                                    "cache_write": u.cache_creation_input_tokens or 0,
                                    "cache_read": u.cache_read_input_tokens or 0,
                                    "stop_reason": resp.stop_reason,
                                    "seconds": round(time.time() - t0, 1)}) + "\n")
        if resp.stop_reason == "refusal":
            raise RuntimeError(f"{stage}: the model declined the request")
        return resp


def text_of(resp) -> str:
    """Concatenate the text blocks of a response."""
    return "".join(b.text for b in resp.content if b.type == "text")

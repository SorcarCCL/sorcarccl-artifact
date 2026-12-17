"""Prompts for the stages of the SorcarCCL research loop.

The system prompt (the task prompt plus a short harness note) is shared by every stage of a
run and is sent with a cache breakpoint, so the problem statement is paid for once per run.
"""
import os

REFERENCE = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "reference_trainium.md")).read()

# The task prompt is the 37-line prompt the paper describes (Appendix), kept verbatim in
# task_prompt.md. Its placeholders are filled once per run; the ledger of earlier ideas and
# results, which the prompt calls the history, is sent with each propose request instead, so
# that the system prompt stays fixed and cacheable.
TASK_PROMPT = open(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                "task_prompt.md")).read()

# Appended after the task prompt: how its tools and subtasks map onto this harness.
HARNESS_NOTE = """

## How this run is organized

The function runs on every rank of a {world_size}-rank job ({num_nodes} nodes x \
{ranks_per_node} ranks). A harness runs the procedure above as separate requests, in place of `run_parallel`: propose \
ideas, judge pairs of ideas, implement the chosen idea, write adversarial test inputs, and \
repair a failing candidate. The harness itself calls `score_candidate` and runs your \
adversarial tests on an exact collective emulator, so answer each request in the format it \
asks for. The `read_reference()` tool is available in the propose and implement requests."""


def system_prompt(fn: str, signature: str, signature_doc: str, baseline_code: str,
                  baseline_sim: float, world: dict) -> str:
    """Fill the task prompt for one problem and append the harness note."""
    text = TASK_PROMPT
    for key, val in (("{evolved_fn_name}", fn), ("{signature}", signature),
                     ("{signature_doc}", signature_doc), ("{current_code}", baseline_code),
                     ("{current_sim_time}", f"{baseline_sim:.1f}"),
                     ("{reference_implementations}", "(none)"),
                     ("{history}", "(see the research ledger in each propose request)")):
        text = text.replace(key, val)
    return text.rstrip("\n") + HARNESS_NOTE.format(**world)


PROPOSE = """## Research ledger
{ledger}

## Current best (sim_time_us = {best_sim:.1f}; collectives: {best_coll})
```python
{best_code}
```

Propose {k} NEW optimization ideas for the current best implementation. Do not repeat an idea \
already in the ledger; avoid the mechanisms of ideas that failed there. Prefer ideas that change \
the structure (fewer collectives through an exact algebraic identity, hoisting step-invariant \
values, replacing per-block Python loops by one vectorized operation) over micro-tuning.

Return only a JSON list inside <ideas></ideas> tags, keeping each field under 60 words. Each item: \
{{"title": "<= 12 words", "mechanism": "what changes in the code", \
"why_exact": "why the output is unchanged for every rank and world size", \
"expected_gain": "which cost terms shrink"}}"""

JUDGE = """Two candidate ideas for the current best implementation (sim_time_us = {best_sim:.1f}).

Idea A: {a}

Idea B: {b}

Which idea is more likely to lower sim_time_us while staying exactly equivalent to the \
specification? Judge correctness risk first, then expected gain. Start your answer with \
<winner>A</winner> or <winner>B</winner>, then give one sentence of reasoning."""

IMPLEMENT = """Implement this idea on top of the current best implementation:

{idea}

Current best (sim_time_us = {best_sim:.1f}):
```python
{best_code}
```

First paraphrase the specification in a short comment, then give the complete function in one \
```python block. Keep the function name `{fn}` and its signature."""

IMPLEMENT_DIRECT = """Current best (sim_time_us = {best_sim:.1f}):
```python
{best_code}
```

Write an improved implementation with lower sim_time_us that returns exactly the same tensor. \
Give the complete function in one ```python block. Keep the function name `{fn}`."""

ADVERSARY = """You are the adversarial tester. Another agent rewrote the baseline; your job is to \
find inputs on which the rewrite and the baseline disagree.

Candidate:
```python
{candidate}
```

Write a Python function `make_cases(torch, example)` that returns a list of at most 6 test cases. \
`example` is a valid case: {{"world_size": 4, "per_rank_args": [...]}}, where per_rank_args[r] is \
the argument dict of rank r; its entries are: {arg_shapes}. Each case you return must have the same \
structure: a "world_size" between 2 and 16 and one argument dict per rank, with the same keys, \
shapes and dtypes. Target the rewrite's assumptions: world sizes other than 4 and 8 (odd, prime, \
not dividing the block count), strongly rank-dependent values, mixed signs and magnitudes, zeros. \
Keep values finite and moderate (|x| < 100). Each case is run on every rank with an exact \
collective emulator and compared with the baseline's output (tolerance 1e-3 relative + 1e-3 \
absolute). Return only the code in one ```python block."""

ADVERSARY_RETRY = """Your previous make_cases was rejected by the harness, so no case ran:
{why}
Fix that problem and return the complete function again."""

REPAIR = """The candidate failed {what}:
{report}

Candidate:
```python
{candidate}
```

Fix the candidate so it is exactly equivalent to the specification. Keep the optimization if it \
is sound; otherwise fall back to the closest correct structure. Give the complete function in one \
```python block. Keep the function name `{fn}`."""

READ_REFERENCE_TOOL = {
    "name": "read_reference",
    "description": ("Return the Trainium reference: XLA collective API, unsupported primitives, "
                    "the simulator's cost terms, and worked idioms."),
    "input_schema": {"type": "object", "properties": {}, "required": []},
}

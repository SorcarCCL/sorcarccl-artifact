#!/usr/bin/env python3
"""Generate the appendix tables of sorcarccl.tex from the result documents.

Writes tables/names.tex (ID, name, and configuration of every problem),
tables/anchors.tex (the production problem set, two tables) and
tables/prompt.tex (the task prompt, verbatim, LaTeX-escaped inside a
promptbox). Reads the same Markdown files as compute_numbers.py.

Usage:
    python3 make_tables.py
"""

import os
import statistics

from compute_numbers import SRC, md_tables, num, read, section

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "tables")

FAMILIES = {
    "F1": "F1 weighted per-shard gradient reduction",
    "F2": "F2 MoE routing / expert-assignment coverage",
    "F3": "F3 data-dependent per-block normalization",
    "F4": "F4 global-scalar coupling",
    "F5": "F5 multiplicative global-norm clipping",
    "F6": "F6 rank-1 parameter coupling",
    "F7": "F7 banded / bidiagonal neighbor coupling",
    "F8": "F8 block-structured rotation",
}

# Short family labels for the compact main-text summary tables.
SHORT = {
    "F1": "F1 weighted shard reduction",
    "F2": "F2 MoE routing coverage",
    "F3": "F3 per-block normalization",
    "F4": "F4 global-scalar coupling",
    "F5": "F5 global-norm clipping",
    "F6": "F6 rank-1 coupling",
    "F7": "F7 banded coupling",
    "F8": "F8 block rotation",
}
MECHANISM = {
    "F1": "removes", "F2": "removes", "F3": "vectorizes", "F4": "removes",
    "F5": "removes", "F6": "removes", "F7": "removes", "F8": "vectorizes",
}
# RT ratios above this are an OverlayCCL compile-time pathology, not a rewrite
# gain, and are excluded from the aggregate summary (matching compute_numbers).
OUTLIER = 50.0


def tex_escape(text: str) -> str:
    """Escape the characters LaTeX treats specially, for use in a promptbox."""
    out = []
    for ch in text:
        if ch in "\\":
            out.append(r"\textbackslash{}")
        elif ch in "{}#$%&_":
            out.append("\\" + ch)
        elif ch == "~":
            out.append(r"\textasciitilde{}")
        elif ch == "\u2014":
            out.append(r"\textemdash{}")
        elif ch == "^":
            out.append(r"\textasciicircum{}")
        elif ch == "<":
            out.append(r"\textless{}")
        elif ch == ">":
            out.append(r"\textgreater{}")
        else:
            out.append(ch)
    return "".join(out)


def anchor_table_rows(fam: str) -> list[str]:
    """Return LaTeX rows for the problems of one family.

    The paper names each problem by a sequential per-family ID (``F3-2``); the
    second column carries the problem's short name (``block_norm_2``), which the
    released code and logs use. Remaining columns: sim
    strat (us), sim Sorcar (us), sim ratio, RT strat (ms), RT Sorcar (ms),
    RT strat/Sorcar. A dashed simulator cell is a hardware-measured row with no
    recorded median-seed simulator ratio. Problems are numbered in table order
    (descending RT ratio), matching make_figures.py.
    """
    text = read("SORCAR_FAMILY_TAXONOMY.md")
    sec = section(text, f"## {fam}.")
    table = next(t for t in md_tables(sec) if t[0][0] == "Problem")
    rows = []
    for i, r in enumerate(table[1:], 1):
        ident = f"{fam}-{i}"
        logname = tex_escape(r[0])
        cells = [c.replace("**", "") for c in r[1:7]]
        # Ratios are recomputed from the table cells, not copied.
        try:
            cells[2] = f"{num(cells[0]) / num(cells[1]):.2f}$\\times$"
        except ValueError:
            cells = ["--", "--", "--"] + cells[3:]  # RT-only row: no simulator ratio
        cells[5] = f"{num(cells[3]) / num(cells[4]):.2f}$\\times$"
        rows.append(f"{ident} & \\texttt{{{logname}}} & " + " & ".join(cells) + r" \\")
    return rows


def write_anchors() -> None:
    """Write the two appendix tables of the production problem set."""
    head = (
        r"\begin{tabular}{@{}llrrrrrr@{}}" "\n" r"\toprule" "\n"
        r"\textbf{ID} & \textbf{name} & \textbf{sim strat} & \textbf{sim Sorcar} & "
        r"\textbf{sim ratio} & \textbf{RT strat} & \textbf{RT Sorcar} & \textbf{RT strat/Sorcar} \\" "\n"
        r" & & ($\mu$s) & ($\mu$s) & & (ms) & (ms) & \\" "\n" r"\midrule" "\n"
    )
    tail = r"\bottomrule" "\n" r"\end{tabular}" "\n"
    parts = []
    caption_a = (
        r"\caption{Production problem set, families F1--F4: median-seed simulator time of each "
        r"controller's candidate and single-seed warm-cache hardware time at 224 ranks (second "
        r"of two back-to-back runs, 100 timed iterations after 20 warm-up iterations). A dashed "
        r"simulator cell marks a hardware-measured row with no recorded median-seed ratio.}"
    )
    parts.append(r"\begin{table}[!htbp]" "\n" + caption_a + "\n" r"\label{tab:anchors-a}" "\n"
                 r"\centering\scriptsize\setlength{\tabcolsep}{3.5pt}" "\n")
    parts.append(head)
    for fam in ["F1", "F2", "F3", "F4"]:
        parts.append(r"\multicolumn{8}{@{}l}{\textit{" + FAMILIES[fam] + r"}} \\" "\n")
        parts.append("\n".join(anchor_table_rows(fam)) + "\n")
    parts.append(tail + r"\end{table}" "\n\n")
    caption_b = (
        r"\caption{Production problem set, families F5--F8; same configuration as "
        r"Table~\ref{tab:anchors-a}.}"
    )
    parts.append(r"\begin{table}[!htbp]" "\n" + caption_b + "\n" r"\label{tab:anchors-b}" "\n"
                 r"\centering\scriptsize\setlength{\tabcolsep}{3.5pt}" "\n")
    parts.append(head)
    for fam in ["F5", "F6", "F7", "F8"]:
        parts.append(r"\multicolumn{8}{@{}l}{\textit{" + FAMILIES[fam] + r"}} \\" "\n")
        parts.append("\n".join(anchor_table_rows(fam)) + "\n")
    parts.append(tail + r"\end{table}" "\n")
    with open(os.path.join(OUT, "anchors.tex"), "w", encoding="utf-8") as f:
        f.write("".join(parts))


def family_summary(fam: str) -> dict:
    """Per-family aggregates for the main-text summary tables.

    Simulator columns are medians of the median-seed times over the problems
    that have a recorded simulator ratio; RT columns are the median and best
    warm-cache ratio over the family, excluding the compile-pathology outlier.
    """
    text = read("SORCAR_FAMILY_TAXONOMY.md")
    sec = section(text, f"## {fam}.")
    table = next(t for t in md_tables(sec) if t[0][0] == "Problem")
    sim_strat, sim_sorcar, sim_ratio, rt_ratio = [], [], [], []
    for r in table[1:]:
        try:
            ss, so = num(r[1]), num(r[2])
            sim_strat.append(ss)
            sim_sorcar.append(so)
            sim_ratio.append(ss / so)
        except ValueError:
            pass  # RT-only row: no simulator ratio
        rr = num(r[4]) / num(r[5])
        if rr < OUTLIER:
            rt_ratio.append(rr)
    med = statistics.median
    return {
        "n": len(table) - 1,
        "sim_strat": med(sim_strat) if sim_strat else None,
        "sim_sorcar": med(sim_sorcar) if sim_sorcar else None,
        "sim_ratio": med(sim_ratio) if sim_ratio else None,
        "sim_best": max(sim_ratio) if sim_ratio else None,
        "rt_med": med(rt_ratio) if rt_ratio else None,
        "rt_best": max(rt_ratio) if rt_ratio else None,
    }


def write_summary() -> None:
    """Two compact main-text tables: per-family simulator and hardware summary."""
    stats = {fam: family_summary(fam) for fam in FAMILIES}
    total = sum(s["n"] for s in stats.values())

    def dash(x, fmt):
        return "--" if x is None else format(x, fmt)

    sim_rows = []
    for fam, s in stats.items():
        sim_rows.append(
            f"{SHORT[fam]} & {s['n']} & {MECHANISM[fam]} & {dash(s['sim_strat'], '.0f')} & "
            f"{dash(s['sim_sorcar'], '.0f')} & {dash(s['sim_ratio'], '.2f')}$\\times$ & "
            f"{dash(s['sim_best'], '.2f')}$\\times$ \\\\")
    sim = (
        r"\begin{table}[t]" "\n"
        r"\caption{Per-family simulator summary on the \Anchors{} production problems: "
        r"number of problems, whether the \sorcar{} rewrite removes collectives or vectorizes "
        r"the marshalling around them, the median over the family of the median-seed "
        r"simulator time of each controller's candidate, and the median and best of their "
        r"ratio. Small collectives sit "
        r"near the simulator's dispatch floor, so the modeled gap is modest even where the "
        r"hardware gap (Table~\ref{tab:rt-summary}) is large. Per-problem numbers: "
        r"Appendix~\ref{app:anchors}.}" "\n"
        r"\label{tab:sim-summary}" "\n"
        r"\centering\small\setlength{\tabcolsep}{5pt}" "\n"
        r"\begin{tabular}{@{}lllrrrr@{}}" "\n" r"\toprule" "\n"
        r"\textbf{Family} & \textbf{\#} & \textbf{mechanism} & \textbf{strat} ($\mu$s) & "
        r"\textbf{Sorcar} ($\mu$s) & \textbf{median} & \textbf{best} \\" "\n" r"\midrule" "\n"
        + "\n".join(sim_rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n" r"\end{table}" "\n\n")

    rt_rows = []
    for fam, s in stats.items():
        rt_rows.append(
            f"{SHORT[fam]} & {s['n']} & {dash(s['rt_med'], '.2f')}$\\times$ & "
            f"{dash(s['rt_best'], '.2f')}$\\times$ \\\\")
    rt = (
        r"\begin{table}[t]" "\n"
        r"\caption{Per-family hardware summary on the \Anchors{} production problems at "
        r"\Ranks{} ranks: median and best warm-cache speedup of the median-seed \sorcar{} "
        r"rewrite over the \strat{} output, which tracks the AWS production baseline. One F3 "
        r"problem triggers an OverlayCCL compile-time pathology ($\RTrelu\times$) and is "
        r"excluded here as elsewhere. Per-problem numbers: Appendix~\ref{app:anchors}.}" "\n"
        r"\label{tab:rt-summary}" "\n"
        r"\centering\small\setlength{\tabcolsep}{6pt}" "\n"
        r"\begin{tabular}{@{}llrr@{}}" "\n" r"\toprule" "\n"
        r"\textbf{Family} & \textbf{\#} & \textbf{median RT} & \textbf{best RT} \\" "\n"
        r"\midrule" "\n"
        + "\n".join(rt_rows) + "\n" r"\bottomrule" "\n" r"\end{tabular}" "\n" r"\end{table}" "\n")

    with open(os.path.join(OUT, "summary.tex"), "w", encoding="utf-8") as f:
        f.write(sim + rt)


def write_prompt() -> None:
    """Write the task prompt verbatim inside a promptbox."""
    path = os.path.join(HERE, "..", "sorcar_agent", "task_prompt.md")
    with open(path, encoding="utf-8") as f:
        lines = f.read().rstrip("\n").split("\n")
    body = "\n".join(tex_escape(line) if line.strip() else r"\strut" for line in lines)
    with open(os.path.join(OUT, "prompt.tex"), "w", encoding="utf-8") as f:
        f.write("\\begin{promptbox}\n" + body + "\n\\end{promptbox}\n")


def latex_config(text: str) -> str:
    """Typeset a configuration string from data/problem_names.json."""
    t = tex_escape(text)
    for a, b in ((" x ", r" $\times$ "), ("beta", r"$\beta$"), (r"mean(x\textasciicircum{}2)", r"mean$(x^2)$"),
                 ("mean|x|", r"mean$|x|$"), ("|mean|", r"$|$mean$|$")):
        t = t.replace(a, b)
    return t


def write_names() -> None:
    """Write tables/names.tex: ID, short name, and configuration of every problem."""
    import json
    rows = json.load(open(os.path.join(os.path.dirname(HERE), "data", "problem_names.json")))
    parts = [r"\begin{table}[!htbp]" "\n"
             r"\caption{Names and configurations of the \Anchors{} production problems. Every "
             r"problem runs a chain of eight dependent collectives in its baseline (six for "
             r"\texttt{moe\_coverage\_10}); ``$a \times b$'' is $a$ blocks of $b$ float32 "
             r"elements per rank.}" "\n" r"\label{tab:names}" "\n"
             r"\centering\scriptsize\setlength{\tabcolsep}{4pt}" "\n"
             r"\begin{tabular}{@{}lll@{}}" "\n" r"\toprule" "\n"
             r"\textbf{ID} & \textbf{name} & \textbf{configuration} \\" "\n" r"\midrule" "\n"]
    fam = None
    for r in rows:
        if r["family"] != fam:
            fam = r["family"]
            parts.append(r"\multicolumn{3}{@{}l}{\textit{" + FAMILIES[fam] + r"}} \\" "\n")
        parts.append(f"{r['id']} & \\texttt{{{tex_escape(r['name'])}}} & "
                     f"{latex_config(r['configuration'])} \\\\\n")
    parts.append(r"\bottomrule" "\n" r"\end{tabular}" "\n" r"\end{table}" "\n")
    with open(os.path.join(OUT, "names.tex"), "w", encoding="utf-8") as f:
        f.write("".join(parts))


def main() -> None:
    """Write the appendix table files."""
    os.makedirs(OUT, exist_ok=True)
    write_names()
    write_anchors()
    write_summary()
    write_prompt()


if __name__ == "__main__":
    main()

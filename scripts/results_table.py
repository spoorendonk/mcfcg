#!/usr/bin/env python3
"""Write the results tables of README.md and docs/results.md from the CSV.

The tables aggregate `results/cg_benchmark.csv` the way the paper's main table
does (arXiv:2509.24656v3, Table 2): per LP backend and formulation, the shifted
geometric mean of the wall-clock time and the number of instances solved.

- A run is *solved* when it certified optimality (`optimal` = 1) and its
  objective matches the reference optimum (`pass`).
- The mean is shifted by 10 s: exp(mean(log(t + 10))) - 10.
- A run that is not solved enters the mean at the 7200 s time limit.
- Path / tree is the ratio of the two means, with a 95% percentile interval
  from 10,000 paired bootstrap resamples of the instances (seeded, so the
  tables are reproducible), and per instance whether tree is faster, tied or
  slower: a solved run beats an unsolved one, and otherwise shifted times
  within 5% of each other are a tie.

Each table sits between a pair of markers in its page,
`<!-- <name>:start -->` and `<!-- <name>:end -->`; this script replaces what is
between them and leaves the rest of the page alone.

    python3 scripts/results_table.py           # rewrite the tables
    python3 scripts/results_table.py --check   # exit 1 if a page differs

ctest runs the `--check` form as `Results.Table`.
"""

import argparse
import csv
import math
import os
import random
import sys
from collections import defaultdict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_CSV = os.path.join(REPO, "results", "cg_benchmark.csv")

SHIFT = 10.0
TIME_LIMIT = 7200.0
RESAMPLES = 10_000
SEED = 2509_24656  # the paper's arXiv number
TIE = 1.05  # shifted times within 5% of each other are a tie

# Display order and names, as in the paper.
BACKENDS = [
    ("highs", "HiGHS"),
    ("mosek", "MOSEK"),
    ("cuopt", "cuOpt"),
    ("copt-cpu", "COPT (CPU)"),
    ("copt-gpu", "COPT (GPU)"),
]
FORMULATIONS = ["tree", "path"]
FAMILIES = ["grid", "planar", "transportation", "intermodal"]

# page (relative to the repository) -> the tables it carries
PAGES = {
    "README.md": ["results-table"],
    os.path.join("docs", "results.md"): ["results-table", "family-table"],
}


def load(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def solved(row):
    return row["optimal"] == "1" and row["pass"] == "True"


def charged_time(row):
    """The time a run enters the mean with: its own if solved, else the limit."""
    if solved(row):
        return min(float(row["time"]), TIME_LIMIT)
    return TIME_LIMIT


def sgm(times):
    return math.exp(sum(math.log(t + SHIFT) for t in times) / len(times)) - SHIFT


def cells(rows, key):
    """Group rows by key(row), refusing a (solver, formulation, instance) twice."""
    seen = set()
    groups = defaultdict(list)
    for row in rows:
        cell = (row["solver"], row["formulation"], row["family"], row["instance"])
        if cell in seen:
            raise ValueError(f"duplicate cell {cell}")
        seen.add(cell)
        groups[key(row)].append(row)
    return groups


def summary(group):
    return sgm([charged_time(r) for r in group]), sum(solved(r) for r in group), len(group)


def aggregate(rows):
    """{(solver, formulation): (sgm, solved, n)} over all instances."""
    groups = cells(rows, lambda r: (r["solver"], r["formulation"]))
    out = {}
    for solver, _ in BACKENDS:
        for form in FORMULATIONS:
            group = groups.get((solver, form))
            if not group:
                raise ValueError(f"no rows for {solver}/{form}")
            out[(solver, form)] = summary(group)
    sizes = {n for _, _, n in out.values()}
    if len(sizes) != 1:
        raise ValueError(f"backends cover different instance counts: {sorted(sizes)}")
    return out


def paired(rows, solver):
    """[(path time, tree time, path solved, tree solved)] per instance for one
    backend, the times charged as in the mean."""
    groups = cells(rows, lambda r: (r["solver"], r["family"], r["instance"]))
    pairs = []
    for (s, _, instance), group in sorted(groups.items()):
        if s != solver:
            continue
        by_form = {r["formulation"]: r for r in group}
        if set(by_form) != set(FORMULATIONS):
            raise ValueError(f"{solver}/{instance}: not one run per formulation")
        path, tree = by_form["path"], by_form["tree"]
        pairs.append((charged_time(path), charged_time(tree), solved(path), solved(tree)))
    return pairs


def ratio_ci(pairs, resamples=RESAMPLES, seed=SEED):
    """Path / tree ratio of the means, and its 95% paired percentile bootstrap.

    A resample draws len(pairs) instances with replacement, keeping each
    instance's two times together. Indices come from random() alone, whose
    sequence for a seed is stable across Python versions.
    """
    logs = [(math.log(p + SHIFT), math.log(t + SHIFT)) for p, t, *_ in pairs]
    n = len(logs)

    def ratio(sample):
        path = math.exp(sum(lp for lp, _ in sample) / n) - SHIFT
        tree = math.exp(sum(lt for _, lt in sample) / n) - SHIFT
        return path / tree

    rng = random.Random(seed)
    boot = sorted(ratio([logs[int(rng.random() * n)] for _ in range(n)])
                  for _ in range(resamples))
    lo = boot[int(0.025 * resamples)]
    hi = boot[int(0.975 * resamples) - 1]
    return ratio(logs), lo, hi


def faster_tied_slower(pairs):
    """Instances where tree is faster, tied, slower. Solved beats unsolved;
    two solved runs, or two unsolved, compare shifted times, TIE apart."""
    faster = slower = 0
    for p, t, p_solved, t_solved in pairs:
        if p_solved != t_solved:
            faster += t_solved
            slower += p_solved
        else:
            faster += (p + SHIFT) > TIE * (t + SHIFT)
            slower += (t + SHIFT) > TIE * (p + SHIFT)
    return faster, len(pairs) - faster - slower, slower


def bold_if(text, best):
    return f"**{text}**" if best else text


def aggregate_table(rows):
    agg = aggregate(rows)
    n = next(iter(agg.values()))[2]
    best_time = {f: min(round(agg[(s, f)][0], 1) for s, _ in BACKENDS) for f in FORMULATIONS}
    best_solved = {f: max(agg[(s, f)][1] for s, _ in BACKENDS) for f in FORMULATIONS}
    lines = [
        f"| LP backend | Tree: time (s) | Tree: solved of {n} "
        f"| Path: time (s) | Path: solved of {n} | Path / tree (95% CI) "
        f"| Tree faster / tied / slower |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for solver, name in BACKENDS:
        cols = [name]
        for form in FORMULATIONS:
            t, k, _ = agg[(solver, form)]
            cols.append(bold_if(f"{t:.1f}", round(t, 1) == best_time[form]))
            cols.append(bold_if(str(k), k == best_solved[form]))
        pairs = paired(rows, solver)
        r, lo, hi = ratio_ci(pairs)
        if not math.isclose(r, agg[(solver, "path")][0] / agg[(solver, "tree")][0]):
            raise ValueError(f"{solver}: the paired ratio is not the ratio of the means")
        cols.append(f"{r:.2f} ({lo:.2f}–{hi:.2f})")
        cols.append(" / ".join(str(c) for c in faster_tied_slower(pairs)))
        lines.append("| " + " | ".join(cols) + " |")
    return "\n".join(lines)


def family_table(rows):
    groups = cells(rows, lambda r: (r["solver"], r["formulation"], r["family"]))
    header = ["LP backend", "Formulation"]
    for fam in FAMILIES:
        n = len(groups[(BACKENDS[0][0], FORMULATIONS[0], fam)])
        header.append(f"{fam} ({n})")
    lines = ["| " + " | ".join(header) + " |", "|---|---|" + "---:|" * len(FAMILIES)]
    for solver, name in BACKENDS:
        for form in FORMULATIONS:
            cols = [name, form]
            for fam in FAMILIES:
                group = groups.get((solver, form, fam))
                if not group:
                    raise ValueError(f"no rows for {solver}/{form}/{fam}")
                if len(group) != len(groups[(BACKENDS[0][0], FORMULATIONS[0], fam)]):
                    raise ValueError(f"{solver}/{form}/{fam}: another instance count than the header's")
                t, k, _ = summary(group)
                cols.append(f"{t:.1f} ({k})")
            lines.append("| " + " | ".join(cols) + " |")
    return "\n".join(lines)


def replace_block(text, name, block):
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    i, j = text.find(start), text.find(end)
    if i < 0 or j < i:
        raise ValueError(f"markers {start} … {end} not found in order")
    if text.find(start, i + 1) >= 0 or text.find(end, j + 1) >= 0:
        raise ValueError(f"markers {start} … {end} appear more than once")
    return text[: i + len(start)] + "\n" + block + "\n" + text[j:]


def render(rows):
    return {"results-table": aggregate_table(rows), "family-table": family_table(rows)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=DEFAULT_CSV, help="the benchmark table")
    ap.add_argument("--check", action="store_true",
                    help="change nothing; exit 1 if a page's table differs")
    args = ap.parse_args()

    tables = render(load(args.csv))
    stale = []
    for page, names in PAGES.items():
        path = os.path.join(REPO, page)
        with open(path) as f:
            text = f.read()
        new = text
        for name in names:
            new = replace_block(new, name, tables[name])
        if new == text:
            continue
        if args.check:
            stale.append(page)
        else:
            with open(path, "w") as f:
                f.write(new)
            print(f"updated {page}")
    if stale:
        sys.exit(f"stale results table in {', '.join(stale)}: "
                 "run python3 scripts/results_table.py")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Write every number from runs on README.md and the docs pages from the CSVs.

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

The prose numbers come from the same rows: the README's claim and the
uncertified runs listed under Known issues (`results/cg_benchmark.csv`), and
the method page's bounded-pricing percentages (`results/ablation/*/summary.csv`,
held by test to the per-run `runs.csv` beside it, and the main CSV, see
`bounded_pricing`).

Each table or phrase sits between a pair of markers in its page,
`<!-- <name>:start -->` and `<!-- <name>:end -->`; this script replaces what is
between them and leaves the rest of the page alone. A table's markers are on
lines of their own; a phrase's sit inside its sentence.

    python3 scripts/results_table.py           # rewrite the tables and phrases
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
ABLATION = {name: os.path.join(REPO, "results", "ablation", name, "summary.csv")
            for name in ("families", "backends")}

SHIFT = 10.0
TIME_LIMIT = 7200.0
RESAMPLES = 10_000
SEED = 2509_24656  # the paper's arXiv number
TIE = 1.05  # shifted times within 5% of each other are a tie
ELSEWHERE_SMALL = 10.0  # % of run time; the method page calls pricing small below it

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

# page (relative to the repository) -> the tables and phrases it carries
PAGES = {
    "README.md": ["results-table", "claim"],
    os.path.join("docs", "results.md"): ["results-table", "family-table",
                                         "uncertified", "uncertified-bounds"],
    os.path.join("docs", "method.md"): ["bp-share", "bp-saving-copt",
                                        "bp-saving-mosek", "bp-share-elsewhere"],
}
TABLES = {"results-table", "family-table"}  # the rest are phrases
NAMES = dict(BACKENDS)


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


def span(lo, hi, joiner):
    """'43', '43 or 44' or '38 to 42' (joiner 'to'), '78–85' (joiner '–').
    'or' is for neighbouring counts only, never for two ratios 1 apart."""
    if lo == hi:
        return f"{lo}"
    if joiner == "to" and isinstance(lo, int) and hi == lo + 1:
        return f"{lo} or {hi}"
    return f"{lo} {joiner} {hi}" if joiner == "to" else f"{lo}{joiner}{hi}"


def series(items, last="and"):
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} {last} {items[-1]}"


def claim(rows):
    """The README's claim: tree's mean against path's on every backend."""
    agg = aggregate(rows)
    stats = {s: ratio_ci(paired(rows, s)) for s, _ in BACKENDS}
    if any(r <= 1 for r, _, _ in stats.values()):
        raise ValueError("tree's mean is no longer lower on every backend: rewrite the claim")
    clear = [NAMES[s] for s, (_, lo, _) in stats.items() if lo > 1]
    if not clear:
        raise ValueError("no interval is above 1 any more: rewrite the claim")
    ratios = [round(r, 1) for r, _, _ in stats.values()]
    if min(ratios) <= 1.0:
        raise ValueError("a ratio rounds to 1.0, which 'lower' cannot carry: rewrite the claim")
    solved = {f: [agg[(s, f)][1] for s, _ in BACKENDS] for f in FORMULATIONS}
    if any(t < p for t, p in zip(solved["tree"], solved["path"])):
        raise ValueError("path solves more than tree on a backend: rewrite the claim")
    where = "every backend" if len(clear) == len(BACKENDS) else series(clear)
    return (f"tree's mean is lower on every backend, {span(min(ratios), max(ratios), 'to')} "
            f"times, with the interval above 1 on {where}, and tree solves "
            f"{span(min(solved['tree']), max(solved['tree']), 'to')} instances to path's "
            f"{span(min(solved['path']), max(solved['path']), 'to')}.")


def run_name(row):
    return f"{NAMES[row['solver']]} {row['formulation']}, `{row['instance']}`"


def run_names(rows):
    return "; ".join(run_name(r) for r in rows)


def not_certified(rows):
    bad = [r for r in rows if r["optimal"] != "1"]
    if not bad:
        raise ValueError("every run is certified: rewrite Known issues")
    return bad


def uncertified(rows):
    """Known issues: how many runs are not certified, and how each ended.

    The CSV records how a run ended, not why: a run that stopped before the
    limit with exit status ok is counted as stopping early, and the page says
    why in its own words, so there must be such a run."""
    bad = not_certified(rows)
    killed = [r for r in bad if r["exit_status"].startswith("killed")]
    failed = [r for r in bad if r["exit_status"].startswith("error")]
    unknown = [r for r in bad if r["exit_status"] == ""]
    ok = [r for r in bad if r["exit_status"] == "ok"]
    other = [r for r in bad if r not in killed + failed + unknown + ok]
    if other:
        raise ValueError(f"{run_names(other)}: an exit status this script does not know")
    at_limit = [r for r in ok if float(r["time"]) >= TIME_LIMIT]
    early = [r for r in ok if float(r["time"]) < TIME_LIMIT]
    if not early:
        # The page's next sentence gives the cause of the early stops.
        raise ValueError("no run stopped early: rewrite Known issues")
    parts = []
    if at_limit:
        parts.append(f"{len(at_limit)} at the time limit")
    parts.append(f"{len(early)} earlier")
    if failed:
        parts.append(f"{len(failed)} in an error ({run_names(failed)})")
    if unknown:
        parts.append(f"{len(unknown)} with no exit status ({run_names(unknown)})")
    if killed:
        parts.append(f"{len(killed)} killed ({run_names(killed)})")
    return f"{len(bad)} of the {len(rows)} runs are not certified: {', '.join(parts)}"


def uncertified_bounds(rows):
    """Known issues: what an uncertified run that reported an objective reports.

    The objective is the best feasible value, else the lower bound, else -inf
    (`mcfcg_cli --help`)."""
    ended = [r for r in not_certified(rows) if r["objective"] != ""]
    lower, upper, minus_inf = [], [], []
    for r in ended:
        obj = float(r["objective"])
        lb = float(r["lower_bound"]) if r["lower_bound"] != "" else None
        if obj == -math.inf:
            minus_inf.append(r)
        elif lb is not None and obj == lb:
            lower.append(r)
        elif lb is None or obj > lb:
            upper.append(r)
        else:
            raise ValueError(f"{run_name(r)}: objective below its lower bound")
    parts = []
    if lower:
        parts.append(f"its Lagrangian lower bound ({len(lower)} of {len(ended)})")
    if upper:
        parts.append(f"an upper bound ({run_names(upper)})")
    if minus_inf:
        parts.append(f"`-inf` ({run_names(minus_inf)})")
    if not parts:
        raise ValueError("no uncertified run reports an objective: rewrite Known issues")
    return series(parts, "or")


def load_ablation():
    return {name: load(path) for name, path in ABLATION.items()}


def bounded_pricing(rows, ablation):
    """The method page's bounded-pricing percentages.

    On intermodal, from both ablation rounds: the pricing share is the off arm's
    pricing time over its wall clock, summed over a (round, backend,
    formulation) group's cells, and the saving is one minus the on arm's wall
    clock over the off arm's, summed over a (round, backend) group.

    Elsewhere, from the main benchmark (`rows`), because the ablation covered
    only some of the planar and transportation instances: the largest pricing
    share of any (family, backend, formulation) group outside intermodal, its
    pricing time over its wall clock summed over the group's runs.
    """
    share = defaultdict(lambda: [0.0, 0.0])
    wall = defaultdict(lambda: [0.0, 0.0])
    for rnd, cells in ablation.items():
        for r in cells:
            if r["family"] != "intermodal":
                continue
            g = share[(rnd, r["solver"], r["formulation"])]
            g[0] += float(r["t_pr_off"])
            g[1] += float(r["t_tot_off"])
            w = wall[(rnd, r["solver"])]
            w[0] += float(r["t_tot_off"])
            w[1] += float(r["t_tot_on"])
    share = {k: 100 * pr / tot for k, (pr, tot) in share.items()}
    saving = {k: 100 * (1 - on / off) for k, (off, on) in wall.items()}

    elsewhere = defaultdict(lambda: [0.0, 0.0])
    for r in rows:
        if r["family"] != "intermodal" and r["time_pricing"] != "":
            g = elsewhere[(r["family"], r["solver"], r["formulation"])]
            g[0] += float(r["time_pricing"])
            g[1] += float(r["time"])
    if not elsewhere:
        raise ValueError("no pricing times outside intermodal")

    def half_up(v):
        return math.floor(v + 0.5)

    def pct_span(values, positive=False):
        if not values:
            raise ValueError("no ablation cells for a bounded-pricing number")
        lo, hi = half_up(min(values)), half_up(max(values))
        if positive and lo <= 0:
            raise ValueError("the bound no longer saves wall clock: rewrite the method page")
        return span(lo, hi, "–")

    copt, mosek = ("copt-cpu", "copt-gpu"), ("mosek",)
    dominant = [v for (_, s, _), v in share.items() if s in copt + mosek]
    small = max(100 * pr / tot for pr, tot in elsewhere.values())
    # The page's words: pricing "dominates" on intermodal, and "not elsewhere".
    if dominant and min(dominant) <= 50:
        raise ValueError("pricing no longer dominates intermodal: rewrite the method page")
    if small >= ELSEWHERE_SMALL:
        raise ValueError("pricing is no longer small outside intermodal: rewrite the method page")
    return {
        "bp-share": pct_span(dominant),
        "bp-saving-copt": pct_span([v for (_, s), v in saving.items() if s in copt], True),
        "bp-saving-mosek": pct_span([v for (_, s), v in saving.items() if s in mosek], True),
        "bp-share-elsewhere": f"{small:.1f}",
    }


def replace_block(text, name, block):
    start, end = f"<!-- {name}:start -->", f"<!-- {name}:end -->"
    i, j = text.find(start), text.find(end)
    if i < 0 or j < i:
        raise ValueError(f"markers {start} … {end} not found in order")
    if text.find(start, i + 1) >= 0 or text.find(end, j + 1) >= 0:
        raise ValueError(f"markers {start} … {end} appear more than once")
    if name in TABLES:
        return text[: i + len(start)] + "\n" + block + "\n" + text[j:]
    if "\n" in text[i:j]:
        raise ValueError(f"phrase markers {start} … {end} must sit on one line")
    return text[: i + len(start)] + block + text[j:]


def render(rows, ablation):
    return {"results-table": aggregate_table(rows), "family-table": family_table(rows),
            "claim": claim(rows), "uncertified": uncertified(rows),
            "uncertified-bounds": uncertified_bounds(rows),
            **bounded_pricing(rows, ablation)}


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", default=DEFAULT_CSV, help="the benchmark table")
    ap.add_argument("--check", action="store_true",
                    help="change nothing; exit 1 if a page's table or phrase differs")
    args = ap.parse_args()

    tables = render(load(args.csv), load_ablation())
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
        sys.exit(f"stale results numbers in {', '.join(stale)}: "
                 "run python3 scripts/results_table.py")


if __name__ == "__main__":
    main()

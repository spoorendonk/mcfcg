#!/usr/bin/env python3
"""Tests of scripts/results_table.py, which writes every results number on the pages.

The table is the README's one claim about performance, so two things are
pinned: the committed CSV still aggregates to the paper's main table
(arXiv:2509.24656v3, Table 2), and the marker replacement touches only what is
between the markers. ctest's Results.Table checks that the pages are current.

Run:  python3 -m unittest discover -s test/python -p '*_test.py'
"""

import os
import re
import sys
import unittest
from unittest import mock

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import results_table as rt  # noqa: E402

# Table 2 of the paper: (SGM time in s, solved of 44).
PAPER = {
    ("highs", "tree"): (31.8, 43), ("highs", "path"): (57.9, 38),
    ("mosek", "tree"): (14.0, 44), ("mosek", "path"): (22.4, 41),
    ("cuopt", "tree"): (15.2, 43), ("cuopt", "path"): (21.9, 40),
    ("copt-cpu", "tree"): (11.5, 44), ("copt-cpu", "path"): (22.1, 41),
    ("copt-gpu", "tree"): (14.1, 44), ("copt-gpu", "path"): (20.0, 42),
}


def row(solver="highs", form="tree", instance="g1", time="1.0", optimal="1", ok="True"):
    return {"solver": solver, "formulation": form, "family": "grid",
            "instance": instance, "time": time, "optimal": optimal, "pass": ok}


class CommittedTableTest(unittest.TestCase):
    def test_reproduces_the_paper(self):
        agg = rt.aggregate(rt.load(rt.DEFAULT_CSV))
        for cell, (t, k) in PAPER.items():
            with self.subTest(cell=cell):
                self.assertEqual(round(agg[cell][0], 1), t)
                self.assertEqual(agg[cell][1], k)
                self.assertEqual(agg[cell][2], 44)


class MetricTest(unittest.TestCase):
    def test_unsolved_runs_enter_at_the_limit(self):
        for bad in (row(optimal="0"), row(ok="False"), row(optimal="", ok="")):
            self.assertEqual(rt.charged_time(bad), rt.TIME_LIMIT)
        self.assertEqual(rt.charged_time(row(time="3.5")), 3.5)

    def test_shift(self):
        self.assertAlmostEqual(rt.sgm([0.0, 0.0]), 0.0)
        self.assertAlmostEqual(rt.sgm([6.0, 15.0]), (16 * 25) ** 0.5 - 10)

    def test_duplicate_cell_refused(self):
        with self.assertRaises(ValueError):
            rt.cells([row(), row()], lambda r: r["solver"])

    def test_paired_ratio_interval_and_counts(self):
        # Every instance with the same ratio: the interval collapses onto it.
        same = [(30.0, 10.0)] * 5
        r, lo, hi = rt.ratio_ci(same, resamples=200)
        self.assertAlmostEqual(r, 3.0)
        self.assertAlmostEqual(lo, 3.0)
        self.assertAlmostEqual(hi, 3.0)
        # Unequal ratios: the point is the ratio of the shifted means, the
        # interval contains it and is the same for the same seed.
        pairs = [(30.0, 10.0), (10.0, 10.0), (90.0, 10.0), (5.0, 6.0)]
        r, lo, hi = rt.ratio_ci(pairs, resamples=500)
        means = [rt.sgm([p for p, _ in pairs]), rt.sgm([t for _, t in pairs])]
        self.assertAlmostEqual(r, means[0] / means[1])
        self.assertLess(lo, r)
        self.assertLess(r, hi)
        self.assertEqual(rt.ratio_ci(pairs, resamples=500), (r, lo, hi))
        # Tied within 5% of the shifted times: 10 vs 10.9 shifted is 20 vs 20.9.
        # Solved beats unsolved even within 5%: tree at 6900 s, path at the limit.
        limit = rt.TIME_LIMIT
        self.assertEqual(rt.faster_tied_slower(
            [(30.0, 10.0, True, True), (10.9, 10.0, True, True),
             (10.0, 30.0, True, True), (limit, limit, False, False)]), (1, 2, 1))
        self.assertEqual(rt.faster_tied_slower(
            [(limit, 6900.0, False, True), (6900.0, limit, True, False)]), (1, 0, 1))

    def test_pairs_need_both_formulations(self):
        with self.assertRaises(ValueError):
            rt.paired([row(form="path"), row(form="tree", instance="g2")], "highs")
        self.assertEqual(
            rt.paired([row(form="path", time="3", optimal="0"), row(time="2")], "highs"),
            [(rt.TIME_LIMIT, 2.0, False, True)])

    def test_claim_names_the_backends_whose_interval_clears_1(self):
        rows = rt.load(rt.DEFAULT_CSV)
        stats = {name: rt.ratio_ci(rt.paired(rows, s)) for s, name in rt.BACKENDS}
        text = rt.claim(rows)
        named = re.search(r"interval above 1 on (.+?), and tree", text)[1]
        self.assertEqual(sorted(re.split(r", | and ", named)),
                         sorted(n for n, (_, lo, _) in stats.items() if lo > 1))
        ratios = sorted(round(r, 1) for r, _, _ in stats.values())
        self.assertIn(f"{ratios[0]} to {ratios[-1]} times", text)

    def test_claim_refused_once_tree_is_not_lower_everywhere(self):
        rows = [dict(r) for r in rt.load(rt.DEFAULT_CSV)]
        for r in rows:  # path as fast as tree on HiGHS: the ratio drops to 1
            if r["solver"] == "highs" and r["formulation"] == "path":
                twin = next(t for t in rows if t["solver"] == "highs"
                            and t["formulation"] == "tree" and t["instance"] == r["instance"])
                r.update(time=twin["time"], optimal=twin["optimal"], **{"pass": twin["pass"]})
        with self.assertRaises(ValueError):
            rt.claim(rows)

    def test_claim_refused_where_its_words_stop_holding(self):
        rows = rt.load(rt.DEFAULT_CSV)
        for stats, why in (((1.5, 0.9, 2.0), "no interval"),
                           ((1.04, 1.01, 1.1), "rounds to 1.0")):
            with self.subTest(why=why), mock.patch.object(rt, "ratio_ci", return_value=stats):
                with self.assertRaisesRegex(ValueError, why):
                    rt.claim(rows)
        agg = rt.aggregate(rows)
        agg[("highs", "path")] = (agg[("highs", "path")][0], 44, 44)
        with mock.patch.object(rt, "aggregate", return_value=agg):
            with self.assertRaisesRegex(ValueError, "path solves more"):
                rt.claim(rows)

    def test_span(self):
        self.assertEqual(rt.span(44, 44, "to"), "44")
        self.assertEqual(rt.span(43, 44, "to"), "43 or 44")
        self.assertEqual(rt.span(38, 42, "to"), "38 to 42")
        self.assertEqual(rt.span(1, 3, "–"), "1–3")
        self.assertEqual(rt.span(2, 2, "–"), "2")
        self.assertEqual(rt.span(1.4, 2.4, "to"), "1.4 to 2.4")  # ratios, not counts

    def test_family_count_differing_from_the_header_refused(self):
        rows = [r for r in rt.load(rt.DEFAULT_CSV)
                if not (r["solver"] == "mosek" and r["formulation"] == "path"
                        and r["instance"] == "grid1")]
        with self.assertRaises(ValueError):
            rt.family_table(rows)


class UncertifiedTest(unittest.TestCase):
    def runs(self):
        def bad(instance, time, exit_status="ok", solver="highs", form="tree"):
            return row(solver=solver, form=form, instance=instance, time=time,
                       optimal="0", ok="False") | {"exit_status": exit_status}
        return [row() | {"exit_status": "ok"}, bad("g2", "7300"), bad("g3", "20"),
                bad("g4", "", "error rc=3", "cuopt", "path"),
                bad("Sydney", "", "killed SIGKILL", "mosek", "path")]

    def test_counts_by_how_the_run_ended(self):
        self.assertEqual(rt.uncertified(self.runs()),
                         "4 of the 5 runs are not certified: 1 at the time limit, 1 earlier, "
                         "1 in an error (cuOpt path, `g4`), 1 killed (MOSEK path, `Sydney`)")

    def test_an_unrecorded_exit_status_is_not_called_an_error(self):
        runs = self.runs() + [row(instance="g5", time="", optimal="", ok="")
                              | {"exit_status": ""}]
        self.assertIn("1 with no exit status (HiGHS tree, `g5`)", rt.uncertified(runs))
        with self.assertRaisesRegex(ValueError, "does not know"):
            rt.uncertified(self.runs() + [row(optimal="0") | {"exit_status": "odd"}])

    def test_no_early_stop_is_refused_since_the_page_explains_them(self):
        runs = [r for r in self.runs() if r["instance"] != "g3"]
        with self.assertRaisesRegex(ValueError, "no run stopped early"):
            rt.uncertified(runs)

    def test_every_run_certified_is_refused_by_name(self):
        for fn in (rt.uncertified, rt.uncertified_bounds):
            with self.assertRaisesRegex(ValueError, "every run is certified"):
                fn([row() | {"exit_status": "ok"}])

    def test_reported_objective_is_named(self):
        def ended(obj, lb, instance):
            return row(instance=instance, optimal="0", ok="False") | {
                "exit_status": "ok", "objective": obj, "lower_bound": lb}
        runs = [ended("5.0", "5.000", "a"), ended("6.0", "5.0", "b"), ended("-inf", "", "c"),
                ended("7.0", "", "d"), ended("", "", "e")]
        self.assertEqual(rt.uncertified_bounds(runs),
                         "its Lagrangian lower bound (1 of 4), an upper bound "
                         "(HiGHS tree, `b`; HiGHS tree, `d`) or `-inf` (HiGHS tree, `c`)")
        with self.assertRaises(ValueError):
            rt.uncertified_bounds([ended("4.0", "5.0", "f")])


class BoundedPricingTest(unittest.TestCase):
    def cell(self, family, solver, form, pr, off, on):
        return {"family": family, "solver": solver, "formulation": form,
                "t_pr_off": str(pr), "t_tot_off": str(off), "t_tot_on": str(on)}

    def bench(self, family, solver, form, pricing, time):
        return row(solver=solver, form=form) | {
            "family": family, "time_pricing": str(pricing), "time": str(time)}

    def test_shares_and_savings_are_summed_per_group_not_averaged_per_cell(self):
        # The two copt-cpu cells: 9/10 and 66/90, so 75/100 summed, 82/100
        # averaged; their saving is 5/100 summed, (10% + 1/90) / 2 averaged.
        ablation = {
            "families": [self.cell("intermodal", "copt-cpu", "tree", 9, 10, 9),
                         self.cell("intermodal", "copt-cpu", "tree", 66, 90, 86),
                         self.cell("grid", "copt-gpu", "tree", 50, 100, 90)],
            "backends": [self.cell("intermodal", "mosek", "path", 85, 100, 98),
                         self.cell("intermodal", "highs", "path", 40, 100, 120)],
        }
        rows = [self.bench("grid", "copt-gpu", "tree", 1, 50),
                self.bench("grid", "copt-gpu", "tree", 2, 50),
                self.bench("planar", "highs", "path", 1, 200),
                self.bench("intermodal", "copt-cpu", "tree", 80, 100),
                self.bench("transportation", "mosek", "tree", "", 7200)]
        self.assertEqual(rt.bounded_pricing(rows, ablation), {
            "bp-share": "75–85", "bp-saving-copt": "5", "bp-saving-mosek": "2",
            "bp-share-elsewhere": "3.0"})

    def test_a_saving_that_turns_into_a_cost_is_refused(self):
        ablation = {"families": [self.cell("intermodal", "copt-cpu", "tree", 8, 10, 11)],
                    "backends": [self.cell("intermodal", "mosek", "tree", 8, 10, 9)]}
        with self.assertRaisesRegex(ValueError, "no longer saves"):
            rt.bounded_pricing([self.bench("grid", "highs", "tree", 1, 100)], ablation)
        # 0.3% would print as "saves 0%".
        ablation["families"] = [self.cell("intermodal", "copt-cpu", "tree", 800, 1000, 997)]
        with self.assertRaisesRegex(ValueError, "no longer saves"):
            rt.bounded_pricing([self.bench("grid", "highs", "tree", 1, 100)], ablation)

    def test_the_page_s_words_are_guarded(self):
        bench = [self.bench("grid", "highs", "tree", 1, 10)]
        weak = {"families": [self.cell("intermodal", "copt-cpu", "tree", 4, 10, 9)],
                "backends": []}
        with self.assertRaisesRegex(ValueError, "no longer dominates"):
            rt.bounded_pricing(bench, weak)
        strong = {"families": [self.cell("intermodal", "copt-cpu", "tree", 8, 10, 9)],
                  "backends": []}
        with self.assertRaisesRegex(ValueError, "no longer small"):
            rt.bounded_pricing([self.bench("grid", "highs", "tree", 2, 10)], strong)


class ReplaceBlockTest(unittest.TestCase):
    def test_replaces_only_between_markers(self):
        t = "results-table"
        text = f"a\n<!-- {t}:start -->\nold\n<!-- {t}:end -->\nb\n"
        self.assertEqual(rt.replace_block(text, t, "new"),
                         f"a\n<!-- {t}:start -->\nnew\n<!-- {t}:end -->\nb\n")

    def test_a_phrase_is_replaced_inside_its_line(self):
        text = "- is <!-- p:start -->old<!-- p:end -->% of it\n"
        self.assertEqual(rt.replace_block(text, "p", "1–3"),
                         "- is <!-- p:start -->1–3<!-- p:end -->% of it\n")
        with self.assertRaises(ValueError):
            rt.replace_block("<!-- p:start -->\nold\n<!-- p:end -->", "p", "x")

    def test_no_line_starts_with_a_phrase_marker(self):
        # A line starting with `<!--` opens a raw HTML block in CommonMark and
        # MyST: the phrase after it would render as raw text, or split the
        # paragraph, and no -W build notices.
        for page, names in rt.PAGES.items():
            with open(os.path.join(REPO, page)) as f:
                lines = f.read().splitlines()
            for name in set(names) - rt.TABLES:
                for line in lines:
                    if f"<!-- {name}:start -->" in line:
                        # Strip list items, ordered ones and block quotes too.
                        rest = re.sub(r"^\s*(?:(?:[-*+>]|\d+[.)])\s*)*", "", line)
                        with self.subTest(page=page, name=name):
                            self.assertFalse(rest.startswith("<!--"), line)

    def test_every_page_carries_its_markers_once(self):
        for page, names in rt.PAGES.items():
            with open(os.path.join(REPO, page)) as f:
                text = f.read()
            for name in names:
                with self.subTest(page=page, name=name):
                    rt.replace_block(text, name, "x")

    def test_missing_or_repeated_markers_refused(self):
        for text in ("no markers", "<!-- t:end --><!-- t:start -->",
                     "<!-- t:start --><!-- t:end --><!-- t:start --><!-- t:end -->"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                rt.replace_block(text, "t", "x")


if __name__ == "__main__":
    unittest.main()

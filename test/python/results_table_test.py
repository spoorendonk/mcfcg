#!/usr/bin/env python3
"""Tests of scripts/results_table.py, which writes the README's results table.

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

    def test_readme_claim_matches_the_table(self):
        # The Claim line sits outside the generated table; hold its numbers to it.
        rows = rt.load(rt.DEFAULT_CSV)
        stats = {name: rt.ratio_ci(rt.paired(rows, s)) for s, name in rt.BACKENDS}
        with open(os.path.join(REPO, "README.md")) as f:
            claim = " ".join(next(p for p in f.read().split("\n- ")
                                  if p.startswith("**Claim:**")).split())
        ratios = sorted(round(r, 1) for r, _, _ in stats.values())
        self.assertIn(f"{ratios[0]} to {ratios[-1]} times", claim)
        named = re.search(r"interval above 1 on (.+?), and tree", claim)[1]
        names = re.split(r", | and ", named)
        self.assertEqual(sorted(names), sorted(n for n, (_, lo, _) in stats.items() if lo > 1))

    def test_family_count_differing_from_the_header_refused(self):
        rows = [r for r in rt.load(rt.DEFAULT_CSV)
                if not (r["solver"] == "mosek" and r["formulation"] == "path"
                        and r["instance"] == "grid1")]
        with self.assertRaises(ValueError):
            rt.family_table(rows)


class ReplaceBlockTest(unittest.TestCase):
    def test_replaces_only_between_markers(self):
        text = "a\n<!-- t:start -->\nold\n<!-- t:end -->\nb\n"
        self.assertEqual(rt.replace_block(text, "t", "new"),
                         "a\n<!-- t:start -->\nnew\n<!-- t:end -->\nb\n")

    def test_missing_or_repeated_markers_refused(self):
        for text in ("no markers", "<!-- t:end --><!-- t:start -->",
                     "<!-- t:start --><!-- t:end --><!-- t:start --><!-- t:end -->"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                rt.replace_block(text, "t", "x")


if __name__ == "__main__":
    unittest.main()

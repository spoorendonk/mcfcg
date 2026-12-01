#!/usr/bin/env python3
"""Tests of scripts/results_table.py, which writes the README's results table.

The table is the README's one claim about performance, so two things are
pinned: the committed CSV still aggregates to the paper's main table
(arXiv:2509.24656v3, Table 2), and the marker replacement touches only what is
between the markers. ctest's Results.Table checks that the pages are current.

Run:  python3 -m unittest discover -s test/python -p '*_test.py'
"""

import os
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

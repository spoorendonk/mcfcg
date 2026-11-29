#!/usr/bin/env python3
"""Tests of scripts/check_reproduction.py, the README's reproduction gate.

It decides whether a fresh benchmark sweep reproduced the committed objectives,
so its two failure modes are both silent: a failure scored as a pass makes a
broken build look reproduced, and a faithful rerun scored as a failure sends a
reader hunting a discrepancy that is not there. The verdict table in
`compare` and the exit status of the command are pinned here, including the
claim its comments make that a byte-identical rerun of the whole committed
matrix passes.

Run:  python3 -m unittest discover -s test/python -p '*_test.py'
"""

import csv
import io
import os
import subprocess
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SCRIPT = os.path.join(REPO, "scripts", "check_reproduction.py")
sys.path.insert(0, os.path.join(REPO, "scripts"))

import check_reproduction as cr  # noqa: E402


def row(objective, optimal="1"):
    return {"objective": objective, "optimal": optimal}


class CompareTest(unittest.TestCase):
    def verdict(self, fresh, ref, tol=1e-3):
        return cr.compare(fresh, ref, tol)[0]

    def test_certified_cells_gate_on_the_tolerance(self):
        self.assertEqual(self.verdict(row("100.05"), row("100")), "ok")
        self.assertEqual(self.verdict(row("100.2"), row("100")), "diff")

    def test_small_objectives_use_an_absolute_floor(self):
        # max(1, |want|): near zero the error is absolute, not relative.
        self.assertEqual(self.verdict(row("0.0005"), row("0")), "ok")

    def test_an_uncertified_side_never_gates(self):
        self.assertEqual(self.verdict(row("200", optimal="0"), row("100")), "advisory")
        self.assertEqual(self.verdict(row("200"), row("100", optimal="0")), "advisory")
        note = cr.compare(row("200", optimal="0"), row("100"), 1e-3)[2]
        self.assertIn("LOST CERTIFICATION", note)

    def test_missing_objectives(self):
        self.assertEqual(self.verdict(row(""), row("")), "ok")
        self.assertEqual(self.verdict(row("1"), row("")), "advisory")
        self.assertEqual(self.verdict(row(""), row("1")), "diff")
        self.assertEqual(self.verdict(row("junk"), row("1")), "diff")

    def test_non_finite_objectives(self):
        self.assertEqual(self.verdict(row("nan"), row("nan")), "ok")
        self.assertEqual(self.verdict(row("-inf"), row("-inf")), "ok")
        self.assertEqual(self.verdict(row("5"), row("-inf")), "advisory")
        self.assertEqual(self.verdict(row("inf"), row("5")), "diff")
        self.assertEqual(self.verdict(row("nan"), row("5")), "diff")


class CommandTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(cr.DEFAULT_REFERENCE, newline="") as f:
            reader = csv.DictReader(f)
            cls.fields = reader.fieldnames
            cls.reference = list(reader)

    def check(self, rows, *args):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "fresh.csv")
            with open(path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=self.fields)
                writer.writeheader()
                writer.writerows(rows)
            return subprocess.run([sys.executable, SCRIPT, path, "--quiet", *args],
                                  capture_output=True, text=True, timeout=60, check=False)

    def certified_cells(self, count):
        return [dict(r) for r in self.reference if r["optimal"] == "1"][:count]

    def test_the_committed_matrix_reproduces_itself(self):
        proc = self.check(self.reference)
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertTrue(proc.stdout.rstrip().endswith("\nREPRODUCED"), proc.stdout)
        self.assertNotIn("not run", proc.stdout)

    def test_a_subset_reproduces_and_reports_the_rest_as_not_run(self):
        proc = self.check(self.certified_cells(3))
        self.assertEqual(proc.returncode, 0, proc.stdout)
        self.assertIn("matched   : 3", proc.stdout)
        self.assertIn(f"not run   : {len(self.reference) - 3} ", proc.stdout)

    def test_a_wrong_objective_fails(self):
        cells = self.certified_cells(2)
        cells[0]["objective"] = str(float(cells[0]["objective"]) * 1.01 + 1)
        proc = self.check(cells)
        self.assertEqual(proc.returncode, 1, proc.stdout)
        self.assertIn("  DIFF  ", proc.stdout)
        self.assertTrue(proc.stdout.rstrip().endswith("NOT REPRODUCED"), proc.stdout)

    def test_the_tolerance_flag_is_honoured(self):
        cells = self.certified_cells(1)
        want = float(cells[0]["objective"])
        cells[0]["objective"] = repr(want + 1e-4 * max(1.0, abs(want)))
        self.assertEqual(self.check(cells).returncode, 0)
        self.assertEqual(self.check(cells, "--tol", "1e-5").returncode, 1)

    def test_a_cell_absent_from_the_reference_fails(self):
        cells = self.certified_cells(1)
        cells[0]["instance"] = "no-such-instance"
        proc = self.check(cells)
        self.assertEqual(proc.returncode, 1, proc.stdout)
        self.assertIn("unknown   : 1", proc.stdout)

    def test_a_csv_without_the_key_columns_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "bad.csv")
            with open(path, "w") as f:
                f.write("instance,objective\ngrid1,1\n")
            proc = subprocess.run([sys.executable, SCRIPT, path], capture_output=True,
                                  text=True, timeout=60, check=False)
        self.assertNotEqual(proc.returncode, 0)
        self.assertIn("not a benchmark CSV", proc.stderr)


if __name__ == "__main__":
    unittest.main()

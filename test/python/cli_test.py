#!/usr/bin/env python3
"""End-to-end tests of the two command-line tools, mcfcg_cli and mcfcg_clean.

The CMake tests CLI.Help* and friends cover argument parsing; these run the
built binaries on real instances and read what they print: the stdout CSV a
solve emits, the --stats-only CSV, the --write-mps file, and mcfcg_clean's
output, which must solve. The objectives are compared against the committed
reference values (data/*/optimal.csv) or a hand-solved instance.

ctest runs this file as CLI.EndToEnd, naming the binaries in MCFCG_CLI and
MCFCG_CLEAN and the LP backends compiled in (comma-separated) in
MCFCG_CLI_SOLVERS; every backend there gets the same solve checks, so a
cuOpt build runs them on the GPU. Without MCFCG_CLI the tests skip, which is
what Python.Scripts' discovery of this file sees; CLI.EndToEnd fails on a
skip.

Run:  MCFCG_CLI=build/mcfcg_cli MCFCG_CLEAN=build/mcfcg_clean \\
      python3 -m unittest discover -s test/python -p cli_test.py
"""

import csv
import gzip
import io
import os
import re
import subprocess
import sys
import tempfile
import unittest
import unittest.mock

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import benchmark_solvers as bs  # noqa: E402

CLI = os.environ.get("MCFCG_CLI", "")
CLEAN = os.environ.get("MCFCG_CLEAN", "")
SOLVERS = [s for s in os.environ.get("MCFCG_CLI_SOLVERS", "highs").split(",") if s]

GRID1 = os.path.join(REPO, "data", "commalab", "grid", "grid1")
WINNIPEG = os.path.join(REPO, "data", "transportation", "Winnipeg_net.tntp.gz")

# The solve CSV's columns, in order: a parser downstream reads them by name.
SOLVE_COLUMNS = ["instance", "formulation", "iterations", "columns", "objective",
                 "lower_bound", "optimal", "time", "time_lp", "time_pricing",
                 "time_separation"]

# Relative objective tolerance against a reference. The barrier backends stop
# at a 1e-4 tolerance; the committed grid1 cells land within 1e-6 of the
# optimum on every backend (MOSEK path, the widest, at 6.4e-7).
REL_TOL = 1e-5
# A certified run's UB-LB gap: RELATIVE_FEAS_TOL, the gap at which CG stops.
# The LB carries a rounding margin, so on a small objective the gap is wider
# than REL_TOL (5e-4 on the objective-15 instance below).
GAP_TOL = 1e-4

# Four vertices; vertex 4 has no arcs, so commodity 1->4 is unreachable.
# Arc 2->3 (capacity 3) binds: of commodity 1->3's 4 units, 2 go 1->2->3 at
# cost 2 and 2 go direct at cost 5, and commodity 2->3's unit takes 2->3 at
# cost 1, for 2*2 + 2*5 + 1 = 15. Arc 1->3 is uncapacitated (-1).
DISCONNECTED = """\
4
3
3
1 2 1 10
2 3 1 3
1 3 5 -1
1 3 4
1 4 2
2 3 1
"""
DISCONNECTED_CLEAN_OPTIMUM = 15.0


def reference(family_dir, instance):
    with open(os.path.join(REPO, "data", family_dir, "optimal.csv"), newline="") as f:
        return {row["instance"]: float(row["optimal"]) for row in csv.DictReader(f)}[instance]


def run(binary, *args):
    return subprocess.run([binary, *args], capture_output=True, text=True, timeout=120,
                          check=False)


def one_row(stdout):
    """The single data row of a one-row CSV on stdout, by column name."""
    rows = list(csv.DictReader(io.StringIO(stdout)))
    if len(rows) != 1:
        raise AssertionError(f"expected one CSV row, got {len(rows)}:\n{stdout}")
    return rows[0]


@unittest.skipUnless(CLI and CLEAN, "MCFCG_CLI and MCFCG_CLEAN name the built binaries")
class CliTestCase(unittest.TestCase):
    def solve(self, instance, *args):
        """Solve with mcfcg_cli, assert success, and return the CSV row."""
        proc = run(CLI, instance, "--threads", "1", *args)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.splitlines()[0].split(","), SOLVE_COLUMNS)
        return one_row(proc.stdout), proc.stderr

    def assert_optimal(self, row, expected):
        self.assertEqual(row["optimal"], "1")
        objective = float(row["objective"])
        self.assertLess(abs(objective - expected) / max(1.0, abs(expected)), REL_TOL,
                        f"objective {objective} vs reference {expected}")
        # A certified run's bound is valid and within the stopping gap.
        lower_bound = float(row["lower_bound"])
        self.assertLessEqual(lower_bound, objective)
        self.assertLess((objective - lower_bound) / max(1.0, abs(objective)), GAP_TOL)


class SolveTest(CliTestCase):
    def test_grid1_reaches_the_reference_optimum_on_every_backend(self):
        expected = reference(os.path.join("commalab", "grid"), "grid1")
        for solver in SOLVERS:
            for formulation in ("path", "tree"):
                with self.subTest(solver=solver, formulation=formulation):
                    row, stderr = self.solve(GRID1, "--solver", solver,
                                             "--formulation", formulation)
                    self.assertEqual(row["instance"], GRID1)
                    self.assertEqual(row["formulation"], formulation)
                    self.assert_optimal(row, expected)
                    self.assertIn(f"Solver: {solver}", stderr)
                    self.assertIn("[lp-config]", stderr)

    def test_pricer_heavy_and_bounded_pricing_reach_the_same_optimum(self):
        expected = reference(os.path.join("commalab", "grid"), "grid1")
        row, stderr = self.solve(GRID1, "--formulation", "tree",
                                 "--strategy", "pricer-heavy", "--bounded-pricing")
        self.assert_optimal(row, expected)
        self.assertIn("[bounded-pricing] enabled=1", stderr)

    def test_verbose_solver_logs_to_stderr_and_leaves_stdout_to_the_row(self):
        for solver in SOLVERS:
            with self.subTest(solver=solver):
                row, stderr = self.solve(GRID1, "--solver", solver, "--verbose-solver")
                self.assertEqual(row["optimal"], "1")
                # The backend's log shares stderr with the iteration table,
                # which the benchmark scripts read back.
                table = bs.parse_iteration_table(stderr)
                self.assertEqual([r["iteration"] for r in table],
                                 list(range(1, int(row["iterations"]) + 1)))
                if solver == "highs":
                    self.assertIn("Running HiPO", stderr)

    # #71: an option mcfcg does not own goes to HiGHS, next to mcfcg's own.
    # output_flag is mcfcg's --verbose-solver underneath, so HiGHS' log on
    # stderr shows the option arrived and overrode mcfcg's setting.
    def test_highs_option_passes_through_beside_an_mcfcg_option(self):
        expected = reference(os.path.join("commalab", "grid"), "grid1")
        row, stderr = self.solve(GRID1, "--formulation", "tree", "--output_flag", "true")
        self.assertEqual(row["formulation"], "tree")
        self.assert_optimal(row, expected)
        self.assertIn("[lp-options] backend=highs output_flag=true", stderr)
        self.assertIn("Running HiPO", stderr)

    # #73: the banner names the method HiGHS' own log says it ran, for every
    # value --help lists and for ipm, which runs HiPO since HiGHS 1.16.
    def test_highs_banner_names_the_method_that_runs(self):
        expected = reference(os.path.join("commalab", "grid"), "grid1")
        marks = {"hipo": "Running HiPO", "ipx": "IPX model has",
                 "simplex": "Using dual simplex solver", "pdlp": "Solving with cuPDLP-C"}
        for value, method in [*((m, m) for m in marks), ("ipm", "hipo")]:
            with self.subTest(value=value), \
                    unittest.mock.patch.dict(os.environ, MCFCG_HIGHS_SOLVER=value):
                row, stderr = self.solve(GRID1, "--formulation", "tree", "--verbose-solver")
                self.assertEqual(row["optimal"], "1")
                self.assertIn(f" method={method} ", stderr)
                self.assertIn(marks[method], stderr)
                if method != "hipo":
                    self.assertNotIn("Running HiPO", stderr)
                # Not assert_optimal: simplex stops 5.5e-5 above the optimum,
                # inside the gap that certifies it.
                self.assertLess(abs(float(row["objective"]) - expected) / expected, GAP_TOL)

    def test_iteration_cap_stops_uncertified(self):
        row, _ = self.solve(GRID1, "--max-iters", "1")
        self.assertEqual(row["iterations"], "1")
        self.assertEqual(row["optimal"], "0")

    def test_a_run_stopped_before_its_first_iteration_counts_the_seed_columns(self):
        row, _ = self.solve(GRID1, "--max-iters", "0")
        self.assertEqual(row["optimal"], "0")
        self.assertGreater(int(row["columns"]), 0)


class StatsAndMpsTest(CliTestCase):
    def stats(self, instance, *args):
        proc = run(CLI, instance, "--stats-only", *args)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        return one_row(proc.stdout), proc.stderr

    def test_stats_only_reports_the_instance_without_solving(self):
        for formulation in ("path", "tree"):
            with self.subTest(formulation=formulation):
                row, stderr = self.stats(GRID1, "--formulation", formulation)
                # grid1's header: 25 vertices, 80 arcs, 50 commodities.
                self.assertEqual((row["vertices"], row["arcs"], row["commodities"]),
                                 ("25", "80", "50"))
                self.assertEqual(row["formulation"], formulation)
                # Fewer structural rows (50 commodities, or the sources) than
                # capacitated arcs: one slack per structural row.
                self.assertEqual(row["slack_mode"], "CommodityRows")
                self.assertNotIn("[bounded-pricing]", stderr)

    def test_tntp_net_path_finds_its_trips_file_and_coefficient(self):
        row, stderr = self.stats(WINNIPEG)
        trips = WINNIPEG.replace("_net.tntp.gz", "_trips.tntp.gz")
        self.assertIn(f"trips={trips} coef=2000.0", stderr)
        self.assertGreater(int(row["commodities"]), 0)

    def test_write_mps_matches_the_stats_dimensions(self):
        stats, _ = self.stats(GRID1)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "grid1.mps.gz")
            proc = run(CLI, GRID1, "--write-mps", path)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertEqual(proc.stdout, "", "--write-mps must not solve")
            with gzip.open(path, "rt") as f:
                lines = f.read().splitlines()
        self.assertEqual(lines[-1], "ENDATA")
        sections = {name: lines.index(name) for name in ("ROWS", "COLUMNS", "RHS")}
        rows = lines[sections["ROWS"] + 1:sections["COLUMNS"]]
        self.assertEqual(rows[0].split(), ["N", "COST"])
        self.assertEqual(len(rows) - 1, int(stats["source_lp_rows"]))
        columns = {line.split()[0] for line in lines[sections["COLUMNS"] + 1:sections["RHS"]]}
        self.assertEqual(len(columns), int(stats["source_lp_cols"]))


class ErrorTest(CliTestCase):
    def test_missing_instance_is_an_error_not_a_crash(self):
        proc = run(CLI, os.path.join(REPO, "no-such-instance"))
        self.assertEqual(proc.returncode, 1)
        self.assertIn("error: Cannot open file", proc.stderr)
        self.assertEqual(proc.stdout, "")

    def test_disconnected_commodity_is_an_error_naming_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirty = os.path.join(tmp, "dirty.txt")
            with open(dirty, "w") as f:
                f.write(DISCONNECTED)
            for formulation in ("path", "tree"):
                with self.subTest(formulation=formulation):
                    proc = run(CLI, dirty, "--formulation", formulation)
                    self.assertEqual(proc.returncode, 1)
                    self.assertIn("error: infeasible instance: commodity 2 (vertex 1 to 4",
                                  proc.stderr)
                    self.assertIn("mcfcg_clean", proc.stderr)
                    self.assertEqual(proc.stdout, "", "no row for a refused instance")

    def test_vertex_outside_the_graph_is_an_error_in_every_mode(self):
        zero_based = "3\n2\n1\n0 1 1 10\n1 2 1 10\n0 2 1\n"
        bad_commodity = DISCONNECTED.replace("1 4 2\n", "2147483648 3 5\n")
        with tempfile.TemporaryDirectory() as tmp:
            bad = os.path.join(tmp, "bad.txt")
            mps = os.path.join(tmp, "bad.mps")
            for text in (zero_based, bad_commodity):
                with open(bad, "w") as f:
                    f.write(text)
                for args in ((), ("--stats-only",), ("--write-mps", mps)):
                    with self.subTest(text=text, args=args):
                        proc = run(CLI, bad, *args)
                        self.assertEqual(proc.returncode, 1, proc.stderr)
                        self.assertIn("error: invalid instance", proc.stderr)
                        self.assertEqual(proc.stdout, "")
                        self.assertFalse(os.path.exists(mps))

    def test_negative_demand_is_an_error_in_every_mode(self):
        negative = "3\n2\n1\n1 2 1 -1\n2 3 1 -1\n1 3 -4\n"
        with tempfile.TemporaryDirectory() as tmp:
            bad = os.path.join(tmp, "bad.txt")
            mps = os.path.join(tmp, "bad.mps")
            cleaned = os.path.join(tmp, "out.txt")
            with open(bad, "w") as f:
                f.write(negative)
            for args in ((), ("--formulation", "tree"), ("--stats-only",), ("--write-mps", mps)):
                with self.subTest(args=args):
                    proc = run(CLI, bad, *args)
                    self.assertEqual(proc.returncode, 1, proc.stderr)
                    self.assertIn("error: invalid instance: commodity 1 has demand -4",
                                  proc.stderr)
                    self.assertEqual(proc.stdout, "")
                    self.assertFalse(os.path.exists(mps))
            proc = run(CLEAN, bad, "--output", cleaned)
            self.assertEqual(proc.returncode, 1, proc.stderr)
            self.assertFalse(os.path.exists(cleaned))

    def test_unknown_formulation_is_an_error(self):
        proc = run(CLI, GRID1, "--formulation", "arc")
        self.assertEqual(proc.returncode, 1)
        self.assertIn("Unknown formulation: arc", proc.stderr)
        proc = run(CLI, GRID1, "--stats-only", "--formulation", "arc")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(proc.stdout, "")

    # #71: an option neither mcfcg nor HiGHS knows, or a value HiGHS refuses,
    # fails before the instance is read (none is given here), with no row.
    def test_option_neither_mcfcg_nor_highs_knows_is_an_error(self):
        proc = run(CLI, "no-such-instance", "--no_such_option", "1")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(proc.stdout, "")
        self.assertIn("Unknown option '--no_such_option': neither mcfcg nor HiGHS", proc.stderr)
        proc = run(CLI, "no-such-instance", "--presolve", "maybe")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(proc.stdout, "")
        self.assertIn("HiGHS option '--presolve': 'maybe' is not a valid value", proc.stderr)
        proc = run(CLI, "no-such-instance", "--run_crossover", "on")
        self.assertEqual(proc.returncode, 1)
        self.assertEqual(proc.stdout, "")
        self.assertIn("HiGHS option '--run_crossover' cannot be set", proc.stderr)

    # Last on the line, with no value: a typo of a value-less flag is unknown,
    # an option mcfcg or HiGHS has is missing its value.
    def test_trailing_option_without_a_value_says_which_it_is(self):
        for flag, said in (("--bounded_pricing", "Unknown option '--bounded_pricing'"),
                           ("--max-iters", "Option '--max-iters' requires a value"),
                           ("--presolve", "Option '--presolve' requires a value")):
            with self.subTest(flag=flag):
                proc = run(CLI, GRID1, flag)
                self.assertEqual(proc.returncode, 1)
                self.assertEqual(proc.stdout, "")
                self.assertIn(said, proc.stderr)

    # Refused before anything else runs, built in or not, --write-mps included,
    # which configures no solver.
    def test_highs_option_under_another_backend_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            mps = os.path.join(tmp, "out.mps")
            for solver in ("copt", "cuopt", "mosek"):
                for extra in ([], ["--write-mps", mps]):
                    with self.subTest(solver=solver, extra=extra):
                        proc = run(CLI, GRID1, "--solver", solver, "--presolve", "on", *extra)
                        self.assertEqual(proc.returncode, 1)
                        self.assertEqual(proc.stdout, "")
                        self.assertIn("is a HiGHS option, and the solver is " + solver,
                                      proc.stderr)
                        self.assertNotIn("Instance:", proc.stderr)
                        self.assertFalse(os.path.exists(mps))

    def test_backend_not_compiled_in_is_an_error(self):
        for solver in sorted({"copt", "cuopt", "mosek"} - set(SOLVERS)):
            with self.subTest(solver=solver):
                proc = run(CLI, GRID1, "--solver", solver)
                self.assertEqual(proc.returncode, 1)
                self.assertIn("not available. Rebuild with", proc.stderr)


class CleanTest(CliTestCase):
    def test_clean_drops_unreachable_commodities_and_the_result_solves(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirty = os.path.join(tmp, "dirty.txt")
            cleaned = os.path.join(tmp, "out.txt")
            with open(dirty, "w") as f:
                f.write(DISCONNECTED)
            proc = run(CLEAN, dirty, "--output", cleaned)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("Removed 1 unreachable commodities, kept 2", proc.stderr)
            for formulation in ("path", "tree"):
                with self.subTest(formulation=formulation):
                    row, _ = self.solve(cleaned, "--formulation", formulation)
                    self.assert_optimal(row, DISCONNECTED_CLEAN_OPTIMUM)

    def test_clean_refuses_a_vertex_outside_the_graph(self):
        for commodity in ("1 -1 5", "1 4294967295 5", "2147483648 3 5", "0 3 5"):
            with self.subTest(commodity=commodity), tempfile.TemporaryDirectory() as tmp:
                bad = os.path.join(tmp, "bad.txt")
                cleaned = os.path.join(tmp, "out.txt")
                with open(bad, "w") as f:
                    f.write(DISCONNECTED.replace("1 4 2\n", commodity + "\n"))
                proc = run(CLEAN, bad, "--output", cleaned)
                self.assertEqual(proc.returncode, 1, proc.stderr)
                self.assertIn("error: ", proc.stderr)
                self.assertFalse(os.path.exists(cleaned))

    def test_clean_defaults_its_output_beside_the_input(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirty = os.path.join(tmp, "dirty.txt")
            with open(dirty, "w") as f:
                f.write(DISCONNECTED)
            proc = run(CLEAN, dirty)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(os.path.isfile(os.path.join(tmp, "dirty_cleaned.txt")))

    def test_clean_default_output_ignores_a_dot_in_the_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = os.path.join(tmp, "a.b")
            os.mkdir(directory)
            plain = os.path.join(directory, "plain")
            with open(plain, "w") as f:
                f.write(DISCONNECTED)
            proc = run(CLEAN, plain)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertTrue(os.path.isfile(plain + "_cleaned.txt"))


class ReadmeTest(CliTestCase):
    # The README's command-line example, run as written from the directory the
    # clone sits in, and its shown output: the header word for word, the row's
    # instance, formulation and optimal flag exactly, its objective to 1e-6.
    def test_readme_command_prints_what_the_readme_shows(self):
        with open(os.path.join(REPO, "README.md")) as f:
            block = re.search(r"```console\n\$ (.*?)\n(.*?)```", f.read(), re.DOTALL)
        self.assertIsNotNone(block)
        command, shown = block[1].split(), block[2].splitlines()
        self.assertEqual(command[0], "mcfcg/build/mcfcg_cli")
        self.assertEqual(command[-1], "2>/dev/null")
        args = [a.replace("mcfcg/", REPO + "/", 1) if a.startswith("mcfcg/") else a
                for a in command[1:-1]]
        proc = run(CLI, *args)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        header, row = proc.stdout.splitlines()
        self.assertEqual(header, shown[0])
        got, want = row.split(","), shown[1].split(",")
        got[0] = got[0].replace(REPO + "/", "mcfcg/", 1)
        for i in (0, 1, 6):
            self.assertEqual(got[i], want[i], header.split(",")[i])
        self.assertAlmostEqual(float(got[4]) / float(want[4]), 1.0, delta=1e-6)


    # The C++ reference page's example (ctest builds it as cpp_example), run on
    # the README's instance: it must exit 0 and print the README's objective,
    # to 1e-6.
    def test_cpp_page_example_solves_grid1(self):
        example = os.environ.get("MCFCG_CPP_EXAMPLE", "")
        if not example:
            self.skipTest("MCFCG_CPP_EXAMPLE not set")
        with open(os.path.join(REPO, "README.md")) as f:
            shown = re.search(r"```console\n\$ .*?\n.*?\n(.*?)\n```", f.read(), re.DOTALL)
        self.assertIsNotNone(shown)
        proc = run(example, os.path.join(REPO, "data", "commalab", "grid", "grid1"))
        self.assertEqual(proc.returncode, 0, proc.stderr)
        printed = re.fullmatch(r"optimal (\S+) \(lower bound \S+\)\n", proc.stdout)
        self.assertIsNotNone(printed, proc.stdout)
        want = float(shown[1].split(",")[4])
        self.assertAlmostEqual(float(printed[1]) / want, 1.0, delta=1e-6)

class HelpTest(CliTestCase):
    # docs/options.md is --help itself (ctest Options.Doc); the method page's
    # feature table names options too, and must name only real ones.
    def test_method_page_names_only_options_in_help(self):
        proc = run(CLI, "--help")
        self.assertEqual(proc.returncode, 0)
        flags = set(re.findall(r"^\s+(?:-h, )?(--[a-z-]+)", proc.stdout, re.MULTILINE))
        self.assertIn("--formulation", flags)
        with open(os.path.join(REPO, "docs", "method.md")) as f:
            page = f.read()
        table = page[:page.index("## Formulations")]
        named = set(re.findall(r"`(--[a-z-]+)`", table))
        self.assertIn("--bounded-pricing", named)
        self.assertLessEqual(named, flags)

    # --version prints the project(VERSION) CMakeLists.txt sets and the HiGHS
    # tag it fetches, on stdout, and exits 0 -- after an instance argument too,
    # as --help does, without reading the instance. Off the release tag, in a
    # git checkout, the version carries the commit (cmake/Version.cmake). The
    # suffix is required only when this checkout is off the tag now; on the
    # tag, or without git (a tarball), it is optional, since a tag made after
    # the build is not the binary's fault.
    def test_version_prints_mcfcg_and_highs_versions(self):
        with open(os.path.join(REPO, "CMakeLists.txt")) as f:
            cmake = f.read()
        version = re.search(r"^project\(mcfcg VERSION (\S+) ", cmake, re.MULTILINE)[1]
        highs = re.search(r"HiGHS\.git\n\s+GIT_TAG v(\S+)\n", cmake)[1]
        suffix = r"\+ \([0-9a-f]{7,}\)"
        try:
            off_tag = os.path.exists(os.path.join(REPO, ".git")) and subprocess.run(
                ["git", "-C", REPO, "describe", "--tags", "--exact-match",
                 "--match", f"v{version}", "HEAD"], capture_output=True).returncode != 0
        except FileNotFoundError:  # no git
            off_tag = False
        expected = re.escape(version) + (suffix if off_tag else f"({suffix})?")
        for args in (["--version"], ["no-such-instance", "--version"]):
            with self.subTest(args=args):
                proc = run(CLI, *args)
                self.assertEqual(proc.returncode, 0, proc.stderr)
                self.assertEqual(proc.stderr, "")
                lines = proc.stdout.splitlines()
                self.assertRegex(lines[0], rf"^mcfcg_cli {expected}$")
                self.assertRegex(lines[1], rf"^HiGHS {re.escape(highs)}-\S+$")
                self.assertEqual(len(lines), 2, proc.stdout)


if __name__ == "__main__":
    unittest.main()

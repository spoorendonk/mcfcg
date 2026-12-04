#!/usr/bin/env python3
"""The bounded-pricing ablation's failure modes are all sign errors and silent zeros.

Fourth file in this tier (see test/python/log_headers_test.py for the template).
This analyzer is the only consumer of the ablation's run logs (on disk, not
committed), and
the numbers it derives are the sole evidence for shipping bounded pricing
disabled. Every way it can be wrong is quiet:

  * `per_price_us` built from the wrong counter -- `fired` instead of `priced`, say
    -- still produces a plausible column, but it is no longer the
    trajectory-immune metric the whole argument rests on;
  * an off-arm log read as an on-arm one (the `enabled=` field is optional in
    older logs) pairs an arm against itself and reports a 0% effect;
  * off and on swapped anywhere in the pairing flips the sign of every delta,
    turning "rejected" into "adopt it".

Run:  python3 -m unittest discover -s test/python -p '*_test.py'
"""

import collections
import contextlib
import csv
import io
import os
import shutil
import sys
import tempfile
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(REPO, "scripts"))

import analyze_bounded_pricing_ablation as abl  # noqa: E402

# A minimal but real-shaped run log: the CLI's 2-line result CSV, the summary
# line, two iteration rows, and the bounded-pricing banner.
LOG_TEMPLATE = """\
# cmd: build/mcfcg_cli data/intermodal/BUS-2632-0.txt.gz --formulation tree
Instance: 119865 vertices, 397362 arcs, 5256 commodities, 2628 sources
   It           UB           LB       LP_obj   #col   #row  #slk   +col   -col   +cut   -cut    t_LP    t_PR    t_SP   t_Tot     t_acc
    1   1.0000e+00   0.0000e+00   1.0000e+00    100     10     0    100      0      0      0   0.100   0.200   0.000   0.300     0.300
    2   1.0000e+00   1.0000e+00   1.0000e+00    120     10     0    {last_col}      0      0      0   0.100   0.200   0.000   0.300     0.600
CG optimal after 2 iterations. UB=71026.500000 LB=71021.870000 gap=1.0e+00 tol=1.0e+00  \
t_LP=0.200  t_PR={t_pr}  t_SP=0.000  t_Tot={t_tot}
[bounded-pricing] enabled={enabled} fired={fired} priced={priced} rate=0.0%
instance,formulation,iterations,columns,objective,lower_bound,optimal,time,time_lp,time_pricing,time_separation
data/intermodal/BUS-2632-0.txt.gz,tree,2,{columns},71026.500000,71021.870000,1,{t_tot},0.200,{t_pr},0.000
"""


def write_log(path, *, t_pr="1.000", t_tot="2.000", enabled=0, fired=0, priced=500,
              columns=120, last_col="*20"):
    with open(path, "w") as fh:
        fh.write(LOG_TEMPLATE.format(t_pr=t_pr, t_tot=t_tot, enabled=enabled, fired=fired,
                                     priced=priced, columns=columns, last_col=last_col))


class ParseLogTest(unittest.TestCase):
    """One log in, one record out — with the fields the argument depends on."""

    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="mcfcg_abl_test_")

    def tearDown(self):
        shutil.rmtree(self.dir, ignore_errors=True)

    def parse(self, **kw):
        p = os.path.join(self.dir, "intermodal__BUS-2632-0__tree__copt-cpu.log")
        write_log(p, **kw)
        return abl.parse_log(p)

    def test_per_price_divides_by_priced_not_by_fired(self):
        """The metric is t_PR per source PRICED. Dividing by `fired` would track the
        fire rate instead and silently reward a bound that fires more."""
        rec = self.parse(t_pr="1.000", priced=500, fired=250)
        self.assertAlmostEqual(rec["per_price_us"], 1e6 * 1.000 / 500)
        self.assertAlmostEqual(rec["fire_rate_pct"], 50.0)

    def test_enabled_field_is_read(self):
        self.assertEqual(self.parse(enabled=0)["bounded_enabled"], 0)
        self.assertEqual(self.parse(enabled=1)["bounded_enabled"], 1)

    def test_a_stale_banner_yields_no_priced_rather_than_a_wrong_one(self):
        """The parser accepts one banner spelling and no other: a foreign tag
        and the pre-`enabled=` format are both rejected outright. The failure has
        to be absence, not a plausible default -- a record silently carrying
        `priced` from an unrecognised line would feed per_price_us, the metric
        the whole argument rests on."""
        current = "[bounded-pricing] enabled=1 fired=250 priced=500 rate=0.0%"
        for stale in ("[some-other-tag] enabled=1 fired=250 priced=500 rate=0.0%",
                      "[bounded-pricing] fired=250 priced=500 rate=0.0%"):
            with self.subTest(stale=stale):
                path = os.path.join(self.dir, "intermodal__BUS-2632-0__tree__copt-cpu.log")
                write_log(path, enabled=1, fired=250, priced=500)
                with open(path) as fh:
                    text = fh.read()
                self.assertIn(current, text, "fixture banner drifted from the parser")
                with open(path, "w") as fh:
                    fh.write(text.replace(current, stale))
                rec = abl.parse_log(path)
                self.assertNotIn("priced", rec)
                self.assertNotIn("bounded_enabled", rec)

    def test_exit_type_from_the_iteration_table(self):
        # '*' on the last row's +col marks the gap exit; a bare count means the
        # loop ran out of columns to price.
        self.assertEqual(self.parse(last_col="*20")["exit"], "gap")
        self.assertEqual(self.parse(last_col="0")["exit"], "priced-out")

    def test_timings_and_instance_shape(self):
        rec = self.parse(t_pr="1.500", t_tot="4.000")
        self.assertAlmostEqual(rec["t_pr"], 1.5)
        self.assertAlmostEqual(rec["t_tot"], 4.0)
        self.assertEqual(rec["commodities"], 5256)
        self.assertEqual(rec["sources"], 2628)
        self.assertAlmostEqual(rec["per_source"], 2.0)

    def test_run_without_a_summary_line_is_not_silently_zero(self):
        """A timed-out run has no timing breakdown; it must be unusable, not 0.0,
        or it would drag a median toward zero and manufacture a speedup."""
        p = os.path.join(self.dir, "intermodal__BUS-2632-0__tree__copt-cpu.log")
        write_log(p)
        with open(p) as fh:
            text = "\n".join(ln for ln in fh.read().splitlines()
                             if not ln.startswith("CG optimal"))
        with open(p, "w") as fh:
            fh.write(text)
        rec = abl.parse_log(p)
        self.assertEqual(rec["exit"], "non-optimal")
        self.assertNotIn("t_pr", rec)


def run(arm, **kw):
    base = dict(sweep="s", family="intermodal", instance="BUS-2632-0",
                formulation="tree", solver="copt-cpu", arm=arm, rep="rep1",
                per_source=1.0, exit="gap", lower_bound=100.0,
                t_tot=2.0, t_pr=1.0, t_lp=0.5, per_price_us=100.0, iterations=10,
                columns=1000, priced=500)
    base.update(kw)
    # Mirror what parse_log derives, so a fixture cannot assert a per-price its
    # own t_pr/priced contradict -- summarize pools over t_pr and priced, and
    # only the spread column reads the per-run value.
    if "per_price_us" not in kw and base["priced"]:
        base["per_price_us"] = 1e6 * base["t_pr"] / base["priced"]
    return base


class CollectTest(unittest.TestCase):
    """The arm label comes from a directory NAME, which is the weakest link.

    Nothing downstream can tell that `logs_copt-cpu_on_rep1` actually held
    bounded-off runs; it would just pair an arm against itself and report a 0%
    effect. These run on a synthetic tree so the coverage survives in a checkout
    without the ablation logs, which are not committed.
    """

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="mcfcg_abl_collect_")
        self.sweep = os.path.join(self.root, "mysweep")

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    def add(self, logdir, name="intermodal__BUS-2632-0__tree__copt-cpu.log", **kw):
        d = os.path.join(self.sweep, logdir)
        os.makedirs(d, exist_ok=True)
        write_log(os.path.join(d, name), **kw)

    def test_arm_solver_and_rep_come_off_the_directory_name(self):
        self.add("logs_copt-cpu_off_rep1", enabled=0)
        self.add("logs_copt-cpu_on_rep2", enabled=1)
        runs = abl.collect([self.sweep])
        self.assertEqual({(r["arm"], r["rep"]) for r in runs},
                         {("off", "rep1"), ("on", "rep2")})
        self.assertEqual({r["sweep"] for r in runs}, {"mysweep"})
        # solver/family/formulation come off the FILE name, not the dir.
        self.assertEqual({r["solver"] for r in runs}, {"copt-cpu"})
        self.assertEqual({r["formulation"] for r in runs}, {"tree"})
        self.assertEqual({r["family"] for r in runs}, {"intermodal"})

    def test_a_log_contradicting_its_arm_directory_warns(self):
        self.add("logs_copt-cpu_off_rep1", enabled=1)  # bounded-on run in an off dir
        with contextlib.redirect_stderr(io.StringIO()) as err:
            abl.collect([self.sweep])
        self.assertIn("reports enabled=1", err.getvalue())

    def test_unusable_directory_and_file_names_are_skipped_loudly(self):
        self.add("logs_copt-cpu_off_rep1")
        self.add("logs_copt-cpu_sideways_rep1")           # arm is not off/on
        self.add("logs_copt-cpu_off_rep2", name="not__enough.log")
        with contextlib.redirect_stderr(io.StringIO()) as err:
            runs = abl.collect([self.sweep])
        self.assertEqual(len(runs), 1)
        self.assertIn("arm is 'sideways'", err.getvalue())
        self.assertIn("unparseable log name", err.getvalue())

    def test_colliding_sweep_basenames_are_refused(self):
        """Cells are keyed by basename, so two sweeps named alike would merge."""
        self.add("logs_copt-cpu_off_rep1")
        other = os.path.join(self.root, "elsewhere", "mysweep")
        os.makedirs(os.path.join(other, "logs_copt-cpu_on_rep1"))
        write_log(os.path.join(other, "logs_copt-cpu_on_rep1",
                               "intermodal__BUS-2632-0__tree__copt-cpu.log"), enabled=1)
        with self.assertRaises(SystemExit):
            abl.collect([self.sweep, other])


class SummarizePairingTest(unittest.TestCase):
    """off is the baseline and on is the treatment; every delta is on-vs-off."""

    def test_deltas_are_signed_on_minus_off(self):
        rows = abl.summarize([run("off", t_tot=2.0, t_pr=1.0),
                              run("on", t_tot=1.8, t_pr=0.9)])
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertAlmostEqual(r["d_t_tot_pct"], -10.0)
        self.assertAlmostEqual(r["d_t_pr_pct"], -10.0)
        self.assertAlmostEqual(r["d_per_price_pct"], -10.0)
        # A faster `on` arm must read negative -- the whole table is read by sign.
        self.assertLess(r["d_t_tot_pct"], 0.0)

    def test_pricing_share_and_prediction(self):
        # 10% cheaper per price at an unchanged source count: the on arm prices
        # the same 500 sources in 1.8s rather than 2.0s.
        rows = abl.summarize([run("off", t_tot=4.0, t_pr=2.0, priced=500),
                              run("on", t_tot=4.0, t_pr=1.8, priced=500)])
        r = rows[0]
        self.assertAlmostEqual(r["pricing_share_pct"], 50.0)
        # 50% of the clock, 10% cheaper per price -> 5% of the clock.
        self.assertAlmostEqual(r["pred_wall_pct"], -5.0)

    def test_lp_time_is_paired_too_not_only_pricing(self):
        """A wall delta decomposes into pricing + LP + the rest, and the flag's
        second-order effect (-LP_share x Delta-iterations) lands entirely in LP.
        With only the t_pr triple in the summary, "did the bound work or did the
        trajectory move?" is answerable solely by hand from runs.csv -- and that
        question is the whole point of the five-backend round (gh #44), where LP
        share runs from 3% (copt-cpu) to 51% (highs)."""
        rows = abl.summarize([run("off", t_tot=4.0, t_pr=2.0, t_lp=1.0),
                              run("on", t_tot=3.6, t_pr=1.6, t_lp=1.1)])
        r = rows[0]
        self.assertAlmostEqual(r["t_lp_off"], 1.0)
        self.assertAlmostEqual(r["t_lp_on"], 1.1)
        # Signed on-vs-off like every other delta: a SLOWER LP reads positive
        # even while the wall clock and the pricing time both fell.
        self.assertAlmostEqual(r["d_t_lp_pct"], 10.0)
        self.assertLess(r["d_t_tot_pct"], 0.0)
        self.assertIn("t_lp_off", abl.SUMMARY_FIELDS)
        # The first seven fields are write_csv's sort key; adding columns must not
        # reorder the committed rows.
        self.assertEqual(abl.SUMMARY_FIELDS[:7],
                         ["sweep", "family", "instance", "formulation", "solver",
                          "per_source", "reps_off"])

    def test_per_price_is_pooled_over_reps_not_a_median_of_ratios(self):
        """Sum the arm's pricing time, sum the sources it priced, divide once.
        A median over per-run ratios weights a rep that priced 500 sources the
        same as one that priced 1000, which is what makes a median-of-ratios
        estimate wobble when the reps' trajectories differ -- exactly the case
        this metric has to survive, since `traj_stable=0` no longer excludes a
        cell."""
        rows = abl.summarize([run("off", rep="rep1", t_pr=1.0, priced=500),
                              run("off", rep="rep2", t_pr=3.0, priced=1000),
                              run("on", t_pr=1.0, priced=500)])
        # pooled: 1e6 * (1.0 + 3.0) / (500 + 1000)
        self.assertAlmostEqual(rows[0]["per_price_us_off"], 1e6 * 4.0 / 1500)
        # a median of the per-run ratios (2000, 3000) would have said 2500
        self.assertNotAlmostEqual(rows[0]["per_price_us_off"], 2500.0)

    def test_an_unstable_cell_is_still_quotable(self):
        """`traj_stable=0` is noise in the estimate, not bias: the arms still ran
        the same configuration, and per_price_us divides by the sources each run
        actually priced. Only `traj_moved` -- the arms landing on DIFFERENT
        trajectories, hence a different mix of sources at different duals --
        excludes a cell. The noise is reported as a spread instead."""
        rows = abl.summarize([run("off", rep="rep1", iterations=10),
                              run("off", rep="rep2", iterations=11, t_pr=1.2),
                              run("off", rep="rep3", iterations=10),
                              run("on", rep="rep1"), run("on", rep="rep2")])
        r = rows[0]
        self.assertEqual(r["traj_stable"], 0)
        self.assertEqual(r["traj_moved"], 0)      # medians agree
        self.assertIsNotNone(r["spread_per_price_off_pct"])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            abl.print_tables(rows)
        self.assertIn("quotable per-price (moved=0): 1/1", out.getvalue())

    def test_traj_moved_flags_iteration_or_column_changes(self):
        same = abl.summarize([run("off"), run("on")])[0]
        self.assertEqual(same["traj_moved"], 0)
        iters = abl.summarize([run("off", iterations=10), run("on", iterations=12)])[0]
        self.assertEqual(iters["traj_moved"], 1)
        cols = abl.summarize([run("off", columns=1000), run("on", columns=1001)])[0]
        self.assertEqual(cols["traj_moved"], 1)

    def test_a_single_rep_cell_reports_no_stability_rather_than_a_free_one(self):
        """One run agrees with itself, so `len(shape(recs)) == 1` is vacuous at one
        rep per arm. A free `traj_stable=1` would report a reproducibility the
        cell never demonstrated. Blank means "not established" -- and both spread
        columns are blank there too, which is what tells a reader the cell's
        delta carries no error bar."""
        one = abl.summarize([run("off"), run("on")])[0]
        self.assertIsNone(one["traj_stable"])
        self.assertEqual(one["traj_moved"], 0)  # medians still compare fine
        self.assertEqual(abl.cell(one, "traj_stable"), "")
        self.assertIsNone(one["spread_off_pct"])
        self.assertIsNone(one["spread_per_price_off_pct"])

        # Two reps per arm is the least that can demonstrate it, either way.
        stable = abl.summarize([run("off", rep="rep1"), run("off", rep="rep2"),
                                run("on", rep="rep1"), run("on", rep="rep2")])[0]
        self.assertEqual(stable["traj_stable"], 1)
        wobbly = abl.summarize([run("off", rep="rep1", iterations=10),
                                run("off", rep="rep2", iterations=11),
                                run("on", rep="rep1"), run("on", rep="rep2")])[0]
        self.assertEqual(wobbly["traj_stable"], 0)

    def test_a_single_rep_cell_is_quoted_but_flagged_as_having_no_error_bar(self):
        """The report side: a 1-rep cell is quotable on trajectory grounds, but
        `None` has to stay printable in the table, and the missing spread has to
        be said out loud rather than left for the reader to infer from a blank."""
        rows = abl.summarize([run("off"), run("on", t_pr=0.9)])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            abl.print_tables(rows)
        text = out.getvalue()
        self.assertIn("quotable per-price (moved=0): 1/1", text)
        self.assertIn("no baseline spread at one rep", text)

    def test_unpaired_cell_is_dropped_not_half_reported(self):
        with contextlib.redirect_stderr(io.StringIO()) as err:
            rows = abl.summarize([run("off"), run("off", rep="rep2")])
        self.assertEqual(rows, [])
        self.assertIn("unpaired cell", err.getvalue())  # dropped loudly, not silently

    def test_medians_over_reps(self):
        rows = abl.summarize([run("off", rep="rep1", t_tot=1.0),
                              run("off", rep="rep2", t_tot=2.0),
                              run("off", rep="rep3", t_tot=9.0),
                              run("on", t_tot=2.0)])
        self.assertAlmostEqual(rows[0]["t_tot_off"], 2.0)  # median, not mean
        self.assertEqual(rows[0]["reps_off"], 3)


class ReportingTest(unittest.TestCase):
    """print_tables/write_csv sum and divide raw fields, so a None or a zero
    there is a TypeError at report time -- after the parse work is already done."""

    def test_tables_render_with_missing_optional_fields(self):
        rows = abl.summarize([run("off", per_price_us=None, priced=0),
                              run("on", per_price_us=None, priced=0)])
        with contextlib.redirect_stdout(io.StringIO()) as out:
            abl.print_tables(rows)
        text = out.getvalue()
        self.assertIn("TOTAL", text)
        self.assertIn("none of 1 cells", text)  # nothing quotable without per-price

    def test_write_csv_emits_blanks_not_the_string_none(self):
        rows = abl.summarize([run("off", per_price_us=None, priced=0),
                              run("on", per_price_us=None, priced=0)])
        path = os.path.join(tempfile.mkdtemp(prefix="mcfcg_abl_csv_"), "s.csv")
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                abl.write_csv(path, abl.SUMMARY_FIELDS, rows)
            with open(path, newline="") as fh:
                row = next(iter(csv.DictReader(fh)))
            self.assertEqual(row["per_price_us_off"], "")
            self.assertNotIn("None", ",".join(row.values()))
            # Counts must stay int-typed so a consumer can int() them.
            self.assertEqual(row["iters_off"], "10")
        finally:
            shutil.rmtree(os.path.dirname(path), ignore_errors=True)


class CommittedRoundMixin:
    """The committed CSVs must still be what the logs on disk say.

    This is the provenance chain the manuscript cites: logs -> analyzer -> CSV.
    A parser change that silently alters a column would otherwise leave the
    committed CSV describing runs it no longer matches.

    One subclass per round in `abl.ROUNDS`. The schemas are identical, so only
    the pins differ -- and they differ in kind, not just in value: round (a) is
    uniformly 3 reps per arm, round (b) is deliberately mixed (HiGHS carries 3
    off reps because the round's headline rests on it, everything else 1+1). So
    the rep pin is a SHAPE -- (reps_off, reps_on) -> how many cells have it --
    rather than a single expected count, which fits both and stays exact.
    """

    ROUND = None
    N_RUNS = None
    N_CELLS = None
    REP_SHAPE = None

    @classmethod
    def setUpClass(cls):
        cls.sweeps = [os.path.join(REPO, s) for s in abl.ROUNDS[cls.ROUND]["sweeps"]]
        if not all(os.path.isdir(s) for s in cls.sweeps):
            raise unittest.SkipTest(f"round '{cls.ROUND}' logs not present")
        cls.rows = abl.summarize(abl.collect(cls.sweeps))

    def test_every_cell_is_paired_at_the_round_s_own_rep_shape(self):
        # Exact counts, not floors: a cell silently dropping a rep, or a whole
        # logs_*/ dir going missing, has to fail here rather than be quoted. The
        # archived sweep round (a) replaced was mixed-rep by accident, and its
        # 2-rep cells misread the SIGN of the per-price effect (gh #43) -- which
        # is why the rep structure is pinned at all.
        self.assertEqual(len(abl.collect(self.sweeps)), self.N_RUNS, "log count changed")
        self.assertEqual(len(self.rows), self.N_CELLS, "cell count changed")
        shape = collections.Counter((r["reps_off"], r["reps_on"]) for r in self.rows)
        self.assertEqual(dict(shape), self.REP_SHAPE, "rep structure changed")

    def test_the_two_arms_agree_on_the_optimum(self):
        """The bound is a proof, not a heuristic: switching it on must not move
        the LP optimum. This is the exactness check the ablation data can make on
        its own (the bit-for-bit column identity is pinned in C++)."""
        for r in self.rows:
            self.assertIsNotNone(r["d_obj_rel"])
            self.assertLess(r["d_obj_rel"], 1e-3,
                            f"{r['sweep']}/{r['instance']} objectives diverged")

    def test_off_arms_never_fired_the_bound(self):
        """The control has to be a control: an off log reporting the bound as
        having fired would mean the arms were mislabelled and every delta in the
        table is meaningless."""
        for rec in abl.collect(self.sweeps):
            # No .get() defaults: a log MISSING the banner would otherwise pass
            # silently, and per_price_us -- the metric the argument rests on --
            # needs `priced` from that same line.
            self.assertIn("priced", rec, f"{rec['sweep']}/{rec['instance']} has no banner")
            if rec["arm"] == "off":
                self.assertEqual(rec["fired"], 0,
                                 f"{rec['sweep']}/{rec['instance']} off arm fired the bound")
                self.assertEqual(rec["bounded_enabled"], 0)
            else:
                self.assertEqual(rec["bounded_enabled"], 1)

    def test_runs_csv_matches_the_logs(self):
        """The per-run CSV carries the fields the summary is built from, so a
        parser change touching only those would slip past a summary-only check."""
        with open(os.path.join(REPO, abl.ROUNDS[self.ROUND]["runs"]), newline="") as fh:
            committed = list(csv.DictReader(fh))
        derived = {(r["sweep"], r["solver"], r["formulation"], r["instance"],
                    r["arm"], r["rep"]): r for r in abl.collect(self.sweeps)}
        self.assertEqual(len(committed), len(derived))
        for row in committed:
            key = (row["sweep"], row["solver"], row["formulation"], row["instance"],
                   row["arm"], row["rep"])
            self.assertIn(key, derived)
            for field in abl.RUN_FIELDS:
                want = abl.cell(derived[key], field)
                self.assertEqual(row[field], "" if want == "" else str(want),
                                 f"{key} {field} drifted from the logs")

    def test_summary_csv_matches_the_logs(self):
        path = os.path.join(REPO, abl.ROUNDS[self.ROUND]["summary"])
        with open(path, newline="") as fh:
            committed = list(csv.DictReader(fh))
        self.assertEqual(len(committed), len(self.rows))
        derived = {(r["sweep"], r["solver"], r["formulation"], r["instance"]): r
                   for r in self.rows}
        for row in committed:
            key = (row["sweep"], row["solver"], row["formulation"], row["instance"])
            self.assertIn(key, derived)
            # Every field, not a sample: the numbers the docs quote are the
            # DERIVED columns (pred_wall_pct, d_*_pct), which a sampled check
            # leaves free to drift away from the prose citing them.
            for field in abl.SUMMARY_FIELDS:
                want = abl.cell(derived[key], field)
                self.assertEqual(row[field], "" if want == "" else str(want),
                                 f"{key} {field} drifted from the logs")


class SummaryFromRunsTest(unittest.TestCase):
    """The committed summary.csv must be what the committed runs.csv says.

    The logs are not committed, so CommittedRoundMixin skips on a clone. This
    is the check that runs everywhere: the method page's bounded-pricing
    numbers are written from summary.csv, and summary.csv is held here, byte
    for byte, to the per-run rows beside it.
    """

    def test_every_round_rebuilds_from_its_runs(self):
        for name, paths in sorted(abl.ROUNDS.items()):
            with self.subTest(round=name):
                runs = abl.load_runs(os.path.join(REPO, paths["runs"]))
                rows = abl.summarize(runs)
                out = tempfile.mkdtemp()
                try:
                    rebuilt = os.path.join(out, "summary.csv")
                    with contextlib.redirect_stdout(io.StringIO()):
                        abl.write_csv(rebuilt, abl.SUMMARY_FIELDS, rows)
                    with open(rebuilt, "rb") as fh:
                        got = fh.read()
                finally:
                    shutil.rmtree(out, ignore_errors=True)
                with open(os.path.join(REPO, paths["summary"]), "rb") as fh:
                    want = fh.read()
                self.assertEqual(got, want,
                                 f"{paths['summary']} differs from what {paths['runs']} gives")

    def test_runs_round_trip_through_load_runs(self):
        """load_runs is write_csv's inverse on every round's runs.csv, so the
        records summarize() sees are the ones written, types included."""
        for name, paths in sorted(abl.ROUNDS.items()):
            with self.subTest(round=name):
                src = os.path.join(REPO, paths["runs"])
                out = tempfile.mkdtemp()
                try:
                    again = os.path.join(out, "runs.csv")
                    with contextlib.redirect_stdout(io.StringIO()):
                        abl.write_csv(again, abl.RUN_FIELDS, abl.load_runs(src))
                    with open(again, "rb") as fh:
                        got = fh.read()
                finally:
                    shutil.rmtree(out, ignore_errors=True)
                with open(src, "rb") as fh:
                    self.assertEqual(got, fh.read())

    def test_every_run_field_has_one_type(self):
        """A numeric column load_runs left as a string would sort and compare as
        text in summarize(), so the int and float sets must cover every numeric
        RUN_FIELDS column, and only those."""
        strings = {"sweep", "family", "instance", "formulation", "solver", "arm",
                   "rep", "exit"}
        self.assertFalse(abl.INT_RUN_FIELDS & abl.FLOAT_RUN_FIELDS)
        self.assertEqual(abl.INT_RUN_FIELDS | abl.FLOAT_RUN_FIELDS | strings,
                         set(abl.RUN_FIELDS))
        self.assertFalse(strings & (abl.INT_RUN_FIELDS | abl.FLOAT_RUN_FIELDS))

    def test_a_blank_cell_is_absent_not_none(self):
        """summarize() drops a run with no timings by `"t_pr" in r`; a blank
        read back as None would keep it and fail on its arithmetic."""
        out = tempfile.mkdtemp()
        try:
            path = os.path.join(out, "runs.csv")
            with open(path, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=abl.RUN_FIELDS)
                w.writeheader()
                w.writerow({k: "" for k in abl.RUN_FIELDS} |
                           {"sweep": "s", "iterations": "7", "t_tot": "1.5",
                            "exit": "non-optimal"})
            (rec,) = abl.load_runs(path)
        finally:
            shutil.rmtree(out, ignore_errors=True)
        self.assertNotIn("t_pr", rec)
        self.assertEqual(rec["iterations"], 7)
        self.assertIsInstance(rec["iterations"], int)
        self.assertEqual(rec["t_tot"], 1.5)
        self.assertEqual(rec["exit"], "non-optimal")


class CommittedAblationTest(CommittedRoundMixin, unittest.TestCase):
    """Round (a), gh #43: four families at one backend, 3 reps everywhere.

    444 = 288 grid+planar (48 cells x 6 dirs: 3 reps x 2 arms)
        +  36 transportation (6 x 6)
        + 120 intermodal (10 x 6, on each of copt-gpu and copt-cpu)
    """

    ROUND = "families"
    N_RUNS = 444
    N_CELLS = 74
    REP_SHAPE = {(3, 3): 74}


class CommittedBackendsAblationTest(CommittedRoundMixin, unittest.TestCase):
    """Round (b), gh #44: one family on five backends, path and tree.

    240 = 12 dirs x 20 logs (10 intermodal instances x 2 formulations), the 12
    being 5 backends x 2 arms plus HiGHS's two extra off reps. That gives 100
    cells, of which the 20 HiGHS ones are 3 off reps against 1 on rep and the
    other 80 are 1+1 -- so nothing here is quotable per-price (`traj_stable` is
    blank below 2 reps) and the round is read as wall clock. The asymmetry is
    deliberate: HiGHS is the backend whose LP share makes it the round's
    headline, so its baseline is the one worth replicating.
    """

    ROUND = "backends"
    N_RUNS = 240
    N_CELLS = 100
    REP_SHAPE = {(1, 1): 80, (3, 1): 20}

    def test_no_cell_claims_a_per_price_number(self):
        """A 1-rep arm cannot demonstrate trajectory stability, and 80 of these
        100 cells have one. Before the guard in `summarize`, every one of them
        would have reported `traj_stable=1` for free and printed as quotable --
        a wall-clock round silently publishing per-price claims."""
        blank = [r for r in self.rows if r["traj_stable"] is None]
        self.assertEqual(len(blank), self.N_CELLS,
                         "a round with 1-rep arms must not report traj_stable")


if __name__ == "__main__":
    unittest.main()

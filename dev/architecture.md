# Architecture notes

Why the solver is built as it is, for work on mcfcg itself. The algorithm is on
the [method page](../docs/method.md), the invariants that must hold are in
[`CLAUDE.md`](../CLAUDE.md), and bounded pricing has its own argument in
[`results/ablation/README.md`](../results/ablation/README.md).

## Path or tree

The path master has one demand row per commodity, the tree master one convexity
row per source. On high-commodity instances (transportation, up to 1.15M
commodities; intermodal; planar2500) the path master grows to about a million
rows and the barrier dominates the run:

| Instance | Path | Tree |
|---|---|---|
| Philadelphia | 6,436 s | 810 s |
| ChicagoRegional | 5,946 s | 97 s |
| Sydney | 7,315 s | 72 s |

The objectives match, and tree solves instances on which path times out
(Austin). On grid and planar the two are about equal. These are development
measurements; the published ones are in `results/cg_benchmark.csv`.

## Slacks

`MasterBase::init` picks the slack mode with fewer slacks: one per structural row
(`CommodityRows`, coefficient +1, present from the start) or one per capacity row
as it is added (`EdgeRows`, coefficient −1).

A slack starts at the largest arc cost and is multiplied by `SLACK_BUMP_FACTOR`
each iteration it stays basic, up to a ceiling of
`clamp(10 · slack_cost_upper_bound(), 1e6, max_slack_cost())`. Both ends of the
backend's limit have failed:

- **Too high** (1e9 on cuOpt): the range between slack and real costs stalled the
  interior-point method, 100 to 1000 s on transportation instances.
- **Too low** (1e7 on planar2500 tree, whose columns cost about 1.7e7 per
  source): the slacks never priced out and the run never converged. At 1e9 it
  converges in about 140 iterations.

`slack_cost_upper_bound()` is far looser than a typical column cost, above all
for tree, so it predicts trouble poorly. `scripts/slack_headroom.py` reports it
beside a per-row average, which can still miss expensive outlier rows.

## The certify solve

Crossover is off for speed. When pricing finds nothing and the master is still
not certified, or an interior solve is reported infeasible after cuts, the loop
asks for one `solve(certify=true)` with crossover. Without it HiPO's interior
point leaves path-master slacks slightly above zero and central duals that do
not price, and large path instances (Barcelona, Winnipeg) never reach a
slack-free upper bound. The cuOpt barrier has no crossover, so
`certify_runs_crossover()` is false there and the loop skips the repeat.

## Strategies

`PricerLight` assumes a cheap pricer and gives the master many columns and rows
at once; `PricerHeavy` assumes an expensive one and saves sweeps. The
[method page](../docs/method.md#strategy) has the table.

- Under `PricerLight` every source is priced every iteration: the postponed flags
  are cleared after each round. Skipping a source across rounds happens only
  through `filter_for_new_caps` (`PricerHeavy` or `pricing_filter`), with a
  final unfiltered sweep when the filtered one finds nothing.
- The partial-pricing batch scales with the number of sources, not of rows,
  because the pricer batches over sources. With no more sources than threads one
  batch covers them all, so it is not used.

## HiGHS and HiPO

HiPO is about twice as fast as HiGHS' simplex on these masters (grid15 tree: 70 s
against 148 s) and reaches the COPT and MOSEK objectives, but is 7 to 12 times
slower than those barriers. `MCFCG_HIGHS_SOLVER=simplex|ipx|hipo|pdlp` picks
another method.

- **The extras library must be static.** `CMakeLists.txt` says why at
  `BUILD_SHARED_EXTRAS_LIB`. HiGHS 1.15 fell back to dual simplex in silence
  without it; 1.16 refuses `solver=hipo`.
- **HiPO can end a feasible LP in an internal error**, and repeating it with HiPO
  fails the same way (#63, BUS-7896 tree). `HiGHSSolver::solve` redoes that LP
  with simplex and prints `[lp-fallback]` on stderr. `benchmark_solvers.py` flags
  the row and `consolidate_cg_logs.py` warns.

## cuOpt on the GPU

The path master of a high-commodity instance (planar2500 has 81,430 commodities)
builds a normal-equations system that does not fit a 16 GB GPU: cuDSS fails in
`cudss_device_alloc`. The tree master has 2,500 rows there and solves.

The fork turns that failure into a numerical error, which the backend rejects.
Stock cuOpt can report it as optimal with an objective about 100 times too large
(#33).

## Intermodal instances

SUBWAY, BUS and SBT have hundreds of thousands of vertices and millions of arcs
after time expansion. Under COPT, MOSEK and cuOpt most of the run is pricing, so
use tree with `PricerHeavy`; under HiGHS the LP takes the larger share.
`scripts/generate_instances.py` writes them as Lienkamp and Schiffer's
`start_run.py` does, with `-1` for an uncapacitated arc and fractional costs
kept. Rounding the costs would turn walking arcs of 0.5 into 0
(`InstanceTest.RoundTripFractionalCostAndInfCap`).

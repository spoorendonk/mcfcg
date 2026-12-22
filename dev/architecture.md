# Architecture notes

Where things are in the solver, the invariants that must hold, and why it is built
as it is: read it before you change the solver (`include/mcfcg/`, `src/`). The
algorithm is on the [method page](../docs/method.md), and bounded pricing has its
own argument in [`results/ablation/README.md`](../results/ablation/README.md).

## Where things are

`solve_cg<Master, Pricer, GetDuals>` (`include/mcfcg/cg/cg_loop.h`) is the one CG
loop; most of the code is templates in headers.

| Where | What |
|---|---|
| `include/mcfcg/cg/master_base.h`, `master.h`, `tree_master.h` | restricted master, slacks, lazy capacity rows; path, tree |
| `include/mcfcg/cg/pricer_base.h`, `pricer.h`, `tree_pricer.h` | pricing sweep; path, tree |
| `include/mcfcg/cg/path_cg.h`, `tree_cg.h` | `CGParams`, the `CGStrategy` presets; `solve_path_cg`, `solve_tree_cg` |
| `include/mcfcg/lp/lp_solver.h`, `src/lp/` | LP interface and the backends |
| `include/mcfcg/graph/` | static digraph, `shortest_path_search` (`dijkstra.h`) |
| `include/mcfcg/util/tolerances.h` | every tolerance and how they relate |
| `src/io/`, `src/connectivity.cpp` | CommaLab and TNTP I/O; endpoint, demand and reachability checks |
| `include/mcfcg/source/`, `src/source/` | the compact source LP (`--write-mps`) |

## Invariants: breaking one gives wrong results

- **Upper bound.** `best_ub` moves only in an iteration with no basic slack and no
  new capacity row. With a slack basic (`#slk` > 0) the LP objective is a penalty,
  not a bound. Both optimal exits report `best_ub`, never that iteration's `obj`.
- **Lower bound.** `best_lb` moves only when `pricer.priced_all()`. It is the π-free
  Lagrangian bound, valid for any μ ≤ 0 whatever the slacks do: add up `sp_k`
  without subtracting π_k, and take `compute_capacity_dual_term(mu)` before
  separation changes the rows.
- **Slack ceiling.** A slack cheaper than the real columns of its row stays basic
  forever, and the LP can sit below the true optimum. The ceiling depends on the
  backend (`LPSolver::max_slack_cost()`: 1e7 HiGHS and cuOpt, 1e9 COPT and MOSEK).
  The sign of one too low: `best_lb` above the LP objective while slacks are basic.
  [Slacks](#slacks) has the reasons.
- **Slack mode `EdgeRows`** has no slack at init, so it needs `CGParams::warm_start`.
- **`bump_active_slacks` runs at the end of an iteration, before the purges:** it
  reads primals, which HiGHS and COPT invalidate on a delete. Do not loop it to a
  fixed point around `solve()`; that need not terminate.
- **No duplicate columns.** One means a bug in pricing or in a reduced cost.
- **Reduced costs** are recomputed in floating point on the path found; the search
  runs on integers (scale 1e9), with negative arcs clamped to 0.
- **Bad input is refused, not solved.** `require_valid_endpoints` and
  `require_valid_demands` run before `init`, as the pricers index unchecked;
  `require_connected` runs after the warm-start sweep, over only the sources it left
  unsettled (a search per source costs as much as a solve). Without it the tree
  master certifies optima with a commodity left out (#60). A pricer stand-in must
  forward `unsettled_sources()`.
- **Pricing cursor.** `clear_postponed()` clears the flags and keeps the partial
  pricing cursor; `reset_postponed()` resets both, for the warm start and exhausted
  pricing.
- **Heap ties** in `dijkstra.h` (strict `<`, first least child, last item to the root
  on a pop) decide which columns are found; `DijkstraTies.SettleOrderGolden` pins
  them.
- **LP interface:** `add_cols` and `add_rows` take `starts` of size n+1 with
  `starts[n] == values.size()`.
- **`write_commalab`** writes `-1` for an infinite capacity and keeps fractional
  costs; never round them.

## LP backends

- Every backend runs barrier, presolve off, crossover off, `BARRIER_TOL`, and prints
  an `[lp-config]` line. Keep them alike: the benchmark compares them.
- **HiGHS must run HiPO.** Its extras are linked statically
  (`BUILD_SHARED_EXTRAS_LIB OFF`). After a HiGHS bump, check that `--verbose-solver`
  logs `Running HiPO` on every solve and that `RCValidation.WinnipegPath` passes,
  starting from `rm -rf build`.
- Keep the `[lp-fallback]` prefix (HiPO failed, simplex redid the LP, #63): the
  benchmark scripts count it.
- **cuOpt needs the `spoorendonk/cuopt` fork** (delta API). The path master of a
  high-commodity instance does not fit a 16 GB GPU: use tree. On stock cuOpt a failed
  barrier may be reported as optimal with a wrong objective (#33, fixed in the fork);
  an objective far above the tree's means that.
- The push gate builds HiGHS only, so an edited `src/lp/{copt,cuopt,mosek}_solver.cpp`
  is linted only by hand: see [`lint.md`](lint.md).

[HiGHS and HiPO](#highs-and-hipo) and [cuOpt on the GPU](#cuopt-on-the-gpu) have the
background.

## Bounded pricing (`--bounded-pricing`)

Exact, off by default, on in the benchmark for intermodal only. Call it the *bound*,
never a cutoff: that word means other things here, and the analyzer accepts one
banner spelling. When measuring it:

- Run both arms in one session on one build, never against an archived run or
  `results/cg_benchmark.csv`.
- Report `per_price_us` over cells with `traj_moved=0`; a raw wall-clock delta is
  mostly a changed iteration count.
- Give results per backend, and never a family total from a subset of it.

## Adding a tunable

Decide whether it is a raw `CGParams` field, part of an existing `CGStrategy` bundle,
or a new strategy. `PricerHeavy` overrides some raw fields (`path_cg.h` says which).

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

# Options

`mcfcg_cli` takes an instance file and `--key value` options; the block below
is its `--help`, word for word, with every option and its default. What the
options do, and their C++ names: [method](method.md).

<!-- mcfcg_cli --help: begin -->
```text
mcfcg_cli: column generation for minimum-cost multicommodity flow

Usage: mcfcg_cli <instance> [options]

<instance> is a CommaLab file, or a TNTP network whose name ends in _net.tntp;
either may be gzipped (.gz). An option not listed here is a HiGHS option
(--NAME VALUE below).

Model:
  --formulation path|tree  Decomposition (default: path; tree is the faster
                           one on many commodities)
  --trips PATH             TNTP trips file (default: the network's name with
                           _trips in place of _net)
  --coef X                 TNTP demand divisor (default: 0, the built-in value
                           of the city the file is named after)

Column generation:
  --strategy S             pricer-light or pricer-heavy (default: pricer-light)
  --max-iters N            Iteration limit (default: 10000)
  --time-limit S           Wall-clock limit in seconds, checked once per
                           iteration (default: 0, none)
  --threads N              Pricing threads (default: 0, all hardware threads;
                           1: serial)
  --batch-size N           Sources priced per batch (default: 0, all of them,
                           or partial pricing under pricer-heavy)
  --col-age-limit N        Purge a column after more than N idle iterations
                           (default: 5; 0: never; pricer-heavy never purges)
  --row-inactivity N       Purge a capacity row after more than N iterations
                           not binding (default: 5)
  --neg-rc-tol X           Reduced cost a column needs to enter (default: -1e-3)
  --bounded-pricing        Stop each source's search once the duals prove no
                           improving column remains (default: off)

LP backend:
  --solver NAME            highs, copt, cuopt or mosek (default: highs); the
                           last three only when built in
  --copt-gpu-mode N        COPT barrier: 0 on the CPU, 1 or 2 on the GPU
                           (default: 2)
  --verbose-solver         The backend's own log, on stderr (default: off)
  --NAME VALUE             Set HiGHS' option NAME, after mcfcg's own settings
                           (--solver highs only), e.g. --presolve on or
                           --ipm_optimality_tolerance 1e-8; one HiGHS does
                           not know either is an error. --solver and
                           --threads are mcfcg's, and run_crossover, which
                           mcfcg sets itself, is refused. HiGHS' options:
                           https://ergo-code.github.io/HiGHS/stable/options/definitions/
  The environment variable MCFCG_HIGHS_SOLVER (simplex, ipm, hipo or pdlp)
  picks the HiGHS method (default: hipo).

Other modes:
  --stats-only             Print the instance's sizes, cost scale and slack
                           cost ceiling as CSV, and exit without solving
  --write-mps PATH         Write the compact source-based LP as MPS (gzipped
                           when PATH ends in .gz), and exit without solving
  -h, --help               Print this help and exit
  --version                Print the mcfcg_cli and HiGHS versions and exit

Output: a CSV header and one row on stdout, with the columns
  instance, formulation, iterations, columns, objective, lower_bound, optimal,
  time, time_lp, time_pricing, time_separation (times in seconds).
optimal is 1 when the objective is certified: a relative gap below 1e-4, or
no column prices out. With optimal 0, objective is the best feasible value,
else the lower bound, else -inf. The iteration log goes to stderr.

Exit status: 0 after a run, optimal 0 included, also when an LP fails; 1 on a
usage error, an invalid instance (one with a commodity that has no path,
too), a failed --write-mps or a backend that cannot start, with no result
row.
```
<!-- mcfcg_cli --help: end -->

## Input formats

- **CommaLab** (any name, `.gz` allowed): vertex, arc and commodity counts, then `from to cost capacity` per arc (capacity < 0: none), then `source sink demand` per commodity; vertices from 1 ([UniPi](https://commalab.di.unipi.it/datasets/mmcf/)).
- **TNTP** (`*_net.tntp[.gz]`, trips in `*_trips.tntp[.gz]`): cost is `free_flow_time`, demands divided by the city's coefficient, built in for nine cities, else `--coef` ([TransportationNetworks](https://github.com/bstabler/TransportationNetworks)).
- **Data:** `data/` holds the benchmark instances: grid and planar (CommaLab), transportation (TNTP), intermodal (CommaLab, [Lienkamp and Schiffer, 2024](https://doi.org/10.1016/j.ejor.2023.09.019)).

# Results

- **Code:** release v0.1.0, the numbers in version 3 of the paper (arXiv:2509.24656).
- **Instances:** 44 (grid 15, planar 10, transportation 9, intermodal 10), tree and path.
- **Backends:** HiGHS 1.15.1 (HiPO), MOSEK 11.0.30, cuOpt 26.8.0 (delta-API fork), COPT 8.0.1 on CPU and GPU; barrier, presolve and crossover off, tolerance 1e-4.
- **Host:** AMD Ryzen 9 3950X (32 threads), NVIDIA RTX 5070 Ti; 7200 s per run; builds pinned in [`PROVENANCE.txt`](https://github.com/spoorendonk/mcfcg/blob/main/PROVENANCE.txt).
- **Time:** shifted geometric mean of the wall clock in seconds, shift 10 s, an unsolved run at 7200 s.
- **Solved:** certified optimal and within 1e-3 of the reference optimum.
- **Path / tree:** the ratio of the two means, above 1 when tree's is lower, with a 95% percentile interval from 10,000 paired bootstrap resamples of the instances. Tree faster / tied / slower counts instances: a solved run beats an unsolved one, and otherwise shifted times within 5% of each other are a tie.
- **Bold:** in By backend, the lowest time and the most solved of each formulation's columns.

## Known issues

- Intermodal runs with `--strategy pricer-heavy --bounded-pricing`, the other families with the defaults.
- In all, <!-- uncertified:start -->20 of the 440 runs are not certified: 14 at the time limit, 5 earlier, 1 killed (MOSEK path, `Sydney`)<!-- uncertified:end -->. The ones that stopped earlier did so after an LP the backend could not solve.
- An uncertified run reports <!-- uncertified-bounds:start -->its Lagrangian lower bound (17 of 19), an upper bound (MOSEK path, `Philadelphia`) or `-inf` (cuOpt path, `Sydney`)<!-- uncertified-bounds:end -->.
- The cuOpt path master runs out of GPU memory on the high-commodity instances.
- Times belong to this host; objectives of certified runs reproduce elsewhere.

## By backend

<!-- results-table:start -->
| LP backend | Tree: time (s) | Tree: solved of 44 | Path: time (s) | Path: solved of 44 | Path / tree (95% CI) | Tree faster / tied / slower |
|---|---:|---:|---:|---:|---:|---:|
| HiGHS | 31.8 | 43 | 57.9 | 38 | 1.82 (1.45–2.36) | 28 / 15 / 1 |
| MOSEK | 14.0 | **44** | 22.4 | 41 | 1.59 (1.12–2.33) | 15 / 24 / 5 |
| cuOpt | 15.2 | 43 | 21.9 | 40 | 1.44 (0.88–2.31) | 8 / 26 / 10 |
| COPT (CPU) | **11.5** | **44** | 22.1 | 41 | 1.93 (1.33–2.80) | 15 / 25 / 4 |
| COPT (GPU) | 14.1 | **44** | **20.0** | **42** | 1.42 (0.92–2.20) | 10 / 24 / 10 |
<!-- results-table:end -->

## By family

Time, with the solved count in parentheses.

<!-- family-table:start -->
| LP backend | Formulation | grid (15) | planar (10) | transportation (9) | intermodal (10) |
|---|---|---:|---:|---:|---:|
| HiGHS | tree | 10.8 (15) | 27.3 (9) | 204.5 (9) | 20.6 (10) |
| HiGHS | path | 16.5 (15) | 38.7 (9) | 1005.5 (4) | 24.0 (10) |
| MOSEK | tree | 2.5 (15) | 13.8 (10) | 76.9 (9) | 10.4 (10) |
| MOSEK | path | 2.6 (15) | 11.3 (10) | 392.6 (6) | 10.9 (10) |
| cuOpt | tree | 3.2 (15) | 18.5 (9) | 64.3 (9) | 12.4 (10) |
| cuOpt | path | 2.3 (15) | 9.3 (10) | 389.2 (5) | 12.7 (10) |
| COPT (CPU) | tree | 2.4 (15) | 10.4 (10) | 51.1 (9) | 10.1 (10) |
| COPT (CPU) | path | 2.8 (15) | 12.0 (10) | 376.2 (6) | 9.8 (10) |
| COPT (GPU) | tree | 2.6 (15) | 15.4 (10) | 67.0 (9) | 11.1 (10) |
| COPT (GPU) | path | 2.4 (15) | 9.4 (10) | 309.4 (7) | 10.9 (10) |
<!-- family-table:end -->

## Reproduce

```bash
# Every results number on the README and the docs pages, from the CSVs under results/
python3 scripts/results_table.py

# The runs behind both tables: every backend, both formulations, then a comparison with the CSV
python3 scripts/benchmark_solvers.py --formulations path,tree --out runs/all.csv --logdir runs/all
python3 scripts/check_reproduction.py runs/all.csv

# Only the grid row of "By family", on HiGHS
python3 scripts/benchmark_solvers.py --families grid --solvers highs --formulations path,tree --out runs/grid.csv --logdir runs/grid
python3 scripts/check_reproduction.py runs/grid.csv
```

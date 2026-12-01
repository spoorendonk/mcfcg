# Results

The committed result tables of release v0.1.0, the numbers in version 3 of the
paper (arXiv:2509.24656). The [results page](https://spoorendonk.dk/mcfcg/results.html)
aggregates them and gives the commands that reproduce them;
[`PROVENANCE.txt`](../PROVENANCE.txt) pins the solver builds and the host.

| File | Rows | Regenerate from the run logs with |
|---|---|---|
| `cg_benchmark.csv` | 440 | `scripts/consolidate_cg_logs.py` |
| `cg_iterations.csv` | 9626 | `scripts/extract_iterations.py` |
| `mps_compact_baseline.csv` | 175 | `scripts/consolidate_mps_logs.py` |
| `mps_compact_memory.csv` | 165 | `scripts/consolidate_mps_logs.py` |
| `ablation/families/`, `ablation/backends/` | | `scripts/analyze_bounded_pricing_ablation.py` |

The run logs are not in the repository; the consolidators re-parse logs and
never re-solve. `ablation/README.md` and its two round READMEs are the
measurement notes behind the bounded-pricing section of the results page.

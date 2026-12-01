# Quick reference

| Need | Entry point |
|---|---|
| Build the CLI | `cmake -B build -DMCFCG_INSTALL_GIT_HOOKS=OFF && cmake --build build -j` |
| Solve a file | `./build/mcfcg_cli data/commalab/grid/grid1 --formulation tree` |
| Options, defaults, output, exit status | `./build/mcfcg_cli --help`, [Options](options.md) |
| Pick the LP backend | `--solver highs\|copt\|cuopt\|mosek` (the last three when built in) |
| Instance sizes without a solve | `./build/mcfcg_cli <file> --stats-only` |
| Export the compact LP | `./build/mcfcg_cli <file> --write-mps out.mps.gz` |
| Drop unreachable commodities | `./build/mcfcg_clean <file> --output out.txt` |
| Use from C++ | FetchContent, target `mcfcg`, `solve_tree_cg` / `solve_path_cg` ([front page](index.md#usage)) |
| How it works, every setting | [Method](method.md) |
| Results and how to reproduce them | [Results](results.md) |
| All the docs as text | <https://spoorendonk.dk/mcfcg/llms.txt>, <https://spoorendonk.dk/mcfcg/llms-full.txt> |

- **CommaLab** (any name, `.gz` allowed): vertex, arc and commodity counts, then `from to cost capacity` per arc (capacity < 0: none), then `source sink demand` per commodity; vertices from 1 ([UniPi](https://commalab.di.unipi.it/datasets/mmcf/)).
- **TNTP** (`*_net.tntp[.gz]`, trips in `*_trips.tntp[.gz]`): cost is `free_flow_time`, demands divided by the city's coefficient, built in for nine cities, else `--coef` ([TransportationNetworks](https://github.com/bstabler/TransportationNetworks)).
- **Data.** `data/` holds the benchmark instances: grid and planar (CommaLab), transportation (TNTP), intermodal ([Lienkamp and Schiffer, 2024](https://doi.org/10.1016/j.ejor.2023.09.019)).
- **Output.** One CSV header and one row on stdout; the log, banners and backend output on stderr.
- **Exit status.** 0 after a run, certified or not, also when an LP fails; 1 on bad arguments, an invalid instance or a backend that cannot start, with no row.
- **Silent: `objective` without `optimal`.** With `optimal` = 0 it is the best feasible value, else the lower bound (then equal to `lower_bound`), else `-inf`.
- **Silent: the default formulation is `path`.** Tree is the better choice on many commodities; pass `--formulation tree`.
- **Silent: a `.gz` input to `mcfcg_clean`** keeps its inner extension in the default output name (`x.txt_cleaned.txt`); name the output.

# Quick reference

```bash
# Build the CLI (HiGHS only)
cmake -B build -DMCFCG_INSTALL_GIT_HOOKS=OFF
cmake --build build -j

# Solve a file: a CSV header and one row on stdout, the log on stderr
./build/mcfcg_cli data/commalab/grid/grid1 --formulation tree

# Every option and default, the output columns, the exit status
./build/mcfcg_cli --help

# Pick the LP backend (copt, cuopt and mosek when built in)
./build/mcfcg_cli data/commalab/grid/grid1 --formulation tree --solver copt

# Instance sizes without a solve; the compact LP as MPS
./build/mcfcg_cli data/commalab/grid/grid1 --stats-only
./build/mcfcg_cli data/commalab/grid/grid1 --write-mps grid1.mps.gz

# Drop the commodities whose sink is unreachable
./build/mcfcg_clean data/commalab/grid/grid1 --output grid1-clean.txt
```

```cmake
# Use from C++: link the mcfcg target, call solve_tree_cg or solve_path_cg
set(CMAKE_CXX_STANDARD 23)
include(FetchContent)
set(MCFCG_INSTALL_GIT_HOOKS OFF)
FetchContent_Declare(mcfcg
    GIT_REPOSITORY https://github.com/spoorendonk/mcfcg.git
    GIT_TAG v0.1.0)
FetchContent_MakeAvailable(mcfcg)
target_link_libraries(app PRIVATE mcfcg)
```

- **CommaLab** (any name, `.gz` allowed): vertex, arc and commodity counts, then `from to cost capacity` per arc (capacity < 0: none), then `source sink demand` per commodity; vertices from 1 ([UniPi](https://commalab.di.unipi.it/datasets/mmcf/)).
- **TNTP** (`*_net.tntp[.gz]`, trips in `*_trips.tntp[.gz]`): cost is `free_flow_time`, demands divided by the city's coefficient, built in for nine cities, else `--coef` ([TransportationNetworks](https://github.com/bstabler/TransportationNetworks)).
- **Data.** `data/` holds the benchmark instances: grid and planar (CommaLab), transportation (TNTP), intermodal ([Lienkamp and Schiffer, 2024](https://doi.org/10.1016/j.ejor.2023.09.019)).
- **Exit status.** 0 after a run, certified or not, also when an LP fails; 1 on bad arguments, an invalid instance, a failed `--write-mps` or a backend that cannot start, with no row.
- **Silent: `objective` without `optimal`.** With `optimal` = 0 it is the best feasible value, else the lower bound (then equal to `lower_bound`), else `-inf`.
- **Silent: the default formulation is `path`.** Tree is the better choice on many commodities; pass `--formulation tree`.
- **Silent: a `.gz` input to `mcfcg_clean`** keeps its inner extension in the default output name (`x.txt_cleaned.txt`); name the output.

[Options](options.md) · [Method](method.md) · [Results](results.md) · [Front page](index.md#usage) · [llms.txt](https://spoorendonk.dk/mcfcg/llms.txt) · [llms-full.txt](https://spoorendonk.dk/mcfcg/llms-full.txt)

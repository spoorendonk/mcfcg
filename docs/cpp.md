# C++ reference

The C++23 library, in namespace `mcfcg`.

- Read an `Instance` with `read_commalab` or `read_tntp`, then call `solve_tree_cg` or `solve_path_cg` with a `CGParams`.
- Most `CGParams` fields are the CLI's [options](options.md), with the same defaults; the CLI also logs every iteration.
- This page describes main. v0.1.0, the tag below, lacks `unreachable_commodities` and the input checks: it solves an instance with a disconnected commodity without an error, and the tree master leaves that commodity out.

## Using it from CMake

Source-only: no install rules, no `find_package`. Build it inside your project
and link the target `mcfcg`, which brings the include root (`include/`) and HiGHS:

```cmake
cmake_minimum_required(VERSION 3.21)
project(app LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 23)  # v0.1.0's target does not pass C++23 on
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(MCFCG_INSTALL_GIT_HOOKS OFF)  # else v0.1.0 sets core.hooksPath in the fetched copy

include(FetchContent)
FetchContent_Declare(mcfcg
    GIT_REPOSITORY https://github.com/spoorendonk/mcfcg.git
    GIT_TAG        v0.1.0)
FetchContent_MakeAvailable(mcfcg)

add_executable(app main.cpp)
target_link_libraries(app PRIVATE mcfcg)
```

- **Clone or submodule** in your source tree: `add_subdirectory(mcfcg)` replaces the `FetchContent` lines.
- **First configure** fetches HiGHS (and, at v0.1.0, GoogleTest): it needs network access, zlib and a BLAS.
- **Only the library** is built: the tools `mcfcg_cli` and `mcfcg_clean` are targets outside `all`, built by name, and the tests are not configured. v0.1.0 still fetches GoogleTest and builds its tests and tools.
- **Release**: under a single-config generator with no `CMAKE_BUILD_TYPE`, the library and HiGHS compile with Release's flags and your own targets keep the empty type (v0.1.0 makes the whole project Release); `-DCMAKE_BUILD_TYPE=Release` optimizes everything.
- **`-march=native`** by default, tied to this CPU; `-DMCFCG_NATIVE_ARCH=OFF` builds portable code.
- **Other LP backends**: `-DMCFCG_USE_COPT=ON`, `-DMCFCG_USE_MOSEK=ON` or `-DMCFCG_USE_CUOPT=ON`, each needing its SDK.

A complete `main.cpp`; run it with an instance file, such as `data/commalab/grid/grid1` in a clone:

```cpp
#include <cstdio>

#include "mcfcg/cg/tree_cg.h"
#include "mcfcg/instance.h"

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <commalab-file>\n", argv[0]);
        return 1;
    }
    const mcfcg::Instance inst = mcfcg::read_commalab(argv[1]);
    const mcfcg::CGResult r = mcfcg::solve_tree_cg(inst, {.time_limit_seconds = 60.0});
    std::printf("%s %.6f (lower bound %.6f)\n", r.optimal ? "optimal" : "stopped",
                r.objective, r.lower_bound);
}
```

On grid1 it prints `optimal`, the objective (about 827319.0) and the lower bound.

## Instances

Header `mcfcg/instance.h`.

| Function | Does |
|---|---|
| `Instance read_commalab(path)` | Read a CommaLab file, `.gz` too ([formats](options.md#input-formats)) |
| `Instance read_tntp(net_path, trips_path, demand_coef)` | Read a TNTP pair, demands divided by `demand_coef` |
| `void write_commalab(inst, path)` | Write a CommaLab file; an uncapacitated arc as capacity `-1` |
| `std::vector<uint32_t> unreachable_commodities(inst)` | The commodities with no path from source to sink |

`Instance` holds `graph` (a CSR digraph), `cost` and `capacity` per arc
(`+inf`: uncapacitated), `commodities` (`source`, `sink`, `demand`, vertices
from 0) and `sources` (the commodities grouped by source).

## Solving

Headers `mcfcg/cg/tree_cg.h` and `mcfcg/cg/path_cg.h`.

| Function | Does |
|---|---|
| `CGResult solve_tree_cg(inst, params = {})` | Column generation on the tree formulation |
| `CGResult solve_path_cg(inst, params = {})` | Column generation on the path formulation |

Both throw `std::invalid_argument` on a commodity whose source or sink is no
vertex, whose demand is negative or not finite, or with demand and no path to
its sink.

| `CGParams` field | Default | CLI option |
|---|---|---|
| `max_iterations` | `10000` | `--max-iters` |
| `time_limit_seconds` | `0` (none) | `--time-limit` |
| `strategy` | `CGStrategy::PricerLight` | `--strategy` |
| `bounded_pricing` | `false` | `--bounded-pricing` |
| `num_threads` | `0` (all) | `--threads` |
| `pricing_batch_size` | `0` (all sources; partial under `pricer-heavy`) | `--batch-size` |
| `neg_rc_tol` | `-1e-3` | `--neg-rc-tol` |
| `row_inactivity_threshold` | `5` | `--row-inactivity` |
| `col_age_limit` | `5` (`0`: never; `pricer-heavy` never purges) | `--col-age-limit` |
| `max_cols_per_iter` | `50000` (`pricer-heavy`: one per row) | |
| `warm_start` | `true`: seed one column per row by a shortest-path sweep | |
| `pricing_filter` | `false`: price only sources whose last paths cross a new capacity row (on under `pricer-heavy`) | |
| `verbosity` | `Verbosity::Silent` (the CLI: `Iteration`) | |
| `solver_factory` | empty: HiGHS | `--solver` |

`solver_factory` returns a `std::unique_ptr<LPSolver>`:
`create_lp_solver(verbose, options)` (HiGHS; `options` are HiGHS option
name/value pairs, set after mcfcg's own, as the CLI's `--NAME VALUE`), or, when
built in, `create_copt_solver(verbose, gpu_mode)`,
`create_mosek_solver()` or `create_cuopt_solver()` (`mcfcg/lp/lp_solver.h`).

| `CGResult` field | Meaning |
|---|---|
| `objective` | the optimum; uncertified, the best feasible value, else the lower bound, else `-inf` |
| `lower_bound` | the best Lagrangian lower bound, `-inf` if none |
| `optimal` | certified optimal |
| `iterations`, `total_columns` | CG iterations and columns generated |
| `time_lp`, `time_pricing`, `time_separation`, `time_total` | seconds |
| `bounded_sources`, `priced_sources` | searches the bound cut short, of those run |

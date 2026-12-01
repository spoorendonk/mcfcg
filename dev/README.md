# Development

Building, testing and the instance data, for work on mcfcg itself; the user
documentation is the [site](https://spoorendonk.dk/mcfcg/). The agent
instructions and the gate are in [`CLAUDE.md`](../CLAUDE.md).

## Build

Requires a C++23 compiler (it is built with GCC 15, with Apple clang 21, and
weekly with the default compiler of Ubuntu 24.04), CMake 3.21+, zlib and a BLAS, which HiGHS' interior-point solver needs: `zlib1g-dev` and
`libopenblas-dev` on Debian/Ubuntu. Configuring downloads HiGHS and GoogleTest
from GitHub (FetchContent); nothing else needs installing. It also sets this
checkout's `core.hooksPath` to `.githooks` ([Git hooks](#git-hooks)) unless
`-DMCFCG_INSTALL_GIT_HOOKS=OFF` is given.

To push, also run `uv sync` once per checkout: it installs clang-format and
clang-tidy **22.1.8** (pinned in `pyproject.toml`) and the documentation
site's Sphinx build into `.venv`. The pre-push gate configures with
`-DMCFCG_REQUIRE_LINT=ON` and fails on any other clang version, including a
system clang-tidy on PATH, and on a `.venv` without the docs build.

```bash
cmake -B build
cmake --build build -j$(nproc)
```

There is no install step: run the binaries from `build/`. mcfcg is a C++
library and two command-line tools. There is no Python package: `uv sync`
installs development tools only, and `scripts/` are plain Python scripts.


### Use as a subproject

The library is consumed as source, by `add_subdirectory` or FetchContent, as
the CMake target `mcfcg`; there is no `install()` and no exported package. The
target carries HiGHS with it; set C++23 yourself, as v0.1.0's target does not
pass it on:

```cmake
cmake_minimum_required(VERSION 3.21)
project(app LANGUAGES C CXX)   # C is needed by HiGHS

set(CMAKE_CXX_STANDARD 23)
include(FetchContent)
set(MCFCG_INSTALL_GIT_HOOKS OFF)
FetchContent_Declare(mcfcg
    GIT_REPOSITORY https://github.com/spoorendonk/mcfcg.git
    GIT_TAG v0.1.0)
FetchContent_MakeAvailable(mcfcg)

add_executable(app main.cpp)
target_link_libraries(app PRIVATE mcfcg)
```

As a subproject (`PROJECT_IS_TOP_LEVEL` false) it defines the library and the
two tools, `mcfcg_cli` and `mcfcg_clean`, kept out of the consumer's `all` and
built by name, and stops there: no tests, no GoogleTest, no `cpp_example`, no
lint or docs gates, and no `core.hooksPath`. v0.1.0 predates that: it builds
all of them in `all` and sets the fetched clone's hooks path, hence
`MCFCG_INSTALL_GIT_HOOKS OFF` above.

```cpp
#include <cstdio>
#include <exception>

#include "mcfcg/cg/path_cg.h"   // solve_path_cg
#include "mcfcg/cg/tree_cg.h"   // solve_tree_cg
#include "mcfcg/instance.h"     // read_commalab, read_tntp

int main(int argc, char** argv) {
    if (argc != 2) {
        return 2;
    }
    try {
        const mcfcg::Instance inst = mcfcg::read_commalab(argv[1]);
        const mcfcg::CGResult result = mcfcg::solve_tree_cg(inst, {.time_limit_seconds = 60.0});
        std::printf("%s objective %.6f, lower bound %.6f\n",
                    result.optimal ? "optimal," : "not certified,", result.objective,
                    result.lower_bound);
    } catch (const std::exception& e) {   // unreadable or infeasible instance
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
}
```

`solve_path_cg` takes the same arguments. As a subproject v0.1.0 also builds its
own command-line tools and tests, so build your target by name
(`cmake --build build --target app`) to skip them; main builds only the library.

### macOS

The Mac build works with HiGHS alone. From a fresh clone, the `## Build & Test`
blocks in `CLAUDE.md` pass on it, Python and CLI tests included (Apple clang 21,
arm64). You need:

```bash
xcode-select --install                    # Apple clang, the SDK (zlib), python3
brew install cmake ninja uv coreutils     # coreutils provides `nproc`
uv sync                                   # pinned clang-format/clang-tidy wheels
```

Stock macOS has no `nproc`, and the build and test commands call it. Any
`nproc` on PATH works. The Mac mini gate ran with a two-line shim that prints
`sysctl -n hw.ncpu`, not with coreutils.

zlib comes from the SDK. HiGHS' interior-point solver uses Apple's Accelerate
framework as its BLAS, so you do not install OpenBLAS. To check that the solver
really is HiPO, run `mcfcg_cli … --verbose-solver`: every solve should log
`Running HiPO`. `ccache` (`brew install ccache`) is optional. pre-push builds in
a fresh worktree, so ccache only speeds that build up when a user-level ccache
`base_dir` is set. Behaviour that differs from Linux:

- **No GPU.** cuOpt needs CUDA, so leave `MCFCG_USE_CUOPT` off; it is off by
  default. `--solver cuopt` then exits with `cuOpt not available`.
- **`Python.Scripts` skips two more test classes.** Two in `timeout_memory_test` (the
  harness-timeout RSS test and `PgidMembersTest`) need Linux `/proc`, which
  the benchmark harness scans for process groups. On any platform the
  `cli_test` classes skip there too (they run as `CLI.EndToEnd`), and in a fresh
  clone the two committed-round checks in
  `analyze_bounded_pricing_ablation_test`, because the raw ablation logs are
  gitignored.
- **The benchmark scripts are Linux-only.** They run every solve under
  `/usr/bin/time -f %M`. That needs GNU time, but on macOS the file is BSD
  `time`, which rejects `-f`, so every benchmark cell fails.
- **`hooks.localCiCpus` has no effect.** It pins CPUs with `taskset`, which
  macOS lacks. pre-push says so and runs the local CI on every CPU.

### Optional

| Flag | Default | Effect |
|------|---------|--------|
| `-DMCFCG_USE_CUOPT=ON`   | OFF | Enable the NVIDIA cuOpt GPU LP backend. Defaults to cuOpt's incremental delta C API (`MCFCG_CUOPT_DELTA_API`, below), which requires the fork. |
| `-DMCFCG_CUOPT_DELTA_API=OFF` | ON | Opt out of the delta C API for stock (non-fork) cuOpt: falls back to the rebuild-from-scratch path, which recreates the whole LP every CG iteration — a serious performance degradation. Default ON requires the fork's `cuopt_c_delta.h` (configure errors if absent). Only meaningful with `-DMCFCG_USE_CUOPT=ON`. |
| `-DMCFCG_USE_COPT=ON`    | OFF | Enable the COPT LP backend (requires COPT installed, `COPT_HOME` set) |
| `-DMCFCG_USE_MOSEK=ON`   | OFF | Enable the MOSEK CPU barrier LP backend (requires MOSEK, `MOSEK_HOME` set) |
| `-DMCFCG_NATIVE_ARCH=OFF` | ON | Disable `-march=native`. Keep ON for SIMD auto-vectorization of the hot `cost[a] - mu[a]` pricing loop; only turn OFF for portable binaries. |
| `-DMCFCG_INSTALL_GIT_HOOKS=OFF` | ON | Stop configure from pointing this checkout's `core.hooksPath` at the tracked `.githooks/` (see below). |

### Git hooks

Development hooks are tracked in [`.githooks/`](https://github.com/spoorendonk/mcfcg/tree/main/.githooks): `commit-msg`
(Conventional Commits), `pre-commit` (checks, without reformatting, that every
tracked C++ file is clang-formatted) and `pre-push` (no merge commits on main,
a review receipt for the pushed commit, then a clean build and the tests,
including the `clang_format` and `clang_tidy:<path>` lint tests for what the
push changed, in a fresh worktree of that commit). They come from
[wcp](https://github.com/spoorendonk/wcp); see `CLAUDE.md` for the details.
Git only runs hooks from `core.hooksPath`, which is per-checkout config and
therefore cannot itself be tracked, so `cmake -B build` sets it for you. It
leaves an existing `.githooks` value alone and warns rather than overwriting a
hooksPath you set deliberately. To do it by hand, or after configuring with
`-DMCFCG_INSTALL_GIT_HOOKS=OFF`:

```bash
git config core.hooksPath .githooks
```

### cuOpt and the delta-API fork

The cuOpt backend mutates the restricted master incrementally (add/delete
columns and rows, re-solve), so by default it uses cuOpt's incremental delta C
API (`MCFCG_CUOPT_DELTA_API=ON`). Stock cuOpt has no such API; the default path
needs a cuOpt build that ships `cuopt_c_delta.h` — the
[`spoorendonk/cuopt`](https://github.com/spoorendonk/cuopt) fork (`delta-api-26.10`
branch, the delta API on the v26.10.00 release). **Build that fork first**
(configure errors out if the header is missing), or reconfigure with
`-DMCFCG_CUOPT_DELTA_API=OFF` to fall back to the rebuild-from-scratch path on
a stock cuOpt with its headers under `cuopt/mathematical_optimization/` (the
v26.08.00 release on; a cuOpt that keeps them under `cuopt/linear_programming/`,
such as the fork's older `delta-api` branch, fails the configure) — a serious performance degradation
(the whole LP is recreated every CG iteration), supported only as a
compatibility fallback. To use the fork, point the configure at it (an install
prefix or a source checkout both work):

```bash
# one combined build with both COPT and the cuOpt delta fork
cmake -B build -DCMAKE_INSTALL_MESSAGE=LAZY \
  -DMCFCG_USE_COPT=ON \
  -DMCFCG_USE_CUOPT=ON \
  -DCUOPT_INCLUDE_DIR=/path/to/cuopt/cpp/include \
  -DCUOPT_LIBRARY=/path/to/cuopt/cpp/build/libcuopt.so
cmake --build build -j$(nproc)
```

From v26.10 `libcuopt.so` is a GNU ld script naming the component libraries
`libcuopt_client.so` and `libcuopt_mathopt.so` in the same directory, so the
link line above still works and the binaries end up depending on those two.
They (and their `librmm` / `rapids_logger` deps) must be reachable by
the dynamic loader at run time. The build **embeds the cuOpt library directory
as an RPATH** — derived from `CUOPT_LIBRARY` — so `build/mcfcg_cli`, the tests,
and the tools run without exporting `LD_LIBRARY_PATH`. If you later **move the
fork's build directory**, either reconfigure (so the RPATH updates) or put the
new location on `LD_LIBRARY_PATH`:

```bash
export LD_LIBRARY_PATH=/path/to/cuopt/cpp/build:$LD_LIBRARY_PATH
```

The published v0.1.0 results used the fork's `delta-api` branch at commit
`8ea7a033a`, which keeps its headers under `cuopt/linear_programming/`: build
mcfcg's v0.1.0 tag against it to reproduce their timings. `delta-api-26.10`
gives the same objectives.

## Test

```bash
GTEST_BRIEF=1 ctest --test-dir build --output-on-failure --progress -j$(nproc)
```

A single test:

```bash
./build/mcfcg_tests --gtest_filter='PathCGSingleSource.OptimalObjective'
./build/mcfcg_integration_tests --gtest_filter='GridCorrectness.Grid1'
```

The test `Results.Table` checks that the results tables in the README and on
the results page match `results/cg_benchmark.csv`, and `Benchmark.Smoke` runs
grid1 and grid2 on HiGHS, both formulations, through the benchmark harness
and `check_reproduction.py` (Linux only: the harness needs GNU time).
`Options.Doc` checks that the options page's block is `mcfcg_cli --help` word for word;
after changing the help text, run
`python3 scripts/options_doc.py --binary build/mcfcg_cli` and commit the page.

The documentation site is the README and the user pages under `docs/`
(quick reference, options, C++, results, method), built by Sphinx; this directory
is not part of it. The test `docs_build` (`ctest --test-dir build -L docs`) builds it
warning-free; to build it by hand:

```bash
uv run --only-group docs sphinx-build -W -b html docs build/docs/html
```

## Input files

**CommaLab**, the default format: whitespace-separated numbers, vertices
numbered from 1. Three counts, then one line per arc, then one per commodity:

```
<vertices>
<arcs>
<commodities>
<from> <to> <cost> <capacity>        one per arc; capacity < 0: uncapacitated
<source> <sink> <demand>             one per commodity
```

**TNTP**, recognised by a file name ending in `_net.tntp` or `_net.tntp.gz`; the
matching `_trips` file holds the demands. The arc cost is the `free_flow_time`
column. Demands are divided by a coefficient that is built in for the nine
cities in [`scripts/README.md`](https://github.com/spoorendonk/mcfcg/blob/main/scripts/README.md), looked up by the file name up to its first `_`;
any other name exits with `use --coef`.

A file of either format is decompressed when its name ends in `.gz`.

**A demand is finite and at least 0.** Any other is refused with exit code 1, in
every mode, and so is a `--coef` that is not. A line of a TNTP net file or a
pair of a trips file that cannot be read is skipped, with a warning on stderr
that counts them; a trips pair of demand 0 is dropped without one.

**Every sink must be reachable from its source.** A commodity with demand and no
path makes the instance infeasible, and a solve refuses it with exit code 1
(`--stats-only` and `--write-mps` do not look for paths).
`mcfcg_clean` writes a copy of a CommaLab instance (it does not read TNTP)
without the unreachable commodities:

```bash
./build/mcfcg_clean instance.txt                  # writes instance_cleaned.txt
./build/mcfcg_clean instance.txt --output out.txt
```

It writes plain text. Name the output yourself for a `.gz` input: only the last
extension is replaced, so `x.txt.gz` becomes `x.txt_cleaned.txt`.

## Instance data

Four instance families from public sources:

| Family | Format | Source |
|--------|--------|--------|
| Grid | CommaLab | [UniPi MCF benchmark](https://commalab.di.unipi.it/datasets/mmcf/) |
| Planar | CommaLab | [UniPi MCF benchmark](https://commalab.di.unipi.it/datasets/mmcf/) |
| Transportation | TNTP (gz) | [TransportationNetworks](https://github.com/bstabler/TransportationNetworks) |
| Intermodal | CommaLab (gz) | [Lienkamp & Schiffer 2024](https://doi.org/10.1016/j.ejor.2023.09.019) |

Every instance of all four families is committed to this repository, so
reproducing any published row needs no download step. Three of the four can
also be re-derived from their original sources rather than taken on trust:
`scripts/download_commalab.sh` fetches grid and planar, and
`scripts/prepare_intermodal.sh` generates the intermodal instances (it needs
`git lfs`). Both skip what is already there, so in a clone, where the data is
committed, move the committed copies out of the way first
([how](https://github.com/spoorendonk/mcfcg/blob/main/scripts/README.md#instance-preparation)). The transportation instances have no fetch script — the committed
`.tntp.gz` files came from the linked TransportationNetworks repository
unmodified, and the CLI applies the per-city demand coefficient at read time
(the coefficients are tabulated in [`scripts/README.md`](https://github.com/spoorendonk/mcfcg/blob/main/scripts/README.md)).

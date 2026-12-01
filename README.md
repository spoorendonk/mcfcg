<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/logo-dark.svg">
  <img src="docs/figures/logo-light.svg" alt="" height="72">
</picture></p>

# mcfcg

<!-- docs:start -->
[![Docs](https://img.shields.io/badge/docs-spoorendonk.dk%2Fmcfcg-4338ca.svg)](https://spoorendonk.dk/mcfcg/)
[![arXiv](https://img.shields.io/badge/arXiv-2509.24656-b31b1b.svg)](https://arxiv.org/abs/2509.24656)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22058613.svg)](https://doi.org/10.5281/zenodo.22058613)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](https://github.com/spoorendonk/mcfcg/blob/main/LICENSE)

mcfcg solves the minimum-cost multicommodity flow problem by column generation,
with a tree-based and a path-based Dantzig-Wolfe decomposition. It is a C++23
library and command-line solver on HiGHS, with optional cuOpt, MOSEK and COPT
backends, and the implementation of
[Tree-based formulation for the multi-commodity flow problem](https://arxiv.org/abs/2509.24656)
(Spoorendonk and Petersen, arXiv:2509.24656).

<!-- figure:start -->
<p align="center"><picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/planar-dark.svg">
  <img src="docs/figures/planar-light.svg" alt="A planar network of 150 nodes with an optimal multicommodity flow; thicker edges carry more, saturated ones are in full colour." width="640">
</picture></p>

*The CommaLab instance `planar150` (150 nodes, 850 arcs, 2239 commodities) with an optimal flow; saturated edges in full colour.*
<!-- figure:end -->

## Problem

A digraph $G=(V,A)$ has arc costs $c_a$ and capacities $u_a$; commodity
$k \in K$ sends $d_k$ units from $o_k$ to $t_k$. The tree formulation groups
commodities by source, $K_s = \{k : o_k = s\}$. A column $t \in T_s$ is a tree
from $s$ to the sinks of $K_s$, with arc flow $f^t_a$ (the demand of the
commodities whose tree path uses $a$), cost $c_t = \sum_a c_a f^t_a$ and
weight $\xi_t$:

$$
\begin{aligned}
\min\;& \sum_{s}\sum_{t\in T_s} c_t\, \xi_t \\
\text{s.t.}\;& \sum_{t\in T_s} \xi_t = 1 && \forall s && [\pi_s] \\
& \sum_{s}\sum_{t\in T_s} f^t_a\, \xi_t \le u_a && \forall a\in A && [\mu_a \le 0] \\
& \xi_t \ge 0.
\end{aligned}
$$

The arc-flow formulation has a flow variable per commodity and arc. The path
formulation has a column per commodity and path, and a demand row per
commodity in place of a convexity row per source. All three:
[method](docs/method.md).

## Method

1. **Restricted master**: a convexity row per source (tree) or demand row per
   commodity (path), kept feasible by slack columns whose penalty grows.
2. **Lazy capacities**: a capacity row joins only when the LP flow exceeds it.
3. **Pricing**: one A* search per source on $c_a - \mu_a$, sources in parallel,
   giving a tree column per source or a path column per commodity.
4. **Bounds**: each full pricing pass gives a Lagrangian lower bound; the search
   stops at a relative gap of 1e-4, or when no column prices out.
5. **Purging**: capacity rows and (except under `pricer-heavy`) columns idle
   for more than five iterations leave.
6. **LP backends**: HiGHS (interior point) always; cuOpt, MOSEK, COPT opt-in.

The path decomposition is the classical one; the tree formulation is the
paper's. Pseudo-code and the iteration log: [method](docs/method.md).

## Results

<!-- results-table:start -->
| LP backend | Tree: time (s) | Tree: solved of 44 | Path: time (s) | Path: solved of 44 | Path / tree |
|---|---:|---:|---:|---:|---:|
| HiGHS | 31.8 | 43 | 57.9 | 38 | 1.82 |
| MOSEK | 14.0 | **44** | 22.4 | 41 | 1.59 |
| cuOpt | 15.2 | 43 | 21.9 | 40 | 1.44 |
| COPT (CPU) | **11.5** | **44** | 22.1 | 41 | 1.93 |
| COPT (GPU) | 14.1 | **44** | **20.0** | **42** | 1.42 |
<!-- results-table:end -->

- **Setup:** 44 instances (grid 15, planar 10, transportation 9, intermodal
  10), 7200 s limit, AMD Ryzen 9 3950X (32 threads) and RTX 5070 Ti, release v0.1.0.
- **Metric:** shifted geometric mean in seconds (shift 10 s), unsolved at the
  limit; solved is certified optimal and matching the reference.
- **Claim:** tree beats path on every backend, 1.4 to 1.9 times, and solves 43
  or 44 instances to path's 38 to 42.
- **Caveat:** intermodal runs with `--strategy pricer-heavy --bounded-pricing`.

Per family, versions and reproduction: [results](docs/results.md).

## Usage

Needs a C++23 compiler, CMake 3.21+, zlib and a BLAS (`zlib1g-dev
libopenblas-dev` on Ubuntu). CMake fetches HiGHS.

```bash
git clone https://github.com/spoorendonk/mcfcg.git
cmake -S mcfcg -B mcfcg/build -DMCFCG_INSTALL_GIT_HOOKS=OFF
cmake --build mcfcg/build -j
```

Solve an instance (the result row is on stdout, the log on stderr):

```console
$ mcfcg/build/mcfcg_cli mcfcg/data/commalab/grid/grid1 --formulation tree 2>/dev/null
instance,formulation,iterations,columns,objective,lower_bound,optimal,time,time_lp,time_pricing,time_separation
mcfcg/data/commalab/grid/grid1,tree,11,61,827319.001065,827318.076627,1,0.091,0.030,0.053,0.000
```

From C++, fetch the release and link the `mcfcg` target:

```cmake
set(CMAKE_CXX_STANDARD 23)
include(FetchContent)
set(MCFCG_INSTALL_GIT_HOOKS OFF)
FetchContent_Declare(mcfcg
    GIT_REPOSITORY https://github.com/spoorendonk/mcfcg.git
    GIT_TAG v0.1.0)
FetchContent_MakeAvailable(mcfcg)
target_link_libraries(app PRIVATE mcfcg)
```

```cpp
#include <cstdio>

#include "mcfcg/cg/tree_cg.h"
#include "mcfcg/instance.h"

int main(int argc, char** argv) {
    const mcfcg::Instance inst = mcfcg::read_commalab(argv[1]);
    const mcfcg::CGResult r = mcfcg::solve_tree_cg(inst, {.time_limit_seconds = 60.0});
    std::printf("%s %.6f (lower bound %.6f)\n", r.optimal ? "optimal" : "stopped",
                r.objective, r.lower_bound);
}
```

More: [quick reference](docs/quickref.md), [options](docs/options.md),
[results](docs/results.md), [method](docs/method.md).

## Citing

Cite the paper and the release. GitHub's *Cite this repository* reads
[`CITATION.cff`](https://github.com/spoorendonk/mcfcg/blob/main/CITATION.cff).

```bibtex
@misc{spoorendonk2026treemcf,
  title        = {Tree-based formulation for the multi-commodity flow problem},
  author       = {Spoorendonk, Simon and Petersen, Bj{\o}rn},
  year         = {2026},
  eprint       = {2509.24656},
  archivePrefix= {arXiv},
  primaryClass = {math.OC},
  url          = {https://arxiv.org/abs/2509.24656}
}

@software{spoorendonk2026mcfcg,
  title     = {mcfcg: column generation for minimum-cost multicommodity flow},
  author    = {Spoorendonk, Simon and Petersen, Bj{\o}rn},
  year      = {2026},
  version   = {0.1.0},
  doi       = {10.5281/zenodo.22058613},
  url       = {https://doi.org/10.5281/zenodo.22058613}
}
```

## License

MIT. See [LICENSE](https://github.com/spoorendonk/mcfcg/blob/main/LICENSE).
`include/mcfcg/graph/` and one loop in `include/mcfcg/cg/pricer_base.h` are
BSL-1.0; see [THIRD_PARTY_NOTICES.md](https://github.com/spoorendonk/mcfcg/blob/main/THIRD_PARTY_NOTICES.md).

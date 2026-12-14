<!-- wcp: CLAUDE.md base=91ce1f117627 type=cpp -->
<!-- wcp-declined: a6e5ec6d33d8 CLAUDE.md Discipline -->
<!-- wcp-declined: 1a2483f6e234 Plan Adherence -->
<!-- wcp-declined: e1a2b49b4c80 Reference Correctness -->
<!-- wcp-declined: 027569c8a6fc Common Mistakes -->
<!-- wcp-declined: 913ba5bd4d6f LSP -->
# Project: mcfcg

Column generation solver for minimum-cost multicommodity flow (MCF), with path-
and tree-based Dantzig-Wolfe decompositions. C++23, HiGHS built in, optional
cuOpt, COPT and MOSEK backends.

This file holds what every session needs. The rest is read on demand:

| Read | When |
|---|---|
| `docs/method.md` | the algorithm: formulations, CG loop, pricing, bounds, strategies, the iteration log |
| `dev/architecture.md` | why the solver is built as it is: slack ceiling, certify solve, HiPO, cuOpt and intermodal pitfalls |
| `results/ablation/README.md` | before touching bounded pricing, its default, or citing a number about it |
| `scripts/README.md` | benchmark runs, reproduction, consolidating logs, instance preparation |
| `dev/README.md` | backend SDK setup, the cuOpt fork, macOS, use as a subproject, input formats |
| `PROVENANCE.txt` | where every committed result comes from |
| `mcfcg_cli --help` | every option and default |

Issues, reviews, pushing, scratch and runs follow wcp's shared and group rules.

## Communication Style

Be terse. No preamble. No filler.

## Code Navigation

LSP (`goToDefinition`, `hover`, `documentSymbol`) for symbols; Grep with `-n`
and a small `head_limit` for strings; `Read` with `offset`/`limit` for the
slice. Bound the output, whichever tool produces it. clangd reads
`build/compile_commands.json`, so configure first.

## Build & Test

Run `uv sync` once per checkout, linked worktrees too: it puts the pinned
clang-format and clang-tidy and the Sphinx build in `.venv`. `pre-push` runs the
tagged blocks below by tag, so keep them executable as written. On a shared
machine run builds and pushes under the machine lock (`xk lock -- CMD`).

```clean
rm -rf build
```

```build
cmake -B build -G Ninja -DCMAKE_INSTALL_MESSAGE=LAZY -DMCFCG_REQUIRE_LINT=ON && cmake --build build -j$(nproc)
```

```test
GTEST_BRIEF=1 ctest --test-dir build --output-on-failure --progress -j$(nproc)
```

```lint-every
^\.clang-tidy-version$
^pyproject\.toml$
```

`-G Ninja` is required: pre-push reads the ninja dependency log to tidy only
what a push changed. `lint-every` names the files whose change re-tidies every
unit.

```bash
ctest --test-dir build -LE lint -j$(nproc)                       # skip the lint while iterating
ctest --test-dir build -L lint -j4                               # the lint alone; needs only a configure
./build/mcfcg_integration_tests --gtest_filter='GridCorrectness.Grid1'   # one test; unit tests: mcfcg_tests
./build/mcfcg_cli data/commalab/grid/grid1 --formulation tree    # objective 827319, optimal 1
python3 -m unittest discover -s test/python -p '*_test.py' -k preserves  # script tests; drop -k for all
python3 scripts/results_table.py                                 # rewrite the results numbers on README/docs
python3 scripts/options_doc.py --binary build/mcfcg_cli          # rewrite docs/options.md from --help
.venv/bin/python -m sphinx -W -b html docs build/docs/html       # docs site (ctest: docs_build)
```

- C++ tests are GoogleTest, `test/<module>_test.cpp`, with descriptive names.
- Script tests are stdlib unittest, `test/python/<module>_test.py`, directly in
  that directory: another suffix or a subdirectory is silently not run. They
  guard the provenance of committed results, where a bug is a blank or
  mislabelled column, not a crash.
- Run the tests before calling work done, even for a trivial-looking change.

## C++

- C++23 (`std::expected`, concepts, ranges, `constexpr`). `#pragma once`;
  minimal includes in headers, forward-declare.
- A single root `CMakeLists.txt`; dependencies by FetchContent.
- Formatting is Google, by `.clang-format`. Nothing formats for you and
  pre-commit only checks; before committing run
  `git ls-files -z '*.h' '*.cpp' | xargs -0 .venv/bin/clang-format -i`.
- **Naming is not Google.** `.clang-tidy` enforces: functions, locals,
  parameters, public members and namespaces `lower_case`; private members
  **leading** `_` (`_source_arcs`); constants and macros `UPPER_CASE`; enums and
  enumerators `CamelCase`. Protected members are unconstrained (gtest fixtures).
- Type names are two-tier and not enforced: `CamelCase` for the domain layer
  (`MasterBase`, `TreePricer`), `snake_case` for STL-like containers and graph
  algorithms (`static_map`, `thread_pool`). Match the layer you are in.

## clang-tidy

Every finding blocks the push, cognitive complexity included. Both tools are
pinned to 22.1.8 (`.clang-format-version`, `.clang-tidy-version`,
`pyproject.toml`); the group moves the version for every repo together, through
the hub. How the gate works: the header of `cmake/Lint.cmake`.

- Fix the cause. For a finding that is wrong at its site, use
  `NOLINTNEXTLINE(check)` with a comment saying why; never widen the config. It
  applies to the literal next line: prose above, pragma last, and for a template
  between the `template<...>` line and the signature.
- On a complexity warning, split along real responsibilities, not mechanically.
  If the domain makes the function complex, say why and suppress.
- Use the `clang_tidy:<path>` tests, not clang-tidy by hand: a bare
  `clang-tidy -p build FILE` silently skips every header, where most of the code
  lives. By hand it needs `--config-file=.clang-tidy` and
  `--header-filter="^$PWD/(include|src|test)/"`.
- Bulk fixes: the `tidy-fix` target only (serial, clean tree), narrowed with
  `-DMCFCG_TIDY_FIX_CHECKS='-*,some-check'`. `run-clang-tidy -fix` applies only
  some of its fixes, and parallel `--fix` runs corrupt the shared headers.
- The gate builds HiGHS only, so `src/lp/{copt,cuopt,mosek}_solver.cpp` are not
  linted at push. After editing one, configure with its `-DMCFCG_USE_*=ON` and
  run `ctest -L lint`.

## Git hooks and the gate

Hooks are tracked in `.githooks/` (from wcp, edited here; `wcp doctor` tells the
two apart by their `# wcp:` line, so leave it in place). `core.hooksPath` is per
clone: `cmake -B build`, `wcp init` or `git config core.hooksPath .githooks`
sets it, and **until then a clone has no gate**. The hooks call no wcp; if it is
not on PATH, say so, do not install it.

- `pre-commit` checks clang-format over every tracked C++ file. No tests.
- `commit-msg`: Conventional Commits (`feat`, `fix`, `refactor`, `test`, `docs`,
  `style`, `perf`, `chore`, `build`, `ci`), subject ≤72 characters, saying why.
- `pre-push` refuses merge commits on main and a HEAD without a review receipt,
  then runs the blocks above in a fresh worktree of the pushed commit. A push
  of only `*.md` files skips that run, except this file, any `README.md` and
  `docs/`.
- **Never `--no-verify`** unless explicitly asked. Fix the cause, or change the
  hook deliberately and commit that.
- `git config hooks.localCiCpus 0-3` makes the blocks' `$(nproc)` four (Linux).

GitHub Actions is no gate: `ci.yml` is a weekly check-up (never add a push or
pull-request trigger, or a more frequent schedule), `docs.yml` deploys the site.
A red weekly run is a finding to fix.

## Git workflow and review

Trunk-based, linear history: commit to `main`, push when the gate passes. A
branch is optional, cut from an up-to-date `main`, short-lived, landed by rebase
or squash. After a push, close each issue it resolved and delete the branch.

Each issue: check it is clear (else plan in a comment on it) → implement → gate
and commit → one cold reviewer on the unpushed **commits**, at most two rounds,
fixes between → receipt → push → close. The reviewer gets the range, the issue's
requirement and these rules, and starts no other agent and no `code-review`
skill. File what is left only with a concrete failure scenario or a missing
acceptance criterion; fix or drop nits.

Record the review on a clean tree, and push the receipt with the commit. With
`SHA` the full id from `git rev-parse HEAD`:

```sh
git update-ref refs/reviews/SHA SHA
git push --atomic origin SHA:refs/heads/main refs/reviews/SHA
```

The receipt says that this commit was reviewed, so every new commit needs its
own. The fix after round two is not reviewed again: that round's reviewer reads
it (`git show SHA`) against its findings, and what it does not confirm is taken
out and becomes its own issue.

Issues are picked up cold, often on another machine: self-contained, no local
paths, stable links.

## Working rules

- Follow the agreed plan; if it should change or is not working, say so first.
  No TODOs or stubs unless asked.
- **Match references exactly** when implementing from a paper, pseudocode or
  reference code: no early exits, caps or shortcuts that change behaviour, every
  edge case kept, no approximations unless asked.
- Verify that functions, flags and methods exist before using them.
- Performance matters, these are solvers; profile before micro-optimising.
- When a better instruction would have prevented a mistake, fix this file in the
  same commit. Keep it near 15 KB: reference material goes to `dev/` or `docs/`.

## Docs and results

- The site (`docs/`, Sphinx, https://spoorendonk.dk/mcfcg/) is the README plus
  the user pages. Contributor material goes to `dev/`, off the site.
- **Never type a number from a run by hand.** `scripts/results_table.py` writes
  them between `<!-- name:start/end -->` markers from `results/`, and ctest
  `Results.Table` checks them: add a marker and a generator.
- Run logs are not committed; the per-run CSV rows and the runner are the record.
- `docs/options.md` is `--help` word for word: edit the text in `src/main.cpp`.
- A link from the README or a page to a repository file that is not a page must
  be an absolute GitHub URL, or the `-W` build fails.
- `-W` does not see a `{pcode}` block that fails to typeset: look at the method
  page after changing one.
- When `docs/conf.py` starts reading a new file, add it to `docs.yml`'s `paths`.

## Architecture

`solve_cg<Master, Pricer, GetDuals>` (`include/mcfcg/cg/cg_loop.h`) is the one CG
loop; most of the code is templates in headers.

| Where | What |
|---|---|
| `include/mcfcg/cg/master_base.h`, `master.h`, `tree_master.h` | restricted master, slacks, lazy capacity rows; path, tree |
| `include/mcfcg/cg/pricer_base.h`, `pricer.h`, `tree_pricer.h` | pricing sweep; path, tree |
| `include/mcfcg/cg/path_cg.h` | `CGParams`, the `CGStrategy` presets |
| `include/mcfcg/lp/lp_solver.h`, `src/lp/` | LP interface and the backends |
| `include/mcfcg/graph/` | static digraph, `shortest_path_search` |
| `include/mcfcg/util/tolerances.h` | every tolerance and how they relate |
| `src/io/`, `src/connectivity.cpp` | CommaLab and TNTP I/O; endpoint and reachability checks |
| `include/mcfcg/source/`, `src/source/` | the compact source LP (`--write-mps`) |

**Use the tree formulation**, with `--strategy pricer-heavy` on intermodal. The
CLI's default is `path`, whose master has a row per commodity and is up to 100×
slower on high-commodity instances; `scripts/benchmark_solvers.py` defaults to
tree.

### Invariants: breaking one gives wrong results

- **Upper bound.** `best_ub` moves only in an iteration with no basic slack and
  no new capacity row. With a slack basic (`#slk` > 0) the LP objective is a
  penalty, not a bound. Both optimal exits report `best_ub`, never that
  iteration's `obj` (#40).
- **Lower bound.** `best_lb` moves only when `pricer.priced_all()`. It is the
  π-free Lagrangian bound, valid for any μ ≤ 0 whatever the slacks do: add up
  `sp_k` without subtracting π_k, and take `compute_capacity_dual_term(mu)`
  before separation changes the rows.
- **Slack ceiling.** A slack cheaper than the real columns of its row stays
  basic forever, and the LP can sit below the true optimum. The ceiling depends
  on the backend (`LPSolver::max_slack_cost()`: 1e7 HiGHS and cuOpt, 1e9 COPT
  and MOSEK). The sign of one too low: `best_lb` above the LP objective while
  slacks are basic.
- **Slack mode `EdgeRows`** has no slack at init, so it needs
  `CGParams::warm_start`.
- **`bump_active_slacks` runs at the end of an iteration, before the purges:** it
  reads primals, which COPT invalidates on a delete. Do not loop it to a fixed
  point around `solve()`; that need not terminate.
- **No duplicate columns.** One means a bug in pricing or in a reduced cost.
- **Reduced costs** are recomputed in floating point on the path found; the
  search runs on integers (scale 1e9), with negative arcs clamped to 0.
- **Bad input is refused, not solved.** `require_valid_endpoints` runs before
  `init`, as the pricers index unchecked; `require_connected` runs after the
  warm-start sweep, over only the sources it left unsettled (a search per source
  costs as much as a solve). Without it the tree master certifies optima with a
  commodity left out (#60). A pricer stand-in must forward `unsettled_sources()`.
- **Pricing cursor.** `clear_postponed()` clears the flags and keeps the partial
  pricing cursor; `reset_postponed()` resets both, for the warm start and
  exhausted pricing.
- **Heap ties** in `dijkstra.h` (strict `<`, first least child, last item to the
  root on a pop) decide which columns are found; `DijkstraTies.SettleOrderGolden`
  pins them.
- **LP interface:** `add_cols` and `add_rows` take `starts` of size n+1 with
  `starts[n] == values.size()`.
- **`write_commalab`** writes `-1` for an infinite capacity and keeps fractional
  costs; never round them.

### LP backends

- Every backend runs barrier, presolve off, crossover off, `BARRIER_TOL`, and
  prints an `[lp-config]` line. Keep them alike: the benchmark compares them.
- **HiGHS must run HiPO.** Its extras are linked statically
  (`BUILD_SHARED_EXTRAS_LIB OFF`). After a HiGHS bump, check that
  `--verbose-solver` logs `Running HiPO` on every solve and that
  `RCValidation.WinnipegPath` passes, starting from `rm -rf build`.
- Keep the `[lp-fallback]` prefix (HiPO failed, simplex redid the LP, #63): the
  benchmark scripts count it.
- **cuOpt needs the `spoorendonk/cuopt` fork** (delta API). The path master of a
  high-commodity instance does not fit a 16 GB GPU: use tree. On stock cuOpt a
  failed barrier may be reported as optimal with a wrong objective (#33, fixed
  in the fork); an objective far above the tree's means that.

### Bounded pricing (`--bounded-pricing`)

Exact, off by default, on in the benchmark for intermodal only. Call it the
*bound*, never a cutoff: that word means other things here, and the analyzer
accepts one banner spelling. When measuring it:

- Run both arms in one session on one build, never against an archived run or
  `results/cg_benchmark.csv`.
- Report `per_price_us` over cells with `traj_moved=0`; a raw wall-clock delta
  is mostly a changed iteration count.
- Give results per backend, and never a family total from a subset of it.

### Adding a tunable

Decide whether it is a raw `CGParams` field, part of an existing `CGStrategy`
bundle, or a new strategy. `PricerHeavy` overrides some raw fields
(`path_cg.h` says which).

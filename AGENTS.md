<!-- wcp: CLAUDE.md base=91ce1f117627 type=cpp -->
<!-- wcp-declined: a6e5ec6d33d8 CLAUDE.md Discipline -->
<!-- wcp-declined: 1a2483f6e234 Plan Adherence -->
<!-- wcp-declined: e1a2b49b4c80 Reference Correctness -->
<!-- wcp-declined: 027569c8a6fc Common Mistakes -->
<!-- wcp-declined: 913ba5bd4d6f LSP -->
## Quick reference

From a fresh clone on Linux, with a C++23 compiler, CMake 3.21+, Ninja, uv, zlib and a BLAS
(`zlib1g-dev`, `libopenblas-dev`). Configuring fetches HiGHS and GoogleTest.

```bash
uv sync   # once per checkout, linked worktrees too: the pinned clang tools and the Sphinx build, in .venv
cmake -B build -G Ninja -DCMAKE_INSTALL_MESSAGE=LAZY -DMCFCG_REQUIRE_LINT=ON && cmake --build build -j$(nproc)
GTEST_BRIEF=1 ctest --test-dir build --output-on-failure --progress -j$(nproc)   # the gate's suite
ctest --test-dir build -LE lint -j$(nproc)                       # without the lint, while iterating
./build/mcfcg_integration_tests --gtest_filter='GridCorrectness.Grid1'   # one test; unit tests: mcfcg_tests
./build/mcfcg_cli data/commalab/grid/grid1 --formulation tree    # objective 827319, optimal 1
python3 -m unittest discover -s test/python -p '*_test.py' -k preserves  # script tests; drop -k for all
```

# Project: mcfcg

Column generation solver for minimum-cost multicommodity flow (MCF), with path- and tree-based
Dantzig-Wolfe decompositions: a C++23 library (CMake target `mcfcg`) and the tools `mcfcg_cli` and
`mcfcg_clean`. HiGHS is built in; cuOpt, COPT and MOSEK are optional backends. There is no Python
package: `scripts/` is stdlib Python. `mcfcg_cli --help` lists every option and default.

## Read before

| Before you | Read |
|---|---|
| change anything in `include/mcfcg/` or `src/`: the CG loop, masters, slacks, pricers, Dijkstra, bounds, input checks, an LP backend, a `CGParams` field; bump HiGHS; judge an odd objective | `dev/architecture.md`: the file map, and the invariants whose breach gives wrong results without an error |
| change the algorithm, or need its terms or the iteration log explained | `docs/method.md` |
| touch or measure bounded pricing, change its default, or cite a number about it | `dev/architecture.md`, Bounded pricing, then `results/ablation/README.md` |
| fix or suppress a clang-tidy finding, run clang-tidy by hand, or edit the COPT, cuOpt or MOSEK backend | `dev/lint.md` |
| edit `docs/`, the README or the `--help` text, or commit or quote a result | `dev/docs-and-results.md` |
| run benchmarks, reproduce results, consolidate logs or prepare instances | `scripts/README.md` |
| ask where a committed result comes from | `PROVENANCE.txt` |
| set up a backend SDK or the cuOpt fork, build on macOS, use mcfcg as a subproject, or read an input format | `dev/README.md` |

## Working rules

- **Be terse.** No preamble. No filler.
- **Linux first.** The code must be right on Linux. A macOS-only failure gets a small portable fix.
  There is no Windows work.
- Follow the agreed plan; if it should change or is not working, say so first. No TODOs or stubs
  unless asked.
- **Match references exactly** when implementing from a paper, pseudocode or reference code: no
  early exits, caps or shortcuts that change behaviour, every edge case kept, no approximations
  unless asked.
- Verify that functions, flags and methods exist before using them.
- Performance matters, these are solvers; profile before micro-optimising.
- Navigate narrowly: the language server for symbols (clangd reads `build/compile_commands.json`,
  so configure first), a bounded search for strings, then only the slice of a file you need. Bound
  the output, whichever tool produces it.
- Run the tests before calling work done, even for a trivial-looking change.
- When a better instruction would have prevented a mistake, fix this file in the same commit. Keep
  it at most 10,000 bytes: what matters for one kind of task goes to a page under `dev/`, with a
  line in the table above. Leave the comment lines at the top, the `# Project:` heading and the
  tagged blocks under **Build & Test** as they are: tools read them. `CLAUDE.md` is a symlink to
  this file.

## Build & Test

`pre-push` runs the tagged blocks below by tag, so keep them executable as written. Without what
`uv sync` puts in `.venv`, the `build` block's configure fails. On a shared machine run builds and
pushes under the machine lock (`xk lock -- CMD`).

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

- `-G Ninja` is required: pre-push reads the ninja dependency log to tidy only what a push changed.
  `lint-every` names, one regex per line, the files whose change re-tidies every unit.
- The push tidies a changed source's own unit and a changed header through a stub unit, not its
  includers. Most of the code is templates in headers, so after a header change run the whole lint
  yourself (`ctest --test-dir build -L lint -j4`; it needs only a configure).
- C++ tests are GoogleTest, `test/<module>_test.cpp`, with descriptive names. A new source joins
  `mcfcg_tests` in `CMakeLists.txt`; adding or removing a first-party `.cpp` also changes the lint
  test count that the `lint` job of `.github/workflows/ci.yml` asserts.
- Script tests are stdlib unittest, `test/python/<module>_test.py`, directly in that directory:
  another suffix or a subdirectory is silently not run. They guard the provenance of committed
  results, where a bug is a blank or mislabelled column, not a crash.

## C++

- C++23 (concepts, ranges, `constexpr`); errors are exceptions. `#pragma once`; minimal includes in
  headers, forward-declare.
- One root `CMakeLists.txt` holds every target and test (the lint tests: `cmake/Lint.cmake`).
- Formatting is Google-based, by `.clang-format`. Nothing formats for you and pre-commit only
  checks; before committing run
  `git ls-files -z '*.h' '*.cpp' | xargs -0 .venv/bin/clang-format -i`.
- **Naming is not Google.** `.clang-tidy` enforces: functions, locals, parameters, public members
  and namespaces `lower_case`; private members **leading** `_` (`_source_arcs`); constants and
  macros `UPPER_CASE`; enums and enumerators `CamelCase`. Protected members are unconstrained
  (gtest fixtures).
- Type names are two-tier and not enforced: `CamelCase` for the domain layer (`MasterBase`,
  `TreePricer`), `snake_case` for STL-like containers and graph algorithms (`static_map`,
  `thread_pool`). Match the layer you are in.

## clang-tidy

Every finding blocks the push, cognitive complexity included. Fix the cause; where a finding is
wrong at its site, suppress it there with `NOLINTNEXTLINE(check)` and a reason, and never widen the
config. Use the `clang_tidy:<path>` tests: a bare `clang-tidy -p build FILE` silently skips every
header. The push does not lint `src/lp/{copt,cuopt,mosek}_solver.cpp`. The rest is in `dev/lint.md`.

## Git, hooks and the gate

Trunk-based, linear history: commit to `main`, push when the gate passes. A branch is optional, cut
from an up-to-date `main`, short-lived, landed by rebase or squash. After a push, close each issue
it resolved and delete the branch. Write an issue to be picked up cold: self-contained, no local
paths, stable links.

The hooks are shell files tracked in `.githooks/` that call no wcp. They came from wcp and are
edited here: leave each one's `# wcp:` line in place. `core.hooksPath` is per clone:
`cmake -B build`, `wcp init` or `git config core.hooksPath .githooks` sets it, and **until then a
clone has no gate**. If `wcp` is not on PATH, say so; do not install it.

- `pre-commit` checks clang-format over every tracked C++ file. No tests.
- `commit-msg`: Conventional Commits (`feat`, `fix`, `refactor`, `test`, `docs`, `style`, `perf`,
  `chore`, `build`, `ci`), subject ≤72 characters, saying why. `fixup!`, `squash!` and `amend!`
  subjects pass, for `git rebase --autosquash`: fold them away before pushing to `main`.
- `pre-push` refuses merge commits on `main` and a HEAD without a review receipt, then runs the
  blocks above in a fresh worktree of the pushed commit. A push of only `*.md` files skips that
  run, except this file, any `README.md` and `docs/`.
- **Never `--no-verify`** unless explicitly asked. Fix the cause, or change the hook deliberately
  and commit that.
- `git config hooks.localCiCpus 0-3` makes the blocks' `$(nproc)` four (Linux).

GitHub Actions is no gate: `ci.yml` is a weekly check-up (never add a push or pull-request
trigger, or a more frequent schedule), `docs.yml` deploys the site. A red weekly run is a finding
to fix.

## Review receipt

Code is reviewed before it lands on `main`, by a reviewer that did not write it, on commits, never
on uncommitted changes. Record the review on a clean tree and push the receipt with the commit, or
`pre-push` refuses the push:

```sh
git update-ref "refs/reviews/$(git rev-parse HEAD)" HEAD
git push --atomic origin HEAD "refs/reviews/$(git rev-parse HEAD)"
```

The receipt says that this commit was reviewed, so every new commit needs its own.

## Docs and results

**Never type a number from a run by hand:** `scripts/results_table.py` writes them from `results/`.
`docs/` is the public site; contributor material goes to `dev/`. The rest is in
`dev/docs-and-results.md`.

## Architecture

`solve_cg<Master, Pricer, GetDuals>` (`include/mcfcg/cg/cg_loop.h`) is the one CG loop; most of
the code is templates in headers.

**Use the tree formulation**, with `--strategy pricer-heavy` on intermodal. The CLI's default is
`path`, whose master has a row per commodity and is up to 100× slower on high-commodity instances;
`scripts/benchmark_solvers.py` defaults to tree.

The file map, the invariants and the rules for the LP backends are in `dev/architecture.md`.

# Formatting and clang-tidy

How to format, how to fix or suppress a clang-tidy finding, and what the lint gate does not
cover: read it before you act on a finding, run either tool by hand, or edit an optional LP
backend.

Both tools are pinned to 22.1.8 (`.clang-format-version`, `.clang-tidy-version`,
`pyproject.toml`), one version for all the maintainer's repositories: never bump it here alone.
How the gate works is in the header of `cmake/Lint.cmake`.

## Formatting

Formatting is Google-based, by `.clang-format`. Nothing formats for you and pre-commit only
checks; before committing run

```bash
git ls-files -z '*.h' '*.cpp' | xargs -0 .venv/bin/clang-format -i
```

## Findings

Every finding blocks the push, cognitive complexity included.

- Fix the cause. For a finding that is wrong at its site, use `NOLINTNEXTLINE(check)` with a
  comment saying why; never widen the config. It applies to the literal next line: prose above,
  pragma last, and for a template between the `template<...>` line and the signature.
- On a complexity warning, split along real responsibilities, not mechanically. If the domain
  makes the function complex, say why and suppress.

## Running it

- Use the `clang_tidy:<path>` tests, not clang-tidy by hand: a bare `clang-tidy -p build FILE`
  silently skips every header, where most of the code lives. By hand it needs
  `--config-file=.clang-tidy` and `--header-filter="^$PWD/(include|src|test)/"`.
- Bulk fixes: the `tidy-fix` target only (serial, clean tree), narrowed with
  `-DMCFCG_TIDY_FIX_CHECKS='-*,some-check'`. `run-clang-tidy -fix` applies only some of its
  fixes, and parallel `--fix` runs corrupt the shared headers.

## What the push does not lint

- The push tidies a changed source's own unit and a changed header through a stub unit, not its
  includers. Most of the code is templates in headers, so after a header change run the whole
  lint yourself (`ctest --test-dir build -L lint -j4`; it needs only a configure).
- The gate builds HiGHS only, so `src/lp/{copt,cuopt,mosek}_solver.cpp` are not linted at push.
  After editing one, configure with its `-DMCFCG_USE_*=ON` and run
  `ctest --test-dir build -L lint`.

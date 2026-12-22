# The docs site and committed results

How the documentation site is built and checked, and how numbers from benchmark runs get into it:
read it before you edit `docs/` or the README, change the text of `mcfcg_cli --help`, or commit
or quote a result.

## The site

- The site (`docs/`, Sphinx, https://spoorendonk.dk/mcfcg/) is the README plus the user pages.
  Contributor material goes to `dev/`, off the site.
- Build it by hand with `uv run --only-group docs sphinx-build -W -b html docs build/docs/html`;
  the ctest `docs_build` does the same.
- `docs/options.md` is `--help` word for word (`Options.Doc`): edit the text in `src/main.cpp`,
  then run `python3 scripts/options_doc.py --binary build/mcfcg_cli`.
- A link from the README or a page to a repository file that is not a page must be an absolute
  GitHub URL, or the `-W` build fails.
- `-W` does not see a `{pcode}` block that fails to typeset: look at the method page after
  changing one.
- When `docs/conf.py` starts reading a new file, add it to the `paths` of
  `.github/workflows/docs.yml`, which deploys the site.

## Results

- **Never type a number from a run by hand.** `scripts/results_table.py` writes them between
  `<!-- name:start/end -->` markers from `results/`, and ctest `Results.Table` checks them: add a
  marker and a generator.
- Committed tables are in `results/`; a benchmark run writes under the ignored `bench_runs/`
  ([`scripts/README.md`](../scripts/README.md)).
- Run logs are not committed; the per-run CSV rows and the runner are the record.
  `PROVENANCE.txt` says where every committed result comes from.
- `ctest --test-dir build -R '^Benchmark' --output-on-failure` is the benchmark smoke; it writes
  into `build/benchmark_smoke/`.

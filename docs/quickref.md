# Quick reference

How to build and call mcfcg, as a command or a library, and what it prints.

## Terminal

```bash
# Build ./build/mcfcg_cli and ./build/mcfcg_clean, tied to this CPU, from a clone
# (needs C++23, CMake 3.21+, zlib and a BLAS; Ubuntu: zlib1g-dev libopenblas-dev)
git clone https://github.com/spoorendonk/mcfcg.git && cd mcfcg
cmake -B build -DMCFCG_INSTALL_GIT_HOOKS=OFF
# or portable: add -DMCFCG_NATIVE_ARCH=OFF
# other LP backends: add -DMCFCG_USE_COPT=ON, -DMCFCG_USE_MOSEK=ON or -DMCFCG_USE_CUOPT=ON
cmake --build build -j

# Solve a CommaLab file; the default formulation is path, tree is faster
# on many commodities
./build/mcfcg_cli data/commalab/grid/grid1 --formulation tree

# Solve a TNTP network; its trips file and demand divisor are found by name
./build/mcfcg_cli data/transportation/Winnipeg_net.tntp.gz --formulation tree

# Pick the LP backend (copt, cuopt and mosek when built in)
./build/mcfcg_cli data/commalab/grid/grid1 --formulation tree --solver copt

# Instance sizes without a solve; the compact LP as MPS
./build/mcfcg_cli data/commalab/grid/grid1 --stats-only
./build/mcfcg_cli data/commalab/grid/grid1 --write-mps grid1.mps.gz

# Every option and default, the output columns, the exit status (also the Options page)
./build/mcfcg_cli --help

# Drop the commodities whose sink is unreachable; name the output, as the
# default for x.txt.gz is x.txt_cleaned.txt
./build/mcfcg_clean data/commalab/grid/grid1 --output grid1-clean.txt
```

- **Output.** A CSV header and one row on stdout (`instance,formulation,iterations,columns,objective,lower_bound,optimal,time,…`), the log on stderr; with `optimal` 0, `objective` is the best feasible value, else the lower bound, else `-inf`.
- **Exit status.** 0 after a run, certified or not, also when an LP fails; 1 on bad arguments, an invalid instance, a failed `--write-mps` or a backend that cannot start, with no row.

## C++

Link the target `mcfcg`: the [C++ reference](cpp.md#using-it-from-cmake) has the CMake file and an example.

Reference: [options](options.md) (input formats included), [C++](cpp.md); all the docs as text: <https://spoorendonk.dk/mcfcg/llms.txt>, <https://spoorendonk.dk/mcfcg/llms-full.txt>.

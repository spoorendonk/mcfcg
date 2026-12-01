# Method

Column generation on a Dantzig-Wolfe decomposition of the minimum-cost
multicommodity flow problem. The path decomposition is the classical one
([Ford and Fulkerson, 1958](https://doi.org/10.1287/mnsc.5.1.97)); the tree
decomposition, one column per source, is
[the paper's](https://arxiv.org/abs/2509.24656). The tree model is on the
[front page](index.md#problem).

| Feature | Option | Default | Values |
|---|---|---|---|
| [Formulation](#formulations) | `--formulation` | `path` | `path`, `tree` |
| [Strategy](#strategy) | `--strategy` | `pricer-light` | `pricer-light`, `pricer-heavy` |
| [Pricing threads](#pricing) | `--threads` | `0` (all) | N |
| [Pricing batch](#pricing) | `--batch-size` | `0` (all sources) | N |
| [Entry tolerance](#pricing) | `--neg-rc-tol` | `-1e-3` | X < 0 |
| [Bounded pricing](#bounded-pricing) | `--bounded-pricing` | off | flag |
| [Column purging](#purging) | `--col-age-limit` | `5` | N, `0` off |
| [Row purging](#purging) | `--row-inactivity` | `5` | N, `0` off |
| [Stopping](#bounds-and-stopping) | `--max-iters`, `--time-limit` | `10000`, `0` (none) | N, seconds |
| [LP backend](#lp-backend) | `--solver` | `highs` | `highs`, `copt`, `cuopt`, `mosek` |
| [COPT execution](#lp-backend) | `--copt-gpu-mode` | `2` | `0` CPU, `1`, `2` GPU |

The same settings are the fields of `mcfcg::CGParams` in C++, with the same
defaults; the formulation is the choice of `solve_path_cg` or `solve_tree_cg`.

Notation: $G=(V,A)$, arc cost $c_a$, capacity $u_a$ ($+\infty$ for an
uncapacitated arc); commodity $k \in K$ sends $d_k$ from $o_k$ to $t_k$;
$K_s = \{k : o_k = s\}$; $\pi$ the duals of the demand or convexity rows,
$\mu_a \le 0$ those of the capacity rows; $\tau = $ `--neg-rc-tol`.

## Formulations

**Arc flow.** $x^k_a \ge 0$ per commodity and arc:

$$
\min \sum_{k,a} c_a x^k_a \quad\text{s.t.}\quad
\sum_{a\in\delta^+(v)} x^k_a - \sum_{a\in\delta^-(v)} x^k_a = d_k[v{=}o_k] - d_k[v{=}t_k]\ \ \forall k, v,
\qquad \sum_k x^k_a \le u_a\ \ \forall a .
$$

**Path.** $\lambda^k_p \ge 0$ per commodity and $o_k$–$t_k$ path, cost
$c_p = \sum_{a\in p} c_a$:

$$
\min \sum_{k,p} c_p \lambda^k_p \quad\text{s.t.}\quad
\sum_{p} \lambda^k_p \ge d_k\ \ \forall k\ [\pi_k \ge 0],
\qquad \sum_{k,p} [a\in p]\, \lambda^k_p \le u_a\ \ \forall a\ [\mu_a],
\qquad \bar c^k_p = \sum_{a\in p}(c_a-\mu_a) - \pi_k .
$$

**Tree.** $\xi_t \ge 0$ per source $s$ and tree $t \in T_s$ reaching every sink
of $K_s$, arc flow $f^t_a = \sum_{k\in K_s} d_k [a \in \text{the } s\text{–}t_k \text{ path of } t]$:

$$
\min \sum_{s,t} c_t \xi_t \quad\text{s.t.}\quad
\sum_{t\in T_s} \xi_t = 1\ \ \forall s\ [\pi_s],
\qquad \sum_{s,t} f^t_a \xi_t \le u_a\ \ \forall a\ [\mu_a],
\qquad \bar c_t = \sum_a f^t_a (c_a-\mu_a) - \pi_s .
$$

Path has a row per commodity, tree a row per source: on instances with many
commodities per source the tree master is far smaller, and the faster one.

## Column generation loop

```text
seed the master: one column per row, from a shortest-path sweep
UB ← +∞, LB ← −∞
for it = 1 .. max-iters, while the time limit is not reached:
    solve the master LP; read π, μ
    add a capacity row for every arc whose LP flow exceeds u_a by > 1e-6
    if no slack is basic and no row was added: UB ← min(UB, LP objective)
    C ← price(π, μ)                         (pricer-heavy: skip if rows were added)
    if every source was priced: LB ← max(LB, L(μ))
    if UB − LB < 1e-4 · max(1, |UB|): return optimal UB
    if C = ∅ and UB was updated this iteration: return optimal UB
    grow the cost of basic slacks; purge idle columns and rows; add C
return UB if finite, else LB                 (not certified)
```

## Restricted master

The master starts with its demand (path) or convexity (tree) rows only.
Slacks keep it feasible, one per structural row or one per capacity row as it
is added, whichever side has fewer rows. A slack starts at the largest arc cost
and its cost grows every iteration it stays basic, up to a ceiling of
$\mathrm{clamp}(10\,\bar U,\ 10^6,\ U_{\text{backend}})$, where $\bar U$ bounds
the cost of a real column and $U_{\text{backend}}$ is $10^7$ for HiGHS and cuOpt
and $10^9$ for MOSEK and COPT. While a slack is basic the LP objective is a
penalty, not an upper bound.

## Pricing

One A* search per source on the reduced costs
$w_a = \max(0,\ c_a - \mu_a)$, scaled by $10^9$ to integers, sources in
parallel. The true reduced cost is recomputed in floating point on the path
found.

```text
price(π, μ):
    for each source s, in batches, from where the last call stopped:
        if s produced no column last time and this is not a final sweep: skip s
        search from s until every sink of K_s is settled
        path: emit the path to t_k of every k with c̄ < τ
        tree: emit the tree of these paths if its c̄ < τ
    if nothing was emitted: sweep again over every source
```

`--batch-size` sets the sources per batch; with `0` one batch holds them all,
except under `pricer-heavy`, which prices max(threads, sources / 4) per batch
and resumes from there next iteration.

## Bounded pricing

The search from $s$ stops once its frontier $f$ proves that no unsettled sink
can give a column with $\bar c < \tau$:

$$
\text{path: } f > \max_{k\ \text{unsettled}} (\pi_k + \tau),
\qquad
\text{tree: } f > \frac{\pi_s + \tau - \sum_{k\ \text{settled}} d_k\, \mathrm{dist}(t_k)}{\sum_{k\ \text{unsettled}} d_k} .
$$

The columns are the same, bit for bit; only the search is shorter. It pays where
pricing dominates the run and the LP does not. On intermodal under COPT,
pricing is 80–85% of the run and the bound saves 4–6% of the wall clock, under
MOSEK 2%. On grid, planar and transportation pricing is 1–4% of the run, and on
HiGHS the LP's share lets the changed iteration count decide the sign. It is
off by default; the benchmark turns it on for intermodal.

## Bounds and stopping

$$
L(\mu) = \sum_a u_a \mu_a + \sum_k d_k\, \mathrm{sp}_k(c-\mu) - \varepsilon
$$

is the Lagrangian relaxation of the capacity rows, valid for any $\mu \le 0$:
$\mathrm{sp}_k$ is the shortest-path cost the pricer found, and $\varepsilon$
covers the integer rounding. It needs
no feasible master, so it rises from the first iteration. $UB$ is the best LP
objective with no basic slack and no new capacity row. The run is certified
optimal when the gap closes or no column prices out; `--max-iters` and
`--time-limit` (checked once per iteration) stop it uncertified.

## Purging

A column out of the basis for more than `--col-age-limit` iterations (under a
barrier: without flow and with a reduced cost above 0), and a capacity row not
binding for more than `--row-inactivity` iterations, leave the master; a purged
row returns when it is violated again.

## Strategy

| | `pricer-light` | `pricer-heavy` |
|---|---|---|
| Columns per iteration | up to 50 000 | up to one per row |
| Column purging | `--col-age-limit` | never |
| Pricing after new capacity rows | same iteration | next iteration |
| Sources priced after new capacity rows | all | those whose last paths cross one |
| Batch | all sources | partial, resumed next iteration |

`pricer-light` suits a cheap pricer, `pricer-heavy` an expensive one, such as
the intermodal instances.

## LP backend

Every backend runs a barrier with presolve off, crossover off and tolerance
$10^{-4}$, and prints its configuration on stderr:

```text
[lp-config] backend=mosek version=11.0.30 method=barrier exec=CPU presolve=off crossover=off tol=0.0001 threads=auto(32)
```

When pricing finds nothing but the master is not certified, the loop solves
that LP once more with crossover (HiGHS, COPT, MOSEK), whose vertex duals
price where the interior ones did not; cuOpt has no crossover. HiGHS runs HiPO;
an LP that HiPO ends in an error is solved again with simplex and logged as
`[lp-fallback]`. The environment variable `MCFCG_HIGHS_SOLVER`
(`simplex`, `ipm`, `hipo`, `pdlp`) picks another HiGHS method.

## Iteration log

With the CLI, one row per iteration on stderr:

| Column | Meaning |
|---|---|
| `It` | iteration |
| `UB`, `LB` | upper and Lagrangian lower bound so far |
| `LP_obj` | the LP objective, a penalty while `#slk` > 0 |
| `#col`, `#row`, `#slk` | columns, rows and basic slacks in the LP |
| `+col`, `-col`, `+cut`, `-cut` | columns and capacity rows added and purged |
| `t_LP`, `t_PR`, `t_SP`, `t_Tot`, `t_acc` | seconds: LP, pricing, separation, iteration, total so far |

A `CG optimal` or `CG stopped` line ends the log with the totals, and a
`[bounded-pricing]` line counts the searches the bound cut short.

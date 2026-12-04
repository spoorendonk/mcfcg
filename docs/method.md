# Method

Column generation on a Dantzig-Wolfe decomposition of the minimum-cost
multicommodity flow problem. The path decomposition is the classical one
([Ford and Fulkerson, 1958](https://doi.org/10.1287/mnsc.5.1.97)); the tree
decomposition, one column per source, is
[the paper's](https://arxiv.org/abs/2509.24656). The tree model is on the
[front page](index.md#problem). The algorithms show each method's core and
leave out guards, tolerances, caps and bookkeeping, which are in the source.

| Feature | Default | Values |
|---|---|---|
| [Formulation](#formulations) `--formulation` | `path` | `path`, `tree` |
| [Strategy](#strategy) `--strategy` | `pricer-light` | `pricer-light`, `pricer-heavy` |
| [Pricing threads](#pricing) `--threads` | `0` (all) | N |
| [Pricing batch](#pricing) `--batch-size` | `0` (all sources) | N |
| [Entry tolerance](#pricing) `--neg-rc-tol` | `-1e-3` | X < 0 |
| [Bounded pricing](#bounded-pricing) `--bounded-pricing` | off | flag |
| [Column purging](#purging) `--col-age-limit` | `5` | N, `0` off |
| [Row purging](#purging) `--row-inactivity` | `5` | N |
| [Stopping](#bounds-and-stopping) `--max-iters`, `--time-limit` | `10000`, `0` (none) | N, seconds |
| [LP backend](#lp-backend) `--solver` | `highs` | `highs`, `copt`, `cuopt`, `mosek` |
| [COPT execution](#lp-backend) `--copt-gpu-mode` | `2` | `0` CPU, `1`, `2` GPU |

In C++ the CG settings are fields of `mcfcg::CGParams`, with these defaults;
the formulation is `solve_path_cg` or `solve_tree_cg`, the backend
`CGParams::solver_factory` (HiGHS when empty).

Notation: $G=(V,A)$, arc cost $c_a$, capacity $u_a$ ($+\infty$ for an
uncapacitated arc); commodity $k \in K$ sends $d_k$ from $o_k$ to $t_k$;
$K_s = \{k : o_k = s\}$; $\pi$ the duals of the demand or convexity rows,
$\mu_a \le 0$ those of the capacity rows; $\tau = $ `--neg-rc-tol`;
$\delta = 10^{-4}$, the relative gap tolerance.

## Formulations

**Arc flow.**

$$
\begin{aligned}
\min\quad & \sum_{k \in K} \sum_{a \in A} c_a x^k_a \\
\text{s.t.}\quad & \sum_{a\in\delta^+(v)} x^k_a - \sum_{a\in\delta^-(v)} x^k_a = d_k[v{=}o_k] - d_k[v{=}t_k] && \forall k \in K,\ v \in V \\
& \sum_{k \in K} x^k_a \le u_a && \forall a \in A \\
& x^k_a \ge 0 && \forall k \in K,\ a \in A
\end{aligned}
$$

$x^k_a$ is the flow of commodity $k$ on arc $a$. The first rows conserve each
commodity's flow, the second cap each arc's total.

**Path.**

$$
\begin{aligned}
\min\quad & \sum_{k \in K} \sum_{p \in P_k} c_p \lambda^k_p \\
\text{s.t.}\quad & \sum_{p \in P_k} \lambda^k_p \ge d_k && \forall k \in K \quad [\pi_k \ge 0] \\
& \sum_{k \in K} \sum_{p \in P_k} [a \in p]\, \lambda^k_p \le u_a && \forall a \in A \quad [\mu_a] \\
& \lambda^k_p \ge 0 && \forall k \in K,\ p \in P_k
\end{aligned}
$$

$P_k$ is the set of $o_k$–$t_k$ paths, $\lambda^k_p$ the flow of commodity $k$
on path $p$, and $c_p = \sum_{a\in p} c_a$ its cost. The demand rows carry the
duals $\pi_k$, the capacity rows $\mu_a$, and a path's reduced cost is

$$
\bar c^k_p = \sum_{a\in p}(c_a-\mu_a) - \pi_k .
$$

**Tree.**

$$
\begin{aligned}
\min\quad & \sum_{s \in S} \sum_{t \in T_s} c_t \xi_t \\
\text{s.t.}\quad & \sum_{t \in T_s} \xi_t = 1 && \forall s \in S \quad [\pi_s] \\
& \sum_{s \in S} \sum_{t \in T_s} f^t_a \xi_t \le u_a && \forall a \in A \quad [\mu_a] \\
& \xi_t \ge 0 && \forall s \in S,\ t \in T_s
\end{aligned}
$$

$S$ is the set of sources, $T_s$ the set of trees rooted at $s$ that reach
every sink of $K_s$, and $\xi_t$ the weight of tree $t$. The tree sends each
$d_k$ along its $s$–$t_k$ path, so its arc flow is
$f^t_a = \sum_{k\in K_s} d_k [a \in \text{the } s\text{–}t_k \text{ path of } t]$
and its cost $c_t = \sum_a c_a f^t_a$. The convexity rows carry the duals
$\pi_s$, the capacity rows $\mu_a$, and a tree's reduced cost is

$$
\bar c_t = \sum_a f^t_a (c_a-\mu_a) - \pi_s .
$$

Path has a row per commodity, tree a row per source: with many commodities per
source the tree master is far smaller, and faster.

## Column generation loop

```{pcode}
\begin{algorithm}
\caption{Column generation}
\begin{algorithmic}
\State seed the master with one column per row, from a shortest-path sweep
\State $UB \gets +\infty$; $LB \gets -\infty$
\For{$it = 1, \dots,$ max-iters, until the time limit}
  \State solve the master LP; read $\pi, \mu$
  \State add a capacity row for every arc whose LP flow exceeds $u_a$
  \If{no slack is basic and no row was added}
    \State $UB \gets \min(UB, \text{LP objective})$
  \EndIf
  \If{pricer-heavy and rows were added}
    \State go to the next iteration
  \EndIf
  \State $C \gets$ \Call{Price}{$\pi, \mu$}
  \If{every source was priced}
    \State $LB \gets \max(LB, L(\mu))$
  \EndIf
  \If{the gap $UB - LB$ is below $\delta \max(1, |UB|)$, or $C = \emptyset$, no slack is basic and no row was added}
    \Return $UB$, optimal
  \EndIf
  \State grow the cost of basic slacks; purge idle columns and rows; add $C$
\EndFor
\Return $UB$ if finite, else $LB$, not certified
\end{algorithmic}
\end{algorithm}
```

A capacity row joins when the flow exceeds $u_a$ by more than $10^{-4}$.

## Restricted master

- Starts with the demand (path) or convexity (tree) rows only.
- Slacks keep it feasible: one per structural row, or one per capacity row as it
  joins, whichever side has fewer rows.
- A slack starts at the largest arc cost; its cost grows each iteration it stays
  basic, up to $\mathrm{clamp}(10\,\bar U,\ 10^6,\ U_{\text{backend}})$, with
  $\bar U$ a bound on a real column's cost and $U_{\text{backend}} = 10^7$ (HiGHS,
  cuOpt) or $10^9$ (MOSEK, COPT).
- While a slack is basic, the LP objective is a penalty, not an upper bound.

## Pricing

- One A* search per source on $w_a = \max(0,\ c_a - \mu_a)$, scaled by $10^9$ to
  integers; sources in parallel.
- The true reduced cost is recomputed in floating point on each path found.

```{pcode}
\begin{algorithm}
\caption{Pricing}
\begin{algorithmic}
\Function{Price}{$\pi, \mu$}
  \State $C \gets$ \Call{Sweep}{$\pi, \mu$, false}
  \If{$C = \emptyset$}
    \State $C \gets$ \Call{Sweep}{$\pi, \mu$, true}
  \EndIf
  \Return $C$
\EndFunction
\Function{Sweep}{$\pi, \mu, final$}
  \For{each source $s$, in batches, from where the last sweep stopped (final: from the first)}
    \If{not $final$ and $s$ is filtered out}
      \State skip $s$
    \EndIf
    \State search from $s$ until every sink of $K_s$ is settled
    \State path: emit the path to $t_k$ of every $k \in K_s$ with $\bar c < \tau$
    \State tree: emit the tree of these paths if its $\bar c < \tau$
  \EndFor
  \Return the columns emitted
\EndFunction
\end{algorithmic}
\end{algorithm}
```

A sweep stops at the column cap ([strategy](#strategy)).

The filter is `pricer-heavy`'s: after new capacity rows, only the sources whose
last paths cross one.

`--batch-size 0` prices all sources in one batch; with more sources than
threads, `pricer-heavy` uses max(threads, sources / 4) and resumes there next
iteration.

## Bounded pricing

The search from $s$ stops once its frontier $f$ proves that no unsettled sink
can give a column with $\bar c < \tau$:

$$
\text{path: } f > \max_{k\ \text{unsettled}} (\pi_k + \tau),
\qquad
\text{tree: } f > \frac{\pi_s + \tau - \sum_{k\ \text{settled}} d_k\, \mathrm{dist}(t_k)}{\sum_{k\ \text{unsettled}} d_k} .
$$

It replaces Sweep's search from $s$ and its two emit lines:

```{pcode}
\begin{algorithm}
\caption{Bounded search}
\begin{algorithmic}
\Function{BoundedSearch}{$s, \pi, \mu$}
  \State $\beta \gets$ the right-hand side above, every sink of $K_s$ unsettled
  \While{a sink of $K_s$ is unsettled and the frontier is not empty}
    \State $f \gets$ the least key on the frontier
    \If{$f > \beta$}
      \State stop: the bound fired
    \EndIf
    \State settle the vertex with key $f$
    \If{it is a sink of $K_s$}
      \State $\beta \gets$ the right-hand side over the sinks still unsettled
    \EndIf
  \EndWhile
  \If{the bound fired}
    \State $L(\mu)$ counts $d_k f$ for each unsettled $k$, in place of $d_k\, \mathrm{sp}_k(c - \mu)$
    \State tree: emit no column for $s$
  \Else
    \State tree: emit the tree of the paths if its $\bar c < \tau$
  \EndIf
  \State path: emit the path to $t_k$ of every settled $k$ with $\bar c < \tau$
\EndFunction
\end{algorithmic}
\end{algorithm}
```

- Exact: the same columns, bit for bit; only the search is shorter.
- Pays where pricing dominates and the LP does not: on intermodal, pricing is <!-- bp-share:start -->78–85<!-- bp-share:end -->%
  of the summed run time under COPT and MOSEK, and the bound saves <!-- bp-saving-copt:start -->4–6<!-- bp-saving-copt:end -->%
  of it under COPT and <!-- bp-saving-mosek:start -->2<!-- bp-saving-mosek:end -->% under MOSEK.
- Not elsewhere: on grid, planar and transportation, pricing is at most <!-- bp-share-elsewhere:start -->6.2<!-- bp-share-elsewhere:end -->%
  of a family's summed run time on any backend and formulation in the benchmark (single runs go
  higher), and on HiGHS the changed iteration count decides the sign.
- Off by default; the benchmark turns it on for intermodal.

## Bounds and stopping

$$
L(\mu) = \sum_a u_a \mu_a + \sum_k d_k\, \mathrm{sp}_k(c-\mu) - \varepsilon
$$

- $L(\mu)$, the Lagrangian relaxation of the capacity rows, is valid for any
  $\mu \le 0$, so it rises from the first iteration: $\mathrm{sp}_k$ is the
  shortest-path cost the pricer found, $\varepsilon$ covers integer rounding.
- $UB$ is the best LP objective with no basic slack and no new capacity row.
- Certified optimal when the gap closes or no column prices out;
  `--max-iters` and `--time-limit` (checked once per iteration) stop uncertified.

## Purging

- A column leaves after more than `--col-age-limit` iterations out of the basis
  (under a barrier: without flow and with a reduced cost above 0).
- A capacity row leaves after more than `--row-inactivity` iterations not
  binding, and returns when violated again.

## Strategy

| | `pricer-light` | `pricer-heavy` |
|---|---|---|
| Columns per iteration | up to 50 000 | up to one per row |
| Column purging | `--col-age-limit` | never |
| Pricing after new capacity rows | same iteration | next iteration |
| Sources priced after new capacity rows | all | those whose last paths cross one |
| Batch | all sources | partial, resumed next iteration |

`pricer-heavy` is for an expensive pricer, such as intermodal's.

## LP backend

Every backend: barrier, presolve off, crossover off, tolerance $10^{-4}$, and
its configuration on stderr:

```text
[lp-config] backend=mosek version=11.0.30 method=barrier exec=CPU presolve=off crossover=off tol=0.0001 threads=auto(32)
```

- **Certify solve.** When pricing finds nothing but the master is not
  certified, that LP is solved once more with crossover (HiGHS, COPT, MOSEK);
  the vertex duals price where interior ones did not. cuOpt has no crossover.
- **HiGHS** runs HiPO; an LP it ends in an error is redone with simplex and
  logged as `[lp-fallback]`. `MCFCG_HIGHS_SOLVER` (`simplex`, `ipx`, `hipo`,
  `pdlp`) picks another method.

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

Then a `CG optimal` or `CG stopped` line with the totals, and a
`[bounded-pricing]` line counting the searches the bound cut short.

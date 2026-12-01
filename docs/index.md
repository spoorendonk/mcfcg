# mcfcg

```{include} ../README.md
:relative-docs: docs/
:relative-images:
:start-after: <!-- docs:start -->
:end-before: <!-- figure:start -->
```

% Drawn by figures/make_planar.py from data/commalab/planar/planar150 and the
% two planar150 tables beside it; one copy per colour mode.

```{figure} figures/planar-light.svg
:figclass: only-light
:align: center
:alt: A planar network of 150 nodes and 425 edges. Thick edges in full colour, the saturated ones, form chains through the middle of the network; paler edges carry some flow, and the thin grey ones carry none.

The CommaLab instance `planar150` (150 nodes, 850 arcs, 2239 commodities) with
an optimal multicommodity flow. An edge's width is the flow in its busier
direction; the edges saturated in a direction are in full colour, and those
without flow in grey. The instance has no coordinates: the positions are
recovered from its arc costs, which are the arcs' squared lengths.
```

```{figure} figures/planar-dark.svg
:figclass: only-dark
:align: center
:alt: A planar network of 150 nodes and 425 edges. Thick edges in full colour, the saturated ones, form chains through the middle of the network; paler edges carry some flow, and the thin grey ones carry none.

The CommaLab instance `planar150` (150 nodes, 850 arcs, 2239 commodities) with
an optimal multicommodity flow. An edge's width is the flow in its busier
direction; the edges saturated in a direction are in full colour, and those
without flow in grey. The instance has no coordinates: the positions are
recovered from its arc costs, which are the arcs' squared lengths.
```

```{include} ../README.md
:relative-docs: docs/
:relative-images:
:start-after: <!-- figure:end -->
```

```{toctree}
:hidden:

quickref
options
cpp
results
method
```

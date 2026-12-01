"""Draw the docs site's instance figure, logo and favicon from committed data.

Run it from the repository root, with the `figures` group:

    uv run --only-group figures python docs/figures/make_planar.py

It draws the CommaLab instance planar150 and an optimal flow on it, and runs
no solver, so every run draws the same files. It reads, next to itself:

- `planar150-nodes.csv`: integer node coordinates. The instance file holds
  none, but its costs are the squared lengths of its arcs, and these
  coordinates, recovered from the costs and placed by a rotation, reflection
  and translation of the plane, give every arc's cost exactly.
- `planar150-flows.csv`: the total flow on each arc that has any, over all
  commodities, in an optimal solution. It is HiGHS's solution of the compact
  LP that `mcfcg_cli data/commalab/planar/planar150 --write-mps` writes; with
  degenerate optima another solver may return another one.

check() tests both against the instance before anything is drawn: the costs,
no two edges crossing or overlapping, the flow's conservation and its arcs'
bounds, and its cost against data/commalab/planar/optimal.csv.

It writes, next to itself, `planar-light.svg` and `planar-dark.svg` (the
landing page's figure, one per Furo colour mode: the instance's edges, as wide
as their larger direction's flow (those without any thin and grey), the
saturated ones in full colour),
`logo-light.svg` and `logo-dark.svg` (the sidebar logo: LOGO_NODE of the
figure with its neighbours), `favicon.svg` (the same), and `planar-card.png`
(the light figure's marks on a white card, the image a link to the site shows
on LinkedIn and elsewhere, which do not render SVG). The docs build uses the
committed files and never runs this script; the captions in docs/index.md
describe them.
"""

import csv
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageColor, ImageDraw

HERE = Path(__file__).resolve().parent
PLANAR = HERE.parent.parent / "data" / "commalab" / "planar"
INSTANCE = "planar150"
# A node of the figure with evenly spread neighbours, two of them reached by
# saturated edges.
LOGO_NODE = 42

FIGURE_SIZE = (640.0, 490.0)
FIGURE_MARGIN = 10.0
# The link-preview card: LinkedIn's 1.91:1 image, drawn SUPERSAMPLE times
# larger and scaled down, so that its edges are smooth.
CARD_SIZE = (1200, 627)
CARD_MARGIN = 36.0
CARD_BACKGROUND = "#ffffff"
SUPERSAMPLE = 4

# The figure's marks, on its FIGURE_SIZE canvas; the card scales them.
MIN_WIDTH = 0.8
MAX_WIDTH = 6.0
IDLE_WIDTH = 0.6
PARTIAL_OPACITY = 0.4
NODE_RADIUS = 1.9

Edge = tuple[int, int]
Point = tuple[float, float]


@dataclass(frozen=True)
class Palette:
    """Colours of one Furo mode; `accent` is conf.py's color-brand-primary."""

    accent: str
    faded: str
    ink: str


LIGHT = Palette(accent="#4338ca", faded="#9ca3af", ink="#374151")
DARK = Palette(accent="#818cf8", faded="#6b7280", ink="#d1d5db")
# A browser tab may be light or dark: an indigo between the two modes'.
FAVICON_ACCENT = "#6366f1"


@dataclass(frozen=True)
class Arc:
    cost: int
    capacity: float


@dataclass(frozen=True)
class Instance:
    nodes: dict[int, tuple[int, int]]
    arcs: dict[Edge, Arc]
    commodities: list[tuple[int, int, float]]
    flows: dict[Edge, float]

    def edges(self) -> list[Edge]:
        """The undirected edges, as (smaller, larger) node pairs."""
        return sorted({(min(a, b), max(a, b)) for a, b in self.arcs})

    def flow(self, edge: Edge) -> float:
        """The larger of the two directions' flows."""
        a, b = edge
        return max(self.flows.get((a, b), 0.0), self.flows.get((b, a), 0.0))

    def saturated(self, edge: Edge) -> bool:
        a, b = edge
        return any(
            e in self.arcs and self.flows.get(e, 0.0) >= self.arcs[e].capacity - 1e-6
            for e in ((a, b), (b, a))
        )


def read() -> Instance:
    token = iter((PLANAR / INSTANCE).read_text().split())
    n, m, k = (int(next(token)) for _ in range(3))
    arcs = {}
    for _ in range(m):
        a, b = int(next(token)), int(next(token))
        arcs[a, b] = Arc(int(next(token)), float(next(token)))
    commodities = []
    for _ in range(k):
        a, b = int(next(token)), int(next(token))
        commodities.append((a, b, float(next(token))))
    with (HERE / f"{INSTANCE}-nodes.csv").open() as f:
        nodes = {int(r["node"]): (int(r["x"]), int(r["y"])) for r in csv.DictReader(f)}
    with (HERE / f"{INSTANCE}-flows.csv").open() as f:
        flows = {(int(r["tail"]), int(r["head"])): float(r["flow"]) for r in csv.DictReader(f)}
    if sorted(nodes) != list(range(1, n + 1)) or len(arcs) != m:
        raise SystemExit(f"{INSTANCE}: the nodes or arcs do not match the instance")
    return Instance(nodes, arcs, commodities, flows)


def turn(p: Point, q: Point, r: Point) -> int:
    """The sign of the turn p -> q -> r: 1 left, -1 right, 0 straight."""
    area = (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    return (area > 0) - (area < 0)


def between(p: Point, q: Point, r: Point) -> bool:
    """Whether r, on the line through p and q, lies on the segment p-q."""
    return all(min(a, b) <= c <= max(a, b) for a, b, c in zip(p, q, r))


def check(inst: Instance) -> float:
    """Exit unless the committed data fits the instance; the flow's cost."""
    pos = inst.nodes
    for (a, b), arc in inst.arcs.items():
        if (pos[a][0] - pos[b][0]) ** 2 + (pos[a][1] - pos[b][1]) ** 2 != arc.cost:
            raise SystemExit(f"arc {a}-{b}: its length squared is not its cost")
    if len(set(pos.values())) < len(pos):
        raise SystemExit("two nodes share their coordinates")
    edges = inst.edges()
    # No node on another edge: with it, edges that overlap or touch are out, and
    # the turns below tell crossings from edges that only share an end.
    for a, b in edges:
        p, q = pos[a], pos[b]
        for v, r in pos.items():
            if v not in (a, b) and turn(p, q, r) == 0 and between(p, q, r):
                raise SystemExit(f"node {v} lies on edge {a}-{b}")
    for i, (a, b) in enumerate(edges):
        for c, d in edges[:i]:
            if len({a, b, c, d}) < 4:
                continue
            p, q, r, s = pos[a], pos[b], pos[c], pos[d]
            if turn(p, q, r) != turn(p, q, s) and turn(r, s, p) != turn(r, s, q):
                raise SystemExit(f"edges {a}-{b} and {c}-{d} cross")
    # Net demand at each node: the flow must carry every commodity's supply.
    # Multicommodity feasibility implies it, not the reverse; with the
    # capacities and the optimal cost it is what arc totals can show.
    balance = dict.fromkeys(pos, 0.0)
    for a, b, demand in inst.commodities:
        balance[a] += demand
        balance[b] -= demand
    # Written as `not`, so that a NaN fails each test too.
    for (a, b), flow in inst.flows.items():
        if (a, b) not in inst.arcs:
            raise SystemExit(f"a flow on {a}-{b}, which is no arc")
        if not 0 <= flow <= inst.arcs[a, b].capacity + 1e-6:
            raise SystemExit(f"arc {a}-{b}: flow {flow} outside its bounds")
        balance[a] -= flow
        balance[b] += flow
    if not all(abs(v) <= 1e-6 for v in balance.values()):
        raise SystemExit("the flow is not conserved")
    cost = sum(inst.arcs[e].cost * flow for e, flow in inst.flows.items())
    with (PLANAR / "optimal.csv").open() as f:
        (optimum,) = (
            float(r["optimal"]) for r in csv.DictReader(f) if r["instance"] == INSTANCE
        )
    if not abs(cost - optimum) <= 1e-6 * optimum:
        raise SystemExit(f"the flow's cost {cost} is not the optimum {optimum}")
    return cost


@dataclass(frozen=True)
class Frame:
    """Maps node coordinates onto a canvas, centred, y up as in the plane."""

    scale: float
    left: float
    bottom: float
    low: Point

    def __call__(self, p: Point) -> Point:
        return (
            self.left + (p[0] - self.low[0]) * self.scale,
            self.bottom - (p[1] - self.low[1]) * self.scale,
        )


def fit(points: Iterable[Point], size: tuple[float, float], margin: float) -> Frame:
    xs, ys = zip(*points)
    width, height = max(xs) - min(xs), max(ys) - min(ys)
    scale = min((size[0] - 2 * margin) / width, (size[1] - 2 * margin) / height)
    left = (size[0] - width * scale) / 2
    bottom = (size[1] + height * scale) / 2
    return Frame(scale, left, bottom, (min(xs), min(ys)))


@dataclass(frozen=True)
class Mark:
    """One edge as drawn: its ends, and width before scaling, colour, opacity."""

    edge: Edge
    width: float
    color: str
    opacity: float


def marks(inst: Instance, pal: Palette) -> list[Mark]:
    """The edges in draw order: idle, then partial, then saturated."""
    peak = max(inst.flow(e) for e in inst.edges())
    out = []
    for e in inst.edges():
        flow = inst.flow(e)
        width = MIN_WIDTH + (MAX_WIDTH - MIN_WIDTH) * flow / peak
        if inst.saturated(e):
            out.append(Mark(e, width, pal.accent, 1.0))
        elif flow > 0:
            out.append(Mark(e, width, pal.accent, PARTIAL_OPACITY))
        else:
            out.append(Mark(e, IDLE_WIDTH, pal.faded, 1.0))
    return sorted(out, key=lambda m: (m.color == pal.accent, m.opacity, m.width))


def svg(size: tuple[float, float], title: str, body: list[str]) -> str:
    """A standalone SVG document with a transparent background."""
    w, h = f"{size[0]:.0f}", f"{size[1]:.0f}"
    return "\n".join(
        [
            (
                f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
                f'viewBox="0 0 {w} {h}" role="img">'
            ),
            f"<title>{title}</title>",
            *body,
            "</svg>",
            "",
        ]
    )


def line(p: Point, q: Point, color: str, width: float, opacity: float = 1.0) -> str:
    alpha = "" if opacity == 1.0 else f' stroke-opacity="{opacity}"'
    return (
        f'<path d="M{p[0]:.1f},{p[1]:.1f} L{q[0]:.1f},{q[1]:.1f}" stroke="{color}" '
        f'stroke-width="{width:.2f}"{alpha} stroke-linecap="round"/>'
    )


def dot(p: Point, radius: float, color: str) -> str:
    return f'<circle cx="{p[0]:.1f}" cy="{p[1]:.1f}" r="{radius:.1f}" fill="{color}"/>'


def draw_figure(inst: Instance, pal: Palette) -> str:
    frame = fit(inst.nodes.values(), FIGURE_SIZE, FIGURE_MARGIN)
    pos = {v: frame(p) for v, p in inst.nodes.items()}
    body = [
        line(pos[m.edge[0]], pos[m.edge[1]], m.color, m.width, m.opacity)
        for m in marks(inst, pal)
    ]
    body += [dot(p, NODE_RADIUS, pal.ink) for p in pos.values()]
    return svg(FIGURE_SIZE, f"{INSTANCE} with an optimal multicommodity flow", body)


def draw_card(inst: Instance, pal: Palette) -> Image.Image:
    """The figure's marks as a CARD_SIZE PNG on CARD_BACKGROUND."""
    width, height = (side * SUPERSAMPLE for side in CARD_SIZE)
    frame = fit(inst.nodes.values(), (width, height), CARD_MARGIN * SUPERSAMPLE)
    unit = frame.scale / fit(inst.nodes.values(), FIGURE_SIZE, FIGURE_MARGIN).scale
    pos = {v: frame(p) for v, p in inst.nodes.items()}

    image = Image.new("RGB", (width, height), CARD_BACKGROUND)
    # RGBA drawing on an RGB image blends, as the SVG's opacities do.
    draw = ImageDraw.Draw(image, "RGBA")
    for m in marks(inst, pal):
        rgba = (*ImageColor.getrgb(m.color)[:3], round(255 * m.opacity))
        draw.line([pos[v] for v in m.edge], fill=rgba, width=round(m.width * unit))
    r = NODE_RADIUS * unit
    for x, y in pos.values():
        draw.ellipse((x - r, y - r, x + r, y + r), fill=pal.ink)
    return image.resize(CARD_SIZE, Image.Resampling.LANCZOS)


def draw_logo(inst: Instance, color: str, size: float, icon: bool) -> str:
    """LOGO_NODE and its neighbours, centred, with the edges between them.

    Spokes are heavy where saturated. An `icon` has no rim, and strokes heavy
    enough to read at 16 pixels.
    """
    edges = [e for e in inst.edges() if LOGO_NODE in e]
    around = {v for e in edges for v in e} - {LOGO_NODE}
    heavy = size * 5 / 32 if icon else size / 13
    light = size / 8 if icon else size / 26
    radius = size / 7 if icon else size / 13
    frame = fit([inst.nodes[v] for v in around | {LOGO_NODE}], (size, size), radius)
    pos = {v: frame(inst.nodes[v]) for v in around | {LOGO_NODE}}
    body = []
    if not icon:
        rim = [e for e in inst.edges() if set(e) <= around]
        body += [line(pos[a], pos[b], color, light / 2, PARTIAL_OPACITY) for a, b in rim]
    body += [
        line(pos[a], pos[b], color, heavy if inst.saturated((a, b)) else light) for a, b in edges
    ]
    body += [dot(pos[v], radius if v == LOGO_NODE else radius * 0.75, color) for v in sorted(pos)]
    return svg((size, size), "mcfcg", body)


def main() -> None:
    inst = read()
    cost = check(inst)
    for mode, pal in (("light", LIGHT), ("dark", DARK)):
        (HERE / f"planar-{mode}.svg").write_text(draw_figure(inst, pal))
        (HERE / f"logo-{mode}.svg").write_text(draw_logo(inst, pal.accent, 128.0, icon=False))
    (HERE / "favicon.svg").write_text(draw_logo(inst, FAVICON_ACCENT, 64.0, icon=True))
    draw_card(inst, LIGHT).save(HERE / "planar-card.png", optimize=True)
    edges = inst.edges()
    print(
        f"{INSTANCE}: cost {cost:.10g}, {len(edges)} edges, "
        f"{sum(inst.saturated(e) for e in edges)} saturated, "
        f"{sum(inst.flow(e) == 0 for e in edges)} unused"
    )


if __name__ == "__main__":
    main()

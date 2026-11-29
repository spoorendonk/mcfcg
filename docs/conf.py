"""Sphinx configuration for the mcfcg documentation site.

Build it from the repository root:

    uv run --only-group docs sphinx-build -W -b html docs build/docs/html

The ctest test docs_build runs the same build, `-W` included, with the Python
`uv sync` puts in .venv (the `docs` group is a default one).
"""

import html
import re
import struct
import subprocess
from pathlib import Path
from typing import Any

from sphinx.application import Sphinx

ROOT = Path(__file__).resolve().parent.parent


def _describe() -> str:
    """The version the site is built from, for the sidebar and llms.txt.

    A tag deploy names its tag (v1.0.0); a build from main names the tag it
    follows and its commit: main (after v1.0.0, abc1234). The docs workflow
    checks out the full history, without which git knows no tags. With no git,
    CITATION.cff's version.
    """
    try:
        described = subprocess.run(
            ["git", "describe", "--tags", "--match", "v[0-9]*", "--always"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        described = ""
    if after := re.fullmatch(r"(.+)-\d+-g([0-9a-f]+)", described):
        return f"main (after {after[1]}, {after[2]})"
    if re.fullmatch(r"[0-9a-f]+", described):  # no tag in the history
        return f"main ({described})"
    if described:
        return described
    citation = (ROOT / "CITATION.cff").read_text()
    number = re.search(r'^version: "?v?([0-9.]+)"?', citation, re.MULTILINE)
    return f"v{number[1]}" if number else "unknown version"


project = "mcfcg"
author = "Simon Spoorendonk"
copyright = "2026, Simon Spoorendonk"
release = _describe()
# The short form: the release's number, or that of the tag main follows.
_number = re.search(r"\d+\.\d+\.\d+", release)
version = _number[0] if _number else release

extensions = [
    "myst_parser",
    "sphinx_llms_txt",
    "sphinxext.opengraph",
]

html_theme = "furo"
# Furo shows it in the sidebar, under the logo.
html_title = f"mcfcg {release}"
html_baseurl = "https://spoorendonk.dk/mcfcg/"

# The site's identity: an accent colour, each repository of the group having
# its own (cptp teal, mip-concurrent orange), and a logo and favicon cut from
# the landing page's figure. figures/make_planar.py draws the figure and the
# logos in these colours, and the favicon in FAVICON_ACCENT, an indigo between
# them; change them there too.
ACCENT_LIGHT = "#4338ca"
ACCENT_DARK = "#818cf8"
html_theme_options = {
    "light_css_variables": {
        "color-brand-primary": ACCENT_LIGHT,
        "color-brand-content": ACCENT_LIGHT,
    },
    "dark_css_variables": {
        "color-brand-primary": ACCENT_DARK,
        "color-brand-content": ACCENT_DARK,
    },
    "light_logo": "logo-light.svg",
    "dark_logo": "logo-dark.svg",
}
# The logos and the link-preview card are named one by one, so that _static
# gets no copy of the script.
html_static_path = [
    "figures/logo-light.svg",
    "figures/logo-dark.svg",
    "figures/planar-card.png",
]
html_favicon = "figures/favicon.svg"

# The site in a sentence: the landing page's description in link previews and
# search results, and llms.txt's summary. The page's own first paragraph,
# which they would take otherwise, is the README's badge row.
SUMMARY = (
    "mcfcg is a column generation solver for the minimum-cost multicommodity "
    "flow problem, with path-based and tree-based Dantzig-Wolfe decompositions: "
    "a C++23 library and command-line solver on HiGHS, with optional COPT, "
    "MOSEK and cuOpt backends."
)

# Open Graph tags, so that a link to the site shows a card on LinkedIn and
# elsewhere. The image is a PNG, as they render no SVG; figures/make_planar.py
# draws it, and its size is read from its PNG header.
CARD = ROOT / "docs" / "figures" / "planar-card.png"
CARD_WIDTH, CARD_HEIGHT = struct.unpack(">II", CARD.read_bytes()[16:24])
ogp_site_url = html_baseurl
ogp_site_name = "mcfcg"
ogp_image = "_static/planar-card.png"
ogp_image_alt = (
    "A planar network of 150 nodes with an optimal multicommodity flow: thicker "
    "edges carry more, and the saturated ones are in full colour."
)
# The card is the committed PNG; no generated social cards (they need matplotlib).
ogp_social_cards = {"enable": False}
ogp_custom_meta_tags = (
    f'<meta property="og:image:width" content="{CARD_WIDTH}" />',
    f'<meta property="og:image:height" content="{CARD_HEIGHT}" />',
    '<meta name="twitter:card" content="summary_large_image" />',
)


def _describe_landing_page(
    app: Sphinx, pagename: str, templatename: str, context: dict[str, Any], doctree: Any
) -> None:
    """Give the root page SUMMARY as its description, and the site's URL.

    Runs before sphinxext-opengraph's handler, which reads the page's metadata
    for og: overrides and adds no description meta tag where one exists. The
    canonical link (`pageurl`) names the root too, as og:url does.
    """
    if pagename != app.config.root_doc:
        return
    context["pageurl"] = html_baseurl
    context["meta"] = {
        **(context.get("meta") or {}),
        "og:description": SUMMARY,
        "og:url": html_baseurl,
    }
    context["metatags"] += f'<meta name="description" content="{html.escape(SUMMARY)}" />\n'


def setup(app: Sphinx) -> None:
    app.connect("html-page-context", _describe_landing_page, priority=400)


myst_enable_extensions = ["dollarmath", "amsmath"]
myst_heading_anchors = 3

llms_txt_summary = f"{SUMMARY} This is the documentation of mcfcg {release}."
# llms-full.txt concatenates the page sources, where the MyST includes stay
# unexpanded: append what they render.
llms_txt_code_files = [
    f"+:../{f}"
    for f in [
        "README.md",
        "scripts/README.md",
        "results/README.md",
        "results/ablation/README.md",
        "results/ablation/families/README.md",
        "results/ablation/backends/README.md",
    ]
]
# For the same reason llms.txt links the rendered pages, not their sources.
llms_txt_uri_template = "{base_url}{docname}.html"

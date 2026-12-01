#!/usr/bin/env python3
"""Keep docs/options.md's help block equal to `mcfcg_cli --help`.

    python3 scripts/options_doc.py --binary build/mcfcg_cli           # rewrite
    python3 scripts/options_doc.py --binary build/mcfcg_cli --check   # compare

The block sits between the markers below; everything around it is left alone.
--check exits 1 with a diff when the page and the binary disagree (ctest
Options.Doc).
"""

import argparse
import difflib
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE = ROOT / "docs" / "options.md"
BEGIN = "<!-- mcfcg_cli --help: begin -->"
END = "<!-- mcfcg_cli --help: end -->"


def help_text(binary: str) -> str:
    """The binary's --help, which must go to stdout and exit 0."""
    run = subprocess.run([binary, "--help"], capture_output=True, text=True, check=False)
    if run.returncode != 0:
        sys.exit(f"{binary} --help exited {run.returncode}")
    return run.stdout


def render(page: str, text: str) -> str:
    """The page with its help block replaced by text, in a fenced block."""
    head, sep, rest = page.partition(BEGIN)
    if not sep or END not in rest:
        sys.exit(f"{PAGE}: no {BEGIN} ... {END} block")
    tail = rest.split(END, 1)[1]
    return f"{head}{BEGIN}\n```text\n{text.rstrip()}\n```\n{END}{tail}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--binary", required=True, help="path to mcfcg_cli")
    parser.add_argument("--check", action="store_true", help="compare, do not write")
    args = parser.parse_args()

    page = PAGE.read_text()
    wanted = render(page, help_text(args.binary))
    if wanted == page:
        return 0
    if args.check:
        sys.stdout.writelines(
            difflib.unified_diff(
                page.splitlines(keepends=True),
                wanted.splitlines(keepends=True),
                "docs/options.md",
                "mcfcg_cli --help",
            )
        )
        print("docs/options.md differs from --help: run scripts/options_doc.py --binary <cli>")
        return 1
    PAGE.write_text(wanted)
    return 0


if __name__ == "__main__":
    sys.exit(main())

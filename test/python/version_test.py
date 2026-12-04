#!/usr/bin/env python3
"""CMakeLists.txt's project(VERSION) is mcfcg's one version; the files naming it agree.

`mcfcg_cli --version` prints project(VERSION). CITATION.cff and the README's
BibTeX entry cite the release by it, and the FetchContent snippets in
docs/cpp.md and dev/README.md pin its tag. A release bumps them together; this
fails when one is left behind. pyproject.toml is not among them: it describes
the lint tools, not a package, and its `version = "0"` is a placeholder.

Run:  python3 -m unittest discover -s test/python -p '*_test.py'
      (or via ctest as Python.Scripts).
"""

import os
import re
import unittest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# (file, what the line is, the pattern whose group 1 is the version). Each
# pattern must match exactly one line, so a second, stale copy cannot hide.
NAMED = [
    ("CITATION.cff", "version", r"^version: ([^\s]+)$"),
    ("README.md", "BibTeX version", r"^ +version += \{([^}]*)\},?$"),
    ("docs/cpp.md", "FetchContent tag", r"^ +GIT_TAG +v([^\s)]+)\)$"),
    ("dev/README.md", "FetchContent tag", r"^ +GIT_TAG +v([^\s)]+)\)$"),
    (".zenodo.json", "version", r'^\s*"version": "([^"]+)",?$'),
]


# The text around each FetchContent snippet: (file, the heading its section
# starts at, or None for the whole file). dev/README.md's other sections name
# the v0.1.0 results and cuOpt releases on purpose.
SNIPPET_TEXT = [
    ("docs/cpp.md", None),
    ("dev/README.md", "### Use as a subproject"),
]


def section_text(text, heading):
    """The lines after `heading` up to the next Markdown heading. A `#` line
    inside a fenced block (`#include`, a cmake or sh comment) is not one."""
    lines = text[text.index(heading) + len(heading):].split("\n")
    in_fence = False
    for i, line in enumerate(lines):
        if line.startswith("```"):
            in_fence = not in_fence
        elif not in_fence and re.match(r"#{1,6} ", line):
            return "\n".join(lines[:i])
    return "\n".join(lines)


def project_version():
    """CMakeLists.txt's project(mcfcg VERSION x.y.z ...)."""
    with open(os.path.join(REPO, "CMakeLists.txt")) as f:
        m = re.search(r"^project\(mcfcg VERSION (\d+\.\d+\.\d+)\b", f.read(), re.MULTILINE)
    if not m:
        raise AssertionError("CMakeLists.txt has no project(mcfcg VERSION x.y.z ...)")
    return m.group(1)


class VersionSyncTest(unittest.TestCase):
    def test_every_file_names_the_project_version(self):
        version = project_version()
        for path, what, pattern in NAMED:
            with self.subTest(file=path, line=what):
                with open(os.path.join(REPO, path)) as f:
                    found = re.findall(pattern, f.read(), re.MULTILINE)
                self.assertEqual(len(found), 1,
                                 f"{path}: {len(found)} {what} lines, expected one")
                self.assertEqual(found[0], version,
                                 f"{path}'s {what} is {found[0]}, but CMakeLists.txt's "
                                 f"project(VERSION) is {version}")

    def test_fetchcontent_notes_name_no_other_tag(self):
        """The FetchContent snippets describe main but pin the release tag, so
        the text around them says, as release facts, what that tag lacks
        ("v0.1.0 ... lacks ..."). Those notes are about the pinned tag only: the
        bump that moves GIT_TAG must remove or rewrite them, and this fails on
        any it left naming an older tag. It sees tag names, not truth: a bump
        that renames the tag in a note without rereading it passes. Another
        project's version in this text is written without the `v`."""
        version = project_version()
        for path, section in SNIPPET_TEXT:
            with self.subTest(file=path):
                with open(os.path.join(REPO, path)) as f:
                    text = f.read()
                if section:
                    text = section_text(text, section)
                tags = set(re.findall(r"\bv(\d+\.\d+\.\d+)\b", text))
                self.assertEqual(tags - {version}, set(),
                                 f"{path} names a tag other than v{version} beside its "
                                 "FetchContent snippet: rewrite or drop its notes on "
                                 "what the pinned tag lacks")


if __name__ == "__main__":
    unittest.main()

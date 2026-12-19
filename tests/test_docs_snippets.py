"""Execute every Python example in public guides, preserving page-local state."""

from importlib import import_module
import json
from pathlib import Path
from pkgutil import resolve_name
import re
import socket
import subprocess
import sys
import textwrap

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [
    ROOT / "README.md",
    *sorted(
        page
        for page in (ROOT / "docs").rglob("*.md")
        if page.relative_to(ROOT / "docs").parts[0] not in {"dev", "designs", "assets"}
    ),
]
OPEN = re.compile(r"^( *)(`{3,}|~{3,})\s*(python|py)\b(.*)")


def _blocks(page):
    lines = page.read_text().splitlines()
    for i, line in enumerate(lines):
        match = OPEN.fullmatch(line)
        if not match:
            continue
        indent, fence, language, tags = match.groups()
        if language != "python" or tags.strip():
            raise ValueError(f"{page}:{i + 1}: use an untagged python fence")
        try:
            end = lines.index(indent + fence, i + 1)
        except ValueError as exc:
            raise ValueError(f"{page}:{i + 1}: unterminated python fence") from exc
        yield "\n" * (i + 1) + textwrap.dedent("\n".join(lines[i + 1 : end]))


@pytest.mark.parametrize(
    "page",
    [p for p in PAGES if any(_blocks(p))],
    ids=lambda p: str(p.relative_to(ROOT)),
)
def test_page_examples_run(page, tmp_path, monkeypatch):
    def offline(*args):
        pytest.fail(f"{page} attempted a network connection")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(socket.socket, "connect", offline)
    if page.name == "extending.md":
        # The extension guide registers custom loaders and corruptions globally.
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import socket\ndef offline(*args): raise RuntimeError('network disabled')\nsocket.socket.connect = offline\n"
                + "\n".join(_blocks(page)),
            ],
            check=True,
            timeout=120,
        )
        return
    namespace = {"__name__": "__main__"}
    for block in _blocks(page):
        exec(compile(block, str(page), "exec"), namespace)


def _anchors(page):
    headings = re.findall(r"^#{1,6} (.+)$", page.read_text(), re.M)
    return {
        re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") for title in headings
    }


def test_local_links_and_redirects():
    docs = ROOT / "docs"
    broken = []
    for page in [
        *PAGES,
        ROOT / "examples/README.md",
        ROOT / "AGENTS.md",
        *sorted((docs / "dev").rglob("*.md")),
        *sorted((docs / "designs").rglob("*.md")),
    ]:
        prose = re.sub(r"^```.*?^```$", "", page.read_text(), flags=re.M | re.S)
        for link in re.findall(r"\]\(([^ )]+)\)", prose):
            if "://" in link or link.startswith("mailto:"):
                continue
            path, _, anchor = link.partition("#")
            target = (page.parent / path).resolve() if path else page
            if (
                not target.is_relative_to(ROOT)
                or not target.exists()
                or (
                    anchor and target.suffix == ".md" and anchor not in _anchors(target)
                )
            ):
                broken.append(f"{page.relative_to(ROOT)} -> {link}")
    assert not broken, "\n".join(broken)
    redirects = json.loads((docs / "redirects.json").read_text())
    for source, destination in redirects.items():
        assert destination not in redirects
        assert docs / destination in PAGES
        assert not (docs / source).exists()


def test_api_map_exports():
    reference = (ROOT / "docs/reference/api/index.md").read_text()
    sections = dict(
        re.findall(r"^## `([\w.]+)`\n(.*?)(?=^## |\Z)", reference, re.M | re.S)
    )
    complete = {"xylax", "xylax.sources", "xylax.core", "xylax.jax"}
    assert complete <= sections.keys()
    for module, section in sections.items():
        package = import_module(module)
        public = set(package.__all__)
        names = set()
        for row in section.splitlines():
            if row.startswith("|"):
                column = 1 if module in {"xylax", "xylax.sources"} else 2
                names.update(re.findall(r"`([a-zA-Z_][\w.]*)`", row.split("|")[column]))
        # Core and runtime tables are exhaustive. Modality tables also list selected nested exports.
        direct = {name for name in names if "." not in name}
        assert direct and direct <= public, (module, direct - public)
        if module in complete:
            assert direct == public - {"_SerializableConfig"}, module
        for name in names:
            resolve_name(f"{module}.{name}")

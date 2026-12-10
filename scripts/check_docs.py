"""Verify contributor documentation and CLI discovery without running provider commands."""

import argparse
import re
import subprocess
import sys
from pathlib import Path
from urllib.parse import unquote, urlsplit

from markdown_it import MarkdownIt
from markdown_it.token import Token


ROOT = Path(__file__).resolve().parents[1]
GUIDE = Path("docs/README.md")
COMMANDS = Path("docs/commands.md")
EVALUATION = Path("docs/evaluation.md")
RULE_ID = re.compile(r"\bEVAL-[0-9]+\b")
SKILLS = Path(".agents/skills")


def markdown_files(root: Path) -> list[Path]:
    listing = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "--",
         "README.md", "AGENTS.md", "docs", ".agents/skills"], cwd=root,
    )
    paths = (Path(name) for name in listing.decode("utf-8").split("\0") if name)
    return sorted(path for path in paths if path.suffix == ".md" and (root / path).is_file())


def markdown_targets(tokens: list[Token]) -> tuple[set[str], list[tuple[int, str]]]:
    """Collect rendered heading IDs and local link candidates, ignoring code examples."""
    anchors = set()
    links = []
    for i, token in enumerate(tokens):
        if token.type != "inline":
            continue
        children = token.children or []
        if i and tokens[i - 1].type == "heading_open":
            title = "".join(child.content for child in children if child.type in ("text", "code_inline"))
            base = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
            slug = base
            number = 0
            while slug in anchors:
                number += 1
                slug = f"{base}-{number}"
            anchors.add(slug)
        for child in children:
            if child.type == "link_open":
                links.append((token.map[0] + 1, child.attrs["href"]))
            elif child.type == "image":
                links.append((token.map[0] + 1, child.attrs["src"]))
    return anchors, links


def check_evaluation_rules(documents: dict[Path, list[Token]]) -> list[str]:
    """Only the evaluation guide's Rules section defines EVAL IDs. Other mentions cite them."""
    definitions = set()
    audited = set()
    citations = []
    errors = []
    for path, tokens in documents.items():
        section = ""
        for i, token in enumerate(tokens):
            if token.type != "inline":
                continue
            text = "".join(child.content for child in token.children or [] if child.type in ("text", "code_inline"))
            ids = RULE_ID.findall(text)
            heading = tokens[i - 1].tag if i and tokens[i - 1].type == "heading_open" else None
            if heading in ("h1", "h2"):
                section = text if heading == "h2" else ""
            location = f"{path}:{token.map[0] + 1}"
            if path == EVALUATION and section == "Rules" and heading == "h3" and RULE_ID.match(text):
                rule = ids[0]
                if rule in definitions:
                    errors.append(f"{location}: duplicate evaluation rule {rule}")
                definitions.add(rule)
            if path == EVALUATION and section == "Audit":
                audited.update(ids)
            citations.extend((rule, location) for rule in ids)

    if not definitions:
        errors.append(f"{EVALUATION}: missing evaluation rule definitions under Rules")
    for rule in sorted(definitions - audited):
        errors.append(f"{EVALUATION}: Audit is missing {rule}")
    errors.extend(f"{location}: undefined evaluation rule {rule}" for rule, location in citations
                  if rule not in definitions)
    return errors


def command_options(parser: argparse.ArgumentParser) -> dict[str, dict[str, bool]]:
    """Read argparse's registered subcommands and required flags without dispatching them."""
    options = {}

    def visit(node: argparse.ArgumentParser, words: list[str]) -> None:
        for action in node._actions:
            if isinstance(action, argparse._SubParsersAction):
                for name, child in action.choices.items():
                    visit(child, [*words, name])
                return
        options[" ".join(words)] = {
            flag: action.required for action in node._actions for flag in action.option_strings
            if flag.startswith("--") and flag != "--help"
        }

    visit(parser, [])
    return options


def check_commands(reference: str, parser: argparse.ArgumentParser) -> list[str]:
    expected = command_options(parser)
    found = set()
    errors = []
    for line, row in enumerate(reference.splitlines(), 1):
        match = re.match(r"^\|\s*`([\w -]+)`\s*\|([^|]*)\|", row)
        if not match:
            continue
        name, arguments = match.groups()
        if name in found:
            errors.append(f"{COMMANDS}:{line}: duplicate command {name}")
        found.add(name)
        if name not in expected:
            errors.append(f"{COMMANDS}:{line}: unknown command {name}")
            continue
        flags = {flag: not bracket for bracket, flag in re.findall(r"(\[?)`(--[\w-]+)`", arguments)}
        for flag in sorted(expected[name].keys() | flags.keys()):
            if expected[name].get(flag) != flags.get(flag):
                errors.append(f"{COMMANDS}:{line}: check spelling and required status of {name} {flag}")
    errors.extend(f"{COMMANDS}: missing command {name}" for name in sorted(expected.keys() - found))
    return errors


def check_docs(root: Path, paths: list[Path], parser: argparse.ArgumentParser) -> list[str]:
    contents = {path: (root / path).read_text(encoding="utf-8") for path in paths}
    markdown = MarkdownIt("commonmark").enable("table")
    documents = {path: markdown.parse(content) for path, content in contents.items()}
    targets = {path: markdown_targets(tokens) for path, tokens in documents.items()}
    routes = {path: set() for path in paths}
    errors = []
    for page, (_, links) in targets.items():
        for line, href in links:
            url = urlsplit(href)
            if url.scheme or url.netloc:
                continue
            path = unquote(url.path)
            destination = (root / page).parent / path if path else root / page
            destination = destination.resolve()
            if not destination.is_relative_to(root) or not destination.exists():
                errors.append(f"{page}:{line}: missing local target {href}")
                continue
            if destination.is_dir():
                destination /= "README.md"
            relative = destination.relative_to(root)
            if relative in targets:
                routes[page].add(relative)
                if url.fragment and unquote(url.fragment) not in targets[relative][0]:
                    errors.append(f"{page}:{line}: missing heading {href}")

        if page.is_relative_to(SKILLS) and page.name == "SKILL.md":
            header = re.match(r"\A---\n(.*?)\n---(?:\n|$)", contents[page], re.DOTALL)
            name = re.search(r"^name:\s*(\S+)\s*$", header[1], re.MULTILINE) if header else None
            if not name or name[1] != page.parent.name:
                errors.append(f"{page}: skill name must match directory {page.parent.name}")
            if not any(path.is_relative_to("docs") for path in routes[page]):
                errors.append(f"{page}: link to the guide that owns this skill's procedure")

    reachable = set()
    pending = [GUIDE]
    while pending:
        path = pending.pop()
        if path not in reachable:
            reachable.add(path)
            pending.extend(routes.get(path, ()))
    for entry in (Path("README.md"), Path("AGENTS.md"), GUIDE, COMMANDS, EVALUATION):
        if entry not in contents:
            errors.append(f"missing required document {entry}")
    for page in sorted(set(paths) - reachable):
        if page.is_relative_to("docs") or page.is_relative_to(SKILLS):
            errors.append(f"{page}: unreachable from {GUIDE}")
    return errors + check_commands(contents.get(COMMANDS, ""), parser) + check_evaluation_rules(documents)


def main() -> int:
    # Inspect the checked-out parser even if an editable installation points to another worktree.
    sys.path.insert(0, str(ROOT / "src"))
    from edugraph_classify.cli import build_parser

    paths = markdown_files(ROOT)
    errors = check_docs(ROOT, paths, build_parser())
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Checked {len(paths)} Markdown files and the classifier command inventory.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

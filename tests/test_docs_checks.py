"""Verify documentation checks on an isolated contributor guide and CLI."""

import argparse
import runpy
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
checker = runpy.run_path(str(ROOT / "scripts" / "check_docs.py"))
check_docs = checker["check_docs"]
markdown_files = checker["markdown_files"]
GUIDE = Path("docs/README.md")
COMMANDS = Path("docs/commands.md")
EVALUATION = Path("docs/evaluation.md")
SKILL = Path(".agents/skills/review/SKILL.md")


@pytest.fixture
def checkout(tmp_path):
    parser = argparse.ArgumentParser()
    group = parser.add_subparsers().add_parser("study")
    review = group.add_subparsers().add_parser("review")
    review.add_argument("--input", required=True)
    review.add_argument("--output")
    pages = {
        Path("README.md"): "[Guide](docs/README.md)\n",
        Path("AGENTS.md"): "[Guide](docs/README.md)\n",
        GUIDE: "# Guide\n\n[reference][commands] and [review](../.agents/skills/review/SKILL.md).\n"
               "\nRead [evaluation](evaluation.md) for EVAL-1.\n"
               "\n[commands]: commands.md#file-inputs-1\n",
        EVALUATION: "## Rules\n\n### EVAL-1 — Compare the cohort\n\n## Audit\n\n- **EVAL-1**. Match cohort IDs.\n",
        COMMANDS: "# Commands\n\n## File inputs\n\n## File inputs\n\n"
                  "| Command | Options |\n| --- | --- |\n| `study review` | `--input` [`--output`] |\n",
        SKILL: "---\nname: review\ndescription: Review a study.\n---\n\n[Guide](../../../docs/README.md)\n"
               "\n```md\n[code example](not-a-real-file.md) and EVAL-999.\n```\n",
    }
    for path, content in pages.items():
        file = tmp_path / path
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(content, encoding="utf-8")
    return tmp_path, list(pages), parser


def test_valid_reference_links_duplicate_headings_and_command_flags(checkout):
    assert check_docs(*checkout) == []


@pytest.mark.parametrize(("page", "before", "after", "expected"), [
    (GUIDE, "commands.md#", "missing.md#", "missing local target"),
    (GUIDE, "file-inputs-1", "unknown", "missing heading"),
    (SKILL, "name: review", "name: typo", "skill name must match"),
    (SKILL, "../../../docs/README.md", "https://example.org", "link to the guide"),
    (GUIDE, "[review](../.agents/skills/review/SKILL.md)", "review", "unreachable"),
    (COMMANDS, "study review", "study launch", "unknown command study launch"),
    (COMMANDS, "study review", "study launch", "missing command study review"),
    (COMMANDS, "[`--output`]", "`--output`", "required status"),
    (COMMANDS, "`--input`", "`--unknown`", "study review --unknown"),
    (GUIDE, "for EVAL-1", "for EVAL-2", "undefined evaluation rule EVAL-2"),
    (EVALUATION, "## Audit", "### EVAL-1 — Duplicate\n\n## Audit", "duplicate evaluation rule EVAL-1"),
    (EVALUATION, "**EVAL-1**", "Missing ID", "Audit is missing EVAL-1"),
])
def test_reports_actionable_documentation_errors(checkout, page, before, after, expected):
    root, paths, parser = checkout
    target = root / page
    target.write_text(target.read_text(encoding="utf-8").replace(before, after), encoding="utf-8")
    assert any(expected in issue for issue in check_docs(root, paths, parser))


@pytest.mark.parametrize("filename", ["README.md", "AGENTS.md"])
def test_missing_root_document(checkout, filename):
    root, _, parser = checkout
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    subprocess.run(["git", "add", "--", filename], cwd=root, check=True)
    (root / filename).unlink()
    assert f"missing required document {filename}" in check_docs(root, markdown_files(root), parser)


def test_discovery_includes_new_guides_and_excludes_ignored_documents(checkout):
    root, pages, _ = checkout
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    (root / ".gitignore").write_text("docs/generated/\n", encoding="utf-8")
    generated = root / "docs/generated/preview.md"
    generated.parent.mkdir()
    generated.write_text("# Preview\n", encoding="utf-8")
    assert set(markdown_files(root)) == set(pages)


def test_repository_documentation_contract():
    from edugraph_classify.cli import build_parser

    assert check_docs(ROOT, markdown_files(ROOT), build_parser()) == []

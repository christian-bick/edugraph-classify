"""Exercise the session hook's filesystem contract without starting a model session."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SKILL = Path("promote-imagine-model/SKILL.md")


@pytest.fixture
def checkout(tmp_path):
    root = tmp_path / "checkout with spaces"
    script = root / "scripts/link_claude_skills.py"
    script.parent.mkdir(parents=True)
    shutil.copyfile(ROOT / "scripts/link_claude_skills.py", script)
    source = root / ".agents/skills" / SKILL
    source.parent.mkdir(parents=True)
    source.write_text("branch-specific skill", encoding="utf-8")
    return root


def run_hook(checkout):
    return subprocess.run(
        [sys.executable, checkout / "scripts/link_claude_skills.py"],
        cwd=checkout.parent,
        check=True,
        capture_output=True,
        text=True,
    )


def test_session_settings_reference_the_checkout_script():
    settings = json.loads((ROOT / ".claude/settings.json").read_text(encoding="utf-8"))
    hook, = settings["hooks"]["SessionStart"][0]["hooks"]
    assert hook["type"] == "command"
    assert hook["command"] == "uv"
    assert hook["args"] == [
        "run", "--offline", "--no-project", "--python", "3.12",
        "${CLAUDE_PROJECT_DIR}/scripts/link_claude_skills.py",
    ]


def test_hook_links_checkout_once_and_exposes_skill_edits(checkout):
    result = run_hook(checkout)
    assert "Linked" in result.stdout
    link = checkout / ".claude/skills"
    source = checkout / ".agents/skills"
    assert (link / SKILL).samefile(source / SKILL)
    if os.name == "nt":
        assert link.is_junction()
    else:
        assert not link.readlink().is_absolute()
    (source / SKILL).write_text("revised", encoding="utf-8")
    result = run_hook(checkout)
    assert result.stdout == result.stderr == ""
    assert (link / SKILL).read_text(encoding="utf-8") == "revised"


@pytest.mark.parametrize("dangling", [False, True])
def test_hook_repairs_links_without_touching_previous_target(checkout, dangling):
    old_target = checkout / "older checkout"
    old_target.mkdir()
    link = checkout / ".claude/skills"
    link.parent.mkdir()
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(old_target), str(link))
    else:
        link.symlink_to(old_target, target_is_directory=True)
    if dangling:
        old_target.rmdir()
    else:
        (old_target / "keep").touch()
    result = run_hook(checkout)
    assert result.stderr == ""
    assert (link / SKILL).samefile(checkout / ".agents/skills" / SKILL)
    if not dangling:
        assert (old_target / "keep").is_file()


@pytest.mark.parametrize("directory", [False, True])
def test_hook_preserves_real_files_and_directories(checkout, directory):
    destination = checkout / ".claude/skills"
    destination.parent.mkdir()
    if directory:
        destination.mkdir()
    marker = destination / "keep" if directory else destination
    marker.write_text("preserve", encoding="utf-8")
    assert "existing file or directory" in run_hook(checkout).stderr
    assert marker.read_text(encoding="utf-8") == "preserve"


def test_hook_reports_missing_skills(checkout):
    (checkout / ".agents").rename(checkout / "moved")
    assert "Missing skill directory" in run_hook(checkout).stderr
    assert not (checkout / ".claude/skills").exists()

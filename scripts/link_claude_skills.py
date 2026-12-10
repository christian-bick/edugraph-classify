"""Expose the current checkout's agent skills to Claude Code at session start."""

import os
import sys
from pathlib import Path


def link_skills(root: Path) -> None:
    source = root / ".agents" / "skills"
    link = root / ".claude" / "skills"
    if not source.is_dir():
        raise FileNotFoundError(f"Missing skill directory: {source}")
    if link.parent.is_symlink() or link.parent.is_junction():
        raise FileExistsError(f"Expected a checkout-local directory at {link.parent}")
    link.parent.mkdir(exist_ok=True)

    if link.is_symlink() or link.is_junction():
        if link.resolve(strict=False) == source.resolve():
            return
        # unlink removes the reparse point on Windows and leaves its target intact.
        link.unlink(missing_ok=True)
    elif link.exists():
        raise FileExistsError(f"An existing file or directory occupies {link}")

    try:
        if os.name == "nt":
            # CPython's native junction operation works without symlink privileges.
            import _winapi

            _winapi.CreateJunction(str(source), str(link))
        else:
            link.symlink_to(os.path.relpath(source, link.parent), target_is_directory=True)
    except FileExistsError:
        # Another session may have created the same link between inspection and creation.
        if not link.samefile(source):
            raise
    print("Linked .claude/skills to .agents/skills. Use /reload-skills to refresh discovery.")


if __name__ == "__main__":
    try:
        link_skills(Path(__file__).resolve().parents[1])
    except (OSError, RuntimeError) as error:
        # Hook diagnostics must leave the interactive session usable.
        print(f"Claude skill setup: {error}", file=sys.stderr)

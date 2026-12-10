# Project skills

Add reusable agent workflows under `.agents/skills/<name>/SKILL.md`. Match the directory name to the frontmatter `name`, describe when to use the skill in `description`, and link to the runbook that owns its procedure. The skill should tell the agent which inputs to inspect and what evidence to return. See the [model promotion skill](../.agents/skills/promote-imagine-model/SKILL.md) for an example.

## Claude Code discovery

Codex reads the shared skill directory directly. On session start or resume, Claude Code runs the [checkout hook](../.claude/settings.json) through `uv` with the locally installed Python 3.12 interpreter. The [helper](../scripts/link_claude_skills.py) creates a Windows directory junction or a relative directory symlink on macOS and Linux, exposing the same files at `.claude/skills`. Git ignores the generated link and per-user Claude settings.

Run the helper from the root of a fresh clone or Git worktree to set up discovery manually.

```sh
uv run --offline --no-project --python 3.12 scripts/link_claude_skills.py
```

In the Claude CLI, open `/skills` and look for `promote-imagine-model`. On the first start in a fresh checkout, Claude can scan for skills before the hook creates the link. Run `/reload-skills` or restart the session to refresh the list. The helper repairs stale links and reports any real file or directory occupying `.claude/skills`. Preserve its contents and move it aside before retrying. [Claude Code skill discovery](https://code.claude.com/docs/en/skills)

To try branch-specific skills, run the helper in the worktree and start the CLI directly there. Entering a worktree during a session keeps the original project root for hook commands. Claude Desktop worktree sessions load project settings and skills from the main checkout. [Claude Code worktree behavior](https://code.claude.com/docs/en/worktrees#what-worktrees-share-with-the-main-checkout)

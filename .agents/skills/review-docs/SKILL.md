---
name: review-docs
description: Review classifier documentation changes for ownership, task routing, executable command examples, and links to reproducible evidence.
---

# Review classifier documentation

Start with [What goes where](../../../docs/README.md#what-goes-where). Pick a contributor task affected by the change and follow its route from the index. Check that the destination owns the instruction, matches the checkout, and gives the reader a verification step. Compare command names, arguments, effects, and clean-checkout requirements with the CLI parser. Check that dated scores name the correct model format and cohort.

For moved content, inspect inbound links and anchors, rule citations, skill routes, and tracked consumers of recipe or receipt paths. For a retired plan, trace unresolved work to its backlog entry and important results to their dated evidence. Run the [offline documentation check](../../../docs/commands.md#contributor-checks) and `git diff --check`.

Return findings with the affected path or anchor, the consequence for readers, and the smallest correction. Report the scope of the route and link checks.

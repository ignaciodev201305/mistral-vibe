---
name: vibe-conventions
description: Apply Mistral Vibe's repository conventions when implementing, refactoring or reviewing code and tests in mistral-vibe. Use as the starting point for choosing the owning module, matching local style and selecting project checks.
metadata:
  display-name: Vibe Conventions
  short-description: Project conventions for Mistral Vibe contributors
  default-prompt: Use $vibe-conventions when changing Mistral Vibe.
---

# Vibe conventions

Read the [repository instructions](../../../AGENTS.md) and any instructions closer to the files being changed. Follow this repository's conventions over personal defaults. Use the relevant ADRs linked there and inspect a nearby implementation and its tests before choosing a pattern.

## Choose the owner

For new agent behavior, start with the app server and existing typed Runtime capabilities. See [ownership](../../../docs/adr/0002-core-engine-and-delivery-surfaces.md) and [modular capabilities](../../../docs/adr/0018-modular-app-server-capabilities.md). Keep policy in the owning feature and wiring in the composition root. Keep delivery clients focused on presentation.

## Follow the local guides

- For Python, use [vibe-python-style](../vibe-python-style/SKILL.md). Match nearby English names and prose. Prefer clear types and short guards. Reserve comments and docstrings for subtle behavior, such as why a successful shell invocation can still report a failed command. Avoid narrating control flow or referring to a development phase.
- For the agent loop, hooks, streaming and cancellation, also use [vibe-async](../vibe-async/SKILL.md).
- For terminal UI changes, follow [the TUI instructions](../../../vibe/cli-rust/AGENTS.md) and [vibe-rust-tui](../vibe-rust-tui/SKILL.md).
- For platform-dependent behavior, use [vibe-cross-platform](../vibe-cross-platform/SKILL.md). For CI dependencies and workflows, use [vibe-ci-supply-chain](../vibe-ci-supply-chain/SKILL.md).

## Verify the change

Use [write-vibe-tests](../../../.vibe/skills/write-vibe-tests/SKILL.md) to select the nearest observable boundary. For example, test a completion policy with recorded outcomes and exercise its integration through the app server with a simulated provider. Check the accepted answer and what reaches history. Keep external comparisons separate from local tests and respect the user's authorization.

Use the repo's own format, lint and type settings in [pyproject.toml](../../../pyproject.toml). Review the diff for unrelated formatting and report checks run, failures and remaining gaps.

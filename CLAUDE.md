@AGENTS.md

# Claude sessions in this repo

The project rules are in [AGENTS.md](AGENTS.md), the one rule file for every agent. The first line of this file
imports it, so Claude Code loads it with this file. An agent whose harness does not expand `@` imports must read
`AGENTS.md` in full before doing anything else. This file holds only what is specific to Claude sessions and their
subagents; a rule that also binds Codex belongs in `AGENTS.md`, never here.

## Who does what

Before a Claude session or subagent loads Modular source, check
[Modular MAX licensing](AGENTS.md#modular-max-licensing). Include that reference in relevant subagent
briefs and review any automatically supplied files before handing off the task.

- The orchestrator session (Fable) reads the logs with grep and short tails, judges, plans, merges and decides. It
  does not hand its judgment to a lane.
- Implementation lanes are Opus subagents: one lane, one worktree, one brief. They write code and push; they do not
  compile, test, measure or rent (AGENTS.md "Lanes").
- Subagents run on the latest Opus by default (`model: "opus"`; Andrew, 2026-11-09, restated 2026-11-15), reading
  and inventory lanes included. Judgment, planning and changes to the rule files stay with the Fable orchestrator.
- A Fable lane only when necessary (Andrew, 2026-11-22): the orchestrator may launch a subagent on Fable
  (`model: "fable"`) without asking when an Opus lane has failed at the task or the task is hard diagnosis that Opus
  is not resolving (a race, a lifetime or compiler defect), and may ask Andrew for Fable lanes otherwise. One Fable
  lane at a time; the brief and the follow-ups line say why Opus was not enough. Andrew may also ask for one by name.
- Only the orchestrator runs anything on the laptop, one job at a time. No subagent compiles, builds, tests,
  verifies or runs a script, check or generator there, and no brief says it may: it edits files and runs git in
  its worktree (AGENTS.md "Lanes", Andrew, 2026-11-27, tightened 2026-12-05).
- No lane is compiled alone. The one compile is the batch compile of the integration branch; the compile-fix lane
  the orchestrator names repairs that branch from the compile log and starts no compile on the laptop.

## Briefs

- The orchestrator saves every lane brief as `~/mojolearn-evidence/briefs-<date>/<lane>.md` before launching the
  lane, with one shared `_common.md` the lane reads first.
- After a crash, a lane is relaunched from that file plus `git status` and `git log origin/main..HEAD` in its
  worktree. A lane that goes silent is checked in its worktree (last commit, untracked files) and relaunched in the
  same worktree, never duplicated in a second one.
- Each finished lane's result and leftovers go into a follow-ups file beside the briefs, so every leftover gets an
  owner before a freeze.

## Subagents and context

- Never read a subagent transcript or a `tasks/*.output` file. A lane's final reply and its pushed branch are the
  record.
- Do not poll a running subagent. Check the artifact it is producing (a build log's counts, a branch head).
- Check `ListAgents` for live sessions before resuming a handoff; the author may still be running.

## Disk cleanups

- KEEP CACHES, always (AGENTS.md "Keep caches"). A cleanup removes old evidence, logs and superseded builds only.

## Memory

- The file memory under `~/.claude/projects/.../memory/` is Claude's. Save there only what changes behavior in
  future sessions and is not already in `AGENTS.md`, the repo or git history.
- A standing rule Andrew gives belongs in `AGENTS.md` (so Codex has it too), with a one-line memory pointer at most.

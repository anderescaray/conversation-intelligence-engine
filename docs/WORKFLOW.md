# Multi-agent workflow

## Roles

- **You (tech lead):** own the contracts, write task briefs, review every PR, merge, integrate.
- **Agents (implementers):** one task per branch, one PR per task (see Stacked PRs), never merge.
  - **Claude Code**, **Codex** and **Gemini** run locally, each task in its own git worktree.
    Agents are not tied to a lane: the PR's `Agent:` field records who did the work.
- **Reviewers:** a different agent, or a separate read-only session of the same one. They never
  edit the branch they review (see Independent review).

Earlier rounds also used Devin (T05 and T01, #13 and #16, and the first T06 commits) and Cursor
(reviews, for example #44 and #53). Neither is active now.

## One task = one branch = one agent (see Stacked PRs)

1. Pick a task from `docs/tasks/` (and its GitHub issue) whose dependencies are merged.
2. Create the branch named after the task: `lane-c/T03-intent-classifier`.
   `git worktree add ../cie-T03 -b lane-c/T03-intent-classifier origin/main`, and start the agent
   inside that worktree.
3. Choose the agent and send the kickoff prompt below.
4. **Check that the agent actually started.** A freshly launched TUI can leave the prompt sitting
   unsubmitted. Glance at each session after launch.
5. Let it work. Steer when it drifts out of scope.
6. The agent opens a draft PR that references the issue and posts its report as a PR comment.
7. Get an independent review, let the author answer it, then review with the checklist below.

### Kickoff prompt (same for every agent)

```
Read AGENTS.md, docs/ARCHITECTURE.md and docs/tasks/<TASK_FILE>.md.
Implement the task exactly as specified, staying inside the allowed paths.
Work in small commits. Run ruff, pyright and pytest before each commit.
When all acceptance criteria pass, open a draft PR using the template.
List any assumptions at the top of the PR description.
```

## Evidence the author provides

- **Hand mutations.** Commit first. Write in the commit body which tests should fail, break the
  code, run the tests, restore the file and record the result, wrong predictions included
  (for example #60 and #63).
- **Paid experiments are pre-registered.** The pass criterion and the prediction are committed
  before the first paid call, the run has a cost cap, and the criterion is not changed afterwards
  (for example #57 and #62).
- **What was not verified** is stated in the PR and in the report.

## Independent review

It takes one of two forms:

- **On the PR:** another agent checks the claims against the code and posts its verdict with
  `gh pr review N --comment` (for example #60 and #62). The author answers each finding with a
  commit or a reason, and the reviewer checks again.
- **Before the report:** the author launches a separate read-only agent that tries to break the
  change, and lists its findings and what was done about them in the report (for example #69 and
  #71). This leaves no review on the PR, so the report is the only record.

A finding that the human accepts instead of fixing needs a written decision on the PR (see #53).

## Bake-off (compare agents on the same task)

Fan the same prompt out to two agents in two worktrees and compare them on:

| Criterion | How to measure |
|---|---|
| Correctness | Acceptance criteria and tests pass |
| Quality of result | Macro-F1 on the test split |
| Code quality | Your review: readability, scope creep, test quality |
| Cost / time | Tokens or $ spent, wall-clock time |
| Steering needed | Number of interventions |

Merge the winner. Record the comparison in `docs/LOG.md`, because it makes good README material.

## Pi specifics

These apply whenever Pi is used.

- Uses the Anthropic API key. Give it only the keys it needs (never cloud admin credentials).
- Pi reads `AGENTS.md` automatically and keeps plans in files (`PLAN.md` / `TODO.md`), not in a hidden mode.
- **Pi runs with no permission prompts by default. Always run it inside the devcontainer.**
- Pi is minimal (few tools, short system prompt). Give it precise task briefs, where it shines.
  Install and configure it following https://pi.dev.

## Claude Code specifics

- Runs on the Pro plan: usage limits are shared across sessions, so two parallel lanes can hit
  them. Stagger launches and prefer fewer, well-scoped sessions.
- Reads `AGENTS.md` when there is no `CLAUDE.md` (v2.1.277+). Keep **only** `AGENTS.md`.
- If AGENTS.md is not picked up (older version, Bedrock/Vertex, feature flags unavailable),
  check "Project instructions" in `/config`. As a last resort, create a one-line `CLAUDE.md`
  containing `@AGENTS.md`.

## Review checklist (you, on every PR)

- [ ] Stays inside the allowed paths? No edits to `contracts/`?
- [ ] Implements the `Operator` protocol and fills `OperatorResult` metadata?
- [ ] Tests meaningful (not just asserting mocks were called)? External calls mocked?
- [ ] Spans + metrics added with the agreed names?
- [ ] No PII in logs/fixtures, no secrets, no inline prompts?
- [ ] Dependencies justified?
- [ ] **Do I understand every line?** If not, ask the agent to explain or simplify before merging.

## Merge and rebase

- Squash-merge. After each merge, tell the remaining agents: `git fetch && git rebase origin/main`, then re-run tests.
- Conflicts in shared files (`pyproject.toml`, `uv.lock`, `.env.example`): you resolve them, not the agent.

## Stacked PRs

As an exception to one task = one PR, a PR above ~600 changed lines is split into a stack of
PRs by topic. The split itself introduces no behaviour change, proven by an empty diff between
the top of the stack and the original branch before anything is merged. Stacks are merged
bottom-up with squash (rebasing the remaining PRs onto `origin/main` after each merge).

## Agents on GitHub

- **Author agent:** besides pushing to its branch and opening its draft PR, it posts only one
  report per round of work, as a comment on its own PR (`gh pr comment N --body-file <file>`).
- **Reviewer agent:** posts its review on the PR with `gh pr review N --comment`, never
  `--approve` or `--request-changes`: approving is the human's decision. It does nothing else on
  GitHub.

## Logging what you learn

Keep `docs/LOG.md` as a dated engineering journal: decisions, agent failures, surprises,
numbers. It feeds the README's "How it was built" section.

# Agent instructions

## Commit your changes

Every agent working in this repository must commit the work it produces before
finishing a task. Do not leave source, header, test, build or documentation
changes uncommitted.

- Commit as the last step of a task, or earlier once a coherent change is
  complete and verified. A finished task with a dirty worktree is not done.
- One logical change per commit. Subject in the imperative mood, ≤ 72 chars;
  body bullets only when the change needs a reason the diff doesn't show.
- Stage only what your task changed. Leave unrelated edits, `build/` output,
  `.DS_Store` and other ignored artifacts out of the commit.
- On omp, use the `commit` namespace (`d = await commit.draft()`), not
  `git add`/`git commit`; on other harnesses, plain git is fine.
- If a task intentionally leaves work unfinished, say so explicitly in the
  reply rather than silently leaving it uncommitted.

## Repository layout

`ARCHITECTURE.md` describes the engine end to end. Update it in the same commit
as any change that alters a documented contract (weight formats, kernel
dispatch, engine state, CLI/HTTP surface).

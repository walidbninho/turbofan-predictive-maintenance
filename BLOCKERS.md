# BLOCKERS

Log here any task blocked after 3 attempts (see AGENTS.md §1.5). Newest first.

| Date | Task | Symptom / error | Tried | Hypothesis / next step | Status |
|---|---|---|---|---|---|
| 11/12/2026 | T0.4 (GitHub push of `.github/workflows/ci.yml`) | `refusing to allow an OAuth App to create or update workflow .github/workflows/ci.yml without workflow scope` | Verified `gh auth status` scopes (`gist, read:org, repo`); preserved validated CI commit `9f8b69c` on local branch `feat/ci-workflow` so `main` pushes cleanly. | Run `gh auth refresh -h github.com -s workflow` interactively, then `git merge --no-ff feat/ci-workflow` and `git push`. | Deferred (OAuth scope) |

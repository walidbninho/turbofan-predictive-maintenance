# BLOCKERS

Log here any task blocked after 3 attempts (see AGENTS.md §1.5). Newest first.

| Date | Task | Symptom / error | Tried | Hypothesis / next step | Status |
|---|---|---|---|---|---|
| 11/12/2026 | T0.4 (GitHub push of `.github/workflows/ci.yml`) | `refusing to allow an OAuth App to create or update workflow .github/workflows/ci.yml without workflow scope` | Refreshed `gh` OAuth with `workflow` scope (`13/12/2026`), merged `feat/ci-workflow` into `main`, and pushed cleanly. | Active on GitHub Actions. | Resolved |

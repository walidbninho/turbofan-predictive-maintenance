# AGENTS.md — Operating rules for AI agents in this repository

These rules are always active. `SPEC.md` is the technical source of truth, `TASKS.md` is the backlog.
If a rule here conflicts with a chat message, ask in chat only if blocked; otherwise follow this file.

## 1. Session protocol
1. At the start of every session: read `SPEC.md`, `TASKS.md`, `BLOCKERS.md`, then `git log --oneline -15`.
2. Pick the **first unchecked task** in `TASKS.md` whose dependencies are done. Work on one task at a time.
3. A task is done only when its **acceptance criteria** are verified by a command you actually ran.
4. Mark it `[x]` in `TASKS.md`, add a one-line result note (metric, file produced), commit.
5. If stuck on the same error after **3 attempts**: revert your changes for that task, log it in `BLOCKERS.md`
   (task id, error, what you tried, hypothesis), mark the task `[!]`, move on.
6. When all tasks are done, continue with the "Stretch" section of `TASKS.md`. Never invent work that
   rewrites finished, tested modules.

## 2. Environment (Windows 11, PowerShell 5.1)
- `python` resolves to the Microsoft Store alias and **does not work**. Use the launcher:
  `py -3.14 -m venv .venv` then `.\.venv\Scripts\python.exe` for everything (`-m pip`, `-m pytest`, scripts).
- PowerShell: no `&&` / `||`; chain with `;` and check `$LASTEXITCODE`. No `rm -rf`, `head`, `grep`;
  use `Remove-Item -Recurse -Force`, `Select-Object -First`, `Select-String`.
- Paths: use `pathlib` in Python; never hardcode `C:\Users\...`.
- Stay inside this workspace. Never read or modify sibling folders (`../My-resumes`, other projects).

## 3. Engineering rules
- Stack is fixed (see SPEC §2): NumPy, Pandas, Scikit-Learn, SciPy, Matplotlib, Seaborn, Pillow. **No PyTorch,
  TensorFlow, XGBoost, LightGBM, Plotly** unless SPEC is updated first.
- Code lives in the package `src/turbofan_pm/`. Scripts/notebooks import from it; no logic duplicated in notebooks.
- All constants (paths, RUL cap, windows, seeds, sensor lists) come from `configs/default.yaml` via `config.py`.
- Seed everything (`random_state=42`). Results must be reproducible run-to-run.
- Type hints + short docstrings on public functions. Format/lint with `ruff` (`ruff check`, `ruff format`).
- **Anti-leakage is non-negotiable**: splits grouped by `unit_id`; scalers/PCA/feature selection fitted only
  on training folds (inside `Pipeline`); rolling features causal (`min_periods=1`, never `center=True`, never bfill).

## 4. Verification gate (before every commit)
```powershell
.\.venv\Scripts\python.exe -m ruff check src tests
.\.venv\Scripts\python.exe -m pytest -q
```
Both must pass. **Never delete, skip, or loosen a test (or its tolerance) to make it pass.** Fix the code,
or log a blocker.

## 5. Visual assets
- Shared style in `visualization/style.py` (one palette, readable fonts, titles with units, source caption).
- PNG: 150–200 DPI, ≤ 1.5 MB. GIF: ≤ 100 DPI, ≤ 900 px wide, 10–15 FPS, **≤ 8 MB**, loops forever.
- After generating, check that each file exists, is non-empty and within size limits (a test does this).
- README image links must be relative paths to files that exist. No placeholders.

## 6. Git & GitHub
- Conventional commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`, `refactor:`), small and atomic.
- Work on `feat/<phase>` branches; merge into `main` with `--no-ff` only when the gate passes.
- Never commit: `data/raw/`, `data/processed/`, `.venv/`, large binaries other than `assets/`, secrets,
  `Overnight Autonomous AI Coding.txt`, `PROMPT_DEMARRAGE.md`.
- Remote `origin` = `github.com/walidbninho/turbofan-predictive-maintenance` (**private** until T7.2 makes it public).
  Push `main` (and feature branches) only after the verification gate passes.
- Never `git push --force`, never rewrite published history. Never change repo visibility before T7.2.

## 7. Communication
- Write code, docs and commits in English. Report in chat in French, concisely: what was done, metrics, next step.
- Report real numbers from actual runs only. Never fabricate metrics in the README.

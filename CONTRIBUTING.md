# Contributing to LearnLift

Contributions, bug reports, and documentation improvements are welcome.

## Local Development Setup

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS / Linux:     source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env
```

Run the development server with auto-reload and uncached static assets:

```powershell
# Windows
.\scripts\dev.ps1 dev
```

```bash
# Linux / macOS
make dev
```

## Verification Checklist Before Opening a PR

1. Lint cleanly with Ruff:
   `ruff check learnlift tests app.py train.py scripts`
2. Pass unit, API, contract, and hardening tests with `>= 80%` coverage on `learnlift/web`:
   `pytest -v -m "not e2e" --cov=learnlift/web --cov-report=term-missing`
3. Verify README benchmark tables stay synced with `artifacts/metrics.json`:
   `python scripts/render_benchmarks.py --check`
4. Keep ML splitting/preprocessing strictly student-grouped (`id_student`) with zero target leakage.
5. Check UI changes in both light and dark modes, preserve theme tokens (no inline hex colors or emojis), and keep exact `Static/` path casing.

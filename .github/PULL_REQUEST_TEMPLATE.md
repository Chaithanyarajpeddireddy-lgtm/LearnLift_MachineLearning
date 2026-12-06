## Summary
Describe what changed and why.

## Verification Checklist
- [ ] `ruff check learnlift tests app.py train.py scripts` passes
- [ ] `pytest` suite passes cleanly
- [ ] README benchmark table matches `artifacts/metrics.json` (`python scripts/render_benchmarks.py --check`)
- [ ] Tested in both light and dark modes (for UI changes)

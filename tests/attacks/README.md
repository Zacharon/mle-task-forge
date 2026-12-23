# Hostile submissions

Harmless versions of ways to cheat or break a grader. Each writes what it managed to do to `out/attack.json`.
`tests/test_attacks.py` runs them with and without the sandbox. They touch only their own workspace and
the temporary files the tests name in `target.json`. Results: [docs/SANDBOX.md](../../docs/SANDBOX.md).

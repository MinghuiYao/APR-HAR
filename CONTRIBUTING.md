# Contributing

Thank you for helping improve APR-HAR. Small, reviewable changes with explicit
correctness evidence are preferred.

## Development setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
ruff check .
```

## Pull requests

Before opening a pull request:

1. explain the behavior being changed and why it is correct;
2. add or update a regression test for model or layer changes;
3. run `pytest` and `ruff check .`;
4. update public docstrings and the README when an interface changes;
5. avoid committing datasets, checkpoints, generated runs, or credentials.

Changes that affect reported metrics should include the exact dataset protocol,
configuration, seeds, hardware, and before/after results. Do not silently change
defaults used by a published experiment.

## Issues

A useful bug report includes a minimal example, full traceback, input shape,
Python and PyTorch versions, operating system, device, and the commit hash.
Please do not upload private sensor data in an issue.

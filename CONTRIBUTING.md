# Contributing to edgekit

Thanks for helping. edgekit is licensed under Apache 2.0, and contributions are accepted under the same licence.

## Set up

```bash
git clone https://github.com/Atul-Ranjan12/edgekit.git
cd edgekit
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
pytest
ruff check src tests
```

## Ground rules

- **Causality is a tested property.** Indicators are returned unlagged and strategies call `lag()` explicitly. New
  indicators need a test that perturbs future bars and asserts the past does not move.
- **The core stays lean.** `import edgekit` must work with numpy and pandas only. Anything heavier is an optional
  extra, imported inside the function that needs it.
- **Bundled strategies are textbook templates,** there to exercise the engine and the tests. Please do not submit
  tuned parameters or claims of profitability.
- Every new public function gets a docstring and a test. Keep `pytest` and `ruff check` clean.

## Reporting a problem

Open an issue with the smallest code that shows it, what you expected and what happened. For a suspected look-ahead
or accounting bug, a failing test is the most useful report.

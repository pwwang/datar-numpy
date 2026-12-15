# Property tests for datar-numpy

This directory contains Hypothesis property tests that encode general invariants
restored by the historical bug fixes listed in `mapping.json` (details in `MAPPING.md`).

Run the suite from the repository root:

    /home/pwwang/github/datar-numpy/.venv/bin/python -m pytest tests/property -p no:cacheprovider -o addopts="" -q

The tests are offline and deterministic. Every `@given` test is decorated with
`@settings(max_examples=50, deadline=None, database=None)` and draws varied
inputs (empty/unicode values, nulls, duplicates, mixed numeric/bool/string data).
`NEW_BUGS.md` records additional edge-case defects observed in the current code.

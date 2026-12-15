# Mapping: datar-numpy historical fixes -> property tests

- Repo: datar-numpy
- Branch: property-tests
- Base: origin/master
- Test command: `/home/pwwang/github/datar-numpy/.venv/bin/python -m pytest tests/property -p no:cacheprovider -o addopts="" -q`
- Test count: 26
- Commits mapped: 29 / 35

## Per-test invariants

### `tests/property/test_invariants.py::test_seq_length_out_reaches_to`

- **Invariant:** For any endpoints and length_out >= 2, seq(from, to, length_out=n) returns n evenly spaced values whose endpoints are from and to, with degenerate cases n=1 and n<=0 matching R.
- **Primary fix:** `434b9ef8840bf3d27ba5b7cb680d91b3e40e15ef`
- **Pre-fix buggy behaviour the test should expose:** seq(from, to, length_out=n) divided the interval by n instead of n-1, so the result never reached `to` (e.g. seq(1, 5, length_out=3) -> 1, 2.33, 3.67 vs R's 1, 3, 5).
- **Related commits:** `434b9ef8840bf3d27ba5b7cb680d91b3e40e15ef`

### `tests/property/test_invariants.py::test_numpy_version_parses_prerelease_and_short`

- **Invariant:** numpy_version() parses the leading numeric components of an arbitrary version string, including pre-release, local and short forms, into a 3-integer Version without raising.
- **Primary fix:** `32d7d0cdddef0926f5abb13f0d85919dbfa5b1fb`
- **Pre-fix buggy behaviour the test should expose:** numpy_version() used int() on each of the first three dot components, raising ValueError on strings like 2.3.0rc1/2.0.0+local and TypeError on a short version like 2.1.
- **Related commits:** `32d7d0cdddef0926f5abb13f0d85919dbfa5b1fb`

### `tests/property/test_invariants.py::test_as_date_default_origin_is_r_epoch`

- **Invariant:** as_date applied to an integer day offset uses R's default origin 1970-01-01 (or an explicit origin) plus that many days.
- **Primary fix:** `313f694164c45176a0b9b1fe281920591f6db169`
- **Pre-fix buggy behaviour the test should expose:** The default origin was one day before R's epoch, so as_date(0) returned 1969-12-31 instead of 1970-01-01 and every integer date was shifted by one day.
- **Related commits:** `313f694164c45176a0b9b1fe281920591f6db169`

### `tests/property/test_invariants.py::test_cov_na_rm_drops_incomplete_pairs`

- **Invariant:** cov(x, y, na_rm=True) equals the covariance of the pairwise-complete observations and returns NaN when no complete pair exists.
- **Primary fix:** `331a986614b418abb438b2d2f65c89b776714b15`
- **Pre-fix buggy behaviour the test should expose:** cov ignored na_rm entirely, so any NA in x or y propagated into np.cov and produced NaN instead of dropping incomplete pairs.
- **Related commits:** `331a986614b418abb438b2d2f65c89b776714b15`

### `tests/property/test_invariants.py::test_pmax_pmin_all_na_silent`

- **Invariant:** pmax and pmin with na_rm=True treat NaN as missing and return NaN silently for all-NA slices without RuntimeWarning.
- **Primary fix:** `3c7a73c7655571a753190459538aec59990c3d8f`
- **Pre-fix buggy behaviour the test should expose:** pmax/pmin with na_rm=True called np.nanmax/np.nanmin without suppressing warnings, so all-NA slices emitted numpy's All-NaN slice RuntimeWarning.
- **Related commits:** `3c7a73c7655571a753190459538aec59990c3d8f`

### `tests/property/test_invariants.py::test_signif_zeros_are_silent_and_consistent`

- **Invariant:** signif returns zero unchanged and handles scalar or array inputs containing zeros without warnings, agreeing elementwise between scalar and array forms.
- **Primary fix:** `68481954ab5b4ad834479770ed5d29520d5110b9`
- **Pre-fix buggy behaviour the test should expose:** signif emitted divide-by-zero/invalid warnings for arrays containing zeros; earlier revisions also crashed on scalar 0 and applied `x == 0` to non-scalar x.
- **Related commits:** `c3d5399df235581c3f909b27240508582a3fe154`, `a4da383ed4285cd09bc03eb3ed4a5eb1cdbcb298`, `68481954ab5b4ad834479770ed5d29520d5110b9`

### `tests/property/test_invariants.py::test_which_min_max_ignore_na`

- **Invariant:** which_min and which_max ignore NA elements and return the index of the first extremum among non-NA values.
- **Primary fix:** `a7affe443a1ddc91203774e1716b33db366c5979`
- **Pre-fix buggy behaviour the test should expose:** which_min/which_max used np.argmin/np.argmax, so an NA element could be selected as the extremum instead of being ignored.
- **Related commits:** `a7affe443a1ddc91203774e1716b33db366c5979`

### `tests/property/test_invariants.py::test_which_excludes_na`

- **Invariant:** which returns only indices whose non-NA elements are truthy, treating NA as false.
- **Primary fix:** `12268fc3820f28f953b330a1468672d222bb0d70`
- **Pre-fix buggy behaviour the test should expose:** which counted NA elements as TRUE because NaN is truthy in a boolean context instead of treating them as false.
- **Related commits:** `12268fc3820f28f953b330a1468672d222bb0d70`

### `tests/property/test_invariants.py::test_strtoi_empty_and_roundtrip`

- **Invariant:** strtoi converts integer strings back to their integer values and returns an empty integer result for empty input.
- **Primary fix:** `a1548d931f7067cfc252ba31cf9c7d0d61af754b`
- **Pre-fix buggy behaviour the test should expose:** strtoi failed on empty input because np.vectorize had no explicit otypes to infer an output dtype from zero elements.
- **Related commits:** `a1548d931f7067cfc252ba31cf9c7d0d61af754b`

### `tests/property/test_invariants.py::test_nchar_empty_and_length_contract`

- **Invariant:** nchar returns empty output for empty input and its chars/bytes lengths match character count and UTF-8 byte length.
- **Primary fix:** `aa7831dfc98ab364c92035ea4c722ce4085abfd5`
- **Pre-fix buggy behaviour the test should expose:** nchar failed on empty input because the vectorized scalar helper could not infer an output dtype for a zero-length input.
- **Related commits:** `aa7831dfc98ab364c92035ea4c722ce4085abfd5`

### `tests/property/test_invariants.py::test_strsplit_scalar_returns_length_one_list`

- **Invariant:** strsplit on a scalar string and scalar separator returns a length-1 container holding the split parts, agreeing with vector input.
- **Primary fix:** `a8d1890cc74f5b260c11d36cdd45c499cee1c705`
- **Pre-fix buggy behaviour the test should expose:** strsplit returned a 2-D array for a scalar string instead of a length-1 object array containing one list of parts.
- **Related commits:** `a8d1890cc74f5b260c11d36cdd45c499cee1c705`

### `tests/property/test_invariants.py::test_grep_warning_uses_its_own_name`

- **Invariant:** grep warns about extra pattern arguments under its own name 'grep', distinct from 'grepl'.
- **Primary fix:** `7700d5eb1da9e9a4b1e8cbb98bb57bcc1668b15d`
- **Pre-fix buggy behaviour the test should expose:** grep's multiple-pattern warning named the function as 'grepl' instead of 'grep'.
- **Related commits:** `7700d5eb1da9e9a4b1e8cbb98bb57bcc1668b15d`

### `tests/property/test_invariants.py::test_nchar_keep_na_none_depends_on_type`

- **Invariant:** nchar with keep_na=None behaves as keep_na=(type_ != 'width') for every count type.
- **Primary fix:** `4129ed79e89d2f84456bcfb77dca55c7de1c6f1f`
- **Pre-fix buggy behaviour the test should expose:** When keep_na was None, nchar referenced an undefined variable `type` rather than the `type_` argument (and ignored the count type).
- **Related commits:** `4129ed79e89d2f84456bcfb77dca55c7de1c6f1f`

### `tests/property/test_invariants.py::test_chartr_is_simultaneous`

- **Invariant:** chartr translates characters simultaneously rather than sequentially, matching a single translation table for arbitrary overlapping old/new strings.
- **Primary fix:** `3bcf54acbfaa1ef3f86c118e750cff22b5e860f2`
- **Pre-fix buggy behaviour the test should expose:** chartr performed replacements sequentially, so overlapping translations corrupted each other (e.g. swapping a<->b translated 'ab' to 'aa' instead of 'ba').
- **Related commits:** `3bcf54acbfaa1ef3f86c118e750cff22b5e860f2`

### `tests/property/test_invariants.py::test_is_integer_numeric_reject_bools`

- **Invariant:** is_integer and is_numeric reject booleans (scalar and array) while accepting integers/numbers and keeping logicals logical.
- **Primary fix:** `e590409a8a464e17f5a24b286f46a0eaa0e89406`
- **Pre-fix buggy behaviour the test should expose:** is_integer and is_numeric treated booleans as numbers because Python bool subclasses int/Number, so is_integer(True) and is_numeric(True) were true.
- **Related commits:** `e590409a8a464e17f5a24b286f46a0eaa0e89406`

### `tests/property/test_invariants.py::test_is_true_only_accepts_boolean_true`

- **Invariant:** is_true is true only for the boolean true value (and 0-d boolean arrays), not numeric 1 equivalents.
- **Primary fix:** `cf09d0eeec402ce6c795736a3229e4a586a6d3af`
- **Pre-fix buggy behaviour the test should expose:** is_true used a loose numeric/equality check that treated 1, 1.0 and 0-d numeric arrays containing 1 as TRUE.
- **Related commits:** `cf09d0eeec402ce6c795736a3229e4a586a6d3af`

### `tests/property/test_invariants.py::test_is_false_only_accepts_boolean_false`

- **Invariant:** is_false is true only for the boolean false value (and 0-d boolean arrays), not numeric 0 equivalents.
- **Primary fix:** `877d3970cb5125cbe49876fabe269306aaef2549`
- **Pre-fix buggy behaviour the test should expose:** is_false used a loose numeric/equality check that treated 0, 0.0 and 0-d numeric arrays containing 0 as FALSE.
- **Related commits:** `877d3970cb5125cbe49876fabe269306aaef2549`

### `tests/property/test_invariants.py::test_duplicated_treats_nulls_as_equal`

- **Invariant:** duplicated treats all NA elements (None and NaN) as equal to each other in both forward and from_last directions.
- **Primary fix:** `d7887e237477d629815b3e15d0b3b8cae3edf16e`
- **Pre-fix buggy behaviour the test should expose:** duplicated relied on set membership and NaN != NaN, so repeated NA elements were missed and marked non-duplicated.
- **Related commits:** `d7887e237477d629815b3e15d0b3b8cae3edf16e`

### `tests/property/test_invariants.py::test_tail_and_head_with_zero`

- **Invariant:** tail(x, n) and head(x, n) with n=0 return empty results and otherwise select the expected prefix/suffix elements.
- **Primary fix:** `45c4ffa719fec9faed598685768a49645d4e9dd4`
- **Pre-fix buggy behaviour the test should expose:** tail used x[-n:], and in Python x[-0:] returns the whole vector, so tail(x, 0) returned x instead of an empty vector.
- **Related commits:** `45c4ffa719fec9faed598685768a49645d4e9dd4`

### `tests/property/test_invariants.py::test_rank_ties_first_is_ordinal_stable`

- **Invariant:** rank with ties_method='first' assigns stable 1-based ordinal ranks in input order for tied values.
- **Primary fix:** `3d14f7498f7939f864159af0a6bb25b693e78014`
- **Pre-fix buggy behaviour the test should expose:** rank passed ties_method='first' straight to scipy rankdata without mapping R's 'first' to scipy's 'ordinal', so it failed.
- **Related commits:** `3d14f7498f7939f864159af0a6bb25b693e78014`

### `tests/property/test_invariants.py::test_order_object_nulls_na_last_and_decreasing`

- **Invariant:** order and sort handle object arrays containing nulls, place nulls according to na_last, sort non-nulls in the requested direction and agree with each other.
- **Primary fix:** `66c4d52d6262d127ab6431bd4097b2fd7711b53a`
- **Pre-fix buggy behaviour the test should expose:** order called np.argsort on the whole array, which raised TypeError on object arrays mixing nulls (None/NaN) with strings or numbers.
- **Related commits:** `66c4d52d6262d127ab6431bd4097b2fd7711b53a`

### `tests/property/test_invariants.py::test_match_returns_first_table_index`

- **Invariant:** match returns the first index of a value in a table with duplicate entries and nomatch when absent.
- **Primary fix:** `b6332dccb565491e7375c8ff938ed93198b61dd7`
- **Pre-fix buggy behaviour the test should expose:** match sorted the table with an unstable argsort, so a value duplicated in the table could resolve to a later rather than the first index.
- **Related commits:** `b6332dccb565491e7375c8ff938ed93198b61dd7`

### `tests/property/test_invariants.py::test_quantile_accepts_method_name_passthrough`

- **Invariant:** quantile accepts a numpy method name such as 'linear' directly and agrees with the corresponding R type value.
- **Primary fix:** `40d085d85c73d85585f10da988b873887dc14032`
- **Pre-fix buggy behaviour the test should expose:** quantile looked up type_ with methods[type_], raising KeyError instead of passing through unknown/method-name values via methods.get.
- **Related commits:** `40d085d85c73d85585f10da988b873887dc14032`

### `tests/property/test_invariants.py::test_as_integer_truncates_toward_zero`

- **Invariant:** as_integer truncates finite floats toward zero for both scalars and arrays rather than flooring negatives.
- **Primary fix:** `ac15e003c96dfdac6e864c8fe98cffd9c5ab02b9`
- **Pre-fix buggy behaviour the test should expose:** The interim floor-based as_integer floored float inputs, so negative values such as -1.7 became -2 instead of -1; ac15e003 removed the floor to restore truncation toward zero.
- **Related commits:** `3817d221211660356ed37111c2f72455253f97b8`, `ac15e003c96dfdac6e864c8fe98cffd9c5ab02b9`

### `tests/property/test_invariants.py::test_string_functions_coerce_non_string_inputs`

- **Invariant:** String functions toupper, tolower, trimws, chartr, startswith and endswith coerce non-string scalar/array inputs to strings.
- **Primary fix:** `90eba0840269a8f4ec80d0645b4735e9f8031955`
- **Pre-fix buggy behaviour the test should expose:** These np.char-based helpers were called on raw inputs without make_array(x, dtype=str), so numeric arrays raised string-operation TypeError.
- **Related commits:** `90eba0840269a8f4ec80d0645b4735e9f8031955`

### `tests/property/test_invariants.py::test_setdiff_preserves_first_occurrence_order`

- **Invariant:** setdiff preserves the order of first appearance in x, removes duplicates and drops elements present in y.
- **Primary fix:** `866b3db2b33006e5b9fb9f16405d85972a1e35b2`
- **Pre-fix buggy behaviour the test should expose:** setdiff delegated to np.setdiff1d, which returns sorted unique values and therefore lost the input order of first appearance.
- **Related commits:** `866b3db2b33006e5b9fb9f16405d85972a1e35b2`

## Per-commit table

| SHA | Date | Module | Subject | Test nodeid or reason |
| --- | --- | --- | --- | --- |
| `b53ca56ba247417c282b88b64f0e1f497c2de6d0` | 2026-12-01 | `-` | fix(ci): make the matrix an explicit list so both numpy pins run | CI workflow only - no runtime code change |
| `17f1e02f562e3a505c265ba2024a58c0bfd34706` | 2026-12-01 | `-` | fix(lock): refresh python-simpleconf so Python 3.14 can install | lockfile only - no runtime code change |
| `434b9ef8840bf3d27ba5b7cb680d91b3e40e15ef` | 2026-12-01 | `datar_numpy/api/seq.py` | fix(seq): align length_out with R | `tests/property/test_invariants.py::test_seq_length_out_reaches_to` |
| `32d7d0cdddef0926f5abb13f0d85919dbfa5b1fb` | 2026-12-01 | `datar_numpy/utils.py` | fix: numpy_version() crashes on pre-release and local version strings | `tests/property/test_invariants.py::test_numpy_version_parses_prerelease_and_short` |
| `b11cc8f5325d82b44ab8cea72062c52fc7bac762` | 2026-12-01 | `-` | test: add regression tests for the audit fixes | tests only - no runtime code change |
| `313f694164c45176a0b9b1fe281920591f6db169` | 2026-12-01 | `datar_numpy/api/date.py` | fix: as_date uses a default origin one day before R's | `tests/property/test_invariants.py::test_as_date_default_origin_is_r_epoch` |
| `331a986614b418abb438b2d2f65c89b776714b15` | 2026-12-01 | `datar_numpy/api/arithm.py` | fix: cov ignores na_rm | `tests/property/test_invariants.py::test_cov_na_rm_drops_incomplete_pairs` |
| `3c7a73c7655571a753190459538aec59990c3d8f` | 2026-12-01 | `datar_numpy/api/arithm.py` | fix: pmax and pmin warn on all-NA slices | `tests/property/test_invariants.py::test_pmax_pmin_all_na_silent` |
| `68481954ab5b4ad834479770ed5d29520d5110b9` | 2026-12-01 | `datar_numpy/api/arithm.py` | fix: signif emits warnings for arrays containing zeros | `tests/property/test_invariants.py::test_signif_zeros_are_silent_and_consistent` |
| `a7affe443a1ddc91203774e1716b33db366c5979` | 2026-12-01 | `datar_numpy/api/which.py` | fix: which_min and which_max do not ignore NAs | `tests/property/test_invariants.py::test_which_min_max_ignore_na` |
| `12268fc3820f28f953b330a1468672d222bb0d70` | 2026-12-01 | `datar_numpy/api/which.py` | fix: which counts NA as TRUE | `tests/property/test_invariants.py::test_which_excludes_na` |
| `a1548d931f7067cfc252ba31cf9c7d0d61af754b` | 2026-12-01 | `datar_numpy/api/string.py` | fix: strtoi fails on empty input | `tests/property/test_invariants.py::test_strtoi_empty_and_roundtrip` |
| `aa7831dfc98ab364c92035ea4c722ce4085abfd5` | 2026-12-01 | `datar_numpy/api/string.py` | fix: nchar fails on empty input | `tests/property/test_invariants.py::test_nchar_empty_and_length_contract` |
| `a8d1890cc74f5b260c11d36cdd45c499cee1c705` | 2026-12-01 | `datar_numpy/api/string.py` | fix: strsplit returns a 2-D array for a scalar string | `tests/property/test_invariants.py::test_strsplit_scalar_returns_length_one_list` |
| `7700d5eb1da9e9a4b1e8cbb98bb57bcc1668b15d` | 2026-12-01 | `datar_numpy/api/string.py` | fix: grep warns as grepl | `tests/property/test_invariants.py::test_grep_warning_uses_its_own_name` |
| `4129ed79e89d2f84456bcfb77dca55c7de1c6f1f` | 2026-12-01 | `datar_numpy/api/string.py` | fix: nchar ignores type_ when keep_na is None | `tests/property/test_invariants.py::test_nchar_keep_na_none_depends_on_type` |
| `3bcf54acbfaa1ef3f86c118e750cff22b5e860f2` | 2026-12-01 | `datar_numpy/api/string.py` | fix: chartr replaces characters sequentially, corrupting overlaps | `tests/property/test_invariants.py::test_chartr_is_simultaneous` |
| `e590409a8a464e17f5a24b286f46a0eaa0e89406` | 2026-12-01 | `datar_numpy/api/asis.py` | fix: is_integer and is_numeric treat bools as numbers | `tests/property/test_invariants.py::test_is_integer_numeric_reject_bools` |
| `cf09d0eeec402ce6c795736a3229e4a586a6d3af` | 2026-12-01 | `datar_numpy/api/asis.py` | fix: is_true treats 1 as TRUE | `tests/property/test_invariants.py::test_is_true_only_accepts_boolean_true` |
| `877d3970cb5125cbe49876fabe269306aaef2549` | 2026-12-01 | `datar_numpy/api/asis.py` | fix: is_false treats 0 as FALSE | `tests/property/test_invariants.py::test_is_false_only_accepts_boolean_false` |
| `d7887e237477d629815b3e15d0b3b8cae3edf16e` | 2026-12-01 | `datar_numpy/api/sets.py` | fix: duplicated misses NA elements | `tests/property/test_invariants.py::test_duplicated_treats_nulls_as_equal` |
| `45c4ffa719fec9faed598685768a49645d4e9dd4` | 2026-12-01 | `datar_numpy/api/sets.py` | fix: tail returns the whole vector when n is 0 | `tests/property/test_invariants.py::test_tail_and_head_with_zero` |
| `3d14f7498f7939f864159af0a6bb25b693e78014` | 2026-12-01 | `datar_numpy/api/seq.py` | fix: rank fails with ties_method="first" | `tests/property/test_invariants.py::test_rank_ties_first_is_ordinal_stable` |
| `66c4d52d6262d127ab6431bd4097b2fd7711b53a` | 2026-12-01 | `datar_numpy/api/seq.py` | fix: order fails on object arrays with nulls | `tests/property/test_invariants.py::test_order_object_nulls_na_last_and_decreasing` |
| `b6332dccb565491e7375c8ff938ed93198b61dd7` | 2026-12-01 | `datar_numpy/api/seq.py` | fix: match returns a non-first index for duplicated table entries | `tests/property/test_invariants.py::test_match_returns_first_table_index` |
| `60e8ca49c684cc9a3d3fe09474d760cbb34a0bf9` | 2026-04-15 | `datar_numpy/utils.py` | fix: update make_array function signature to allow None as dtype | typing-only annotation change - no runtime behavior change |
| `a4da383ed4285cd09bc03eb3ed4a5eb1cdbcb298` | 2024-02-08 | `datar_numpy/api/arithm.py` | fix: fix when x is not scalar for signif (#201) | `tests/property/test_invariants.py::test_signif_zeros_are_silent_and_consistent` |
| `c3d5399df235581c3f909b27240508582a3fe154` | 2024-02-05 | `datar_numpy/api/arithm.py` | fix: signif function crashes with 0 (pwwang/datar#201) | `tests/property/test_invariants.py::test_signif_zeros_are_silent_and_consistent` |
| `ac15e003c96dfdac6e864c8fe98cffd9c5ab02b9` | 2022-12-02 | `datar_numpy/api/asis.py` | Fix as_integer on floats | `tests/property/test_invariants.py::test_as_integer_truncates_toward_zero` |
| `3817d221211660356ed37111c2f72455253f97b8` | 2022-12-02 | `datar_numpy/api/asis.py` | Fix as_integer on floats | `tests/property/test_invariants.py::test_as_integer_truncates_toward_zero` |
| `c96bbd513eb9f4d88716992ae39b9f95926d6c1d` | 2022-12-01 | `-` | Fix CI | CI workflow only - no runtime code change |
| `40d085d85c73d85585f10da988b873887dc14032` | 2022-12-01 | `datar_numpy/api/arithm.py` | Fix quantile | `tests/property/test_invariants.py::test_quantile_accepts_method_name_passthrough` |
| `8dafc8964913d164fd8c543e5179f3ee6415fabf` | 2022-12-01 | `-` | Fix CI by adding scipy | CI workflow only - no runtime code change |
| `90eba0840269a8f4ec80d0645b4735e9f8031955` | 2022-11-29 | `datar_numpy/api/string.py` | Fixes for datar-pandas | `tests/property/test_invariants.py::test_string_functions_coerce_non_string_inputs` |
| `866b3db2b33006e5b9fb9f16405d85972a1e35b2` | 2022-11-02 | `datar_numpy/api/sets.py` | Fix is_null and setdiff | `tests/property/test_invariants.py::test_setdiff_preserves_first_occurrence_order` |

## New bugs discovered

While writing these tests a bug in the current code was found and is documented with a minimal reproducer in `tests/property/NEW_BUGS.md`; library code was not patched here:

- 1. `match(x, [])` raises `IndexError` instead of returning `nomatch`

## Pre-fix verification (parent run)

Each test's `pre_fix_commit` was checked out in a temporary git worktree, `tests/property/` was copied there, and the test was run with the repository venv (`PYTHONPATH=<worktree>`). "failed" = an assertion failed on pre-fix code; "errored" = collection/import error because a symbol or API used by the test did not exist yet at the pre-fix commit. Raw results: `tests/property/verification.json`.

| test nodeid | pre-fix commit | result at pre-fix | observed |
|---|---|---|---|
| `tests/property/test_invariants.py::test_seq_length_out_reaches_to` | `32d7d0cdddef0926f5abb13f0d85919dbfa5b1fb` | failed (assertion) at pre-fix | 1 failed in 0.46s |
| `tests/property/test_invariants.py::test_numpy_version_parses_prerelease_and_short` | `f39f99925a3818101e97d221d4e2a27be9562eff` | failed (assertion) at pre-fix | 1 failed in 1.00s |
| `tests/property/test_invariants.py::test_as_date_default_origin_is_r_epoch` | `331a986614b418abb438b2d2f65c89b776714b15` | failed (assertion) at pre-fix | E       origin=None, |
| `tests/property/test_invariants.py::test_cov_na_rm_drops_incomplete_pairs` | `3c7a73c7655571a753190459538aec59990c3d8f` | failed (assertion) at pre-fix | 1 failed in 1.46s |
| `tests/property/test_invariants.py::test_pmax_pmin_all_na_silent` | `68481954ab5b4ad834479770ed5d29520d5110b9` | failed (assertion) at pre-fix | E   ) |
| `tests/property/test_invariants.py::test_signif_zeros_are_silent_and_consistent` | `a7affe443a1ddc91203774e1716b33db366c5979` | failed (assertion) at pre-fix | E   RuntimeWarning: divide by zero encountered in log10 |
| `tests/property/test_invariants.py::test_which_min_max_ignore_na` | `12268fc3820f28f953b330a1468672d222bb0d70` | failed (assertion) at pre-fix | assert which_min(arr) == exp_min |
| `tests/property/test_invariants.py::test_which_excludes_na` | `a1548d931f7067cfc252ba31cf9c7d0d61af754b` | failed (assertion) at pre-fix | E     Left contains one more item: np.int64(0) |
| `tests/property/test_invariants.py::test_strtoi_empty_and_roundtrip` | `aa7831dfc98ab364c92035ea4c722ce4085abfd5` | failed (assertion) at pre-fix | raise ValueError('cannot call `vectorize` on size 0 inputs ' |
| `tests/property/test_invariants.py::test_nchar_empty_and_length_contract` | `a8d1890cc74f5b260c11d36cdd45c499cee1c705` | failed (assertion) at pre-fix | raise ValueError('cannot call `vectorize` on size 0 inputs ' |
| `tests/property/test_invariants.py::test_strsplit_scalar_returns_length_one_list` | `7700d5eb1da9e9a4b1e8cbb98bb57bcc1668b15d` | failed (assertion) at pre-fix | E     Left contains one more item: 1 |
| `tests/property/test_invariants.py::test_grep_warning_uses_its_own_name` | `4129ed79e89d2f84456bcfb77dca55c7de1c6f1f` | failed (assertion) at pre-fix | 1 failed in 0.51s |
| `tests/property/test_invariants.py::test_nchar_keep_na_none_depends_on_type` | `3bcf54acbfaa1ef3f86c118e750cff22b5e860f2` | failed (assertion) at pre-fix | E       x=None, |
| `tests/property/test_invariants.py::test_chartr_is_simultaneous` | `e590409a8a464e17f5a24b286f46a0eaa0e89406` | failed (assertion) at pre-fix | E   (note: 1 other explicit example also failed with this error; use Verbosity.verbose to view) |
| `tests/property/test_invariants.py::test_is_integer_numeric_reject_bools` | `cf09d0eeec402ce6c795736a3229e4a586a6d3af` | failed (assertion) at pre-fix | E   Failing test case: test_is_integer_numeric_reject_bools( |
| `tests/property/test_invariants.py::test_is_true_only_accepts_boolean_true` | `877d3970cb5125cbe49876fabe269306aaef2549` | failed (assertion) at pre-fix | 1 failed in 0.98s |
| `tests/property/test_invariants.py::test_is_false_only_accepts_boolean_false` | `d7887e237477d629815b3e15d0b3b8cae3edf16e` | failed (assertion) at pre-fix | 1 failed in 1.10s |
| `tests/property/test_invariants.py::test_duplicated_treats_nulls_as_equal` | `45c4ffa719fec9faed598685768a49645d4e9dd4` | failed (assertion) at pre-fix | E     At index 1 diff: np.False_ != True |
| `tests/property/test_invariants.py::test_tail_and_head_with_zero` | `3d14f7498f7939f864159af0a6bb25b693e78014` | failed (assertion) at pre-fix | E     Left contains one more item: np.int64(0) |
| `tests/property/test_invariants.py::test_rank_ties_first_is_ordinal_stable` | `66c4d52d6262d127ab6431bd4097b2fd7711b53a` | failed (assertion) at pre-fix | raise ValueError(f'unknown method "{method}"') |
| `tests/property/test_invariants.py::test_order_object_nulls_na_last_and_decreasing` | `b6332dccb565491e7375c8ff938ed93198b61dd7` | failed (assertion) at pre-fix | 1 failed in 0.57s |
| `tests/property/test_invariants.py::test_match_returns_first_table_index` | `55edeb643297fe90a0965d15e0ff8c569dd7bc43` | failed (assertion) at pre-fix | E   ) |
| `tests/property/test_invariants.py::test_quantile_accepts_method_name_passthrough` | `7010d4653941a558dd584465ed24ff339e9a87c3` | failed (assertion) at pre-fix | E   KeyError: 'linear' |
| `tests/property/test_invariants.py::test_as_integer_truncates_toward_zero` | `3817d221211660356ed37111c2f72455253f97b8` | failed (assertion) at pre-fix | E   AttributeError: module 'numpy' has no attribute 'VisibleDeprecationWarning' |
| `tests/property/test_invariants.py::test_string_functions_coerce_non_string_inputs` | `528c9a0af53875ce99aea06afa8fdc475298f367` | errored at pre-fix | E   ImportError: cannot import name 'numpy_version' from 'datar_numpy.utils' (/home/pwwang/github/.opt-run/property/prefix/datar-numpy-528c9a0af5/datar_numpy/ut |
| `tests/property/test_invariants.py::test_setdiff_preserves_first_occurrence_order` | `607a31025c89bc2c754557b2bf230ecc0ba6ff30` | errored at pre-fix | raise ResultError(err_msg) from exc |

Summary: 26 mapped tests; errored: 2, failed (assertion): 24.

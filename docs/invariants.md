# Implicit invariants — `datar-numpy`

Scope: `datar-numpy` scalar/NA helpers and dimension slicing shared by datar backends. Both flatten_slice and scalar is_null have counterexamples.

Status legend: **proven** = step-by-step argument from cited lines (plus tests where noted); **argued-only** = argued from cited lines and/or a bounded hypothesis search, not a proof; **counterexample found** = minimized failing case saved as an `xfail` test in `tests/test_invariants.py`; **unverified** = not established.

| ID | Invariant | Location | Status | Opt-relevant | Evidence |
|----|-----------|----------|--------|--------------|----------|
| INV-1 | `flatten_slice` treats equivalent Python slices identically: `slice(a,b)` and `slice(a,b,1)` produce the same indices | `datar_numpy/utils.py:116-122` | counterexample found | No | Argument: `stop += 1` happens only when `x.step == 1` (120-121); with `step is None` the `np.arange(start, stop, None)` path lacks the increment. `flatten_slice(slice(0,3)) == [0,1,2]` vs `flatten_slice(slice(0,3,1)) == [0,1,2,3]`. Minimized `xfail` test `test_flatten_slice_default_vs_explicit_step_one`. |
| INV-2 | `is_null(x)` returns a Python `bool` for scalar input and a boolean ndarray of the same shape for array input | `datar_numpy/utils.py:67-85` | counterexample found | No | Argument: the non-numeric fallback returns `np.vectorize(..., [bool])(x)` (85), which yields a 0-d ndarray for scalar `None`/`'abc'`, not a Python bool as the signature/docstring says. Minimized `xfail` test `test_is_null_scalar_returns_bool`; array case passes (`is_null([1, None]) -> array([False, True])`). |
| INV-3 | `make_array` preserves NA values when mixing strings with NaN by falling back to `dtype=object` | `datar_numpy/utils.py:88-113` | proven | No | Argument: after `np.array(x, dtype=dtype)` (98) with no explicit dtype, `na_mask = is_null(x)` (106); if any NA and dtype kind is unicode `'U'`, rebuilds with `dtype=object` (107-112). Passing hypothesis test `test_make_array_preserves_nan_with_strings` (100 examples). |
| INV-4 | `numpy_version()` returns a 3-tuple-comparable `Version` for pre-release/local/short version strings | `datar_numpy/utils.py:19-39` | proven | No | Argument: leading digit prefix of each of the first three dot components is parsed (28-36), missing parts padded with zeros (38); `Version` is a namedtuple of three ints (16). Deterministic test `test_numpy_version_comparable`. |

## Details
### INV-1
- Invariant: `flatten_slice` treats equivalent Python slices identically: `slice(a,b)` and `slice(a,b,1)` produce the same indices
- Location: `datar_numpy/utils.py:116-122`
- Status: **counterexample found**
- Optimization relevance: No
- Evidence: Argument: `stop += 1` happens only when `x.step == 1` (120-121); with `step is None` the `np.arange(start, stop, None)` path lacks the increment. `flatten_slice(slice(0,3)) == [0,1,2]` vs `flatten_slice(slice(0,3,1)) == [0,1,2,3]`. Minimized `xfail` test `test_flatten_slice_default_vs_explicit_step_one`.

### INV-2
- Invariant: `is_null(x)` returns a Python `bool` for scalar input and a boolean ndarray of the same shape for array input
- Location: `datar_numpy/utils.py:67-85`
- Status: **counterexample found**
- Optimization relevance: No
- Evidence: Argument: the non-numeric fallback returns `np.vectorize(..., [bool])(x)` (85), which yields a 0-d ndarray for scalar `None`/`'abc'`, not a Python bool as the signature/docstring says. Minimized `xfail` test `test_is_null_scalar_returns_bool`; array case passes (`is_null([1, None]) -> array([False, True])`).

### INV-3
- Invariant: `make_array` preserves NA values when mixing strings with NaN by falling back to `dtype=object`
- Location: `datar_numpy/utils.py:88-113`
- Status: **proven**
- Optimization relevance: No
- Evidence: Argument: after `np.array(x, dtype=dtype)` (98) with no explicit dtype, `na_mask = is_null(x)` (106); if any NA and dtype kind is unicode `'U'`, rebuilds with `dtype=object` (107-112). Passing hypothesis test `test_make_array_preserves_nan_with_strings` (100 examples).

### INV-4
- Invariant: `numpy_version()` returns a 3-tuple-comparable `Version` for pre-release/local/short version strings
- Location: `datar_numpy/utils.py:19-39`
- Status: **proven**
- Optimization relevance: No
- Evidence: Argument: leading digit prefix of each of the first three dot components is parsed (28-36), missing parts padded with zeros (38); `Version` is a namedtuple of three ints (16). Deterministic test `test_numpy_version_comparable`.

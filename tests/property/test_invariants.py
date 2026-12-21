import datetime
import logging
import math
import warnings

import numpy as np
import pytest
from hypothesis import assume, example, given, settings, strategies as st

from datar.base import (
    as_date,
    as_integer,
    chartr,
    cov,
    duplicated,
    endswith,
    grep,
    grepl,
    head,
    is_false,
    is_integer,
    is_logical,
    is_numeric,
    is_true,
    match,
    nchar,
    order,
    pmax,
    pmin,
    quantile,
    rank,
    seq,
    setdiff,
    signif,
    sort,
    startswith,
    strsplit,
    strtoi,
    tail,
    tolower,
    toupper,
    trimws,
    which,
    which_max,
    which_min,
)
from datar_numpy.utils import numpy_version

PROP = settings(max_examples=50, deadline=None, database=None)


def _missing(v):
    return v is None or (isinstance(v, float) and math.isnan(v))


class _ListHandler(logging.Handler):
    def __init__(self):
        super().__init__()
        self.messages = []

    def emit(self, record):
        self.messages.append(record.getMessage())


def _capture_logging(fn):
    root = logging.getLogger()
    handler = _ListHandler()
    old_level = root.level
    root.addHandler(handler)
    root.setLevel(logging.WARNING)
    try:
        fn()
    finally:
        root.removeHandler(handler)
        root.setLevel(old_level)
    return "\n".join(handler.messages)


# ---- seq ----------------------------------------------------------------
@given(
    st.integers(-20, 20),
    st.integers(-20, 20),
    st.integers(-2, 8),
)
@PROP
def test_seq_length_out_reaches_to(from_, to, n):
    out = seq(from_, to, length_out=n)
    if n <= 0:
        assert len(out) == 0
    elif n == 1:
        np.testing.assert_array_equal(out, [from_])
    else:
        assert len(out) == n
        np.testing.assert_allclose(out[0], from_)
        np.testing.assert_allclose(out[-1], to)
        step = (to - from_) / (n - 1)
        np.testing.assert_allclose(np.diff(out), np.full(n - 1, step))


# ---- numpy_version ------------------------------------------------------
_SUFFIX = st.sampled_from(["", "rc1", "a2", "+local", "b", "dev1", "post2"])


@given(
    st.integers(0, 20),
    st.integers(0, 20),
    st.integers(0, 20),
    _SUFFIX,
    _SUFFIX,
    _SUFFIX,
    st.booleans(),
)
@PROP
def test_numpy_version_parses_prerelease_and_short(
    a, b, c, s0, s1, s2, short
):
    if short:
        version = f"{a}{s0}.{b}{s1}"
        expected = (a, b, 0)
    else:
        version = f"{a}{s0}.{b}{s1}.{c}{s2}"
        expected = (a, b, c)

    old = np.__version__
    try:
        np.__version__ = version
        numpy_version.cache_clear()
        got = numpy_version()
    finally:
        np.__version__ = old
        numpy_version.cache_clear()
    assert tuple(got) == expected


# ---- as_date ------------------------------------------------------------
@given(
    st.integers(-20000, 20000),
    st.sampled_from([None, datetime.date(2000, 1, 1)]),
)
@PROP
def test_as_date_default_origin_is_r_epoch(days, origin):
    expected_base = (
        datetime.date(1970, 1, 1) if origin is None else origin
    )
    assert as_date(days, origin=origin) == (
        expected_base + datetime.timedelta(days=days)
    )


# ---- cov ----------------------------------------------------------------
_na_float = st.one_of(
    st.floats(-50, 50, allow_nan=False, allow_infinity=False),
    st.just(float("nan")),
)


@given(st.lists(st.tuples(_na_float, _na_float), max_size=8))
@PROP
def test_cov_na_rm_drops_incomplete_pairs(pairs):
    xs = [a for a, _ in pairs]
    ys = [b for _, b in pairs]
    valid = [(a, b) for a, b in pairs if not (_missing(a) or _missing(b))]
    assume(len(valid) != 1)
    out = cov(xs, ys, na_rm=True)
    if not valid:
        assert np.isnan(out)
    else:
        xv = np.array([a for a, _ in valid], dtype=float)
        yv = np.array([b for _, b in valid], dtype=float)
        expected = np.cov(xv, yv, ddof=1)[0, 1]
        np.testing.assert_allclose(out, expected)


# ---- pmax / pmin --------------------------------------------------------
@given(
    st.lists(
        st.tuples(_na_float, _na_float), min_size=1, max_size=6
    )
)
@PROP
def test_pmax_pmin_all_na_silent(pairs):
    xs = np.array([a for a, _ in pairs], dtype=float)
    ys = np.array([b for _, b in pairs], dtype=float)
    exp_max, exp_min = [], []
    for a, b in pairs:
        vals = [v for v in (a, b) if not math.isnan(v)]
        exp_max.append(max(vals) if vals else np.nan)
        exp_min.append(min(vals) if vals else np.nan)

    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        got_max = pmax(xs, ys, na_rm=True)
        got_min = pmin(xs, ys, na_rm=True)

    np.testing.assert_allclose(
        got_max, np.array(exp_max, dtype=float), equal_nan=True
    )
    np.testing.assert_allclose(
        got_min, np.array(exp_min, dtype=float), equal_nan=True
    )


# ---- signif -------------------------------------------------------------
_signif_val = st.one_of(
    st.integers(-10000, 10000).map(float),
    st.just(0.0),
    st.just(-0.0),
    st.sampled_from([0.125, -12.3456, 1e-5]),
)


@given(st.lists(_signif_val, min_size=1, max_size=8), st.integers(1, 6))
@PROP
def test_signif_zeros_are_silent_and_consistent(vals, digits):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = signif(np.array(vals, dtype=float), digits)
        expected = np.array(
            [signif(v, digits) for v in vals], dtype=float
        )
        zero_out = signif(np.array([0.0, 123.456]), 3)
        scalar_zero = signif(0)
    assert scalar_zero == 0
    np.testing.assert_allclose(got, expected, equal_nan=True)
    assert zero_out[0] == 0
    np.testing.assert_allclose(zero_out[1], 123.0)


# ---- which_min / which_max ---------------------------------------------
@given(st.lists(_na_float, min_size=1, max_size=10))
@PROP
def test_which_min_max_ignore_na(xs):
    assume(any(not math.isnan(v) for v in xs))
    arr = np.array(xs, dtype=float)
    valid = [i for i, v in enumerate(xs) if not math.isnan(v)]
    min_v = min(xs[i] for i in valid)
    max_v = max(xs[i] for i in valid)
    exp_min = next(i for i in valid if xs[i] == min_v)
    exp_max = next(i for i in valid if xs[i] == max_v)
    assert which_min(arr) == exp_min
    assert which_max(arr) == exp_max


# ---- which --------------------------------------------------------------
_which_elem = st.one_of(
    st.integers(-2, 3),
    st.booleans(),
    st.floats(-2, 2, allow_nan=False, allow_infinity=False),
    st.just(float("nan")),
    st.just(None),
)


@given(st.lists(_which_elem, max_size=10))
@PROP
def test_which_excludes_na(elems):
    out = which(elems)
    expected = [
        i
        for i, v in enumerate(elems)
        if not _missing(v) and bool(v)
    ]
    assert list(out) == expected


# ---- strtoi -------------------------------------------------------------
@given(st.lists(st.integers(-10**6, 10**6), max_size=8))
@PROP
def test_strtoi_empty_and_roundtrip(nums):
    empty = strtoi([])
    assert np.asarray(empty).size == 0
    out = strtoi([str(n) for n in nums])
    np.testing.assert_array_equal(
        np.asarray(out), np.array(nums, dtype=int)
    )


# ---- nchar --------------------------------------------------------------
@given(st.lists(st.text(max_size=5), max_size=8))
@PROP
def test_nchar_empty_and_length_contract(strs):
    empty = nchar([])
    assert np.asarray(empty).size == 0
    chars = nchar(strs, type_="chars")
    bytes_ = nchar(strs, type_="bytes")
    np.testing.assert_array_equal(
        chars, np.array([len(s) for s in strs], dtype=int)
    )
    np.testing.assert_array_equal(
        bytes_,
        np.array([len(s.encode("utf-8")) for s in strs], dtype=int),
    )


# ---- strsplit -----------------------------------------------------------
@given(
    st.lists(
        st.text(alphabet="abc", max_size=4), min_size=0, max_size=4
    )
)
@PROP
def test_strsplit_scalar_returns_length_one_list(parts):
    string = ",".join(parts)
    expected = string.split(",")
    out = strsplit(string, ",", fixed=True)
    assert isinstance(out, np.ndarray)
    assert out.shape == (1,)
    assert list(out[0]) == expected
    vec = strsplit([string], ",", fixed=True)
    assert vec.shape == (1,)
    assert list(vec[0]) == expected


# ---- grep warning -------------------------------------------------------
@given(
    patterns=st.lists(
        st.text(alphabet="ab", max_size=2), min_size=2, max_size=4
    )
)
@PROP
def test_grep_warning_uses_its_own_name(patterns):
    text = _capture_logging(lambda: grep(patterns, ["a", "b"]))
    assert "In grep(" in text
    assert "grepl" not in text

    text = _capture_logging(lambda: grepl(patterns, ["a", "b"]))
    assert "In grepl(" in text


# ---- nchar keep_na=None -------------------------------------------------
@given(
    st.one_of(st.text(alphabet="ab", max_size=3), st.just(None)),
    st.sampled_from(["chars", "bytes", "width"]),
)
@PROP
def test_nchar_keep_na_none_depends_on_type(x, type_):
    got = nchar(x, type_=type_, keep_na=None)
    expected = nchar(x, type_=type_, keep_na=(type_ != "width"))
    ga = np.asarray(got, dtype=float).ravel()
    ea = np.asarray(expected, dtype=float).ravel()
    assert ga.size == 1 and ea.size == 1
    np.testing.assert_allclose(ga, ea, equal_nan=True)


# ---- chartr -------------------------------------------------------------
@example(old="aa", new="ba", strings=["a"])
@example(old="ab", new="ba", strings=["ab", "ba"])
@given(
    st.text(alphabet="ab", max_size=3),
    st.text(alphabet="ab", max_size=3),
    st.lists(st.text(alphabet="abc", max_size=5), min_size=1, max_size=4),
)
@PROP
def test_chartr_is_simultaneous(old, new, strings):
    table = {oc: nc for oc, nc in zip(old, new[: len(old)])}
    expected = ["".join(table.get(ch, ch) for ch in s) for s in strings]
    out = chartr(old, new, strings)
    assert [str(v) for v in np.asarray(out).ravel()] == expected
    scalar_out = chartr(old, new, strings[0])
    assert str(np.asarray(scalar_out).ravel()[0]) == expected[0]


# ---- asis type predicates ----------------------------------------------
@given(
    st.booleans(),
    st.integers(-5, 5),
    st.floats(-5, 5, allow_nan=False, allow_infinity=False),
)
@PROP
def test_is_integer_numeric_reject_bools(b, i, f):
    assert not is_integer(b)
    assert not is_numeric(b)
    assert is_logical(b)
    assert is_integer(i)
    assert is_numeric(i)
    assert not is_integer(f)
    assert is_numeric(f)
    arr = np.array([b, not b])
    assert not np.any(is_integer(arr))
    assert not np.any(is_numeric(arr))
    assert np.all(is_logical(arr))


@given(
    st.one_of(
        st.sampled_from([1, 0, 1.0, 0.0, "1", None]),
        st.booleans(),
        st.integers(-5, 5),
        st.floats(-5, 5, allow_nan=False, allow_infinity=False),
        st.text(max_size=2),
    )
)
@PROP
def test_is_true_only_accepts_boolean_true(v):
    assert bool(is_true(v)) is (v is True)
    assert bool(is_true(np.array(True))) is True
    assert bool(is_true(np.array(False))) is False
    assert bool(is_true(np.array(1))) is False


@given(
    st.one_of(
        st.sampled_from([0, 1, 0.0, 1.0, "0", None]),
        st.booleans(),
        st.integers(-5, 5),
        st.floats(-5, 5, allow_nan=False, allow_infinity=False),
        st.text(max_size=2),
    )
)
@PROP
def test_is_false_only_accepts_boolean_false(v):
    assert bool(is_false(v)) is (v is False)
    assert bool(is_false(np.array(False))) is True
    assert bool(is_false(np.array(True))) is False
    assert bool(is_false(np.array(0))) is False


# ---- duplicated ---------------------------------------------------------
_dup_elem = st.one_of(
    st.just(None),
    st.just(float("nan")),
    st.integers(0, 3),
    st.sampled_from(["a", "b"]),
)


@given(st.lists(_dup_elem, max_size=8), st.booleans())
@PROP
def test_duplicated_treats_nulls_as_equal(elems, from_last):
    result = [False] * len(elems)
    seen = set()
    null_seen = False
    order_ = (
        range(len(elems)) if not from_last else reversed(range(len(elems)))
    )
    for i in order_:
        e = elems[i]
        if _missing(e):
            result[i] = null_seen
            null_seen = True
        elif e in seen:
            result[i] = True
        else:
            seen.add(e)
            result[i] = False
    out = duplicated(elems, from_last=from_last)
    assert list(out) == result


# ---- tail / head --------------------------------------------------------
@given(
    st.lists(st.integers(-10, 10), min_size=1, max_size=8),
    st.sampled_from([0, 1, 2, 3, 5, 10]),
)
@PROP
def test_tail_and_head_with_zero(xs, n):
    exp_tail = xs[-n:] if n > 0 else []
    exp_head = xs[:n]
    assert list(tail(xs, n)) == exp_tail
    assert list(head(xs, n)) == exp_head


# ---- rank ---------------------------------------------------------------
@given(st.lists(st.integers(-5, 5), min_size=1, max_size=12))
@PROP
def test_rank_ties_first_is_ordinal_stable(xs):
    out = rank(xs, ties_method="first")
    order_ = sorted(range(len(xs)), key=lambda i: (xs[i], i))
    expected = [0] * len(xs)
    for r, idx in enumerate(order_, start=1):
        expected[idx] = r
    assert list(out) == expected


# ---- order / sort -------------------------------------------------------
@given(
    st.lists(
        st.one_of(st.text(alphabet="abc", max_size=3), st.just(None)),
        max_size=8,
    ),
    st.booleans(),
    st.booleans(),
)
@PROP
def test_order_object_nulls_na_last_and_decreasing(
    xs, decreasing, na_last
):
    idx = order(xs, decreasing=decreasing, na_last=na_last)
    assert sorted(int(i) for i in idx) == list(range(len(xs)))
    ordered = list(xs[i] for i in idx)
    nulls = [v is None for v in ordered]
    k = sum(nulls)
    if na_last:
        assert nulls == [False] * (len(xs) - k) + [True] * k
    else:
        assert nulls == [True] * k + [False] * (len(xs) - k)
    nonnull = [v for v in ordered if v is not None]
    assert nonnull == sorted(
        [v for v in xs if v is not None], reverse=decreasing
    )
    sorted_out = sort(xs, decreasing=decreasing, na_last=na_last)
    assert list(sorted_out) == ordered


# ---- match --------------------------------------------------------------
@given(
    st.lists(st.integers(0, 8), max_size=8),
    st.lists(st.integers(0, 4), min_size=20, max_size=25),
)
@PROP
def test_match_returns_first_table_index(xs, table):
    out = match(xs, table)
    expected = []
    for x in xs:
        try:
            expected.append(table.index(x))
        except ValueError:
            expected.append(-1)
    assert list(out) == expected


# ---- quantile -----------------------------------------------------------
@given(
    st.lists(
        st.floats(-100, 100, allow_nan=False, allow_infinity=False),
        min_size=2,
        max_size=8,
    ),
    st.lists(
        st.floats(0, 1, allow_nan=False, allow_infinity=False),
        min_size=1,
        max_size=4,
    ),
)
@PROP
def test_quantile_accepts_method_name_passthrough(xs, probs):
    expected = quantile(xs, probs, type_=7)
    got = quantile(xs, probs, type_="linear")
    np.testing.assert_allclose(got, expected)


# ---- as_integer ---------------------------------------------------------
@given(
    st.one_of(
        st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False),
        st.sampled_from([-1.7, -0.5, -2.9, 2.9]),
    ),
    st.lists(
        st.floats(-1e6, 1e6, allow_nan=False, allow_infinity=False),
        max_size=8,
    ),
)
@PROP
def test_as_integer_truncates_toward_zero(v, rest):
    assert as_integer(v) == int(v)
    vals = [v] + rest
    out = as_integer(np.array(vals, dtype=float))
    np.testing.assert_array_equal(
        out, np.array([int(x) for x in vals], dtype=int)
    )


# ---- string coercion ----------------------------------------------------
@given(st.lists(st.integers(-100, 100), max_size=6))
@PROP
def test_string_functions_coerce_non_string_inputs(nums):
    arr = np.array(nums, dtype=int)
    expected = [str(n) for n in nums]
    assert [str(v) for v in np.asarray(toupper(arr)).ravel()] == expected
    assert [str(v) for v in np.asarray(tolower(arr)).ravel()] == expected
    assert [str(v) for v in np.asarray(trimws(arr)).ravel()] == expected
    assert [str(v) for v in np.asarray(chartr("0", "X", arr)).ravel()] == [
        s.replace("0", "X") for s in expected
    ]
    assert list(startswith(arr, "-")) == [
        s.startswith("-") for s in expected
    ]
    assert list(endswith(arr, "-")) == [s.endswith("-") for s in expected]


# ---- setdiff ------------------------------------------------------------
@given(
    st.lists(st.integers(0, 5), max_size=10),
    st.lists(st.integers(0, 5), max_size=6),
)
@PROP
def test_setdiff_preserves_first_occurrence_order(xs, ys):
    out = setdiff(xs, ys)
    blocked = set(ys)
    seen = set()
    expected = []
    for v in xs:
        if v not in blocked and v not in seen:
            seen.add(v)
            expected.append(v)
    assert list(out) == expected

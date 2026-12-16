import numpy as np
import pytest
from hypothesis import assume, given, settings, strategies as st

from datar_numpy.utils import flatten_slice, is_null, make_array, numpy_version


@given(st.lists(st.one_of(st.text(alphabet="abc", max_size=4), st.just(float("nan"))), min_size=1, max_size=5))
@settings(max_examples=100, deadline=None)
def test_make_array_preserves_nan_with_strings(items):
    assume(any(isinstance(x, str) for x in items) and any(isinstance(x, float) for x in items))
    arr = make_array(items)
    assert arr.dtype == object
    for orig, got in zip(items, arr):
        if isinstance(orig, str):
            assert got == orig
        else:
            assert isinstance(got, float) and got != got


def test_numpy_version_comparable():
    v = numpy_version()
    assert len(v) == 3 and all(isinstance(x, int) for x in v)
    assert v == tuple(v)
    assert numpy_version() == v


def test_is_null_array_and_scalar_truthiness():
    assert list(is_null([1, None])) == [False, True]
    assert bool(is_null(None)) is True
    assert bool(is_null("abc")) is False


@pytest.mark.xfail(strict=True, reason=(
    "is_null docstring/annotation promises a Python bool for scalar input, "
    "but np.vectorize returns a 0-d ndarray for non-numeric scalars."
))
def test_is_null_scalar_returns_bool():
    assert isinstance(is_null("abc"), bool)
    assert isinstance(is_null(None), bool)


@pytest.mark.xfail(strict=True, reason=(
    "flatten_slice adds 1 to stop only when step == 1; equivalent slices "
    "slice(0, 3) and slice(0, 3, 1) yield [0,1,2] vs [0,1,2,3]."
))
def test_flatten_slice_default_vs_explicit_step_one():
    assert np.array_equal(flatten_slice(slice(0, 3)), flatten_slice(slice(0, 3, 1)))

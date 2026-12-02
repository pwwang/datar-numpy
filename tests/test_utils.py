import pytest  # noqa
import numpy as np
from datar.core import plugin  # noqa
from datar_numpy.utils import is_scalar, make_array
from .utils import assert_iterable_equal


def test_is_scalar():
    assert is_scalar(1)
    assert is_scalar(np.ndarray)


def test_make_array():
    assert_iterable_equal(make_array(1), [1])
    assert_iterable_equal(make_array([1, 2]), [1, 2])
    assert_iterable_equal(make_array(np.array([1, 2])), [1, 2])
    # assert_iterable_equal(make_array({"a": 1, "b": 2}), ["a", "b"])
    assert_iterable_equal(make_array(["1", "2"], dtype=int), [1, 2])
    assert_iterable_equal(make_array(["1", np.nan]), ["1", np.nan])


def test_numpy_version_handles_suffixed_versions(monkeypatch):
    """Pre-release, local and short version strings must not raise."""
    import numpy as np

    from datar_numpy import utils

    cases = {
        "2.3.3": (2, 3, 3),
        "2.3.0rc1": (2, 3, 0),
        "2.5.0.dev0": (2, 5, 0),
        "2.0.0+local": (2, 0, 0),
        "2.1": (2, 1, 0),
    }
    for version, expected in cases.items():
        monkeypatch.setattr(np, "__version__", version)
        utils.numpy_version.cache_clear()
        assert tuple(utils.numpy_version()) == expected, version

    utils.numpy_version.cache_clear()

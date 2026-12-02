from __future__ import annotations

import warnings
from collections import namedtuple
from functools import lru_cache
from numbers import Number
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
from numpy.exceptions import VisibleDeprecationWarning

if TYPE_CHECKING:  # pragma: no cover
    from numpy._typing import DTypeLike

Version = namedtuple("Version", ["major", "minor", "patch"])


@lru_cache(maxsize=1)
def numpy_version() -> Version:
    """Get the version of numpy

    Only the leading numeric components are used, so pre-release and local
    builds ("2.3.0rc1", "2.5.0.dev0", "2.0.0+local") and a short version
    string ("2.1") no longer raise ValueError/TypeError. The suffix is
    dropped, which also keeps the result comparable with a plain tuple.
    """
    parts = []
    for component in np.__version__.split(".")[:3]:
        digits = ""
        for char in component:
            if not char.isdigit():
                break
            digits += char
        if digits:
            parts.append(int(digits))

    parts.extend([0] * (3 - len(parts)))
    return Version(*parts)


def is_scalar(x: Any) -> bool:
    """Is x a scalar?
    Using np.ndim() instead of np.isscalar() to allow an object (i.e. a dict)
    a scalar, because it can be used as data in a cell of a dataframe.

    Args:
        x: The object to check

    Returns:
        True if x is a scalar, False otherwise
    """
    if isinstance(x, (list, set, tuple, dict)):
        # np.ndim({'a'}) == 0
        return False

    if isinstance(x, type) and issubclass(x, (np.generic, np.ndarray)):
        # np.ndim(np.generic)
        #   <attribute 'ndim' of 'numpy.generic' objects>
        return True

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VisibleDeprecationWarning)
        return np.ndim(x) == 0  # type: ignore[arg-type]


def is_null(x: Any) -> bool | npt.NDArray[np.bool_]:
    """Is x None or NA? Like pandas.isnull()

    Args:
        x: The object to check

    Returns:
        If x is scalar, return True if x is None or NA, False otherwise.
        If x is an array, return a boolean array with the same shape as x.
    """

    try:
        return np.isnan(x)
    except TypeError:

        isnull_atomic = (
            lambda x: x is None or (isinstance(x, Number) and x != x)
        )
        return np.vectorize(isnull_atomic, [bool])(x)


def make_array(x: Any, dtype: DTypeLike | None = None) -> np.ndarray:
    """Make an array from x"""
    if is_scalar(x):
        return np.array(x, dtype=dtype).ravel()

    if isinstance(x, np.ndarray):
        return x if dtype is None else x.astype(dtype)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", VisibleDeprecationWarning)
        out = np.array(x, dtype=dtype)

    if dtype is not None:
        return out

    # Keep NAs with strings
    # np.array(["a", np.nan]) turns into ["a", "nan"]
    # but we want ["a", np.nan]
    na_mask = is_null(x)
    if (
        isinstance(na_mask, np.ndarray)
        and na_mask.any()
        and out.dtype.kind == "U"
    ):
        out = np.array(x, dtype=object)
    return out


def flatten_slice(x: slice) -> npt.NDArray[np.int_]:
    """Flatten a slice into an array of integers"""
    start = x.start or 0
    stop = x.stop or 0
    if x.step == 1:
        stop += 1
    return np.arange(start, stop, x.step)

# >>> fast-anything: datar_numpy.utils.is_scalar >>>
# Uses the verified Rust port. FAST_ANYTHING_DISABLE=1 runs
# the Python above instead.
# Undo with:  fast-anything disable datar_numpy.utils.is_scalar


def _fast_anything_load():
    import os  # noqa: E401
    import sys  # noqa: E401
    if os.environ.get("FAST_ANYTHING_DISABLE"):
        return None
    lib = os.path.normpath(
        os.path.join(os.path.dirname(os.path.abspath(__file__)),
                     "../.fast/lib")
    )
    if lib not in sys.path:
        sys.path.append(lib)
    try:
        from fa_datar_numpy_utils_is_scalar import is_scalar
    except ImportError:
        return None
    return is_scalar


is_scalar = _fast_anything_load() or is_scalar
del _fast_anything_load

# <<< fast-anything: datar_numpy.utils.is_scalar <<<

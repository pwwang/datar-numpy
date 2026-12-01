import numpy as np
from datar.apis.base import (
    which,
    which_min,
    which_max,
)

from ..utils import is_null, make_array


@which.register(object, backend="numpy")
def _which(x):
    # NA is not TRUE in R: which(c(1, NA, 0)) -> 1, not c(1, 2)
    x = make_array(x)
    nulls = is_null(x)
    if np.any(nulls):
        x = x.copy()
        x[nulls] = 0
    return np.flatnonzero(x)


@which_min.register(object, backend="numpy")
def _which_min(x):
    # R's which.min() ignores NAs
    return np.nanargmin(x)


@which_max.register(object, backend="numpy")
def _which_max(x):
    # R's which.max() ignores NAs
    return np.nanargmax(x)

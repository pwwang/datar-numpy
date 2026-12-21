# New bugs observed in current code

## 1. `match(x, [])` raises `IndexError` instead of returning `nomatch`

Minimal reproducer:

```python
from datar import options
options(backends="numpy")
from datar.base import match

match([1, 2], [])
```

- Expected: an array of `nomatch` values (`[-1, -1]` by default), since no
  element of `x` occurs in the empty table (matching R's `match(x, c())`).
- Actual: `IndexError: cannot do a non-empty take from an empty axes.`
- Cause: `_match` calls `sorter.take(searched, mode="clip")` on an empty
  `sorter` before masking missing values with `~np.isin(x, table)`.

## 2. `nchar` on a mixed list with an NA after a non-NA raises `ValueError`

Minimal reproducer:

```python
from datar import options
options(backends="numpy")
from datar.base import nchar

nchar(["a", None], type_="chars", keep_na=True)
```

- Expected: character lengths with the NA preserved, e.g. `[1.0, nan]`
  (`[1, 1]` when `keep_na=False`).
- Actual: `ValueError: cannot convert float NaN to integer`.
- Cause: `_nchar_` uses `np.vectorize` without `otypes`; it infers an integer
  output dtype from the first element (`"a"`), then cannot store `np.nan`
  returned for the later NA element. This reproduces for `type_` values
  `chars`, `bytes`, and `width`.

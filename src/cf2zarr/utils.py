"""Numeric and text helpers, ported from ncdfCF, geozarr and zarr (R)."""

from __future__ import annotations

import itertools
import math
import re
from datetime import UTC, datetime

import numpy as np

# Relative tolerance used by ncdfCF (CF$eps).
EPS = 1e-5

# Coordinate sets up to this length are written inline as explicit values
# (geozarr option `max_explicit`).
MAX_EXPLICIT = 30

# Arrays with more elements than this are compressed (zarr option `min_compress`).
MIN_COMPRESS = 100

# Zarr fill values by data type, as in the R zarr package: the value means
# "never written", it is not derived from CF attributes.
ZARR_FILL = {
    "bool": False,
    "int8": -127,
    "int16": -32767,
    "int32": -2147483647,
    "int64": 9223372036854775807,
    "uint8": 255,
    "uint16": 65535,
    "uint32": 4294967295,
    "uint64": 18446744073709551615,
    "float32": 9.969209968386869e36,
    "float64": 9.969209968386869e36,
    "string": "missing",
}


def zarr_dtype(dtype: np.dtype) -> str:
    """Zarr v3 data type name for a numpy dtype; strings map to `string`."""
    dtype = np.dtype(dtype)
    if dtype.kind in "USO":
        return "string"
    return dtype.name


def near(x, y) -> np.ndarray:
    """Element-wise equality within tolerance, as ncdfCF `.near()`: the
    tolerance is relative to the largest absolute value of all of `x` and `y`."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    tol = max(EPS * max(np.max(np.abs(x), initial=0), np.max(np.abs(y), initial=0)), 1e-12)
    return np.abs(x - y) <= tol


def is_regular(x) -> bool:
    """Are the values in `x` equally spaced? As ncdfCF `.is_regular()`, which
    uses the mean relative difference of R `all.equal()`. A single value is not
    regular."""
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return False
    d = np.diff(x)
    denom = np.sum(np.abs(d))
    if denom == 0:
        return True  # all differences 0 (only used for bounds offsets)
    return np.sum(np.abs(d - d[0])) / denom < EPS


def json_number(x, dtype: np.dtype | None = None):
    """A Python scalar for JSON. Values from a float32 source are given at the
    precision of float32 (shortest decimal that round-trips), so that e.g. a
    latitude stored as float32 0.1 is written as 0.1, not 0.10000000149."""
    if isinstance(x, (np.integer, int)) and not isinstance(x, bool):
        return int(x)
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.floating, float)):
        if dtype is not None and np.dtype(dtype) == np.float32:
            return float(str(np.float32(x)))
        return float(x)
    if isinstance(x, (np.str_, str, bytes)):
        return x.decode() if isinstance(x, bytes) else str(x)
    return x


def jsonable(value):
    """Convert attribute values (numpy scalars and arrays, nested containers)
    to JSON-compatible Python objects. Arrays of length 1 become scalars, as in
    ncdfCF `attributes_as_list()`; non-finite floats become null."""
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        if value.size == 1:
            return jsonable(value.reshape(()).item() if value.dtype.kind not in "US" else str(value.reshape(())))
        return [jsonable(v) for v in value.tolist()]
    v = json_number(value)
    if isinstance(v, float) and not math.isfinite(v):
        return None
    return v


def optimal_chunking(shape, weights=None, chunk_values: int = 4 * 1024 * 1024) -> list[int]:
    """Port of zarr (R) `optimal_chunking()`: share a budget of chunk values over
    the dimensions in proportion to their weights, then align chunk sizes so
    that each dimension is tiled evenly."""
    n = len(shape)
    weights = [1.0] * n if weights is None else [float(w) for w in weights]
    if len(weights) != n:
        raise ValueError("Length of `shape` and `weights` must be the same")
    if any(w <= 0 for w in weights):
        raise ValueError("Weights must be positive")

    sizes = [float(s) for s in shape]
    free = [i for i in range(n) if shape[i] > 1]
    budget = float(chunk_values)
    while free:
        x = budget ** (1 / sum(weights[i] for i in free))
        fits = [i for i in free if shape[i] <= x ** weights[i]]
        if not fits:
            for i in free:
                sizes[i] = math.floor(x ** weights[i])
            break
        budget /= math.prod(shape[i] for i in fits)
        free = [i for i in free if i not in fits]

    out = []
    for d in range(n):
        if sizes[d] >= shape[d]:
            out.append(int(shape[d]))
        else:
            k = max(1, _r_round(shape[d] / sizes[d]))
            out.append(int(math.ceil(shape[d] / k)))
    return [max(1, c) for c in out]


def _r_round(x: float) -> int:
    """R `round()`: IEC 60559 round half to even, like Python `round()`."""
    return int(round(x))


def plan_slabs(lo, hi, chunks, max_bytes: int, itemsize: int = 8):
    """Plan read/write slabs for the window [lo, hi) of an array with chunk
    shape `chunks`.

    Slab boundaries fall on chunk boundaries of the array (or on the window
    edges), so every chunk inside the window is written once. Slabs are grown
    from the first dimension up, as many chunks at a time as fit in
    `max_bytes`, as in ncdfCF `.write_zarr_slabs()`. Yields tuples of slices in
    array index space.
    """
    lo, hi, chunks = list(lo), list(hi), list(chunks)
    n = len(lo)
    if n == 0:
        yield ()
        return
    max_cells = max(math.prod(chunks), max_bytes // itemsize)
    mult = [1] * n
    for d in range(n):
        n_chunks = math.ceil((hi[d] - (lo[d] // chunks[d]) * chunks[d]) / chunks[d])
        k = min(n_chunks, max_cells // math.prod(c * m for c, m in zip(chunks, mult, strict=True)))
        if k < 2:
            break
        mult[d] = k

    edges = []
    for d in range(n):
        step = chunks[d] * mult[d]
        first = (lo[d] // step + 1) * step
        cuts = [lo[d]] + list(range(first, hi[d], step)) + [hi[d]]
        edges.append([slice(a, b) for a, b in itertools.pairwise(cuts)])
    yield from itertools.product(*edges)


# ---------------------------------------------------------------------------
# History attribute, ported from ncdfCF zarr.R

_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
_STAMP = (
    r"(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}(?::\d{2})?"
    r"|(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) (?:" + "|".join(_MONTHS) + r") +\d{1,2} \d{2}:\d{2}:\d{2} \d{4})"
)
_STAMP_RE = re.compile(_STAMP)
_SPLIT_RE = re.compile(r"\s*[;\n]\s*(?=" + _STAMP + ")")


def _history_time(entry: str) -> str | None:
    m = _STAMP_RE.search(entry)
    if not m:
        return None
    s = m.group(0)
    if s[0].isalpha():  # ctime format
        e = s.split()
        return f"{e[4]}-{_MONTHS.index(e[1]) + 1:02d}-{int(e[2]):02d} {e[3]}"
    return s.replace("T", " ")


def split_history(text: str) -> list[str]:
    """Best-effort split of a netCDF `history` string into entries, most recent
    first, as ncdfCF `.split_history()`."""
    out = [re.sub(r";\s*$", "", e).strip() for e in _SPLIT_RE.split(text)]
    out = [e for e in out if e]
    t = [s for s in (_history_time(e) for e in out) if s is not None]
    if len(t) > 1 and t[0] < t[-1]:
        out.reverse()
    return out


def history_entry(text: str) -> str:
    """A new history entry for an operation of this package."""
    from . import __version__

    stamp = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    return f"{stamp} cf2zarr {__version__}: {text}"

"""Aggregate netCDF files into one Zarr array, as ncdfCF `aggregate_geozarr()`
and `copy_to_geozarr()`."""

from __future__ import annotations

import os
import warnings
from collections.abc import Sequence

import numpy as np
import zarr

from .convert import open_store, read_fields
from .model import Axis, CoordSet, Variable, describe, time_unit
from .utils import EPS, history_entry, json_number, near, split_history
from .writer import ZarrWriter, parse_path, resolve

# ---------------------------------------------------------------------------
# Reading the coordinates of a cs array back


def _node_path(arr: zarr.Array) -> tuple[str, ...]:
    return tuple(p for p in arr.path.split("/") if p)


def _resolve_ref(root: zarr.Group, arr: zarr.Array, node: str) -> zarr.Array:
    """The array that `ref` node path `node` in the metadata of `arr` points
    to. The path is relative to `arr`: ".." is its group."""
    return root["/".join(resolve(_node_path(arr), node))]


def cs_axes(arr: zarr.Array, root: zarr.Group) -> dict[str, dict]:
    """The axes of a Zarr array with the `cs` convention, by name, each a dict
    with the values of its first coordinate set (`values`, None for an
    ordinal axis), its `kind` and its `time` object. Only inline `crs` objects
    are supported."""
    cs = arr.attrs.get("cs")
    if cs is None:
        raise ValueError(f"Zarr array '{arr.path}' does not have the cs convention")
    dims = list(arr.metadata.dimension_names or [])
    out = {}
    for crs in cs["crs"]:
        if "ref" in crs:
            raise NotImplementedError("CRS objects referenced from a group are not supported")
        for name, ax in crs["axes"].items():
            n = arr.shape[dims.index(name)] if name in dims else 1
            crds = ax.get("coordinates")
            if not crds:
                out[name] = {"values": None, "kind": "ordinal", "time": None, "length": n}
                continue
            c = crds[0]
            v = c["values"]
            if "regular" in v:
                vals = v["regular"][0] + v["regular"][1] * np.arange(n)
            elif "explicit" in v:
                vals = np.asarray(v["explicit"])
            else:
                vals = _resolve_ref(root, arr, v["external"]["ref"]["node"])[...]
            vals = np.asarray(vals)
            kind = "time" if "time" in c else "string" if vals.dtype.kind in "USOT" else "numeric"
            if kind == "string":
                vals = vals.astype(str)
            tm = c.get("time")
            if tm is not None:  # accept plural time units
                tm = dict(tm, unit=time_unit(tm["unit"]))
            out[name] = {"values": vals, "kind": kind, "time": tm, "length": n}
    return out


# ---------------------------------------------------------------------------
# Merging axes


def _merge_attributes(atts: list[dict], subject: str) -> dict:
    """Merge attribute dicts; the last value wins. Warns, listing the
    attributes, when they differ or are not in all dicts."""
    names = list(dict.fromkeys(k for a in atts for k in a))
    differ = [k for k in names if not all(k in a and a[k] == atts[0].get(k) for a in atts)]
    if differ:
        warnings.warn(f"{subject} differ or are not in all data variables: "
                      f"{', '.join(repr(d) for d in differ)}; the last value is used")
    out: dict = {}
    for a in atts:
        out.update(a)
    return out


def _union(vals: list[np.ndarray], bnds: list[np.ndarray | None], string: bool, name: str):
    """Union of coordinates, with boundary values if all have them. Numeric
    coordinates are sorted in the direction of the axes with duplicates (within
    tolerance) removed; string coordinates are in order of appearance."""
    all_b = np.concatenate(bnds) if all(b is not None for b in bnds) else None
    if string:
        return np.array(list(dict.fromkeys(np.concatenate(vals).tolist())), dtype=str), None
    dirs = {np.sign(v[1] - v[0]) for v in vals if len(v) > 1} - {0}
    if len(dirs) > 1:
        raise ValueError(f"Axis '{name}' has increasing coordinates in some data variables "
                         "and decreasing in others")
    s = np.concatenate(vals)
    order = np.argsort(s, kind="stable")
    if dirs == {-1}:
        order = order[::-1]
    s = s[order]
    keep = np.ones(len(s), bool)
    if len(s) > 1:
        tol = np.maximum(EPS * np.maximum(np.abs(s[1:]), np.abs(s[:-1])), 1e-12)
        keep[1:] = np.abs(np.diff(s)) > tol
    return s[keep], (all_b[order][keep] if all_b is not None else None)


def _contiguous_in(v: np.ndarray, target: np.ndarray, string: bool) -> int | None:
    """Start index of `v` as a contiguous run in `target`, or None."""
    if string:
        hits = np.flatnonzero(target == v[0])
    else:
        hits = np.flatnonzero(near(target, v[0]))
    for low in hits:
        high = low + len(v)
        if high <= len(target):
            seg = target[low:high]
            if (np.array_equal(seg, v) if string else bool(np.all(near(seg, v)))):
                return int(low)
    return None


def _aggregate_axis(axes: list[Axis], extend: bool, weight=None) -> Axis:
    """Combine one axis of several data variables. `extend`: aggregate along
    it, otherwise the axes must be identical."""
    first = axes[0]
    name = first.name
    prim = [a.sets[0] if a.sets else None for a in axes]
    kinds = {p.kind if p else "ordinal" for p in prim}
    if len(kinds) > 1:
        raise ValueError(f"Axis '{name}' is not of the same type in all data variables")
    kind = kinds.pop()
    if kind == "ordinal":
        if extend:
            raise ValueError(f"Axis '{name}' has no coordinates and cannot be aggregated along")
        if len({a.length for a in axes}) > 1:
            raise ValueError(f"Axis '{name}' does not have the same length in all data variables")
        return Axis(name, first.length, first.abbreviation, list(first.sets), first.is_dim,
                    first.vertical_direction, weight)
    if kind == "time" and any(p.time != prim[0].time for p in prim):
        raise ValueError(f"Axis '{name}' has different units, calendars, epochs or climatology in the data variables")
    if kind == "numeric" and len({p.unit for p in prim}) > 1:
        raise ValueError(f"Axis '{name}' has different units in the data variables")
    if len({a.vertical_direction for a in axes}) > 1:
        raise ValueError(f"Axis '{name}' has different 'positive' attributes in the data variables")

    string = kind == "string"
    vals = [p.values for p in prim]
    bnds = [p.bounds for p in prim]
    if extend:
        if any(b is None for b in bnds) and not all(b is None for b in bnds):
            warnings.warn(f"Axis '{name}' has boundary values in some data variables but not in all: "
                          "no boundary values are used")
        values, bounds = _union(vals, bnds, string, name)
        for i, v in enumerate(vals):
            if _contiguous_in(v, values, string) is None:
                raise ValueError(f"The coordinates of axis '{name}' of data variable {i + 1} are not a "
                                 "contiguous subset of the aggregated axis")
    else:
        for i in range(1, len(axes)):
            same = len(vals[i]) == len(vals[0]) and (
                np.array_equal(vals[i], vals[0]) if string else bool(np.all(near(vals[i], vals[0])))) \
                and (bnds[i] is None) == (bnds[0] is None) \
                and (bnds[0] is None or bool(np.all(near(bnds[i], bnds[0]))))
            if not same:
                raise ValueError(f"Axis '{name}' of data variable {i + 1} is different from that of data "
                                 "variable 1 and the axis is not in `along`")
        values, bounds = vals[0], bnds[0]

    attrs = _merge_attributes([p.attributes for p in prim], f"Attributes of axis '{name}'")
    battrs = _merge_attributes([p.bounds_attributes for p in prim], f"Attributes of bounds of axis '{name}'") \
        if bounds is not None else {}
    cs = CoordSet(prim[0].name, kind, np.asarray(values), prim[0].unit, prim[0].time,
                  bounds, attrs, battrs)
    return Axis(name, len(values), first.abbreviation, [cs], True, first.vertical_direction, weight)


def _aggregate_labels(var_axes: list[dict[str, Axis]], name: str, out: Axis, extend: bool) -> None:
    """Add the label sets (string sets after a non-string first set) of axis
    `name` to `out`. A label set must be in all data variables, otherwise it is
    dropped with a warning. Along an aggregated axis the labels are assembled by
    coordinate; otherwise they must be identical."""
    per_var = [{s.name: s for s in a[name].sets[1:] if s.kind == "string"} for a in var_axes]
    if not out.sets or out.sets[0].kind == "string":
        return
    all_names = list(dict.fromkeys(k for d in per_var for k in d))
    common = [k for k in all_names if all(k in d for d in per_var)]
    if dropped := [k for k in all_names if k not in common]:
        warnings.warn(f"Label sets {', '.join(repr(d) for d in dropped)} of axis '{name}' are not in "
                      "all data variables and are not included")
    target = out.sets[0].values
    for lab in common:
        sets = [d[lab] for d in per_var]
        if extend:
            res = np.full(len(target), None, dtype=object)
            for i, a in enumerate(var_axes):
                low = _contiguous_in(a[name].sets[0].values, target, False)
                seg = res[low:low + sets[i].length]
                clash = [x is not None and x != y for x, y in zip(seg, sets[i].values, strict=True)]
                if any(clash):
                    raise ValueError(f"Label set '{lab}' of axis '{name}' has different labels for the "
                                     "same coordinate in different data variables")
                res[low:low + sets[i].length] = sets[i].values
            vals = res.astype(str)  # every coordinate comes from a variable that has the set
        else:
            vals = sets[0].values
            if not all(np.array_equal(s.values, vals) for s in sets[1:]):
                raise ValueError(f"Label set '{lab}' of axis '{name}' is not identical in all data variables")
        out.sets.append(CoordSet(lab, "string", vals, attributes=sets[-1].attributes))


def aggregate_axes(variables: list[Variable], along: Sequence[str], chunking: dict | None = None) -> list[Axis]:
    """The axes of the aggregated array: the dimensional axes of the data
    variables, in order, then scalar axes in `along` as new dimensions, then the
    other scalar axes that are identical in all data variables."""
    chunking = chunking or {}
    names = [[a.name for a in v.dim_axes] for v in variables]
    if any(n != names[0] for n in names):
        raise ValueError("The data variables do not have the same axes, by name and in the same order")
    var_axes = [{a.name: a for a in v.axes} for v in variables]
    if not along or any(nm not in va for nm in along for va in var_axes):
        raise ValueError("Argument `along` must be the name of axes present in the data variables")

    out = []
    for nm in names[0]:
        ax = _aggregate_axis([va[nm] for va in var_axes], nm in along, chunking.get(nm))
        _aggregate_labels(var_axes, nm, ax, nm in along)
        out.append(ax)
    for nm in along:
        if nm not in names[0]:
            ax = _aggregate_axis([va[nm] for va in var_axes], True, chunking.get(nm))
            _aggregate_labels(var_axes, nm, ax, True)
            out.append(ax)
    # Scalar axes not aggregated along stay scalar when they are the same everywhere
    for a in variables[0].axes:
        if not a.is_dim and a.name not in along:
            try:
                ax = _aggregate_axis([va.get(a.name) for va in var_axes], False)
            except (ValueError, AttributeError):
                warnings.warn(f"Scalar axis '{a.name}' differs between the data variables and is not written")
                continue
            ax.is_dim = False
            out.append(ax)
    return out


def _aggregate_geolocation(variables: list[Variable], along, axes: list[Axis]):
    geos = [v.geolocation for v in variables]
    if all(g is None for g in geos):
        return None
    if any(g is None for g in geos):
        raise ValueError("Not all data variables have an auxiliary longitude-latitude grid")
    g0 = geos[0]
    xy = [a.name for a in axes if a.abbreviation in ("X", "Y")]
    if bad := [nm for nm in along if nm in g0.dims or nm in xy]:
        raise ValueError(f"Axes {', '.join(repr(b) for b in bad)} cannot be in `along`: the data variables "
                         "have an auxiliary longitude-latitude grid, which is defined over the X and Y axes")

    def same(a, b):
        return (a is None) == (b is None) and (a is None or (
            a.shape == b.shape and np.array_equal(np.isnan(a), np.isnan(b))
            and bool(np.all(near(a[~np.isnan(a)], b[~np.isnan(b)])))))

    for g in geos[1:]:
        if g.dims != g0.dims or g.names != g0.names or not all(
                same(getattr(g, k), getattr(g0, k)) for k in ("x", "y", "x_bounds", "y_bounds")):
            raise ValueError("The auxiliary longitude-latitude grids are not the same in all data variables")
    return g0


def _global_attributes(variables: list[Variable], name: str) -> dict:
    """Global attributes that are the same in all data variables, plus
    `history` as an array: an entry for this aggregation, then the entries of
    each distinct history."""
    atts = [v.global_attributes for v in variables]
    same = {k: v for k, v in atts[0].items() if k != "history" and all(a.get(k) == v for a in atts)}
    hist = list(dict.fromkeys(a["history"] for a in atts if isinstance(a.get("history"), str)))
    entry = history_entry(f'Aggregated data variables "{variables[0].name}" from {len(variables)} '
                          f'netCDF files into Zarr array "{name}"')
    same["history"] = [entry] + [e for h in hist for e in split_history(h)]
    return same


def _select(fields: list, var: str | None, source) -> object:
    from .model import basename

    names = [basename(f.nc_get_variable(None)) for f in fields]
    if var is None and len(fields) == 1:
        return fields[0]
    if var is not None and names.count(var) == 1:
        return fields[names.index(var)]
    raise ValueError(f"Cannot select a data variable from '{source}': use argument `var`")


def aggregate(sources: Sequence, store, along: str | Sequence[str] | None = None, var: str | None = None,
              name: str | None = None, chunking: dict | None = None,
              external_coordinates: str | None = None, group: str = "/",
              memory_limit: int = 256 * 1024 * 1024, verbose: bool = False) -> zarr.Array:
    """Aggregate a data variable from several netCDF files into one Zarr array
    with the `cs` convention.

    The files must hold the same data variable, with the same axes in the same
    order. Along the axes in `along` the coordinates of the files are combined:
    sorted in the direction of the axis, overlaps dropped (later files
    overwrite earlier ones in the overlap), gaps allowed (left at the Zarr fill
    value), but the coordinates of each file must be a contiguous run in the
    combined axis. A scalar axis in `along` becomes a new dimension, after the
    dimensional axes. All other axes must be identical in all files, as must the
    data type, the CRS and any auxiliary latitude/longitude grid.

    Args:
        sources: Paths of netCDF files, or cf-python fields.
        store: Zarr store or `zarr.Group` (see `convert()`).
        along: Name(s) of the axes to aggregate along. Default: the time axis.
        var: Name of the data variable; required when a file has more than one.
        name: Name of the Zarr array; default: the name of the data variable.
        chunking: Optional chunk weights by axis name, e.g. {"time": 2}.
        external_coordinates: Group for external coordinate, label and
            geolocation arrays, relative to `group`; default: `group` itself.
        group: Absolute path of the group in which to create the array.
        memory_limit: Approximate number of bytes of data read at a time.
        verbose: Print progress.

    Returns:
        The new `zarr.Array`.

    Raises:
        ValueError: for any of the inconsistencies between files listed above,
            when the variable cannot be selected, or when a node with the name
            of the array already exists.
    """
    if not len(sources):
        raise ValueError("Argument `sources` must have at least one element")
    fields = []
    for i, s in enumerate(sources, 1):
        if isinstance(s, (str, os.PathLike)):
            if verbose:
                print(f"Opening file {i} of {len(sources)}: {os.path.basename(s)}")
            fields.append(_select(read_fields(str(s)), var, s))
        else:
            fields.append(s)
    variables = [describe(f) for f in fields]

    if along is None:
        t = [a.name for a in variables[0].dim_axes if a.abbreviation == "T"]
        if not t:
            raise ValueError("Argument `along` is required: the data variables do not have a time axis")
        along = t[:1]
    elif isinstance(along, str):
        along = [along]

    axes = aggregate_axes(variables, along, chunking)
    geo = _aggregate_geolocation(variables, along, axes)
    if geo is not None:  # the grid axes are X and Y, as in describe()
        by_name = {a.name: a for a in axes}
        for nm, ab in zip(geo.dims, ("Y", "X"), strict=True):
            by_name[nm].abbreviation = by_name[nm].abbreviation or ab
    if len({v.crs_wkt for v in variables}) > 1:
        raise ValueError("The data variables do not all have the same CRS")
    if len({v.dtype for v in variables}) > 1:
        raise ValueError("The data variables do not all have the same data type: "
                         + ", ".join(sorted({v.dtype.name for v in variables})))

    root = open_store(store)
    gpath = parse_path(group)
    ext_path = resolve(gpath, external_coordinates or "")
    name = name or variables[0].name
    writer = ZarrWriter(root, memory_limit)

    drop = {"actual_range"}
    atts = _merge_attributes([{k: v for k, v in x.attributes.items() if k not in drop} for x in variables],
                             "Attributes of the data variables")
    arr = writer.create_array(gpath + (name,), axes, variables[0].dtype, atts, ext_path, ext_path,
                              variables[0].crs_wkt, geo)
    if verbose:
        print(f"Array '{name}' with shape ({', '.join(map(str, arr.shape))})")
    writer.group(gpath).update_attributes(_global_attributes(variables, name))

    for i, v in enumerate(variables, 1):
        if verbose:
            print(f"Copying data variable {i} of {len(variables)}")
        _copy(v, arr, root, writer)
    return arr


def copy_into(source, array: zarr.Array | str, store=None,
              memory_limit: int = 256 * 1024 * 1024) -> zarr.Array:
    """Copy a data variable into an existing Zarr array with the `cs`
    convention, at the position given by its coordinates, as ncdfCF
    `copy_to_geozarr()`.

    The array's axes must all be axes of the data variable (scalar axes of the
    variable may be dimensions of the array), with the dimensions of the
    variable in the same order. Along every axis the coordinates of the
    variable must be a contiguous run of those of the array.

    References to external coordinate arrays are resolved from the root of
    the store, so `array` must be opened through its store (e.g.
    `zarr.open_group(path)["tas"]`), not on its own with `zarr.open_array()`;
    alternatively pass its path in the store together with `store`.

    Args:
        source: A cf-python field, or the path of a netCDF file with a single
            data variable.
        array: The target `zarr.Array`, or its path in `store`.
        store: The Zarr store (or its root group) holding the array. Default:
            the store of `array`.
        memory_limit: Approximate number of bytes of data read at a time.

    Returns:
        `array`.

    Raises:
        ValueError: when the variable does not fit in the array as described.
    """
    if isinstance(source, (str, os.PathLike)):
        source = _select(read_fields(str(source)), None, source)
    if isinstance(array, str):
        if store is None:
            raise ValueError("Argument `store` is required when `array` is a path")
        root = open_store(store)
        array = root[array.strip("/")]
    else:
        root = open_store(store) if store is not None else zarr.open_group(array.store, mode="r+")
    _copy(describe(source), array, root, ZarrWriter(root, memory_limit))
    return array


def _copy(v: Variable, arr: zarr.Array, root: zarr.Group, writer: ZarrWriter) -> None:
    target = cs_axes(arr, root)
    dims = list(arr.metadata.dimension_names or [])
    var_axes = {a.name: a for a in v.axes}
    var_dims = [a.name for a in v.dim_axes]
    if not all(d in var_axes for d in dims):
        raise ValueError("The data variable does not have all the axes of the Zarr array")
    if [d for d in dims if d in var_dims] != var_dims:
        raise ValueError("The dimensions of the data variable are not axes of the Zarr array, in the same order")

    lo, hi = [], []
    for d in dims:
        t, a = target[d], var_axes[d]
        if t["kind"] == "ordinal":
            if a.length != t["length"]:
                raise ValueError(f"Axis '{d}' does not have the same length as in the Zarr array")
            lo.append(0)
            hi.append(t["length"])
            continue
        if not a.sets:
            raise ValueError(f"Axis '{d}' of the data variable has no coordinates")
        cs = a.sets[0]
        if t["kind"] == "time" and cs.time != t["time"]:
            raise ValueError(f"Axis '{d}' has a different time definition than in the Zarr array")
        low = _contiguous_in(cs.values, t["values"], t["kind"] == "string")
        if low is None:
            raise ValueError(f"Axis coordinates of '{d}' are not a contiguous subset of the Zarr array axis")
        lo.append(low)
        hi.append(low + cs.length)

    if v.missing_value is not None:
        arr.attrs["missing_value"] = json_number(v.missing_value, v.dtype)
    if v.valid_range is not None:
        arr.attrs["valid_range"] = v.valid_range
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        writer.copy_data(v.field, arr, lo, hi, [d in var_dims for d in dims], v.missing_value)

"""Convert a single netCDF file to Zarr, as ncdfCF `CFDataset$zarr()`."""

from __future__ import annotations

import os
import warnings

import cf
import zarr

from .model import Variable, describe
from .utils import history_entry, json_number, split_history
from .writer import ZarrWriter, parse_path, resolve


def open_store(store, mode: str = "a") -> zarr.Group:
    """The root group of a Zarr store: a path or store accepted by
    `zarr.open_group()`, or a `zarr.Group` that is used as given."""
    if isinstance(store, zarr.Group):
        return store
    return zarr.open_group(store, mode=mode, zarr_format=3)


def read_fields(path: str) -> list:
    """The data variables of a netCDF file as cf-python fields."""
    return list(cf.read(path, warnings=False))


def global_attributes(variables: list[Variable], source: str) -> dict:
    """Global attributes of a data set; `history` as an array of entries, most
    recent first: an entry for the conversion of file `source`, then the
    entries of the netCDF `history` attribute, if any."""
    atts: dict = {}
    for v in variables:
        for k, val in v.global_attributes.items():
            atts.setdefault(k, val)
    hist = atts.get("history")
    hist = split_history(hist) if isinstance(hist, str) else list(hist or [])
    name = os.path.basename(str(source))
    atts["history"] = [history_entry(f'Converted netCDF file "{name}" to Zarr')] + hist
    return atts


def convert(source: str, store, anchor_group: str = "/", external: str = "coordinates",
            geolocation: str = "geolocation", memory_limit: int = 256 * 1024 * 1024,
            verbose: bool = False) -> zarr.Group:
    """Convert a CF netCDF file to Zarr v3 with the `cs` convention.

    Every data variable of the file becomes a Zarr array in the group
    `anchor_group`, or in a subgroup of it that mirrors its netCDF group. The
    global attributes are set on `anchor_group`, those of netCDF groups on the
    corresponding Zarr groups. Coordinate values and boundary values that are
    regular or short are written inline in the `cs` attribute of the arrays;
    others are written to Zarr arrays in the group `external`, and 2-D
    auxiliary latitude/longitude grids to the group `geolocation`. Both are
    paths relative to `anchor_group` (they may start with ".." to place them
    outside of it) and are shared by all arrays of the data set: an array that
    already exists there is not written again but verified to be identical.

    Args:
        source: Path or URL of the netCDF file.
        store: Zarr store (path, URL or store object) or a `zarr.Group` to use
            as the root. An existing store is opened for writing.
        anchor_group: Absolute path of the group for the data set, created if
            it does not exist.
        external, geolocation: Group paths relative to `anchor_group`.
        memory_limit: Approximate number of bytes of data read at a time.
        verbose: Print progress.

    Returns:
        The anchor `zarr.Group`.

    Raises:
        ValueError: if `anchor_group` does not start with a slash, a group path
            goes beyond the root group, a node of the same name as a data
            variable already exists, or a shared secondary array exists with
            different values.
        NotImplementedError: for discrete sampling geometry files.
    """
    root = open_store(store)
    anchor = parse_path(anchor_group)
    ext_path = resolve(anchor, external)
    geo_path = resolve(anchor, geolocation)
    writer = ZarrWriter(root, memory_limit)

    fields = read_fields(source)
    variables = [describe(f) for f in fields]

    anchor_grp = writer.group(anchor)
    anchor_grp.update_attributes(global_attributes(variables, source))
    done_groups = set()
    for v in variables:
        if v.group and v.group not in done_groups:
            writer.group(anchor + v.group).update_attributes(v.group_attributes)
            done_groups.add(v.group)

    for i, v in enumerate(variables, 1):
        if verbose:
            print(f"Writing data variable {i} of {len(variables)}: {v.name}")
        write_variable(writer, v, anchor + v.group + (v.name,), ext_path, geo_path)
    return anchor_grp


def write_variable(writer: ZarrWriter, v: Variable, path, ext_path, geo_path) -> zarr.Array:
    """Create the Zarr array for `v` at `path` and copy its data."""
    atts = dict(v.attributes)
    if v.missing_value is not None:
        atts["missing_value"] = json_number(v.missing_value, v.dtype)
    if v.valid_range is not None:
        atts["valid_range"] = v.valid_range
    arr = writer.create_array(path, v.axes, v.dtype, atts, ext_path, geo_path, v.crs_wkt, v.geolocation)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        writer.copy_data(v.field, arr, [0] * len(v.shape), list(v.shape), [True] * len(v.shape),
                         v.missing_value)
    return arr

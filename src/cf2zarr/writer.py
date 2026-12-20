"""Write `cs`-described arrays to a Zarr v3 store."""

from __future__ import annotations

import math

import numpy as np
import zarr
from zarr.codecs import BloscCodec

from . import conventions as conv
from .model import Axis, CoordSet, Geolocation
from .utils import (
    EPS,
    MAX_EXPLICIT,
    MIN_COMPRESS,
    ZARR_FILL,
    is_regular,
    json_number,
    near,
    optimal_chunking,
    plan_slabs,
    zarr_dtype,
)

Path = tuple[str, ...]


def parse_path(path: str) -> Path:
    """An absolute Zarr group path ("/a/b") as a tuple."""
    if not path.startswith("/"):
        raise ValueError(f"Path to a Zarr group must start with a slash '/': {path!r}")
    return tuple(p for p in path.split("/") if p and p != ".")


def resolve(base: Path, rel: str) -> Path:
    """Resolve the relative group path `rel` (which may use "..") from `base`."""
    out = list(base)
    for p in rel.split("/"):
        if p in ("", "."):
            continue
        if p == "..":
            if not out:
                raise ValueError(f"Zarr group path '{rel}' goes beyond the root group")
            out.pop()
        else:
            out.append(p)
    return tuple(out)


def relative(from_node: Path, to_node: Path) -> str:
    """Relative path from the node `from_node` to the node `to_node`, per the
    `ref` convention: ".." is the group of `from_node`."""
    parent = from_node[:-1]
    n = 0
    while n < min(len(parent), len(to_node)) and parent[n] == to_node[n]:
        n += 1
    return "/".join([".."] * (1 + len(parent) - n) + list(to_node[n:]))


class ZarrWriter:
    """Writes arrays and groups into a Zarr v3 hierarchy rooted at `root`."""

    def __init__(self, root: zarr.Group, memory_limit: int = 256 * 1024 * 1024):
        self.root = root
        self.memory_limit = memory_limit

    def group(self, path: Path) -> zarr.Group:
        g = self.root
        for p in path:
            if p in g:
                g = g[p]
                if not isinstance(g, zarr.Group):
                    raise ValueError(f"Zarr node '{p}' is not a group")
            else:
                g = g.create_group(p)
        return g

    @staticmethod
    def _compressors(size: int):
        return [BloscCodec(cname="zstd", clevel=6, shuffle="shuffle")] if size > MIN_COMPRESS else None

    def write_or_verify(self, path: Path, values: np.ndarray, dims: list[str], attributes: dict,
                        chunks=None) -> None:
        """Write a secondary array (coordinates, boundaries, geolocation) at
        `path`, or verify that an existing array there is identical: secondary
        arrays are shared between the arrays that reference them."""
        grp = self.group(path[:-1])
        name = path[-1]
        values = np.asarray(values)
        is_str = values.dtype.kind in "USO"
        if name in grp:
            arr = grp[name]
            old = arr[...]
            ok = (isinstance(arr, zarr.Array) and tuple(arr.shape) == values.shape
                  and list(arr.metadata.dimension_names or []) == list(dims)
                  and arr.attrs.get("unit") == attributes.get("unit"))
            if ok:
                ok = (old.tolist() == values.astype(str).tolist() if is_str
                      else bool(np.all(near(old, values))))
            if not ok:
                raise ValueError(f"Incompatible array '/{'/'.join(path)}' already exists in the Zarr store")
            return
        dtype = str if is_str else values.dtype
        arr = grp.create_array(
            name, shape=values.shape, dtype=dtype,
            chunks=chunks or values.shape, fill_value=ZARR_FILL[zarr_dtype(values.dtype)],
            compressors=self._compressors(values.size), dimension_names=list(dims),
            attributes=attributes)
        arr[...] = values.astype(str) if is_str else values

    # ------------------------------------------------------------------
    # cs encoding

    def _values(self, cs: CoordSet, axis: Axis, ext_path: Path, array_path: Path, ext_name: str):
        """The `values` object of a coordinate set; external values are written."""
        v = cs.values
        n = cs.length
        if cs.kind != "string" and is_regular(v):
            inc = (v[-1] - v[0]) / (n - 1)
            if v.dtype.kind in "iu" and float(inc).is_integer():
                inc = int(inc)
            return {"regular": [json_number(v[0], v.dtype), json_number(inc, v.dtype)]}, False
        if n <= MAX_EXPLICIT:
            return {"explicit": [json_number(x, v.dtype) for x in v]}, False
        # Unit and time definition are cs fields of the referring coordinates
        node = ext_path + (ext_name,)
        self.write_or_verify(node, v, [axis.name], dict(cs.attributes))
        return {"external": conv.ref(relative(array_path, node))}, True

    def _boundaries(self, cs: CoordSet, axis: Axis, ext_path: Path, array_path: Path, ext_name: str):
        """The `boundaries` object of a coordinate set, or None for points.
        Regular when the offsets of the lower and upper boundary from the
        coordinate are constant; otherwise the boundary values are written as a
        (2, n) array with the lower and upper values."""
        if cs.bounds is None or cs.kind == "string":
            return None, False
        b = np.asarray(cs.bounds, dtype=float)
        lo, hi = b.min(axis=1), b.max(axis=1)
        v = cs.values.astype(float)
        below, above = lo - v, hi - v
        tol = EPS * max(float(np.max(hi - lo)), 1e-12)
        if (np.all(np.abs(below - below[0]) <= tol) and np.all(np.abs(above - above[0]) <= tol)
                and below[0] <= 0 <= above[0]):
            if below[0] == 0 and above[0] == 0:
                return None, False
            return {"regular": [json_number(below[0], cs.values.dtype),
                                json_number(above[0], cs.values.dtype)]}, False
        node = ext_path + (f"{ext_name}_bounds",)
        self.write_or_verify(node, np.stack([lo, hi]).astype(cs.bounds.dtype), ["bnds", axis.name],
                             dict(cs.bounds_attributes))
        return {"external": conv.ref(relative(array_path, node))}, True

    def encode_axis(self, axis: Axis, ext_path: Path, array_path: Path) -> tuple[dict, bool]:
        """The `cs` axis object of `axis`, writing any external arrays."""
        out: dict = {}
        if axis.abbreviation:
            out["abbreviation"] = axis.abbreviation
        uses_ref = False
        multi = len(axis.sets) > 1
        crds = []
        for k, cs in enumerate(axis.sets):
            ext_name = axis.name if k == 0 else cs.name
            obj: dict = {}
            if multi:
                obj["name"] = cs.name
            if cs.kind != "string" and axis.direction:
                obj["direction"] = axis.direction
            if cs.kind == "numeric":
                obj["unit"] = cs.unit
            elif cs.kind == "time":
                obj["time"] = dict(cs.time)
            obj["values"], ext = self._values(cs, axis, ext_path, array_path, ext_name)
            bnds, bext = self._boundaries(cs, axis, ext_path, array_path, ext_name)
            if bnds is not None:
                obj["boundaries"] = bnds
            if not ext and cs.attributes:
                obj["attributes"] = cs.attributes
            uses_ref |= ext or bext
            crds.append(obj)
        if crds:
            out["coordinates"] = crds
        return out, uses_ref

    def write_geolocation(self, geo: Geolocation, geo_path: Path, array_path: Path) -> dict:
        """Write the geolocation arrays and return the `geolocation` object."""
        chunks = optimal_chunking(geo.x.shape)
        refs = {}
        for key, name, vals, atts, bvals, bname, batts in (
                ("x", geo.names[0], geo.x, geo.attributes[0], geo.x_bounds,
                 geo.bounds_names and geo.bounds_names[0], geo.bounds_attributes[0]),
                ("y", geo.names[1], geo.y, geo.attributes[1], geo.y_bounds,
                 geo.bounds_names and geo.bounds_names[1], geo.bounds_attributes[1])):
            node = geo_path + (name,)
            self.write_or_verify(node, vals, geo.dims, atts, chunks)
            refs[key] = {"values": conv.ref(relative(array_path, node))}
            if bvals is not None:
                bnode = geo_path + (bname,)
                batts = dict(batts, unit="degree")
                self.write_or_verify(bnode, bvals, geo.dims + ["vertices"], batts, chunks + [4])
                refs[key]["boundaries"] = conv.ref(relative(array_path, bnode))
        refs["id"] = {"proj:code": "OGC:CRS84"}
        return {"geodetic": refs}

    def cs_attributes(self, axes: list[Axis], array_path: Path, ext_path: Path, geo_path: Path,
                      crs_wkt: str | None = None, geolocation: Geolocation | None = None) -> dict:
        """Convention registrations and the `cs` object for an array with `axes`.

        Axes are grouped in CRS objects by abbreviation: X and Y in a planar
        CRS (with the WKT2 of the grid mapping as its `id` and any geolocation),
        Z in a vertical CRS, T in a temporal CRS and all others in an undefined
        CRS."""
        atts: dict = {}
        conv.register(atts, conv.CS)
        encoded = {}
        uses_ref = False
        for ax in axes:
            encoded[ax.name], r = self.encode_axis(ax, ext_path, array_path)
            uses_ref |= r

        def pick(*abbr):
            return {ax.name: encoded[ax.name] for a in abbr for ax in axes if ax.abbreviation == a}

        crs = []
        planar = pick("X", "Y")
        if planar:
            obj = {"type": "planar", "axes": planar}
            if crs_wkt:
                obj["id"] = {"proj:wkt2": crs_wkt}
                conv.register(atts, conv.PROJ)
            if geolocation is not None:
                obj["geolocation"] = self.write_geolocation(geolocation, geo_path, array_path)
                conv.register(atts, conv.GEOLOCATION, conv.PROJ)
                uses_ref = True
            crs.append(obj)
        for typ, abbr in (("vertical", "Z"), ("temporal", "T")):
            if a := pick(abbr):
                crs.append({"type": typ, "axes": a})
        if other := {ax.name: encoded[ax.name] for ax in axes if ax.abbreviation is None}:
            crs.append({"type": "undefined", "axes": other})
        if uses_ref:
            conv.register(atts, conv.REF)
        atts["cs"] = {"crs": crs}
        return atts

    def create_array(self, path: Path, axes: list[Axis], dtype: np.dtype, attributes: dict,
                     ext_path: Path, geo_path: Path, crs_wkt=None, geolocation=None) -> zarr.Array:
        """Create the Zarr array at `path` for data with `axes` (the dimensional
        axes in order, then scalar axes) with the `cs` convention. The array is
        filled with the Zarr fill value for its data type."""
        dims = [a for a in axes if a.is_dim]
        shape = [a.length for a in dims]
        weights = [a.chunk_weight or 1 for a in dims]
        atts = self.cs_attributes(axes, path, ext_path, geo_path, crs_wkt, geolocation)
        atts.update(attributes)
        grp = self.group(path[:-1])
        if path[-1] in grp:
            raise ValueError(f"A node '/{'/'.join(path)}' already exists in the Zarr store")
        zdt = zarr_dtype(dtype)
        return grp.create_array(
            path[-1], shape=shape, dtype=str if zdt == "string" else dtype,
            chunks=optimal_chunking(shape, weights), fill_value=ZARR_FILL[zdt],
            compressors=self._compressors(math.prod(shape)),
            chunk_key_encoding={"name": "default", "separator": "."},
            dimension_names=[a.name for a in dims], attributes=atts)

    def copy_data(self, source, arr: zarr.Array, lo, hi, is_dim, missing_value=None) -> None:
        """Copy the data of cf-python construct `source` into the window [lo,
        hi) of `arr`, in chunk-aligned slabs that fit in the memory limit.

        `is_dim` flags the dimensions of `arr` that are dimensions of `source`;
        the others are scalar axes of `source` (length 1 in the window). Masked
        cells are written as `missing_value` or, when None, the Zarr fill
        value."""
        fill = arr.metadata.fill_value if missing_value is None else missing_value
        itemsize = max(np.dtype(arr.dtype).itemsize if arr.dtype.kind not in "TUSO" else 8, 8)
        for slab in plan_slabs(lo, hi, arr.chunks, self.memory_limit, itemsize):
            local = tuple(slice(s.start - o, s.stop - o) for s, o, d in zip(slab, lo, is_dim, strict=True) if d)
            block = source.data[local].array if local else source.data.array
            block = np.ma.filled(block, fill) if np.ma.isMaskedArray(block) else block
            block = np.asarray(block).reshape([s.stop - s.start for s in slab])
            arr[slab] = block.astype(arr.dtype) if arr.dtype.kind not in "TUSO" else block.astype(str)

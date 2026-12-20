"""Describe a cf-python Field in terms of the `cs` convention.

A `Variable` holds everything needed to write one CF data variable to Zarr:
its axes (dimensional first, in data order, then scalar axes), each with zero
or more coordinate sets, its CRS, its geolocation arrays and its attributes.
Nothing is written here; see `writer`.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from dataclasses import field as dc_field

import netCDF4
import numpy as np

from .utils import jsonable

# CF attributes that are not copied. Of a data variable: those covered by
# `cs` (coordinates, grid_mapping) and by the GeoZarr missing-data encoding, and
# the netCDF packing attributes. Of a coordinate variable: those covered by `cs`
# fields (abbreviation, unit, time, direction, boundaries, parametric) and
# actual_range, which follows from the values.
_DATA_DROP = {"_FillValue", "missing_value", "scale_factor", "add_offset", "valid_range",
              "valid_min", "valid_max", "coordinates", "grid_mapping", "bounds"}
_COORD_DROP = {"axis", "units", "bounds", "coordinate_defines", "actual_range",
               "formula_terms", "computed_standard_name"}
_TIME_DROP = {"calendar", "climatology"}
_VERTICAL_DROP = {"positive"}

_DEGREE_RE = re.compile(r"^degrees?(_?(east|E|north|N))?$")

# Time units, by the spellings that UDUNITS/CF allow, to the singular name that
# the cs convention writes
_TIME_UNITS = {
    "years": "year", "year": "year", "yr": "year", "a": "year",
    "months": "month", "month": "month", "mon": "month",
    "days": "day", "day": "day", "d": "day",
    "hours": "hour", "hour": "hour", "hr": "hour", "h": "hour",
    "minutes": "minute", "minute": "minute", "min": "minute",
    "seconds": "second", "second": "second", "sec": "second", "s": "second",
}


def time_unit(unit: str) -> str:
    """The cs time unit for a time unit spelling: always singular. Used both
    for writing and, so that plural units are accepted, for reading."""
    return _TIME_UNITS.get(unit, unit)


def basename(ncvar: str | None) -> str | None:
    """netCDF name without its group path, as cf-python reports it for
    variables in groups (e.g. "/model/lat" -> "lat")."""
    return None if ncvar is None else ncvar.rsplit("/", 1)[-1]


def drop_attributes(props: dict, drop: set) -> dict:
    """Copy of `props` without the names in `drop` and without names starting
    with an underscore (netCDF library attributes such as `_ChunkSizes`)."""
    return {k: v for k, v in props.items() if k not in drop and not k.startswith("_")}


def unit_of(props: dict) -> str:
    """The `cs` unit of a numeric coordinate, from its CF `units` attribute, as
    ncdfCF `.axis_unit()`: "1" when absent, and "degree" for degrees and for
    the CF pseudo-units degrees_north/east (units are written singular)."""
    u = props.get("units")
    if u is None or u == "":
        return "1"
    return "degree" if _DEGREE_RE.match(str(u)) else str(u)


@dataclass
class CoordSet:
    """One set of coordinates along an axis."""

    name: str
    kind: str                         # "numeric", "time" or "string"
    values: np.ndarray                # 1-D
    unit: str | None = None           # numeric only
    time: dict | None = None          # {"unit", "epoch", "calendar"}, time only
    bounds: np.ndarray | None = None  # (n, 2), numeric and time only
    attributes: dict = dc_field(default_factory=dict)
    bounds_attributes: dict = dc_field(default_factory=dict)

    @property
    def length(self) -> int:
        return int(self.values.shape[0])


@dataclass
class Axis:
    """An axis of the coordinate set. `sets` is empty for an ordinal axis (a
    netCDF dimension without coordinate variable or labels)."""

    name: str
    length: int
    abbreviation: str | None = None   # "X", "Y", "Z", "T" or None
    sets: list[CoordSet] = dc_field(default_factory=list)
    is_dim: bool = True
    vertical_direction: str | None = None  # "UP"/"DOWN" for Z axes
    chunk_weight: float | None = None

    @property
    def direction(self) -> str | None:
        """Direction of increasing coordinate values (OGC Table 48), for the
        first coordinate set. None for string-valued and ordinal axes."""
        if not self.sets or self.sets[0].kind == "string":
            return None
        return {"X": "EAST", "Y": "NORTH", "T": "FUTURE", "Z": self.vertical_direction or "DOWN"}.get(
            self.abbreviation, "OTHER")


@dataclass
class Geolocation:
    """Geodetic geolocation arrays from 2-D CF auxiliary latitude/longitude."""

    dims: list[str]                   # dimension names of the 2-D arrays
    x: np.ndarray                     # longitude
    y: np.ndarray                     # latitude
    names: tuple[str, str]
    attributes: tuple[dict, dict]
    x_bounds: np.ndarray | None = None  # dims + (4,)
    y_bounds: np.ndarray | None = None
    bounds_names: tuple[str, str] | None = None
    bounds_attributes: tuple[dict, dict] = ({}, {})


@dataclass
class Variable:
    """A CF data variable, described for writing with the `cs` convention."""

    field: object                     # the cf.Field
    name: str
    group: tuple[str, ...]            # netCDF group path
    axes: list[Axis]                  # dimensional axes first, then scalar
    dtype: np.dtype
    attributes: dict
    missing_value: object | None
    valid_range: list[float] | None
    crs_wkt: str | None
    geolocation: Geolocation | None
    global_attributes: dict
    group_attributes: dict

    @property
    def dim_axes(self) -> list[Axis]:
        return [a for a in self.axes if a.is_dim]

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(a.length for a in self.dim_axes)


# ---------------------------------------------------------------------------

def time_definition(units) -> dict:
    """The `cs` time object from a cfunits `Units` instance with reference time:
    the unit as named by CFtime, the epoch in ISO 8601 (time of day only when
    not midnight) and the calendar ("gregorian" is given by its CF name
    "standard")."""
    unit = units.units.split(" since ", 1)[0].strip()
    unit = time_unit(unit)
    ref = units.reftime
    epoch = f"{ref.year:04d}-{ref.month:02d}-{ref.day:02d}"
    if (ref.hour, ref.minute, ref.second, ref.microsecond) != (0, 0, 0, 0):
        epoch += f"T{ref.hour:02d}:{ref.minute:02d}:{ref.second:02d}"
        if ref.microsecond:
            epoch += f".{ref.microsecond:06d}".rstrip("0")
    calendar = getattr(units, "calendar", None) or "standard"
    if calendar == "gregorian":
        calendar = "standard"
    return {"unit": unit, "epoch": epoch, "calendar": calendar}


def _bounds(c) -> tuple[np.ndarray | None, dict]:
    if not c.has_bounds():
        return None, {}
    b = c.bounds
    # The unit and time definition are those of the coordinates (cs fields)
    props = drop_attributes(b.properties(), {"calendar", "units"})
    return np.asarray(b.array), props


def _coord_set(c, axis_abbr: str | None) -> CoordSet:
    """A coordinate set from a 1-D cf-python coordinate construct."""
    name = basename(c.nc_get_variable(None)) or c.identity()
    values = np.asarray(c.array).reshape(-1)
    props = c.properties()
    if values.dtype.kind in "USO":
        return CoordSet(name, "string", values.astype(str),
                        attributes=jsonable(drop_attributes(props, set())))
    bounds, battrs = _bounds(c)
    if c.Units.isreftime:
        time = time_definition(c.Units)
        if c.is_climatology():
            time["climatology"] = True
        return CoordSet(name, "time", values, time=time, bounds=bounds,
                        attributes=jsonable(drop_attributes(props, _COORD_DROP | _TIME_DROP)),
                        bounds_attributes=jsonable(battrs))
    drop = _COORD_DROP | (_VERTICAL_DROP if axis_abbr == "Z" else set())
    return CoordSet(name, "numeric", values, unit=unit_of(props), bounds=bounds,
                    attributes=jsonable(drop_attributes(props, drop)),
                    bounds_attributes=jsonable(battrs))


def _abbreviation(c) -> str | None:
    for a in "XYZT":
        if getattr(c, a):
            return a
    return None


def _is_lat(c) -> bool:
    return c.get_property("standard_name", None) == "latitude" or \
        str(c.get_property("units", "")).startswith("degrees_n")


def _is_lon(c) -> bool:
    return c.get_property("standard_name", None) == "longitude" or \
        str(c.get_property("units", "")).startswith("degrees_e")


def cell_methods_string(f, axis_names: dict) -> str | None:
    """The CF `cell_methods` attribute, rebuilt from the cell method
    constructs with netCDF names for the axes (cfdm prefixes group paths to the
    raw attribute)."""
    out = []
    for cm in f.cell_methods(todict=True).values():
        cm = cm.copy()
        cm.set_axes([axis_names.get(a, a) for a in cm.get_axes(())])
        out.append(str(cm))
    return " ".join(out) if out else None


def crs_wkt(f) -> str | None:
    """WKT2 of the grid mapping of a field: its `crs_wkt` attribute if given,
    otherwise derived from the grid mapping attributes with pyproj."""
    for ref in f.coordinate_references(todict=True).values():
        params = dict(ref.coordinate_conversion.parameters())
        if "grid_mapping_name" not in params:
            continue  # e.g. a parametric vertical coordinate
        params.update(ref.datum.parameters())
        if params.get("crs_wkt"):
            return str(params["crs_wkt"])
        from pyproj import CRS

        cf_params = {k: (v.tolist() if isinstance(v, np.ndarray) else
                         v.item() if isinstance(v, np.generic) else v) for k, v in params.items()}
        try:
            return CRS.from_cf(cf_params).to_wkt("WKT2_2019")
        except Exception as e:  # pragma: no cover - depends on pyproj coverage of CF
            warnings.warn(f"Grid mapping '{params['grid_mapping_name']}' could not be converted "
                          f"to WKT2: {e}; no CRS is recorded")
    return None


def missing_encoding(f, dtype: np.dtype) -> tuple[object | None, list[float] | None]:
    """Translate the CF missing data and valid range attributes into the GeoZarr
    encoding, as ncdfCF `.cf_missing_encoding()`.

    The `missing_value` is taken from `missing_value` (first element) or else
    from a `_FillValue` that differs from the netCDF library default. Packed
    variables get none. `valid_range` is in unpacked units; `valid_range` takes
    precedence over `valid_min`/`valid_max`, and a missing bound is the largest
    finite double. The raw netCDF attributes are read from the cf-python data
    source, as cf-python drops the packing attributes from the field.
    """
    if dtype.kind in "USO":
        return None, None
    try:
        raw = f.data.source().get_attributes()
    except Exception:  # pragma: no cover - data not from a netCDF file
        raw = f.properties()

    def att(name):
        v = raw.get(name)
        return None if v is None else np.atleast_1d(v)

    packed = "scale_factor" in raw or "add_offset" in raw
    mv = None
    if not packed:
        if (m := att("missing_value")) is not None:
            mv = m[0]
        elif (fv := att("_FillValue")) is not None:
            default = netCDF4.default_fillvals.get(fv.dtype.str[1:])
            if default is None or not np.isclose(float(fv[0]), float(default), rtol=1e-5):
                mv = fv[0]
    if mv is not None:
        mv = np.asarray(mv).astype(dtype).item()

    vr = att("valid_range")
    if vr is None:
        vmin, vmax = att("valid_min"), att("valid_max")
        if vmin is not None or vmax is not None:
            big = np.finfo(np.float64).max
            vr = np.array([vmin[0] if vmin is not None else -big, vmax[0] if vmax is not None else big],
                          dtype=float)
    if vr is not None:
        vr = vr[:2].astype(float)
        if packed:
            # Unpack the given bounds; an absent bound stays unbounded
            scale = float(np.atleast_1d(raw.get("scale_factor", 1))[0])
            offset = float(np.atleast_1d(raw.get("add_offset", 0))[0])
            big = np.finfo(np.float64).max
            given = np.abs(vr) != big
            vr = np.where(given, vr * scale + offset, vr)
            if scale < 0:
                vr = vr[::-1]
        vr = [float(x) for x in vr]
    return mv, vr


def describe(f) -> Variable:
    """Describe a cf-python Field for writing with the `cs` convention."""
    if f.nc_global_attributes().get("featureType") or f.get_property("featureType", None):
        raise NotImplementedError("Discrete sampling geometries are not supported")

    name = basename(f.nc_get_variable(None)) or f.identity()
    data_axes = list(f.get_data_axes())
    domain_axes = f.domain_axes(todict=True)
    dcs = f.dimension_coordinates(todict=True)
    auxs = f.auxiliary_coordinates(todict=True)
    dc_by_axis = {f.get_data_axes(k)[0]: c for k, c in dcs.items()}

    # Axis names: netCDF dimension name, else the name of the coordinate
    names = {}
    for key, da in domain_axes.items():
        nm = basename(da.nc_get_dimension(None))
        if nm is None and key in dc_by_axis:
            nm = basename(dc_by_axis[key].nc_get_variable(None))
        names[key] = nm or key
    # Names used in cell_methods: the coordinate variable, else the dimension
    cm_names = {k: basename(dc_by_axis[k].nc_get_variable(None)) if k in dc_by_axis else names[k]
                for k in domain_axes}

    # 2-D auxiliary latitude/longitude grid -> geolocation
    geo = None
    lat = [c for k, c in auxs.items() if len(f.get_data_axes(k)) == 2 and _is_lat(c)]
    lon = [c for k, c in auxs.items() if len(f.get_data_axes(k)) == 2 and _is_lon(c)]
    grid_axes = None
    if lat and lon:
        klat = next(k for k, c in auxs.items() if c is lat[0])
        klon = next(k for k, c in auxs.items() if c is lon[0])
        grid_axes = f.get_data_axes(klon)
        if tuple(f.get_data_axes(klat)) != tuple(grid_axes):
            # Same grid in transposed order: not expected in CF data
            raise ValueError("The auxiliary latitude and longitude arrays have different dimensions")
        geo = _geolocation(lon[0], lat[0], [names[a] for a in grid_axes])

    axes = []
    for key in data_axes + [k for k in domain_axes if k not in data_axes]:
        is_dim = key in data_axes
        dc = dc_by_axis.get(key)
        abbr = _abbreviation(dc) if dc is not None else None
        sets = [_coord_set(dc, abbr)] if dc is not None else []
        for k, c in auxs.items():
            if tuple(f.get_data_axes(k)) == (key,):
                if np.dtype(c.dtype).kind in "USO":
                    sets.append(_coord_set(c, None))
                else:
                    warnings.warn(f"Numeric auxiliary coordinate '{basename(c.nc_get_variable(None))}' "
                                  f"of '{name}' is not written")
        if not is_dim and not sets:
            continue
        axis_name = names[key] if is_dim else sets[0].name
        vdir = None
        if abbr == "Z" and dc is not None:
            positive = dc.get_property("positive", None)
            vdir = str(positive).upper() if positive else "DOWN"
        axes.append(Axis(axis_name, domain_axes[key].size, abbr, sets, is_dim, vdir))

    # Axes of a curvilinear grid without orientation: as ncdfCF, the last
    # netCDF dimension of the grid is X, the one before it Y.
    if grid_axes is not None:
        by_name = {a.name: a for a in axes}
        for nm, ab in zip([names[a] for a in grid_axes], ("Y", "X"), strict=True):
            if by_name[nm].abbreviation is None:
                by_name[nm].abbreviation = ab

    for kind, constructs in (("Cell measure", f.cell_measures(todict=True)),
                             ("Field ancillary", f.field_ancillaries(todict=True)),
                             ("Domain ancillary", f.domain_ancillaries(todict=True))):
        for c in constructs.values():
            warnings.warn(f"{kind} '{basename(c.nc_get_variable(None)) or c.identity()}' of '{name}' "
                          "is not written")

    dtype = np.dtype(f.dtype)
    mv, vr = missing_encoding(f, dtype)

    # cf-python merges global and group attributes into the field properties:
    # those that the variable does not override are not its own
    globals_ = {k: (v if v is not None else f.get_property(k, None))
                for k, v in f.nc_global_attributes(values=True).items()}
    groups_ = dict(f.nc_group_attributes(values=True))
    inherited = {**globals_, **groups_}
    atts = {k: v for k, v in f.properties().items()
            if not (k in inherited and _same(v, inherited[k]))}
    atts = jsonable(drop_attributes(atts, _DATA_DROP))
    cms = cell_methods_string(f, cm_names)
    if cms:
        atts["cell_methods"] = cms

    return Variable(
        field=f, name=name, group=tuple(f.nc_variable_groups()), axes=axes, dtype=dtype,
        attributes=atts, missing_value=mv, valid_range=vr, crs_wkt=crs_wkt(f), geolocation=geo,
        global_attributes=jsonable(globals_),
        group_attributes=jsonable(groups_),
    )


def _same(a, b) -> bool:
    try:
        return bool(np.array_equal(np.asarray(a), np.asarray(b)))
    except Exception:  # pragma: no cover
        return False


def _geolocation(lon, lat, dims) -> Geolocation:
    def atts(c):
        a = drop_attributes(c.properties(), {"bounds", "units"})
        a["unit"] = "degree"
        return jsonable(a)

    g = Geolocation(dims=dims, x=np.asarray(lon.array), y=np.asarray(lat.array),
                    names=(basename(lon.nc_get_variable()), basename(lat.nc_get_variable())),
                    attributes=(atts(lon), atts(lat)))
    if lon.has_bounds() and lat.has_bounds() and lon.bounds.shape[-1] == 4 and lat.bounds.shape[-1] == 4:
        g.x_bounds, bx = _bounds(lon)
        g.y_bounds, by = _bounds(lat)
        g.bounds_names = (basename(lon.bounds.nc_get_variable(None)) or f"{g.names[0]}_bnds",
                          basename(lat.bounds.nc_get_variable(None)) or f"{g.names[1]}_bnds")
        g.bounds_attributes = (bx, by)
    return g

"""Build small synthetic CF netCDF files covering cases the ncdfCF test files don't."""
import netCDF4
import numpy as np


def _time(ds, values, bounds=None, units="days since 2000-01-01", calendar="standard"):
    ds.createDimension("time", len(values))
    t = ds.createVariable("time", "f8", ("time",))
    t.standard_name, t.units, t.calendar, t.axis = "time", units, calendar, "T"
    t[:] = values
    if bounds is not None:
        if "bnds" not in ds.dimensions:
            ds.createDimension("bnds", 2)
        t.bounds = "time_bnds"
        ds.createVariable("time_bnds", "f8", ("time", "bnds"))[:] = bounds


def monthly(path, year0, nyears, member=None, history="2024-01-01T00:00:00Z: created"):
    """Monthly means, standard calendar: irregular time with irregular bounds,
    descending latitude, labelled 'region' dimension without coordinate
    variable, optional scalar 'realization' coordinate."""
    from datetime import date
    starts = [date(y, m, 1) for y in range(year0, year0 + nyears) for m in range(1, 13)]
    ends = starts[1:] + [date(year0 + nyears, 1, 1)]
    e = date(2000, 1, 1)
    lo = np.array([(s - e).days for s in starts], float)
    hi = np.array([(s - e).days for s in ends], float)
    with netCDF4.Dataset(path, "w") as ds:
        ds.Conventions = "CF-1.11"
        ds.title = "synthetic monthly"
        ds.history = history
        ds.source = f"member {member}" if member is not None else "single"
        _time(ds, (lo + hi) / 2, np.stack([lo, hi], 1))
        ds.createDimension("lat", 4)
        lat = ds.createVariable("lat", "f4", ("lat",))
        lat.standard_name, lat.units = "latitude", "degrees_north"
        lat[:] = [45.0, 44.5, 44.0, 43.5]
        ds.createDimension("lon", 5)
        lon = ds.createVariable("lon", "f4", ("lon",))
        lon.standard_name, lon.units = "longitude", "degrees_east"
        lon[:] = [10.0, 10.5, 11.0, 11.5, 12.0]
        ds.createDimension("region", 3)
        ds.createDimension("strlen", 8)
        reg = ds.createVariable("region_name", str, ("region",))
        reg.long_name = "region name"
        for i, s in enumerate(["north", "centre", "south"]):
            reg[i] = s
        coords = "region_name"
        if member is not None:
            r = ds.createVariable("realization", "i4", ())
            r.standard_name, r.units = "realization", "1"
            r.assignValue(member)
            coords += " realization"
        v = ds.createVariable("tas", "f4", ("time", "region", "lat", "lon"), fill_value=1e20)
        v.standard_name, v.units, v.cell_methods = "air_temperature", "K", "time: mean"
        v.coordinates = coords
        v.missing_value = np.float32(1e20)
        rng = np.random.default_rng(year0 + (member or 0))
        data = rng.normal(280, 5, v.shape).astype("f4")
        data[0, 0, 0, 0] = 1e20  # one missing cell
        v[:] = data


def climatology(path, months=range(1, 13), year0=1991, nyears=30):
    """Monthly climatology over `nyears` years from `year0`, noleap calendar:
    time in the middle of each month of the first year, climatology bounds from
    the start of the month in the first year to its end in the last year."""
    starts = np.cumsum([0, 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
    m = np.asarray(list(months)) - 1
    lo = starts[m].astype(float)
    hi = starts[m + 1] + 365.0 * (nyears - 1)
    with netCDF4.Dataset(path, "w") as ds:
        ds.Conventions = "CF-1.11"
        _time(ds, (starts[m] + starts[m + 1]) / 2, None, units=f"days since {year0}-01-01", calendar="noleap")
        ds.createDimension("bnds", 2)
        ds["time"].climatology = "climatology_bnds"
        ds.createVariable("climatology_bnds", "f8", ("time", "bnds"))[:] = np.stack([lo, hi], 1)
        ds.createDimension("lat", 2)
        lat = ds.createVariable("lat", "f4", ("lat",))
        lat.standard_name, lat.units = "latitude", "degrees_north"
        lat[:] = [40.0, 41.0]
        v = ds.createVariable("tas", "f4", ("time", "lat"))
        v.standard_name, v.units = "air_temperature", "K"
        v.cell_methods = "time: mean within years time: mean over years"
        v[:] = np.arange(len(m) * 2, dtype="f4").reshape(len(m), 2)


def curvilinear(path):
    """Rotated-pole grid with 2-D lat/lon and 4-vertex bounds, inside a netCDF group."""
    with netCDF4.Dataset(path, "w") as ds:
        ds.Conventions = "CF-1.11"
        ds.history = "Mon Jan 01 00:00:00 2024: made\nTue Jan 02 00:00:00 2024: edited"
        g = ds.createGroup("model")
        g.comment = "subgroup"
        _time(g, np.arange(3) + 0.5, np.stack([np.arange(3.), np.arange(3.) + 1], 1), calendar="360_day")
        g.createDimension("rlat", 3)
        g.createDimension("rlon", 4)
        rlat = g.createVariable("rlat", "f8", ("rlat",))
        rlat.standard_name, rlat.units, rlat.axis = "grid_latitude", "degrees", "Y"
        rlat[:] = [-1.0, 0.0, 1.0]
        rlon = g.createVariable("rlon", "f8", ("rlon",))
        rlon.standard_name, rlon.units, rlon.axis = "grid_longitude", "degrees", "X"
        rlon[:] = [-1.5, -0.5, 0.5, 1.5]
        rp = g.createVariable("rotated_pole", "i4", ())
        rp.grid_mapping_name = "rotated_latitude_longitude"
        rp.grid_north_pole_latitude = 39.25
        rp.grid_north_pole_longitude = -162.0
        g.createDimension("nv", 4)
        lat = g.createVariable("lat", "f8", ("rlat", "rlon"))
        lat.standard_name, lat.units, lat.bounds = "latitude", "degrees_north", "lat_vertices"
        lon = g.createVariable("lon", "f8", ("rlat", "rlon"))
        lon.standard_name, lon.units, lon.bounds = "longitude", "degrees_east", "lon_vertices"
        yy, xx = np.meshgrid(rlat[:], rlon[:], indexing="ij")
        lat[:] = 50 + yy + 0.1 * xx
        lon[:] = 10 + xx - 0.1 * yy
        off = np.array([[-.5, -.5], [.5, -.5], [.5, .5], [-.5, .5]])  # (dx, dy) anticlockwise
        g.createVariable("lat_vertices", "f8", ("rlat", "rlon", "nv"))[:] = \
            np.stack([50 + (yy + dy) + 0.1 * (xx + dx) for dx, dy in off], -1)
        g.createVariable("lon_vertices", "f8", ("rlat", "rlon", "nv"))[:] = \
            np.stack([10 + (xx + dx) - 0.1 * (yy + dy) for dx, dy in off], -1)
        v = g.createVariable("pr", "i2", ("time", "rlat", "rlon"), fill_value=np.int16(-32767))
        v.standard_name, v.units = "precipitation_flux", "kg m-2 s-1"
        v.grid_mapping, v.coordinates = "rotated_pole", "lat lon"
        v.scale_factor, v.add_offset = np.float32(1e-6), np.float32(0.0)
        v.valid_min = np.int16(0)
        v[:] = np.arange(36, dtype=float).reshape(3, 3, 4) * 1e-6


if __name__ == "__main__":
    import sys
    out = sys.argv[1]
    monthly(f"{out}/tas_monthly_2001-2003.nc", 2001, 3)
    curvilinear(f"{out}/pr_curvilinear_groups.nc")


def split_time(src, out_pattern, ranges, dim="time"):
    """Copy `src` into several files, each with a slice [a, b) of dimension
    `dim`; everything else is copied verbatim. Returns the file names."""
    out = []
    with netCDF4.Dataset(src) as s:
        for i, (a, b) in enumerate(ranges):
            fn = out_pattern.format(i)
            with netCDF4.Dataset(fn, "w") as d:
                d.setncatts({k: s.getncattr(k) for k in s.ncattrs()})
                for n, dm in s.dimensions.items():
                    d.createDimension(n, (b - a) if n == dim else len(dm))
                for n, v in s.variables.items():
                    fill = v.getncattr("_FillValue") if "_FillValue" in v.ncattrs() else None
                    nv = d.createVariable(n, v.datatype, v.dimensions, fill_value=fill)
                    nv.set_auto_maskandscale(False)
                    v.set_auto_maskandscale(False)
                    nv.setncatts({k: v.getncattr(k) for k in v.ncattrs() if k != "_FillValue"})
                    idx = tuple(slice(a, b) if dn == dim else slice(None) for dn in v.dimensions)
                    nv[:] = v[idx] if v.dimensions else v.getValue()
            out.append(fn)
    return out


def misc(path):
    """Edge cases: ordinal axis, numeric auxiliary coordinate, crs_wkt, pressure
    levels without `positive`, time units with a time of day, packed data with
    negative scale and a valid_range, a non-default _FillValue."""
    from pyproj import CRS
    with netCDF4.Dataset(path, "w") as ds:
        ds.Conventions = "CF-1.11"
        _time(ds, [0.0, 1.0], units="hours since 2000-01-01 06:30:00", calendar="gregorian")
        ds.createDimension("plev", 2)
        p = ds.createVariable("plev", "f8", ("plev",))
        p.standard_name, p.units = "air_pressure", "Pa"
        p[:] = [100000.0, 85000.0]
        ds.createDimension("station", 3)
        el = ds.createVariable("elevation", "f4", ("station",))
        el.standard_name, el.units = "height_above_mean_sea_level", "m"
        el[:] = [10, 20, 30]
        ds.createDimension("y", 2)
        ds.createDimension("x", 3)
        y = ds.createVariable("y", "f8", ("y",))
        y.standard_name, y.units, y[:] = "projection_y_coordinate", "m", [0.0, 1000.0]
        x = ds.createVariable("x", "f8", ("x",))
        x.standard_name, x.units, x[:] = "projection_x_coordinate", "m", [0.0, 1000.0, 2000.0]
        gm = ds.createVariable("crs", "i4", ())
        gm.grid_mapping_name = "transverse_mercator"
        gm.crs_wkt = CRS.from_epsg(32631).to_wkt("WKT2_2019")
        a = ds.createVariable("a", "f8", ("time", "plev", "station"), fill_value=-1.0)
        a.units, a.coordinates = "1", "elevation"
        a[:] = np.arange(12.0).reshape(2, 2, 3)
        b = ds.createVariable("b", "i2", ("time", "y", "x"))
        b.units, b.grid_mapping = "K", "crs"
        b.scale_factor, b.add_offset = -0.5, 300.0
        b.valid_range = np.array([-100, 100], "i2")
        b[:] = np.full((2, 2, 3), 290.0)


def dsg(path):
    with netCDF4.Dataset(path, "w") as ds:
        ds.Conventions, ds.featureType = "CF-1.11", "timeSeries"
        ds.createDimension("time", 2)
        t = ds.createVariable("time", "f8", ("time",))
        t.standard_name, t.units = "time", "days since 2000-01-01"
        t[:] = [0, 1]
        v = ds.createVariable("v", "f4", ("time",))
        v.standard_name, v.units, v[:] = "air_temperature", "K", [1, 2]


def deep(path, positive="down"):
    """40 irregular depth levels with irregular bounds: external numeric
    coordinates and boundaries."""
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("depth", 40)
        z = ds.createVariable("depth", "f8", ("depth",))
        z.standard_name, z.units, z.positive, z.bounds = "depth", "m", positive, "depth_bnds"
        edges = np.cumsum(np.r_[0, np.linspace(1, 20, 40)])
        z[:] = (edges[:-1] + edges[1:]) / 2
        ds.createDimension("bnds", 2)
        ds.createVariable("depth_bnds", "f8", ("depth", "bnds"))[:] = np.stack([edges[:-1], edges[1:]], 1)
        v = ds.createVariable("thetao", "f4", ("depth",))
        v.standard_name, v.units = "sea_water_potential_temperature", "degC"
        v[:] = np.linspace(20, 2, 40)


def curvilinear_no_coords(path):
    """2-D lat/lon over dimensions without coordinate variables."""
    with netCDF4.Dataset(path, "w") as ds:
        ds.createDimension("j", 3)
        ds.createDimension("i", 4)
        lat = ds.createVariable("nav_lat", "f8", ("j", "i"))
        lat.standard_name, lat.units = "latitude", "degrees_north"
        lon = ds.createVariable("nav_lon", "f8", ("j", "i"))
        lon.standard_name, lon.units = "longitude", "degrees_east"
        jj, ii = np.meshgrid(np.arange(3.0), np.arange(4.0), indexing="ij")
        lat[:], lon[:] = 60 + jj, ii * 2
        v = ds.createVariable("sst", "f4", ("j", "i"))
        v.coordinates, v.units = "nav_lat nav_lon", "degC"
        v[:] = jj + ii

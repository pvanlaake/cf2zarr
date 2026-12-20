import cf
import numpy as np
import pytest
from cfunits import Units
from conftest import CMIP6, CORDEX, ERA5

from cf2zarr.model import Axis, basename, describe, time_definition, time_unit, unit_of


def field(path, name=None):
    fl = cf.read(str(path))
    return fl[0] if name is None else next(f for f in fl if basename(f.nc_get_variable()) == name)


def axes(v):
    return {a.name: a for a in v.axes}


# small helpers ---------------------------------------------------------------

def test_basename():
    assert basename("/model/lat") == "lat" and basename("lat") == "lat" and basename(None) is None


@pytest.mark.parametrize("units, expected", [({}, "1"), ({"units": ""}, "1"), ({"units": "degrees_north"}, "degree"),
                                             ({"units": "degreesE"}, "degree"), ({"units": "degrees"}, "degree"),
                                             ({"units": "m"}, "m")])
def test_unit_of(units, expected):
    assert unit_of(units) == expected


def test_time_definition_plain():
    assert time_definition(Units("days since 1850-01-01", calendar="noleap")) == \
        {"unit": "day", "epoch": "1850-01-01", "calendar": "noleap"}


def test_time_definition_time_of_day_and_gregorian():
    t = time_definition(Units("hour since 2000-01-01 06:30:15.5", calendar="gregorian"))
    assert t == {"unit": "hour", "epoch": "2000-01-01T06:30:15.5", "calendar": "standard"}


def test_time_definition_default_calendar():
    assert time_definition(Units("seconds since 1970-01-01"))["calendar"] == "standard"


@pytest.mark.parametrize("spelling, unit", [("days", "day"), ("day", "day"), ("d", "day"), ("hours", "hour"),
                                            ("s", "second"), ("months", "month"), ("ms", "ms")])
def test_time_unit_singular(spelling, unit):
    assert time_unit(spelling) == unit


def test_axis_direction():
    assert Axis("t", 1).direction is None
    from cf2zarr.model import CoordSet
    s = CoordSet("a", "numeric", np.arange(2.0), unit="1")
    assert Axis("a", 2, None, [s]).direction == "OTHER"
    assert Axis("z", 2, "Z", [s]).direction == "DOWN"
    assert Axis("z", 2, "Z", [s], vertical_direction="UP").direction == "UP"
    assert Axis("l", 2, None, [CoordSet("l", "string", np.array(["a", "b"]))]).direction is None


# describe ------------------------------------------------------------------------

def test_describe_cmip6_axes():
    v = describe(field(CMIP6))
    assert [a.name for a in v.dim_axes] == ["time", "lat", "lon"]
    assert [a.abbreviation for a in v.dim_axes] == ["T", "Y", "X"]
    t = v.dim_axes[0].sets[0]
    assert t.kind == "time" and t.time["calendar"] == "proleptic_gregorian" and t.bounds.shape == (365, 2)


def test_describe_cmip6_cell_methods_use_names():
    assert describe(field(CMIP6)).attributes["cell_methods"] == "area: time: mean"


def test_describe_cmip6_attributes_exclude_globals():
    v = describe(field(CMIP6))
    assert "experiment_id" not in v.attributes and v.global_attributes["experiment_id"] == "ssp245"


def test_describe_warns_about_cell_measures():
    with pytest.warns(UserWarning, match="Cell measure 'areacella'"):
        describe(field(CMIP6))


def test_describe_era5_packed_has_no_missing_value():
    v = describe(field(ERA5, "t2m"))
    assert v.missing_value is None and v.dtype == np.float64
    assert not {"scale_factor", "add_offset", "_FillValue", "missing_value"} & set(v.attributes)


def test_describe_cordex_scalar_axis_and_crs():
    v = describe(field(CORDEX))
    h = axes(v)["height"]
    assert not h.is_dim and h.abbreviation == "Z" and h.vertical_direction == "UP"
    assert v.crs_wkt.startswith("PROJCRS") and "Lambert Conic Conformal" in v.crs_wkt


def test_describe_cordex_geolocation():
    g = describe(field(CORDEX)).geolocation
    assert g.dims == ["y", "x"] and g.names == ("lon", "lat") and g.x_bounds is None


def test_describe_cordex_missing_value():
    assert describe(field(CORDEX)).missing_value == pytest.approx(1e20, rel=1e-6)


def test_describe_labels_on_ordinal_dimension(fx):
    r = axes(describe(field(fx["monthly"])))["region"]
    assert r.abbreviation is None and [s.kind for s in r.sets] == ["string"]
    assert list(r.sets[0].values) == ["north", "centre", "south"]


def test_describe_group_attributes_not_on_variable(fx):
    v = describe(field(fx["curvilinear"]))
    assert v.group == ("model",) and "comment" not in v.attributes
    assert v.group_attributes == {"comment": "subgroup"}


def test_describe_curvilinear_bounds(fx):
    g = describe(field(fx["curvilinear"])).geolocation
    assert g.x_bounds.shape == (3, 4, 4) and g.bounds_names == ("lon_vertices", "lat_vertices")


def test_describe_packed_valid_range_and_dtype(fx):
    v = describe(field(fx["curvilinear"]))
    assert v.dtype == np.float32 and v.missing_value is None
    assert v.valid_range == [0.0, np.finfo(np.float64).max]


def test_describe_packed_negative_scale(fx):
    assert describe(field(fx["misc"], "b")).valid_range == [250.0, 350.0]


def test_describe_non_default_fill_value(fx):
    assert describe(field(fx["misc"], "a")).missing_value == -1.0


def test_describe_ordinal_axis_and_numeric_aux_warning(fx):
    with pytest.warns(UserWarning, match="Numeric auxiliary coordinate 'elevation'"):
        v = describe(field(fx["misc"], "a"))
    st = axes(v)["station"]
    assert st.sets == [] and st.direction is None


def test_describe_pressure_is_down(fx):
    assert axes(describe(field(fx["misc"], "a")))["plev"].direction == "DOWN"


def test_describe_crs_wkt_verbatim(fx):
    assert "UTM zone 31N" in describe(field(fx["misc"], "b")).crs_wkt


def test_describe_dsg_not_supported(fx):
    with pytest.raises(NotImplementedError):
        describe(cf.read(str(fx["dsg"]))[0])

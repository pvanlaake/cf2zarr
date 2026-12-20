import json
import pathlib

import cf
import numpy as np
import pytest
import zarr
from conftest import CMIP6, CORDEX, ERA5
from schema_check import errors_in_store

from cf2zarr import convert
from cf2zarr.writer import ZarrWriter, parse_path, relative, resolve


def crs(arr, typ):
    return next(c for c in arr.attrs["cs"]["crs"] if c["type"] == typ)


def same_data(arr, f, missing=None):
    src = f.array
    if np.ma.isMaskedArray(src):
        src = np.ma.filled(src, missing if missing is not None else arr.metadata.fill_value)
    return np.allclose(arr[...], src, equal_nan=True)


# paths ---------------------------------------------------------------------------

def test_parse_path_requires_slash():
    with pytest.raises(ValueError, match="slash"):
        parse_path("a/b")


def test_resolve_up_and_down():
    assert resolve(("a", "b"), "../c/./d") == ("a", "c", "d")


def test_resolve_beyond_root():
    with pytest.raises(ValueError, match="beyond the root"):
        resolve(("a",), "../..")


@pytest.mark.parametrize("frm, to, rel", [(("v",), ("x",), "../x"), (("g", "v"), ("c", "x"), "../../c/x"),
                                          (("g", "v"), ("g", "c", "x"), "../c/x")])
def test_relative(frm, to, rel):
    assert relative(frm, to) == rel


# whole files --------------------------------------------------------------------------

@pytest.mark.parametrize("path", [ERA5, CMIP6, CORDEX])
def test_real_files_are_schema_valid(path, store):
    convert(str(path), store)
    assert all(not e for e in errors_in_store(store).values())


@pytest.mark.parametrize("key", ["monthly", "curvilinear", "misc", "climatology"])
def test_fixtures_are_schema_valid(fx, key, store):
    convert(str(fx[key]), store)
    assert all(not e for e in errors_in_store(store).values())


def test_schema_check_detects_errors(store):
    convert(str(CMIP6), store)
    p = pathlib.Path(store) / "pr" / "zarr.json"
    meta = json.loads(p.read_text())
    meta["attributes"]["cs"]["crs"][0]["axes"]["lon"]["coordinates"][0]["values"] = {"regular": [1, 2, 3]}
    p.write_text(json.dumps(meta))
    assert any(errors_in_store(store).values())


@pytest.mark.parametrize("name", ["pev", "t2m", "tp"])
def test_era5_data_round_trip(name, store):
    convert(str(ERA5), store)
    f = next(f for f in cf.read(str(ERA5)) if f.nc_get_variable() == name)
    assert same_data(zarr.open_array(f"{store}/{name}"), f)


def test_era5_descending_latitude_is_regular(store):
    convert(str(ERA5), store)
    lat = crs(zarr.open_array(f"{store}/t2m"), "planar")["axes"]["latitude"]["coordinates"][0]
    assert lat["values"] == {"regular": [-1.0, -0.1]} and lat["direction"] == "NORTH"


def test_era5_integer_time_offsets(store):
    convert(str(ERA5), store)
    t = crs(zarr.open_array(f"{store}/t2m"), "temporal")["axes"]["time"]["coordinates"][0]
    assert t["values"] == {"regular": [1016832, 1]} and t["time"]["unit"] == "hour"


def test_cmip6_explicit_gaussian_latitude(store):
    convert(str(CMIP6), store)
    lat = crs(zarr.open_array(f"{store}/pr"), "planar")["axes"]["lat"]["coordinates"][0]
    assert len(lat["values"]["explicit"]) == 14 and lat["unit"] == "degree"


def test_cmip6_regular_time_bounds(store):
    convert(str(CMIP6), store)
    t = crs(zarr.open_array(f"{store}/pr"), "temporal")["axes"]["time"]["coordinates"][0]
    assert t["boundaries"] == {"regular": [-0.5, 0.5]}


def test_cmip6_data_round_trip(store):
    convert(str(CMIP6), store)
    assert same_data(zarr.open_array(f"{store}/pr"), cf.read(str(CMIP6))[0])


def test_cmip6_chunk_key_encoding_and_fill(store):
    convert(str(CMIP6), store)
    meta = json.loads((pathlib.Path(store) / "pr" / "zarr.json").read_text())
    assert meta["chunk_key_encoding"]["configuration"]["separator"] == "."
    assert meta["fill_value"] == pytest.approx(9.969209968386869e36)


def test_cordex_scalar_height(store):
    convert(str(CORDEX), store)
    arr = zarr.open_array(f"{store}/tasmax")
    h = crs(arr, "vertical")["axes"]["height"]
    assert "height" not in arr.metadata.dimension_names
    assert h["coordinates"][0]["values"] == {"explicit": [2.0]} and h["coordinates"][0]["direction"] == "UP"


def test_cordex_geolocation_and_crs(store):
    convert(str(CORDEX), store)
    arr = zarr.open_array(f"{store}/tasmax")
    p = crs(arr, "planar")
    assert p["geolocation"]["geodetic"]["x"]["values"] == {"ref": {"node": "../geolocation/lon"}}
    assert "proj:wkt2" in p["id"]
    lon = zarr.open_array(f"{store}/geolocation/lon")
    assert lon.metadata.dimension_names == ("y", "x") and lon.attrs["unit"] == "degree" and "units" not in lon.attrs
    assert {c["name"] for c in arr.attrs["zarr_conventions"]} == {"cs", "proj", "geolocation", "ref"}


def test_cordex_missing_value_float32_precision(store):
    convert(str(CORDEX), store)
    assert zarr.open_array(f"{store}/tasmax").attrs["missing_value"] == 1e20


def test_global_history_is_split(store):
    convert(str(CORDEX), store)
    h = zarr.open_group(store).attrs["history"]
    assert isinstance(h, list) and len(h) == 7 and h[1].startswith("Wed Oct 02")


def test_global_history_starts_with_conversion_entry(store):
    convert(str(CORDEX), store)
    h = zarr.open_group(store).attrs["history"][0]
    assert h.endswith(f'cf2zarr 0.1.0: Converted netCDF file "{CORDEX.name}" to Zarr')


def test_global_history_without_netcdf_history(fx, store):
    convert(str(fx["misc"]), store)
    h = zarr.open_group(store).attrs["history"]
    assert len(h) == 1 and h[0].endswith('Converted netCDF file "misc.nc" to Zarr')


def test_global_history_is_json_array(store):
    convert(str(CORDEX), store)
    meta = json.loads((pathlib.Path(store) / "zarr.json").read_text())
    assert isinstance(meta["attributes"]["history"], list)


def test_monthly_external_time_and_bounds(fx, store):
    convert(str(fx["monthly"]), store)
    t = crs(zarr.open_array(f"{store}/tas"), "temporal")["axes"]["time"]["coordinates"][0]
    assert t["values"] == {"external": {"ref": {"node": "../coordinates/time"}}}
    assert t["boundaries"] == {"external": {"ref": {"node": "../coordinates/time_bounds"}}}
    assert "attributes" not in t
    b = zarr.open_array(f"{store}/coordinates/time_bounds")
    assert b.shape == (2, 36) and b.metadata.dimension_names == ("bnds", "time")
    assert dict(b.attrs) == {}  # unit and time definition are cs fields
    assert np.all(b[0] < b[1])


def test_monthly_missing_cell_written_as_missing_value(fx, store):
    convert(str(fx["monthly"]), store)
    arr = zarr.open_array(f"{store}/tas")
    assert arr[0, 0, 0, 0] == np.float32(1e20) and arr.attrs["missing_value"] == 1e20


def test_monthly_labels(fx, store):
    convert(str(fx["monthly"]), store)
    r = crs(zarr.open_array(f"{store}/tas"), "undefined")["axes"]["region"]
    assert "abbreviation" not in r
    assert r["coordinates"] == [{"values": {"explicit": ["north", "centre", "south"]},
                                 "attributes": {"long_name": "region name"}}]


def test_groups_mirror_netcdf(fx, store):
    convert(str(fx["curvilinear"]), store)
    root = zarr.open_group(store)
    assert root["model"].attrs["comment"] == "subgroup"
    arr = root["model/pr"]
    geo = crs(arr, "planar")["geolocation"]["geodetic"]
    assert geo["x"]["boundaries"] == {"ref": {"node": "../../geolocation/lon_vertices"}}
    assert root["geolocation/lon_vertices"].metadata.dimension_names == ("rlat", "rlon", "vertices")


def test_packed_data_round_trip(fx, store):
    convert(str(fx["curvilinear"]), store)
    assert same_data(zarr.open_array(f"{store}/model/pr"), cf.read(str(fx["curvilinear"]))[0])


def test_ordinal_axis_has_no_coordinates(fx, store):
    convert(str(fx["misc"]), store)
    assert crs(zarr.open_array(f"{store}/a"), "undefined")["axes"]["station"] == {}


def test_anchor_group_and_relative_external(fx, store):
    convert(str(fx["monthly"]), store, anchor_group="/a/b", external="../shared")
    t = crs(zarr.open_array(f"{store}/a/b/tas"), "temporal")["axes"]["time"]["coordinates"][0]
    assert t["values"]["external"]["ref"]["node"] == "../../shared/time"
    assert zarr.open_array(f"{store}/a/shared/time").shape == (36,)


def test_shared_coordinates_are_reused(fx, store):
    convert(str(fx["monthly"]), store, anchor_group="/one", external="../coords")
    convert(str(fx["monthly"]), store, anchor_group="/two", external="../coords")
    assert zarr.open_array(f"{store}/two/tas").shape == (36, 3, 4, 5)


def test_shared_coordinates_conflict(fx, store):
    convert(str(fx["monthly"]), store, anchor_group="/one", external="../coords")
    with pytest.raises(ValueError, match="Incompatible array"):
        convert(str(fx["monthly2"]), store, anchor_group="/two", external="../coords")


def test_existing_node_is_an_error(fx, store):
    convert(str(fx["misc"]), store)
    with pytest.raises(ValueError, match="already exists"):
        convert(str(fx["misc"]), store)


def test_node_in_path_must_be_a_group(fx, store):
    convert(str(fx["misc"]), store)
    with pytest.raises(ValueError, match="is not a group"):
        convert(str(fx["misc"]), store, anchor_group="/a")


def test_store_can_be_a_group(fx, tmp_path):
    g = zarr.open_group(str(tmp_path / "s.zarr"), mode="w")
    assert convert(str(fx["misc"]), g).path == ""


def test_small_memory_limit_gives_same_data(fx, store):
    convert(str(fx["monthly"]), store, memory_limit=64)
    assert same_data(zarr.open_array(f"{store}/tas"), cf.read(str(fx["monthly"]))[0], 1e20)


def test_verbose(fx, store, capsys):
    convert(str(fx["misc"]), store, verbose=True)
    assert "Writing data variable 2 of 2: b" in capsys.readouterr().out


def test_writer_verifies_string_arrays(tmp_path):
    w = ZarrWriter(zarr.open_group(str(tmp_path / "s.zarr"), mode="w"))
    w.write_or_verify(("c", "lab"), np.array(["a", "b"]), ["n"], {})
    w.write_or_verify(("c", "lab"), np.array(["a", "b"]), ["n"], {})
    with pytest.raises(ValueError):
        w.write_or_verify(("c", "lab"), np.array(["a", "c"]), ["n"], {})


def test_external_numeric_coordinates_and_bounds(tmp_path, store):
    import make_fixtures as mf
    mf.deep(tmp_path / "d.nc")
    convert(str(tmp_path / "d.nc"), store)
    z = crs(zarr.open_array(f"{store}/thetao"), "vertical")["axes"]["depth"]["coordinates"][0]
    assert z["direction"] == "DOWN"
    assert z["values"] == {"external": {"ref": {"node": "../coordinates/depth"}}}
    assert z["boundaries"] == {"external": {"ref": {"node": "../coordinates/depth_bounds"}}}
    assert dict(zarr.open_array(f"{store}/coordinates/depth").attrs) == {"standard_name": "depth"}
    assert dict(zarr.open_array(f"{store}/coordinates/depth_bounds").attrs) == {}


def test_curvilinear_without_coordinate_variables(tmp_path, store):
    import make_fixtures as mf
    mf.curvilinear_no_coords(tmp_path / "c.nc")
    convert(str(tmp_path / "c.nc"), store)
    p = crs(zarr.open_array(f"{store}/sst"), "planar")
    assert p["axes"] == {"i": {"abbreviation": "X"}, "j": {"abbreviation": "Y"}}
    assert "geolocation" in p
    assert all(not e for e in errors_in_store(store).values())


def test_point_bounds_are_omitted(tmp_path):
    from cf2zarr.model import Axis, CoordSet
    w = ZarrWriter(zarr.open_group(str(tmp_path / "s.zarr"), mode="w"))
    v = np.array([1.0, 2.0])
    ax = Axis("a", 2, None, [CoordSet("a", "numeric", v, unit="1", bounds=np.stack([v, v], 1))])
    assert "boundaries" not in w.encode_axis(ax, (), ("x",))[0]["coordinates"][0]


def test_schema_check_detects_bad_registration(store):
    convert(str(CMIP6), store)
    p = pathlib.Path(store) / "pr" / "zarr.json"
    meta = json.loads(p.read_text())
    meta["attributes"]["zarr_conventions"][0]["spec_url"] = "https://example.org/old"
    p.write_text(json.dumps(meta))
    assert any(errors_in_store(store).values())


def test_external_time_array_has_no_cs_covered_attributes(fx, store):
    convert(str(fx["monthly"]), store)
    assert dict(zarr.open_array(f"{store}/coordinates/time").attrs) == {"standard_name": "time"}


def test_coordinate_defines_is_not_copied(store):
    convert(str(CORDEX), store)
    h = crs(zarr.open_array(f"{store}/tasmax"), "vertical")["axes"]["height"]["coordinates"][0]
    assert h["attributes"] == {"long_name": "height", "standard_name": "height"}


def test_data_units_are_kept(store):
    convert(str(CORDEX), store)
    atts = zarr.open_array(f"{store}/tasmax").attrs
    assert atts["units"] == "K" and not {"coordinates", "grid_mapping", "_FillValue"} & set(atts)


# climatology ----------------------------------------------------------------------------

def _time_coords(store, name="tas"):
    arr = zarr.open_group(store)[name]
    return crs(arr, "temporal")["axes"]["time"]["coordinates"][0]


def test_climatology_flag_in_time_definition(fx, store):
    convert(str(fx["climatology"]), store)
    assert _time_coords(store)["time"]["climatology"] is True


def test_climatology_has_boundaries(fx, store):
    convert(str(fx["climatology"]), store)
    assert "boundaries" in _time_coords(store)


def test_climatology_attribute_is_not_written(fx, store):
    convert(str(fx["climatology"]), store)
    assert "climatology" not in _time_coords(store).get("attributes", {})


def test_ordinary_time_has_no_climatology_flag(fx, store):
    convert(str(fx["monthly"]), store)
    assert "climatology" not in _time_coords(store)["time"]

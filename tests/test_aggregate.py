import cf
import make_fixtures as mf
import numpy as np
import pytest
import zarr
from conftest import CMIP6, CORDEX
from conftest import ERA5 as CONFTEST_ERA5
from schema_check import errors_in_store

from cf2zarr import aggregate, convert, copy_into
from cf2zarr.aggregate import cs_axes


def crs(arr, typ):
    return next(c for c in arr.attrs["cs"]["crs"] if c["type"] == typ)


@pytest.fixture
def parts_store(fx, store):
    return aggregate([str(p) for p in fx["cmip6_parts"]], store), store


# the CMIP6 file split in three: unordered, overlapping, with a gap ---------------

def test_parts_shape_is_union(parts_store):
    arr, _ = parts_store
    assert arr.shape == (315, 14, 14)


def test_parts_data_equal_to_whole(parts_store, tmp_path):
    arr, _ = parts_store
    convert(str(CMIP6), str(tmp_path / "w.zarr"))
    whole = zarr.open_array(str(tmp_path / "w.zarr/pr"))[...]
    keep = np.ones(365, bool)
    keep[150:200] = False
    assert np.array_equal(arr[...], whole[keep])


def test_parts_time_is_external_and_bounds_regular(parts_store):
    arr, _ = parts_store
    t = crs(arr, "temporal")["axes"]["time"]["coordinates"][0]
    assert t["values"] == {"external": {"ref": {"node": "../time"}}}
    assert t["boundaries"] == {"regular": [-0.5, 0.5]}


def test_parts_schema_valid(parts_store):
    _, store = parts_store
    assert all(not e for e in errors_in_store(store).values())


def test_parts_global_attributes(parts_store):
    _, store = parts_store
    g = zarr.open_group(store).attrs
    assert g["experiment_id"] == "ssp245"
    assert "Aggregated data variables \"pr\" from 3 netCDF files" in g["history"][0]


def test_parts_cs_axes_reader(parts_store):
    arr, store = parts_store
    ax = cs_axes(arr, zarr.open_group(store))
    assert ax["time"]["kind"] == "time" and len(ax["time"]["values"]) == 315
    assert ax["lon"]["values"][1] == pytest.approx(6.328125)


# ensemble members: scalar axis becomes a dimension ------------------------------------

def test_scalar_axis_along(fx, store):
    arr = aggregate([str(p) for p in fx["members"]], store, along="realization")
    assert arr.metadata.dimension_names == ("time", "region", "lat", "lon", "realization")
    r = crs(arr, "undefined")["axes"]["realization"]["coordinates"][0]
    assert r["values"] == {"regular": [1, 1]}
    for m, p in enumerate(fx["members"]):
        src = np.ma.filled(cf.read(str(p))[0].array, 1e20)
        assert np.allclose(arr[..., m], src)


def test_group_and_external_group(fx, store):
    arr = aggregate([str(p) for p in fx["members"]], store, along="realization", group="/ens",
                    external_coordinates="../coords")
    b = crs(arr, "temporal")["axes"]["time"]["coordinates"][0]["boundaries"]
    assert b == {"external": {"ref": {"node": "../../coords/time_bounds"}}}
    assert zarr.open_array(f"{store}/coords/time_bounds").shape == (2, 12)


def test_global_history_from_distinct_files(fx, store):
    aggregate([str(fx["monthly"]), str(fx["monthly2"])], store)
    h = zarr.open_group(store).attrs["history"]
    assert h[1:] == ["2024-01-01T00:00:00Z: created", "2025-06-01T00:00:00Z: other"]
    assert zarr.open_group(store).attrs["source"] == "single"  # same in both files


def test_along_time_with_labels(fx, store):
    arr = aggregate([str(fx["monthly2"]), str(fx["monthly"])], store, chunking={"time": 2})
    assert arr.shape == (60, 3, 4, 5)
    assert crs(arr, "undefined")["axes"]["region"]["coordinates"][0]["values"]["explicit"][0] == "north"


def test_chunk_weights(fx, store):
    arr = aggregate([str(fx["monthly"]), str(fx["monthly2"])], store, chunking={"time": 1, "lat": 3})
    assert arr.chunks == (60, 3, 4, 5)


def test_name_and_var(fx, store):
    arr = aggregate([str(fx["misc"])], store, along="time", var="a", name="alpha")
    assert arr.path == "alpha"


def test_fields_as_input(fx, store):
    fl = [cf.read(str(p))[0] for p in fx["members"]]
    assert aggregate(fl, store, along="realization").shape[-1] == 3


def test_verbose(fx, store, capsys):
    aggregate([str(fx["monthly"])], store, verbose=True)
    out = capsys.readouterr().out
    assert "Opening file 1 of 1" in out and "Copying data variable 1 of 1" in out


# copy_into ---------------------------------------------------------------------------------

def test_copy_into_overwrites_window(fx, store):
    arr = aggregate([str(fx["monthly"])], store)
    arr[...] = 0
    copy_into(str(fx["monthly"]), arr)
    assert arr[1, 0, 0, 0] != 0


def test_copy_into_by_path(fx, store):
    aggregate([str(fx["monthly"])], store)
    arr = copy_into(cf.read(str(fx["monthly"]))[0], "/tas", store=store)
    assert arr.path == "tas"


def test_copy_into_path_needs_store(fx):
    with pytest.raises(ValueError, match="`store` is required"):
        copy_into(str(fx["monthly"]), "tas")


def test_copy_into_outside_axis(fx, store):
    arr = aggregate([str(fx["monthly"])], store)
    with pytest.raises(ValueError, match="contiguous subset"):
        copy_into(str(fx["monthly2"]), arr)


def test_copy_into_missing_axes(fx, store):
    arr = aggregate([str(fx["monthly"])], store)
    with pytest.raises(ValueError, match="does not have all the axes"):
        copy_into(cf.read(str(fx["misc"]))[0], arr)


def test_copy_into_time_definition_differs(fx, store, tmp_path):
    arr = aggregate([str(fx["monthly"])], store)
    other = tmp_path / "o.nc"
    mf.monthly(other, 2001, 1)
    import netCDF4
    with netCDF4.Dataset(other, "a") as ds:
        ds["time"].units = "days since 2001-01-01"
    with pytest.raises(ValueError, match="different time definition"):
        copy_into(str(other), arr)


def test_cs_axes_accepts_plural_time_unit(store):
    g = zarr.open_group(store, mode="w")
    a = g.create_array("x", shape=(2,), dtype="f8", dimension_names=["t"], attributes={"cs": {"crs": [
        {"type": "temporal", "axes": {"t": {"abbreviation": "T", "coordinates": [
            {"time": {"unit": "days", "epoch": "2000-01-01"}, "values": {"regular": [0, 1]}}]}}}]}})
    assert cs_axes(a, g)["t"]["time"]["unit"] == "day"


def test_cs_axes_requires_cs(store):
    g = zarr.open_group(store, mode="w")
    a = g.create_array("x", shape=(2,), dtype="f8")
    with pytest.raises(ValueError, match="does not have the cs convention"):
        cs_axes(a, g)


def test_cs_axes_group_crs_not_supported(store):
    g = zarr.open_group(store, mode="w")
    a = g.create_array("x", shape=(2,), dtype="f8", dimension_names=["x"],
                       attributes={"cs": {"crs": [{"ref": {"node": "..", "attribute": "/attributes/crs/a"}}]}})
    with pytest.raises(NotImplementedError):
        cs_axes(a, g)


# errors ------------------------------------------------------------------------------------

def test_no_sources(store):
    with pytest.raises(ValueError, match="at least one"):
        aggregate([], store)


def test_var_required(fx, store):
    with pytest.raises(ValueError, match="use argument `var`"):
        aggregate([str(fx["misc"])], store)


def test_default_along_needs_time(fx, store):
    f = cf.read(str(fx["misc"]))[0].subspace(time=[0]).squeeze()
    with pytest.raises(ValueError, match="`along` is required"):
        aggregate([f], store)


def test_along_unknown_axis(fx, store):
    with pytest.raises(ValueError, match="`along` must be the name"):
        aggregate([str(fx["monthly"])], store, along="nope")


def test_different_axes(fx, store):
    with pytest.raises(ValueError, match="same axes"):
        aggregate([cf.read(str(fx["misc"]))[0], cf.read(str(fx["misc"]))[1]], store)


def test_ordinal_axis_cannot_be_along(fx, store):
    with pytest.raises(ValueError, match="no coordinates"):
        aggregate([str(fx["misc"])], store, along="station", var="a")


def test_non_along_axis_must_be_identical(fx, store):
    with pytest.raises(ValueError, match="is different from that of data variable 1"):
        aggregate([str(fx["monthly"]), str(fx["monthly2"])], store, along="lat")


def test_different_dtype(fx, store, tmp_path):
    p = tmp_path / "d.nc"
    mf.monthly(p, 2004, 1)
    f = cf.read(str(p))[0]
    f.dtype = "f8"
    with pytest.raises(ValueError, match="same data type"):
        aggregate([str(fx["monthly"]), f], store)


def test_different_crs(fx, store):
    a = cf.read(str(fx["misc"]))[1]
    b = a.copy()
    ref = b.coordinate_reference("grid_mapping_name:transverse_mercator")
    from pyproj import CRS
    ref.coordinate_conversion.set_parameter("crs_wkt", CRS.from_epsg(32632).to_wkt("WKT2_2019"))
    b = b.subspace(time=[1])
    a = a.subspace(time=[0])
    with pytest.raises(ValueError, match="same CRS"):
        aggregate([a, b], store, along="time")


def test_mixed_directions(fx, store):
    a = cf.read(str(fx["monthly"]))[0]
    b = a.copy()
    t = b.dimension_coordinate("T")
    t.set_data(t.data[::-1] + 2000)
    t.del_bounds()
    with pytest.raises(ValueError, match="increasing coordinates in some"):
        aggregate([a, b], store)


def test_bounds_in_some_files_only(fx, store):
    a = cf.read(str(fx["monthly2"]))[0]
    a.dimension_coordinate("T").del_bounds()
    with pytest.warns(UserWarning, match="boundary values in some"):
        arr = aggregate([str(fx["monthly"]), a], store)
    assert "boundaries" not in crs(arr, "temporal")["axes"]["time"]["coordinates"][0]


def test_not_contiguous(fx, store):
    a = cf.read(str(fx["monthly"]))[0]
    b = a.subspace(time=slice(0, 36, 2))
    with pytest.raises(ValueError, match="not a contiguous subset"):
        aggregate([a, b], store)


def test_geolocation_axes_cannot_be_along(fx, store):
    with pytest.raises(ValueError, match="cannot be in `along`"):
        aggregate([str(fx["curvilinear"])], store, along="rlat")


def test_geolocation_must_be_in_all(fx, store):
    a = cf.read(str(fx["curvilinear"]))[0]
    b = a.subspace(time=[2])
    for k in list(b.auxiliary_coordinates(todict=True)):
        b.del_construct(k)
    with pytest.raises(ValueError, match="Not all data variables"):
        aggregate([a.subspace(time=[0, 1]), b], store)


def test_geolocation_must_be_identical(fx, store):
    a = cf.read(str(fx["curvilinear"]))[0]
    b = a.subspace(time=[2])
    lat = b.auxiliary_coordinate("latitude")
    lat.set_data(lat.data + 1)
    with pytest.raises(ValueError, match="grids are not the same"):
        aggregate([a.subspace(time=[0, 1]), b], store)


def test_geolocation_aggregated(fx, store):
    a = cf.read(str(fx["curvilinear"]))[0]
    arr = aggregate([a.subspace(time=[2]), a.subspace(time=[0, 1])], store, external_coordinates="geo")
    assert crs(arr, "planar")["geolocation"]["geodetic"]["x"]["values"] == {"ref": {"node": "../geo/lon"}}
    assert np.allclose(arr[...], a.array)


def test_attribute_differences_warn(fx, store):
    a = cf.read(str(fx["monthly"]))[0]
    b = cf.read(str(fx["monthly2"]))[0]
    b.set_property("comment", "x")
    with pytest.warns(UserWarning, match="Attributes of the data variables differ"):
        aggregate([a, b], store)


def test_label_set_not_in_all_files_is_dropped(fx, store):
    a = cf.read(str(fx["monthly"]))[0]
    b = cf.read(str(fx["monthly2"]))[0]
    lab = a.auxiliary_coordinate("long_name=region name").copy()
    lab.nc_set_variable("region_code")
    lab.set_data(cf.Data(["N", "C", "S"]))
    a.set_construct(lab, axes=a.get_data_axes()[1:2])
    tl = cf.AuxiliaryCoordinate(data=cf.Data(np.array([f"m{i}" for i in range(36)])))
    tl.nc_set_variable("month_label")
    a.set_construct(tl, axes=[a.domain_axis("T", key=True)])
    with pytest.warns(UserWarning, match="'month_label' of axis 'time' are not in all data variables"):
        arr = aggregate([a, b], store)
    assert len(crs(arr, "temporal")["axes"]["time"]["coordinates"]) == 1


def test_labels_assembled_along_axis(fx, store):
    a = cf.read(str(fx["monthly"]))[0]
    b = cf.read(str(fx["monthly2"]))[0]
    for f in (a, b):
        t = f.dimension_coordinate("T")
        tl = cf.AuxiliaryCoordinate(data=cf.Data(np.array([f"L{int(x)}" for x in t.array])))
        tl.nc_set_variable("label")
        f.set_construct(tl, axes=[f.domain_axis("T", key=True)])
    arr = aggregate([b, a], store)
    crds = crs(arr, "temporal")["axes"]["time"]["coordinates"]
    assert [c.get("name") for c in crds] == ["time", "label"]
    assert zarr.open_array(f"{store}/label").shape == (60,)


def test_conflicting_labels(fx, store):
    a = cf.read(str(fx["monthly"]))[0]
    b = a.copy()
    for f, p in ((a, "A"), (b, "B")):
        tl = cf.AuxiliaryCoordinate(data=cf.Data(np.array([p] * 36)))
        tl.nc_set_variable("label")
        f.set_construct(tl, axes=[f.domain_axis("T", key=True)])
    with pytest.raises(ValueError, match="different labels for the same coordinate"):
        aggregate([a, b], store)


def test_labels_on_fixed_axis_must_match(fx, store):
    a = cf.read(str(fx["monthly"]))[0]
    b = cf.read(str(fx["monthly2"]))[0]
    for f, p in ((a, "A"), (b, "B")):
        tl = cf.AuxiliaryCoordinate(data=cf.Data(np.array([p] * 4)))
        tl.nc_set_variable("label")
        f.set_construct(tl, axes=[f.domain_axis("Y", key=True)])
    with pytest.raises(ValueError, match="not identical in all data variables"):
        aggregate([a, b], store)


def test_string_axis_union(fx, store):
    fs = []
    for regions in (["north", "centre", "south"], ["south", "east"]):
        f = cf.read(str(fx["monthly"]))[0].subspace(**{"long_name=region name": slice(0, len(regions))})
        f.auxiliary_coordinate("long_name=region name").set_data(cf.Data(np.array(regions)))
        fs.append(f)
    arr = aggregate(fs, store, along="region")
    assert crs(arr, "undefined")["axes"]["region"]["coordinates"][0]["values"]["explicit"] == \
        ["north", "centre", "south", "east"]


def test_scalar_axis_not_along_differs_is_dropped(fx, store):
    fl = [cf.read(str(p))[0] for p in fx["members"][:2]]
    t = fl[1].dimension_coordinate("T")
    t.set_data(t.data + 400)
    t.bounds.set_data(t.bounds.data + 400)
    with pytest.warns(UserWarning, match="Scalar axis 'realization' differs"):
        arr = aggregate(fl, store)
    assert "realization" not in str(arr.attrs["cs"])


def test_cordex_single_file(store):
    arr = aggregate([str(CORDEX)], store)
    assert arr.shape == (1, 140, 148) and "geolocation" in crs(arr, "planar")


def _nc_edit(src, dst, fn):
    import shutil

    import netCDF4
    shutil.copy(src, dst)
    with netCDF4.Dataset(dst, "a") as ds:
        fn(ds)
    return str(dst)


def test_descending_axis_union():
    f = cf.read(str(CONFTEST_ERA5))[1]
    north, south = f.subspace(latitude=slice(0, 11)), f.subspace(latitude=slice(11, 21))
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        arr = aggregate([south, north], f"{d}/s.zarr", along="latitude")
        lat = crs(arr, "planar")["axes"]["latitude"]["coordinates"][0]["values"]
        assert lat == {"regular": [-1.0, -0.1]}
        assert np.allclose(arr[...], f.array)


def test_axis_type_mismatch(fx, store):
    a = cf.read(str(fx["misc"]))[0]
    b = a.copy()
    lab = cf.AuxiliaryCoordinate(data=cf.Data(np.array(["s1", "s2", "s3"])))
    lab.nc_set_variable("station_name")
    b.set_construct(lab, axes=[b.get_data_axes()[2]])
    with pytest.raises(ValueError, match="not of the same type"):
        aggregate([a.subspace(time=[0]), b.subspace(time=[1])], store, along="time")


def test_ordinal_length_mismatch(fx, store):
    a = cf.read(str(fx["misc"]))[0]
    b = a.subspace(time=[1])[:, :, :2]
    with pytest.raises(ValueError, match="does not have the same length"):
        aggregate([a.subspace(time=[0]), b], store, along="time")


def test_time_definition_mismatch(fx, store, tmp_path):
    other = _nc_edit(fx["monthly2"], tmp_path / "o.nc", lambda ds: setattr(ds["time"], "calendar", "noleap"))
    with pytest.raises(ValueError, match="different units, calendars, epochs or climatology"):
        aggregate([str(fx["monthly"]), other], store)


def test_unit_mismatch(fx, store, tmp_path):
    other = _nc_edit(fx["monthly2"], tmp_path / "o.nc", lambda ds: setattr(ds["lon"], "units", "radians"))
    with pytest.raises(ValueError, match="different units in the data variables"):
        aggregate([str(fx["monthly"]), other], store)


def test_positive_mismatch(tmp_path, store):
    mf.deep(tmp_path / "a.nc")
    mf.deep(tmp_path / "b.nc", positive="up")
    with pytest.raises(ValueError, match="different 'positive'"):
        aggregate([str(tmp_path / "a.nc"), str(tmp_path / "b.nc")], store, along="depth")


def test_copy_into_dimension_order(fx, store):
    arr = aggregate([str(fx["monthly"])], store)
    f = cf.read(str(fx["monthly"]))[0].transpose(["Y", "T", "long_name=region name", "X"])
    with pytest.raises(ValueError, match="in the same order"):
        copy_into(f, arr)


def test_copy_into_ordinal_length(fx, store):
    arr = aggregate([str(fx["misc"])], store, along="time", var="a")
    with pytest.raises(ValueError, match="same length as in the Zarr array"):
        copy_into(cf.read(str(fx["misc"]))[0][:, :, :2], arr)


def test_copy_into_axis_without_coordinates(fx, store):
    arr = aggregate([str(fx["monthly"])], store)
    f = cf.read(str(fx["monthly"]))[0]
    f.del_construct("long_name=region name")
    with pytest.raises(ValueError, match="has no coordinates"):
        copy_into(f, arr)


# climatology ----------------------------------------------------------------------------

def _as_ordinary(src, dst):
    """A copy of a climatology fixture with ordinary bounds and cell methods
    (cfdm also takes `within` and `over` cell methods to mean a climatology)."""
    def edit(ds):
        ds["time"].renameAttribute("climatology", "bounds")
        ds["tas"].cell_methods = "time: mean"
    return _nc_edit(src, dst, edit)


def test_climatology_from_cell_methods(fx, store, tmp_path):
    other = _nc_edit(fx["climatology"], tmp_path / "o.nc",
                     lambda ds: ds["time"].renameAttribute("climatology", "bounds"))
    arr = aggregate([other], store)
    assert crs(arr, "temporal")["axes"]["time"]["coordinates"][0]["time"]["climatology"] is True


def test_climatology_along_time(fx, store):
    arr = aggregate([str(fx["clim_h2"]), str(fx["clim_h1"])], store)
    t = crs(arr, "temporal")["axes"]["time"]["coordinates"][0]
    assert t["time"]["climatology"] is True and arr.shape[0] == 12


def test_climatology_and_ordinary_time_are_not_aggregated(fx, store, tmp_path):
    other = _as_ordinary(fx["clim_h2"], tmp_path / "o.nc")
    with pytest.raises(ValueError, match="epochs or climatology"):
        aggregate([str(fx["clim_h1"]), other], store)


def test_copy_into_climatology_differs(fx, store, tmp_path):
    arr = aggregate([str(fx["climatology"])], store)
    other = _as_ordinary(fx["climatology"], tmp_path / "o.nc")
    with pytest.raises(ValueError, match="different time definition"):
        copy_into(other, arr)

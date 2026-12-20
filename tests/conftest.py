import pathlib
import warnings

import make_fixtures as mf
import pytest

DATA = pathlib.Path(__file__).parent / "data"
ERA5 = DATA / "ERA5land_Rwanda_20160101.nc"
CMIP6 = DATA / "pr_day_EC-Earth3-CC_ssp245_r1i1p1f1_gr_20230101-20231231_vncdfCF.nc"
CORDEX = DATA / "tasmax_NAM-44_day_20410701-vncdfCF.nc"


@pytest.fixture(scope="session")
def fx(tmp_path_factory):
    """Paths of generated netCDF fixtures."""
    d = tmp_path_factory.mktemp("fx")
    out = {
        "monthly": d / "tas_monthly_2001-2003.nc",
        "monthly2": d / "tas_monthly_2004-2005.nc",
        "curvilinear": d / "pr_curvilinear.nc",
        "misc": d / "misc.nc",
        "dsg": d / "dsg.nc",
        "climatology": d / "tas_clim.nc",
        "clim_h1": d / "tas_clim_h1.nc",
        "clim_h2": d / "tas_clim_h2.nc",
    }
    mf.monthly(out["monthly"], 2001, 3)
    mf.monthly(out["monthly2"], 2004, 2, history="2025-06-01T00:00:00Z: other")
    mf.curvilinear(out["curvilinear"])
    mf.misc(out["misc"])
    mf.dsg(out["dsg"])
    mf.climatology(out["climatology"])
    mf.climatology(out["clim_h1"], range(1, 7))
    mf.climatology(out["clim_h2"], range(7, 13))
    out["members"] = []
    for m in (1, 2, 3):
        fn = d / f"tas_member{m}.nc"
        mf.monthly(fn, 2001, 1, member=m)
        out["members"].append(fn)
    out["cmip6_parts"] = mf.split_time(str(CMIP6), str(d / "pr_part{}.nc"), [(200, 365), (0, 100), (90, 150)])
    return out


@pytest.fixture
def store(tmp_path):
    return str(tmp_path / "out.zarr")


@pytest.fixture(autouse=True)
def _quiet():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield

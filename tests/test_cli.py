import pytest
import zarr

from cf2zarr.cli import main


def test_convert_one(fx, store):
    assert main(["convert", str(fx["misc"]), "-o", store, "-q"]) == 0
    assert zarr.open_array(f"{store}/a").shape == (2, 2, 3)


def test_convert_many(fx, tmp_path, capsys):
    main(["convert", str(fx["misc"]), str(fx["monthly"]), "-o", str(tmp_path / "out")])
    assert (tmp_path / "out" / "misc.zarr").is_dir() and (tmp_path / "out" / "tas_monthly_2001-2003.zarr").is_dir()
    assert "->" in capsys.readouterr().out


def test_aggregate(fx, store):
    main(["aggregate", store, *map(str, fx["members"]), "--along", "realization", "--group", "/e",
          "--external", "c", "--name", "t", "--chunk-weight", "time=2", "-q"])
    assert zarr.open_array(f"{store}/e/t").shape == (12, 3, 4, 5, 3)


def test_bad_chunk_weight(fx, store):
    with pytest.raises(SystemExit, match="AXIS=WEIGHT"):
        main(["aggregate", store, str(fx["monthly"]), "--chunk-weight", "time"])

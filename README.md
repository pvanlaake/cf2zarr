# cf2zarr

[![tests](https://github.com/pvanlaake/cf2zarr/actions/workflows/tests.yml/badge.svg)](https://github.com/pvanlaake/cf2zarr/actions/workflows/tests.yml)

Convert CF netCDF files to Zarr v3 using the [`cs`](https://github.com/R-CF/zarr_conventions_cs)
Zarr convention and its friends: [`ref`](https://github.com/R-CF/zarr_convention_ref),
[`proj`](https://github.com/zarr-conventions/proj) and
[`geolocation`](https://github.com/R-CF/zarr_convention_geolocation) (v2.0.0).
NetCDF access goes through [cf-python](https://ncas-cms.github.io/cf-python/), the reference CF/netCDF
implementation in Python.

## Install

```sh
pip install git+https://github.com/pvanlaake/cf2zarr
```

For development, from a clone of the repository:

```sh
uv sync            # or: pip install -e .
```

cf-python needs the UDUNITS-2 C library (`brew install udunits`, `apt install libudunits2-0`).

## Use

```python
from cf2zarr import convert, aggregate, copy_into

# One file: every data variable becomes an array; netCDF groups become Zarr groups
convert("tasmax_NAM-44_day.nc", "tasmax.zarr")
convert("cru.nc", "store.zarr", anchor_group="/cru", external="coordinates", geolocation="geolocation")

# Files that belong together: one array, aggregated along time (default) or other axes
aggregate(sorted(glob("pr_day_*_*.nc")), "pr.zarr")
aggregate(member_files, "ens.zarr", along="realization", group="/ensemble",
          external_coordinates="../coords", chunking={"time": 2})

# Copy a further file into an existing array, placed by its coordinates
copy_into("pr_day_2031.nc", "/pr", store="pr.zarr")
```

```sh
cf2zarr convert a.nc -o a.zarr
cf2zarr convert *.nc -o outdir/                 # one store per file
cf2zarr aggregate pr.zarr pr_*.nc --chunk-weight time=2
cf2zarr aggregate ens.zarr m*.nc --along realization --group /ens --external ../coords
```

## What is written

- **Data arrays**: the unpacked data type from cf-python, chunked with a port of zarr's `optimal_chunking()`, Blosc/zstd above 100 elements, and the "." chunk key separator. The Zarr `fill_value` is the R zarr default for the data type, meaning "never written". CF missing-data attributes are translated as in ncdfCF: a scalar `missing_value` (none for packed data) and `valid_range` in unpacked units. Data is copied in chunk-aligned slabs within `memory_limit`.
- **`cs`**: one CRS object per category. X and Y go in `planar`, with the grid mapping as `id: {"proj:wkt2": …}` (verbatim `crs_wkt`, else `pyproj.CRS.from_cf()`) plus any `geolocation`. Z goes in `vertical`, T in `temporal`, and all other axes in `undefined`. Coordinate values are `regular` when equally spaced, `explicit` up to 30 values, and `external` beyond that. Boundaries are `regular` when the offsets are constant, otherwise an external `(2, n)` array `<axis>_bounds` with dimensions `["bnds", axis]`. String-valued auxiliary coordinates (CF labels) become extra named coordinate sets. Scalar coordinates become length-1 axes outside `dimension_names`.
- **Secondary arrays** (external coordinates, boundaries, geolocation) are shared by the arrays in a data set. An existing one is verified to be identical, and an error is raised if it isn't.
- **`direction`** is a field of each coordinates object: EAST, NORTH, FUTURE, UP/DOWN from `positive` (default DOWN), OTHER for other numeric axes, also for length-1 axes; none for string-valued coordinates. `abbreviation` is only written for X, Y, Z and T. A netCDF dimension without a coordinate variable is an ordinal axis, with no `coordinates`.
- **Units** are written singular: time units `second` … `year` (CF/CFtime spellings such as `days` are converted; plural is accepted on reading), and `degree` for `degrees`, `degrees_east` and `degrees_north`. String-valued coordinates have no unit.
- **CF attributes covered by `cs` fields are not written**: on coordinates `axis`, `units`, `calendar`, `positive`, `bounds`, `climatology`, `coordinate_defines`, `formula_terms`, `computed_standard_name` (and `actual_range`); on data arrays `coordinates` and `grid_mapping`. External coordinate and boundary arrays carry no unit or time attributes: those are the `unit`/`time` fields of the coordinates that reference them. Geolocation arrays carry `unit` (the geolocation convention has no unit field). Data arrays keep `units`, the unit of the data values.
- **Attributes**: the variable's own CF attributes, minus the structural and encoding ones. `cell_methods` is rebuilt with netCDF names. Global attributes go on the anchor group, with `history` split into an array, most recent first. Aggregation keeps only global attributes that are equal in all files, and prepends an entry for the aggregation to `history`.

## Where the output differs from ncdfCF/geozarr

ncdfCF and geozarr write the `cs` convention in the same way as this package. The remaining differences:

- Always `cs`. geozarr switches to `spatial` + `proj` for plain north-up 2-D grids.
- The grid mapping WKT2 is the `id` of the planar CRS. ncdfCF writes it as a compound `cs.id`.
- Arrays without X or Y axes are allowed, as `cs` is generic. geozarr rejects them.
- A packed `valid_range` with one bound absent keeps the absent bound at ±max double. ncdfCF scales it with `scale_factor`.
- Attributes starting with `_`, such as `_CoordinateAxisType`, are dropped. ncdfCF keeps them.

## Not (yet) handled

Each of these raises an error or is skipped with a warning:

- Discrete sampling geometries (ncdfCF writes the `table` convention).
- Parametric vertical coordinates (cs `parametric`).
- Cell measures, ancillary variables.
- Numeric 1-D auxiliary coordinates.
- CRS objects shared from a group (`copy_into` reads inline CRS objects only).

## Tests

```sh
uv run pytest --cov=cf2zarr
uvx ruff check src tests
```

The tests use the three ncdfCF example files (`tests/data`) plus generated fixtures. Output is validated against local copies of the convention schemas (`tests/schemas`, `tests/schema_check.py`). The check also validates the `cs` and `geolocation` registration entries.

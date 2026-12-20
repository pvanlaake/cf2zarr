"""Convert CF netCDF files to Zarr v3 with the cs convention and friends."""

__version__ = "0.1.0"

from .aggregate import aggregate, copy_into  # noqa: E402
from .convert import convert  # noqa: E402

__all__ = ["convert", "aggregate", "copy_into", "__version__"]

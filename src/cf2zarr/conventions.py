"""Registration entries and small builders for the conventions used.

The registration entries are the full convention metadata objects, as the R
`zarr` package writes them with `zarr_convention$register()`. The `cs` entry
uses the values that its schema.json requires (`const`), which differ in places
from the registration block in the cs README.
"""

from __future__ import annotations

CS = {
    "schema_url": "https://raw.githubusercontent.com/R-CF/zarr_conventions_cs/refs/heads/main/schema.json",
    "spec_url": "https://raw.githubusercontent.com/R-CF/zarr_conventions_cs/refs/heads/main/README.md",
    "uuid": "e4dbf0b7-7a00-4ce6-b23e-484292014ab4",
    "name": "cs",
    "description": "Coordinate set convention for Zarr arrays",
}

REF = {
    "schema_url": "https://raw.githubusercontent.com/R-CF/zarr_convention_ref/refs/tags/v2.0.0/schema.json",
    "spec_url": "https://github.com/R-CF/zarr_convention_ref/blob/v2.0.0/README.md",
    "uuid": "d89b30cf-ed8c-43d5-9a16-b492f0cd8786",
    "name": "ref",
    "description": "External Reference Convention",
}

PROJ = {
    "schema_url": "https://raw.githubusercontent.com/zarr-conventions/proj/refs/tags/v0.1/schema.json",
    "spec_url": "https://github.com/zarr-conventions/proj/blob/v0.1/README.md",
    "uuid": "f17cb550-5864-4468-aeb7-f3180cfb622f",
    "name": "proj",
    "description": "Coordinate reference system information for geospatial data",
}

GEOLOCATION = {
    "schema_url": "https://raw.githubusercontent.com/R-CF/zarr_convention_geolocation/refs/tags/v2.0.0/schema.json",
    "spec_url": "https://github.com/R-CF/zarr_convention_geolocation/blob/v2.0.0/README.md",
    "uuid": "bb9ee930-8c60-4c47-ad6b-8daa558987ed",
    "name": "geolocation",
    "description": "Convention for storing geolocation arrays",
}


def register(attributes: dict, *conventions: dict) -> dict:
    """Add convention entries to `zarr_conventions` in `attributes`, skipping
    any that are already registered (matched by uuid)."""
    conv = attributes.setdefault("zarr_conventions", [])
    have = {c.get("uuid") for c in conv}
    for c in conventions:
        if c["uuid"] not in have:
            conv.append(dict(c))
            have.add(c["uuid"])
    return attributes


def ref(node: str) -> dict:
    """A `ref` object for a node in the same store."""
    return {"ref": {"node": node}}

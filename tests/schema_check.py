"""Validate Zarr metadata against the convention JSON schemas (local copies in
`schemas/`, resolved by their published URLs)."""
import json
import pathlib

import jsonschema
from referencing import Registry, Resource

HERE = pathlib.Path(__file__).parent / "schemas"
GH = "https://raw.githubusercontent.com/"
GEOLOCATION = GH + "R-CF/zarr_convention_geolocation/refs/tags/v2.0.0/schema.json"
URLS = {
    GH + "R-CF/zarr_convention_ref/refs/tags/v2.0.0/schema.json": "ref.json",
    GH + "zarr-conventions/proj/refs/tags/v0.1/schema.json": "proj.json",
    GEOLOCATION: "geo20.json",
    GH + "clbarnes/zarr-convention-uom/refs/tags/v1/schema.json": "uom.json",
}


def load(name):
    return json.loads((HERE / name).read_text())


REGISTRY = Registry().with_resources((url, Resource.opaque(load(fn))) for url, fn in URLS.items())
CS = jsonschema.Draft202012Validator(load("cs.json"), registry=REGISTRY)
REGISTRATIONS = {
    "cs": jsonschema.Draft202012Validator(load("cs.json")["$defs"]["conventionMetadata"]),
    "geolocation": jsonschema.Draft202012Validator(load("geo20.json")["$defs"]["conventionMetadata"]),
}


def errors(meta: dict) -> list[str]:
    """Validation errors of array or group metadata `meta` against the cs
    schema, including the registration entries of cs and geolocation."""
    out = [f"{'/'.join(map(str, e.absolute_path))}: {e.message[:200]}" for e in CS.iter_errors(meta)]
    for entry in meta.get("attributes", {}).get("zarr_conventions", []):
        if (v := REGISTRATIONS.get(entry.get("name"))) is not None:
            out += [f"zarr_conventions/{entry['name']}: {e.message[:200]}" for e in v.iter_errors(entry)]
    return out


def errors_in_store(path) -> dict[str, list[str]]:
    """Errors for every array with a `cs` attribute in a local Zarr store."""
    out = {}
    for p in pathlib.Path(path).rglob("zarr.json"):
        meta = json.loads(p.read_text())
        if "cs" in meta.get("attributes", {}):
            out[str(p.parent.relative_to(path))] = errors(meta)
    return out

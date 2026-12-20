"""Command line interface.

    cf2zarr convert IN.nc [IN2.nc ...] -o OUT [--anchor /] [--external coordinates]
                         [--geolocation geolocation]
    cf2zarr aggregate OUT.zarr IN.nc [IN2.nc ...] [--along time] [--var NAME]
                           [--name NAME] [--group /] [--external PATH] [--chunk-weight AXIS=W ...]

With several inputs, `convert` writes each file to its own store
OUT/<file stem>.zarr; with one input, OUT is the store itself.
"""

from __future__ import annotations

import argparse
import pathlib
import sys

from .aggregate import aggregate
from .convert import convert


def _weights(items: list[str] | None) -> dict | None:
    if not items:
        return None
    out = {}
    for it in items:
        axis, _, w = it.partition("=")
        if not axis or not w:
            raise SystemExit(f"Bad --chunk-weight '{it}': use AXIS=WEIGHT")
        out[axis] = float(w)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="cf2zarr", description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    c = sub.add_parser("convert", help="convert netCDF files, each to its own Zarr store")
    c.add_argument("inputs", nargs="+")
    c.add_argument("-o", "--output", required=True,
                   help="Zarr store (one input) or directory for the stores (several inputs)")
    c.add_argument("--anchor", default="/", help="group for the data set (default: /)")
    c.add_argument("--external", default="coordinates",
                   help="group for external coordinate arrays, relative to the anchor")
    c.add_argument("--geolocation", default="geolocation",
                   help="group for geolocation arrays, relative to the anchor")

    a = sub.add_parser("aggregate", help="aggregate netCDF files into one Zarr array")
    a.add_argument("output", help="Zarr store")
    a.add_argument("inputs", nargs="+")
    a.add_argument("--along", action="append", help="axis to aggregate along (default: time); repeatable")
    a.add_argument("--var", help="data variable, when files have more than one")
    a.add_argument("--name", help="name of the Zarr array (default: the variable name)")
    a.add_argument("--group", default="/", help="group in which to create the array (default: /)")
    a.add_argument("--external", help="group for external arrays, relative to --group")
    a.add_argument("--chunk-weight", action="append", metavar="AXIS=W", help="chunk weight; repeatable")

    for sp in (c, a):
        sp.add_argument("-q", "--quiet", action="store_true")
    args = p.parse_args(argv)

    if args.command == "convert":
        many = len(args.inputs) > 1
        if many:
            pathlib.Path(args.output).mkdir(parents=True, exist_ok=True)
        for fn in args.inputs:
            out = pathlib.Path(args.output) / (pathlib.Path(fn).stem + ".zarr") if many else args.output
            if not args.quiet:
                print(f"{fn} -> {out}")
            convert(fn, str(out), args.anchor, args.external, args.geolocation, verbose=not args.quiet)
    else:
        aggregate(args.inputs, args.output, along=args.along, var=args.var, name=args.name,
                  chunking=_weights(args.chunk_weight), external_coordinates=args.external,
                  group=args.group, verbose=not args.quiet)
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

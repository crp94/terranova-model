"""Thin CSV command line over the Python API."""
from __future__ import annotations

import argparse
import csv
import sys
from typing import List, Optional

import numpy as np

from .hub import DEFAULT_REPO


def _read_points(path: str, year_default: Optional[int]):
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        raise SystemExit(f"{path}: empty")
    cols = {c.lower(): c for c in rows[0]}
    years = None
    if "year" in cols:
        years = np.array([float(r[cols["year"]]) for r in rows])   # validate_years rejects non-integers
    elif year_default is not None:
        years = np.full(len(rows), int(year_default))
    else:
        raise SystemExit(f"{path}: no 'year' column and no --year given")
    values = np.array([float(r[cols["value"]]) for r in rows]) if "value" in cols else None
    if "iso3" in cols and "lon" in cols:
        raise SystemExit(f"{path}: give either iso3 or lon,lat columns, not both")
    if "iso3" in cols:
        return {"countries": [r[cols["iso3"]] for r in rows]}, years, values, rows
    if "lon" in cols and "lat" in cols:
        xy = np.array([[float(r[cols["lon"]]), float(r[cols["lat"]])] for r in rows], dtype=np.float32)
        return {"coords": xy}, years, values, rows
    raise SystemExit(f"{path}: need columns lon,lat or iso3")


def _write(path: str, rows, extra: dict) -> None:
    keys = list(rows[0].keys()) + list(extra)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader()
        for i, r in enumerate(rows):
            w.writerow({**r, **{k: f"{v[i]:.6g}" for k, v in extra.items()}})


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="terranova", description="TerraNova inference over CSV files")
    common = argparse.ArgumentParser(add_help=False)          # shared flags, accepted AFTER the subcommand
    common.add_argument("--weights", default=DEFAULT_REPO, help=f"repo id or local export dir (default: {DEFAULT_REPO})")
    common.add_argument("--device", default=None, help="cpu | cuda (default: cuda if available else cpu)")
    common.add_argument("--year", type=int, default=None, help="constant year when the CSV has no 'year' column")
    sub = ap.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("embed", parents=[common], help="frozen embeddings for coords or countries -> .npy")
    e.add_argument("--coords", help="CSV with lon,lat[,year] columns")
    e.add_argument("--countries", help="CSV with iso3[,year] columns")
    e.add_argument("--space", default="spatiotemporal", help="spatiotemporal | spatial | country | time | task")
    e.add_argument("--out", required=True, help="output .npy path")

    p = sub.add_parser("predict", parents=[common], help="NIG prediction of a trained task -> CSV")
    p.add_argument("--task", required=True, help="task id or unambiguous short key (e.g. g0, c0)")
    p.add_argument("--coords", help="CSV with lon,lat[,year] columns")
    p.add_argument("--countries", help="CSV with iso3[,year] columns")
    p.add_argument("--out", required=True, help="output CSV path")

    a = sub.add_parser("adapt", parents=[common], help="fit an adapter for a new variable, predict, and optionally calibrate/save")
    a.add_argument("--name", required=True, help="adapter name")
    a.add_argument("--train", required=True, help="CSV with lon,lat|iso3[,year],value columns")
    a.add_argument("--predict", required=True, help="CSV with lon,lat|iso3[,year] columns to predict on")
    a.add_argument("--mode", default="miss", help="task_row | miss | lora | vera | probe (probe has no predictive width)")
    a.add_argument("--rank", type=int, default=4)
    a.add_argument("--steps", type=int, default=300)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--calibrate", help="CSV with lon,lat|iso3[,year],value columns to calibrate the predictive intervals")
    a.add_argument("--save", help="path to save the adapter (writes <path> and <path>.json)")
    a.add_argument("--out", required=True, help="output CSV path")

    args = ap.parse_args(argv)

    try:
        return _dispatch(args)
    except (ValueError, KeyError, RuntimeError, FileNotFoundError) as e:
        # Library-level validation errors (bad coords/years, unknown task/ISO3, unknown mode,
        # architecture/hash mismatches, ...) surface as a clean one-line SystemExit, not a
        # traceback. argparse errors and our own CSV checks already raise SystemExit directly.
        raise SystemExit(str(e)) from e


def _dispatch(args: argparse.Namespace) -> int:
    from .inference import TerraNova
    model = TerraNova.from_pretrained(args.weights, device=args.device)

    if args.cmd in ("embed", "predict"):
        src = args.coords or args.countries
        if src is None:
            raise SystemExit("give --coords or --countries")
        kw, years, _, rows = _read_points(src, args.year)
        if args.cmd == "embed":
            np.save(args.out, model.embed(year=years, space=args.space, **kw))
        else:
            pr = model.predict(args.task, year=years, **kw)
            _write(args.out, rows, {"mean": pr.mean, "sigma": pr.sigma, "epistemic": np.sqrt(pr.epistemic_var)})
        return 0

    from .adapt import Adapter
    kw, years, values, _ = _read_points(args.train, args.year)
    if values is None:
        raise SystemExit("--train needs a 'value' column")
    ad = Adapter.fit(model, args.name, year=years, values=values, mode=args.mode, rank=args.rank, steps=args.steps, seed=args.seed, **kw)
    if args.calibrate:
        kw_c, years_c, values_c, _ = _read_points(args.calibrate, args.year)
        ad.calibrate(year=years_c, values=values_c, **kw_c)
    kw_q, years_q, _, rows = _read_points(args.predict, args.year)
    pr = ad.predict(year=years_q, level=0.9, **kw_q)
    extra = {"mean": pr.mean, "sigma": pr.sigma_raw, "lower90": pr.lower, "upper90": pr.upper}
    _write(args.out, rows, extra)
    if args.save:
        ad.save(args.save)
    print(f"adapted '{args.name}' ({ad.mode}, {ad.n_trainable} trainable params; intervals "
          f"{'calibrated' if pr.calibrated else 'RAW, uncalibrated'})", file=sys.stderr)
    return 0

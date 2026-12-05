"""L_T on the 5810 build-out page (owner 2026-12-05): each network frame's trip cost saved
(research/roadless/trip_cost.py) beside its L_P, on exactly the ground its plate draws. A frame's
road is the corridor its frames' run carved (compute.frames_of's corridor_<m>, the plate's), and
the footprints it opens are the atoms open by its stop (atom_stop: carved, or cleared beside the
road by a joint SIMP answer), on the block's geometry as the baseline stored it (baseline.npz: the
boundary, the street lines, the footprints, in the frames' own coordinates).

The page's trip-cost world is PARAMS, set here and nowhere below (the edge): walking ten times
driving's cost a metre, 160 sources, pairs 50 m apart or more, the street a 3 m half-width road,
a 1 m raster. Per network run its frames' TripCost go into <key>_<run>_trips.json beside the
frames (the run's folder: sheet.runs_of over sheet.STUDIES), PARAMS with them; a record under other
params is refused where it is read, and recomputed by `frames`.

    S=research/roadless/atlas/roads5810/trips.py       # from the repo root, PYTHONPATH=.
    uv run python $S frames [<key> ..]     # the page's networks' (or the keys') missing records
    uv run python $S page                  # L_T into DATA (`LT`), by frame
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[_v] = "1"      # the pool's workers single-threaded (set before numpy loads)

import dataclasses  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import shapely  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import local  # noqa: E402
import render  # noqa: E402
import sheet  # noqa: E402
import trip_cost as tc  # noqa: E402  (research/roadless: compute put it on the path)

PARAMS = tc.TripParams(walk=10.0, sources=160, min_m=50.0, street_band_m=3.0, pixel_m=1.0)
WORKERS = 12          # processes (each ~10 -- 20 s a frame on 5810, ~1 GB); changes no result
TOL = 1e-9            # a frame two runs share: the same corridor, the same L_T


def record_of(key: str, run: str, *, data: Path) -> Path:
    return data / f"{key}_{run}_trips.json"


def current(path: Path) -> bool:
    """Whether the record at `path` exists and was scored under PARAMS."""
    return path.exists() and json.loads(path.read_text())["params"] == dataclasses.asdict(PARAMS)


def frames(keys: list[str]) -> None:
    """Every run of the networks `keys` without a current record: its frames scored (one pool,
    one no-road world), a record a run."""
    todo: list[tuple[str, str, Path, list[int]]] = []
    jobs: list[tc.Frame] = []
    for key in keys:
        data, runs = sheet.runs_of(key, studies=sheet.STUDIES)
        for run in runs:
            if current(record_of(key, run, data=data)):
                continue
            d = np.load(data / f"{key}_{run}.npz", allow_pickle=True)   # our own: WKB as objects
            stops = [int(s) for s in d["stops"]]
            atoms = shapely.from_wkb(d["atoms"])
            astop = d["atom_stop"]
            for k, mm in enumerate(stops, start=1):
                [road] = d[f"corridor_{mm}"]
                op = atoms[(astop >= 1) & (astop <= k)]
                jobs.append(tc.Frame(road=bytes(road), opened=shapely.to_wkb(shapely.union_all(op))
                                     if len(op) else None))
            todo.append((key, run, data, stops))
    if not jobs:
        print("trips: every record current", flush=True)
        return
    b = np.load(sheet.PAGE.data / "baseline.npz", allow_pickle=True)
    [boundary] = shapely.from_wkb(b["boundary"])
    [streets] = shapely.from_wkb(b["streets"])
    out = iter(tc.score_frames(jobs, boundary=boundary, streets=streets,
                               polys=shapely.from_wkb(b["polys"]), params=PARAMS, workers=WORKERS))
    for key, run, data, stops in todo:
        got = {str(mm): next(out) for mm in stops}
        rec = dict(params=dataclasses.asdict(PARAMS), name=PARAMS.name,
                   stops={mm: dataclasses.asdict(t) for mm, t in got.items()})
        record_of(key, run, data=data).write_text(json.dumps(rec, indent=1))
        print(f"{key} {run}: L_T " + ", ".join(f"{t.L_T:.3f}" for t in got.values()), flush=True)


def lt_of(key: str, *, data: Path) -> dict[str, float]:
    """Per frame DDD of network `key` (its runs in `data`) its L_T, from records under PARAMS; a
    frame two runs share agrees in both."""
    _, runs = sheet.runs_of(key, studies=(data,))
    out: dict[str, float] = {}
    for run in runs:
        path = record_of(key, run, data=data)
        rec = json.loads(path.read_text())
        if rec["params"] != dataclasses.asdict(PARAMS):
            raise SystemExit(f"{path.name}: scored under {rec['name']}, the page's is {PARAMS.name}"
                             " (trips.py frames)")
        info = json.loads((data / f"{key}_{run}.json").read_text())
        for mm, DDD in render.frame_names(info).items():
            lt = float(rec["stops"][str(mm)]["L_T"])
            if DDD in out and abs(out[DDD] - lt) > TOL:
                raise AssertionError(f"{key} {DDD}: L_T {out[DDD]} in one run, {lt} in another")
            out[DDD] = lt
    return out


def page() -> None:
    """`LT` (rounded to 0.001) into each row of the page's DATA, by its frame."""
    path = HERE / "index.html"
    html = path.read_text()
    rows: dict[str, list[dict[str, Any] | None]] = local.js(html, "DATA")
    for key, frs in rows.items():
        data, _ = sheet.runs_of(key, studies=sheet.STUDIES)
        lt = lt_of(key, data=data)
        for r in frs:
            if r is not None:          # a per-budget method's slider step below its first
                r["LT"] = round(lt[r["f"]], 3)
    path.write_text(local.with_js(html, "DATA", rows, lines=False))
    print(f"L_T into the page's rows ({len(rows)} networks)", flush=True)


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["frames"]:
            frames(list(local.js((HERE / "index.html").read_text(), "DATA")))
        case ["frames", *keys]:
            frames(keys)
        case ["page"]:
            page()
        case _:
            raise SystemExit(__doc__)

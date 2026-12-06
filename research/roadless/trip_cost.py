"""Trip cost on a road network: L_T, the share of shortest-path trip cost the roads save (owner
2026-12-05: a second score beside escape time's L_P, prototyped in the sdd note
2026-12-05-directness; the wiki's "Shortest-path trips inside the block rank the loop networks
first").

The world (World): a raster of the block at TripParams.pixel_m. Road pixels (the network's paved
ground, and the street: its lines buffered by street_band_m) cost 1 a metre; open ground costs
`walk` a metre (walking `walk` times slower than driving); building footprints neither under a road
nor opened (a clearing's) are walls. A trip between two homes (each at its nearest passable pixel,
its door) costs the cheapest 8-neighbour path between them: walk to any road, drive, walk off, or
walk the whole way. Adding road only adds cheap pixels, so no trip whose doors stay put gets dearer
(monotone; no entry-point rule to game).

Pairs: `sources` homes, every k-th in Morton order of their centroids, to every home, weighted by
both homes' footprint areas; pairs under min_m apart (straight line between centroids) left out,
and pairs the no-road world cannot join. Per frame (TripCost):
  L_T = 1 - E[cost] / E[cost with no roads] (the share of trip cost the roads save, as L_P is of
    escape time); its error half the gap between the two interleaved halves of the sources;
  coverage and shape, against a perfectly direct network with the same reach (walk to the
    nearest road, drive straight to the road nearest the other home, walk off; or walk the whole
    way if cheaper): coverage = 1 - E[ideal] / E[cost with no roads], shape = E[ideal] / E[cost]
    (1 for a network as direct as straight lines; the ideal walks to the nearest road, not the
    best one for the trip, so a pair's ideal can exceed its trip where the trip walks aslant to
    a road pixel nearer the other home);
  directness E[cost] / E[straight line] and the no-road world's.

Every parameter that changes a result is a TripParams field (required, no defaults) and part of its
`name`, set once where a script meets its configuration (the 5810 build-out page's
atlas/roads5810/trips.py) and stored with every result.

    PYTHONPATH=. uv run python research/roadless/trip_cost.py check [no-road|no-walls|king]

check: the synthetic block (`synthetic`) against bounds worked by hand (`check`'s docstring); each
fault a mutation of this module's code (MUTATIONS), which must fail it.
"""
from __future__ import annotations

import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, TypeAlias

import numpy as np
import shapely
from numpy.typing import NDArray
from scipy import ndimage
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import dijkstra

F64: TypeAlias = NDArray[np.float64]
I64: TypeAlias = NDArray[np.int64]
Mask: TypeAlias = NDArray[np.bool_]

CHUNK = 16     # sources per Dijkstra call: bounds its (chunk x pixels) matrix; changes no result
MARGIN_PIX = 2  # the raster's margin around the block and its street band, in pixels


@dataclass(frozen=True, kw_only=True)
class TripParams:
    """Every result-changing setting of a trip-cost world (module docstring)."""
    walk: float            # open ground's cost a metre over a road's (W)
    sources: int           # source homes, every k-th in Morton order
    min_m: float           # pairs closer than this (centroids' straight line) left out
    street_band_m: float   # the street's half-width as a road
    pixel_m: float         # the raster's pixel

    @property
    def name(self) -> str:
        return (f"tc.w{self.walk:g}.s{self.sources}.m{self.min_m:g}.b{self.street_band_m:g}"
                f".p{self.pixel_m:g}")


@dataclass(frozen=True, kw_only=True)
class TripCost:
    """A network's trips scored against the no-road world's (module docstring)."""
    L_T: float
    L_T_err: float
    coverage: float
    shape: float
    directness: float
    directness_none: float
    pairs: int


class Trips(NamedTuple):
    """Per (source, home) the cheapest trip's cost and the perfectly direct network's."""
    cost: F64
    ideal: F64


def _morton(a: int, b: int) -> int:
    z = 0
    for k in range(16):
        z |= ((a >> k) & 1) << (2 * k) | ((b >> k) & 1) << (2 * k + 1)
    return z


class World:
    """A block on the raster (module docstring): its boundary, its street lines and its footprints
    (the homes) in one planar frame, metres."""

    def __init__(self, *, boundary: Any, streets: Any, polys: NDArray[np.object_],
                 params: TripParams) -> None:
        self.params = params
        pix = params.pixel_m
        band = shapely.buffer(streets, params.street_band_m)
        area = shapely.union(boundary, band)
        lo = np.asarray(area.bounds[:2]) - MARGIN_PIX * pix
        self.lo = lo
        self.shape = (int(np.ceil((area.bounds[2] - lo[0]) / pix)) + MARGIN_PIX + 1,
                      int(np.ceil((area.bounds[3] - lo[1]) / pix)) + MARGIN_PIX + 1)
        self.inside = self.raster(area)
        self.street = self.raster(band)
        self.built = self.raster(shapely.union_all(polys)) & ~self.street
        c = shapely.centroid(polys)
        self.home_xy = np.column_stack([shapely.get_x(c), shapely.get_y(c)])
        self.w = np.asarray(shapely.area(polys), dtype=np.float64)
        ij = ((self.home_xy - lo) / pix).astype(np.int64)
        order = np.argsort(np.array([_morton(int(a), int(b)) for a, b in ij]))
        self.src = order[:: max(1, len(order) // params.sources)][:params.sources]
        e = self.home_xy[self.src][:, None, :] - self.home_xy[None]
        self.straight = np.hypot(e[..., 0], e[..., 1])

    def raster(self, geom: Any) -> Mask:
        """Per pixel whether its centre lies in `geom`."""
        pix = self.params.pixel_m
        i, j = np.meshgrid(np.arange(self.shape[0]), np.arange(self.shape[1]), indexing="ij")
        shapely.prepare(geom)
        return np.asarray(shapely.contains_xy(geom, self.lo[0] + (i.ravel() + 0.5) * pix,
                                              self.lo[1] + (j.ravel() + 0.5) * pix)
                          ).reshape(self.shape)

    def cost(self, *, road: Mask, opened: Mask) -> F64:
        """Per pixel its cost a metre (inf: a wall): `road` and the street 1, open ground (and a
        footprint `opened`) the walk's, the rest of the footprints and all beyond the block inf."""
        c = np.full(self.shape, np.inf)
        c[self.inside & ~(self.built & ~opened)] = self.params.walk
        c[road | self.street] = 1.0
        c[~self.inside] = np.inf
        return c

    def trips(self, *, road: Mask, opened: Mask) -> Trips:
        """The cheapest trips and the perfectly direct network's (module docstring)."""
        c = self.cost(road=road, opened=opened)
        idx, door = self._doors(c)
        d = self._from_sources(self._graph(c, idx), door, np.arange(len(self.src)))
        walk = np.where(np.isfinite(c), self.params.walk, np.inf)    # the same pixels, all walked
        Gw = self._graph(walk, idx)
        dw = self._from_sources(Gw, door, np.arange(len(self.src)))
        on = (road | self.street) & (idx >= 0)
        acc, _, near = dijkstra(Gw, directed=False, indices=idx[on], min_only=True,
                                return_predecessors=True)
        flat = np.flatnonzero((idx >= 0).ravel())                # node -> raster cell
        a = acc[door]
        nd = near[door]
        cell = flat[np.where(nd >= 0, nd, 0)]
        rxy = self.lo + self.params.pixel_m * (
            np.column_stack(np.unravel_index(cell, self.shape)) + 0.5)
        r = rxy[self.src][:, None, :] - rxy[None]
        ideal = a[self.src][:, None] + a[None] + np.hypot(r[..., 0], r[..., 1])
        return Trips(cost=d, ideal=np.minimum(ideal, dw))

    def _doors(self, c: F64) -> tuple[NDArray[np.int64], I64]:
        """Per pixel its node (-1 a wall), and per home its door's node: its centroid's nearest
        passable pixel."""
        ok = np.isfinite(c)
        idx = -np.ones(self.shape, dtype=np.int64)
        idx[ok] = np.arange(int(ok.sum()))
        _, (ii, jj) = ndimage.distance_transform_edt(~ok, return_indices=True)
        h = ((self.home_xy - self.lo) / self.params.pixel_m).astype(np.int64)
        return idx, idx[ii[h[:, 0], h[:, 1]], jj[h[:, 0], h[:, 1]]]

    def door_cells(self, *, road: Mask, opened: Mask) -> I64:
        """Per home its door's raster cell (flat index)."""
        c = self.cost(road=road, opened=opened)
        _, door = self._doors(c)
        return np.flatnonzero(np.isfinite(c).ravel())[door]

    def costs(self, *, road: Mask, opened: Mask, rows: I64) -> F64:
        """The cheapest trips alone (`trips`' cost) from the sources `rows` (positions in `src`)
        to every home: a road's trip saving (ears.py's Trips) without the direct network's."""
        c = self.cost(road=road, opened=opened)
        idx, door = self._doors(c)
        return self._from_sources(self._graph(c, idx), door, rows)

    def fields(self, *, road: Mask, opened: Mask, rows: I64) -> F64:
        """Per source of `rows` (positions in `src`) the cheapest cost from its door to every
        pixel ((len(rows),) + shape; inf a wall or beyond the block): ears.py's trip screen."""
        c = self.cost(road=road, opened=opened)
        idx, door = self._doors(c)
        d = dijkstra(self._graph(c, idx), directed=False, indices=door[self.src[rows]])
        out = np.full((len(rows), self.shape[0] * self.shape[1]), np.inf)
        out[:, np.flatnonzero((idx >= 0).ravel())] = d
        return out.reshape((len(rows),) + self.shape)

    def walked(self, *, road: Mask, opened: Mask) -> tuple[csr_matrix, NDArray[np.int64], I64]:
        """The walking world (`trips`' direct network's walk): the same passable pixels, every one
        walked; (its graph, per pixel its node (-1 a wall), per home its door's node)."""
        c = self.cost(road=road, opened=opened)
        idx, door = self._doors(c)
        return self._graph(np.where(np.isfinite(c), self.params.walk, np.inf), idx), idx, door

    def _from_sources(self, G: csr_matrix, door: I64, rows: I64) -> F64:
        s = door[self.src[rows]]
        return np.vstack([dijkstra(G, directed=False, indices=s[k:k + CHUNK])[:, door]
                          for k in range(0, len(s), CHUNK)])

    def _graph(self, c: F64, idx: NDArray[np.int64]) -> csr_matrix:
        """The 8-neighbour graph of the passable pixels, an edge its length times its two pixels'
        mean cost."""
        rows, cols, vals = [], [], []
        n0, n1 = self.shape
        for da, db in ((0, 1), (1, 0), (1, 1), (1, -1)):
            sa = (slice(max(0, -da), n0 - max(0, da)), slice(max(0, -db), n1 - max(0, db)))
            sb = (slice(max(0, da), n0 - max(0, -da) or None),
                  slice(max(0, db), n1 - max(0, -db) or None))
            a, b = idx[sa], idx[sb]
            sel = (a >= 0) & (b >= 0)
            rows.append(a[sel])
            cols.append(b[sel])
            vals.append(np.hypot(da, db) * self.params.pixel_m * 0.5 * (c[sa][sel] + c[sb][sel]))
        n = int((idx >= 0).sum())
        return coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(n, n)).tocsr()

    def none(self) -> Trips:
        """The no-road world's trips (the street only)."""
        no = np.zeros(self.shape, dtype=bool)
        return self.trips(road=no, opened=no)

    def pairs(self, d: F64, *, base: F64) -> Mask:
        """Per (source, home) whether the pair counts: its homes min_m apart or more, joined in
        the no-road world (`base`, its costs) and in `d`'s."""
        return np.asarray((self.straight >= self.params.min_m) & np.isfinite(base)
                          & np.isfinite(d))

    def weights(self) -> F64:
        """Per (source, home) the pair's weight, the two homes' footprint areas' product."""
        return np.asarray(self.w[self.src][:, None] * self.w[None])

    def _sum(self, x: F64, ok: Mask, rows: Mask) -> float:
        m = ok & rows[:, None]
        return float((self.weights()[m] * x[m]).sum())

    def L_T(self, d: F64, *, base: F64) -> float:
        """L_T of the trips' costs `d` (all sources' rows) against the no-road world's `base`
        (`score`'s; ears.py's Trips credits its difference)."""
        ok = self.pairs(d, base=base)
        every = np.ones(len(self.src), dtype=bool)
        return 1.0 - self._sum(d, ok, every) / self._sum(base, ok, every)

    def score(self, t: Trips, *, base: Trips) -> TripCost:
        """`t` against the no-road world's `base` (module docstring)."""
        d, d0 = t.cost, base.cost
        ok = self.pairs(d, base=d0)
        half = np.arange(len(self.src)) % 2

        def mean(x: F64, rows: Mask) -> float:
            return self._sum(x, ok, rows)

        def lt(rows: Mask) -> float:
            return 1.0 - mean(d, rows) / mean(d0, rows)

        every = np.ones(len(self.src), dtype=bool)
        return TripCost(L_T=self.L_T(d, base=d0), L_T_err=abs(lt(half == 0) - lt(half == 1)) / 2,
                        coverage=1.0 - mean(t.ideal, every) / mean(d0, every),
                        shape=mean(t.ideal, every) / mean(d, every),
                        directness=mean(d, every) / mean(self.straight, every),
                        directness_none=mean(d0, every) / mean(self.straight, every),
                        pairs=int(ok.sum()))


# ---------------------------------------------------------------- many frames in a pool

class Frame(NamedTuple):
    """A frame to score: its paved ground and the footprints it opens (WKB; None: nothing)."""
    road: bytes
    opened: bytes | None


_WORLD: World | None = None
_BASE: Trips | None = None


def _init(boundary: bytes, streets: bytes, polys: list[bytes], params: TripParams,
          base: Trips) -> None:
    global _WORLD, _BASE
    _WORLD = World(boundary=shapely.from_wkb(boundary), streets=shapely.from_wkb(streets),
                   polys=np.asarray(shapely.from_wkb(np.asarray(polys, dtype=object))),
                   params=params)
    _BASE = base


def _score(f: Frame) -> TripCost:
    assert _WORLD is not None and _BASE is not None
    no = np.zeros(_WORLD.shape, dtype=bool)
    road = _WORLD.raster(shapely.from_wkb(f.road))
    opened = no if f.opened is None else _WORLD.raster(shapely.from_wkb(f.opened))
    return _WORLD.score(_WORLD.trips(road=road, opened=opened), base=_BASE)


def score_frames(frames: list[Frame], *, boundary: Any, streets: Any, polys: NDArray[np.object_],
                 params: TripParams, workers: int) -> list[TripCost]:
    """Each frame's TripCost on the block, `workers` processes (each its own World; the no-road
    world solved once, here). The caller sets the numeric libraries single-threaded."""
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    world = World(boundary=boundary, streets=streets, polys=polys, params=params)
    base = world.none()
    print(f"trip cost {params.name}: world {world.shape}, no-road trips ({time.time() - t0:.0f}s)",
          flush=True)
    args = (shapely.to_wkb(boundary), shapely.to_wkb(streets),
            list(shapely.to_wkb(np.asarray(polys, dtype=object))), params, base)
    with ProcessPoolExecutor(workers, initializer=_init, initargs=args) as ex:
        out = list(ex.map(_score, frames))
    print(f"trip cost {params.name}: {len(frames)} frames ({time.time() - t0:.0f}s)", flush=True)
    return out


# ---------------------------------------------------------------- the check

CHECK = TripParams(walk=10.0, sources=19, min_m=50.0, street_band_m=3.0, pixel_m=1.0)
SYN_W, SYN_H = 200.0, 120.0      # the synthetic block: a field, its street along y = 0
ROAD_Y = (56.5, 63.5)            # its road: a 7 m band across the field
WALL = (95.0, 105.0, 66.0, SYN_H)  # a building (x0, x1, y0, y1) between the far pair, up to the
                                   # block's edge: the only way round is below it
FAR = ((40.0, 80.0), (190.0, 80.0))  # the pair the bounds are worked for (1 m homes' corners;
                                     # the first a source)


def synthetic() -> tuple[Any, Any, NDArray[np.object_], Any]:
    """The check's block: a 200 x 120 m field, its street along y = 0, 1 m homes on a 10 m
    lattice (none inside the wall), the wall; and its road."""
    homes = [shapely.box(x, y, x + 1, y + 1) for x in np.arange(10.0, SYN_W, 10.0)
             for y in np.arange(20.0, SYN_H, 20.0)
             if not (WALL[0] - 1 <= x <= WALL[1] and WALL[2] - 1 <= y <= WALL[3])]
    polys = np.asarray(homes + [shapely.box(WALL[0], WALL[2], WALL[1], WALL[3])], dtype=object)
    boundary = shapely.box(0.0, 0.0, SYN_W, SYN_H)
    streets = shapely.LineString([(0.0, 0.0), (SYN_W, 0.0)])
    road = shapely.box(0.0, ROAD_Y[0], SYN_W, ROAD_Y[1])
    return boundary, streets, polys, road


def _octile(dx: float, dy: float) -> float:
    dx, dy = abs(dx), abs(dy)
    return max(dx, dy) - min(dx, dy) + math.sqrt(2.0) * min(dx, dy)


def check(fault: str | None) -> None:
    """The synthetic block (`synthetic`), W 10, pixel 1 m. For the far pair (FAR: homes at x 40
    and 190, y 80, 150 m apart across the wall):
    (1) with no road its trip walks round under the wall: at least W times the octile length
      from the first home to the pixel past the wall's lower left corner, along the wall's foot
      and from the pixel past its lower right corner to the second home, less two pixels'
      walking (the doors, a pixel off each home);
    (2) with the road it walks down to the road and drives: at most W times twice the walk
      from y 80.5 to the road's top pixel, plus the drive and two pixels' walking;
    (3) no trip whose doors stay put gets dearer with the road (monotone); the no-road world's
      L_T 0, the road's above 0;
    (4) as many sources as asked for.
    Faults (mutations, MUTATIONS) no-road (2), no-walls (1), king (1: a diagonal step costing
    a straight one) fail it."""
    if fault is not None:
        print(f"check: mutant {fault}")
        _mutant(fault).check(None)
        return
    boundary, streets, polys, road_g = synthetic()
    world = World(boundary=boundary, streets=streets, polys=polys, params=CHECK)
    W, pix = CHECK.walk, CHECK.pixel_m
    no = np.zeros(world.shape, dtype=bool)
    road = world.raster(road_g)
    base = world.none()
    t = world.trips(road=road, opened=no)
    home = {(round(float(x), 1), round(float(y), 1)): k for k, (x, y) in
            enumerate(world.home_xy)}
    a, b = (home[(x + 0.5, y + 0.5)] for x, y in FAR)
    at = np.flatnonzero(world.src == a)
    if len(at) != 1:
        raise SystemExit("check: the far pair's first home is not a source; move FAR")
    ia = int(at[0])
    ok = True

    def judge(what: str, good: bool, got: float, bound: str) -> None:
        nonlocal ok
        ok &= good
        print(f"  {what}: {got:.3f} ({bound}) {'ok' if good else 'FAIL'}")

    (ax, ay), (bx, by) = world.home_xy[a], world.home_xy[b]
    foot = WALL[2] - 0.5 * pix                       # the pixel centres under the wall
    left, right = WALL[0] - 0.5 * pix, WALL[1] + 0.5 * pix
    lower = W * (_octile(left - ax, foot - ay) + (right - left) + _octile(bx - right, foot - by)
                 - 2 * pix)
    judge("(1) no road, far pair", bool(base.cost[ia, b] >= lower), float(base.cost[ia, b]),
          f">= {lower:.3f}")
    walk_down = (ay - (ROAD_Y[1] - 0.5 * pix))
    upper = W * 2 * walk_down + (bx - ax) + 2 * W * pix
    judge("(2) road, far pair", bool(t.cost[ia, b] <= upper), float(t.cost[ia, b]),
          f"<= {upper:.3f}")
    still = world.door_cells(road=no, opened=no) == world.door_cells(road=road, opened=no)
    pair = still[world.src][:, None] & still[None]
    worse = float(np.max(np.where(pair, t.cost - base.cost, -np.inf)))
    judge("(3) monotone: the worst rise", worse <= 1e-9, worse, "<= 0")
    s0, s1 = world.score(base, base=base), world.score(t, base=base)
    judge("(3) L_T, no road", s0.L_T == 0.0, s0.L_T, "== 0")
    judge("(3) L_T, road", s1.L_T > 0.0, s1.L_T, "> 0")
    judge("(4) sources", len(world.src) == CHECK.sources, float(len(world.src)),
          f"== {CHECK.sources}")
    print(f"  road: {s1}")
    print("check: " + ("PASS" if ok else "FAIL"))
    if not ok:
        raise SystemExit(1)


MUTATIONS: dict[str, tuple[str, str]] = {
    "no-road": ("        c[road | self.street] = 1.0\n", "        c[self.street] = 1.0\n"),
    "no-walls": ("        c[self.inside & ~(self.built & ~opened)] = self.params.walk\n",
                 "        c[self.inside] = self.params.walk\n"),
    "king": ("            vals.append(np.hypot(da, db) * self.params.pixel_m",
             "            vals.append(1.0 * self.params.pixel_m"),
}


def _mutant(fault: str) -> Any:
    """This module with the fault's mutation (MUTATIONS) applied once, loaded afresh: a guard's
    fault is its code broken, not its inputs (ears.py's pattern)."""
    import importlib.util
    import tempfile
    if fault not in MUTATIONS:
        raise SystemExit(f"a check's fault: {'|'.join(MUTATIONS)}")
    old, new = MUTATIONS[fault]
    src = Path(__file__).read_text()
    a, b = src.index("MUTATIONS: dict["), src.index("def _mutant(")   # the table spells it too
    head, table, tail = src[:a], src[a:b], src[b:]
    if (head + tail).count(old) != 1:
        raise ValueError(f"{fault}: its text occurs {(head + tail).count(old)} times, not once")
    name = f"trip_cost_{fault.replace('-', '_')}.py"
    p = Path(tempfile.mkdtemp(prefix="trip_cost_mutant_")) / name
    p.write_text(head.replace(old, new) + table + tail.replace(old, new))
    spec = importlib.util.spec_from_file_location(p.stem, p)
    assert spec is not None and spec.loader is not None
    m = importlib.util.module_from_spec(spec)
    sys.modules[p.stem] = m
    spec.loader.exec_module(m)
    return m


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["check"]:
            check(None)
        case ["check", fault]:
            check(fault)
        case _:
            raise SystemExit(__doc__)

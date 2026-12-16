"""The 5810 build-out page's networks from the pilots of 2026-10-27 (owner 2026-10-28): roads grown
from the street as a front (research/roadless/growth.py), reblocking by ears (ears.py), the joint
SIMP's answers (road_simp.py rev 8, `.cjoint`), the partition SIMP's (partition.py) and the grid
templates' (templates.py). Each is read from its study's rows into a compute.Network and built
out like the page's other networks: its frames' rasters, lenses, escape times and sheets
(compute.frames_of: one heavy process, ~9 GB a carved mesh on 5810), their trip costs (trips.py),
its plates (render.py's), and its page rows (DATA: f, D, n, km, LP, C, LT) and entries (NETS,
CLASS, DOT, KEY, POINTS).

A family (Family, a Strategy, chosen on the command line) names the method, styles it and builds
its source (Source, a Strategy):
  Lineup: a shipped method's network from the lineup (compute.lineup_roads), its prefixes its
    first roads in the lineup's canonical order, one run `slider` at the slider's targets (and the
    whole network where it falls short), its frames in PAGE.networks. A line on the chart.
  Grown: a growth or ears run's steps (growth_rows/<block>/<plan>/: tri_step.parquet, per
    triangle of the eps world's mesh, the plain mesh, the step it was grown in; steps.parquet,
    a row per state). Prefix s is the triangles grown before step s, unioned and smoothed as the
    growth study's frames are (.superpowers/sdd/2026-10-27-growth/frames.py's `region`:
    road_simp.SMOOTH_M); the shortest prefix whose exact D reaches each slider target is its
    frame (the whole run where it falls short). Two smoothings part by a few m^2 (4 -- 10 m^2
    between neighbouring steps on 5810, over Carving.of's tolerance), so each stop's corridor is
    unioned with the last stop's, on the mesh's grid (gap_complex.FEATURE_M; off it, two stops'
    outlines left vertices 1e-9 m apart, which the carved mesh's conformity refused on the
    islands run):
    the stops nest, a stop's D read on what is carved (its own region's, which picked it, within
    the grid's half millimetre). Carved as a kappa-10 road under RUNTIME whatever the
    run's contrast: the grounded runs too, so every method on the page compares under one
    metric. A line on the chart.
  Answers: an optimizer's answer per budget (one run each, `at<DDD>`, DDD its budget): its paved
    ground, its roads as lines where it has them, the buildings it clears beside them (the joint
    SIMP's: proj(y) >= 1/2 at the last beta); one frame, its own mesh (road_simp.scored's
    carving, so road_simp.MESHES caches it), its L_P and D checked against the optimizer's own
    score. Diamonds on the chart; the plates hold the answer below the slider's budget, the
    baseline below the first. Its runs (Runs, resolved once from the spec): the rows' folders
    whose names the spec matches, {D} each one's budget and any other field ({n}) a number bound
    per budget by the one run there (the partition SIMP's start, its size changing with D); the
    method's key the spec without D{D}., each other field its values joined (spec20,40,64s0).
n is a frame's road pieces (its lines; else its ground's skeleton on a 1 m raster, merged between
junctions, as road_simp's roads answer is read), km their length. C is sheet.added's (the stop's
sheet less its own mesh's baseline), LT trips.lt_of's (the trip cost its ground saves).

    S=research/roadless/atlas/roads5810/networks.py    # from the repo root, PYTHONPATH=.
    uv run python $S add <family> <spec..>             # frames, trips, plates, page
    uv run python $S frames|trips|plates|page <family> <spec..>
    uv run python $S ready                             # finished runs not yet on the page
    uv run python $S drop <key>                        # a superseded method off the page

families and specs:
  growth <plan>                               growth_rows/<block>/<plan> (growth.Plan's name)
  ears <plan>                                 the same folder (ears.Plan's name)
  joint paved|roads <plan with D{D}>          road_simp_rows/<RUNTIME>/<plan> at each D it holds
  partition band|cut <plan with D{D}[, {n}]>  partition_rows/<RUNTIME>/<plan>, the same ({n}: the
                                              start's size, one run a budget)
  templates <plan with D{D}>                  templates_rows/<RUNTIME>/<plan>, the same
  spurs <plan with D{D}, {n}, {x}>            spurs_rows/<RUNTIME>/<plan> (spurs.py): a cut ({n}
                                              its start's size) plus the greedy's roads to {x}
                                              more D, at D its total
  lineup <method>                             the lineup's stored network of a shipped method
                                              (compute.lineup_roads, in its canonical order), its
                                              prefixes cut as Grown's are, at the slider's targets

On the page (2026-10-28), each one `add`:
  growth gr.k10.att.greedy.N48.sep14.n2s0.1.B21m8k2.K0.D0.15.v2
  growth gr.k10.att.e1s0.N48.sep14.n2s0.1.B21m8k2.K0.D0.15.v2
  growth gr.gl0.25Croad.att.greedy.N48.sep14.n2s0.1.B0.K0.D0.15.v2
  growth gr.gl0.25Croad.att.e1s0.N48.sep14.n2s0.1.B0.K0.D0.15.v2
  joint paved 'rs.D{D}.s0.1.r7.q1,2,3,3,3.b1,2,4,8,16.i60.uOC.cjoint.p1e0.0001v8'
  joint roads 'rs.D{D}.s0.1.r7.q1,2,3,3,3.b1,2,4,8,16.i60.uOC.cjoint.p1e0.0001v8'
  growth gr.k10.att.greedy.N48.sep14.n2s0.3.B21m8k2.K0.D0.15.v2           (price 0.3)
  ears ears.paths.grid8.b20.f2000.e30.loop.nodt.gl0.25Croad.n2s0.1.M8.K4.D0.15.v4   (rev 4,
      2026-11-24, in rev 1's place: b charges the building share of the road's width)
  templates 'tp.D{D}.s0.1.v1'
  growth gr.gl0.25Croad.free0.03.greedy.N48.sep14.n2s0.1.B0.K4.D0.15.v2  (islands: the charge
      that scores best under RUNTIME, the growth study's frames.py score: 0.492 at D 0.15, 0.01's
      0.458, 0.003's 0.465)
  ears ears.divides.p0.1.f2000.e30.gl0.25Croad.n2s0.1.M16.K4.D0.15.v4   (rev 2: rev 1 starved the
      large faces, ears.py 8794c3d7; rev 4 in rev 2's place, 2026-11-26)
  partition cut "$R3.D{D}.s0.1.spec{n}s0.p1e0.0001v4"
  partition band (the same spec; the spectral start's 20, 40 and 64 clusters at D 0.05, 0.10,
      0.15; rev 4 in rev 2's place: rev 2's band read ties inside a label as road, partition.py)
  partition cut "$R3.D{D}.s0.1.ears.p1e0.0001v4"          (the ears start: ears' paths at each
      budget)
  (R3=pt.K5.R10.band.t0.2,0.1,0.05,0.03,0.02.b1,2,4,8,16.q1,2,3,3,3.e0.2,0.1,0.05,0.02,0.i40)
  spurs 'ps.lineup_lazy5_D.D{D}.spec{n}s0.x{x}.v4'      (the spectral cuts at D 0.05 and 0.10 plus
      the lazy ΔP greedy's roads to 0.01 and 0.02 more D; 0.15's beyond the slider)
  ears ears.paths.grid8.b20.f2000.e30.spur10-30.nodt.gl0.25Croad.n2s0.1.M8.K4.D0.15.v4   (2026-11-03:
  ears ears.paths.grid8.b20.f2000.e30.spur10-80.nodt.gl0.25Croad.n2s0.1.M8.K4.D0.15.v4    Shock Reblock
      with spurs, dead ends on open ground 10 -- 30 and 10 -- 80 m from their start: Ears.SPUR_CLS;
      rev 4 in rev 3's place, 2026-11-24)
  lineup clearance | cycle_native_betweenness_contrast | euclidean_grid
      | greedy_arterial_access_displacement | resistance_lp     (2026-11-03: Lineup.WORDS)
  lineup cycle_native | clearance_looped     (2026-11-03: the page's first two, once compute.py's
      two passes, coarse and fine; their keys, names and classes kept)
`ready` lists the finished runs not on the page, each once, with the spec naming the most budgets
(D{D} alone, or with {n}); each one `add`, its style in place.
A combination with no style here (STYLES, the families' `entry`) is refused: give it a class in
index.html and a row here.
"""
from __future__ import annotations

import json
import re
import sys
import time
from pathlib import Path
from typing import Any, NamedTuple, Protocol

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from numpy.typing import NDArray

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compute as cp  # noqa: E402
import growth as gr  # noqa: E402
import local  # noqa: E402
import metrics  # noqa: E402
import relax  # noqa: E402
import render  # noqa: E402
import road_simp as rs  # noqa: E402
import sheet  # noqa: E402
import trips  # noqa: E402
from block_site import Site  # noqa: E402  (atlas/block_site.py: compute put it on the path)

from reblock.budget import road_corridor  # noqa: E402
from reblock.destroyed import IncrementalDestroyed  # noqa: E402
from reblock.methods.betweenness.thinning import skeletonize  # noqa: E402

common, gc, gcl = cp.common, cp.gc, cp.gcl
PAGE = cp.PAGE                        # the page's block; its networks' frames in PAGE.networks
BID = PAGE.bid                        # names the page's designs' rows (Runs, Lined, Joint)
SLIDER = render.SLIDER                # D 0.01 .. 0.15
SKEL_PIX = 1.0                        # m: the skeleton's raster (road_simp.PIXEL's)
SPURS = sheet.ROOT / "research/roadless/spurs_rows" / metrics.RUNTIME     # spurs.ROWS's


# ------------------------------------------------------------------ geometry

def skeleton(ground_local: Any) -> tuple[int, float]:
    """(pieces, metres) of a paved ground's skeleton: a SKEL_PIX raster of it thinned (Zhang-Suen),
    the pixels' 8-neighbour links merged between junctions (road_simp.roads' reading)."""
    x0, y0, x1, y1 = ground_local.bounds
    lo = np.array([x0, y0]) - 2 * SKEL_PIX
    shape = (int(np.ceil((x1 - lo[0]) / SKEL_PIX)) + 3, int(np.ceil((y1 - lo[1]) / SKEL_PIX)) + 3)
    i, j = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), indexing="ij")
    shapely.prepare(ground_local)
    on = shapely.contains_xy(ground_local, lo[0] + (i.ravel() + 0.5) * SKEL_PIX,
                             lo[1] + (j.ravel() + 0.5) * SKEL_PIX).reshape(shape)
    skel = skeletonize(on)
    ii, jj = np.nonzero(skel)
    keep = set(zip(ii.tolist(), jj.tolist(), strict=True))
    segs = [((a + 0.5, b + 0.5), (a + da + 0.5, b + db + 0.5)) for a, b in keep
            for da, db in ((0, 1), (1, -1), (1, 0), (1, 1)) if (a + da, b + db) in keep]
    if not segs:
        return 0, 0.0
    xy = lo + SKEL_PIX * np.asarray(segs, dtype=np.float64).reshape(-1, 2, 2)
    lines = shapely.get_parts(shapely.line_merge(shapely.multilinestrings(shapely.linestrings(xy))))
    return len(lines), float(shapely.length(lines).sum())


def smoothed(g: Any) -> Any:
    """A union of triangles closed, opened and simplified by road_simp.SMOOTH_M (road_simp.paved_of,
    frames.py's `region`)."""
    g = shapely.buffer(shapely.buffer(g, rs.SMOOTH_M, quad_segs=1), -rs.SMOOTH_M, quad_segs=1)
    return shapely.make_valid(shapely.simplify(g, rs.SMOOTH_M))


def polygonal(g: Any) -> Any:
    """`g`'s polygons (make_valid can leave a collapsed sliver as a line, which an overlay on a
    grid refuses as mixed-dimension input)."""
    parts = shapely.get_parts(g)
    return shapely.union_all(parts[np.isin(shapely.get_type_id(parts), (3, 6))])


def area_weights(b) -> NDArray[np.float64]:  # type: ignore[no-untyped-def]
    return np.asarray(common.POPULATIONS["area"].weights(np.asarray(b.buildings.outlines)))


# ------------------------------------------------------------------ the networks

class Grown:
    """A growth (or ears) run's steps as a compute.Network (module docstring): prefixes 1 ..
    `size`, the stops those the slider's `targets` pick, and the whole run."""

    def __init__(self, b, run: Path, *, targets: tuple[float, ...]) -> None:  # type: ignore[no-untyped-def]
        t0 = time.time()
        self.b = b
        self.geo = gc.geometry(b)
        metric = gcl.complex_of(metrics.RUNTIME, factorization=cp.gap_factor.SuperLU())
        fm = metric.fixed(b, cache=gcl.CACHE, carving=gcl.Carving.none(self.geo)).fm
        step = pd.read_parquet(run / "tri_step.parquet").step.to_numpy()
        rows = pd.read_parquet(run / "steps.parquet")
        if len(step) != fm.nt:
            raise ValueError(f"{run.name}: {len(step)} triangles' steps on a mesh of {fm.nt}")
        self.size = int(rows.step.max())
        if step.max() >= self.size:
            raise ValueError(f"{run.name}: a triangle grown at step {step.max()}, the rows end "
                             f"at state {self.size}")
        self.W = area_weights(b)
        # the raw unions in step order (each the last's and its step's triangles)
        self.raw: list[Any] = [shapely.Polygon()]
        for s in range(self.size):
            t = np.flatnonzero(step == s)
            self.raw.append(shapely.union_all(
                np.concatenate([[self.raw[-1]], shapely.polygons(fm.xy[fm.tri[t]])]),
                grid_size=gc.FEATURE_M))
        self._D: dict[int, float] = {}
        D_eps = rows.set_index("step").D
        stops = {t: self._shortest(t, guess=int(D_eps.index[np.argmax(D_eps.to_numpy() >= t)])
                                   if (D_eps >= t).any() else self.size) for t in targets}
        self.stop_of = {t: s for t, s in stops.items() if self.D_region(s) >= t}
        chain = sorted(set(self.stop_of.values()) | {self.size})
        self.corridors: dict[int, Any] = {}
        last = None
        for s in chain:
            reg = shapely.set_precision(polygonal(self.region(s)), gc.FEATURE_M)
            last = reg if last is None else polygonal(shapely.make_valid(
                shapely.union(last, reg, grid_size=gc.FEATURE_M)))
            self.corridors[s] = last
        print(f"{run.name}: {self.size} steps, stops {self.stop_of} ({time.time() - t0:.0f}s)",
              flush=True)

    def region(self, s: int) -> Any:
        """Prefix s's region (local frame): its triangles' union smoothed."""
        return smoothed(self.raw[s])

    def D_region(self, s: int) -> float:
        """D (area weights) of prefix s's own region (not chained), cached."""
        if s not in self._D:
            c = common.MEASURE.c(self.b.buildings, self.geo.utm(self.region(s)))
            self._D[s] = float((np.asarray(c) * self.W).sum() / self.W.sum())
        return self._D[s]

    def _shortest(self, target: float, *, guess: int) -> int:
        """The shortest prefix whose region's D reaches `target` (D grows with the prefix), from
        the eps world's guess down or up."""
        s = guess
        if self.D_region(s) >= target:
            while s > 1 and self.D_region(s - 1) >= target:
                s -= 1
            return s
        while s < self.size and self.D_region(s) < target:
            s += 1
        return s

    def prefix_len(self, target: float) -> int:
        return self.stop_of[target] if target in self.stop_of else self.size

    def corridor(self, mm: int) -> Any:
        return self.geo.utm(self.corridors[mm])

    def cleared(self, mm: int) -> NDArray[np.bool_]:
        return np.zeros(len(self.W), dtype=bool)

    def c(self, mm: int) -> NDArray[np.float64]:
        return np.asarray(common.MEASURE.c(self.b.buildings, self.corridor(mm)), dtype=float)

    def roads(self, mm: int) -> tuple[int, float]:
        return skeleton(self.corridors[mm])


class Answer(NamedTuple):
    """An optimizer's answer at one budget: its paved ground (world frame), its roads as lines
    (None: the ground's skeleton), the buildings it clears beside them, its own L_P and D (the
    check)."""
    budget: float
    ground: Any
    lines: Any
    cleared: NDArray[np.bool_]
    L_P: float
    D: float


class One:
    """One answer as a compute.Network of one prefix."""
    size = 1

    def __init__(self, b, a: Answer) -> None:  # type: ignore[no-untyped-def]
        self.b, self.a = b, a
        self.geo = gc.geometry(b)
        inc = IncrementalDestroyed(common.MEASURE, b.buildings)      # road_simp._destroyed's
        inc.add(a.ground)
        if a.cleared.any():
            inc.add(shapely.union_all(np.asarray(b.buildings.outlines)[a.cleared]))
        self._c = np.asarray(inc.c(), dtype=float)
        W = area_weights(b)
        D = float((self._c * W).sum() / W.sum())
        if abs(D - a.D) > 1e-9:
            raise AssertionError(f"D {D} against the answer's own {a.D}")

    def prefix_len(self, target: float) -> int:
        return 1

    def corridor(self, mm: int) -> Any:
        return self.a.ground

    def cleared(self, mm: int) -> NDArray[np.bool_]:
        return self.a.cleared

    def c(self, mm: int) -> NDArray[np.float64]:
        return self._c

    def roads(self, mm: int) -> tuple[int, float]:
        if self.a.lines is None:
            return skeleton(self.geo.local(self.a.ground))
        return len(self.a.lines), float(shapely.length(self.a.lines).sum())


# ------------------------------------------------------------------ sources

class Run(NamedTuple):
    """A source's run: its name (<method>_<run> in its Site's networks) and its budget."""
    name: str
    budget: float | None          # an answer's budget; None for a grown run's slider


class Source(Protocol):
    """Where a page method's frames come from (module docstring)."""

    @property
    def points(self) -> bool: ...

    def ready(self) -> bool: ...

    def runs(self) -> list[Run]: ...

    def frames(self, key: str, b) -> None:  # type: ignore[no-untyped-def]
        """compute.frames_of for each run, into its Site's networks."""
        ...

    def rows(self, key: str) -> list[dict[str, Any] | None]:
        """The page's fifteen slider rows (render.SLIDER), C included."""
        ...


def page_row(r: dict[str, Any], f: str, C: dict[str, float],
             LT: dict[str, float]) -> dict[str, Any]:
    """A frames_of row as the page's: f, D, n, km, LP, C, LT."""
    return dict(f=f, D=round(r["D_area"], 4), n=r["n_roads"], km=round(r["road_m"] / 1000, 2),
                LP=round(r["L_P"], 3), C=round(C[f]), LT=round(LT[f], 3))


def info_of(key: str, run: str, *, data: Path) -> dict[str, Any]:
    """Run `run` of network `key`'s frames' record in `data` (a Site's networks)."""
    return json.loads((data / f"{key}_{run}.json").read_text())


def added_of(key: str, *, data: Path) -> dict[str, float]:
    """Per frame the conductance network `key` adds (sheet.added over its runs in `data`)."""
    folder, runs = sheet.runs_of(key, studies=(data,))
    return sheet.added(key, data=folder, runs=runs)


def slider_frames(key: str, b, net: cp.Network, t0: float, *,  # type: ignore[no-untyped-def]
                  full: bool, data: Path) -> None:
    """A line's frames, one run `slider` at the slider's targets (and the whole network if
    `full`), into `data` (a Site's networks)."""
    data.mkdir(parents=True, exist_ok=True)
    cp.frames_of(key, "slider", b, net, t0, frames=cp.Pass(targets=SLIDER, full=full),
                 data=data, meshes=data / ".meshes")


def slider_rows(key: str, *, data: Path) -> list[dict[str, Any] | None]:
    """A line's fifteen page rows from its run `slider` in `data`: per slider target its frame,
    else the whole network's (`full`)."""
    info = info_of(key, "slider", data=data)
    names = render.frame_names(info)
    C = added_of(key, data=data)
    LT = trips.lt_of(key, data=data)
    by_target = {round(t, 2): r for r in info["frames"] for t in r["targets"] if t is not None}
    [whole] = [r for r in info["frames"] if None in r["targets"]] or [None]
    out: list[dict[str, Any] | None] = []
    for t in SLIDER:
        if t in by_target:
            out.append(page_row(by_target[t], names[by_target[t]["m"]], C, LT))
        elif whole is not None:
            out.append(dict(page_row(whole, names[whole["m"]], C, LT), full=True))
        else:
            raise AssertionError(f"{key}: no frame at {t} and no whole run")
    return out


class GrownSource:
    """A growth or ears run's steps (Grown) on a Site's block, one run `slider`, its frames in the
    Site's networks."""
    points = False

    def __init__(self, plan: str, *, budget: float, site: Site) -> None:
        self.dir = gr.OUT / site.bid / plan
        self.data = site.networks
        self.budget = budget

    def ready(self) -> bool:
        f = self.dir / "steps.parquet"
        return f.exists() and float(pd.read_parquet(f).D.iloc[-1]) >= self.budget

    def runs(self) -> list[Run]:
        return [Run(name="slider", budget=None)]

    def frames(self, key: str, b) -> None:  # type: ignore[no-untyped-def]
        t0 = time.time()
        net = Grown(b, self.dir, targets=SLIDER)
        slider_frames(key, b, net, t0, full=max(SLIDER) not in net.stop_of, data=self.data)

    def rows(self, key: str) -> list[dict[str, Any] | None]:
        return slider_rows(key, data=self.data)


class LineupSource:
    """A lineup method's network on a Site's block (compute.lineup_roads: the lineup's stored
    network in its canonical order, each prefix its first roads), one run `slider`, its frames in
    the Site's networks."""
    points = False

    def __init__(self, method: str, *, site: Site) -> None:
        self.method = method
        self.networks = cp.LINEUP_NETWORKS / site.bid
        self.data = site.networks

    def ready(self) -> bool:
        return (self.networks / f"{self.method}.ordered.parquet").exists()

    def runs(self) -> list[Run]:
        return [Run(name="slider", budget=None)]

    def frames(self, key: str, b) -> None:  # type: ignore[no-untyped-def]
        t0 = time.time()
        net = cp.lineup_roads(b, self.method, networks=self.networks)
        D_full = float((net.c(net.size) * net.W).sum() / net.W.sum())
        slider_frames(key, b, net, t0, full=D_full < max(SLIDER), data=self.data)

    def rows(self, key: str) -> list[dict[str, Any] | None]:
        return slider_rows(key, data=self.data)


class Design(Protocol):
    """An optimizer's answers per budget (AnswerSource's)."""

    def budgets(self) -> list[float]: ...

    def ready(self, budget: float) -> bool: ...

    def answer(self, b, budget: float) -> Answer: ...  # type: ignore[no-untyped-def]

    def meshes(self) -> Path: ...


FIELD = re.compile(r"\{([A-Za-z]+)\}")       # a spec's field: {D}, {n}, ...


class Runs:
    """A spec's runs (module docstring), resolved once: the folders of `rows` that hold 5810's rows
    and whose names the spec's template matches, each field a number ({D} the run's budget, any
    other bound per budget by the one run there: a start's size, which changes with D), at most
    one run a budget. `key` is the template without its `D{D}.`, each other field its values in
    budget order joined by commas (spec{n}s0 -> spec20,40,64s0)."""

    def __init__(self, *, rows: Path, template: str) -> None:
        names = FIELD.findall(template)
        if "D" not in names or len(set(names)) != len(names):
            raise SystemExit(f"{template}: a spec holds D{{D}}, each field once")
        parts = FIELD.split(template)              # literal, field, literal, ...
        pat = re.compile("".join(re.escape(t) if i % 2 == 0 else rf"(?P<{t}>[0-9.]+)"
                                 for i, t in enumerate(parts)))
        found: dict[float, re.Match[str]] = {}
        for d in sorted(rows.iterdir()):
            if (m := pat.fullmatch(d.name)) and (d / f"{BID}.parquet").exists():
                D = float(m["D"])
                if D in found:
                    raise SystemExit(f"{template}: two runs at D {D:g}, {found[D].string} and "
                                     f"{d.name}")
                found[D] = m
        if not found:
            raise SystemExit(f"{template}: no run in {rows}")
        ms = [found[D] for D in sorted(found)]
        self.dirs: dict[float, Path] = {D: rows / found[D].string for D in sorted(found)}
        self.key = "".join(t if i % 2 == 0 else ",".join(m[t] for m in ms)
                           for i, t in enumerate(FIELD.split(template.replace("D{D}.", ""))))


def plan_names(runs: Runs) -> list[str]:
    """The runs' plans: their folders' names without the code's `.p<pixel>e<eps>v<rev>`."""
    return [re.sub(r"\.p[0-9.e-]+v[0-9]+$", "", d.name) for d in runs.dirs.values()]


def last_row(path: Path) -> pd.Series:
    return pd.read_parquet(path).iloc[-1]


class Joint:
    """The joint SIMP's answer `kind` (paved: its paved ground; roads: its linked roads, 7 m)
    beside its clearing (road_simp.answer's)."""

    def __init__(self, *, kind: str, runs: Runs) -> None:
        if kind not in ("paved", "roads"):
            raise SystemExit(f"{kind}: a joint answer is paved or roads")
        self.kind, self.runs = kind, runs

    def budgets(self) -> list[float]:
        return list(self.runs.dirs)

    def dir(self, budget: float) -> Path:
        return self.runs.dirs[budget]

    def ready(self, budget: float) -> bool:
        f = self.dir(budget) / f"{BID}.parquet"
        return f.exists() and np.isfinite(last_row(f)[f"{self.kind}_L_P"])

    def answer(self, b, budget: float) -> Answer:  # type: ignore[no-untyped-def]
        d = self.dir(budget)
        spec = re.sub(r"\.p[0-9.e-]+v[0-9]+$", "", d.name)
        beta = rs.Plan.of(spec).stages[-1][1]
        y = pd.read_parquet(d / f"{BID}_y.parquet")["y"].to_numpy()
        cleared = relax.project(y, beta) >= rs.HALF          # Roads.answer_clearing's, joint
        last = last_row(d / f"{BID}.parquet")
        if self.kind == "paved":
            ground, lines = gpd.read_parquet(d / f"{BID}_ground.parquet").geometry.iloc[0], None
        else:
            net = gpd.read_parquet(d / f"{BID}_roads.parquet")
            ground, lines = road_corridor(net), net.geometry.to_numpy()
        return Answer(budget=budget, ground=ground, lines=lines, cleared=cleared,
                      L_P=float(last[f"{self.kind}_L_P"]), D=float(last[f"{self.kind}_D_exact"]))

    def meshes(self) -> Path:
        return rs.MESHES


class Lined:
    """A partition or template answer: <block>[_<answer>]_ground.parquet and _lines.parquet, its
    score in the row's `<answer>_` columns; no clearing."""

    def __init__(self, *, runs: Runs, answer: str) -> None:
        self.runs, self.ans = runs, answer

    def budgets(self) -> list[float]:
        return list(self.runs.dirs)

    def dir(self, budget: float) -> Path:
        return self.runs.dirs[budget]

    def stem(self) -> str:
        return BID if self.ans == "best" else f"{BID}_{self.ans}"

    def ready(self, budget: float) -> bool:
        f = self.dir(budget) / f"{BID}.parquet"
        return f.exists() and np.isfinite(last_row(f)[f"{self.ans}_L_P"])

    def answer(self, b, budget: float) -> Answer:  # type: ignore[no-untyped-def]
        d = self.dir(budget)
        last = last_row(d / f"{BID}.parquet")
        ground = gpd.read_parquet(d / f"{self.stem()}_ground.parquet").geometry.iloc[0]
        lines = gpd.read_parquet(d / f"{self.stem()}_lines.parquet").geometry.to_numpy()
        return Answer(budget=budget, ground=ground, lines=lines,
                      cleared=np.zeros(len(b.buildings.outlines), dtype=bool),
                      L_P=float(last[f"{self.ans}_L_P"]), D=float(last[f"{self.ans}_D_exact"]))

    def meshes(self) -> Path:
        return rs.MESHES


def run_name(budget: float) -> str:
    return f"at{render.tag(budget)}"


class AnswerSource:
    """A Design's answers, a run each (`at<DDD>`), drawn as points."""
    points = True

    def __init__(self, design: Design, *, site: Site) -> None:
        self.design = design
        self.data = site.networks

    def ready(self) -> bool:
        bs = self.design.budgets()
        return bool(bs) and all(self.design.ready(x) for x in bs)

    def runs(self) -> list[Run]:
        return [Run(name=run_name(x), budget=x) for x in self.design.budgets()]

    def frames(self, key: str, b) -> None:  # type: ignore[no-untyped-def]
        for run in self.runs():
            assert run.budget is not None
            t0 = time.time()
            a = self.design.answer(b, run.budget)
            cp.frames_of(key, run.name, b, One(b, a), t0, frames=cp.Pass(targets=(), full=True),
                         data=self.data, meshes=self.design.meshes())
            [r] = info_of(key, run.name, data=self.data)["frames"]
            if abs(r["L_P"] - a.L_P) > 1e-6:
                raise AssertionError(f"{key} {run.name}: L_P {r['L_P']} against the answer's "
                                     f"own {a.L_P}")
            print(f"{key} {run.name}: L_P {r['L_P']:.6f} (its own {a.L_P:.6f})", flush=True)

    def rows(self, key: str) -> list[dict[str, Any] | None]:
        C = added_of(key, data=self.data)
        LT = trips.lt_of(key, data=self.data)
        got: dict[int, dict[str, Any]] = {}
        for run in self.runs():
            assert run.budget is not None
            info = info_of(key, run.name, data=self.data)
            [r] = info["frames"]
            got[round(run.budget * 100)] = dict(
                page_row(r, render.frame_names(info)[r["m"]], C, LT), b=run.budget)
        out: list[dict[str, Any] | None] = []
        for k in range(1, len(SLIDER) + 1):
            below = [j for j in got if j <= k]
            if not below:
                out.append(None)
            elif max(below) == k:
                out.append(got[k])
            else:
                out.append(dict(got[max(below)], held=True))
        return out


# ------------------------------------------------------------------ families

class Entry(NamedTuple):
    """A method on the page: its DATA key (and plates' stem), dropdown name, how it works (one
    sentence, NETS), chart class (CLASS: unique, a line's CSS class),
    dot class (DOT, a line's), key label (KEY)."""
    key: str
    name: str
    how: str
    cls: str
    dot: str
    label: str


class Family(Protocol):
    def entry(self) -> Entry: ...

    def source(self) -> Source: ...


def price_words(price: float) -> str:
    return f"each 100,000 m² of conductance added priced at {price:g} of the baseline's P"


# (contrast grounded, free, greedy, price) -> (chart class, dot class): index.html's .gk ... .gli
STYLES = {(False, False, True, 0.1): ("gk", "grd"), (False, False, False, 0.1): ("gke", "grd"),
          (False, False, True, 0.3): ("gk3", "grd"), (True, False, True, 0.1): ("gl", "lkd"),
          (True, False, False, 0.1): ("gle", "lkd"), (True, True, True, 0.1): ("gli", "lkd")}


class Growth:
    """A growth.py run."""

    def __init__(self, plan: str) -> None:
        self.plan = plan
        self.p = gr.Plan.of(re.sub(r"\.v[0-9]+$", "", plan))
        if self.p.name != plan:
            raise SystemExit(f"{plan}: growth.Plan names it {self.p.name}")

    def entry(self) -> Entry:
        p = self.p
        grounded = p.contrast.grounded
        free = isinstance(p.connectivity, gr.Free)
        greedy = isinstance(p.pick, gr.Greedy)
        style = STYLES.get((grounded, free, greedy, p.cost.price))
        if style is None:
            raise SystemExit(f"{self.plan}: no page style (networks.STYLES)")
        world = "grounded" if grounded else "10×"
        pick = "greedy" if greedy else f"η {p.pick.eta:g}"          # type: ignore[attr-defined]
        name = f"growth, {world}, {pick}" + (", islands" if free else "") + (
            f", price {p.cost.price:g}" if p.cost.price != 0.1 else "")
        how = (f"Grows road from the street as a front on the fine mesh, {p.batch} road-width "
               f"patches a step at least {p.sep:g} m apart, "
               + ("the best first" if greedy else
                  f"each drawn with probability as its score to the power η {p.pick.eta:g}")  # type: ignore[attr-defined]
               + ", scored by the drop in P one solve predicts per cost (displacement, and "
               f"{price_words(p.cost.price)})"
               + (f", plus straight bridges up to {p.bridges.reach:g} m between roads where "  # type: ignore[attr-defined]
                  "their exact gain beats the last step's" if isinstance(p.bridges, gr.Straight)
                  else "")
               + (f", and patches may start apart from the street at a charge of "
                  f"{p.connectivity.island:g} of P each" if free else "")  # type: ignore[attr-defined]
               + ("; grown as a leak to ground, so its fingers run long, and carved here as an "
                  "ordinary road at ten times open ground's conductance." if grounded else
                  "; the grown ground is a road at ten times open ground's conductance."))
        return Entry(key=self.plan, name=name, how=how, cls=style[0], dot=style[1], label=name)

    def source(self) -> Source:
        return GrownSource(self.plan, budget=self.p.D, site=PAGE)


class Ears:
    """An ears.py run (growth.py's rows): its chart class and words by its candidates and, for
    paths, where they may end (ears.Ends) and what is credited beside P (ears.Attract: Detour's
    detour saving, Trips' trip cost saved), each attraction a class of its own (ATTRACT_CLS)."""
    SPUR_CLS = {(10.0, 30.0): "es30", (10.0, 80.0): "es80",     # a spur's (min_m, max_m) -> class
                (30.0, 80.0): "es3080", (50.0, 80.0): "es5080"}
    # (the ends' class, the attraction's token) -> class: index.html's .edt, .etb, .etr, .etb30,
    # .etb50 (Trips mu 1 with spurs at least 30 and 50 m: the stub fans' test)
    ATTRACT_CLS = {("es80", "dt0.1"): "edt",
                   ("es80", "tr1x32r40.tc.w10.s160.m50.b3.p1"): "etb",
                   ("es80", "tr10x32r40.tc.w10.s160.m50.b3.p1"): "etr",
                   ("es3080", "tr1x32r40.tc.w10.s160.m50.b3.p1"): "etb30",
                   ("es5080", "tr1x32r40.tc.w10.s160.m50.b3.p1"): "etb50"}

    def __init__(self, plan: str) -> None:
        import ears  # noqa: PLC0415  (its own study, still changing: imported only for its runs)
        self.plan = plan
        self.p = ears.Plan.of(re.sub(r"\.v[0-9]+$", "", plan))
        if self.p.name != plan:
            raise SystemExit(f"{plan}: ears.Plan names it {self.p.name}")
        paths = "the cheapest paths from one face's edge back to it"
        loops = "refusing one that does not split its face, so every road lies on a loop"
        self.credit = ""
        match self.p.candidates:
            case ears.Divides():
                self.cls, self.name = "eard", "ears, divides"
                self.among = "the divides of the escape potential across a face"
                self.ends = loops
            case ears.Paths(ends=ears.Loop()):
                self.cls, self.name, self.among, self.ends = "ear", "ears, paths", paths, loops
            case ears.Paths(ends=ears.Spur(min_m=lo, max_m=hi)):
                cls = self.SPUR_CLS.get((lo, hi))
                if cls is None:
                    raise SystemExit(f"{plan}: no page style for spurs {lo:g} -- {hi:g} m "
                                     "(Ears.SPUR_CLS)")
                self.cls, self.name = cls, f"ears, paths, spurs {lo:g}–{hi:g} m"
                self.among = (f"{paths} or to the face's open ground {lo:g} to {hi:g} m from its "
                              "start")
                self.ends = ("refusing a loop that does not split its face; a path ending on open "
                             "ground is a dead-end road, a spur, built whether or not it splits "
                             "its face (its corridor joins the network at its start only, but can "
                             "still close a face where it ends near another road)")
            case c:
                raise SystemExit(f"{plan}: no page style for ears' {c.name} (Ears)")
        match self.p.candidates:
            case ears.Paths(attract=ears.NoDetour()) | ears.Divides():
                return
            case ears.Paths(attract=a):
                cls = self.ATTRACT_CLS.get((self.cls, a.name))
                if cls is None:
                    raise SystemExit(f"{plan}: no page style for {a.name} with {self.cls} "
                                     "(Ears.ATTRACT_CLS)")
                self.cls = cls
        match a:
            case ears.Detour(lam=lam):
                self.name += f", detour credit λ {lam:g}"
                self.credit = (f", plus {lam:g} of the baseline's P per mean street-only trip "
                               "length of detour the road saves along the network")
            case ears.Trips(mu=mu):
                self.name += f", trip credit μ {mu:g}"
                self.credit = (f", plus {mu:g} times the baseline's P per unit of the share of "
                               "shortest-path trip cost it saves (L_T, each candidate solved "
                               "exactly)")
            case _:
                raise SystemExit(f"{plan}: no page words for {a.name} (Ears)")

    def entry(self) -> Entry:
        how = (f"Reblocks by ears: each step builds, among {self.among}, the road that lowers P"
               f"{self.credit + ',' if self.credit else ''} most per cost (displacement, and "
               f"{price_words(self.p.cost.price)}), "
               f"{self.ends}; grown grounded, carved here as an ordinary road at ten times.")
        return Entry(key=self.plan, name=self.name, how=how, cls=self.cls, dot="lkd",
                     label=self.name)

    def source(self) -> Source:
        return GrownSource(self.plan, budget=self.p.D, site=PAGE)


class JointFamily:
    """The joint SIMP's paved or roads answer beside its clearing."""

    def __init__(self, kind: str, plan: str) -> None:
        runs = Runs(rows=rs.OUT / metrics.RUNTIME, template=plan)
        self.design = Joint(kind=kind, runs=runs)
        self.kind = kind
        [price] = {rs.Plan.of(p).price for p in plan_names(runs)}
        if not isinstance(price, rs.SheetPrice):
            raise SystemExit(f"{plan}: the joint SIMP priced by the sheet (`.s<price>`)")
        self.price = price

    def entry(self) -> Entry:
        key = self.design.runs.key + f".{self.kind}"
        what = "paved" if self.kind == "paved" else "roads"
        name = f"joint SIMP, {what} + clearing, price {self.price.price:g}"
        how = ("Road SIMP with each building's clearing a second design variable, paving and "
               f"clearing priced together by the conductance they add "
               f"({price_words(self.price.price)}) under one displacement budget, "
               "solved at each budget shown: "
               + ("its paved ground (road density ½ or more) as a road at ten times"
                  if self.kind == "paved" else
                  "its paved ground's skeleton as 7 m roads linked to the street")
               + ", beside the buildings it clears (orange).")
        return Entry(key=key, name=name, how=how, cls="jp" if self.kind == "paved" else "jr",
                     dot="", label=name)

    def source(self) -> Source:
        return AnswerSource(self.design, site=PAGE)


class PartitionFamily:
    """A partition SIMP answer (band or cut) from a spectral or an ears start, the start named per
    budget where its size changes with D (Runs)."""
    # (start, answer) -> (chart class, label)
    STYLE = {("spectral", "cut"): ("ptc", "partition SIMP, cut"),
             ("spectral", "band"): ("ptb", "partition SIMP, band, dead ends"),
             ("ears", "cut"): ("pte", "partition SIMP from ears, cut")}

    def __init__(self, answer: str, plan: str) -> None:
        import partition  # noqa: PLC0415  (its own study, still changing)
        runs = Runs(rows=partition.OUT / metrics.RUNTIME, template=plan)
        self.design = Lined(runs=runs, answer=answer)
        self.answer = answer
        plans = [partition.Plan.of(p) for p in plan_names(runs)]
        [self.price] = {p.price.price for p in plans}
        starts = [p.start for p in plans]
        if all(isinstance(t, partition.Spectral) for t in starts):
            at = [f"{t.n} at {D:.0%}" for t, D in zip(starts, runs.dirs, strict=True)
                  if isinstance(t, partition.Spectral)]
            kind = "spectral"
            self.start = ("the spectral normalized cut of the buildings into clusters ("
                          + (", ".join(at[:-1]) + " and " + at[-1] if len(at) > 1 else at[0])
                          + ")")
        elif all(isinstance(t, partition.Ears) for t in starts):
            kind = "ears"
            self.start = ("the faces of ears' cheapest paths at the same budget (the network "
                          "\"ears, paths\" shows)")
        else:
            raise SystemExit(f"{plan}: no page words for its start (PartitionFamily: spectral, "
                             "ears)")
        if (kind, answer) not in self.STYLE:
            raise SystemExit(f"{plan}: no page style for its {kind} start's {answer} "
                             "(PartitionFamily.STYLE)")
        self.cls, self.label = self.STYLE[(kind, answer)]

    def entry(self) -> Entry:
        key = self.design.runs.key + f".{self.answer}"
        how = ("Partitions the block into labelled sub-blocks and lays the roads where the labels "
               f"change, so every road is on a loop: started from {self.start}, each sub-block a "
               "label (five, no two neighbours alike), the labels moved down the gradient of P "
               f"under the budget ({price_words(self.price)}), solved at each budget shown; "
               + ("the label boundaries as 7 m roads." if self.answer == "cut" else
                  "a band of road width around the labels' boundaries, as a road at ten times: "
                  "the optimizer's own roads, whose thin stretches break, leaving dead ends."))
        return Entry(key=key, name=self.label, how=how, cls=self.cls, dot="", label=self.label)

    def source(self) -> Source:
        return AnswerSource(self.design, site=PAGE)


class SpursFamily:
    """A partition SIMP cut with the lazy ΔP greedy's roads added up to a little more D (the
    research/roadless/spurs.py, its rows in SPURS)."""

    def __init__(self, plan: str) -> None:
        runs = Runs(rows=SPURS, template=plan)
        self.design = Lined(runs=runs, answer="spurs")
        self.cuts = [str(last_row(d / f"{BID}.parquet")["cut"]) for d in runs.dirs.values()]

    def entry(self) -> Entry:
        key = self.design.runs.key
        name = "partition SIMP + spurs"
        how = ("The partition SIMP's cut (spectral start, every road on a loop), then ΔP greedy, "
               "solved exactly, adds roads from the lineup's networks, spurs among them, until "
               "displacement is one or two points above the cut's own: at each budget shown.")
        return Entry(key=key, name=name, how=how, cls="pts", dot="", label=name)

    def source(self) -> Source:
        return AnswerSource(self.design, site=PAGE)


class TemplatesFamily:
    """The grid templates' best layout."""

    def __init__(self, plan: str) -> None:
        import templates  # noqa: PLC0415  (its own study, still changing)
        self.design = Lined(runs=Runs(rows=templates.OUT / metrics.RUNTIME, template=plan),
                            answer="best")

    def entry(self) -> Entry:
        key = self.design.runs.key
        name = "grid templates"
        how = ("The baseline for reblocking top-down: parallel or crossing lines at a spacing, "
               "angle and offset, each snapped to the cheapest path through the gaps and built as "
               "a 7 m road, the best layout within the budget, at each budget shown.")
        return Entry(key=key, name=name, how=how, cls="tp", dot="", label=name)

    def source(self) -> Source:
        return AnswerSource(self.design, site=PAGE)


class Lineup:
    """A lineup method's network (LineupSource), named as the lineup names it; its class, dot and
    words here (WORDS: the shipped methods' pages, docs/methodology/methods/<method>.md)."""
    WORDS = {
        "cycle_native": ("cn", "cnd", "Builds loops. Each step lays a path from the street to a "
                         "chosen home and a second path back that shares no edge with the first, "
                         "and keeps the loop with the most permeability per displacement. No dead "
                         "ends."),
        "clearance_looped": ("cl", "cld", "Builds a tree, then closes it. Each road runs from the "
                             "home farthest from any road to the network, along the gaps between "
                             "buildings; a second pass adds short connectors that turn dead ends "
                             "into loops."),
        "clearance": ("clr", "cld", "Builds a tree. Each road is the least-cost path from the home "
                      "deepest in the block to the network, on a grid whose costs rise near "
                      "buildings, until every home is within reach; its dead ends stay "
                      "(clearance_looped is this tree with connectors closing them)."),
        "cycle_native_betweenness_contrast": (
            "cnbc", "cnd", "The site's Loop Network (desire-routed): cycle_native with its "
            "candidate loops bent toward the desire lines, where the homes' walking routes to the "
            "street and to each other crowd beyond what the block without its buildings would "
            "send there, each loop still chosen by permeability per displacement. No dead ends."),
        "euclidean_grid": ("eg", "egd", "Lays a fixed grid: evenly spaced orthogonal roads, "
                           "phased so a line runs through the densest homes, with a finer infill "
                           "where they crowd, each line trimmed to where homes are near it."),
        "greedy_arterial_access_displacement": (
            "gaa", "gad", "Drives straight arterials across the block, each step the chord that "
            "most lowers the sum of squared access depths (the plots a home crosses to reach a "
            "street) per home displaced, so the roads go to the worst served first."),
        "resistance_lp": ("rlp", "rld", "Chooses the whole road set at once by a linear "
                          "program over candidate paths back to the street, the permeability "
                          "gain against a displacement budget, a building between two roads "
                          "paying once; re-linearized over eight instalments."),
    }

    def __init__(self, method: str) -> None:
        if method not in self.WORDS:
            raise SystemExit(f"{method}: no page style for this lineup method (Lineup.WORDS)")
        self.method = method

    def entry(self) -> Entry:
        cls, dot, how = self.WORDS[self.method]
        return Entry(key=self.method, name=self.method, how=how, cls=cls, dot=dot,
                     label=self.method)

    def source(self) -> Source:
        return LineupSource(self.method, site=PAGE)


def family_of(argv: list[str]) -> Family:
    """The command line's family and spec (module docstring)."""
    match argv:
        case ["growth", plan]:
            return Growth(plan)
        case ["ears", plan]:
            return Ears(plan)
        case ["lineup", method]:
            return Lineup(method)
        case ["joint", kind, plan]:
            return JointFamily(kind, plan)
        case ["partition", answer, plan]:
            return PartitionFamily(answer, plan)
        case ["templates", plan]:
            return TemplatesFamily(plan)
        case ["spurs", plan]:
            return SpursFamily(plan)
    raise SystemExit(__doc__)


# ------------------------------------------------------------------ the steps

def frames(fam: Family) -> None:
    src = fam.source()
    if not src.ready():
        raise SystemExit(f"{fam.entry().key}: its rows are not finished")
    PAGE.networks.mkdir(parents=True, exist_ok=True)
    [b] = common.build_blocks([BID])
    src.frames(fam.entry().key, b)


def trip_costs(fam: Family) -> None:
    """Its frames' trip costs (trips.frames)."""
    trips.frames([fam.entry().key])


def plates(fam: Family) -> None:
    key = fam.entry().key
    for run in fam.source().runs():
        render.plates_method(key, run.name, data=PAGE.networks, plates=render.PLATES)
        render.plates_times(key, run.name, data=PAGE.networks, plates=render.PLATES)


def page(fam: Family) -> None:
    """The method's rows and entries into index.html (replacing its own, else after the rest)."""
    e = fam.entry()
    src = fam.source()
    path = HERE / "index.html"
    html = path.read_text()
    tables = {v: local.js(html, v) for v in ("DATA", "NETS", "CLASS", "DOT", "KEY", "POINTS")}
    taken = {c: k for k, c in tables["CLASS"].items() if k != e.key}
    if e.cls in taken:
        raise SystemExit(f"{e.key}: class {e.cls} is {taken[e.cls]}'s")
    tables["DATA"][e.key] = src.rows(e.key)
    tables["NETS"][e.key] = [e.name, e.how]
    tables["CLASS"][e.key] = e.cls
    if src.points:
        tables["DOT"].pop(e.key, None)
        tables["POINTS"][e.key] = 1
    else:
        tables["DOT"][e.key] = e.dot
        tables["POINTS"].pop(e.key, None)
    tables["KEY"] = keyed(tables["KEY"], [e.label, e.cls] + (["point"] if src.points else []))
    for v, value in tables.items():
        html = local.with_js(html, v, value, lines=v != "DATA")
    path.write_text(html)
    print(f"{e.key}: rows and entries into the page", flush=True)


def keyed(key: list[list[str]], item: list[str]) -> list[list[str]]:
    """The page's KEY with `item` in its class's place (its own entry replaced), else last."""
    at = [i for i, k in enumerate(key) if k[1] == item[1]]
    out = [k for k in key if k[1] != item[1]]
    out.insert(at[0] if at else len(out), item)
    return out


def drop(key: str) -> None:
    """A method off the page (a run superseded: the no-legacy rule): its rows and entries out of
    every table of index.html (its KEY item by its class), its frames' files (PAGE.networks) and
    its plates deleted. Then `add` its successor."""
    path = HERE / "index.html"
    html = path.read_text()
    tables = {v: local.js(html, v) for v in ("DATA", "NETS", "CLASS", "DOT", "KEY", "POINTS")}
    if key not in tables["DATA"]:
        raise SystemExit(f"{key}: not on the page")
    cls = tables["CLASS"][key]
    for v in ("DATA", "NETS", "CLASS", "DOT", "POINTS"):
        tables[v].pop(key, None)
    tables["KEY"] = [k for k in tables["KEY"] if k[1] != cls]
    for v, value in tables.items():
        html = local.with_js(html, v, value, lines=v != "DATA")
    path.write_text(html)
    # its own files by their whole names: a key may begin another's (clearance, clearance_looped)
    ours = re.compile(rf"{re.escape(key)}_(?:(?:{sheet.STUDY_RUN})(?:_times|_sheet|_trips)?"
                      rf"\.(?:json|npz)|[0-9]{{3}}_[a-z_]+\.{render.EXT})")
    files = sorted(f for d in (PAGE.networks, render.PLATES) for f in d.iterdir()
                   if ours.fullmatch(f.name))
    for f in files:
        f.unlink()
    print(f"{key}: off the page (class {cls}), {len(files)} files deleted", flush=True)


def specs_of(d: Path) -> dict[str, Runs]:
    """The specs (with their runs) that name run folder `d`: its D as {D}, alone or with one other
    number as {n} (a start's size that changes with D), each that resolves to one run a budget."""
    spec = re.sub(r"\.D[0-9.]+\.", ".D{D}.", d.name, count=1)
    out: dict[str, Runs] = {}
    for t in [spec] + [spec[:m.start()] + "{n}" + spec[m.end():]
                       for m in re.finditer(r"[0-9]+(?:\.[0-9]+)?", spec)]:
        try:
            runs = Runs(rows=d.parent, template=t)
        except SystemExit:                  # two runs at one budget: not a spec
            continue
        if d in runs.dirs.values():
            out[t] = runs
    return out


def ready() -> None:
    """The finished runs of the families' folders not yet on the page, each with its command."""
    import ears  # noqa: PLC0415
    import partition  # noqa: PLC0415
    import templates  # noqa: PLC0415
    html = (HERE / "index.html").read_text()
    on = set(local.js(html, "DATA"))
    for run in sorted((gr.OUT / BID).iterdir()):
        is_ears = run.name.startswith("ears.")
        if (run.name.startswith("check.") or not (run / "steps.parquet").exists()
                or not run.name.endswith(f".v{ears.REV if is_ears else gr.REV}")):
            continue                        # a check, or a run of an older revision
        try:                                # an open set of folders: validated here, once
            fam: Family = Ears(run.name) if is_ears else Growth(run.name)
        except (ValueError, SystemExit) as e:
            print(f"not a current plan: {run.name} ({e})")
            continue
        rows = pd.read_parquet(run / "steps.parquet")
        hit = rows[rows.D >= 0.15]
        lp = f"L_P {float(hit.L_P.iloc[0]):.4f} at D 0.15 (eps world)" if len(hit) else ""
        if fam.source().ready() and run.name not in on:
            kind = "ears" if is_ears else "growth"
            print(f"finished: add {kind} {run.name}   {lp}")
    for kind, rows_dir in (("partition", partition.OUT), ("templates", templates.OUT),
                           ("joint", rs.OUT)):
        told: set[str] = set()
        for d in sorted((rows_dir / metrics.RUNTIME).glob("*")):
            if (d / f"{BID}.parquet").exists() and (kind != "joint" or ".cjoint." in d.name):
                specs = specs_of(d)
                if not any(k.startswith(r.key) for r in specs.values() for k in on):
                    spec = max(specs, key=lambda t: len(specs[t].dirs))    # D{D}'s on a tie
                    if spec not in told:
                        told.add(spec)
                        print(f"finished ({kind}): {d.name} -> add {kind} ... '{spec}'")


def main(argv: list[str]) -> None:
    match argv:
        case ["ready"]:
            ready()
        case ["drop", key]:
            drop(key)
        case ["frames", *rest]:
            frames(family_of(rest))
        case ["trips", *rest]:
            trip_costs(family_of(rest))
        case ["plates", *rest]:
            plates(family_of(rest))
        case ["page", *rest]:
            page(family_of(rest))
        case ["add", *rest]:
            fam = family_of(rest)
            frames(fam)
            trip_costs(fam)
            plates(fam)
            page(fam)
        case _:
            raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])

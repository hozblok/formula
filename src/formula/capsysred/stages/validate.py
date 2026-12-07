"""trace_validate: cross-validation of the ray-hit methods on rays of the capillary lattice.

The rays are the first ones of each mode that trace_v3 records. Every method traces
each ray from the source to the screen: the Python and C++ closed forms by their
tracers, a RaySurface backend by its own roots and normals on the wall
equations. Each trace is compared against the reference one: fate, reflection
count, first reflection, optical path, end point.
"""

import copy
import math
import time

from ..._formula import UnresolvedRootError
from ...intersect import RaySurface
from ..native import compile_optic, trace_ray_native
from ..shared.nums import lift, vadd, vscale
from ..shared.progress import Progress
from ..rays import archive_text
from ..trace import TraceResult, trace_ray
from ..trace_v3 import _scene_parts, lattice_mode
from ..shared.types import _EPS_T, _ONWALL_TOL, _TCAP_TOL, HitMethod
from ..shared.units import m_to_um

METHOD_LABELS = {
    HitMethod.PYTHON_CLOSED_FORM: "Python closed form",
    HitMethod.CPP_CLOSED_FORM: "C++ closed form",
    HitMethod.STURM: "Sturm isolation",
    HitMethod.SUBDIVISION: "implicit subdivision",
    HitMethod.CHEBYSHEV: "Chebyshev interpolant (experimental)",
    HitMethod.SAMPLING: "grid sampling (experimental)",
}

# relative discrepancies of a trace against the reference one
QUANTITIES = {"first": "first reflection |Δt|/t", "opl": "path |ΔOPL|/OPL",
              "point": "end point |ΔP|/OPL"}


def digits(rel: float) -> float:
    """Agreeing decimal digits of a relative discrepancy."""
    return -math.log10(rel) if rel else math.inf


def full_expr_um(wall):
    """Whole-surface F=0 in µm; a polygon is the product of its face planes."""
    if wall.kind != "polygon":
        return wall.expr_um
    um = lift(m_to_um(1), wall.center[0].precision)
    return "*".join(
        f"((x-({wall.center[0] * um}))*({mx})"
        f"+(y-({wall.center[1] * um}))*({my})-({a * um}))"
        for (mx, my), a in zip(wall.faces, wall.apothems))


def _engine_t(rs, scale, O, d, t_exit, method):
    """First-hit t via a prebuilt RaySurface (ImplicitWall.hit's root path)."""
    eps_um = m_to_um(_EPS_T)
    ts = rs.intersect(tuple(c * scale for c in O), d,
                      t_max=m_to_um(t_exit) * (1.0 + _TCAP_TOL),
                      t_min=eps_um, method=method)
    ts = [t for t in ts if float(t) > _ONWALL_TOL * eps_um]
    if not ts:
        return None
    t = ts[0] / scale
    return None if t_exit <= t else t


class _EngineWall:
    """A bundle wall whose hit and normal come from one RaySurface backend."""

    def __init__(self, wall, rs, scale, method):
        self.inside = wall.inside
        self._rs, self._scale, self._method = rs, scale, method

    def hit(self, O, d, t_exit):
        t = _engine_t(self._rs, self._scale, O, d, t_exit, self._method)
        if t is None:
            return None
        origin_um = tuple(c * self._scale for c in O)
        return (t, vadd(O, vscale(d, t)),
                self._rs.function(origin_um, d).normal_at(t * self._scale))


def _tracers(methods, bundle, native, engines, scale):
    """method -> trace(origin, direction, screen_z, max_bounces)."""
    out = {}
    for m in methods:
        if m is HitMethod.CPP_CLOSED_FORM:
            out[m] = lambda O, d, z, n: trace_ray_native(native, O, d, z, n)
            continue
        optic = bundle
        if m is not HitMethod.PYTHON_CLOSED_FORM:
            optic = copy.copy(bundle)
            optic.walls = [_EngineWall(w, engines[id(w)], scale, m)
                           for w in bundle.walls]
        out[m] = lambda O, d, z, n, optic=optic: trace_ray(O, d, optic, z, n)
    return out


def _gap(a, b) -> float:
    """Euclidean distance of two mp points."""
    return math.hypot(*(float(x - y) for x, y in zip(a, b)))


def _discrepancies(tr, ref, origin):
    """QUANTITIES of a trace against the reference one; None when the fate or the
    reflection count differs. Without a reflection the first one is None."""
    if tr.fate != ref.fate or len(tr.reflections) != len(ref.reflections):
        return None
    opl = float(ref.opl)
    first = None
    if ref.reflections:
        hit = ref.reflections[0][0]
        first = _gap(tr.reflections[0][0], hit) / _gap(hit, origin)
    return {"first": first, "opl": abs(float(tr.opl - ref.opl)) / opl,
            "point": _gap(tr.point, ref.point) / opl}


def _validate_runnable_methods(methods: tuple[HitMethod, ...]) -> None:
    """Require a reference and at least one runnable comparison method."""
    if len(methods) < 2:
        raise ValueError("validate: no runnable comparison methods")


def run_validate_stage(sim, n_rays: int):
    """Take n_rays of the capillary lattice; trace each by every validate.methods
    entry and compare the trace against the validate.reference one."""
    cfg = sim.cfg
    p = cfg.precision
    src, screen, bundle, aim_factory = _scene_parts(sim, "capillary")
    n_modes, budget = src.budget()
    per_mode = -(-n_rays // n_modes)        # rays 0..per_mode-1 of the first modes
    if per_mode > budget:
        raise ValueError(f"validate: n_rays = {n_rays} takes {per_mode} rays of a mode, "
                         f"the capillary source records {budget}")
    native = compile_optic(bundle)
    scale = lift(m_to_um(1), p)
    engines = {id(w): w.rs if w.kind == "implicit"
               else RaySurface(full_expr_um(w), p)
               for w in bundle.walls}
    ref = cfg.validate_reference
    has_implicit = any(w.kind == "implicit" for w in bundle.walls)
    if ref is HitMethod.PYTHON_CLOSED_FORM and has_implicit:
        raise ValueError(
            "validate: on `surface:` bores the python closed form IS the "
            "engine — set validate.reference to an independent method "
            "(e.g. sturm)")
    if ref is HitMethod.CPP_CLOSED_FORM and native is None:
        raise ValueError("validate: cpp-closed-form reference has no native "
                         "twin for this wall kind")
    methods = tuple(m for m in cfg.validate_methods
                    if (m is not HitMethod.CPP_CLOSED_FORM
                        or native is not None)
                    and (m is not HitMethod.PYTHON_CLOSED_FORM
                         or not has_implicit))
    _validate_runnable_methods((ref, *methods))
    trace = _tracers((ref, *methods), bundle, native, engines, scale)
    tol = 10.0 ** -cfg.precision_target
    # fate, count: rays whose fate / reflection count differs from the reference
    per = {m: {"n": 0, "matched": 0, "fate": 0, "count": 0, "seconds": 0.0,
               "max": {q: 0.0 for q in QUANTITIES}} for m in methods}
    stats = {"rays": n_rays, "per_mode": per_mode, "skipped": 0, "hits": 0, "passes": 0,
             "reference": str(ref), "ref_seconds": 0.0}
    rows = []
    progress = Progress("trace_validate", n_rays)
    t_start = time.time()
    for i in range(n_rays):
        mode, ray = divmod(i, per_mode)
        if ray == 0:
            O, aim = lattice_mode(cfg.seed, "capillary", mode, 0, src, screen, aim_factory)
        d = aim(O)
        entry = vadd(O, vscale(d, (bundle.z0 - O[2]) / d[2]))
        wall = bundle._locate(entry, d)
        if wall is None:
            stats["skipped"] += 1   # entrance web
            rows.append({"mode": mode, "ray": ray, "fate": "skipped",
                         "reference_method": str(ref)})
            progress.step()
            continue
        t0 = time.time()
        tr_ref = trace[ref](O, d, screen.z, cfg.max_bounces)
        stats["ref_seconds"] += time.time() - t0
        stats["hits" if tr_ref.reflections else "passes"] += 1
        row = {"mode": mode, "ray": ray, "fate": tr_ref.fate, "reference_method": str(ref),
               "kind": wall.kind, "reflections": len(tr_ref.reflections),
               "opl": archive_text(tr_ref.opl),
               "point": [archive_text(c) for c in tr_ref.point]}
        for m in methods:
            st = per[m]
            t0 = time.time()
            try:
                tr = trace[m](O, d, screen.z, cfg.max_bounces)
            except UnresolvedRootError:     # the method refuses the ray: a fate of its own
                tr = TraceResult("unresolved", None, None, [], None)
            st["seconds"] += time.time() - t0
            st["n"] += 1
            rels = _discrepancies(tr, tr_ref, O)
            row[str(m)] = {"fate": tr.fate, "reflections": len(tr.reflections),
                           **(rels or {})}
            if rels is None:
                st["fate" if tr.fate != tr_ref.fate else "count"] += 1
                continue
            for q, rel in rels.items():
                st["max"][q] = max(st["max"][q], rel or 0.0)
            st["matched"] += all((rel or 0.0) <= tol for rel in rels.values())
        rows.append(row)
        progress.step()
    progress.finish(f"wall hits {stats['hits']:,}")
    return {"stats": stats, "per": per, "rows": rows,
            "native": native is not None, "seconds": time.time() - t_start}

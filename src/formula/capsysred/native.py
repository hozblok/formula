"""C++ fast path for the tracer: NativeOptic twins built from the Python
optics. Results match trace.trace_ray to working precision — same algorithms
and branches, not bit-for-bit (tests/test_native_trace.py).

Wall specs are (kind, mp_values, float_values) tuples; the layouts must match
the reader in src/cpp/bindings_trace.cpp (make_wall).
"""

from .. import _formula
from ..formula import NumberContext
from .env import Env
from .surfaces import CapillaryBundle, Mirror
from .trace import TraceResult, trace_ray
from .shared.types import _INSIDE_TOL
from .walls.wall_cylinder import CylinderWall
from .walls.wall_funnel import FunnelWall
from .walls.wall_polygon import PolygonWall
from .walls.wall_revolution import RevolutionWall
from .walls.wall_torus import TorusWall


def _wall_spec(wall):
    """Native spec from a wall's already-derived attributes; None = unsupported."""
    if type(wall) is CylinderWall:
        # Cylinder = revolution with r²(z) = a² (c1 = c2 = 0); the native
        # side skips the known-zero terms but keeps the same branches.
        zero = NumberContext(wall.center[0].precision)(0)
        return ("revolution",
                (wall.center[0], wall.center[1], wall._a2, zero, zero),
                (wall.eps, wall._cxf, wall._cyf, wall._a2f, 0.0, 0.0))
    if type(wall) is RevolutionWall:
        return ("revolution",
                (wall.center[0], wall.center[1], wall.c0, wall.c1, wall.c2),
                (wall.eps, wall._cxf, wall._cyf,
                 wall._c0f, wall._c1f, wall._c2f))
    if type(wall) is PolygonWall:
        # (cx, cy, then m_x, m_y, a_k per face) in mp and in float
        mp = [wall.center[0], wall.center[1]]
        fl = [wall._cxf, wall._cyf]
        for (mx, my), (mxf, myf), a, af in zip(wall.faces, wall._facesf, wall.apothems, wall._afs):
            mp += [mx, my, a]
            fl += [mxf, myf, af]
        return ("polygon", tuple(mp), tuple(fl))
    if type(wall) is TorusWall:
        return ("torus",
                (*wall.C, *wall.nhat, wall.R, wall.K, wall.fourR2),
                (*wall._Cf, *wall._nf, wall._Rf, wall._in2))
    if type(wall) is FunnelWall:
        return ("funnel",
                (wall.center[0], wall.center[1], wall.r0, wall.r02, wall.ag, wall.bg,
                 wall.af, wall.bf, wall.z0),
                (wall._cxf, wall._cyf, wall._r0f, wall._agf, wall._bgf,
                 wall._aff, wall._bff, wall._z0f, 1.0 + _INSIDE_TOL))
    return None


def compile_optic(optic):
    """NativeOptic twin of a Python optic; None when a wall is unsupported."""
    if type(optic) is Mirror:
        return _formula.trace_make_mirror(optic.z0, optic.z1,
                                          optic._z0f, optic._z1f)
    if type(optic) is CapillaryBundle:
        specs = [_wall_spec(wall) for wall in optic.walls]
        if any(spec is None for spec in specs):
            return None
        return _formula.trace_make_bundle(optic.z0, optic.z1,
                                          optic._z0f, optic._z1f, specs)
    return None


def trace_ray_native(native, origin, direction, screen_z, max_bounces):
    """trace_ray twin on a compiled optic (native=None traces free space)."""
    screen_z = NumberContext(origin[0].precision)(screen_z)
    fate, point, opl, refl, direction = _formula.trace_ray_native(
        native, tuple(origin), tuple(direction), screen_z, max_bounces)
    return TraceResult(fate, tuple(point), opl,
                       [(tuple(pt), s) for pt, s in refl], tuple(direction))


def make_tracer(optic):
    """trace_ray-signature callable; the C++ twin when the optic supports it.

    An optic other than the compiled one falls back to the Python reference;
    CAPSYSRED_PYTHON_TRACE=1 forces it globally.
    """
    if Env.python_trace():
        return trace_ray
    native = None
    if optic is not None:
        native = compile_optic(optic)
        if native is None:
            return trace_ray

    def tracer(origin, direction, traced_optic, screen_z, max_bounces):
        if traced_optic is not optic:
            return trace_ray(origin, direction, traced_optic, screen_z,
                             max_bounces)
        return trace_ray_native(native, origin, direction, screen_z,
                                max_bounces)
    return tracer

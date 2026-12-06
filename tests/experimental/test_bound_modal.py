"""Modal error bound against a free Gaussian beam built from beamlet segments."""

import math

import numpy as np
import pytest

from formula.capsysred.experimental.beamlets import defect as D
from formula.capsysred.stages import bound_modal as B
from formula.capsysred.stages.wave.providers.fb.basis import Disc
from formula.capsysred.stages.wave.providers.fb.channel import FBChannel

from tests.test_bound_modal import AW, K, L


def _beam(w0, x0, y0):
    seg = D.Segments(1)
    seg.qxx[0] = seg.qyy[0] = complex(0.0, 0.5 * w0 * w0 * K)
    seg.a[0] = 1.0
    seg.fres[0] = 1.0
    seg.x0[0], seg.y0[0] = x0, y0
    seg.z1[0] = 1.0
    return seg


def _frame_values(chan, seg, z, px, py, phase):
    shape = px.shape
    vals = D.beam_values(seg, np.array([0]), z, px.reshape(1, -1), py.reshape(1, -1), K, 0.0)[0]
    return vals.reshape(shape) * phase


@pytest.mark.parametrize("rbend, n_sec, L, jmax", [(None, 200, 0.05, 80.0), (None, 12, 0.05, 80.0), (2156.25, 200, 0.02, 120.0)])
def test_modal_evolution_reproduces_a_gaussian_beam(rbend, n_sec, L, jmax):
    """e := a Gaussian beam of waist 4 um centred 18 um off axis (wall value 0.1 of the peak);
    its frame values at z = 0 (disc) and on the wall (sections) feed the modal evolution,
    which must reproduce the beam's frame field at L: a straight bore to 1e-6 of the norm
    (each mode evolves exactly), 12 sections (0.6 rad per section) to 1e-3; in a bent bore
    the Galerkin coupling truncated to the Disc leaves ~1e-2 (a lab-straight beam is tilted
    in the bend frame), still far below the error without the boundary part."""
    chan0 = FBChannel(c0=np.zeros(2), t=np.array([1.0, 0.0]) if rbend else None, rbend=rbend, disc=Disc(aw=AW, jmax=jmax), k=K)
    disc = chan0.disc
    seg = _beam(4.0e-6, 18.0e-6, 0.0)
    seg.z1[0] = L
    zs = np.linspace(0.0, L, n_sec + 1)
    # entrance values of e on the polar grid -> coefficients
    px, py, ph = B.frame_disc(chan0, 0.0)
    c0 = disc.to_modes(_frame_values(chan0, seg, 0.0, px, py, ph))
    # wall trace of the method field at the sections: e = -g on the wall, so g = -e there
    g = np.zeros((len(zs), disc.nphi), complex)
    for j, z in enumerate(zs):
        rx, ry, rph = B.frame_ring(chan0, z)
        g[j] = -_frame_values(chan0, seg, z, rx, ry, rph)
    mb = B.ModalBound(chan0)
    ghat = B.ring_hat(disc, g)
    bnd = mb.boundary_part(zs, ghat, L)
    free, _ = chan0.propagate(c0, L)
    cL = free + bnd
    # the beam itself at L on the polar grid
    px, py, ph = B.frame_disc(chan0, L)
    eL = _frame_values(chan0, seg, L, px, py, ph)
    cL_true = disc.to_modes(eL)
    n_true = mb.norm(cL_true)
    assert n_true > 0.0
    tol = (1e-6 if n_sec >= 100 else 1e-3) if rbend is None else 1e-2
    err = mb.norm(cL - cL_true)
    assert err <= tol * n_true
    assert err < 0.3 * mb.norm(free - cL_true)        # the boundary part is what closes the gap
    assert mb.norm(c0) + mb.norm(bnd) >= n_true * (1.0 - 1e-9)
    if rbend is None:
        t1, t2 = mb.tails(zs, ghat, B.extra_hat(disc, g))
        assert 0.0 <= t1 + t2 < 0.1 * n_true
    itp = mb.interp_error(zs, ghat)
    assert 0.0 <= itp < (1e-3 if n_sec >= 100 else 0.05) * n_true     # h^3 s''/8 per section


def test_zero_trace_leaves_the_initial_norm():
    """A beam far from the wall: no trace, the modal evolution is unitary."""
    chan0 = FBChannel(c0=np.zeros(2), t=None, rbend=None, disc=Disc(aw=AW, jmax=60.0), k=K)
    disc = chan0.disc
    seg = _beam(2.0e-6, 0.0, 0.0)
    zs = np.linspace(0.0, L, 101)
    px, py, ph = B.frame_disc(chan0, 0.0)
    c0 = disc.to_modes(_frame_values(chan0, seg, 0.0, px, py, ph))
    g = np.zeros((len(zs), disc.nphi), complex)
    for j, z in enumerate(zs):
        rx, ry, rph = B.frame_ring(chan0, z)
        g[j] = _frame_values(chan0, seg, z, rx, ry, rph)
    mb = B.ModalBound(chan0)
    bnd = mb.boundary_part(zs, B.ring_hat(disc, g), L)
    assert mb.norm(bnd) < 1e-6 * mb.norm(c0)
    free, _ = chan0.propagate(c0, L)
    assert abs(mb.norm(free) - mb.norm(c0)) < 1e-9 * mb.norm(c0)


def test_square_modal_evolution_reproduces_a_gaussian_beam():
    """Square bore |x|, |y| < a_w: the same Gaussian beam as e (wall value 0.1 of the peak on
    the +x face), its entrance modes and face traces feed the sine-mode evolution, which must
    return the beam at L (straight bore: each mode exact; the face integrals are midpoint
    sums on the outline nodes, h = a_w/240)."""
    sq = B.Square(AW, 60)
    sb = B.SquareBound(sq, K)
    seg = _beam(4.0e-6, 18.0e-6, 0.0)
    L = 0.05
    seg.z1[0] = L
    zs = np.linspace(0.0, L, 201)
    gx, gy = sq.grid()
    vals = lambda z, px, py: D.beam_values(seg, np.array([0]), z, px.reshape(1, -1), py.reshape(1, -1), K, 0.0)[0].reshape(px.shape)
    c0 = sq.to_modes(vals(0.0, gx, gy))
    g = np.array([-vals(z, sq.face_x, sq.face_y) for z in zs])            # e = -g on the wall
    G = sb.face_coef(g)
    assert G.shape == (len(zs), 4, sq.nq)
    bnd = sb.boundary_part(zs, G, L)
    free = c0 * np.exp(-1j * sb.alpha * L)
    cL_true = sq.to_modes(vals(L, gx, gy))
    n_true = sb.norm(cL_true)
    err = sb.norm(free + bnd - cL_true)
    assert err <= 1e-3 * n_true
    assert err < 0.3 * sb.norm(free - cL_true)
    t1, t2 = sb.tails(zs, G)
    assert 0.0 <= t1 + t2 < 0.1 * n_true
    assert 0.0 <= sb.interp_error(zs, G) < 1e-3 * n_true
    # the outline order and the arc index agree: node j is met first along its own ray
    px, py = sq.lab(0.0, 0.0, sq.face_x, sq.face_y)
    assert np.array_equal(sq.arc_index(0.0, 0.0, 0.5 * px, 0.5 * py), np.arange(4 * sq.nq))


def _straight_bound(chan, mb, zs, e_init, g_ring, L):
    """B of a straight bore from the entrance defect e_init (polar grid) and the method's ring
    trace: the components of bound_modal.bores_bound for one bore."""
    disc = chan.disc
    wq = (disc.wr * disc.r)[:, None] * (2.0 * math.pi / disc.nphi)
    e0 = math.sqrt(float(np.sum(wq * np.abs(e_init) ** 2)))
    c0 = disc.to_modes(e_init)
    r0 = math.sqrt(float(np.sum(wq * np.abs(e_init - disc.to_grid(c0)) ** 2)))
    ghat = B.ring_hat(disc, g_ring)
    bnd_c = mb.boundary_part(zs, ghat, L)
    prop, _ = chan.propagate(c0, L)
    t1, t2 = mb.tails(zs, ghat, B.extra_hat(disc, g_ring))
    itp = mb.interp_error(zs, ghat)
    exact = mb.norm(prop + bnd_c) + r0 + itp + t1 + t2
    tri = e0 + mb.norm(bnd_c) + itp + t1 + t2
    return min(exact, tri), prop + bnd_c, c0


@pytest.mark.parametrize("wrong", ["none", "waist", "offset", "scale"])
def test_bound_covers_the_error_of_a_wrong_method_field(wrong):
    """Ladder step 1 in 3D: E := the Dirichlet evolution of a Gaussian beam A, the method field
    := a free beam that is A itself (wall leakage only) or a wrong one (waist 3 um, centre
    16 um, amplitude x1.3).  B must cover ||E(L) - method(L)|| within the Disc and stay within
    x1.6 of it (x2.5 for the leakage alone, where the mode tail is comparable); a wrong input
    raises both."""
    chan = FBChannel(c0=np.zeros(2), t=None, rbend=None, disc=Disc(aw=AW, jmax=80.0), k=K)
    disc, mb = chan.disc, B.ModalBound(chan)
    L = 0.05
    zs = np.linspace(0.0, L, 201)
    truth = _beam(4.0e-6, 18.0e-6, 0.0)
    truth.z1[0] = L
    method = {"none": _beam(4.0e-6, 18.0e-6, 0.0), "waist": _beam(3.0e-6, 18.0e-6, 0.0),
              "offset": _beam(4.0e-6, 16.0e-6, 0.0), "scale": _beam(4.0e-6, 18.0e-6, 0.0)}[wrong]
    method.z1[0] = L
    if wrong == "scale":
        method.a[0] = 1.3
    px, py, ph = B.frame_disc(chan, 0.0)
    a0 = _frame_values(chan, truth, 0.0, px, py, ph)
    m0 = _frame_values(chan, method, 0.0, px, py, ph)
    g = np.zeros((len(zs), disc.nphi), complex)
    for j, z in enumerate(zs):
        rx, ry, rph = B.frame_ring(chan, z)
        g[j] = _frame_values(chan, method, z, rx, ry, rph)            # the method's wall trace
    bound, eL_modal, _ = _straight_bound(chan, mb, zs, a0 - m0, g, L)
    # the actual error within the Disc: E(L) = Dirichlet evolution of A(0), method(L) = free beam
    eA, _ = chan.propagate(disc.to_modes(a0), L)
    px, py, ph = B.frame_disc(chan, L)
    cm_L = disc.to_modes(_frame_values(chan, method, L, px, py, ph))
    err = mb.norm(eA - cm_L)
    scale = mb.norm(disc.to_modes(a0))
    assert bound >= err * (1.0 - 1e-6)
    assert bound <= (2.5 if wrong == "none" else 1.6) * err          # leakage only: the mode tail is comparable
    assert mb.norm(eL_modal - (eA - cm_L)) < 1e-3 * scale             # the exact modal part is e(L) itself
    if wrong == "none":
        assert err < 0.05 * scale                                        # only the wall leakage of A
    else:
        assert err > 0.1 * scale and bound > 0.1 * scale                 # the wrong input is seen


def test_rescale_matches_a_direct_bound_at_that_scale():
    """The parts re-assembled for another fan magnitude equal a direct bound computed with that
    magnitude fixed; the least-squares magnitude reproduces the provisional result."""
    chan = FBChannel(c0=np.zeros(2), t=None, rbend=None, disc=Disc(aw=AW, jmax=40.0), k=K)
    disc = chan.disc
    seg = _beam(4.0e-6, 15.0e-6, 2.0e-6)
    L = 0.02
    seg.z1[0] = L
    rng = np.random.default_rng(5)

    def sample(b, zr, radii, phis, cx, cy):
        px = cx + radii[:, None] * np.cos(phis)[None, :]
        py = cy + radii[:, None] * np.sin(phis)[None, :]
        vals = D.beam_values(seg, np.array([0]), zr, px.reshape(1, -1), py.reshape(1, -1), K, 0.0)[0].reshape(px.shape)
        return 1.7 * np.exp(0.3j) * vals                              # the fan: the beam at another scale

    noise = 1.0 + 0.2 * rng.standard_normal(disc.r.size)[:, None]
    entrance = lambda ch: _frame_values(ch, seg, 0.0, *B.frame_disc(ch, 0.0)) * noise
    res = B.bores_bound([chan], L, sample, entrance, 0.7, 1e-12)
    same = B.rescale(res, res["C_fit"][0])
    for key in ("B", "B_tri", "B_e0", "B_r0", "B_exact", "B_boundary", "B_tail", "B_T"):
        assert same[key] == pytest.approx(res[key], rel=1e-10, abs=1e-14)
    direct = B.bores_bound([chan], L, sample, entrance, 0.7, 1e-12, e_in_dep=2.0 * res["C_fit"][0] * res["E_in_norm"])
    other = B.rescale(res, 2.0 * res["C_fit"][0])
    for key in ("B", "B_tri", "B_e0", "B_r0", "B_exact", "B_boundary", "B_tail", "B_T"):
        assert other[key] == pytest.approx(direct[key], rel=1e-9, abs=1e-14)
    assert other["B_e0"] > res["B_e0"] and abs(other["scale_defect"] + 0.5) < 1e-9
    common = B.common_scale([res, other])
    assert "parts" not in common[0] and common[0]["C_common"] == common[1]["C_common"]
    assert common[0]["C_fit"][0] == pytest.approx(res["C_fit"][0])            # the mean of the least-squares magnitudes

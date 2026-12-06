"""Modal error bound: a free Gaussian beam taken as the error field e has a known wall
trace, entrance value and exit value; the boundary-forced modal evolution must return it."""
import math

import numpy as np
import pytest

from formula.capsysred.stages import bound_modal as B
from formula.capsysred.stages.wave.providers.fb.basis import Disc
from formula.capsysred.stages.wave.providers.fb.channel import FBChannel

LAM = 12.398419843320026e-10 / 8.048
K = 2.0 * math.pi / LAM
AW = 24.0e-6
L = 0.05          # default length of the zero-trace test


def test_square_face_coefficients_are_the_sine_transform():
    sq = B.Square(AW, 6, nq=16)
    sb = B.SquareBound(sq, K)
    g = np.random.default_rng(1).normal(size=4 * sq.nq) + 0j
    G = sb.face_coef(g)
    n = np.arange(1, sq.nq + 1)
    # face +x: nodes y = s; face +y: nodes x = -s (reversed), face -x: y = -s, face -y: x = s
    for f, coord in enumerate((sq.s, -sq.s, -sq.s, sq.s)):
        S = np.sin(n[:, None] * math.pi * (coord[None, :] + AW) / (2.0 * AW))
        assert np.allclose(G[f], (S @ g[f * sq.nq:(f + 1) * sq.nq]) * sq.h)


def test_damping_contracts_the_evolution_and_matches_the_slab_form():
    """DIR-ell damping: the square's per-mode rate is the sum of the two slab rates, the damped
    evolution contracts, and the Filon weights hold for the complex exponent."""
    delta, beta = 7.125763840840871e-06, 9.207952277589002e-08
    sq = B.Square(AW, 20, nq=64)
    gam = B.square_damping(sq, K, delta, beta)
    g1 = B.slab_damping(np.arange(1, 21) * math.pi / (2.0 * AW), K, delta, beta, AW)
    assert np.allclose(gam, g1[:, None] + g1[None, :]) and np.all(gam > 0.0)
    assert gam[-1, -1] > 10.0 * gam[0, 0]                     # steep modes lose more
    sb = B.SquareBound(sq, K, gam)
    c = np.ones((20, 20), complex)
    assert sb.norm(c * np.exp(-1j * sb.alpha * 0.05)) < sb.norm(c)
    th = (sb.alpha * 1e-3).ravel()[:5]
    e0, e1 = B._filon(th)
    t = np.linspace(0.0, 1.0, 20001)
    for j in range(5):
        w0 = np.trapezoid(np.exp(-1j * th[j] * (1.0 - t)), t)
        w1 = np.trapezoid(np.exp(-1j * th[j] * t) * t, t)
        assert abs(e0[j] - w0) < 1e-8 and abs(e1[j] - w1) < 1e-8


def test_square_projection_splits_the_field_into_the_box_and_a_remainder():
    sq = B.Square(AW, 12, nq=48)
    rng = np.random.default_rng(3)
    xf = rng.uniform(-AW, AW, 4000); yf = rng.uniform(-AW, AW, 4000)
    wq = np.full(4000, 4.0 * AW * AW / 4000)
    m = np.arange(1, 13)
    phi = lambda i, j: np.sin(i * math.pi * (xf + AW) / (2 * AW)) * np.sin(j * math.pi * (yf + AW) / (2 * AW)) / AW
    E = 2.0 * phi(3, 5) - 1j * phi(12, 1) + 0.5 * np.sin(20 * math.pi * (xf + AW) / (2 * AW)) * phi(1, 1) * AW
    c, resid = sq.project(E, wq, xf, yf)
    assert abs(c[2, 4] - 2.0) < 0.1 and abs(c[11, 0] + 1j) < 0.1      # Monte-Carlo quadrature: ~1/sqrt(P)
    assert np.allclose(E - resid, np.einsum("pm,mp->p", np.sin(m[:, None] * math.pi * (xf[None, :] + AW) / (2 * AW)).T @ c,
                                            np.sin(m[:, None] * math.pi * (yf[None, :] + AW) / (2 * AW))) / AW)


def test_square_tail_covers_the_infinite_normal_index():
    """A stationary method field whose wall trace is one face harmonic (n = 9) excites the modes
    (m, 9) for every normal index m; after L = 8/pi each has phase -1, so the exact relative
    error is 2.  The tail must reach m -> infinity: B >= 2 (aw = k = 1, M = 8, nq = 64)."""
    sq = B.Square(1.0, 8, nq=64)
    f = lambda x, y: np.sinh(9 * math.pi * x / 2) / math.sinh(9 * math.pi / 2) * np.sin(9 * math.pi * (y + 1) / 2)
    sample_disc = lambda b, radii, phis, stretch, cx, cy: f(radii[:, None] * stretch[None, :] * np.cos(phis)[None, :],
                                                           radii[:, None] * stretch[None, :] * np.sin(phis)[None, :]) + 0j
    sample_outline = lambda b, zr, sq_, cx, cy: f(sq_.face_x, sq_.face_y) + 0j
    out = B.squares_bound([sq], [(0.0, 0.0)], 1.0, 8.0 / math.pi, sample_disc, sample_outline,
                          lambda px, py: f(px, py) + 0j, phase_step=0.7, nr=100, nphi=2048)
    assert abs(out["C_fit"][0] - 1.0) < 1e-9 and out["B_e0"] < 1e-9
    assert out["B"] >= 2.0 * (1.0 - 1e-6)
    assert out["B"] < 2.3


def test_fan_scale_from_the_deposit_norm_flags_an_amplitude_defect():
    """Method field = 2 x the lowest Disc mode: with the deposit-unit norm of E_in fixing the
    scale, the doubled amplitude is error (B ~ 1); the least-squares scale alone hides it."""
    chan = FBChannel(c0=np.zeros(2), t=None, rbend=None, disc=Disc(aw=AW, jmax=20.0), k=K)
    disc = chan.disc
    c = np.zeros(disc.valid.shape, complex)
    c[list(disc.ms).index(0), 0] = 1.0
    phi = disc.to_grid(c)
    norm_phi = math.sqrt(disc.norm(c))
    sample = lambda b, zr, radii, phis, cx, cy: (2.0 * phi if radii.size > 1 else np.zeros((1, disc.nphi), complex))
    fixed = B.bores_bound([chan], 0.01, sample, lambda ch: phi, 0.7, 0.0, e_in_dep=norm_phi)
    lsq = B.bores_bound([chan], 0.01, sample, lambda ch: phi, 0.7, 0.0)
    assert abs(fixed["C_fit"][0] - 1.0) < 1e-6 and abs(fixed["scale_defect"] - 1.0) < 1e-6
    assert abs(fixed["B"] - 1.0) < 1e-3
    assert abs(lsq["C_fit"][0] - 2.0) < 1e-6 and lsq["B"] < 1e-6 and abs(lsq["scale_defect"]) < 1e-9


def test_common_scale_survives_a_vanishing_fan():
    """No beams at all: the fan is zero, the scale falls back to 1 and e(0) = E_in (B_e0 = 1)."""
    chan = FBChannel(c0=np.zeros(2), t=None, rbend=None, disc=Disc(aw=AW, jmax=30.0), k=K)
    disc = chan.disc
    zero = lambda b, zr, radii, phis, cx, cy: np.zeros((radii.size, disc.nphi), complex)
    res = B.bores_bound([chan], 0.02, zero, lambda ch: ch.entrance_field(np.zeros(2), 0.5), 0.7, 0.0)
    out = B.common_scale([res])[0]
    assert out["C_fit"][0] == 1.0 and out["B_e0"] == pytest.approx(1.0) and math.isfinite(out["B"])
    assert "parts" not in out and out["basis"] if "basis" in out else True


def test_square_tail_constants_carry_physical_units():
    """The normal-index remainder in physical units: the one-harmonic counterexample scaled to
    a_w = 0.2 um and the 8 keV k (L = 8 k a_w^2 / pi keeps the phases -1) still gives B >= 2."""
    aw = 0.2e-6
    sq = B.Square(aw, 8, nq=16)
    L = 8.0 * K * aw * aw / math.pi
    f = lambda x, y: np.sinh(9 * math.pi * x / (2 * aw)) / math.sinh(9 * math.pi / 2) * np.sin(9 * math.pi * (y + aw) / (2 * aw))
    sample_disc = lambda b, radii, phis, stretch, cx, cy: f(radii[:, None] * stretch[None, :] * np.cos(phis)[None, :],
                                                           radii[:, None] * stretch[None, :] * np.sin(phis)[None, :]) + 0j
    sample_outline = lambda b, zr, sq_, cx, cy: f(sq_.face_x, sq_.face_y) + 0j
    out = B.squares_bound([sq], [(0.0, 0.0)], K, L, sample_disc, sample_outline, lambda px, py: f(px, py) + 0j,
                          phase_step=0.7, nr=60, nphi=512)
    assert out["B_e0"] < 1e-6 and out["B"] >= 2.0 * (1.0 - 1e-6) and out["B"] < 3.0     # nq = 16: a coarse remainder


def test_trace_resolution_flags_aliased_sections():
    """Slow beams are resolved; a plane-wave component whose phase advances 4 pi per section is not."""
    h = 4.4e-4
    ok = B.trace_resolution(K, h, [2.0e-4, 1.0e-4], [1.0e-6, 2.0e-6])
    assert ok["resolved"] and ok["phase_per_section"] == pytest.approx(0.5 * K * 4e-8 * h)
    aw, p = 1.0e-6, 12
    L = 8.0 * K * aw * aw / math.pi
    theta = p * math.pi / (aw * K)
    bad = B.trace_resolution(K, L / 144, [theta], [aw])
    assert not bad["resolved"] and bad["phase_per_section"] == pytest.approx(4.0 * math.pi, rel=1e-6)
    assert B.trace_resolution(K, h, [], [])["resolved"] and B.trace_resolution(K, h, [0.0], [1e-6])["resolved"]
    gouy = B.trace_resolution(K, h, [0.0], [1e-6], rates=[1e4])                 # an on-axis beam near its waist
    assert not gouy["resolved"] and gouy["phase_per_section"] == pytest.approx(h * 1e4)
    waist = B.trace_resolution(K, h, [0.0], [1e-6], scales=[1e-3])
    assert not waist["resolved"] and waist["passage_sections"] == pytest.approx(1e-3 / h)


def test_tail_sums_dominate_the_true_zero_sums_for_every_order():
    """The excluded Bessel zeros j_mn >= jmax of orders 0, 50 and 150: the closed sums bound the
    true sum 1/j^2 and 1/j^6 (a_w = 1) and stay within x3 of it; the old per-order asymptotics
    (n - 1/4) overshot by 10^9 for |m| near the cutoff."""
    from scipy.special import jn_zeros
    jmax = 160.0
    s2, s6 = B.tail_sums(1.0, jmax)
    for m in (0, 50, 150):
        z = jn_zeros(m, 400)
        z = z[z >= jmax]
        true2, true6 = float(np.sum(1.0 / z ** 2)), float(np.sum(1.0 / z ** 6))
        assert s2 >= true2 and s6 >= true6
        assert s2 < 3.0 * true2 and s6 < 3.0 * true6


def test_bent_bore_weights_match_the_straight_filon_and_the_substep_scheme():
    """The bent-bore boundary part (Chebyshev series of e^X, phi_1, phi_2) equals the straight
    Filon weights for a vanishing curvature and the exponential-trapezoid sub-step scheme on
    fine sub-steps (phase 0.005) for R = 2156 m, where the bend itself matters."""
    disc = Disc(aw=AW, jmax=40.0)
    rng = np.random.default_rng(3)
    zs = np.linspace(0.0, 0.02, 41)
    nm = 2 * disc.M + 1
    ghat = rng.standard_normal((len(zs), nm)) + 1j * rng.standard_normal((len(zs), nm))
    ghat *= np.exp(-0.5 * (np.arange(len(zs)) - 20.0) ** 2 / 36.0)[:, None]      # a smooth pulse in z
    L = zs[-1]
    straight = B.ModalBound(FBChannel(c0=np.zeros(2), t=None, rbend=None, disc=disc, k=K))
    flat = B.ModalBound(FBChannel(c0=np.zeros(2), t=np.array([1.0, 0.0]), rbend=1e16, disc=disc, k=K))     # V L ~ 1e-12
    b_s, b_f = straight.boundary_part(zs, ghat, L), flat.boundary_part(zs, ghat, L)
    assert straight.norm(b_s) > 0.0
    assert straight.norm(b_s - b_f) <= 1e-10 * straight.norm(b_s)
    bent = B.ModalBound(FBChannel(c0=np.zeros(2), t=np.array([1.0, 0.0]), rbend=2156.25, disc=disc, k=K))
    b_b = bent.boundary_part(zs, ghat, L)
    s = bent.forcing(ghat)
    h = np.diff(zs)
    emin, emax = bent.chan._spectral_bounds()
    c = np.zeros_like(s[0])
    for j in range(len(h)):
        n_sub = int(math.ceil(max(abs(emin), abs(emax)) * h[j] / 0.005))
        d = h[j] / n_sub
        for q in range(n_sub):
            s_a = s[j] + (s[j + 1] - s[j]) * (q / n_sub)
            s_b = s[j] + (s[j + 1] - s[j]) * ((q + 1) / n_sub)
            c, _ = bent.chan.propagate(c + 0.5 * d * s_a, d)
            c = c + 0.5 * d * s_b
    assert bent.norm(b_b - c) <= 1e-4 * bent.norm(b_b)
    assert bent.norm(b_b - b_s) > 1e-2 * bent.norm(b_s)
    with pytest.raises(ValueError):
        B.ModalBound(FBChannel(c0=np.zeros(2), t=None, rbend=None, disc=disc, k=K, gamma=np.full(disc.kap2.shape, 1.0)))

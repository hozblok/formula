"""YAML/dict -> typed simulation config.

The single numeric boundary: every physical scalar is a numeric literal (a number,
a decimal text or a ready backend value) and becomes a backend value of cfg.numbers
here; downstream code reads precision from the values it receives, never as a
parameter. Expressions are refused at this boundary; a formula belongs only in a
bore's `surface`. Counts stay int, spectral weights stay float (not phase-critical).
"""

import copy
import math
import os
import warnings

from .._roots import get_backend
from ..formula import NumberContext
from ..xray import FUSED_SILICA, OE2012_GLASS, SILICON
from .spectrum import spectral_lines
from .shared.types import HitMethod

MATERIALS = {"fused_silica": FUSED_SILICA, "glass_oe2012": OE2012_GLASS, "silicon": SILICON}

_SOURCE_REQUIRED = frozenset({"shape", "size", "position", "n_modes", "n_rays"})
_GRID_SOURCE_REQUIRED = frozenset({"grid_n", "grid_step"})

FREE_DEFAULTS = {"screen": {}}

# 6 um bore and a screen immediately after the optic. The source is omitted
# deliberately: every configured scene must state its own complete source.
CAPILLARY_DEFAULTS = {
    "bores": [{"center": [0.0, 0.0], "radius": 6.0e-6}],
    "z0": 0.0,
    "z1": 0.05,
    "screen": {"z": 0.051, "edge_x": 1.6e-5, "edge_y": 1.6e-5,
               "nx": 41, "ny": 41},
}

DEFAULTS = {
    "precision": 32,
    # certified digits: the stage-9 match tolerance is 1e-precision_target;
    # None -> precision - 2 guard - torus conditioning loss (_conditioning_loss)
    "precision_target": None,
    "seed": 12345,
    "energy_kev": 8.0,
    # wall n = 1 - delta + i*beta: fused_silica | glass_oe2012 (Opt. Express 20, 3975) | silicon
    "material": "fused_silica",
    # monochromatic | gaussian {rel_fwhm, n_lines, n_sigma} | lines [{energy_kev, weight}]
    # | table {file}; per_line_fresnel (multi-line modes only): r(E_m) per
    # line instead of frozen r(E0)
    "spectrum": {"mode": "monochromatic", "rel_fwhm": 2.0e-4, "n_lines": 7,
                 "n_sigma": 3.0},
    # ny=1 is a thin detector strip: edge_y must keep the intra-pixel phase
    # spread k*y^2/(2D) well below a radian, or ray shot noise floods |mu|.
    "screen": {
        "z": 0.06,
        "center": [0.0, 0.0],
        "edge_x": 1.2e-5,
        "edge_y": 2.0e-6,
        "nx": 121,
        "ny": 1,
        "reference": None,            # [x, y] of the reference point; None -> window center
    },
    # lean_rays: drop refl and write opl/sins as float64 in the rays file —
    # the estimators read floats anyway (bit-identical); the file cannot
    # feed the experimental stage 11.
    "trace": {"max_bounces": 200, "amplitude_min": 1.0e-6, "lean_rays": False},
    # stage 1: rays traced onto the to-scale schematic (01a-scheme-traced.svg)
    "schematic": {"n_rays": 10},
    # stage 9: rays for the hit-method cross-validation
    # (python / C++ / implicit subdivision)
    "validate": {
        "n_rays": 10000,
        "reference": "python-closed-form",
        "methods": ["cpp-closed-form", "subdivision"],
    },
    # stage 14: exact disk-backed delete-one-mode jackknife taxonomy.
    "stage14": {"flag_thresholds": {
        "ic_n_sigma": 3.0, "ref_ic_n_sigma": 3.0, "w_n_sigma": 3.0,
        "min_coherent_fraction": 0.05,
    }},
}

# stage 16 (`wave_estimator`): merged lazily by Config.validate_wave_estimator(),
# so a YAML without the section keeps its raw config unchanged for every other stage.
WAVE_DEFAULTS = {
    "provider": "auto",             # auto (images: axis rectangles; march: other polygons; fb: circular) | uisk | images | march | fb | free
    "observable": "coherent_cell",  # coherent_cell (|integral_cell E|^2, as stage 14) | point
    "source_mode": "quadrature",    # quadrature (positive rule over `source`) | recorded_origins
    "target_error": 0.002,          # declared numerical budget on complex mu; recorded, not enforced
    "source_nodes": 768,            # rule size: disk 4 n_r^2 >= this, gaussian n^2 >= this
    "grid_dx": None,                # lattice step [m]; null -> lambda / (2 theta_max angle_margin)
    "angle_margin": 2.0,
    "pad": 1.0,                     # box margin in units of theta_max L + 4 sqrt(lambda L)
    "max_bounces": 2,               # uisk: image families up to this reflection order
    "images": None,                 # images: tiles per axis; null -> ceil(1.5 theta_c L / W) + 4
    "mask_supersample": 4,          # polygon masks: fractional coverage from an SxS sub-lattice
    "pixel_subsamples": 3,          # I_pixel: SxS points per cell
    "intensity_floor": 1.0e-6,      # trusted: I and I_ref >= floor * max I
    "workers": None,                # scipy.fft threads; null = all cores
    "cache_gb": 2.0,                # transfer-function cache budget
    # provider fb (Fourier-Bessel modes of circular / torus bores)
    "fb_jmax": None,                # basis cut j_mn < jmax; null -> ceil(k (a + Re ell) fb_theta_cut)
    "fb_theta_cut": 3.6e-4,         # modal angular cut [rad] behind the jmax rule
    "fb_chebyshev_tol": 1.0e-12,    # Bessel-coefficient cutoff of the Chebyshev series of exp(-iHL)
    "fb_dr": 2.0e-8,                # fine radial table step [m] for the exit-field synthesis
    "fb_wall": "dir-ell",           # dir-ell (complex offset: phase + absorption) | dir-ell-real (no absorption) | exact-roots (J/K roots per mode) | effective-radius (funnels: zero field at a G + ell, ell the complex penetration depth)
    "fb_integrator": "split-step",  # funnels: split-step (order 2: mode phases, the lens on the (r, phi) grid) | cf4 (order 4, Chebyshev exponentials of Galerkin blocks)
    "fb_wall_cut": True,            # keep only guided modes: j_mn^2 - m^2 < (k a_w theta_c)^2
    "fb_figure": None,              # fb: [{q, amp, angle, rate, period, phase}] wall dr = amp mod(z) cos(q (phi - angle - rate z)); q = 1 moves the axis
    "fb_figure_noise": None,        # fb: {sigma, lc, q: [...], seed} random figure, gaussian z-correlation lc, equal power per q
    "fb_dz": 1.0e-3,                # fb: z step [m] of a z-dependent figure or axis (capped by its shortest scale / 16)
    "fb_angle_margin": 1.1,         # lattice h = lambda / (2 (theta_modal + tilt) margin), rounded to pixel / b
    "fb_lattice_half": None,        # lattice half-width [m]; null -> windows + spread + Fresnel tails
    "fb_grid_dtype": "complex128",  # complex64 | complex128 lattice arrays
    "fb_jobs": 1,                   # processes over source nodes (each builds its own basis)
    "fb_per_bore_maps": None,       # per-bore drifts for I_bores / Gamma_12; null -> only for <= 2 bores
    "dump_field": False,            # uisk / images / march: the complex exit field; fb: entrance and exit mode coefficients (npz)
    "entrance_spot": None,          # fb / images / march: {center: [x, y], fwhm, tilt: [tx, ty], focus} coherent gaussian, waist at z = focus
    "hard_wall": False,             # images: perfect Dirichlet faces at the geometric width (r = -1)
    "far_field": None,              # one bore: {theta_max, pad} (uisk / images / march, FFT) | {theta_max, n_theta, n_phi, ring} (fb, from the modes)
    "march": None,                  # march: {dx, dz, box, sponge, defects: [{type, ...}]} split-step lattice and defects
}

# stage 20 (`wave_packet`): merged lazily by Config.validate_wave_packet(); the basis, the wall model, the bore figure and
# the entrance spot come from `wave_estimator` (provider fb).
PACKET_DEFAULTS = {
    "z_step": None,                 # ladder step along the bore [m]; null -> z_max / 200
    "z_max": None,                  # last ladder point [m]; null -> the bore length
    "slices": [],                   # z [m] of the cross-section fields and mode coefficients kept in packet.npz
    "slice_pixel": 1.0e-8,          # pixel of the cross-section fields [m], bore frame
    "carpet_pixel": 5.0e-9,         # radial step of the diameter carpet [m]
    "far_field_at": [],             # z [m] of far fields from the modes (needs wave_estimator.far_field)
    "dephasing_from": 0.5,          # F(z) is averaged from this fraction of z_max to z_max: the dephased level
    "loss": "boundary",             # dir-ell wall: boundary (first-order boundary operator of i Im ell, non-diagonal) | diagonal (per mode, as stage 16)
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _finite(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _fb_figure(raw):
    """wave_estimator.fb_figure: list of {q >= 0, amp [m], angle [rad], rate [rad/m], period [m] > 0, phase [rad]}."""
    if raw is None:
        return None
    if not isinstance(raw, list):
        raise ValueError("wave_estimator.fb_figure: expected a list of {q, amp, angle, rate, period, phase}")
    out = []
    for t in raw:
        ok = (isinstance(t, dict) and not set(t) - {"q", "amp", "angle", "rate", "period", "phase"}
              and {"q", "amp"} <= set(t) and isinstance(t["q"], int) and not isinstance(t["q"], bool) and t["q"] >= 0
              and all(_finite(t[key]) for key in ("amp", "angle", "rate", "phase") if key in t)
              and (t.get("period") is None or (_finite(t["period"]) and t["period"] > 0.0)))
        if not ok:
            raise ValueError(f"wave_estimator.fb_figure: bad term {t!r}; q integer >= 0, amp, angle, rate, phase finite, period > 0")
        out.append({"q": int(t["q"]), "amp": float(t["amp"]), "angle": float(t.get("angle", 0.0)),
                    "rate": float(t.get("rate", 0.0)), "period": None if t.get("period") is None else float(t["period"]),
                    "phase": float(t.get("phase", 0.0))})
    return out


def _fb_figure_noise(raw):
    """wave_estimator.fb_figure_noise: {sigma [m], lc [m] > 0, q: [integers >= 0], seed}."""
    if raw is None:
        return None
    if (not isinstance(raw, dict) or set(raw) != {"sigma", "lc", "q", "seed"}
            or not _finite(raw["sigma"]) or raw["sigma"] < 0.0 or not _finite(raw["lc"]) or not raw["lc"] > 0.0
            or not isinstance(raw["q"], list) or not raw["q"] or len(set(raw["q"])) != len(raw["q"])
            or not all(isinstance(q, int) and not isinstance(q, bool) and q >= 0 for q in raw["q"])
            or not isinstance(raw["seed"], int) or isinstance(raw["seed"], bool)):
        raise ValueError("wave_estimator.fb_figure_noise: expected {sigma >= 0, lc > 0, q: [distinct integers >= 0], seed}")
    return {"sigma": float(raw["sigma"]), "lc": float(raw["lc"]), "q": [int(q) for q in raw["q"]], "seed": int(raw["seed"])}


class SourceCfg:
    def __init__(self, raw: dict, N: NumberContext):
        self.shape = raw["shape"]
        if self.shape not in ("point", "gaussian", "disk", "grid"):
            raise ValueError(f"unknown source shape: {self.shape!r}")
        self.size = N(raw["size"], label="source size")
        self.position = tuple(N(c, label="source position") for c in raw["position"])
        self.n_modes = int(raw["n_modes"])
        self.n_rays = int(raw["n_rays"])
        if self.shape == "grid":
            # deterministic anode lattice: grid_n x grid_n nodes, gaussian weights
            self.grid_n = int(raw["grid_n"])
            self.grid_step = N(raw["grid_step"], label="source grid_step")
            # lattice orientation about the axis, degrees (45 = diamond)
            self.grid_rot_deg = float(raw.get("grid_rot_deg", 0.0))
            # optional disc trim: keep nodes with r <= grid_r_max (m)
            self.grid_r_max = (float(raw["grid_r_max"])
                               if "grid_r_max" in raw else None)

    def budget(self) -> tuple[int, int]:
        """(n_modes, n_rays) exactly as configured."""
        return self.n_modes, self.n_rays


def _required_source(raw: object, scene: str, N: NumberContext) -> SourceCfg:
    """Parse one explicit scene source; no values inherit across scenes."""
    if not isinstance(raw, dict):
        raise ValueError(f"{scene}.source must be a mapping")
    missing = _SOURCE_REQUIRED - raw.keys()
    if raw.get("shape") == "grid":
        missing |= _GRID_SOURCE_REQUIRED - raw.keys()
    if missing:
        raise ValueError(
            f"{scene}.source is missing required fields: {sorted(missing)}"
        )
    return SourceCfg(raw, N)


class ScreenCfg:
    def __init__(self, raw: dict, N: NumberContext):
        self.z = N(raw["z"], label="screen z")
        self.center = tuple(N(c, label="screen center") for c in raw["center"])
        self.edge_x = N(raw["edge_x"], label="screen edge_x")
        self.edge_y = N(raw["edge_y"], label="screen edge_y")
        self.nx = int(raw["nx"])
        self.ny = int(raw["ny"])
        ref = raw.get("reference")
        self.reference = tuple(float(c) for c in ref) if ref else None


def _bore(raw: dict, N: NumberContext, idx: int) -> dict:
    """One bore -> typed wall spec; scalars become backend values, `kind` selects the wall.

    Exactly one geometry: radius (cylinder), radius+bend (torus arc),
    radius+sides (polygon, radius = apothem; apothems = per-face list), r2_poly (surface of
    revolution x'^2+y'^2 = c0+c1*z+c2*z^2), surface (implicit F(x,y,z)=0 in µm,
    F<0 inside; needs aim_radius for source aiming and engine_method for hits).
    """
    mods = [k for k in ("surface", "r2_poly", "bend", "sides", "funnel")
            if raw.get(k) is not None]
    if len(mods) > 1:
        raise ValueError(f"bore {idx}: {' + '.join(mods)} cannot be combined")
    out = {"center": tuple(N(c, label=f"bore {idx}: center") for c in raw.get("center", [0.0, 0.0]))}
    if raw.get("surface") is not None:
        if raw.get("radius") is not None:
            raise ValueError(f"bore {idx}: surface bore takes aim_radius, not radius")
        if raw.get("aim_radius") is None:
            raise ValueError(f"bore {idx}: surface bore needs aim_radius")
        if raw.get("engine_method") is None:
            raise ValueError(f"bore {idx}: surface bore needs engine_method")
        try:
            engine_method = HitMethod(str(raw["engine_method"]))
            get_backend(engine_method)
        except ValueError as exc:
            raise ValueError(
                f"bore {idx}: invalid engine_method {raw['engine_method']!r}"
            ) from exc
        out.update(kind="implicit", surface=str(raw["surface"]),
                   aim_radius=N(raw["aim_radius"], label=f"bore {idx}: aim_radius"),
                   engine_method=engine_method)
        return out
    if "engine_method" in raw:
        raise ValueError(f"bore {idx}: engine_method is only valid with surface")
    if raw.get("r2_poly") is not None:
        if raw.get("radius") is not None:
            raise ValueError(f"bore {idx}: r2_poly replaces radius")
        cs = list(raw["r2_poly"])
        if not 1 <= len(cs) <= 3:
            raise ValueError(f"bore {idx}: r2_poly takes 1-3 coefficients")
        cs += [0.0] * (3 - len(cs))
        out.update(kind="revolution",
                   r2_poly=tuple(N(c, label=f"bore {idx}: r2_poly") for c in cs))
        return out
    if raw.get("apothems") is not None and raw.get("sides") is None:
        raise ValueError(f"bore {idx}: apothems needs sides")
    if raw.get("radius") is None:
        raise ValueError(f"bore {idx}: needs radius, r2_poly or surface")
    out["radius"] = N(raw["radius"], label=f"bore {idx}: radius")
    if raw.get("bend") is not None:
        bend = raw["bend"]
        if bend.get("radius") is None or bend.get("toward") is None:
            raise ValueError(f"bore {idx}: bend needs radius and toward [ux, uy]")
        out.update(kind="torus", bend={
            "radius": N(bend["radius"], label=f"bore {idx}: bend radius"),
            "toward": tuple(N(c, label=f"bore {idx}: bend toward") for c in bend["toward"]),
        })
    elif raw.get("sides") is not None:
        n = int(raw["sides"])
        if n < 3:
            raise ValueError(f"bore {idx}: sides must be >= 3")
        aps = raw.get("apothems")
        if aps is None:
            aps = [raw["radius"]] * n
        aps = tuple(N(a, label=f"bore {idx}: apothems") for a in aps)
        if len(aps) != n or any(a <= 0 for a in aps):
            raise ValueError(f"bore {idx}: apothems needs {n} positive values, one per face")
        degrees = N(raw.get("rotation_deg", 0), label=f"bore {idx}: rotation_deg")
        out.update(kind="polygon", sides=n, apothems=aps, rotation=N.eval("d*pi/180", d=degrees))
    elif raw.get("funnel") is not None:
        fn = raw["funnel"]
        g = list(fn.get("g", ()))
        if len(g) != 2:
            raise ValueError(f"bore {idx}: funnel needs g: [a, b] (per m, m^2)")
        f = list(fn.get("f", g))          # conformal f = g unless overridden
        if len(f) != 2:
            raise ValueError(f"bore {idx}: funnel f takes [a, b]")
        out.update(kind="funnel",
                   g=tuple(N(c, label=f"bore {idx}: funnel g") for c in g),
                   f=tuple(N(c, label=f"bore {idx}: funnel f") for c in f))
    else:
        out["kind"] = "cylinder"
    return out


def _conditioning_loss(bores, theta_c: float, z_span: float = 0.0) -> int:
    """Digits burnt by the worst conditioned bore.

    Torus: ceil(2*log10(R/a) + log10(1/theta_c) + 2) — the expanded quartic
    (w^2+K)^2 - 4R^2*(w^2-s^2) subtracts terms ~4R^4 (2.2e40 um^4 at
    R = 8625 m, a = 6 um), so at 64 digits their ULP ~2e-24 blurs the wall
    to ~1e-44 um, and grazing hits stretch the root jitter by another
    1/theta.
    Funnel: 2*log10(S/r0) + 2 with S = max(|c|*g, r0*f) over the z-span —
    the quartic mixes the dilated-axis scale against the r0-scale wall
    (measured ~2 digits at S/r0 ~ 19: exp/out/37-quick stage 9).
    """
    def poly_max(a, b):
        vals = [1.0, abs(1.0 + a * z_span + b * z_span * z_span)]
        if b != 0.0:
            zv = -a / (2.0 * b)
            if 0.0 < zv < z_span:
                vals.append(abs(1.0 + a * zv + b * zv * zv))
        return max(vals)

    loss = 0.0
    for bore in bores:
        if bore.get("kind") == "torus":
            ra = float(bore["bend"]["radius"]) / float(bore["radius"])
            loss = max(loss, 2 * math.log10(ra) + math.log10(1 / theta_c) + 2)
        elif bore.get("kind") == "funnel":
            r0 = float(bore["radius"])
            cr = math.hypot(float(bore["center"][0]), float(bore["center"][1]))
            gmax = poly_max(float(bore["g"][0]), float(bore["g"][1]))
            fmax = poly_max(float(bore["f"][0]), float(bore["f"][1]))
            s = max(cr * gmax, r0 * fmax)
            loss = max(loss, 2 * math.log10(max(s / r0, 1.0)) + 2)
    return math.ceil(loss)


def _precision_target(raw, p: int, bores, theta_c: float, z_span: float = 0.0):
    """Certified digits for the hit cross-checks (stage-9 tolerance 1e-target).

    Explicit yaml value, or the default max(4, ceiling) with
    ceiling = p - 2 guard - _conditioning_loss(bores). A target above the
    ceiling is unreachable by any method at this precision, so it warns and
    the run proceeds, reporting the shortfall. Returns (target, auto, loss).
    """
    loss = _conditioning_loss(bores, theta_c, z_span)
    ceiling = p - 2 - loss
    target = int(raw) if raw is not None else max(4, ceiling)
    if target < 1:
        raise ValueError("precision_target must be >= 1")
    if target > ceiling:
        warnings.warn(
            f"precision_target {target} exceeds the certifiable ceiling "
            f"{ceiling} (precision {p} - 2 guard - {loss} wall conditioning): "
            "stage-9 matches will undershoot; raise precision or lower the "
            "target")
    return target, raw is None, loss


class CapillaryCfg:
    def __init__(self, raw: dict, base_screen: dict, N: NumberContext):
        self.z0 = N(raw["z0"], label="capillary z0")
        self.z1 = N(raw["z1"], label="capillary z1")
        self.bores = [_bore(b, N, i) for i, b in enumerate(raw["bores"])]
        self.source = _required_source(raw.get("source"), "capillary", N)
        base = _merge(base_screen, raw.get("screen", {}))
        self.screen = ScreenCfg(base, N)
        # straight-flight invariant: source.z < z0 < z1 <= screen.z
        if not float(self.source.position[2]) < float(self.z0) < float(self.z1):
            raise ValueError(
                f"capillary: source z = {float(self.source.position[2])}, "
                f"z0 = {float(self.z0)}, z1 = {float(self.z1)} violate "
                "source.z < z0 < z1")
        if float(self.screen.z) < float(self.z1):
            raise ValueError(f"capillary screen: z = {float(self.screen.z)} "
                             f"is inside the optic (z1 = {float(self.z1)})")
        # extra screens (stages 11, 14): re-binned from the same trace, each merged
        # onto the main capillary screen; must sit past the exit (straight flight)
        self.screens = [ScreenCfg(_merge(base, s), N) for s in raw.get("screens", ())]
        for i, s in enumerate(self.screens):
            if float(s.z) < float(self.z1):
                raise ValueError(f"capillary screens[{i}]: z = {float(s.z)} "
                                 f"is inside the optic (z1 = {float(self.z1)})")

    @property
    def all_screens(self) -> list[ScreenCfg]:
        """Main screen followed by extra screens in configured order."""
        return [self.screen, *self.screens]


class Config:
    def __init__(self, raw: dict, yaml_file: str | None = None):
        if raw is None:
            raw = {}
        elif not isinstance(raw, dict):
            raise ValueError("config must be a mapping")
        if "lloyd" in raw:
            raise ValueError("lloyd was removed together with stages 4 and 5")
        if "source" in raw:
            raise ValueError(
                "top-level source was removed; configure free.source and/or "
                "capillary.source explicitly"
            )
        if "flag_thresholds" in raw:
            raise ValueError(
                "top-level flag_thresholds is not supported; use "
                "stage14.flag_thresholds"
            )
        trace = raw.get("trace")
        if isinstance(trace, dict) and "engine_method" in trace:
            raise ValueError(
                "trace.engine_method was removed; set engine_method on each "
                "`surface:` bore"
            )
        base_raw = {k: v for k, v in raw.items()
                    if k not in ("free", "capillary")}
        cfg = _merge(DEFAULTS, base_raw)
        for scene, defaults in (("free", FREE_DEFAULTS),
                                ("capillary", CAPILLARY_DEFAULTS)):
            if scene not in raw:
                continue
            if not isinstance(raw[scene], dict):
                raise ValueError(f"{scene} must be a mapping")
            cfg[scene] = _merge(defaults, raw[scene])
        self.raw = cfg
        self.yaml_file = yaml_file
        p = int(cfg["precision"])
        self.precision = p
        self.numbers = N = NumberContext(p)
        self.seed = int(cfg["seed"])
        self.energy_kev = N(cfg["energy_kev"], label="energy_kev")
        self.spectrum = cfg["spectrum"]
        mat = str(cfg["material"])
        if mat not in MATERIALS:
            raise ValueError(f"unknown material: {mat!r}; "
                             f"available {sorted(MATERIALS)}")
        self.material = MATERIALS[mat]
        self.screen = ScreenCfg(cfg["screen"], N)
        free = cfg.get("free")
        self.free_source = (_required_source(free.get("source"), "free", N)
                            if free is not None else None)
        self.free_screen = (ScreenCfg(_merge(cfg["screen"], free.get("screen", {})), N)
                            if free is not None else None)
        capillary = cfg.get("capillary")
        self.capillary = (CapillaryCfg(capillary, cfg["screen"], N)
                          if capillary is not None else None)
        # theta_c of the hardest spectral line (theta_c ~ 1/E): the smallest
        # critical angle bounds the grazing term of the conditioning loss
        e_max = max((ln.e_kev for ln in spectral_lines(cfg["spectrum"], self.energy_kev)),
                    key=float)
        theta_c = self.material.critical_angle(e_max)
        (self.precision_target, self.precision_target_auto,
         self.precision_target_loss) = _precision_target(
            cfg["precision_target"], p,
            self.capillary.bores if self.capillary else [], theta_c,
            float(self.capillary.z1 - self.capillary.z0)
            if self.capillary else 0.0)
        self.max_bounces = int(cfg["trace"]["max_bounces"])
        self.amplitude_min = float(cfg["trace"]["amplitude_min"])
        self.lean_rays = bool(cfg["trace"]["lean_rays"])
        if ("per_line_fresnel" in (raw or {}).get("spectrum", {})
                and cfg["spectrum"]["mode"] == "monochromatic"):
            raise ValueError("spectrum: per_line_fresnel has no effect in "
                             "monochromatic mode; remove it")
        # The option only applies to multi-line spectra. Keeping its default
        # implicit lets a fully merged config be loaded again without looking
        # like the user explicitly enabled it for monochromatic mode.
        self.per_line_fresnel = bool(
            cfg["spectrum"].get("per_line_fresnel", True))
        self.schematic_rays = int(cfg["schematic"]["n_rays"])
        self.validate_rays = int(cfg["validate"]["n_rays"])
        if self.validate_rays < 1:
            raise ValueError("validate: n_rays must be at least 1")
        vm = cfg["validate"].get("methods")
        if (not isinstance(vm, list) or not vm
                or not all(isinstance(m, str) for m in vm)):
            raise ValueError(
                "validate: requires methods, a non-empty list of method "
                f"names from {[m.value for m in HitMethod]}")
        if len(set(vm)) != len(vm):
            raise ValueError("validate: methods must not contain duplicates")
        self.validate_methods = tuple(HitMethod(m) for m in vm)
        self.validate_reference = HitMethod(str(cfg["validate"]["reference"]))
        if self.validate_reference in self.validate_methods:
            raise ValueError("validate: reference must not be among methods")
        for m in (*self.validate_methods, self.validate_reference):
            if m not in (HitMethod.CPP_CLOSED_FORM, HitMethod.PYTHON_CLOSED_FORM):
                get_backend(m)  # backend registry stays authoritative
        stage14 = cfg.get("stage14")
        if not isinstance(stage14, dict):
            raise ValueError("stage14 must be a mapping")
        stage14_unknown = stage14.keys() - {"flag_thresholds"}
        if stage14_unknown:
            raise ValueError(
                f"stage14 has unknown keys {sorted(stage14_unknown)}"
            )
        thresholds = stage14.get("flag_thresholds")
        if not isinstance(thresholds, dict):
            raise ValueError("stage14.flag_thresholds must be a mapping")
        sigma_keys = ("ic_n_sigma", "ref_ic_n_sigma", "w_n_sigma")
        keys = sigma_keys + ("min_coherent_fraction",)
        required = set(keys)
        missing = required - thresholds.keys()
        unknown = thresholds.keys() - required
        if missing or unknown:
            detail = []
            if missing:
                detail.append(f"missing {sorted(missing)}")
            if unknown:
                detail.append(f"unknown {sorted(unknown)}")
            raise ValueError("stage14.flag_thresholds: " + "; ".join(detail))
        for key in keys:
            value = thresholds[key]
            if (not isinstance(value, (int, float))
                    or isinstance(value, bool)):
                raise ValueError(
                    f"stage14.flag_thresholds.{key} must be a number"
                )
        self.stage14_flag_thresholds = {
            key: float(thresholds[key]) for key in keys
        }
        for key in sigma_keys:
            value = self.stage14_flag_thresholds[key]
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(
                    f"stage14.flag_thresholds.{key} must be finite and > 0"
                )
        fraction = self.stage14_flag_thresholds["min_coherent_fraction"]
        if not math.isfinite(fraction) or not 0.0 < fraction <= 1.0:
            raise ValueError(
                "stage14.flag_thresholds.min_coherent_fraction must be finite and in (0, 1]"
            )

    def validate_wave_estimator(self) -> dict:
        """Stage-16-only checks; returns the `wave_estimator` section merged with WAVE_DEFAULTS."""
        raw = self.raw.get("wave_estimator")
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError("wave_estimator must be a mapping")
        unknown = raw.keys() - WAVE_DEFAULTS.keys()
        if unknown:
            raise ValueError(f"wave_estimator has unknown keys {sorted(unknown)}")
        w = _merge(WAVE_DEFAULTS, raw)

        def num(key, lo=None, hi=None, integer=False, optional=False, strict=False):
            v = w[key]
            if v is None and optional:
                return None
            if integer:
                ok = isinstance(v, int) and not isinstance(v, bool)
            else:
                ok = (isinstance(v, (int, float)) and not isinstance(v, bool)
                      and math.isfinite(v))
            if ok and lo is not None:
                ok = v > lo if strict else v >= lo
            if ok and hi is not None:
                ok = v <= hi
            if not ok:
                raise ValueError(f"wave_estimator.{key}: invalid value {v!r}")
            return v if integer else float(v)

        for key, choices in (("provider", ("auto", "uisk", "images", "march", "fb", "free")),
                             ("observable", ("coherent_cell", "point")),
                             ("source_mode", ("quadrature", "recorded_origins")),
                             ("fb_wall", ("dir-ell", "dir-ell-real", "exact-roots", "effective-radius")),
                             ("fb_integrator", ("cf4", "split-step")),
                             ("fb_grid_dtype", ("complex64", "complex128"))):
            if w[key] not in choices:
                raise ValueError(
                    f"wave_estimator.{key}: expected one of {choices}, got {w[key]!r}")
        w["target_error"] = num("target_error", lo=0.0, strict=True)
        w["source_nodes"] = num("source_nodes", lo=1, integer=True)
        w["grid_dx"] = num("grid_dx", lo=0.0, strict=True, optional=True)
        w["angle_margin"] = num("angle_margin", lo=1.0)
        w["pad"] = num("pad", lo=0.0)
        w["max_bounces"] = num("max_bounces", lo=0, integer=True)
        w["mask_supersample"] = num("mask_supersample", lo=1, integer=True)
        w["pixel_subsamples"] = num("pixel_subsamples", lo=1, integer=True)
        w["intensity_floor"] = num("intensity_floor", lo=0.0, hi=1.0)
        w["workers"] = num("workers", lo=1, integer=True, optional=True)
        w["cache_gb"] = num("cache_gb", lo=0.0)
        w["fb_jmax"] = num("fb_jmax", lo=8, integer=True, optional=True)
        w["fb_theta_cut"] = num("fb_theta_cut", lo=0.0, strict=True)
        w["fb_chebyshev_tol"] = num("fb_chebyshev_tol", lo=0.0, strict=True)
        w["fb_dr"] = num("fb_dr", lo=0.0, strict=True)
        w["fb_angle_margin"] = num("fb_angle_margin", lo=1.0)
        w["fb_lattice_half"] = num("fb_lattice_half", lo=0.0, strict=True, optional=True)
        w["fb_jobs"] = num("fb_jobs", lo=1, integer=True)
        if w["fb_per_bore_maps"] is not None and not isinstance(w["fb_per_bore_maps"], bool):
            raise ValueError(f"wave_estimator.fb_per_bore_maps: expected true, false or null, got {w['fb_per_bore_maps']!r}")
        if not isinstance(w["fb_wall_cut"], bool):
            raise ValueError(f"wave_estimator.fb_wall_cut: expected true or false, got {w['fb_wall_cut']!r}")
        for key in ("dump_field", "hard_wall"):
            if not isinstance(w[key], bool):
                raise ValueError(f"wave_estimator.{key}: expected true or false, got {w[key]!r}")
        w["images"] = num("images", lo=0, integer=True, optional=True)
        w["fb_dz"] = num("fb_dz", lo=0.0, strict=True)
        w["fb_figure"] = _fb_figure(w["fb_figure"])
        w["fb_figure_noise"] = _fb_figure_noise(w["fb_figure_noise"])
        ff = w["far_field"]
        if ff is not None:
            if not isinstance(ff, dict) or set(ff) - {"theta_max", "pad", "n_theta", "n_phi", "ring"} or "theta_max" not in ff:
                raise ValueError("wave_estimator.far_field: expected {theta_max, pad} or {theta_max, n_theta, n_phi, ring}")
            tm, pad = ff["theta_max"], ff.get("pad", 2048)
            if (not isinstance(tm, (int, float)) or isinstance(tm, bool) or not tm > 0.0
                    or not isinstance(pad, int) or isinstance(pad, bool) or pad < 64):
                raise ValueError("wave_estimator.far_field: theta_max > 0 [rad], pad >= 64")
            nt, nphi, ring = ff.get("n_theta"), ff.get("n_phi"), ff.get("ring")
            for key, v in (("n_theta", nt), ("n_phi", nphi)):
                if v is not None and (not isinstance(v, int) or isinstance(v, bool) or v < 8):
                    raise ValueError(f"wave_estimator.far_field.{key}: an integer >= 8")
            if ring is not None:
                if (not isinstance(ring, (list, tuple)) or len(ring) != 2
                        or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in ring)
                        or not 0.0 <= ring[0] < ring[1] <= tm):
                    raise ValueError("wave_estimator.far_field.ring: [lo, hi] with 0 <= lo < hi <= theta_max [rad]")
                ring = [float(ring[0]), float(ring[1])]
            w["far_field"] = {"theta_max": float(tm), "pad": int(pad)}
            w["far_field"].update({key: v for key, v in (("n_theta", nt), ("n_phi", nphi), ("ring", ring)) if v is not None})
        mc = w["march"]
        if w["provider"] == "march" and mc is None:
            raise ValueError("wave_estimator.march: provider march needs the march section {dz, box, ...}")
        if mc is not None:
            from .stages.wave.providers.march import DEFECT_KEYS, WALLS
            if not isinstance(mc, dict) or set(mc) - {"dx", "dz", "box", "sponge", "defects"} or "dz" not in mc:
                raise ValueError("wave_estimator.march: expected {dx, dz, box, sponge, defects}")
            out = {"dx": mc.get("dx"), "dz": mc["dz"], "box": mc.get("box", 2.0e-7),
                   "sponge": mc.get("sponge", 1.0e-7), "defects": mc.get("defects") or []}
            for key in ("dx", "dz", "box", "sponge"):
                v = out[key]
                if v is None and key == "dx":
                    continue
                if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or v < 0.0 \
                        or (v == 0.0 and key in ("dz", "box")):
                    raise ValueError(f"wave_estimator.march.{key}: invalid value {v!r}")
                out[key] = float(v)
            if not isinstance(out["defects"], list):
                raise ValueError("wave_estimator.march.defects: expected a list")
            for d in out["defects"]:
                if not isinstance(d, dict) or d.get("type") not in DEFECT_KEYS or set(d) - DEFECT_KEYS[d["type"]] - {"type"}:
                    raise ValueError(f"wave_estimator.march.defects: bad entry {d!r}; types {sorted(DEFECT_KEYS)}")
                t = d["type"]
                need = {"roughness": {"sigma", "lc", "seed"}, "step": {"z", "dw"}, "taper": {"dw"}, "slope": {"deg"},
                        "rounded": {"rc"}, "ellipse": {"ratio"}, "ovality": {"amp"}, "drift": {"dxy"}}[t]
                if not need <= set(d):
                    raise ValueError(f"wave_estimator.march.defects: {t} needs {sorted(need)}")
                if t == "roughness" and any(wl not in WALLS for wl in d.get("walls") or []):
                    raise ValueError(f"wave_estimator.march.defects: roughness walls must be among {WALLS}")
                for key in ("dw", "dxy"):
                    if key in d and (not isinstance(d[key], (list, tuple)) or len(d[key]) != 2):
                        raise ValueError(f"wave_estimator.march.defects: {key} takes two numbers")
            w["march"] = out
        spot = w["entrance_spot"]
        if spot is not None:
            if (not isinstance(spot, dict) or set(spot) - {"center", "fwhm", "tilt", "focus"}
                    or not {"center", "fwhm"} <= set(spot)):
                raise ValueError("wave_estimator.entrance_spot: expected {center: [x, y], fwhm, tilt: [tx, ty], focus}")
            c, t = list(spot["center"]), list(spot.get("tilt", [0.0, 0.0]))
            focus = spot.get("focus", 0.0)
            if (len(c) != 2 or len(t) != 2 or not float(spot["fwhm"]) > 0.0
                    or not isinstance(focus, (int, float)) or isinstance(focus, bool) or not math.isfinite(focus)):
                raise ValueError("wave_estimator.entrance_spot: center and tilt take two numbers, fwhm > 0, focus finite")
            w["entrance_spot"] = {"center": [float(c[0]), float(c[1])], "fwhm": float(spot["fwhm"]),
                                  "tilt": [float(t[0]), float(t[1])]}
            if focus:
                w["entrance_spot"]["focus"] = float(focus)
        self.wave = w
        return w

    def validate_wave_packet(self) -> dict:
        """Stage-20-only checks; returns the `wave_packet` section merged with PACKET_DEFAULTS."""
        raw = self.raw.get("wave_packet")
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError("wave_packet must be a mapping")
        unknown = raw.keys() - PACKET_DEFAULTS.keys()
        if unknown:
            raise ValueError(f"wave_packet has unknown keys {sorted(unknown)}")
        w = _merge(PACKET_DEFAULTS, raw)
        if w["loss"] not in ("boundary", "diagonal"):
            raise ValueError(f"wave_packet.loss: expected boundary or diagonal, got {w['loss']!r}")
        for key, lo, strict, optional in (("z_step", 0.0, True, True), ("z_max", 0.0, True, True), ("slice_pixel", 0.0, True, False),
                                          ("carpet_pixel", 0.0, True, False), ("dephasing_from", 0.0, False, False)):
            v = w[key]
            if v is None and optional:
                continue
            if not _finite(v) or (v <= lo if strict else v < lo) or (key == "dephasing_from" and v >= 1.0):
                raise ValueError(f"wave_packet.{key}: invalid value {v!r}")
            w[key] = float(v)
        for key in ("slices", "far_field_at"):
            v = w[key]
            if not isinstance(v, (list, tuple)) or not all(_finite(z) and z >= 0.0 for z in v):
                raise ValueError(f"wave_packet.{key}: expected a list of finite z >= 0 [m], got {v!r}")
            w[key] = sorted(float(z) for z in v)
        self.packet = w
        return w


def load(path_or_dict: str | os.PathLike | dict, config=Config) -> Config:
    """Build `config` (Config or a subclass) from a YAML file path or an already-parsed dict."""
    if isinstance(path_or_dict, dict):
        return config(path_or_dict)
    import yaml
    path = os.fspath(path_or_dict)
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return config({} if raw is None else raw,
                  yaml_file=os.path.basename(path))

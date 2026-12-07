"""The config sections of the experimental stages: sketch (8), beamlet (11), b5_estimator (17)
and b9_estimator (18)."""

import math

from ..config import Config, _merge

DEFAULTS = {
    # stage 8: number of sketch probe vectors (r ~ n99 modes, see methods §8)
    "sketch": {"rank": 96},
    # stage 11: beamlet launch waists [m] and deposit window radius in beam
    # widths. w0 is the waist along y, w0_t along x: null = isotropic (= w0),
    # "auto" = the scene's Fresnel scale sqrt(lam*L/pi) of the
    # source->screen flight, or an explicit number. waist_z [m]: the launch
    # beam's free-space waist lies waist_z - z_source along the ray past the
    # source (the plane z = waist_z when walls before it are flat), null = at
    # the source. self_pairs: "keep" (honest |E|^2) or "subtract" (ray
    # self-pairs off, U-statistic n/(n-1)).
    "beamlet": {"w0": 5.0e-7, "w0_t": None, "window_sigmas": 3.0,
                "self_pairs": "keep"},
}

B5_DEFAULTS = {
    "provider": "archive_phase",
    "patch_space": "entrance",
    "charts": "adaptive",
    "max_modes": 4,
    "rays_per_mode": 20000,
    "degree": 4,
    "neighbors": 96,
    "min_neighbors": 48,
    "patches_per_family": 4,
    "phase_tolerance": 0.05,
    "max_condition": 1.0e8,
    "screen_index": 0,             # primary screen, then capillary.screens
    "seed": 17,
    "widths_m": [1.0e-6],
    "map_stride": 4,
    "map_jobs": 1,
    "map_ray_budgets": [],
    "map_snapshots": [],
    "branch": "maslov",            # archive_canonical prefactor root: maslov | continuous (exact caustics kept)
    "exit_propagation": False,     # windows on the capillary exit plane, propagated exactly to the screen
}

B9_DEFAULTS = {
    "provider": "archive_contour",
    "carrier_groups": 0,
    "field_representation": "contour_p1",
    "phase_degree": 2,
    "triangle_quadrature_order": 8,
    "max_quadrature_nodes_per_batch": 500000,
    "phase_backend": "type3",
    "receiver_channels_per_batch": 4,
    "quadrature_safety": 1.5,
    "quadrature_max_order": 512,
    "cylinder_retrace": None,
    "adaptive_retrace": None,
    "curved_retrace": None,
    "max_missing_area_fraction": None,
    "amplitude_mode": "point_jacobian",
    "mode_start": 0,
    "max_modes": 4,
    "rays_per_mode": 20000,
    "screen_index": 0,
    "map_stride": 4,
    "map_jobs": 1,
    "map_ray_budgets": [],
    "map_snapshots": [],
    "phase_subdivisions": [1, 2],
    "edge_order": 8,
    "pixel_order": 4,
    "nufft_eps": 1.0e-9,
    "nufft_threads": 1,
    "max_triangles_per_batch": 40000,
    "holdout_stride": 5,
    "determinant_floor": 1.0e-10,
}

# stage 16 (`wave_estimator`): merged lazily by ExperimentalConfig.validate_wave_estimator(),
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

# stage 20 (`wave_packet`): merged lazily by ExperimentalConfig.validate_wave_packet(); the basis, the wall model, the bore figure and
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


class ExperimentalConfig(Config):
    def __init__(self, raw: dict, yaml_file: str | None = None):
        super().__init__(raw, yaml_file)
        cfg = self.raw = _merge(DEFAULTS, self.raw)
        self.sketch_rank = int(cfg["sketch"]["rank"])
        self.beamlet_w0 = float(cfg["beamlet"]["w0"])
        w0t = cfg["beamlet"].get("w0_t")
        if not (w0t is None or w0t == "auto" or isinstance(w0t, (int, float))):
            raise ValueError(f"beamlet w0_t: null, \"auto\" or a number, got {w0t!r}")
        self.beamlet_w0_t = float(w0t) if isinstance(w0t, (int, float)) else w0t
        self.beamlet_ns = float(cfg["beamlet"]["window_sigmas"])
        self.beamlet_waist_z = cfg["beamlet"].get("waist_z")
        self.beamlet_self_pairs = str(cfg["beamlet"].get("self_pairs", "keep"))

    def validate_beamlet(self):
        """Stage-11-only checks; other stages retain the legacy YAML parser."""
        def finite(v):
            return (isinstance(v, (int, float)) and not isinstance(v, bool)
                    and math.isfinite(v))

        beamlet = self.raw["beamlet"]
        w0, w0t, wz = beamlet["w0"], beamlet.get("w0_t"), beamlet.get("waist_z")
        if not (finite(w0) and w0 > 0):
            raise ValueError(f"beamlet w0: a positive number, got {w0!r}")
        if not (w0t is None or w0t == "auto" or finite(w0t) and w0t > 0):
            raise ValueError(f"beamlet w0_t: null, \"auto\" or a positive number, got {w0t!r}")
        if not (wz is None or finite(wz)):
            raise ValueError(f"beamlet waist_z: null or a number, got {wz!r}")
        self.beamlet_waist_z = None if wz is None else float(wz)
        sp = beamlet.get("self_pairs", "keep")
        if sp not in ("keep", "subtract"):
            raise ValueError(f"beamlet self_pairs: \"keep\" or \"subtract\", got {sp!r}")
        if sp == "subtract":
            for src in (getattr(self.capillary, "source", None), getattr(self, "free_source", None)):
                if src is not None and src.n_rays < 2:
                    raise ValueError("beamlet self_pairs: subtract pairs distinct rays — needs at least "
                                     f"two rays per mode, the source has {src.n_rays}")
        self.beamlet_self_pairs = sp

    def validate_b5_estimator(self) -> dict:
        """Stage-17-only contract for experimental archive phase-operator validation."""
        raw = self.raw.get("b5_estimator")
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError("b5_estimator must be a mapping")
        unknown = raw.keys() - B5_DEFAULTS.keys()
        if unknown:
            raise ValueError(f"b5_estimator has unknown keys {sorted(unknown)}")
        b5 = _merge(B5_DEFAULTS, raw)
        for key, choices in (("provider", ("archive_phase", "archive_canonical")),
                             ("patch_space", ("entrance", "screen")),
                             ("charts", ("screen", "adaptive")),
                             ("branch", ("maslov", "continuous"))):
            if b5[key] not in choices:
                raise ValueError(f"b5_estimator.{key}: expected one of {choices}")
        for key, minimum in (("max_modes", 1), ("rays_per_mode", 1), ("degree", 2),
                             ("neighbors", 24), ("min_neighbors", 24),
                               ("patches_per_family", 1), ("screen_index", 0), ("seed", 0),
                               ("map_stride", 1), ("map_jobs", 1)):
            value = b5[key]
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"b5_estimator.{key}: expected an integer >= {minimum}")
        if b5["degree"] > 5:
            raise ValueError("b5_estimator.degree must be from 2 through 5")
        if not isinstance(b5["exit_propagation"], bool):
            raise ValueError("b5_estimator.exit_propagation must be true or false")
        if b5["min_neighbors"] > b5["neighbors"]:
            raise ValueError("b5_estimator.min_neighbors must not exceed neighbors")
        widths = b5["widths_m"]
        if (not isinstance(widths, list) or not widths or any(
                isinstance(v, bool) or not isinstance(v, (float, int))
                or not math.isfinite(v) or v <= 0 for v in widths)):
            raise ValueError("b5_estimator.widths_m must contain finite positive widths")
        if len(set(widths)) != len(widths):
            raise ValueError("b5_estimator.widths_m must not contain duplicates")
        for key, limit in (("map_ray_budgets", b5["rays_per_mode"]),
                           ("map_snapshots", b5["max_modes"])):
            values = b5[key]
            if (not isinstance(values, list) or any(isinstance(v, bool) or not isinstance(v, int)
                    or v < 1 or v > limit for v in values) or len(set(values)) != len(values)):
                raise ValueError(f"b5_estimator.{key}: invalid unique positive integer list")
        for key in ("phase_tolerance", "max_condition"):
            value = b5[key]
            if (not isinstance(value, (int, float)) or isinstance(value, bool)
                    or not math.isfinite(value) or value <= 0.0):
                raise ValueError(f"b5_estimator.{key}: expected a finite positive number")
            b5[key] = float(value)
        self.b5 = b5
        return b5

    def validate_b9_estimator(self) -> dict:
        """Stage-18-only options for experimental archive contour maps."""
        raw = self.raw.get("b9_estimator")
        if raw is None:
            raw = {}
        if not isinstance(raw, dict):
            raise ValueError("b9_estimator must be a mapping")
        unknown = raw.keys() - B9_DEFAULTS.keys()
        if unknown:
            raise ValueError(f"b9_estimator has unknown keys {sorted(unknown)}")
        b9 = _merge(B9_DEFAULTS, raw)
        if b9["provider"] != "archive_contour":
            raise ValueError("b9_estimator.provider: expected archive_contour")
        if b9["amplitude_mode"] not in ("point_jacobian", "tube_flux", "shared_flux"):
            raise ValueError("b9_estimator.amplitude_mode: expected point_jacobian, tube_flux or shared_flux")
        if b9["field_representation"] not in ("contour_p1", "phase_quadrature", "curved_tubes"):
            raise ValueError("b9_estimator.field_representation: expected contour_p1, phase_quadrature or curved_tubes")
        if b9["phase_backend"] not in ("type3", "regular", "regular_mixed"):
            raise ValueError("b9_estimator.phase_backend: expected type3, regular or regular_mixed")
        if b9["phase_backend"] != "type3" and b9["field_representation"] not in ("phase_quadrature", "curved_tubes"):
            raise ValueError("b9_estimator.phase_backend=regular/regular_mixed requires phase_quadrature")
        for key, minimum in (("mode_start", 0), ("max_modes", 1), ("rays_per_mode", 3),
                             ("screen_index", 0), ("map_stride", 1), ("map_jobs", 1),
                             ("edge_order", 2), ("pixel_order", 1), ("nufft_threads", 1),
                             ("max_triangles_per_batch", 1), ("carrier_groups", 0),
                             ("phase_degree", 1), ("triangle_quadrature_order", 2),
                             ("max_quadrature_nodes_per_batch", 1),
                             ("receiver_channels_per_batch", 1),
                             ("quadrature_max_order", 2),
                             ("holdout_stride", 0)):
            value = b9[key]
            if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
                raise ValueError(f"b9_estimator.{key}: expected an integer >= {minimum}")
        if b9["holdout_stride"] == 1:
            raise ValueError("b9_estimator.holdout_stride: expected 0 or an integer >= 2")
        for key, limit in (("map_ray_budgets", b9["rays_per_mode"]),
                           ("map_snapshots", b9["max_modes"]), ("phase_subdivisions", None)):
            values = b9[key]
            if (not isinstance(values, list)
                    or (key == "phase_subdivisions" and not values)
                    or any(isinstance(v, bool) or not isinstance(v, int)
                           or v < (3 if key == "map_ray_budgets" else 1)
                           or (limit is not None and v > limit) for v in values)
                    or len(set(values)) != len(values)):
                raise ValueError(f"b9_estimator.{key}: invalid unique positive integer list")
        for key in ("nufft_eps", "determinant_floor"):
            value = b9[key]
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < 0):
                raise ValueError(f"b9_estimator.{key}: expected a finite non-negative number")
            b9[key] = float(value)
        if not 0 < b9["nufft_eps"] < 1:
            raise ValueError("b9_estimator.nufft_eps: expected a number strictly between 0 and 1")
        if b9["phase_degree"] not in (1, 2):
            raise ValueError("b9_estimator.phase_degree: expected 1 or 2")
        safety = b9["quadrature_safety"]
        if (isinstance(safety, bool) or not isinstance(safety, (int, float))
                or not math.isfinite(safety) or safety <= 0):
            raise ValueError("b9_estimator.quadrature_safety: expected a finite positive number")
        b9["quadrature_safety"] = float(safety)
        if b9["phase_backend"] == "regular_mixed" and b9["quadrature_max_order"] < b9["triangle_quadrature_order"]:
            raise ValueError("b9_estimator.quadrature_max_order must be at least triangle_quadrature_order")
        if b9["field_representation"] in ("phase_quadrature", "curved_tubes"):
            if b9["carrier_groups"] or b9["phase_subdivisions"] != [1]:
                raise ValueError("b9_estimator.phase_quadrature requires carrier_groups=0 and phase_subdivisions=[1]")
            if b9["max_quadrature_nodes_per_batch"] < b9["triangle_quadrature_order"]**2:
                raise ValueError("b9_estimator.max_quadrature_nodes_per_batch must fit one triangle rule")
        retrace = b9["cylinder_retrace"]
        if retrace is not None:
            defaults = dict(bores=[], angles=256, inner_rings=16, outer_rings=8,
                            boundary_relative_gap=1e-6, entrance_relative_inset=2e-6, precision=64)
            if not isinstance(retrace, dict) or retrace.keys()-defaults.keys():
                raise ValueError("b9_estimator.cylinder_retrace: invalid mapping or unknown keys")
            retrace = {**defaults, **retrace}
            ids = retrace["bores"]
            if (not isinstance(ids, list) or not ids
                    or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in ids)
                    or len(set(ids)) != len(ids)):
                raise ValueError("b9_estimator.cylinder_retrace.bores: expected unique nonnegative indices")
            for key, minimum in (("angles", 8), ("inner_rings", 1), ("outer_rings", 1), ("precision", 32)):
                value = retrace[key]
                if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                    raise ValueError(f"b9_estimator.cylinder_retrace.{key}: expected integer >= {minimum}")
            for key in ("boundary_relative_gap", "entrance_relative_inset"):
                value = retrace[key]
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value) or not 0 < value < .01):
                    raise ValueError(f"b9_estimator.cylinder_retrace.{key}: expected 0 < value < 0.01")
                retrace[key] = float(value)
            b9["cylinder_retrace"] = retrace
        adaptive = b9["adaptive_retrace"]
        if adaptive is not None:
            if b9["field_representation"] != "phase_quadrature" or b9["phase_degree"] != 2:
                raise ValueError("b9_estimator.adaptive_retrace requires phase_quadrature with phase_degree=2; its probes test that phase model")
            defaults = dict(bores=[], angles=128, radial_rings=4, max_depth=16, max_nodes=12000,
                            phase_tolerance_rad=.05, amplitude_relative_tolerance=.05,
                            fresnel_relative_tolerance=.05, geometry_relative_tolerance=.002,
                            flux_relative_tolerance=.05,
                            precision=64, entrance_relative_inset=2e-6)
            if not isinstance(adaptive, dict) or adaptive.keys()-defaults.keys():
                raise ValueError("b9_estimator.adaptive_retrace: invalid mapping or unknown keys")
            adaptive = {**defaults, **adaptive}
            ids = adaptive["bores"]
            if (not isinstance(ids, list) or not ids
                    or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in ids)
                    or len(set(ids)) != len(ids)):
                raise ValueError("b9_estimator.adaptive_retrace.bores: expected unique nonnegative indices")
            if set(ids) & set((b9["cylinder_retrace"] or {}).get("bores", [])):
                raise ValueError("b9_estimator: adaptive_retrace and cylinder_retrace bore sets must be disjoint")
            for key, minimum in (("angles", 8), ("radial_rings", 1), ("max_depth", 1),
                                 ("max_nodes", 7), ("precision", 32)):
                value = adaptive[key]
                if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                    raise ValueError(f"b9_estimator.adaptive_retrace.{key}: expected integer >= {minimum}")
            for key in ("phase_tolerance_rad", "amplitude_relative_tolerance", "fresnel_relative_tolerance",
                          "geometry_relative_tolerance", "flux_relative_tolerance", "entrance_relative_inset"):
                value = adaptive[key]
                if (isinstance(value, bool) or not isinstance(value, (int, float))
                        or not math.isfinite(value) or value <= 0):
                    raise ValueError(f"b9_estimator.adaptive_retrace.{key}: expected finite positive number")
                adaptive[key] = float(value)
            if adaptive["entrance_relative_inset"] >= .01:
                raise ValueError("b9_estimator.adaptive_retrace.entrance_relative_inset: expected < 0.01")
            b9["adaptive_retrace"] = adaptive
        curved = b9["curved_retrace"]
        if (curved is not None) != (b9["field_representation"] == "curved_tubes"):
            raise ValueError("b9_estimator.curved_retrace requires field_representation=curved_tubes and vice versa")
        if curved is not None:
            if b9["phase_degree"] != 2 or b9["phase_backend"] != "regular_mixed" or b9["amplitude_mode"] != "point_jacobian":
                raise ValueError("b9_estimator.curved_tubes requires phase_degree=2, phase_backend=regular_mixed and amplitude_mode=point_jacobian")
            if adaptive is not None:
                raise ValueError("b9_estimator.curved_retrace and adaptive_retrace cannot be combined")
            defaults = dict(bores=[], angles=128, radial_rings=4, max_depth=16, max_nodes=20000,
                phase_tolerance_rad=.05, density_relative_tolerance=.02, geometry_phase_tolerance_rad=.05,
                fresnel_relative_tolerance=.05, precision=64, entrance_relative_inset=2e-6,
                residual_batches=0, residual_seed=0)
            if not isinstance(curved, dict) or curved.keys()-defaults.keys():
                raise ValueError("b9_estimator.curved_retrace: invalid mapping or unknown keys")
            curved = {**defaults, **curved}
            ids = curved["bores"]
            if (not isinstance(ids, list) or not ids
                    or any(isinstance(i, bool) or not isinstance(i, int) or i < 0 for i in ids)
                    or len(ids) != len(set(ids))):
                raise ValueError("b9_estimator.curved_retrace.bores: expected unique nonnegative indices")
            if set(ids) & set((b9["cylinder_retrace"] or {}).get("bores", [])):
                raise ValueError("b9_estimator: curved_retrace and cylinder_retrace bore sets must be disjoint")
            for key, minimum in (("angles", 8), ("radial_rings", 1), ("max_depth", 1), ("max_nodes", 10), ("precision", 32)):
                value = curved[key]
                if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                    raise ValueError(f"b9_estimator.curved_retrace.{key}: expected integer >= {minimum}")
            for key in ("phase_tolerance_rad", "density_relative_tolerance", "geometry_phase_tolerance_rad",
                        "fresnel_relative_tolerance", "entrance_relative_inset"):
                value = curved[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"b9_estimator.curved_retrace.{key}: expected finite positive number")
                curved[key] = float(value)
            if curved["entrance_relative_inset"] >= .01:
                raise ValueError("b9_estimator.curved_retrace.entrance_relative_inset: expected < 0.01")
            for key in ("residual_batches", "residual_seed"):
                value = curved[key]
                if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                    raise ValueError(f"b9_estimator.curved_retrace.{key}: expected integer >= 0")
            if curved["residual_batches"] == 1:
                raise ValueError("b9_estimator.curved_retrace.residual_batches: expected 0 or at least 2 batches")
            b9["curved_retrace"] = curved
        missing = b9["max_missing_area_fraction"]
        if missing is not None:
            if (isinstance(missing, bool) or not isinstance(missing, (int, float))
                    or not math.isfinite(missing) or not 0 <= missing < 1):
                raise ValueError("b9_estimator.max_missing_area_fraction: expected null or a number in [0,1)")
            b9["max_missing_area_fraction"] = float(missing)
        self.b9 = b9
        return b9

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
            from .wave.providers.march import DEFECT_KEYS, WALLS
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

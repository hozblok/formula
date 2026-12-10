"""The CAPSYSred driver with the experimental stages.

Stage 2 (free space) pushes the ray stream through the jackknife estimator
(optic = None); stage 3 is the deterministic free-space reference; stage 7
feeds the same rays to the full-W and Wigner estimators, stage 8 to the
streaming sketch of W, stage 11 to the Gaussian beamlet estimator. Stage 17
audits the archive phases or reconstructs the canonical coherence map, stage 18
the contour coherence map. Stage 16 is the wave estimator, stage 20 the wave packet
along one bore.
"""

import json
import math
import os
import shutil
import time

from .. import render
from ..config import load
from ..rays import recorded_plane
from ..shared.common import log as _log
from ..shared.format import mm, um
from ..shared.units import m_to_um, rad_to_urad
from ..shared.utils import flat as _flat
from ..simulation import Simulation, Stage
from ..surfaces import CapillaryBundle
from . import analytic
from .altcoh import run_alt_stage
from .beamlets.publication import STAGING_PREFIX, publish_stage11, refuse_stage11_leftovers
from .beamlets.workers import PeakSampler, _peak_rss, preflight_stage11, stage11_jobs
from .beamlets.runner import run_beamlet_stage
from .config import ExperimentalConfig
from .jackknife import run_jack_stage
from .sketch import run_sketch_stage


def _wave_backend():
    """Load optional dependencies only for an explicitly selected Stage 16."""
    try:
        from .wave import estimator as wave
    except ModuleNotFoundError as exc:
        if exc.name not in {"numpy", "scipy"}:
            raise
        raise ValueError(
            f"Stage 16 requires NumPy and SciPy; missing dependency: {exc.name}"
        ) from exc
    return wave


def _packet_backend():
    """Load optional dependencies only for an explicitly selected Stage 20."""
    try:
        from . import wave_packet
    except ModuleNotFoundError as exc:
        if exc.name not in {"numpy", "scipy"}:
            raise
        raise ValueError(
            f"Stage 20 requires NumPy and SciPy; missing dependency: {exc.name}"
        ) from exc
    return wave_packet


def _b5_backend():
    """Load optional dependencies only for an explicitly selected Stage 17."""
    try:
        from .method_safe import runner as stage17
    except ModuleNotFoundError as exc:
        if exc.name not in {"numpy", "scipy"}:
            raise
        raise ValueError(
            f"Stage 17 requires NumPy and SciPy; missing dependency: {exc.name}"
        ) from exc
    return stage17


def _b9_backend():
    """Load optional dependencies only for an explicitly selected Stage 18."""
    try:
        from .ray_mesh import runner as stage18
        import finufft                     # the NUFFT paths import it mid-run  # noqa: F401
    except ModuleNotFoundError as exc:
        if exc.name not in {"numpy", "scipy", "finufft"}:
            raise
        raise ValueError(
            f"Stage 18 requires NumPy, SciPy and FINUFFT; missing dependency: {exc.name}"
        ) from exc
    return stage18


def _open_jsonl(path: str):
    """The staged mu-beamlet.jsonl writer (a seam for failure injection)."""
    return open(path, "w", encoding="utf-8")


def _make_sampler():
    """The whole-stage memory sampler (a seam for tests)."""
    return PeakSampler()


class ExperimentalSimulation(Simulation):
    KNOWN_STAGES = ("schematic", 2, 3, 7, 8, "trace_validate", 11, 14, 16, 17, 18, 20)

    @classmethod
    def from_yaml(cls, path) -> "ExperimentalSimulation":
        return cls(load(path, ExperimentalConfig))

    @classmethod
    def from_dict(cls, raw: dict) -> "ExperimentalSimulation":
        return cls(load(raw, ExperimentalConfig))

    def _stages(self) -> dict:
        table = {
            **super()._stages(),
            2: Stage("Stage 2: |μ| without optics (jackknife estimator, same tracer)",
                     lambda o, r, p: self._stage2(o), "free", rays=True),
            3: Stage("Stage 3: van Cittert–Zernike analytics",
                     lambda o, r, p: self._stage3(o, self.results["free"]), "free", needs=2),
            7: Stage("Stage 7: alternative estimators — full W (axis C) + Wigner (axis D)",
                     lambda o, r, p: self._stage7(o), "any", rays=True),
            8: Stage("Stage 8: streaming sketch of W — column + mode spectrum",
                     lambda o, r, p: self._stage8(o), "any", rays=True),
            11: Stage("Stage 11: beamlet estimator — elliptic phase spots (Γ tensor, general astigmatism)",
                      lambda o, r, p: self._stage11(o), "any", rays=True),
            16: Stage("Stage 16: wave estimator — positive source quadrature, joint W/I",
                      self._stage16, "any", late=True, preflight=self._preflight16,
                      backend=_wave_backend),
            17: Stage("Stage 17: experimental archive B5 reconstruction",
                      self._stage17, "capillary", late=True, preflight=self._preflight17,
                      backend=_b5_backend),
            18: Stage("Stage 18: experimental archive B9 contour reconstruction",
                      self._stage18, "capillary", late=True, preflight=self._preflight18,
                      backend=_b9_backend),
            20: Stage("Stage 20: wave packet along the bore — return fidelity, carpets, far field",
                      lambda o, r, p: self._stage20(o), "capillary", late=True,
                      preflight=self._preflight20, backend=_packet_backend),
        }
        return {n: table[n] for n in self.KNOWN_STAGES}

    # ------------------------------------------------------------- stage 2+3

    def _stage2(self, out_dir):
        """Free space through the jackknife estimator, optic = None."""
        self.jack_rows = []
        res = run_jack_stage(self, "2 without optics (MC)", "free",
                             self.cfg.free_source, self.cfg.free_screen,
                             None, self._aim_free)
        self.results["free"] = res
        self._jack_outputs(out_dir, "02", "free", res)
        return res

    def _stage3(self, out_dir, res_free):
        screen, maps = res_free["screen"], res_free["maps"]
        row = maps["ref_pixel"] // screen.nx
        xs = screen.xs()
        xs_um = [m_to_um(x) for x in xs]
        ref_xy = screen.pixel_xy(maps["ref_pixel"])
        src = res_free["src_cfg"]
        dist = float(screen.z) - float(src.position[2])
        lam_f = float(self.lam)
        mu_th = [analytic.vcz_mu(x - ref_xy[0], src.shape, float(src.size),
                                 lam_f, dist) for x in xs]
        mu_row, err_row = maps["mu"][row], maps["mu_err"][row]
        rms = analytic.rms_diff(mu_row, mu_th)
        if src.shape == "gaussian":
            xi = lam_f * dist / (2.0 * math.pi * float(src.size))
            note = f"ξ = λD/(2πσ) = {m_to_um(xi):.3f} µm;  "
        else:
            xi, note = None, ""
        sub = (f"{note}RMS(MC − analytics) = {rms:.3f};  source: {src.shape}, "
               f"{um(src.size)}, D = {mm(dist)}")
        series = [{"xs": xs_um, "ys": mu_row, "label": "MC |μ| ± σ_jack",
                   "lo": [max(m - e, 0.0) for m, e in zip(mu_row, err_row)],
                   "hi": [min(m + e, 1.0) for m, e in zip(mu_row, err_row)]},
                  {"xs": xs_um, "ys": mu_th, "label": "van Cittert–Zernike analytics",
                   "dash": "6,4"}]
        dub_i = [i for i, d in enumerate(maps["dubious"][row]) if d > 0]
        if dub_i:
            series.append({"xs": [xs_um[i] for i in dub_i],
                           "ys": [mu_row[i] for i in dub_i],
                           "label": "don't trust: σ_jack>1 / pinned at clamp",
                           "color": "#ff7f0e", "dots": True})
        fig = render.line_chart(
            series, "Degree of coherence: analytics vs MC (without optics)",
            "x on screen, µm", "|μ|", sub,
            vlines=[(m_to_um(ref_xy[0]), "ref")], w=760)
        self._save(out_dir, "03-free-analytic-vs-mc.svg", fig)
        self.report += [
            "## Stage 3 — van Cittert–Zernike analytics",
            f"- RMS(|μ|_MC − |μ|_vCZ) = {rms:.4f}" + (f", ξ = {m_to_um(xi):.3f} µm" if src.shape == "gaussian" else ""),
        ]

    # ------------------------------------------------------------- stage 7

    def _stage7(self, out_dir):
        """Alternative estimators (full W — axis C, Wigner — axis D) on the
        same ray streams as stage 2 (same seed offsets)."""
        cap = self.cfg.capillary
        scenes = []
        if self.cfg.free_source is not None:
            scenes.append(
                ("free", "7 alt free (MC)", self.cfg.free_source,
                 self.cfg.free_screen, None, self._aim_free))
        if cap is not None:
            scenes.append(
                ("capillary", "7 alt capillary (MC)", cap.source, cap.screen,
                 CapillaryBundle(cap.bores, cap.z0, cap.z1),
                 self._aim_capillary))
        rows = []
        for stage, label, src_cfg, scr_cfg, optic, aim_factory in scenes:
            if scr_cfg.ny != 1:
                _log(f"  7 [{stage}]: skipped — 2D screen (ny = {scr_cfg.ny}), estimators are 1D-only")
                self.report += [
                    f"## Stage 7 — alternative estimators [{stage}]",
                    f"- skipped: screen ny = {scr_cfg.ny}, estimators support ny = 1 only",
                ]
                continue
            res = run_alt_stage(self, label, stage, src_cfg, scr_cfg,
                                optic, aim_factory)
            self.results[f"alt:{stage}"] = res
            maps, screen, st = res["maps"], res["screen"], res["stats"]
            xs_um = [m_to_um(x) for x in screen.xs()]
            ref_x = xs_um[maps["ref_pixel"]]
            rms_full = analytic.rms_diff(maps["mu_pair"], maps["mu_full_col"])
            rms_wig = analytic.rms_diff(maps["mu_pair"], maps["mu_wigner"])
            imax = max(maps["intensity"]) or 1.0
            iwmax = max(maps["i_wigner"]) or 1.0
            rms_int = analytic.rms_diff(
                [v / imax for v in maps["intensity"]],
                [v / iwmax for v in maps["i_wigner"]])
            sub = (f"{res['n_modes']} modes × {res['n_rays']} rays; "
                   f"RMS pair↔fullW {rms_full:.1e}, pair↔Wigner {rms_wig:.3f}")
            fig = render.line_chart(
                [{"xs": xs_um, "ys": maps["mu_pair"], "label": "pairwise (reference)"},
                 {"xs": xs_um, "ys": maps["mu_full_col"],
                  "label": "full W, ref column", "dash": "6,4"},
                 {"xs": xs_um, "ys": maps["mu_wigner"],
                  "label": "Wigner phase space", "dash": "2,3"}],
                f"|μ(x, x_ref)| by three estimators [{stage}]",
                "x on screen, µm", "|μ|", sub,
                vlines=[(ref_x, "ref")], w=760)
            self._save(out_dir, f"07-{stage}-alt-mu.svg", fig)
            extent = (xs_um[0], xs_um[-1], xs_um[0], xs_um[-1])
            fig = render.heatmap(
                maps["mu_full"], extent,
                f"full |μ(x₁, x₂)| (no reference pixel) [{stage}]",
                "x₁, µm", "x₂, µm",
                "diagonal band width = coherence length; ray self-pairs off the diagonal",
                "|μ|", mark=(ref_x, ref_x), vmax=1.0, w=640)
            self._save(out_dir, f"07-{stage}-alt-fullw.svg", fig)
            grid, u_lo, u_hi = res["alt"].wigner_grid()
            fig = render.heatmap(
                grid, (xs_um[0], xs_um[-1], rad_to_urad(u_lo), rad_to_urad(u_hi)),
                f"phase space B(x, u) (ray histogram) [{stage}]",
                "x on screen, µm", "u = dx/dz, µrad",
                f"u bin {rad_to_urad(res['alt'].du):.2f} µrad; intensity weights, no phases",
                "B", w=640)
            self._save(out_dir, f"07-{stage}-alt-wigner.svg", fig)
            for est, mu in (("pairwise", maps["mu_pair"]),
                            ("fullw_col", maps["mu_full_col"]),
                            ("wigner", maps["mu_wigner"])):
                for i, v in enumerate(mu):
                    rows.append({"stage": stage, "estimator": est, "pixel": i,
                                 "x_um": xs_um[i], "mu": v,
                                 "I": (maps["i_wigner"][i] if est == "wigner"
                                       else maps["intensity"][i])})
            self.report += [
                f"## Stage 7 — alternative estimators [{stage}]",
                f"- {res['n_modes']} modes × {res['n_rays']} rays; on screen {st['screen']:,} of {st['emitted']:,}",
                f"- rays: {'reused from the rays file' if res['rays_from'] == 'file' else 'traced'}",
                f"- RMS(|μ|_pair − |μ|_fullW_col) = {rms_full:.2e} (must be ~0: same sums)",
                f"- RMS(|μ|_pair − |μ|_Wigner) = {rms_wig:.4f}; RMS(I_pair − I_Wigner, normalized) = {rms_int:.2e}",
                f"- Fresnel float64 mirror vs mp (center line): |Δr| = {res['fresnel_check']:.1e}",
                f"- Wigner u bin: {rad_to_urad(res['alt'].du):.3f} µrad",
                f"- time: {res['seconds']:.1f} s",
            ]
        path = os.path.join(out_dir, "mu-alt.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        self.files.append("mu-alt.jsonl")
        _log("  → mu-alt.jsonl")

    # ------------------------------------------------------------- stage 8

    def _stage8(self, out_dir):
        """Streaming sketch of W (methods §3.10): pairwise reference column +
        Nystrom column + coherent-mode spectrum, 2D screens supported."""
        cap = self.cfg.capillary
        scenes = []
        if self.cfg.free_source is not None:
            scenes.append(
                ("free", "8 sketch free (MC)", self.cfg.free_source,
                 self.cfg.free_screen, None, self._aim_free))
        if cap is not None:
            scenes.append(
                ("capillary", "8 sketch capillary (MC)", cap.source, cap.screen,
                 CapillaryBundle(cap.bores, cap.z0, cap.z1),
                 self._aim_capillary))
        rows = []
        for stage, label, src_cfg, scr_cfg, optic, aim_factory in scenes:
            res = run_sketch_stage(self, label, stage, src_cfg, scr_cfg,
                                   optic, aim_factory)
            self.results[f"sketch:{stage}"] = res
            maps, screen, st = res["maps"], res["screen"], res["stats"]
            rms_engine = None
            num = self.results.get("free") if stage == "free" else None   # stage 2, same rays
            if num is not None:
                mask = _flat(maps["solid"])   # knife pixels: junk either way
                pairs = [(a, b) for a, b, s in zip(_flat(maps["mu_pair"]),
                                                   _flat(num["maps"]["mu"]), mask) if s]
                rms_engine = analytic.rms_diff([a for a, _ in pairs],
                                               [b for _, b in pairs])
            ref_xy = screen.pixel_xy(maps["ref_pixel"])
            sub = (f"{res['n_modes']} modes × {res['n_rays']} rays; rank r = {maps['rank']}; "
                   f"RMS pair↔sketch {maps['rms_pair_sketch']:.3f} on {maps['solid_px']} px")
            if screen.ny > 1:
                extent = (m_to_um(screen.x0f), m_to_um(screen.x0f + screen.exf),
                          m_to_um(screen.y0f), m_to_um(screen.y0f + screen.eyf))
                mark = (m_to_um(ref_xy[0]), m_to_um(ref_xy[1]))
                figs = [render.heatmap(maps["mu_pair"], extent,
                                       f"pairwise |μ(P, P_ref)| [{stage}]",
                                       "x, µm", "y, µm", sub, "|μ|",
                                       mark=mark, vmax=1.0, w=430, equal=True),
                        render.heatmap(maps["mu_sketch"], extent,
                                       f"sketch r={maps['rank']}",
                                       "x, µm", "y, µm", "", "|μ|",
                                       mark=mark, vmax=1.0, w=430, equal=True),
                        render.heatmap(maps["mu_diff"], extent, "|pair − sketch|",
                                       "x, µm", "y, µm", "", "Δ", w=430, equal=True)]
                fig = render.hstack(figs)
            else:
                xs_um = [m_to_um(x) for x in screen.xs()]
                fig = render.line_chart(
                    [{"xs": xs_um, "ys": maps["mu_pair"][0], "label": "pairwise"},
                     {"xs": xs_um, "ys": maps["mu_sketch"][0],
                      "label": f"sketch r={maps['rank']}", "dash": "6,4"}],
                    f"|μ(x, x_ref)| [{stage}]", "x, µm", "|μ|", sub,
                    vlines=[(m_to_um(ref_xy[0]), "ref")], w=760)
            self._save(out_dir, f"08-{stage}-sketch-mu.svg", fig)
            lam = maps["lam"]
            top = min(len(lam), 60)
            l1 = lam[0] or 1.0
            fig = render.line_chart(
                [{"xs": list(range(1, top + 1)),
                  "ys": [v / l1 for v in lam[:top]], "label": "λ_n / λ_1"}],
                f"coherent-mode spectrum of the field [{stage}]",
                "mode n", "λ_n / λ_1",
                f"N_eff = {maps['neff']:.1f}; 99% of energy in {maps['n99']} modes; "
                f"dark px {maps['dark_px']}", w=560)
            self._save(out_dir, f"08-{stage}-sketch-spectrum.svg", fig)
            ny, nx = screen.ny, screen.nx
            for iy in range(ny):
                for ix in range(nx):
                    rows.append({"stage": stage, "pixel": iy * nx + ix,
                                 "mu_pair": maps["mu_pair"][iy][ix],
                                 "mu_sketch": maps["mu_sketch"][iy][ix],
                                 "I": maps["intensity"][iy][ix]})
            self.report += [
                f"## Stage 8 — sketch estimator [{stage}]",
                f"- {res['n_modes']} modes × {res['n_rays']} rays; on screen {st['screen']:,} of {st['emitted']:,}",
                f"- rays: {'reused from the rays file' if res['rays_from'] == 'file' else 'traced'}",
                f"- rank r = {maps['rank']}; RMS(|μ|_pair − |μ|_sketch) = {maps['rms_pair_sketch']:.4f} "
                f"on {maps['solid_px']} solid px (dark: {maps['dark_px']})",
                f"- mode spectrum: N_eff = {maps['neff']:.2f}, 99% of energy in {maps['n99']} modes",
            ] + ([f"- RMS(|μ|_pair − |μ|_stage2) = {rms_engine:.2e} (same rays, solid px)"]
                 if rms_engine is not None else []) + [
                f"- time: {res['seconds']:.1f} s",
            ]
        path = os.path.join(out_dir, "mu-sketch.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row) + "\n")
        self.files.append("mu-sketch.jsonl")
        _log("  → mu-sketch.jsonl")

    # ------------------------------------------------------------- stage 11

    def _stage11(self, out_dir):
        """Beamlet estimator:
        elliptic Gaussian phase spots instead of point bins, the 2x2 Gamma
        tensor through the bounces (general astigmatism), honest mu with no
        self-pair subtraction. Free scene validates against vCZ; extra
        capillary screens re-bin the same records onto each plane."""
        self.cfg.validate_beamlet()
        cap = self.cfg.capillary
        jobs = stage11_jobs()
        t_stage = time.time()
        refuse_stage11_leftovers(out_dir)
        for est in preflight_stage11(self, out_dir, jobs):
            _log(f"  stage 11 {est['scene']}: jobs {est['jobs']}; estimated peak "
                 f"RAM {est['ram'] / 2 ** 30:.2f} GiB, disk {est['disk'] / 2 ** 30:.2f} GiB")
        if cap is not None and self.rays is not None:
            recorded_plane(self, "capillary", cap.screen)   # fail before the free pass
        # every output of the stage is staged and published together; the
        # memory sampler covers the whole stage, workers announce themselves
        sampler = _make_sampler()
        sampler.start()
        staging = os.path.join(
            out_dir, f"{STAGING_PREFIX}{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}")
        first_file = len(self.files)
        jsonl = None
        try:
            os.makedirs(staging)
            jsonl = _open_jsonl(os.path.join(staging, "mu-beamlet.jsonl"))
            sink = lambda row: jsonl.write(json.dumps(row) + "\n")
            if self.cfg.free_source is not None:
                res = run_beamlet_stage(self, "11 beamlet free (MC)", "free",
                                        self.cfg.free_source, self.cfg.free_screen,
                                        None, self._aim_free,
                                        work_dir=out_dir, jobs=jobs, sampler=sampler)
                self.results["beamlet:free"] = res
                maps, screen = res["maps"], res["screen"]
                ref_xy = screen.pixel_xy(maps["ref_pixel"])
                row = screen.ny // 2
                xs_um = [m_to_um(x) for x in screen.xs()]
                src = self.cfg.free_source
                dist = float(screen.z) - float(src.position[2])
                mu_th = [analytic.vcz_mu(x - ref_xy[0], src.shape, float(src.size),
                                         float(self.lam), dist)
                         for x in screen.xs()]
                rms = analytic.rms_diff(maps["mu"][row], mu_th)
                fig = render.line_chart(
                    [{"xs": xs_um, "ys": maps["mu"][row],
                      "label": "beamlets |μ|"},
                     {"xs": xs_um, "ys": mu_th,
                      "label": "van Cittert–Zernike analytics", "dash": "6,4"}],
                    "beamlet |μ| vs vCZ analytics [free]",
                    "x, µm", "|μ|",
                    f"RMS(beamlets − vCZ) = {rms:.3f};  {self._beamlet_sub(res)}",
                    vlines=[(m_to_um(ref_xy[0]), "ref")], w=760)
                self._save(staging, "11-free-beamlet-mu.svg", fig)
                self._beamlet_outputs(
                    staging, "free", res, sink,
                    extra=[f"- RMS(|μ|_beamlet − |μ|_vCZ) = {rms:.4f}"])
            if cap is not None:
                bundle = CapillaryBundle(cap.bores, cap.z0, cap.z1)
                # one pass over the records deposits the main and every extra
                # screen together (the shared prep feeds all planes)
                res = run_beamlet_stage(self, "11 beamlet capillary (MC)",
                                        "capillary", cap.source, cap.screen,
                                        bundle, self._aim_capillary,
                                        extra_screens=cap.screens,
                                        work_dir=out_dir, jobs=jobs, sampler=sampler)
                self.results["beamlet:capillary"] = res
                self._beamlet_outputs(staging, "capillary", res, sink)
                for i, (scr, res_i) in enumerate(zip(cap.screens, res["extras"]), 1):
                    self.results[f"beamlet:capillary-s{i}"] = res_i
                    self._beamlet_outputs(
                        staging, f"capillary-s{i}", res_i, sink,
                        note=f"- screen {i}: z = {mm(scr.z)}, "
                             f"window {um(scr.edge_x)} × {um(scr.edge_y)}, "
                             f"{scr.nx}×{scr.ny} px")
            jsonl.close()
            jsonl = None
        except BaseException as exc:
            # a second failure (the buffered JSONL failing again on close, a
            # locked staging file) must not skip the cleanup: it is recorded
            # on the original error instead
            if jsonl is not None:
                try:
                    jsonl.close()
                except Exception as err:
                    exc.add_note(f"secondary error while closing the staged JSONL: {err!r}")
            try:
                shutil.rmtree(staging)
            except OSError as err:
                exc.add_note(f"secondary error while removing {staging}: {err!r}")
            sampler.stop()
            raise
        self.files.append("mu-beamlet.jsonl")
        t_publish = time.time()
        try:
            publish_stage11(staging, out_dir, self.files[first_file:])
        finally:
            sampler.stop()
        publish_seconds = time.time() - t_publish
        _log("  → mu-beamlet.jsonl")
        worker_peaks = [r["diagnostics"]["peak_rss"]["worker_max"]
                        for key, r in self.results.items()
                        if key.startswith("beamlet:") and "diagnostics" in r]
        self.report.append(
            f"- stage 11 wall: {time.time() - t_stage:.1f} s (publication "
            f"{publish_seconds:.1f} s); peak RSS master {_peak_rss() / 2 ** 30:.2f} GiB "
            f"(whole stage), workers max {max(worker_peaks, default=0) / 2 ** 30:.2f} GiB "
            f"(self-reported), sampled total max {sampler.max_total / 2 ** 30:.2f} GiB, "
            f"sampled worker max {sampler.max_workers / 2 ** 30:.2f} GiB")

    def _beamlet_sub(self, res):
        w0t = res.get("w0_t", self.cfg.beamlet_w0)
        aniso = (f" (y) / {m_to_um(w0t):.2f} µm (x)"
                 if w0t != self.cfg.beamlet_w0 else "")
        return (f"{res['n_modes']} modes × {res['n_rays']} rays; "
                f"w₀ = {m_to_um(self.cfg.beamlet_w0):.2f} µm{aniso}, "
                f"mean w on screen = {m_to_um(res['maps']['w_mean']):.2f} µm")

    def _beamlet_outputs(self, out_dir, tag, res, sink, note=None, extra=()):
        """Beamlet scene outputs: report section, figures (capillary tags),
        mu-beamlet.jsonl rows streamed through sink(row)."""
        maps, screen, st = res["maps"], res["screen"], res["stats"]
        nx, ny = screen.nx, screen.ny
        ref_xy = screen.pixel_xy(maps["ref_pixel"])
        sub = self._beamlet_sub(res)
        xs_um = [m_to_um(x) for x in screen.xs()]
        report = [f"## Stage 11 — beamlet estimator [{tag}]",
                  f"- {res['n_modes']} modes × {res['n_rays']} rays; on screen "
                  f"{st['screen']:,} of {st['emitted']:,} (tails off window: {st['off_window']:,})",
                  f"- rays: {'reused from the rays file' if res['rays_from'] == 'file' else 'traced'}",
                  f"- w₀ = {m_to_um(self.cfg.beamlet_w0):.2f} µm"
                  + (f" (y), {m_to_um(res['w0_t']):.2f} µm (x)"
                     if res.get("w0_t", self.cfg.beamlet_w0)
                     != self.cfg.beamlet_w0 else "")
                  + ("" if self.cfg.beamlet_waist_z is None else
                     f", waist at z = {mm(self.cfg.beamlet_waist_z)}")
                  + f"; mean spot width on screen "
                  f"= {m_to_um(maps['w_mean']):.2f} µm; Γ-tensor deposit; "
                  + ("U-statistic |μ| (ray self-pairs subtracted, n/(n-1))"
                     if self.cfg.beamlet_self_pairs == "subtract" else
                     "honest |μ| (no self-pair subtraction)")]
        if note:
            report.append(note)
        report += list(extra)
        if maps["flat_walls"]:
            report.append("- implicit bore(s): no closed-form curvature — "
                          "flat-wall (scalar q) bounces")
        if maps["gamma_bad"]:
            report.append(f"- deposits skipped (beam blew up, Im G ⊁ 0): "
                          f"{maps['gamma_bad']:,}")
        lit_px = [i for i, v in enumerate(_flat(maps["intensity"])) if v > 0.0]
        flat_err = _flat(maps["mu_err"])
        errs = sorted(flat_err[i] for i in lit_px)
        n_dub = int(sum(_flat(maps["dubious"])))
        report.append(
            f"- σ_jack (delete-one-mode) on {len(lit_px)} lit px: median "
            f"{errs[len(errs) // 2] if errs else 0.0:.4f}, max "
            f"{errs[-1] if errs else 0.0:.4f}; don't-trust {n_dub}")
        if tag != "free":
            extent = (m_to_um(screen.x0f), m_to_um(screen.x0f + screen.exf),
                      m_to_um(screen.y0f), m_to_um(screen.y0f + screen.eyf))
            if ny > 1:
                mark = (m_to_um(ref_xy[0]), m_to_um(ref_xy[1]))
                fig = render.hstack([
                    render.heatmap(maps["mu"], extent,
                                   "beamlet |μ(P, P_ref)|",
                                   "x, µm", "y, µm", sub, "|μ|",
                                   mark=mark, vmax=1.0, w=430, equal=True),
                    render.heatmap(maps["intensity"], extent,
                                   "beamlet intensity", "x, µm", "y, µm",
                                   "coherent beamlet sum |Σ g|²",
                                   "I, arb. units", w=430, equal=True)])
                self._save(out_dir, f"11-{tag}-beamlet-mu.svg", fig)
            else:
                fig = render.line_chart(
                    [{"xs": xs_um, "ys": maps["mu"][0], "label": "beamlets |μ|"}],
                    "beamlet |μ(x, x_ref)|", "x, µm", "|μ|", sub,
                    vlines=[(m_to_um(ref_xy[0]), "ref")], w=760)
                self._save(out_dir, f"11-{tag}-beamlet-mu.svg", fig)
                imax = max(maps["intensity"][0]) or 1.0
                fig = render.line_chart(
                    [{"xs": xs_um,
                      "ys": [v / imax for v in maps["intensity"][0]],
                      "label": "beamlet intensity"}],
                    "beamlet intensity", "x, µm", "I, arb. units", sub)
                self._save(out_dir, f"11a-{tag}-beamlet-intensity.svg", fig)
        if ny > 1:
            extent = (m_to_um(screen.x0f), m_to_um(screen.x0f + screen.exf),
                      m_to_um(screen.y0f), m_to_um(screen.y0f + screen.eyf))
            fig = render.heatmap(maps["mu_err"], extent, "σ_jack(P)",
                                 "x, µm", "y, µm", sub, "σ", w=640)
        else:
            fig = render.line_chart(
                [{"xs": xs_um, "ys": maps["mu_err"][0], "label": "σ_jack"}],
                "σ_jack by pixel", "x, µm", "σ", sub)
        self._save(out_dir, f"11c-{tag}-beamlet-err.svg", fig)
        ys_um = [m_to_um(y) for y in screen.ys()]
        for iy in range(ny):
            for ix in range(nx):
                sink({"stage": tag, "pixel": iy * nx + ix,
                      "x_um": xs_um[ix], "y_um": ys_um[iy],
                      "mu": maps["mu"][iy][ix],
                      "mu_err": maps["mu_err"][iy][ix],
                      "dubious": bool(maps["dubious"][iy][ix]),
                      "I": maps["intensity"][iy][ix],
                      "n_rays": int(maps["density"][iy][ix])})
        boundary = maps.get("loo_boundary")
        if boundary is not None:   # deterministic: part of the scientific result
            report.append(
                f"- LOO-threshold boundary pixels (band {boundary['band_rel']:.3e}·I): "
                f"{boundary['count']}"
                + (f"; first {boundary['pixels']}" if boundary["count"] else ""))
        diag = res.get("diagnostics")
        if diag:   # run diagnostics: not part of the scientific result
            t, pk = diag["timers"], diag["peak_rss"]
            report.append(
                f"- jobs: {diag['jobs']}; scene wall {t['scene']:.1f} s (allocation "
                f"{t['allocation']:.1f} s, deposit {t['deposit']:.1f} s, merge "
                f"{t['merge']:.1f} s, jackknife {t['jackknife']:.1f} s); peak RSS master "
                f"so far {pk['master'] / 2 ** 30:.2f} GiB, worker max "
                f"{pk['worker_max'] / 2 ** 30:.2f} GiB (self-reported)")
        report.append(f"- time: {res['seconds']:.1f} s")
        self.report += report

    # ------------------------------------------------------------- stage 16

    def _preflight16(self, out_dir):
        backend = _wave_backend()
        backend.preflight_wave_inputs(self, self.cfg.validate_wave_estimator())
        backend.preflight_wave_output(out_dir)

    def _stage16(self, out_dir, rays_src=None, stage14_paths=None):
        """Wave estimator; the `wave_estimator` section is validated here only."""
        wave = self.cfg.validate_wave_estimator()
        rays_paths = None
        if wave["source_mode"] == "recorded_origins":
            # every replayed archive, like Stage 14: a joined reader exposes its parts
            if stage14_paths:
                rays_paths = list(stage14_paths)
            elif rays_src is not None:
                parts = getattr(rays_src, "parts", None)
                rays_paths = [p.path for p in parts] if parts else [rays_src.path]
            else:
                local = self._local_recording(out_dir)
                rays_paths = [local] if local else None
        res = _wave_backend().run_wave_stage(
            self, out_dir, wave, rays_paths=rays_paths, log=_log)
        self.results["wave"] = res["results"]
        self.files += res["files"]
        self.report += res["report"]

    def _preflight20(self, out_dir):
        backend = _packet_backend()
        backend.preflight_packet_inputs(self, self.cfg.validate_wave_estimator(), self.cfg.validate_wave_packet())
        backend.preflight_packet_output(out_dir)

    def _stage20(self, out_dir):
        """Wave packet along one bore; `wave_estimator` (basis, spot) and `wave_packet` are validated here only."""
        wave = self.cfg.validate_wave_estimator()
        packet = self.cfg.validate_wave_packet()
        res = _packet_backend().run_packet_stage(self, out_dir, wave, packet, log=_log)
        self.results["packet"] = res["results"]
        self.files += res["files"]
        self.report += res["report"]

    # ------------------------------------------------------------- stage 17

    def _preflight17(self, out_dir):
        backend = _b5_backend()
        backend.preflight_b5_inputs(self, self.cfg.validate_b5_estimator())
        backend.preflight_b5_output(out_dir)

    def _stage17(self, out_dir, rays_src=None, stage14_paths=None):
        """Experimental archive phase audit or canonical coherence reconstruction."""
        opts = self.cfg.validate_b5_estimator()
        if stage14_paths:
            paths = list(stage14_paths)
        elif rays_src is not None:
            parts = getattr(rays_src, "parts", None)
            paths = [part.path for part in parts] if parts else [rays_src.path]
        else:
            local = self._local_recording(out_dir)
            paths = [local] if local else None
        res = _b5_backend().run_b5_stage(self, out_dir, opts, rays_paths=paths, log=_log)
        self.results["b5"] = res["results"]
        self.files += res["files"]
        self.report += res["report"]

    # ------------------------------------------------------------- stage 18

    def _preflight18(self, out_dir):
        backend = _b9_backend()
        backend.preflight_b9_inputs(self, self.cfg.validate_b9_estimator())
        backend.preflight_b9_output(out_dir)

    def _stage18(self, out_dir, rays_src=None, stage14_paths=None):
        """Experimental archive reconstruction with finite contour elements."""
        opts = self.cfg.validate_b9_estimator()
        if stage14_paths:
            paths = list(stage14_paths)
        elif rays_src is not None:
            parts = getattr(rays_src, "parts", None)
            paths = [part.path for part in parts] if parts else [rays_src.path]
        else:
            local = self._local_recording(out_dir)
            paths = [local] if local else None
        res = _b9_backend().run_b9_stage(self, out_dir, opts, rays_paths=paths, log=_log)
        self.results["b9"] = res["results"]
        self.files += res["files"]
        self.report += res["report"]

    def _jack_outputs(self, out_dir, tag, scene, res):
        """Jackknife scene outputs: figures, report section, mu-jack.jsonl rows."""
        maps, screen, st = res["maps"], res["screen"], res["stats"]
        nx, ny = screen.nx, screen.ny
        n_lit = sum(1 for d in _flat(maps["density"]) if d > 0)
        solid = [i for i, v in enumerate(_flat(maps["solid"])) if v > 0]
        n_dub = sum(1 for v in _flat(maps["dubious"]) if v > 0)
        flat_err = _flat(maps["mu_err"])
        errs = [flat_err[i] for i in solid]
        med_err = sorted(errs)[len(errs) // 2] if errs else 0.0
        limit = 1.0 / math.sqrt(res["n_modes"])
        ref_xy = screen.pixel_xy(maps["ref_pixel"])
        sub = (f"{res['n_modes']} modes × {res['n_rays']} rays; "
               f"σ_jack median {med_err:.3f}; statistical limit |μ| ≈ {limit:.2f}; "
               f"solid px {len(solid)} of {n_lit} lit")
        if ny > 1:
            extent = (m_to_um(screen.x0f), m_to_um(screen.x0f + screen.exf),
                      m_to_um(screen.y0f), m_to_um(screen.y0f + screen.eyf))
            mark = (m_to_um(ref_xy[0]), m_to_um(ref_xy[1]))
            trust = [[1.0 if s > 0 and d == 0 else (0.5 if d > 0 else 0.0)
                      for s, d in zip(s_row, d_row)]
                     for s_row, d_row in zip(maps["solid"], maps["dubious"])]
            fig = render.hstack([
                render.heatmap(maps["mu"], extent,
                               "|μ(P, P_ref)| (jackknife)",
                               "x, µm", "y, µm", sub, "|μ|",
                               mark=mark, vmax=1.0, w=430, equal=True),
                render.heatmap(maps["mu_err"], extent, "σ_jack(P)",
                               "x, µm", "y, µm", "", "σ_jack", w=430, equal=True),
                render.heatmap(trust, extent, "trust: 1 ok · ½ don't · 0 none",
                               "x, µm", "y, µm",
                               "½: σ_jack>1, pinned at |μ|=1, or no usable data; 0: no pairs",
                               "trust", vmax=1.0, w=430, equal=True)])
            self._save(out_dir, f"{tag}-{scene}-jack-mu.svg", fig)
            # y ≈ 0 slice of the three maps: |μ| ± σ_jack, σ_jack, trust
            iy0 = min(range(ny), key=lambda j: abs(screen.ys()[j]))
            y0_um = m_to_um(screen.ys()[iy0])
            xs_um = [m_to_um(x) for x in screen.xs()]
            row_mu, row_err = maps["mu"][iy0], maps["mu_err"][iy0]
            dub_i = [i for i, d in enumerate(maps["dubious"][iy0]) if d > 0]
            mu_series = [{"xs": xs_um, "ys": row_mu, "label": "jackknife |μ| ± σ_jack",
                          "lo": [max(m - e, 0.0) for m, e in zip(row_mu, row_err)],
                          "hi": [min(m + e, 1.0) for m, e in zip(row_mu, row_err)]}]
            err_series = [{"xs": xs_um, "ys": row_err, "label": "σ_jack"},
                          {"xs": xs_um, "ys": [limit] * nx,
                           "label": "1/√N_modes", "dash": "2,3"}]
            if dub_i:
                xd = [xs_um[i] for i in dub_i]
                mu_series.append({"xs": xd, "ys": [row_mu[i] for i in dub_i],
                                  "label": "don't trust: σ_jack>1 / pinned at clamp",
                                  "color": "#d62728", "dots": True})
                err_series.append({"xs": xd, "ys": [row_err[i] for i in dub_i],
                                   "label": "don't trust",
                                   "color": "#d62728", "dots": True})
            vl = [(m_to_um(ref_xy[0]), "ref")] if maps["ref_pixel"] // nx == iy0 else []
            fig = render.hstack([
                render.line_chart(mu_series, "|μ(P, P_ref)| ± σ_jack", "x, µm",
                                  "|μ|", f"slice y = {y0_um:.2f} µm",
                                  vlines=vl, w=430),
                render.line_chart(err_series, "σ_jack(x)", "x, µm", "σ_jack",
                                  f"slice y = {y0_um:.2f} µm", w=430),
                render.line_chart([{"xs": xs_um, "ys": trust[iy0]}],
                                  "trust: 1 ok · ½ don't · 0 none", "x, µm",
                                  "trust", f"slice y = {y0_um:.2f} µm", w=430)])
            self._save(out_dir, f"{tag}a-{scene}-jack-slice.svg", fig)
            fig = render.hstack([
                render.heatmap(maps["intensity"], extent, "intensity",
                               "x, µm", "y, µm", sub, "I, arb. units",
                               w=430, equal=True),
                render.heatmap(maps["density"], extent, "rays per pixel",
                               "x, µm", "y, µm", "", "rays", w=430, equal=True)])
            self._save(out_dir, f"{tag}b-{scene}-jack-intensity.svg", fig)
            if res.get("scatter"):
                self._save(out_dir, f"{tag}d-{scene}-ray-scatter.svg",
                           render.ray_scatter(res["scatter"].counts,
                                              res["scatter"].extent_um(),
                                              f"{scene}: ray locations on screen",
                                              "x, µm", "y, µm", sub))
        else:
            xs_um = [m_to_um(x) for x in screen.xs()]
            row_mu, row_err = maps["mu"][0], maps["mu_err"][0]
            dub_i = [i for i, d in enumerate(maps["dubious"][0]) if d > 0]
            series = [{"xs": xs_um, "ys": row_mu, "label": "jackknife |μ| ± σ_jack",
                       "lo": [max(m - e, 0.0) for m, e in zip(row_mu, row_err)],
                       "hi": [min(m + e, 1.0) for m, e in zip(row_mu, row_err)]}]
            if dub_i:
                series.append({"xs": [xs_um[i] for i in dub_i],
                               "ys": [row_mu[i] for i in dub_i],
                               "label": "don't trust: σ_jack>1 / pinned at clamp",
                               "color": "#d62728", "dots": True})
            fig = render.line_chart(series,
                                    "|μ(x, x_ref)| with jackknife errors",
                                    "x, µm", "|μ|", sub,
                                    vlines=[(m_to_um(ref_xy[0]), "ref")], w=760)
            self._save(out_dir, f"{tag}-{scene}-jack-mu.svg", fig)
            err_series = [{"xs": xs_um, "ys": row_err, "label": "σ_jack"},
                          {"xs": xs_um, "ys": [limit] * nx,
                           "label": "1/√N_modes", "dash": "2,3"}]
            if dub_i:
                err_series.append({"xs": [xs_um[i] for i in dub_i],
                                   "ys": [row_err[i] for i in dub_i],
                                   "label": "don't trust",
                                   "color": "#d62728", "dots": True})
            fig = render.line_chart(
                err_series, "jackknife error by pixel", "x, µm", "σ_jack", sub)
            self._save(out_dir, f"{tag}a-{scene}-jack-err.svg", fig)
            imax = max(maps["intensity"][0]) or 1.0
            dmax = max(maps["density"][0]) or 1.0
            fig = render.line_chart(
                [{"xs": xs_um, "ys": [v / imax for v in maps["intensity"][0]],
                  "label": "intensity / max"},
                 {"xs": xs_um, "ys": [v / dmax for v in maps["density"][0]],
                  "label": "rays / max", "dash": "6,4"}],
                "intensity and ray density", "x, µm", "normalized", sub)
            self._save(out_dir, f"{tag}b-{scene}-jack-intensity.svg", fig)
        xs_um_all = [m_to_um(x) for x in screen.xs()]
        ys_um_all = [m_to_um(y) for y in screen.ys()]
        for iy in range(ny):
            for ix in range(nx):
                self.jack_rows.append({
                    "stage": scene, "pixel": iy * nx + ix,
                    "x_um": xs_um_all[ix], "y_um": ys_um_all[iy],
                    "mu": maps["mu"][iy][ix], "mu_err": maps["mu_err"][iy][ix],
                    "I": maps["intensity"][iy][ix],
                    "n_rays": int(maps["density"][iy][ix]),
                    "solid": bool(maps["solid"][iy][ix]),
                    "dubious": bool(maps["dubious"][iy][ix])})
        path = os.path.join(out_dir, "mu-jack.jsonl")
        with open(path, "w", encoding="utf-8") as fh:
            for row in self.jack_rows:
                fh.write(json.dumps(row) + "\n")
        if "mu-jack.jsonl" not in self.files:
            self.files.append("mu-jack.jsonl")
        _log("  → mu-jack.jsonl")
        below = (100.0 * sum(1 for e in errs if e < limit) / len(errs)
                 if errs else 0.0)
        self.report += [
            f"## Stage {int(tag)} — jackknife estimator [{scene}]",
            f"- {res['n_modes']} modes × {res['n_rays']} rays; on screen {st['screen']:,} of {st['emitted']:,}",
            f"- rays: {'reused from the rays file' if res['rays_from'] == 'file' else 'traced'}",
            f"- solid pixels (≥2 same-mode rays, |μ| estimable): {len(solid)} of {n_lit} lit; "
            "the rest are masked to μ = σ_jack = 0",
            f"- don't-trust estimates on solid px (σ_jack > 1, pinned at |μ| = 1 with σ_jack = 0, "
            f"or no usable jackknife/cross data): {n_dub} of {len(solid)}",
            f"- σ_jack on solid pixels: median {med_err:.4f}, max {max(errs, default=0.0):.4f}; "
            f"{below:.0f}% below the 1/√N limit ({limit:.3f})",
            f"- time: {res['seconds']:.1f} s",
        ]

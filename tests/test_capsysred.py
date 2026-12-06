"""Smoke and physics checks for the CAPSYSred package (tiny ray budgets)."""

import gzip
import json
import os
import math

import pytest

from formula.capsysred import Simulation
from formula.capsysred.stages.analytic import vcz_mu
from formula.capsysred.shared.nums import lift, text, vunit
from formula.capsysred.spectrum import spectral_lines, wavevector
from formula.capsysred.surfaces import CapillaryBundle, Mirror, engine_hit_t
from formula.capsysred.walls.wall_cylinder import CylinderWall
from formula.capsysred.walls.wall_polygon import PolygonWall
from formula.capsysred.walls.wall_revolution import RevolutionWall
from formula.capsysred.walls.wall_torus import (_first_crossing, _float_seeds,
                                          _quartic_first)
from formula.capsysred.symbolic import LineAmplitudes, ampl_template
from formula.capsysred.fresnel import FresnelAmplitude
from formula.capsysred.trace import trace_ray
from formula.capsysred.shared.types import HitMethod
from formula import xray
from formula.formula import NumberContext

FREE_SOURCE = {
    "shape": "point",
    "size": 0.0,
    "position": [0.0, 0.0, -0.08],
    "n_modes": 4,
    "n_rays": 240,
}

CAPILLARY_SOURCE = {
    "shape": "point",
    "size": 3.0e-7,
    "position": [0.0, 0.0, -0.01],
    "n_modes": 3,
    "n_rays": 40,
}

TINY = {
    "screen": {"nx": 21},
    "free": {"source": FREE_SOURCE},
    "capillary": {
        "source": CAPILLARY_SOURCE,
        "screen": {"nx": 9, "ny": 9},
    },
}


def _record(sim, out, scenes="all"):
    """Record the sim's scenes into out/rays-modes with trace_v3 (jobs=1)."""
    import yaml
    from formula.capsysred.trace_v3 import trace as trace_v3
    if not isinstance(sim, Simulation):
        sim = Simulation.from_dict(sim)
    out = str(out)
    parent = os.path.dirname(os.path.abspath(out))
    os.makedirs(parent, exist_ok=True)
    cfg = os.path.join(parent, os.path.basename(out) + ".trace-config.yaml")
    with open(cfg, "w", encoding="utf-8") as fh:
        yaml.safe_dump(sim.cfg.raw, fh, sort_keys=False)
    return trace_v3(cfg, os.path.join(out, "rays-modes"), jobs=1, level=6,
                    log=lambda m: None, scenes=scenes)


def test_material_enum_selects_wall_glass():
    # OE 20:3975 glass: eps = 1 - 9.115e-6 + i*1.145e-7 at 8 keV -> 2*delta, 2*beta
    sim = Simulation.from_dict(dict(TINY, material="glass_oe2012"))
    assert sim.cfg.material is xray.OE2012_GLASS
    assert abs(2.0 * sim.cfg.material.delta("8.0") - 9.115e-6) < 1e-9
    assert abs(2.0 * sim.cfg.material.beta("8.0") - 1.145e-7) < 1e-12
    assert Simulation.from_dict(TINY).cfg.material is xray.FUSED_SILICA
    si = Simulation.from_dict(dict(TINY, material="silicon")).cfg.material
    assert si is xray.SILICON
    assert abs(si.delta("8.048") - 7.581e-6) < 2e-9          # Henke, 2.33 g/cm^3
    assert abs(si.beta("8.048") - 1.728e-7) < 2e-10
    assert abs(si.critical_angle("8.048") - 3.894e-3) < 2e-6
    with pytest.raises(ValueError, match="unknown material"):
        Simulation.from_dict(dict(TINY, material="lead"))


def test_fresnel_matches_engine_reflect_amplitude():
    sim = Simulation.from_dict(TINY)
    p = sim.cfg.precision
    from formula.capsysred.shared.nums import solver
    s = solver("sin(x)", p).number({"x": "2.5e-4"})
    r_fast = sim.fresnel(s)
    r_ref = xray.reflect_amplitude("2.5e-4", str(sim.cfg.energy_kev),
                                   sim.cfg.material, precision=p)
    assert float(abs(r_fast - r_ref)) < 1e-25


def test_wall_hit_matches_raysurface_engine():
    sim = Simulation.from_dict(TINY)
    cap = sim.cfg.capillary
    bundle = CapillaryBundle(cap.bores, cap.z0, cap.z1)
    p = sim.cfg.precision
    d = vunit((lift(1.0e-3, p), lift(2.0e-4, p), lift(1.0, p)))
    origin = (cap.bores[0]["center"][0], cap.bores[0]["center"][1], cap.z0)
    kind, t_fast, _, _ = bundle.next_event(origin, d)
    assert kind == "reflect"
    a_um = float(cap.bores[0]["radius"]) * 1e6
    t_engine = engine_hit_t(f"x^2+y^2-({a_um})^2", origin, d, 0.08)
    assert abs(float(t_fast - t_engine)) / float(t_fast) < 1e-20


def test_flat_mirror_reflection_physics():
    sim = Simulation.from_dict(TINY)
    p = sim.cfg.precision
    mirror = Mirror(lift(0.0, p), lift(0.06, p))
    origin = (lift(1.0e-5, p), lift(0.0, p), lift(-0.08, p))
    slope = -1.0e-5 / (0.03 - float(origin[2]))
    d = vunit((lift(slope, p), lift(0.0, p), lift(1.0, p)))
    tr = trace_ray(origin, d, mirror, lift(0.06, p), 10)
    assert tr.fate == "screen" and len(tr.reflections) == 1
    r = complex(sim.fresnel(tr.reflections[0][1]))
    assert abs(r) > 0.99                        # far below the critical angle
    assert abs(abs(math.atan2(r.imag, r.real)) - math.pi) < 0.1   # arg r ~ pi
    # unit direction preserved -> opl is a true path length (>= straight line)
    straight = math.hypot(float(tr.point[0]) - float(origin[0]),
                          float(tr.point[2]) - float(origin[2]))
    assert float(tr.opl) >= straight - 1e-15


def test_capillary_multibounce_survives():
    # A ray on the wall after each reflection must stay inside its bore:
    # float rounding of the on-wall radius must not absorb it (coin-flip bug).
    sim = Simulation.from_dict(TINY)
    cap = sim.cfg.capillary
    bundle = CapillaryBundle(cap.bores, cap.z0, cap.z1)
    p = sim.cfg.precision
    a = float(cap.bores[0]["radius"])
    length = float(cap.z1) - float(cap.z0)
    slope = 3.5 * 2 * a / length          # ~3-4 wall crossings over the bore
    d = vunit((lift(slope, p), lift(0.0, p), lift(1.0, p)))
    origin = (cap.bores[0]["center"][0], cap.bores[0]["center"][1], cap.z0)
    tr = trace_ray(origin, d, bundle, cap.screen.z, 50)
    assert tr.fate == "screen" and len(tr.reflections) >= 3


def test_max_bounces_counts_reflections_only():
    """Passes and the exit are free: N reflections fit a budget of N, a budget
    of N-1 ends the ray at its N-th wall hit as lost — on both tracers."""
    from formula.capsysred.native import make_tracer
    sim = Simulation.from_dict(TINY)
    cap = sim.cfg.capillary
    bundle = CapillaryBundle(cap.bores, cap.z0, cap.z1)
    p = sim.cfg.precision
    a = float(cap.bores[0]["radius"])
    length = float(cap.z1) - float(cap.z0)
    slope = 3.5 * 2 * a / length
    d = vunit((lift(slope, p), lift(0.0, p), lift(1.0, p)))
    origin = (cap.bores[0]["center"][0], cap.bores[0]["center"][1], cap.z0)
    reference = trace_ray(origin, d, bundle, cap.screen.z, 50)
    assert reference.fate == "screen"
    n = len(reference.reflections)
    assert n >= 3
    for tracer in (trace_ray, make_tracer(bundle)):
        exact = tracer(origin, d, bundle, cap.screen.z, n)
        assert exact.fate == "screen"                 # N reflections, budget N
        assert len(exact.reflections) == n
        assert float(exact.opl) == pytest.approx(float(reference.opl), rel=1e-12)
        short = tracer(origin, d, bundle, cap.screen.z, n - 1)
        assert short.fate == "lost"                   # stopped at the N-th wall hit
        assert len(short.reflections) == n - 1
        assert [float(c) for c in short.point] == pytest.approx(
            [float(c) for c in reference.reflections[n - 1][0]], rel=1e-12, abs=1e-18)
        assert float(short.opl) < float(reference.opl)
    # no wall contact at all: a zero budget still lets the ray through
    axial = trace_ray(origin, (lift(0.0, p), lift(0.0, p), lift(1.0, p)), bundle, cap.screen.z, 0)
    assert axial.fate == "screen" and not axial.reflections


def test_symbolic_templates_match_references():
    p = 30
    mat = xray.FUSED_SILICA
    N = NumberContext(p)
    fres = FresnelAmplitude(mat, N("8.0"), N)

    def db(e):
        delta, beta = mat.optical(e)
        return {"dd": repr(2.0 * delta), "bb": repr(2.0 * beta)}

    for e in ("8.0", "9.0", "10.0"):
        for theta in ("2.5e-4", "1.5e-3", "3.5e-3"):
            s = N.eval(f"sin({theta})")
            r_sym = ampl_template(1, p).number({"s1": text(s, p), **db(e)})
            r_ref = xray.reflect_amplitude(theta, e, mat, precision=p)
            assert float(abs(r_sym - r_ref)) < 1e-27
    sins = [N.eval(f"sin({t})") for t in ("8e-4", "1.2e-3", "2.1e-3")]
    chain = fres(sins[0]) * fres(sins[1]) * fres(sins[2])
    values = {f"s{j + 1}": text(s, p) for j, s in enumerate(sins)}
    values.update(db("8.0"))
    prod = ampl_template(3, p).number(values)
    assert float(abs(chain - prod)) < 1e-27
    # max_bounces-sized template parses and evaluates
    big = ampl_template(200, p)
    values = {f"s{j + 1}": "1.0e-3" for j in range(200)}
    values.update(db("8.0"))
    assert float(abs(big.number(values))) > 0.0


def test_cylinder_grazing_invariant_gives_r_pow_nb():
    # A straight cylinder preserves sin(theta) across bounces -> ampl = r(s)^nb.
    sim = Simulation.from_dict(TINY)
    cap = sim.cfg.capillary
    bundle = CapillaryBundle(cap.bores, cap.z0, cap.z1)
    p = sim.cfg.precision
    a = float(cap.bores[0]["radius"])
    length = float(cap.z1) - float(cap.z0)
    d = vunit((lift(3.5 * 2 * a / length, p), lift(0.0, p), lift(1.0, p)))
    origin = (cap.bores[0]["center"][0], cap.bores[0]["center"][1], cap.z0)
    tr = trace_ray(origin, d, bundle, cap.screen.z, 50)
    sins = [s for _, s in tr.reflections]
    assert len(sins) >= 3
    assert max(abs(float(s) - float(sins[0])) for s in sins) < 1e-15
    r1 = sim.fresnel(sins[0])
    assert float(abs(sim.fresnel.product(sins) - r1 ** len(sins))) < 1e-25


def test_spectral_lines_carry_energy_and_k(tmp_path):
    e0 = NumberContext(30)("8.0")
    lines = spectral_lines({"mode": "gaussian", "rel_fwhm": 2e-4, "n_lines": 5,
                            "n_sigma": 3.0}, e0)
    assert len(lines) == 5
    assert abs(sum(l.weight for l in lines) - 1.0) < 1e-12
    for l in lines:
        assert float(abs(l.k - wavevector(l.e_kev))) == 0.0
    table = tmp_path / "sp.txt"
    table.write_text("# E w\n8.0 1\n8.5, 2\n\n", encoding="utf-8")
    lines = spectral_lines({"mode": "table", "file": str(table)}, e0)
    assert [float(l.e_kev) for l in lines] == [8.0, 8.5]
    assert abs(lines[1].weight - 2.0 / 3.0) < 1e-12


def test_line_amplitudes_energy_dependence():
    # Between the two critical angles reflection collapses at the higher energy.
    e0 = NumberContext(30)("8.0")
    lines = spectral_lines({"mode": "lines", "lines": [
        {"energy_kev": 8.0}, {"energy_kev": 10.0}]}, e0)
    la = LineAmplitudes(xray.FUSED_SILICA, lines, NumberContext(30))
    amps = la([text(NumberContext(30).eval("sin(3.4e-3)"), 30)])
    assert float(abs(amps[0])) > 2.0 * float(abs(amps[1]))
    # no bounces -> unit amplitude on every line
    ones = la([])
    assert [float(abs(a)) for a in ones] == [1.0, 1.0]


def test_rays_jsonl_records(tmp_path):
    from formula.capsysred import rays_v3
    sim = Simulation.from_dict(TINY)
    _record(sim, tmp_path)
    archive = tmp_path / "rays-modes"
    index = rays_v3.load_index(archive)
    assert index.budgets["capillary"] == [3, 40]
    assert isinstance(rays_v3.read_fingerprint(archive)["geometry"], dict)
    sim.run(str(tmp_path), stages=[14])
    rows = [json.loads(line) for line in rays_v3.scene_lines(archive, index, "capillary")]
    assert len(rows) == sim.results["stage14:capillary"]["stats"]["emitted"]
    assert {"stage", "mode", "ray", "fate", "pixel", "opl", "sins"} <= set(rows[0])
    hit = next(row for row in rows if row["fate"] == "screen")
    assert {"x", "y", "dx", "dy"} <= set(hit)            # v2 float geometry
    assert any(not row["sins"] for row in rows)          # direct rays recorded too
    digits = rows[0]["opl"].replace(".", "").replace("-", "").lstrip("0")
    assert len(digits) >= 25                             # full-precision strings
    modes = [row["mode"] for row in rows]
    assert modes == sorted(modes)                        # grouped by mode


def test_replay_matches_direct_mono(tmp_path):
    sim = Simulation.from_dict(TINY)
    _record(sim, str(tmp_path))
    sim.run(str(tmp_path), stages=[14])
    direct = sim.results["stage14:capillary"]
    sim.replay(str(tmp_path / "rays-modes"), str(tmp_path / "replay"), stages=[14])
    rep = sim.results["stage14:capillary"]
    assert rep["rows"] == direct["rows"]
    for key in ("intensity", "density"):
        assert rep["maps"][key] == direct["maps"][key], key


def test_replay_matches_direct_gaussian(tmp_path):
    cfg = dict(TINY, spectrum={"mode": "gaussian", "rel_fwhm": 2.0e-4,
                               "n_lines": 3, "n_sigma": 2.0})
    sim = Simulation.from_dict(cfg)
    assert sim.per_line
    _record(sim, str(tmp_path))
    sim.run(str(tmp_path), stages=[14])
    direct = sim.results["stage14:capillary"]
    sim.replay(str(tmp_path / "rays-modes"), str(tmp_path / "replay"), stages=[14])
    rep = sim.results["stage14:capillary"]
    assert rep["rows"] == direct["rows"]
    for key in ("intensity", "density"):
        assert rep["maps"][key] == direct["maps"][key], key


def test_material_change_keeps_rays_file_valid(tmp_path):
    # rays are material-free: a glass_oe2012 re-run reuses the silica trace
    # and only the physics (Fresnel amplitudes -> intensity) changes
    silica = Simulation.from_dict(TINY)
    _record(silica, str(tmp_path))
    silica.run(str(tmp_path), stages=[14])
    oe = Simulation.from_dict(dict(TINY, material="glass_oe2012"))
    oe.replay(str(tmp_path / "rays-modes"), str(tmp_path / "oe"), stages=[14])
    a = silica.results["stage14:capillary"]["maps"]
    b = oe.results["stage14:capillary"]["maps"]
    assert a["density"] == b["density"]              # same geometry
    assert a["intensity"] != b["intensity"]          # different Fresnel


def test_replay_with_other_material(tmp_path):
    # same recorded rays, glass_oe2012 wall on replay: ray bookkeeping identical,
    # reflected amplitudes differ
    sim = Simulation.from_dict(TINY)
    _record(sim, str(tmp_path))
    sim.run(str(tmp_path), stages=[14])
    direct = sim.results["stage14:capillary"]
    other = Simulation.from_dict(dict(TINY, material="glass_oe2012"))
    other.replay(str(tmp_path / "rays-modes"), str(tmp_path / "replay"), stages=[14])
    rep = other.results["stage14:capillary"]
    assert rep["stats"]["emitted"] == direct["stats"]["emitted"]
    assert rep["stats"]["screen"] == direct["stats"]["screen"]
    assert rep["maps"]["intensity"] != direct["maps"]["intensity"]


def test_cli_trace_then_stages_reuse(tmp_path):
    import yaml
    from formula.capsysred.__main__ import main
    from formula.capsysred.trace_v3 import main as trace_main
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump(TINY))
    out = tmp_path / "out"
    archive = out / "rays-modes"
    assert trace_main([str(cfg), "--archive", str(archive), "--jobs", "1"]) == 0
    assert (archive / "rays-index.jsonl").exists()
    with pytest.raises(ValueError, match="no rays recording"):
        main([str(cfg), "-o", str(tmp_path / "empty"), "--stages", "14"])
    assert main([str(cfg), "-o", str(out), "--stages", "14"]) == 0
    reports = list(out.glob("report-*.md"))
    assert any("no tracing" in r.read_text(encoding="utf-8") for r in reports)

    original = (archive / "rays-index.jsonl").read_bytes()
    changed = dict(TINY, capillary=dict(TINY["capillary"], z1=0.04))
    cfg.write_text(yaml.safe_dump(changed))
    with pytest.raises(ValueError, match="differs from the archive"):
        trace_main([str(cfg), "--archive", str(archive), "--jobs", "1"])
    assert (archive / "rays-index.jsonl").read_bytes() == original
    for removed_option in ("--force", "--no-jackknife", "--trace", "--quick"):
        with pytest.raises(SystemExit):
            main([str(cfg), "-o", str(out), "--stages", "14", removed_option])


def _cap_sim(bores, z0=0.0, z1=0.05, **cap):
    over = dict(TINY)
    over["capillary"] = dict(TINY["capillary"], bores=bores, z0=z0, z1=z1, **cap)
    return Simulation.from_dict(over)


def test_cone_adiabatic_invariant_and_engine():
    # r(z) = 5e-6 - 3.5e-5*z: each bounce adds 2k to the grazing angle and
    # a(z)*sin(theta) stays ~const; the hit must match the root-finding engine.
    sim = _cap_sim([{"center": [0.0, 0.0],
                     "r2_poly": [2.5e-11, -3.5e-10, 1.225e-9]}], z1=0.1,
                    screen={"z": 0.101})
    cap = sim.cfg.capillary
    bundle = CapillaryBundle(cap.bores, cap.z0, cap.z1)
    p = sim.cfg.precision
    d = vunit((lift(4.0e-4, p), lift(0.0, p), lift(1.0, p)))
    origin = (cap.bores[0]["center"][0], cap.bores[0]["center"][1], cap.z0)
    kind, t_fast, P, _ = bundle.next_event(origin, d)
    assert kind == "reflect"
    t_engine = engine_hit_t(bundle.walls[0].expr_um, origin, d, 0.12)
    assert abs(float(t_fast - t_engine)) / float(t_fast) < 1e-18
    tr = trace_ray(origin, d, bundle, cap.screen.z, 400)
    assert tr.fate == "screen" and len(tr.reflections) >= 3
    sins = [float(s) for _, s in tr.reflections]
    steps = [b - a for a, b in zip(sins, sins[1:])]
    assert all(5.0e-5 < s < 9.0e-5 for s in steps)      # ~2k = 7e-5 per bounce
    wall = bundle.walls[0]
    inv = [math.sqrt(wall.r2f(float(P[2]))) * float(s)
           for P, s in tr.reflections]
    assert max(inv) / min(inv) < 1.05                   # a·θ adiabatic invariant


def test_torus_whispering_and_engine():
    sim = _cap_sim([{"center": [0.0, 0.0], "radius": 3.0e-6,
                     "bend": {"radius": 1.5, "toward": [1.0, 0.0]}}], z1=0.1,
                    screen={"z": 0.101, "center": [3.40386e-3, 0.0]})
    cap = sim.cfg.capillary
    bundle = CapillaryBundle(cap.bores, cap.z0, cap.z1)
    p = sim.cfg.precision
    d = vunit((lift(5.0e-4, p), lift(0.0, p), lift(1.0, p)))
    origin = (cap.bores[0]["center"][0], cap.bores[0]["center"][1], cap.z0)
    kind, t_fast, P, normal = bundle.next_event(origin, d)
    assert kind == "reflect"
    t_engine = engine_hit_t(bundle.walls[0].expr_um, origin, d, 0.12)
    assert abs(float(t_fast - t_engine)) / float(t_fast) < 1e-16
    # whispering gallery: many shallow bounces on the outer wall, z monotone
    tr = trace_ray(origin, d, bundle, cap.screen.z, 400)
    assert tr.fate == "screen" and len(tr.reflections) >= 5
    zs = [float(P[2]) for P, _ in tr.reflections]
    assert zs == sorted(zs)
    R, a = 1.5, 3.0e-6
    for P, sin_g in tr.reflections:
        xf, zf = float(P[0]), float(P[2])
        rho = math.hypot(xf - R, zf)
        assert abs((rho - R) ** 2 + float(P[1]) ** 2 - a * a) < 1e-9 * a * a
        assert float(sin_g) < 3.0e-3                    # stays shallow (< theta_c)


def test_torus_gentle_bend_keeps_on_wall_points():
    # R = 234 m: float rho-R cancellation in inside() is ~1e-8·a — the on-wall
    # slack must scale with R or every reflected ray dies at the next locate.
    sim = _cap_sim([{"center": [1.6e-5, 0.0], "radius": 3.0e-6,
                     "bend": {"radius": 234.375, "toward": [-1.0, 0.0]}}])
    cap = sim.cfg.capillary
    bundle = CapillaryBundle(cap.bores, cap.z0, cap.z1)
    p = sim.cfg.precision
    origin = (lift(1.6e-5, p), lift(0.0, p), lift(-0.01, p))
    d = vunit((lift(1.9e-4, p), lift(0.0, p), lift(1.0, p)))
    tr = trace_ray(origin, d, bundle, cap.screen.z, 50)
    # the absorb-bug killed the ray right after its first reflection
    assert tr.fate == "screen" and len(tr.reflections) >= 1


def test_polygon_hex_flat_face_physics():
    sim = _cap_sim([{"center": [0.0, 0.0], "radius": 3.0e-6, "sides": 6}])
    cap = sim.cfg.capillary
    bundle = CapillaryBundle(cap.bores, cap.z0, cap.z1)
    p = sim.cfg.precision
    d = vunit((lift(5.0e-4, p), lift(0.0, p), lift(1.0, p)))
    origin = (cap.bores[0]["center"][0], cap.bores[0]["center"][1], cap.z0)
    kind, t_fast, _, _ = bundle.next_event(origin, d)
    assert kind == "reflect"
    t_engine = engine_hit_t(bundle.walls[0].expr_um, origin, d, 0.08)
    assert abs(float(t_fast - t_engine)) / float(t_fast) < 1e-20
    # opposite faces are parallel: grazing angle is exactly preserved
    tr = trace_ray(origin, d, bundle, cap.screen.z, 50)
    assert tr.fate == "screen" and len(tr.reflections) >= 3
    sins = [float(s) for _, s in tr.reflections]
    assert max(sins) - min(sins) < 1e-15
    # a point beyond the flat (but inside the circumradius) is in the web
    x = lift(3.2e-6, p)
    event = bundle.next_event((x, lift(0.0, p), cap.z0 + lift(1e-6, p)), d)
    assert event[0] == "absorb"


def test_implicit_hex_product_matches_polygon():
    # one smooth string for a polygon bore: F = -prod(m_k·r - a) over the faces
    sim_t = _cap_sim([{"center": [0.0, 0.0], "radius": 3.0e-6, "sides": 6}])
    cap_t = sim_t.cfg.capillary
    bundle_t = CapillaryBundle(cap_t.bores, cap_t.z0, cap_t.z1)
    fac = [f"((x)*({mx})+(y)*({my})-(3))" for mx, my in bundle_t.walls[0].faces]
    sim_i = _cap_sim([{"center": [0.0, 0.0], "surface": "(0-1)*" + "*".join(fac),
                       "aim_radius": 3.4641016151377543e-06,
                       "engine_method": "subdivision"}])
    cap_i = sim_i.cfg.capillary
    bundle_i = CapillaryBundle(cap_i.bores, cap_i.z0, cap_i.z1)
    p = sim_t.cfg.precision
    d = vunit((lift(4.0e-4, p), lift(1.5e-4, p), lift(1.0, p)))
    origin = (lift(0.0, p), lift(0.0, p), cap_t.z0)
    (k1, t1, _, n1) = bundle_t.next_event(origin, d)
    (k2, t2, _, n2) = bundle_i.next_event(origin, d)
    assert k1 == k2 == "reflect"
    assert abs(float(t1 - t2)) / float(t1) < 1e-18
    assert max(abs(float(x - y)) for x, y in zip(n1, n2)) < 1e-15


def test_implicit_surface_matches_cylinder():
    a_um = 3.0
    sim_c = _cap_sim([{"center": [0.0, 0.0], "radius": 3.0e-6}])
    sim_i = _cap_sim([{"center": [0.0, 0.0], "surface": f"x^2+y^2-({a_um})^2",
                       "aim_radius": 3.0e-6,
                       "engine_method": "subdivision"}])
    p = sim_c.cfg.precision
    d = vunit((lift(1.0e-3, p), lift(2.0e-4, p), lift(1.0, p)))
    events = []
    for sim in (sim_c, sim_i):
        cap = sim.cfg.capillary
        bundle = CapillaryBundle(cap.bores, cap.z0, cap.z1)
        origin = (cap.bores[0]["center"][0], cap.bores[0]["center"][1], cap.z0)
        events.append(bundle.next_event(origin, d))
    (k1, t1, P1, n1), (k2, t2, P2, n2) = events
    assert k1 == k2 == "reflect"
    assert abs(float(t1 - t2)) / float(t1) < 1e-18
    assert max(abs(float(x - y)) for x, y in zip(n1, n2)) < 1e-15


def test_ellipsoid_focus_opl_degeneracy():
    # Ellipse property: every F1 -> wall -> F2 path is exactly 2A; the traced
    # OPL to the focal-plane screen must reproduce 2A to full precision.
    A, b, zc = 0.03, 7.5e-5, 0.02
    k = (b / A) ** 2
    sim = _cap_sim([{"center": [0.0, 0.0],
                     "r2_poly": [b * b - k * zc * zc, 2 * k * zc, -k]}],
                   z0=0.015, z1=0.025)
    p = sim.cfg.precision
    f = NumberContext(p).eval(f"(({A})^2-({b})^2)^0.5")
    src = (lift(0.0, p), lift(0.0, p), lift(zc, p) - f)
    cap = sim.cfg.capillary
    bundle = CapillaryBundle(cap.bores, cap.z0, cap.z1)
    # aim at the wall band: z*=0.018, r(z*) = sqrt(r2(0.018))
    r_star = math.sqrt(b * b - k * (0.018 - zc) ** 2)
    target = (lift(r_star, p), lift(0.0, p), lift(0.018, p))
    d = vunit((target[0] - src[0], target[1] - src[1], target[2] - src[2]))
    screen_z = lift(zc, p) + f
    tr = trace_ray(src, d, bundle, screen_z, 10)
    assert tr.fate == "screen" and len(tr.reflections) == 1
    assert float(tr.reflections[0][1]) < 3.0e-3         # grazing < theta_c
    assert abs(float(tr.opl) - 2.0 * A) < 1e-20
    assert math.hypot(float(tr.point[0]), float(tr.point[1])) < 1e-12


def test_bore_config_validation():
    good = {"center": [0.0, 0.0], "radius": 1e-6}
    for bad in (
        {"center": [0.0, 0.0]},                                   # no geometry
        {"radius": 1e-6, "r2_poly": [1e-12]},                     # conflict
        {"surface": "x^2+y^2-1", "engine_method": "subdivision"},  # no aim_radius
        {"surface": "x^2+y^2-1", "aim_radius": 1e-6},            # no engine_method
        {"radius": 1e-6, "engine_method": "subdivision"},         # only for surface
        {"radius": 1e-6, "sides": 2},                             # sides < 3
        {"radius": 1e-6, "bend": {"radius": 1.0}},                # bend w/o toward
        {"radius": 1e-6, "bend": {"radius": 1.0, "toward": [1, 0]}, "sides": 6},
    ):
        with pytest.raises(ValueError):
            _cap_sim([good, bad])


def test_vcz_reference_sane():
    assert vcz_mu(0.0, "gaussian", 2e-6, 1.55e-10, 0.14) == 1.0
    assert vcz_mu(5e-6, "gaussian", 2e-6, 1.55e-10, 0.14) < 0.1


# --------------------------------------------- quartic solver & tolerance kit


def _monic_quartic(roots, p):
    """Monic mp quartic with the given integer roots (exact coefficients)."""
    cs = [1]
    for r in roots:
        cs = [a - r * b for a, b in zip(cs + [0], [0] + cs)]
    return tuple(NumberContext(p)(str(v)) for v in cs)


def test_quartic_newton_accuracy_scales_with_precision():
    # stop threshold is 10^-max(24, p//2): a fixed 24-digit cap would leave
    # ~1e-48 error at every precision and fail the p >= 64 bounds
    for p, bound in ((32, "1e-45"), (64, "1e-60"), (256, "1e-200")):
        t = _quartic_first(_monic_quartic((1, 2, 3, 4), p), 10.0)
        assert t is not None
        assert abs(t - NumberContext(p)("1")) < NumberContext(p)(bound)


def test_quartic_bisection_scales_with_precision():
    # rescue path: 8 + p*log2(10) halvings shrink the bracket to ~10^-p;
    # the old fixed 90 gave only ~1e-27 of the bracket at any precision
    for p, bound in ((32, "1e-30"), (256, "1e-240")):
        t = _first_crossing(_monic_quartic((1, 2, 3, 4), p), 10.0)
        assert t is not None
        assert abs(t - NumberContext(p)("1")) < NumberContext(p)(bound)


def test_float_seeds_window_and_complex_filter():
    # (t^2+1)(t-3)(t-4): the genuinely complex pair is dropped, real kept
    seeds = _float_seeds([1.0, -7.0, 13.0, -7.0, 12.0], 10.0)
    assert [round(s) for s in seeds] == [3, 4]
    # window cap: only roots inside (eps/2, t_capf] survive
    seeds = _float_seeds([1.0, -10.0, 35.0, -50.0, 24.0], 2.5)
    assert [round(s) for s in seeds] == [1, 2]


def test_quartic_first_empty_window_returns_none():
    # all roots beyond t_capf, no sign change inside -> honest None
    assert _quartic_first(_monic_quartic((5, 6, 7, 8), 32), 2.0) is None


def test_on_wall_point_counts_inside():
    # _INSIDE_TOL: a reflection point sits exactly ON the wall; float rounding
    # of dx^2+dy^2 vs a^2 must not flip it outside (coin-flip absorption)
    p = 32
    zero = NumberContext(p)("0")
    a = float(NumberContext(p)("6e-6"))
    cyl = CylinderWall((zero, zero), NumberContext(p)("6e-6"))
    rev = RevolutionWall("revolution", (zero, zero),
                         (NumberContext(p)("6e-6") * NumberContext(p)("6e-6"), zero, zero))
    poly = PolygonWall((zero, zero), NumberContext(p)("6e-6"), 6, zero)
    for wall in (cyl, rev, poly):
        assert wall.inside(a, 0.0, 0.0)
        assert not wall.inside(a * (1 + 1e-6), 0.0, 0.0)


def test_config_yaml_file_compat(tmp_path):
    # Public constructor: yaml_file by keyword, positionally, and defaulted.
    from formula.capsysred.config import Config, load
    assert Config({}, yaml_file="cfg.yaml").yaml_file == "cfg.yaml"
    assert Config({}, "cfg.yaml").yaml_file == "cfg.yaml"
    assert Config({}).yaml_file is None
    path = tmp_path / "scene.yaml"
    path.write_text("seed: 7\n", encoding="utf-8")
    assert load(path).yaml_file == "scene.yaml"      # pathlib input, basename


def test_implicit_engine_method_config_wiring():
    # Each implicit bore owns its root finder; typed walls reject that option.
    from formula.capsysred.config import load
    from formula.capsysred.rays import geometry_metadata
    assert "engine_method" not in load({}).raw["trace"]
    with pytest.raises(ValueError, match="trace.engine_method was removed"):
        load({"trace": {"engine_method": "subdivision"}})
    for unsupported in ("newton", "auto"):
        with pytest.raises(ValueError):
            load({"capillary": {
                "source": CAPILLARY_SOURCE,
                "bores": [{"surface": "x^2+y^2-36",
                           "aim_radius": 6.0e-6,
                           "engine_method": unsupported}],
            }})
    cfg = load({"capillary": {
        "source": CAPILLARY_SOURCE,
        "bores": [{"surface": "x^2+y^2-36",
                   "aim_radius": 6.0e-6,
                   "engine_method": "sturm"}],
    }})
    bundle = CapillaryBundle(cfg.capillary.bores, cfg.capillary.z0,
                             cfg.capillary.z1)
    assert bundle.walls[0].method == "sturm"
    subdivision = load({"capillary": {
        "source": CAPILLARY_SOURCE,
        "bores": [{
            "surface": "x^2+y^2-36", "aim_radius": 6.0e-6,
            "engine_method": "subdivision",
        }],
    }})
    assert geometry_metadata(cfg) != geometry_metadata(subdivision)


def test_removed_lloyd_config_is_rejected():
    from formula.capsysred.config import load

    with pytest.raises(ValueError, match="lloyd was removed.*stages 4 and 5"):
        load({"lloyd": {}})


def test_top_level_source_is_rejected():
    from formula.capsysred.config import load

    with pytest.raises(ValueError, match="top-level source was removed"):
        load({"source": FREE_SOURCE})


@pytest.mark.parametrize("text", ["false", "0", "[]", "''"])
def test_yaml_config_must_be_a_mapping(tmp_path, text):
    from formula.capsysred.config import load

    path = tmp_path / "config.yaml"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="config must be a mapping"):
        load(path)


@pytest.mark.parametrize("scene", ["free", "capillary"])
def test_configured_scene_requires_source_mapping(scene):
    from formula.capsysred.config import load

    with pytest.raises(ValueError, match=rf"{scene}\.source must be a mapping"):
        load({scene: {}})


@pytest.mark.parametrize("scene", ["free", "capillary"])
@pytest.mark.parametrize(
    "missing", ["shape", "size", "position", "n_modes", "n_rays"]
)
def test_scene_source_common_fields_are_all_required(scene, missing):
    from formula.capsysred.config import load

    source = dict(FREE_SOURCE)
    source.pop(missing)
    with pytest.raises(
            ValueError,
            match=rf"{scene}\.source is missing required fields.*{missing}"):
        load({scene: {"source": source}})


@pytest.mark.parametrize("scene", ["free", "capillary"])
@pytest.mark.parametrize("missing", ["grid_n", "grid_step"])
def test_grid_source_requires_grid_fields(scene, missing):
    from formula.capsysred.config import load

    source = {
        **FREE_SOURCE,
        "shape": "grid",
        "grid_n": 3,
        "grid_step": 1.0e-6,
    }
    source.pop(missing)
    with pytest.raises(
            ValueError,
            match=rf"{scene}\.source is missing required fields.*{missing}"):
        load({scene: {"source": source}})


@pytest.mark.parametrize(("raw", "scenes"), [
    ({}, set()),
    ({"free": {"source": FREE_SOURCE}}, {"free"}),
    ({"capillary": {"source": CAPILLARY_SOURCE}}, {"capillary"}),
    (TINY, {"free", "capillary"}),
])
def test_scene_sections_control_raw_geometry_and_budgets(raw, scenes):
    from formula.capsysred.config import load
    from formula.capsysred.rays import geometry_metadata

    cfg = load(raw)
    geometry = geometry_metadata(cfg)
    assert "source" not in cfg.raw
    assert "source" not in geometry
    assert {s for s in ("free", "capillary") if s in cfg.raw} == scenes
    assert {s for s in ("free", "capillary") if s in geometry} == scenes
    assert (cfg.free_source is not None) == ("free" in scenes)
    assert (cfg.free_screen is not None) == ("free" in scenes)
    assert (cfg.capillary is not None) == ("capillary" in scenes)
    for scene in scenes:
        assert geometry[scene]["source"] == cfg.raw[scene]["source"]


@pytest.mark.parametrize("stage", [9, 14])
def test_capillary_stage_preflight_rejects_missing_capillary_scene(
        tmp_path, stage):
    sim = Simulation.from_dict({"free": {"source": FREE_SOURCE}})
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=r"configured capillary\.source"):
        sim.run(str(out), stages=[stage])
    assert not out.exists()


@pytest.mark.parametrize("stage", [1])
def test_scene_stage_preflight_rejects_empty_config(tmp_path, stage):
    sim = Simulation.from_dict({})
    out = tmp_path / "out"
    with pytest.raises(
            ValueError,
            match=r"require(?:s)? a free or capillary scene"):
        sim.run(str(out), stages=[stage])
    assert not out.exists()


def test_trace_preflight_rejects_empty_config(tmp_path):
    sim = Simulation.from_dict({})
    trace_out = tmp_path / "trace"
    with pytest.raises(ValueError, match="no scene to trace"):
        _record(sim, trace_out)
    assert not trace_out.exists()


@pytest.mark.parametrize("stage", [4, 5, 6, 10, 12])
def test_removed_stages_are_rejected_by_api_and_cli(tmp_path, stage):
    from formula.capsysred.__main__ import main

    out = tmp_path / "out"
    with pytest.raises(ValueError, match="unknown stages"):
        Simulation.from_dict(TINY).run(str(out), stages=[stage])
    assert not out.exists()
    config_path = tmp_path / "config.yaml"
    config_path.write_text(json.dumps(TINY), encoding="utf-8")
    with pytest.raises(SystemExit):
        main([str(config_path), "-o", str(out), "--stages", str(stage)])


def test_validate_partial_override_keeps_defaults():
    from formula.capsysred.config import DEFAULTS, load

    cfg = load({"validate": {"n_rays": 17}})
    assert cfg.validate_rays == 17
    assert cfg.validate_reference is HitMethod.PYTHON_CLOSED_FORM
    assert cfg.validate_methods == (HitMethod.CPP_CLOSED_FORM,
                                    HitMethod.SUBDIVISION)
    assert load(DEFAULTS).validate_methods == cfg.validate_methods
    assert load(load({}).raw).validate_methods == cfg.validate_methods


def test_validate_rejects_duplicate_methods():
    from formula.capsysred.config import load

    with pytest.raises(ValueError, match="methods must not contain duplicates"):
        load({"validate": {"methods": ["sturm", "sturm"]}})


@pytest.mark.parametrize("n_rays", [0, -1])
def test_validate_rejects_nonpositive_ray_count(n_rays):
    from formula.capsysred.config import load

    with pytest.raises(ValueError, match="n_rays must be at least 1"):
        load({"validate": {"n_rays": n_rays}})


def test_per_line_fresnel_mono_rejected():
    # explicit key with a single line is a config error; multi-line modes accept it
    from formula.capsysred.config import load

    with pytest.raises(ValueError, match="per_line_fresnel"):
        load({"spectrum": {"mode": "monochromatic", "per_line_fresnel": True}})
    with pytest.raises(ValueError, match="per_line_fresnel"):
        load({"spectrum": {"per_line_fresnel": False}})  # default mode is mono
    band = {"mode": "gaussian", "rel_fwhm": 2.0e-4, "n_lines": 3, "n_sigma": 3.0}
    assert load({"spectrum": band}).per_line_fresnel
    assert not load({"spectrum": {**band, "per_line_fresnel": False}}).per_line_fresnel


def test_precision_target_config():
    # default p - 2 on straight bores; a torus bore subtracts the conditioning
    # loss ceil(2*log10(R/a) + log10(1/theta_c) + 2); explicit values above
    # the ceiling warn
    import warnings
    from formula.capsysred.config import load
    assert load({}).precision_target == 30
    bent = {"precision": 64, "capillary": {
        "source": CAPILLARY_SOURCE,
        "bores": [
            {"center": [0.0, 0.0], "radius": 6.0e-6,
             "bend": {"radius": 8625.0, "toward": [1.0, 0.0]}},
        ],
    }}
    cfg = load(bent)
    assert cfg.precision_target_auto and cfg.precision_target_loss == 23
    assert cfg.precision_target == 39
    # theta_c is taken at the hardest spectral line: 24 keV -> theta_c/3
    hard = load({**bent, "spectrum": {"mode": "lines", "lines": [
        {"energy_kev": 8.0}, {"energy_kev": 24.0, "weight": 0.2}]}})
    assert hard.precision_target_loss == 24 and hard.precision_target == 38
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cfg = load({**bent, "precision_target": 45})
    assert not cfg.precision_target_auto and cfg.precision_target == 45
    assert any("ceiling 39" in str(w.message) for w in caught)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        assert load({**bent, "precision_target": 32}).precision_target == 32
    assert not caught


def test_sturm_engine_matches_closed_form_hit():
    # the polynomial wall expr_um is exactly Sturm's domain: the cross-check
    # must agree with the closed-form hit as tightly as subdivision does
    sim = Simulation.from_dict(TINY)
    cap = sim.cfg.capillary
    bundle = CapillaryBundle(cap.bores, cap.z0, cap.z1)
    p = sim.cfg.precision
    d = vunit((lift(1.0e-3, p), lift(2.0e-4, p), lift(1.0, p)))
    origin = (cap.bores[0]["center"][0], cap.bores[0]["center"][1], cap.z0)
    kind, t_fast, _, _ = bundle.next_event(origin, d)
    assert kind == "reflect"
    t_engine = engine_hit_t(bundle.walls[0].expr_um, origin, d, 0.08,
                            method="sturm")
    assert abs(float(t_fast - t_engine)) / float(t_fast) < 1e-25


def test_stage9_hit_methods_agree_on_cylinder(tmp_path):
    # every method must reproduce the python hit t and its pass/reflect calls
    raw = {**TINY, "validate": {
        "n_rays": 100, "methods": [HitMethod.CPP_CLOSED_FORM,
                                   HitMethod.SUBDIVISION, HitMethod.STURM]}}
    yaml_file = tmp_path / "stage9.yaml"
    yaml_file.write_text(json.dumps(raw), encoding="utf-8")
    sim = Simulation.from_yaml(yaml_file)
    result = sim.run(str(tmp_path), stages=[9])
    assert "hit-validation/hit-validation.jsonl" in result["files"]
    assert "hit-validation/meta.json" in result["files"]
    with open(tmp_path / "hit-validation" / "hit-validation.jsonl") as fh:
        rows = [json.loads(line) for line in fh]
    assert len(rows) == 100          # one record per emitted ray
    assert {row["reference_method"] for row in rows} == {
        "python-closed-form"}
    with open(tmp_path / "hit-validation" / "meta.json") as fh:
        meta = json.load(fh)
    from formula import __version__
    assert meta == {
        "capsysred_version": __version__,
        "yaml_file": "stage9.yaml",
        "validation": {
            "n_rays": 100,
            "reference": "python-closed-form",
            "methods": ["cpp-closed-form", "subdivision", "sturm"],
            "precision": 32,
            "precision_target": 30,
        },
    }
    res = sim.results["validate"]
    assert res["native"] and res["stats"]["hits"] > 0
    for name, s in res["per"].items():
        assert s["n"] == res["stats"]["hits"], name
        assert s["missing"] == 0 and s["extra"] == 0, name
        assert s["max_rel"] < 1e-20, name


def test_stage9_rejects_when_no_comparison_method_is_runnable():
    from formula.capsysred.stages.validate import run_validate_stage

    sim = Simulation.from_dict({
        "capillary": {
            "source": CAPILLARY_SOURCE,
            "bores": [{"surface": "x^2+y^2-36",
                       "aim_radius": 6.0e-6,
                       "engine_method": "subdivision"}],
        },
        "validate": {"n_rays": 1, "reference": "sturm",
                     "methods": ["cpp-closed-form"]},
    })
    with pytest.raises(
            ValueError,
            match="no runnable comparison methods"):
        run_validate_stage(sim, 1)


def test_stage9_mixed_bundle_disables_closed_forms_globally():
    # Stage 9 compares one common method set across the whole bundle: one
    # implicit wall therefore disables both closed-form methods everywhere.
    from formula.capsysred.stages.validate import run_validate_stage

    sim = Simulation.from_dict({
        "capillary": {
            "source": CAPILLARY_SOURCE,
            "bores": [
                {"center": [-6.0e-6, 0.0], "radius": 3.0e-6},
                {"center": [6.0e-6, 0.0], "surface": "(x-6)^2+y^2-9",
                 "aim_radius": 3.0e-6, "engine_method": "subdivision"},
            ],
        },
        "validate": {
            "reference": "sturm",
            "methods": ["python-closed-form", "cpp-closed-form",
                        "subdivision"],
        },
    })
    result = run_validate_stage(sim, 1)
    assert not result["native"]
    assert tuple(result["per"]) == (HitMethod.SUBDIVISION,)


def test_trace_then_replay(tmp_path):
    # trace_v3 records rays-modes/; replay reads it back with no tracing
    _record(TINY, tmp_path)
    sim = Simulation.from_dict(TINY)
    sim.replay(str(tmp_path / "rays-modes"), str(tmp_path / "replay"), stages=[14])
    assert sim.results["stage14:capillary"]["stats"]["emitted"] > 0


def test_existing_rays_without_sidecar_is_refused_without_mutation(tmp_path):
    _record(TINY, tmp_path)
    archive = tmp_path / "rays-modes"
    index = archive / "rays-index.jsonl"
    (archive / "rays-fingerprint.yaml").unlink()
    before = index.read_bytes()

    with pytest.raises(ValueError, match="rays-fingerprint.yaml"):
        Simulation.from_dict(TINY).run(str(tmp_path), stages=[14])

    assert index.read_bytes() == before
    assert not (archive / "rays-fingerprint.yaml").exists()


def test_rays_file_geometry_change_is_never_overwritten(tmp_path):
    # A stale recording must survive a mismatched run or trace byte-for-byte.
    _record(TINY, tmp_path)
    archive = tmp_path / "rays-modes"
    index, fingerprint = archive / "rays-index.jsonl", archive / "rays-fingerprint.yaml"
    original, original_fp = index.read_bytes(), fingerprint.read_bytes()
    changed = dict(TINY, capillary=dict(TINY["capillary"], z1=0.04))
    with pytest.raises(ValueError, match="remove"):
        Simulation.from_dict(changed).run(str(tmp_path), stages=[14])
    with pytest.raises(ValueError, match="differs from the archive"):
        _record(changed, tmp_path)
    assert index.read_bytes() == original
    assert fingerprint.read_bytes() == original_fp


def test_unreadable_rays_archive_is_never_overwritten(tmp_path):
    archive = tmp_path / "rays-modes"
    archive.mkdir()
    fingerprint = archive / "rays-fingerprint.yaml"
    original = b"not: [yaml"
    fingerprint.write_bytes(original)
    with pytest.raises(ValueError, match="invalid v3 rays archive"):
        Simulation.from_dict(TINY).run(str(tmp_path), stages=[14])
    assert fingerprint.read_bytes() == original
    assert not (archive / "rays-index.jsonl").exists()


def test_truncated_rays_file_is_never_appended_or_overwritten(tmp_path):
    from formula.capsysred import rays_v3
    _record(TINY, tmp_path)
    archive = str(tmp_path / "rays-modes")
    entry = rays_v3.load_index(archive).sections("capillary", 0)[0]
    path = tmp_path / "rays-modes" / "modes" / entry.file
    path.write_bytes(path.read_bytes()[:-8])  # remove the gzip footer
    broken = path.read_bytes()
    index_bytes = (tmp_path / "rays-modes" / "rays-index.jsonl").read_bytes()

    with pytest.raises(ValueError, match="truncated or corrupt|sha256"):
        Simulation.from_dict(TINY).run(str(tmp_path), stages=[14])
    from formula.capsysred.trace_v3 import verify
    with pytest.raises(ValueError, match="truncated or corrupt|sha256"):
        verify(archive, jobs=1, log=lambda m: None)

    assert path.read_bytes() == broken
    assert (tmp_path / "rays-modes" / "rays-index.jsonl").read_bytes() == index_bytes


def test_conflicting_sidecar_does_not_create_rays_file(tmp_path):
    from formula.capsysred import rays_v3
    archive = tmp_path / "rays-modes"
    rays_v3.write_fingerprint(str(archive), {"format": 3, "geometry": {"stale": True}})
    with pytest.raises(ValueError, match="remove it manually"):
        _record(TINY, tmp_path)
    assert not (archive / "rays-index.jsonl").exists()
    assert not (archive / "modes").exists() or not any((archive / "modes").iterdir())


def test_conflicting_sidecar_is_never_overwritten(tmp_path):
    import yaml
    from formula.capsysred import rays_v3
    _record(TINY, tmp_path)
    archive = str(tmp_path / "rays-modes")
    index_bytes = (tmp_path / "rays-modes" / "rays-index.jsonl").read_bytes()
    wrong = rays_v3.read_fingerprint(archive)
    wrong["geometry"]["seed"] += 1
    fingerprint = tmp_path / "rays-modes" / "rays-fingerprint.yaml"
    fingerprint.write_text(yaml.safe_dump(wrong, sort_keys=False), encoding="utf-8")
    wrong_bytes = fingerprint.read_bytes()

    with pytest.raises(ValueError, match="remove"):
        Simulation.from_dict(TINY).run(str(tmp_path), stages=[14])
    assert (tmp_path / "rays-modes" / "rays-index.jsonl").read_bytes() == index_bytes
    assert fingerprint.read_bytes() == wrong_bytes


def test_metadata_equal_is_type_strict():
    from formula.capsysred.rays import metadata_equal
    assert metadata_equal({"a": [1, {"b": "c"}]}, {"a": [1, {"b": "c"}]})
    assert not metadata_equal({"value": 1}, {"value": 1.0})
    assert not metadata_equal({"value": True}, {"value": 1})


def test_geometry_metadata_and_fingerprint_are_structured():
    from formula.capsysred.config import load
    from formula.capsysred.rays import geometry_metadata
    from formula.capsysred.trace_v3 import archive_fingerprint

    cfg = load(TINY)
    geometry = geometry_metadata(cfg)
    fingerprint = archive_fingerprint(cfg)
    assert fingerprint["geometry"] == geometry
    assert fingerprint["format"] == 3 and fingerprint["rng"]["scheme"] == "lattice-v1"
    assert "lean" not in fingerprint and "budgets" not in fingerprint
    assert geometry["max_bounces"] == cfg.max_bounces
    assert geometry["screen"] == cfg.raw["screen"]
    assert "source" not in geometry
    assert geometry["free"]["source"] == cfg.raw["free"]["source"]
    assert (geometry["capillary"]["source"]
            == cfg.raw["capillary"]["source"])
    assert "lloyd" not in geometry
    assert "screens" not in geometry["capillary"]

    with_extra_screen = load({
        **TINY,
        "capillary": {
            **TINY["capillary"],
            "screens": [{"z": 0.052}],
        },
    })
    assert geometry_metadata(with_extra_screen) == geometry
    physics_change = load({
        **TINY,
        "material": "glass_oe2012",
        "trace": {"lean_rays": True},
    })
    assert geometry_metadata(physics_change) == geometry
    assert archive_fingerprint(physics_change)["lean"] is True

    geometry["screen"]["z"] = -1
    assert cfg.raw["screen"]["z"] != -1  # The fingerprint owns a detached copy.


def test_rays_file_survives_added_screens(tmp_path):
    # extra screens are post-trace re-binning: the fingerprint ignores them
    _record(Simulation.from_dict(TINY), str(tmp_path))
    cap = dict(TINY["capillary"], screens=[{"z": 0.08}])
    sim = Simulation.from_dict({**TINY, "capillary": cap})
    sim.run(str(tmp_path), stages=[14])
    assert {"stage14:capillary", "stage14:capillary-s1"} <= set(sim.results)


def test_stage1_one_scheme_shows_extra_screens(tmp_path):
    cap = dict(TINY["capillary"], screens=[{"z": 0.08}])
    result = Simulation.from_dict({**TINY, "capillary": cap}).run(
        str(tmp_path), stages=[1])
    schemes = sorted(f for f in result["files"] if "scheme" in f)
    assert schemes == ["01-scheme.svg", "01a-scheme-traced.svg"]
    assert "screen 1" in (tmp_path / "01a-scheme-traced.svg").read_text()


def test_extra_screen_inside_optic_rejected():
    cap = dict(TINY["capillary"], screens=[{"z": 0.01}])
    with pytest.raises(ValueError, match="screens"):
        Simulation.from_dict({**TINY, "capillary": cap})


_IMPLICIT_PAIR = [
    {"center": [0.0, 0.0], "surface": "x^2+y^2-9", "aim_radius": 3.0e-6,
     "engine_method": "subdivision"},
    {"center": [1.2e-5, 0.0], "surface": "(x-12)^2+y^2-9",
     "aim_radius": 3.0e-6, "engine_method": "subdivision"},
]


def test_replay_ignores_recorded_scenes_absent_from_config(tmp_path):
    recorded = tmp_path / "recorded"
    _record(Simulation.from_dict(TINY), str(recorded))
    capillary_only = {
        "screen": TINY["screen"],
        "capillary": TINY["capillary"],
    }
    sim = Simulation.from_dict(capillary_only)
    sim.replay(str(recorded / "rays-modes"), str(tmp_path / "replay"), stages=[14])
    assert "stage14:capillary" in sim.results


def test_replay_rebins_records_onto_the_config_grid(tmp_path):
    # file pixel ids belong to the recording grid; a replay onto a config
    # with another screen grid must re-bin them, not trust them
    _record(Simulation.from_dict(TINY), str(tmp_path / "rec"))
    other = dict(TINY, capillary=dict(TINY["capillary"],
                                      screen={"nx": 5, "ny": 7}))
    direct = Simulation.from_dict(other)
    _record(direct, str(tmp_path / "direct"))
    direct.run(str(tmp_path / "direct"), stages=[14])
    rep = Simulation.from_dict(other)
    rep.replay(str(tmp_path / "rec" / "rays-modes"),
               str(tmp_path / "rep"), stages=[14])
    a, b = (s.results["stage14:capillary"] for s in (direct, rep))
    assert a["rows"] == b["rows"]
    for key in ("intensity", "density"):
        assert a["maps"][key] == b["maps"][key], key


def test_grid_source_draws_weighted_nodes():
    # importance draws land on the fixed lattice with gaussian-weighted rates
    import random
    from formula.capsysred.config import SourceCfg
    from formula.capsysred.source import Source

    cfg = SourceCfg({"shape": "grid", "size": 2.1e-6, "grid_n": 7,
                     "grid_step": 1.5085e-6, "position": [0.0, 0.0, -0.03],
                     "n_modes": 49, "n_rays": 10}, NumberContext(32))
    src = Source(cfg, random.Random(7))
    counts = {}
    for _ in range(20000):
        o = src.mode_origin()
        counts[(float(o[0]), float(o[1]))] = counts.get((float(o[0]), float(o[1])), 0) + 1
    xs = sorted({x for x, _ in counts})
    assert len(counts) <= 49 and len(xs) <= 7
    step = xs[1] - xs[0]
    assert math.isclose(step, 1.5085e-6, rel_tol=1e-9)
    # corner node sits at the printed 6.4 um max radial position
    assert math.isclose(math.hypot(min(xs), min(xs)), 6.4e-6, rel_tol=1e-3)
    # center outdraws the corner by the weight ratio exp(dr^2/2s^2) ~ 104
    assert counts[(0.0, 0.0)] > 20 * counts.get((min(xs), min(xs)), counts[(0.0, 0.0)] // 100 + 1)


# ---------------------------------------- tracer audit xfails (2026-07-31)


def test_funnel_near_zero_lead_finds_grazing_chord():
    # straight taper with a bf = 1e-20 residue; tangent chord dipping
    # 1e-5*r0 (60 pm, grazing sine ~4.5 mrad — physical range) into the
    # wall at z = 0.01. The exact-sign scan of the same polynomial gives
    # the crossing pair [2.7398251603e-4, 3.2601316396e-4].
    from formula.capsysred.shared.nums import lift, vadd, vdot, vscale, vsub, vunit
    from formula.capsysred.walls.wall_funnel import FunnelWall

    def N(v, p=96):
        return lift(str(v), p)

    r0, af, bf = N("6e-6"), N("-6.0"), N("1e-20")
    zt, s_az, delta_rel, back = N("0.01"), N("1e-3"), N("1e-5"), N("3e-4")
    one, zero = N(1), N(0)
    f = one + zt * (af + zt * bf)
    fp = af + 2 * bf * zt
    rt = r0 * f
    Pt = (rt, zero, zt)
    nhat = vunit((rt, zero, zero - r0 * r0 * f * fp))
    d0 = (zero, s_az, one)
    dhat = vunit(vsub(d0, vscale(nhat, vdot(d0, nhat))))
    O = vsub(vadd(Pt, vscale(nhat, zero - r0 * delta_rel)),
             vscale(dhat, back))
    n32 = lambda v: lift(str(v), 32)
    wall = FunnelWall((n32(0), n32(0)), n32("6e-6"), (n32(0), n32(0)),
                      (n32("-6.0"), n32("1e-20")), n32(0))
    hit = wall.hit(tuple(n32(c) for c in O), tuple(n32(c) for c in dhat),
                   n32("1e-3"))
    assert hit is not None
    assert abs(float(hit[0]) - 2.7398251603e-4) < 1e-9


@pytest.mark.xfail(strict=True, reason="audit 2026-07-31, reframed 2026-11-02: the "
                   "throat's double root exists in exact algebra, but rounding of the "
                   "constructed quartic coefficients (w0/w1 at this precision) moves it "
                   "off the real axis — the stored polynomial provably has no crossing, "
                   "so the strict root contract cannot flag it; catching this needs "
                   "interval coefficients")
def test_funnel_pinch_axial_ray_does_not_tunnel():
    # taper radius r0*f crosses zero at z = 1/6 inside [0, 0.3]: a closed
    # throat. The on-axis ray must not come out the other side.
    sim = _cap_sim([{"center": [0.0, 0.0], "radius": 6.0e-6,
                     "funnel": {"g": [0.0, 0.0], "f": [-6.0, 0.0]}}],
                   z0=0.0, z1=0.3, screen={"z": 0.4})
    cap = sim.cfg.capillary
    bundle = CapillaryBundle(cap.bores, cap.z0, cap.z1)
    p = cap.z0.precision
    zero, one = NumberContext(p)("0"), NumberContext(p)("1")
    res = trace_ray((zero, zero, NumberContext(p)("-0.01")), (zero, zero, one),
                    bundle, NumberContext(p)("0.4"), 200)
    assert res.fate == "absorbed"


@pytest.mark.xfail(strict=True, reason="audit 2026-07-31: past the pinch "
                   "f < 0 but r^2 > 0 — the mirror ghost cone counts as "
                   "bore interior")
def test_funnel_inside_stays_closed_past_pinch():
    from formula.capsysred.shared.nums import lift
    from formula.capsysred.walls.wall_funnel import FunnelWall
    n32 = lambda v: lift(str(v), 32)
    wall = FunnelWall((n32(0), n32(0)), n32("6e-6"), (n32(0), n32(0)),
                      (n32("-6.0"), n32(0)), n32(0))
    assert not wall.inside(1.0e-6, 0.0, 0.2)   # r(0.2) = -1.2e-6: ghost


def test_torus_graze_pair_survives_seed_floor():
    # in-plane grazing chord dipping 2.371e-21*a into the inner wall of a
    # bent bore (R = 0.5, a = 6e-6): the exact quartic has the crossing
    # pair at t ~ 2.4495e-3 (dense exact-sign scan); at delta = 1e-20*a
    # hit() still returns it, one step below it tunnels.
    from formula.capsysred.shared.nums import lift
    from formula.capsysred.walls.wall_torus import TorusWall
    N = lambda v: lift(str(v), 32)
    a, R = N("6e-6"), N("0.5")
    wall = TorusWall((N(0), N(0)), a, R, (N(1), N(0)), N(0))
    delta = N("2.371e-21") * a
    dz = (R - a - delta) / R
    dx = (N(1) - dz * dz).sqrt()
    O, d = (N(0), N(0), N(0)), (dx, N(0), dz)
    for cap in ("0.1", "4e-3"):
        hit = wall.hit(O, d, N(cap))
        assert hit is not None
        assert abs(float(hit[0]) - 2.4494823940579796e-3) < 1e-8


def test_native_quartic_first_matches_python_at_eps_t_edge():
    from formula import _formula
    from formula.capsysred.walls import wall_torus as wt
    from formula.capsysred.shared.nums import lift
    if not hasattr(_formula, "trace_dbg_quartic_first"):
        pytest.skip("debug binding missing from the built .so")
    P = 32
    r = lift("0.99999999999999999e-12", P)   # binary 1e-12 < r <= decimal
    assert float(r) == 1e-12
    roots = [r] + [lift(v, P) for v in ("0.002", "-0.001", "0.05")]
    N = NumberContext(P)
    c = [N("1")]
    for rt in roots:
        nc = [N("0") for _ in range(len(c) + 1)]
        for i, v in enumerate(c):
            nc[i] = nc[i] + v
            nc[i + 1] = nc[i + 1] - v * rt
        c = nc
    py = wt._quartic_first(tuple(c), 0.1)
    nat = _formula.trace_dbg_quartic_first(tuple(c), 0.1)
    assert (py is None) == (nat is None)
    assert float(py) == float(nat)


def test_scene_stream_refuses_thinned_recording(tmp_path, write_v3_archive):
    # Missing rows must fail even after consuming a valid scene prefix.
    from types import SimpleNamespace
    from formula.capsysred import rays_v3
    from formula.capsysred.rays import RaysReader, _counted, scene_stream

    path = tmp_path / "rays-modes"
    modes = {mode: [
        {"stage": "free", "mode": mode, "ray": ray, "fate": "lost",
         "pixel": None, "opl": "0.1", "sins": []} for ray in range(3)
    ] for mode in range(2)}
    index = write_v3_archive(path, {"free": {"source": FREE_SOURCE}},
                             {"free": modes})
    sim = SimpleNamespace(rays=RaysReader(str(path)))
    src = SimpleNamespace(budget=lambda: (2, 3))
    records, source = scene_stream(sim, "free", src, None, None, None)
    assert source == "file" and len(list(records)) == 6

    section = rays_v3.section_path(path, index.sections("free", 1)[0])
    with gzip.open(section, "rb") as fh:
        lines = fh.readlines()
    del lines[-2]
    with gzip.open(section, "wb") as fh:
        fh.writelines(lines)
    records, _ = scene_stream(sim, "free", src, None, None, None)
    assert next(records).mode == 0
    with pytest.raises(ValueError, match="section trailer contradicts the index"):
        list(records)
    with pytest.raises(ValueError, match="rewritten or truncated"):
        list(_counted(iter([1, 2]), 3, "free", str(path)))


def test_multi_rays_reader_propagates_lean_from_every_part(tmp_path, write_v3_archive):
    from formula.capsysred.rays import MultiRaysReader, require_full_rows

    def recording(name, lean):
        path = tmp_path / name / "rays-modes"
        rows = [{
            "stage": "free", "mode": 0, "ray": 0, "fate": "lost",
            "pixel": None, "opl": 0.1 if lean else "0.1", "sins": [],
        }]
        write_v3_archive(path, {"free": {"source": FREE_SOURCE}},
                         {"free": {0: rows}}, lean=lean)
        return str(path)

    full = recording("full", False)
    lean = recording("lean", True)
    for paths in ([full, lean], [lean, full]):
        rays = MultiRaysReader(paths)
        with pytest.raises(ValueError, match="lean"):
            require_full_rows(rays, "file", "number stage")


def _hex_grazing_case():
    from formula.capsysred.shared.units import m_to_um
    from formula.intersect import RaySurface

    p = 32
    expr = ("((x-(0))*(1)+(y-(0))*(0)-(24))"
            "*((x-(0))*(0.49999999999999999999999999999997)"
            "+(y-(0))*(0.86602540378443864676372317075295)-(24))"
            "*((x-(0))*(-0.49999999999999999999999999999997)"
            "+(y-(0))*(0.86602540378443864676372317075295)-(24))"
            "*((x-(0))*(-1)"
            "+(y-(0))*(2.8841971693993751058209749445923e-33)-(24))"
            "*((x-(0))*(-0.49999999999999999999999999999997)"
            "+(y-(0))*(-0.86602540378443864676372317075295)-(24))"
            "*((x-(0))*(0.49999999999999999999999999999997)"
            "+(y-(0))*(-0.86602540378443864676372317075296)-(24))")
    O = tuple(NumberContext(p)(s) for s in
              ("-1.2167386983331492e-08", "2.4448041063369702e-05",
               "-7.67726609566741e-42"))
    d = tuple(NumberContext(p)(s) for s in
              ("2.272177873466233779743747043025e-06",
               "0.00061157517247929563405253923964793",
               "0.99999981298530532006755016828724"))
    t_exit = NumberContext(p)("0.052500009818273306857838382314289")
    t_ref = NumberContext(p)("0.0053382644074804444925814276487202")
    rs = RaySurface(expr, p)
    scale = lift(m_to_um(1), p)
    return rs, scale, O, d, t_exit, t_ref


def test_stage9_sturm_root_pair_hex_grazing():
    from formula.capsysred.stages.validate import _engine_t

    rs, scale, O, d, t_exit, t_ref = _hex_grazing_case()
    t_sturm = _engine_t(rs, scale, O, d, t_exit, HitMethod.STURM)
    assert t_sturm is not None
    assert abs(float((t_sturm - t_ref) / t_ref)) < 1e-25


@pytest.mark.xfail(
    reason="subdivision drops same-sign root pairs (ray 44218); fix pending",
    strict=True)
def test_stage9_subdivision_root_pair_hex_grazing():
    """Pinned bug (2026-08-12): a grazing hex-bore ray loses its wall hit.

    Ray 44218 of A-hex-fold-facet-scatter-100m stage 9: the physical hit and
    an extended-plane crossing share one merged candidate region, g(t) keeps
    one sign at both region ends, and the subdivision refine drops the pair.
    Sturm isolates it. Constants come from replaying the stage-9 rng stream
    (seed 12345) to ray 44218 and printing O/d/full_expr_um at p = 32.
    """
    from formula.capsysred.stages.validate import _engine_t

    rs, scale, O, d, t_exit, t_ref = _hex_grazing_case()
    t_sub = _engine_t(rs, scale, O, d, t_exit, HitMethod.SUBDIVISION)
    assert t_sub is not None, "subdivision dropped the root pair (known bug)"
    assert abs(float((t_sub - t_ref) / t_ref)) < 1e-25


def test_native_beamlet_box_clamps_a_huge_spot():
    # a spot far wider than 2^31 pixels still deposits, clipped to the grid
    from formula.capsysred.native import make_beamlet_grid
    k = 4.0e10
    g = make_beamlet_grid(5, 5, -1e-6, -1e-6, 2e-6, 2e-6, [k], [1.0], [1.0], 3.0)
    g.add(0, 0.0, 0.0, 1.0 + 0j, 0.0, 0.0, complex(0.0, -1e-3), 0j,
          complex(0.0, -1e-3), 1.0e6, 1.0e6)
    assert all(abs(g.at(0, p)) > 0.0 for p in range(25))


def test_recorded_plane_checks_every_union_part():
    # unions: each part's geometry is checked, and one plane is required
    from types import SimpleNamespace
    from formula.capsysred.rays import geometry_metadata
    from formula.capsysred.rays import recorded_plane
    sim = Simulation.from_dict(TINY)
    geo = geometry_metadata(sim.cfg)

    def part(z, z1=None):
        g = json.loads(json.dumps(geo))
        g["capillary"]["screen"]["z"] = z
        if z1 is not None:
            g["capillary"]["z1"] = z1
        return SimpleNamespace(path=f"p{z}", meta={"geometry": g})
    scr = sim.cfg.capillary.screen
    sim.rays = SimpleNamespace(path="u", parts=[part(0.051), part(0.051)])
    assert recorded_plane(sim, "capillary", scr) == 0.051
    sim.rays.parts = [part(0.051), part(0.052)]
    with pytest.raises(ValueError, match="different planes"):
        recorded_plane(sim, "capillary", scr)
    sim.rays.parts = [part(0.051), part(0.051, z1=0.0505)]
    with pytest.raises(ValueError, match="trace geometry"):
        recorded_plane(sim, "capillary", scr)


# ------------------------------------------------- stage 11: shared any-jobs path


def _grid2(nl=1):
    """2-pixel, 1-row unit grid with nl lines; skips when the extension is stale."""
    from formula.capsysred.native import make_beamlet_grid
    g = make_beamlet_grid(2, 1, 0.0, 0.0, 2.0, 1.0, [1.0] * nl, [1.0] * nl,
                          [1.0] * nl, 3.0)
    if g is None or not hasattr(g, "fold_export"):
        pytest.skip("BeamletGrid.fold_export missing from the built extension")
    return g


def _put(g, line, pixel, value):
    if value != 0:
        g.add(line, pixel + 0.5, 0.5, complex(value), 0.0, 0.0, 0j, 0j, 0j, 0.0, 0.0)


def _oracle_vs_shared(modes, nl):
    """Oracle (fold + retained rows + native jackknife) against the shared
    path (fold_export + ExactAccumulator + jackknife_tile) on two pixels,
    reference = pixel 0. Returns ((W, I, (mu, err, dub)) old, same new)."""
    from array import array
    from formula.capsysred.native import exact_accumulator, jackknife_tile
    old, new = _grid2(nl), _grid2(nl)
    acc = exact_accumulator(2)
    w_rows, i_rows, irefs = b"", b"", []
    for fields in modes:
        old.clear()
        new.clear()
        for pixel, per_line in fields.items():
            for line, v in enumerate(per_line):
                _put(old, line, pixel, v)
                _put(new, line, pixel, v)
        iref_old = old.fold([1.0] * nl, 0)
        w_row, i_row, dw, di, iref_new = new.fold_export([1.0] * nl, 0)
        assert iref_new == iref_old
        w_rows += w_row
        i_rows += i_row
        irefs.append(iref_new)
        acc.add(dw, di, array("I", [0, 0]).tobytes())
    # nothing accumulates inside the exporting grid
    assert set(array("d", new.totals()[0])) == {0.0}
    assert set(array("d", new.totals()[1])) == {0.0}
    eps = (16 + nl) * 2.0 ** -24
    w_old, i_old = (array("d", b) for b in old.totals())
    w_new, i_new = (array("d", b) for b in acc.totals())
    jk_old = tuple(bytes(b) for b in old.jackknife(0, eps))
    jk_new = tuple(bytes(b) for b in jackknife_tile(
        w_new.tobytes(), i_new.tobytes(), i_new[0], w_rows, i_rows, irefs, eps)[:3])
    return (list(w_old), list(i_old), jk_old), (list(w_new), list(i_new), jk_new)


def test_stage11_fold_export_equals_fold_on_dyadic_scenes():
    # dyadic amplitudes make the old left fold exact, so the shared
    # path must reproduce totals, mu, sigma and flags byte for byte; the
    # cases cover a dark reference, a sole-mode pixel and n_loo < 2
    scenes = [
        [{0: [1.0], 1: [0.5]}, {0: [0.25], 1: [2.0]}, {0: [1.0], 1: [-0.5]},
         {0: [0.5], 1: [0.125]}],                                    # plain
        [{0: [0.0], 1: [0.5]}, {0: [0.0], 1: [0.25]}],              # dark reference
        [{0: [1.0], 1: [0.5]}, {0: [1.0], 1: [0.0]}, {0: [1.0], 1: [0.0]}],  # sole-mode pixel
        [{0: [1.0], 1: [0.5]}],                                     # n_loo < 2
        [{0: [1.0, 0.5], 1: [0.25, -0.5]}, {0: [0.5, 0.5], 1: [1.0, 0.125]}],  # two lines
    ]
    for modes in scenes:
        nl = len(next(iter(modes[0].values())))
        old, new = _oracle_vs_shared(modes, nl)
        assert old == new, modes


def test_stage11_fold_export_s2_cancellation_and_random_band():
    # the S2 scene (per-line float32 cancellation) and random 41-line modes:
    # i_ref agrees exactly, totals within the M*L*eps left-fold bound
    import random
    a = math.sqrt(1e-5)
    s2 = [{0: [1, 1, 1], 1: [1, 2.0 ** -25, -1]},
          {0: [a, 0, 0], 1: [1j * a, 0, 0]},
          {0: [a, 0, 0], 1: [-1j * a, 0, 0]}]
    old, new = _oracle_vs_shared(s2, 3)
    assert old[2] == new[2]          # identical rows: identical jackknife
    rng = random.Random(7)
    modes = [{0: [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(41)],
              1: [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(41)]}
             for _ in range(5)]
    old, new = _oracle_vs_shared(modes, 41)
    bound = 5 * 41 * 2.0 ** -53
    for p in range(2):
        assert abs(old[1][p] - new[1][p]) <= 3 * bound * abs(new[1][p])
        assert abs(old[0][p] - new[0][p]) <= 3 * bound * math.sqrt(new[1][p] * new[1][0])


def test_stage11_exact_accumulator_is_exact_and_order_free():
    # spread/cancellation examples under permutations, the
    # math.fsum / Fraction oracles, subnormals, ties-to-even, overflow, NaN
    import random
    from array import array
    from fractions import Fraction
    from formula.capsysred.native import exact_accumulator

    def total(values, npix=1):
        acc = exact_accumulator(npix)
        for v in values:
            acc.add(array("d", [v, -v] * npix).tobytes(),
                    array("d", [v] * npix).tobytes(),
                    array("I", [1] * npix).tobytes())
        w_b, i_b = acc.totals()
        w, i = array("d", w_b), array("d", i_b)
        dens = array("Q", acc.density())
        assert w[0] == i[0] and w[1] == -i[0]
        assert dens[0] == len(values) == acc.n_terms
        return i[0]

    rng = random.Random(3)
    five = [2.0 ** 100, 2.0 ** 44, 2.0 ** -12, 2.0 ** -68, 2.0 ** -124]
    cancel = five + [-t for t in five[:-1]]
    for _ in range(20):
        rng.shuffle(cancel)
        assert total(cancel) == 2.0 ** -124
    eleven = [2.0 ** (-100 * k) for k in range(11)]
    cancel = eleven + [-p for p in eleven[:-1]]
    for _ in range(20):
        rng.shuffle(cancel)
        assert total(cancel) == 2.0 ** -1000
    for _ in range(10):
        values = [rng.uniform(-1, 1) * 10.0 ** rng.randint(-40, 40) for _ in range(300)]
        values += [-v for v in values[:150]]
        assert total(values) == math.fsum(values)
        exact = sum(Fraction(v) for v in values)
        assert Fraction(total(values)) == Fraction(float(exact)) or total(values) == math.fsum(values)
    assert total([5e-324] * 3) == 1.5e-323
    assert total([1.0, 2.0 ** -53]) == 1.0                       # tie -> even
    assert total([1.0 + 2.0 ** -52, 2.0 ** -53]) == 1.0 + 2.0 ** -51   # tie -> even (up)
    mx = 1.7976931348623157e308
    assert total([mx, mx, -mx]) == mx                           # fsum would overflow
    with pytest.raises(OverflowError):
        total([mx, mx])
    with pytest.raises(ValueError):
        total([float("inf")])
    with pytest.raises(ValueError):
        total([float("nan")])
    assert total([-1.0, -2.0, 0.5]) == -2.5
    acc = exact_accumulator(3)
    with pytest.raises(ValueError):
        acc.add(b"\0" * 16, b"\0" * 8, b"\0" * 4)   # wrong sizes


def test_stage11_loo_boundary_scene_is_order_free():
    # a four-mode LOO-mask boundary case: the shared path gives
    # one answer (the correctly rounded total) whatever the mode order
    from array import array
    from formula.capsysred.native import exact_accumulator, jackknife_tile
    vals = [1.0, 0.00032400501314366664, 0.0005270135523230406, 0.000794076479340319]
    eps = 17 * 2.0 ** -24

    def run(order):
        g = _grid2(1)
        acc = exact_accumulator(2)
        rows_w, rows_i, irefs = [None] * 4, [None] * 4, [None] * 4
        for s in order:
            g.clear()
            _put(g, 0, 0, 1.0)
            _put(g, 0, 1, vals[s])
            w_row, i_row, dw, di, iref = g.fold_export([1.0], 0)
            rows_w[s], rows_i[s], irefs[s] = w_row, i_row, iref
            acc.add(dw, di, array("I", [0, 0]).tobytes())
        w_b, i_b = acc.totals()
        i = array("d", i_b)
        band = (4 * 1 + 1) * 2.0 ** -53          # (M*L + 1)*eps
        mu, err, dub, bnd = jackknife_tile(w_b, i_b, i[0], b"".join(rows_w),
                                           b"".join(rows_i), irefs, eps, band)
        return i[1], array("d", err)[1], bytes(dub), bytes(bnd)

    results = {run(order) for order in ([0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1])}
    assert len(results) == 1
    i_pix, sigma, _, boundary = results.pop()
    assert i_pix == 1.000001013279988
    assert sigma == pytest.approx(0.00015708582338239672, rel=1e-12)
    assert boundary == b"\x00\x01"       # exactly the boundary pixel


def test_apothems_rectangle_config_trace_and_twin():
    ax, ay = 1.25e-7, 1.794e-7
    rect = _cap_sim([{"center": [0.0, 0.0], "radius": ax, "sides": 4, "apothems": [ax, ay, ax, ay]}], z1=0.005)
    bore = rect.cfg.capillary.bores[0]
    assert bore["kind"] == "polygon" and [float(a) for a in bore["apothems"]] == [ax, ay, ax, ay]
    for bad in ({"apothems": [ax, ay, ax]}, {"apothems": [ax, -ay, ax, ay]}):
        with pytest.raises(ValueError, match="apothems"):
            _cap_sim([{"center": [0.0, 0.0], "radius": ax, "sides": 4, **bad}])
    with pytest.raises(ValueError, match="apothems needs sides"):
        _cap_sim([{"center": [0.0, 0.0], "radius": ax, "apothems": [ax, ax, ax, ax]}])
    # equal apothems are the regular polygon: same wall expression, same exact reflections
    reg = _cap_sim([{"center": [0.0, 0.0], "radius": 3e-6, "sides": 6}])
    eq = _cap_sim([{"center": [0.0, 0.0], "radius": 3e-6, "sides": 6, "apothems": [3e-6] * 6}])
    b_reg = CapillaryBundle(reg.cfg.capillary.bores, reg.cfg.capillary.z0, reg.cfg.capillary.z1)
    b_eq = CapillaryBundle(eq.cfg.capillary.bores, eq.cfg.capillary.z0, eq.cfg.capillary.z1)
    assert b_reg.walls[0].expr_um == b_eq.walls[0].expr_um
    p = reg.cfg.precision
    zs = reg.cfg.capillary.screen.z
    for dx, dy in ((4.0e-4, 1.5e-4), (-2.0e-4, 3.0e-4), (1.0e-4, -5.0e-4)):
        d = vunit((lift(dx, p), lift(dy, p), lift(1.0, p)))
        origin = (lift(2e-7, p), lift(-1e-7, p), reg.cfg.capillary.z0)
        t1, t2 = trace_ray(origin, d, b_reg, zs, 50), trace_ray(origin, d, b_eq, zs, 50)
        assert t1.fate == t2.fate and len(t1.reflections) >= 2
        assert [str(s) for _, s in t1.reflections] == [str(s) for _, s in t2.reflections]
    # rectangle: a ray along x meets the x faces at t d_x = a_x, along y at a_y
    cap = rect.cfg.capillary
    b = CapillaryBundle(cap.bores, cap.z0, cap.z1)
    p = rect.cfg.precision
    origin = (lift(0.0, p), lift(0.0, p), cap.z0)
    th = 5.0e-4
    for d, a in ((vunit((lift(th, p), lift(0.0, p), lift(1.0, p))), ax),
                 (vunit((lift(0.0, p), lift(th, p), lift(1.0, p))), ay)):
        kind, t, _, _ = b.next_event(origin, d)
        assert kind == "reflect" and abs(float(t) * th / math.sqrt(1.0 + th * th) - a) < 1e-9 * a
    # implicit twin: the product of the four face planes with their own apothems (um)
    fac = [f"((x)*({mx})+(y)*({my})-({float(a) * 1e6!r}))" for (mx, my), a in zip(b.walls[0].faces, b.walls[0].apothems)]
    imp = _cap_sim([{"center": [0.0, 0.0], "surface": "(0-1)*" + "*".join(fac), "aim_radius": math.hypot(ax, ay),
                     "engine_method": "subdivision"}], z1=0.005)
    bi = CapillaryBundle(imp.cfg.capillary.bores, imp.cfg.capillary.z0, imp.cfg.capillary.z1)
    d = vunit((lift(4.0e-4, p), lift(1.5e-4, p), lift(1.0, p)))
    (k1, t1, _, n1) = b.next_event(origin, d)
    (k2, t2, _, n2) = bi.next_event(origin, d)
    assert k1 == k2 == "reflect" and abs(float(t1 - t2)) / float(t1) < 1e-15

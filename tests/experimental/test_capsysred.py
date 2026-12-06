"""The experimental stages through the CAPSYSred driver."""

import math
import pytest

from formula.capsysred.experimental.simulation import ExperimentalSimulation as Simulation
from formula.capsysred.spectrum import spectral_lines
from formula.formula import NumberContext
from tests.test_capsysred import CAPILLARY_SOURCE, FREE_SOURCE, TINY, _record


def test_full_pipeline_files_and_point_source_coherence(tmp_path):
    sim = Simulation.from_dict(TINY)
    _record(sim, str(tmp_path))
    result = sim.run(str(tmp_path), stages=[1, 2, 3, 14])
    for name in result["files"]:
        assert (tmp_path / name).stat().st_size > 0
    # point source -> fully coherent: mu ~ 1 on well-lit pixels
    maps = sim.results["free"]["maps"]
    imax = max(maps["intensity"][0])
    lit = [m for m, i in zip(maps["mu"][0], maps["intensity"][0]) if i > 0.3 * imax]
    assert lit and min(lit) > 0.9
    assert max(max(row) for row in maps["mu"]) <= 1.0 + 1e-9


def test_stage3_uses_reference_row_for_mc_slice(tmp_path, monkeypatch):
    # An off-centre reference defines the y-row whose MC profile must be
    # compared with the analytic profile; the geometric middle row is unrelated.
    cfg = dict(TINY, free={
        "source": FREE_SOURCE,
        "screen": {
            "nx": 3, "ny": 3, "reference": [0.0, -0.9e-6],
        },
    })
    sim = Simulation.from_dict(cfg)
    from formula.capsysred.screen import ScreenGrid
    screen = ScreenGrid(sim.cfg.free_screen)
    ref = screen.ref_pixel(sim.cfg.free_screen.reference)
    assert ref // screen.nx == 0 and screen.ny // 2 == 1
    mu = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6], [0.7, 0.8, 0.9]]
    zeros = [[0.0] * screen.nx for _ in range(screen.ny)]
    captured = {}

    def capture(series, *_args, **_kwargs):
        captured["series"] = series
        return {"w": 1, "h": 1, "body": ""}

    monkeypatch.setattr("formula.capsysred.simulation.render.line_chart", capture)
    sim.files, sim.report = [], []
    sim._stage3(str(tmp_path), {
        "screen": screen,
        "maps": {"ref_pixel": ref, "mu": mu, "mu_err": zeros,
                 "dubious": zeros},
        "src_cfg": sim.cfg.free_source,
    })
    assert captured["series"][0]["ys"] == mu[0]


@pytest.mark.parametrize("stage", [7])
def test_scene_stage_preflight_rejects_empty_config(tmp_path, stage):
    sim = Simulation.from_dict({})
    out = tmp_path / "out"
    with pytest.raises(
            ValueError,
            match=r"require(?:s)? a free or capillary scene"):
        sim.run(str(out), stages=[stage])
    assert not out.exists()


@pytest.mark.parametrize("stage", [2, 3])
def test_free_stage_preflight_rejects_missing_free_scene(tmp_path, stage):
    sim = Simulation.from_dict({
        "capillary": {"source": CAPILLARY_SOURCE},
    })
    out = tmp_path / "out"
    with pytest.raises(ValueError, match=r"configured free\.source"):
        sim.run(str(out), stages=[stage])
    assert not out.exists()


def test_stage11_beamlet_same_rays_as_stage2(tmp_path):
    # both estimators read the same records: arrival-pixel densities are identical
    sim = Simulation.from_dict(TINY)
    _record(sim, str(tmp_path))
    sim.run(str(tmp_path), stages=[2, 11])
    d2 = sim.results["free"]["maps"]["density"]
    d11 = sim.results["beamlet:free"]["maps"]["density"]
    assert d2 == d11


def test_estimator_protocol_direct_drive_identical_modes():
    # the protocol lets tests feed estimators synthetic rays: no MC, no tracing
    from formula.capsysred.experimental.jackknife import JackknifeCoherence
    from formula.capsysred.shared.types import RayRecord

    lines = spectral_lines({"mode": "monochromatic"}, NumberContext(32)("8.0"))
    rec = lambda mode, ray, pixel, opl: RayRecord(
        mode, ray, "screen", pixel, None, None, opl, (), ())
    jack = JackknifeCoherence(lines, 0)
    for mode in range(3):
        jack.new_mode()
        for pixel in (0, 1):
            for ray in (0, 1):
                jack.add_ray(rec(mode, ray, pixel, 0.05), [1.0 + 0j])
        jack.fold_mode()
    maps = jack.finalize(2, 1)
    assert maps["mu"][0][0] == 1.0 and maps["mu"][0][1] == 1.0
    assert maps["mu_err"][0][1] == 0.0
    assert maps["density"][0][0] == 6.0


def test_jackknife_direct_drive_pi_flip_decoheres():
    # ref phase fixed, pixel-1 phase flips by pi every other mode -> W sums to 0
    from formula.capsysred.experimental.jackknife import JackknifeCoherence
    from formula.capsysred.shared.types import RayRecord

    lines = spectral_lines({"mode": "monochromatic"}, NumberContext(32)("8.0"))
    k = float(lines[0].k)
    rec = lambda mode, ray, pixel, opl: RayRecord(
        mode, ray, "screen", pixel, None, None, opl, (), ())
    jack = JackknifeCoherence(lines, 0)
    for mode in range(4):
        jack.new_mode()
        for ray in (0, 1):
            jack.add_ray(rec(mode, ray, 0, 0.05), [1.0 + 0j])
            jack.add_ray(rec(mode, ray, 1, 0.05 + (mode % 2) * math.pi / k),
                         [1.0 + 0j])
        jack.fold_mode()
    maps = jack.finalize(2, 1)
    assert maps["mu"][0][0] == 1.0
    assert maps["mu"][0][1] < 1e-6


def test_partial_recording_serves_only_its_scenes(tmp_path):
    # capillary-only recording of a yaml that also configures free: stages
    # needing capillary run; free and budget mismatches fail per scene
    _record(TINY, tmp_path, scenes=("capillary",))
    sim = Simulation.from_dict(TINY)
    sim.run(str(tmp_path), stages=[1, 14])
    assert "stage14:capillary" in sim.results
    with pytest.raises(ValueError, match="scene 'free' is not in"):
        Simulation.from_dict(TINY).run(str(tmp_path), stages=[2])
    more = dict(TINY, capillary=dict(TINY["capillary"], source=dict(
        TINY["capillary"]["source"], n_rays=TINY["capillary"]["source"]["n_rays"] * 2)))
    with pytest.raises(ValueError, match="budgets differ from config"):
        Simulation.from_dict(more).replay(str(tmp_path / "rays-modes"),
                                          str(tmp_path / "more"), stages=[14])


def test_trace_command_records_all_scenes(tmp_path):
    # trace_v3 --scene all records every scene; a stage run with the same
    # config and out dir consumes it; a second trace is a no-op
    from formula.capsysred import rays_v3
    _record(TINY, tmp_path)
    archive = str(tmp_path / "rays-modes")
    budgets = rays_v3.load_index(archive).budgets
    assert set(budgets) == {"free", "capillary"}
    sim = Simulation.from_dict(TINY)
    sim.run(str(tmp_path), stages=[2, 14])
    assert sim.results["free"]["rays_from"] == "file"
    assert "stage14:capillary" in sim.results
    before = (tmp_path / "rays-modes" / "rays-index.jsonl").read_bytes()
    _record(TINY, tmp_path)
    assert (tmp_path / "rays-modes" / "rays-index.jsonl").read_bytes() == before


def test_universal_replay_default_stages_and_guards(tmp_path):
    # default stages come from the scenes present; stage 9 and absent
    # scenes are refused
    _record({k: v for k, v in TINY.items() if k != "free"}, tmp_path)   # capillary only
    path = str(tmp_path / "rays-modes")
    sim = Simulation.from_dict(TINY)
    sim.replay(path, str(tmp_path / "rep"))     # -> stage 14 by default
    assert "stage14:capillary" in sim.results
    assert "free" not in sim.results
    with pytest.raises(ValueError, match="stage 9"):
        Simulation.from_dict(TINY).replay(path, str(tmp_path / "r9"),
                                          stages=[9])
    with pytest.raises(ValueError, match="scene 'free'"):
        Simulation.from_dict(TINY).replay(path, str(tmp_path / "r2"),
                                          stages=[2])


def _run_jack(modes, ref=3, npx=7):
    from types import SimpleNamespace
    from formula.capsysred.experimental.jackknife import JackknifeCoherence
    from formula.capsysred.shared.types import RayRecord
    line = SimpleNamespace(k=4.05e10, weight=1.0)
    jack = JackknifeCoherence([line], ref)
    for rays in modes:
        jack.new_mode()
        for i, (pixel, opl) in enumerate(rays):
            rec = RayRecord(0, i, "screen", pixel, (0.0, 0.0, 0.5),
                            (0.0, 0.0, 1.0), opl, (), ())
            jack.add_ray(rec, [1.0 + 0j])
        jack.fold_mode()
    return jack.finalize(npx, 1)


def test_jackknife_trust_flags_cover_no_data_cases():
    # C1: the ref never gets >= 2 same-mode rays -> the whole map is
    # masked zeros; every solid pixel must carry the don't-trust flag
    maps = _run_jack([[(3, 0.5 + 1e-7 * m)]
                      + [(1, 0.5 + 1e-7 * m + 1e-9 * r) for r in range(4)]
                      for m in range(5)])
    assert maps["solid"][0][1] == 1.0 and maps["solid"][0][3] == 0.0
    assert maps["mu"][0][1] == 0.0 and maps["mu_err"][0][1] == 0.0
    assert maps["dubious"][0][1] == 1.0

    # C2: pixel 1 lit only in modes where the ref was dark: mu = 0 with
    # zero cross data must be flagged, not reported as confident
    maps = _run_jack([[(3 if m < 3 else 1, 0.5 + 1e-7 * m)] * 4
                      for m in range(6)])
    assert maps["solid"][0][1] == 1.0
    assert maps["mu"][0][1] == 0.0 and maps["dubious"][0][1] == 1.0
    assert maps["mu"][0][3] == 1.0          # the ref itself stays exact

    # single cross-mode: the delete-one loses its only usable replicate
    maps = _run_jack([[(3, 0.5), (3, 0.5), (1, 0.5), (1, 0.5)],
                      [(3, 0.5 + 1e-7), (3, 0.5 + 1e-7)]])
    assert maps["solid"][0][1] == 1.0 and maps["dubious"][0][1] == 1.0

    # control: modes co-lighting ref and pixel 5 with mode-varying
    # relative phase stay unflagged: 0 < mu < 1, 0 < sigma <= 1
    maps = _run_jack([[(3, 0.5 + 1e-7 * m)] * 2
                      + [(5, 0.5 + 1e-7 * m + 3.9e-11 * m)] * 2
                      for m in range(6)])
    assert maps["solid"][0][5] == 1.0 and maps["dubious"][0][5] == 0.0
    assert 0.0 < maps["mu"][0][5] < 1.0
    assert 0.0 < maps["mu_err"][0][5] <= 1.0

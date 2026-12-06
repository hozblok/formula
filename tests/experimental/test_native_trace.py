"""The native tracer against the Python one through the experimental stages."""

import json
import pytest

from formula.formula import NumberContext
from tests.test_native_trace import TINY, TRACE_TOL, assert_close


def test_simulation_native_equals_python(tmp_path, monkeypatch):
    from formula.capsysred.experimental.simulation import ExperimentalSimulation as Simulation
    import yaml
    from formula.capsysred import rays_v3
    from formula.capsysred.trace_v3 import trace as trace_v3
    cfg = tmp_path / "cfg.yaml"
    cfg.write_text(yaml.safe_dump(TINY, sort_keys=False), encoding="utf-8")
    sim_native = Simulation.from_dict(TINY)
    trace_v3(str(cfg), str(tmp_path / "native" / "rays-modes"), jobs=1, level=6,
             log=lambda m: None, scenes="all")
    sim_native.run(str(tmp_path / "native"), stages=[2, 11])
    monkeypatch.setenv("CAPSYSRED_PYTHON_TRACE", "1")
    sim_python = Simulation.from_dict(TINY)
    trace_v3(str(cfg), str(tmp_path / "python" / "rays-modes"), jobs=1, level=6,
             log=lambda m: None, scenes="all")
    sim_python.run(str(tmp_path / "python"), stages=[2, 11])
    p = TINY["precision"]
    def ray_rows(sub):
        archive = str(tmp_path / sub / "rays-modes")
        index = rays_v3.load_index(archive)
        return [json.loads(line) for scene in ("free", "capillary")
                for line in rays_v3.scene_lines(archive, index, scene)]

    n_rows, p_rows = ray_rows("native"), ray_rows("python")
    assert n_rows and len(n_rows) == len(p_rows)
    keys = ("stage", "mode", "ray", "fate", "pixel")
    for rn, rp in zip(n_rows, p_rows):
        assert {k: rn[k] for k in keys} == {k: rp[k] for k in keys}
        assert_close(NumberContext(p)(rp["opl"]), NumberContext(p)(rn["opl"]), TRACE_TOL)
        assert len(rn["sins"]) == len(rp["sins"])
        for sn, sp in zip(rn["sins"], rp["sins"]):
            assert_close(NumberContext(p)(sp), NumberContext(p)(sn), TRACE_TOL)
    for stage in ("free", "beamlet:capillary"):
        rn, rp = sim_native.results[stage], sim_python.results[stage]
        assert rn["stats"] == rp["stats"]
        for name in ("mu", "intensity", "density"):
            for row_n, row_p in zip(rn["maps"][name], rp["maps"][name]):
                assert row_n == pytest.approx(row_p, rel=1e-9, abs=1e-12)

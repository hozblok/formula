"""The wave_estimator section leaves the Stage-14 contract unchanged; the diverging heatmap scale."""

from formula.capsysred import Simulation, render
from formula.capsysred.screen import ScreenGrid


def _square(source_shape="point", size=0.0, nx=41, rotation_deg=0, screen_z=0.183):
    return {"precision": 32, "energy_kev": 8.048,
            "capillary": {"bores": [{"center": [0.0, 0.0], "radius": 24e-6, "sides": 4,
                                     "rotation_deg": rotation_deg}],
                          "z0": 0.0, "z1": 0.0525,
                          "source": {"shape": source_shape, "size": size,
                                     "position": [0.0, 0.0, -0.117], "n_modes": 1, "n_rays": 1},
                          "screen": {"z": screen_z, "center": [0.0, 0.0], "edge_x": 6e-6,
                                     "edge_y": 6e-6, "nx": nx, "ny": nx, "reference": [0.0, 0.0]}}}


# ---------------------------------------------------------------- config contract

def test_stage14_contract_ignores_wave_section():
    from formula.capsysred.rays import geometry_metadata
    from formula.capsysred.stages.stage14.cache import _analysis_signature, _screen_contract
    from formula.capsysred.trace_v3 import archive_fingerprint

    base = Simulation.from_dict(_square("disk", 3e-7))
    raw = _square("disk", 3e-7)
    raw["wave_estimator"] = {"provider": "uisk", "grid_dx": 1e-7, "pad": 3}
    other = Simulation.from_dict(raw)
    assert geometry_metadata(other.cfg) == geometry_metadata(base.cfg)
    assert archive_fingerprint(other.cfg) == archive_fingerprint(base.cfg)
    a, b = ScreenGrid(base.cfg.capillary.screen), ScreenGrid(other.cfg.capillary.screen)
    assert (_analysis_signature(base, _screen_contract(a, a.ref_pixel(base.cfg.capillary.screen.reference)))
            == _analysis_signature(other, _screen_contract(b, b.ref_pixel(other.cfg.capillary.screen.reference))))


# ---------------------------------------------------------------- render

def test_heatmap_diverging_scale_keeps_default_unchanged():
    grid = [[-1.0, -0.1, 0.0, 0.5, 1.0]]
    plain = render.heatmap(grid, (0, 5, 0, 1), "t", "x", "y")
    assert plain == render.heatmap(grid, (0, 5, 0, 1), "t", "x", "y", diverging=False)
    div = render.heatmap(grid, (0, 5, 0, 1), "t", "x", "y", diverging=True)
    assert div != plain and ">-1<" in div["body"] and ">1<" in div["body"]
    assert render.diverging_color(-1.0) == (33, 102, 172) and render.diverging_color(0.0) == (247, 247, 247)
    assert render.diverging_color(1.0) == (178, 24, 43) and render.diverging_color(-0.5) != render.diverging_color(0.5)

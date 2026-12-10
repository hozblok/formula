"""Stage 16 reports its missing dependencies and keeps unrelated backend errors."""

import importlib.util

import pytest

from tests.test_wave_import_isolation import _fresh_python


@pytest.mark.parametrize("missing", ["numpy", "scipy"])
def test_selected_wave_fails_before_reading_or_creating_output(tmp_path, missing):
    if missing == "scipy" and importlib.util.find_spec("numpy") is None:
        pytest.skip("the SciPy-only failure case needs NumPy to be installed")
    _fresh_python(tmp_path, f"""
        import formula.capsysred.simulation as simulation
        from formula.capsysred.experimental.simulation import ExperimentalSimulation as Simulation

        def unexpected(*args, **kwargs):
            raise AssertionError('another stage or archive reader ran')
        simulation.run_stage14 = unexpected
        simulation.RaysReader = unexpected
        simulation.MultiRaysReader = unexpected
        simulation.Simulation._schematic = unexpected
        # Fail on a missing backend dependency, before geometry validation too.
        # The cylinder is intentionally unsupported by Stage 16.
        for method, stages in [('run', [16]), ('run', [14, 16]),
                               ('replay', [16]), ('replay', ['schematic', 14, 16])]:
            sim = Simulation.from_dict(copy.deepcopy(raw))
            output = Path(method + '-' + '-'.join(map(str, stages)))
            try:
                if method == 'run':
                    sim.run(str(output), stages=stages)
                else:
                    sim.replay('must-not-be-read', str(output), stages=stages)
            except ValueError as exc:
                assert 'Stage 16' in str(exc), str(exc)
                assert 'NumPy and SciPy' in str(exc), str(exc)
                assert 'missing dependency: {missing}' in str(exc), str(exc)
                assert isinstance(exc.__cause__, ModuleNotFoundError)
                assert exc.__cause__.name == '{missing}'
            else:
                raise AssertionError('Stage 16 accepted a missing dependency')
            assert not output.exists()
        assert attempts and all(n == '{missing}' for n in attempts), attempts
    """, blocked=(missing,))


def test_wave_import_does_not_mask_unrelated_backend_errors(tmp_path):
    _fresh_python(tmp_path, """
        import formula.capsysred.simulation as simulation
        from formula.capsysred.experimental.simulation import ExperimentalSimulation as Simulation

        class BrokenWave:
            error = None
            def find_spec(self, fullname, path=None, target=None):
                if fullname == 'formula.capsysred.experimental.wave':
                    raise self.error
        broken = BrokenWave()
        sys.meta_path.insert(0, broken)
        errors = [ModuleNotFoundError('unrelated internal import',
                                      name='unrelated_internal_module'),
                  RuntimeError('backend initialization defect')]
        for i, error in enumerate(errors):
            broken.error = error
            output = Path('broken-' + str(i))
            try:
                Simulation.from_dict(copy.deepcopy(raw)).run(str(output), stages=[16])
            except Exception as exc:
                assert exc is error, (type(exc), str(exc))
            else:
                raise AssertionError('backend initialization error was ignored')
            assert not output.exists()
    """)

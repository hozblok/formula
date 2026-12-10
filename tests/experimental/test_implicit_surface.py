"""The ray jets re-export the shared surface and jet classes."""

from formula.capsysred.shared.implicit_surface import Surface
from formula.capsysred.shared.jets import _Algebra, _Jet


def test_ray_jets_reexports_the_shared_classes():
    from formula.capsysred.experimental import _ray_jets

    assert _ray_jets.Surface is Surface
    assert _ray_jets._Algebra is _Algebra
    assert _ray_jets._Jet is _Jet

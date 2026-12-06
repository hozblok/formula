"""Archived implicit walls retain their units; finite mirrors retain their domain."""


from formula import NumberContext
from formula.capsysred.surfaces import Mirror


def test_mirror_keeps_constant_gradient_and_number_precision():
    N = NumberContext(96)
    mirror = Mirror(N(0), N(4))
    point = (N("1.000000000000000000000000000001"), 0, 2)
    assert mirror.precision == mirror.z0.precision
    assert mirror.value(point) is point[0]
    assert tuple(map(float, mirror.gradient(point))) == (1, 0, 0)
    assert all(component.precision == mirror.precision for component in mirror.gradient(point))

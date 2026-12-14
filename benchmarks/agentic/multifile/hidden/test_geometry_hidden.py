import math

from geometry import circle, rect_area, tri_area
from geometry.report import describe_rectangle


def test_area_one():
    assert abs(circle.area(1) - math.pi) < 1e-9


def test_area_fraction():
    assert abs(circle.area(0.5) - math.pi * 0.25) < 1e-9


def test_rectangle_and_triangle_unaffected():
    assert rect_area(2, 3) == 6
    assert tri_area(4, 5) == 10
    assert describe_rectangle(2, 3)["perimeter"] == 10

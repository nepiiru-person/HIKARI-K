import math

from geometry import circle
from geometry.report import describe_circle


def test_circle_area():
    assert abs(circle.area(3) - math.pi * 9) < 1e-9


def test_circle_circumference():
    assert abs(circle.circumference(3) - math.pi * 6) < 1e-9


def test_report_uses_area():
    d = describe_circle(3)
    assert abs(d["area"] - 28.274) < 1e-3

from . import circle, rectangle, triangle


def describe_circle(radius: float) -> dict:
    return {
        "area": round(circle.area(radius), 3),
        "circumference": round(circle.circumference(radius), 3),
    }


def describe_rectangle(width: float, height: float) -> dict:
    return {
        "area": round(rectangle.area(width, height), 3),
        "perimeter": round(rectangle.perimeter(width, height), 3),
    }

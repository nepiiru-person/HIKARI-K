from shop import Item, available


def test_plain_availability():
    assert available(Item("a", 10, reserved=2, safety_stock=1)) == 7


def test_never_negative():
    assert available(Item("a", 1, reserved=5, safety_stock=0)) == 0


def test_safety_stock():
    assert available(Item("a", 10, reserved=0, safety_stock=4)) == 6

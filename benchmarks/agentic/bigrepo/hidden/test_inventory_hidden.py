from shop import Item, available


def test_zero_stock():
    assert available(Item("a", 0)) == 0


def test_exact_consumption():
    assert available(Item("a", 5, reserved=5, safety_stock=0)) == 0


def test_all_terms():
    assert available(Item("a", 20, reserved=7, safety_stock=3)) == 10


def test_no_reservation():
    assert available(Item("a", 8, reserved=0, safety_stock=2)) == 6

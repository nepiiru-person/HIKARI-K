from textkit import RateLimiter


def test_exact_boundary_is_expired():
    r = RateLimiter(1, 10)
    assert r.allow(0) is True
    assert r.allow(10) is True
    assert r.allow(10.5) is False


def test_denied_not_recorded():
    r = RateLimiter(1, 5)
    assert r.allow(0) is True
    assert r.allow(1) is False
    assert r.allow(6) is True


def test_multiple_expired():
    r = RateLimiter(2, 10)
    assert r.allow(0)
    assert r.allow(1)
    assert r.allow(10) is True
    # At 10.5, t=1 and t=10 are both inside (0.5, 10.5] -> full, deny.
    assert r.allow(10.5) is False
    # At 11.2, t=1 is expired; only t=10 remains -> allow.
    assert r.allow(11.2) is True


def test_long_gap():
    r = RateLimiter(3, 4)
    assert r.allow(0)
    assert r.allow(0.1)
    assert r.allow(20) is True
    assert r.allow(20.1) is True

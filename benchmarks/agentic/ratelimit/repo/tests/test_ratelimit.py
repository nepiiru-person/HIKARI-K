from textkit import RateLimiter


def test_allows_up_to_limit():
    r = RateLimiter(2, 10)
    assert r.allow(0) is True
    assert r.allow(1) is True
    assert r.allow(2) is False


def test_window_slides():
    r = RateLimiter(2, 10)
    assert r.allow(0)
    assert r.allow(1)
    assert r.allow(11) is True

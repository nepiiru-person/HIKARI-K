from textkit import LRUCache


def test_update_refreshes_recency():
    c = LRUCache(2)
    c.put(1, 1)
    c.put(2, 2)
    c.put(1, 10)
    c.put(3, 3)
    assert c.get(2) == -1
    assert c.get(1) == 10
    assert c.get(3) == 3


def test_capacity_one():
    c = LRUCache(1)
    c.put(1, 1)
    c.put(2, 2)
    assert c.get(1) == -1
    assert c.get(2) == 2


def test_missing():
    c = LRUCache(2)
    assert c.get(42) == -1


def test_repeated_get_no_evict():
    c = LRUCache(2)
    c.put(1, 1)
    c.put(2, 2)
    for _ in range(5):
        assert c.get(1) == 1
    c.put(3, 3)
    assert c.get(2) == -1

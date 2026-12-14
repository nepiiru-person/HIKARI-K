from textkit import merge_intervals


def test_empty():
    assert merge_intervals([]) == []


def test_input_not_mutated():
    src = [[5, 7], [1, 2]]
    before = [row[:] for row in src]
    merge_intervals(src)
    assert src == before


def test_adjacent_chain():
    assert merge_intervals([[1, 2], [2, 3], [3, 4]]) == [[1, 4]]


def test_unsorted():
    assert merge_intervals([[10, 12], [1, 3], [2, 4]]) == [[1, 4], [10, 12]]

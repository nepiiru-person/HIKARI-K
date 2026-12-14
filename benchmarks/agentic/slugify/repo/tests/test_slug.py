from textkit import slugify


def test_basic_punctuation():
    assert slugify("Hello, World!") == "hello-world"


def test_whitespace_collapses():
    assert slugify("  Hello   World  ") == "hello-world"


def test_symbols_dropped():
    assert slugify("C++ & Python!") == "c-python"


def test_existing_hyphen():
    assert slugify("already-slugged") == "already-slugged"

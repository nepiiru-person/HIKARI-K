from textkit import slugify


def test_mixed_separators():
    assert slugify("One_Two---Three") == "one-two-three"


def test_leading_trailing():
    assert slugify(" --Hello-- ") == "hello"


def test_empty_and_punct():
    assert slugify("!!!") == ""
    assert slugify("") == ""


def test_digits_kept():
    assert slugify("Python 3.12 rocks") == "python-312-rocks"

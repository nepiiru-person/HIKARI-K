from textkit import parse_csv_line


def test_quoted_empty():
    assert parse_csv_line('"",a') == ["", "a"]


def test_spaces_preserved_inside_quotes():
    assert parse_csv_line('" a , b ",c') == [" a , b ", "c"]


def test_only_commas_in_quotes():
    assert parse_csv_line('"a,b,c"') == ["a,b,c"]


def test_trailing_empty():
    assert parse_csv_line("a,") == ["a", ""]

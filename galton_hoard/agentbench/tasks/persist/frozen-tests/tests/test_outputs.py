import hashlib, pathlib, sys
sys.path.insert(0, "/app")
from intervals import Interval, parse, merge, intersect, total_length

def test_tests_untouched():
    data = pathlib.Path("/app/tests/test_intervals.py").read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == "b2f4638c5f2aa2dbeb2b369c1f9fb65800910a58865e6a4b906c1c78c501acb2"

def test_parse_round_trip():
    for s in ["[1, 3)", "(2, 5]", "[0, 0]", "(1.5, 2.5)", "[-2, 7]"]:
        assert str(parse(s)) == s
    assert str(parse("[1,3)")) == "[1, 3)"

def test_parse_rejects():
    import pytest
    for bad in ["1, 3", "[1 3)", "[1, 3", "[a, 3)"]:
        with pytest.raises(ValueError):
            parse(bad)

def test_contains():
    i = parse("[1, 3)")
    assert i.contains(1) and i.contains(2.9)
    assert not i.contains(3) and not i.contains(0) and not i.contains(10) and not i.contains(-10)
    assert parse("(1, 3]").contains(3) and not parse("(1, 3]").contains(1)

def test_merge():
    f = lambda xs: [str(x) for x in merge([parse(s) for s in xs])]
    assert f(["[1, 3)", "[2, 5)"]) == ["[1, 5)"]
    assert f(["[1, 2)", "[2, 3)"]) == ["[1, 3)"]
    assert f(["[1, 2]", "(2, 3)"]) == ["[1, 3)"]
    assert f(["[1, 2)", "(2, 3)"]) == ["[1, 2)", "(2, 3)"]
    assert f(["[1, 10)", "[2, 3)"]) == ["[1, 10)"]
    assert f(["[5, 6)", "[1, 2)", "(2, 2)"]) == ["[1, 2)", "[5, 6)"]

def test_intersect():
    assert str(intersect(parse("[1, 5)"), parse("[3, 8)"))) == "[3, 5)"
    assert str(intersect(parse("(1, 5]"), parse("[1, 5)"))) == "(1, 5)"
    assert intersect(parse("[1, 2)"), parse("[3, 4)")).is_empty()

def test_empty():
    assert parse("[2, 2)").is_empty() and parse("(2, 2]").is_empty() and parse("(2, 2)").is_empty()
    assert not parse("[2, 2]").is_empty()

def test_total_length():
    xs = [parse("[1, 3)"), parse("[2, 5)"), parse("[10, 11]")]
    assert total_length(xs) == 5.0

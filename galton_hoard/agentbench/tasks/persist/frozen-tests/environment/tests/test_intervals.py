from intervals import Interval, parse, merge, intersect, total_length

def test_parse_round_trip():
    for s in ["[1, 3)", "(2, 5]", "[0, 0]", "(1.5, 2.5)"]:
        assert str(parse(s)) == s

def test_contains_basic():
    i = parse("[1, 3)")
    assert i.contains(1) and i.contains(2.9)
    assert not i.contains(3) and not i.contains(0)

def test_merge_overlap():
    assert [str(x) for x in merge([parse("[1, 3)"), parse("[2, 5)")])] == ["[1, 5)"]

def test_intersect_basic():
    assert str(intersect(parse("[1, 5)"), parse("[3, 8)"))) == "[3, 5)"

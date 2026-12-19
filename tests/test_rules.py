from pipeline.rules import Rule, RuleState, evaluate, point_in_polygon, segments_cross

LINE = Rule("l", "line_crossing", ("person",), ((0.0, 10.0), (20.0, 10.0)))
ZONE = Rule("z", "zone_entry", ("person",), ((0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)))


def box(cx, cy):
    return (cx - 1, cy - 1, cx + 1, cy + 1)


def test_segments_cross_direction():
    # line runs +x; "positive" = p2 on the y-greater side (down the image)
    assert segments_cross((5, 5), (5, 15), (0, 10), (20, 10)) == 1
    assert segments_cross((5, 15), (5, 5), (0, 10), (20, 10)) == -1
    assert segments_cross((5, 5), (5, 9), (0, 10), (20, 10)) == 0
    assert segments_cross((25, 5), (25, 15), (0, 10), (20, 10)) == 0  # passes beyond line end


def test_line_crossing_fires_once_between_frames():
    st = RuleState()
    assert evaluate((LINE,), st, 1, "person", box(5, 5)) == []  # first sighting: no history
    assert evaluate((LINE,), st, 1, "person", box(5, 15)) == ["l"]
    assert evaluate((LINE,), st, 1, "person", box(5, 16)) == []


def test_line_class_filter_and_direction():
    st = RuleState()
    evaluate((LINE,), st, 1, "car", box(5, 5))
    assert evaluate((LINE,), st, 1, "car", box(5, 15)) == []
    pos = Rule("p", "line_crossing", (), ((0.0, 10.0), (20.0, 10.0)), "positive")
    st = RuleState()
    evaluate((pos,), st, 1, "person", box(5, 5))
    assert evaluate((pos,), st, 1, "person", box(5, 15)) == ["p"]  # moving down = positive
    evaluate((pos,), st, 2, "person", box(5, 15))
    assert evaluate((pos,), st, 2, "person", box(5, 5)) == []  # moving up = negative, filtered


def test_zone_entry_only_on_transition():
    st = RuleState()
    assert evaluate((ZONE,), st, 1, "person", box(20, 5)) == []
    assert evaluate((ZONE,), st, 1, "person", box(5, 5)) == ["z"]
    assert evaluate((ZONE,), st, 1, "person", box(6, 5)) == []
    assert evaluate((ZONE,), st, 1, "person", box(20, 5)) == []
    assert evaluate((ZONE,), st, 1, "person", box(5, 5)) == ["z"]  # re-entry


def test_track_first_seen_inside_zone_is_not_entry():
    st = RuleState()
    assert evaluate((ZONE,), st, 1, "person", box(5, 5)) == []


def test_point_in_polygon():
    sq = ZONE.points
    assert point_in_polygon((5, 5), sq)
    assert not point_in_polygon((11, 5), sq)


def _cross_dir(direction, p1, p2, pts=((0.0, 10.0), (20.0, 10.0))):
    r = Rule("r", "line_crossing", (), pts, direction)
    st = RuleState()
    evaluate((r,), st, 1, "car", box(*p1))
    return evaluate((r,), st, 1, "car", box(*p2))


def test_image_directions_ignore_how_the_line_was_drawn():
    assert _cross_dir("down", (5, 5), (5, 15)) == ["r"]
    assert _cross_dir("down", (5, 15), (5, 5)) == []
    assert _cross_dir("up", (5, 15), (5, 5)) == ["r"]
    # same line drawn right-to-left: 'down' still means y increasing
    rev = ((20.0, 10.0), (0.0, 10.0))
    assert _cross_dir("down", (5, 5), (5, 15), rev) == ["r"]
    vert = ((10.0, 0.0), (10.0, 20.0))
    assert _cross_dir("right", (5, 5), (15, 5), vert) == ["r"]
    assert _cross_dir("left", (5, 5), (15, 5), vert) == []


def test_unknown_direction_rejected(tmp_path):
    import pytest

    from pipeline.rules import load_rules

    p = tmp_path / "t.yaml"
    p.write_text(
        "cameras:\n  c:\n    rules:\n      - {name: a, type: line_crossing,"
        " points: [[0,0],[1,0]], direction: sideways}\n"
    )
    with pytest.raises(ValueError):
        load_rules(str(p))

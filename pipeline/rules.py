"""Per-frame rule evaluation. Pure functions, no I/O except load_rules."""

from __future__ import annotations

from dataclasses import dataclass, field

import yaml

Point = tuple[float, float]


@dataclass(frozen=True)
class Rule:
    name: str
    type: str  # "line_crossing" | "zone_entry"
    classes: tuple[str, ...] = ()  # empty = any class
    points: tuple[Point, ...] = ()  # line: 2 points; zone: polygon
    direction: str = "any"  # line only, see DIRECTIONS
    comparison_only: bool = False  # events are recorded, but no incidents are built from them


# up/down/left/right are IMAGE directions of the track's movement across the line (down = y grows),
# independent of which way the line was drawn. positive/negative are relative to the line a->b.
DIRECTIONS = ("any", "positive", "negative", "up", "down", "left", "right")


# Detector labels flip between these on one physical vehicle, so rules match the group, not a label.
DEFAULT_CLASS_GROUPS = {"vehicle": ("car", "truck", "bus", "motorcycle")}


@dataclass(frozen=True)
class CameraRules:
    rules: tuple[Rule, ...] = ()
    before_s: float = 3.0
    after_s: float = 3.0
    max_incident_s: float = 12.0  # a merged incident never grows past this; a new one starts


def expand_classes(names, groups: dict[str, tuple[str, ...]]) -> tuple[str, ...]:
    out: list[str] = []
    for n in names:
        for c in groups.get(n, (n,)):
            if c not in out:
                out.append(c)
    return tuple(out)


def load_rules(path: str) -> dict[str, CameraRules]:
    with open(path) as f:
        raw = yaml.safe_load(f) or {}
    groups = {k: tuple(v) for k, v in DEFAULT_CLASS_GROUPS.items()}
    groups.update({k: tuple(v) for k, v in (raw.get("class_groups") or {}).items()})
    out: dict[str, CameraRules] = {}
    for cam_id, cfg in (raw.get("cameras") or {}).items():
        rules = []
        for r in cfg.get("rules", []):
            if r["type"] not in ("line_crossing", "zone_entry"):
                raise ValueError(f"unknown rule type {r['type']!r} in rule {r.get('name')!r}")
            pts = tuple((float(x), float(y)) for x, y in (r.get("points") or r.get("polygon")))
            if r["type"] == "line_crossing" and len(pts) != 2:
                raise ValueError(f"line rule {r['name']!r} needs exactly 2 points")
            if r["type"] == "zone_entry" and len(pts) < 3:
                raise ValueError(f"zone rule {r['name']!r} needs at least 3 points")
            if r.get("direction", "any") not in DIRECTIONS:
                raise ValueError(f"rule {r['name']!r}: direction must be one of {DIRECTIONS}")
            rules.append(
                Rule(
                    name=r["name"],
                    type=r["type"],
                    classes=expand_classes(r.get("classes", []), groups),
                    points=pts,
                    direction=r.get("direction", "any"),
                    comparison_only=bool(r.get("comparison_only", False)),
                )
            )
        inc = cfg.get("incident", {})
        before, after = float(inc.get("before_s", 3)), float(inc.get("after_s", 3))
        max_s = float(inc.get("max_incident_s", 12))
        if max_s < before + after:
            raise ValueError(f"{cam_id}: max_incident_s ({max_s}) < before_s + after_s")
        out[cam_id] = CameraRules(tuple(rules), before, after, max_s)
    return out


def bbox_center(b) -> Point:
    return ((b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0)


def _cross(o: Point, a: Point, b: Point) -> float:
    return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])


def segments_cross(p1: Point, p2: Point, a: Point, b: Point) -> int:
    """Return 0 if segment p1-p2 does not cross segment a-b (strictly), else the direction:
    +1 if p2 is on the positive side of a->b (cross product > 0), -1 otherwise."""
    d1, d2 = _cross(a, b, p1), _cross(a, b, p2)
    d3, d4 = _cross(p1, p2, a), _cross(p1, p2, b)
    if d1 * d2 < 0 and d3 * d4 < 0:
        return 1 if d2 > 0 else -1
    return 0


def point_in_polygon(p: Point, poly: tuple[Point, ...]) -> bool:
    x, y = p
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


@dataclass
class RuleState:
    """Per-track memory needed to detect transitions."""

    last_center: dict[int, Point] = field(default_factory=dict)
    inside: dict[tuple[int, str], bool] = field(default_factory=dict)


def evaluate(rules: tuple[Rule, ...], state: RuleState, track_id: int, cls: str, bbox) -> list[str]:
    """Return names of rules fired by this track on this frame; update state."""
    center = bbox_center(bbox)
    prev = state.last_center.get(track_id)
    fired: list[str] = []
    for rule in rules:
        if rule.classes and cls not in rule.classes:
            continue
        if rule.type == "line_crossing":
            if prev is None:
                continue
            d = segments_cross(prev, center, rule.points[0], rule.points[1])
            if d == 0:
                continue
            if rule.direction == "positive" and d < 0:
                continue
            if rule.direction == "negative" and d > 0:
                continue
            dx, dy = center[0] - prev[0], center[1] - prev[1]
            wrong_way = {
                "down": dy <= 0,
                "up": dy >= 0,
                "right": dx <= 0,
                "left": dx >= 0,
            }.get(rule.direction, False)
            if wrong_way:
                continue
            fired.append(rule.name)
        else:  # zone_entry: fires on outside -> inside transition only
            now_in = point_in_polygon(center, rule.points)
            key = (track_id, rule.name)
            was_in = state.inside.get(key)
            state.inside[key] = now_in
            if now_in and was_in is False:
                fired.append(rule.name)
            # A track first seen already inside the zone is not an "entry".
    state.last_center[track_id] = center
    return fired

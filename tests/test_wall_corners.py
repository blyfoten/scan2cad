"""How walls at an angle are drawn where they meet other walls."""

from __future__ import annotations

import math

import pytest
from shapely.geometry import Point
from shapely.ops import unary_union

from scan2cad.cad.plan import Wall, wall_polygons, wall_solids


def wall(name, a, b, thickness=200.0, exterior=False):
    return Wall(name, a, b, thickness, exterior)


def at(degrees, length, start=(0.0, 0.0)):
    return start[0] + length * math.cos(math.radians(degrees)), start[1] + length * math.sin(math.radians(degrees))


def has_corner(shape, p):
    return min(math.dist(p, c) for c in shape.exterior.coords) < 0.01


@pytest.mark.parametrize("degrees", [35, 45, 60, 100, 135, 160])
@pytest.mark.parametrize("turned", [False, True])
def test_equally_thick_walls_meet_on_half_the_angle(degrees, turned):
    second = at(degrees, 3000)
    a = wall("A", (0, 0), (3000, 0))
    b = wall("B", second, (0, 0)) if turned else wall("B", (0, 0), second)
    shapes = wall_polygons([a, b])
    reach = 100 / math.sin(math.radians(degrees / 2))
    outer, inner = at(degrees / 2 + 180, reach), at(degrees / 2, reach)
    for s in shapes:
        assert len(s.exterior.coords) == 5 and has_corner(s, outer) and has_corner(s, inner)
    assert shapes[0].intersection(shapes[1]).area < 1
    assert len(unary_union(shapes).buffer(0.01, join_style="mitre").simplify(0.1).exterior.coords) == 7  # six corners


def test_walls_of_different_thickness_have_unbroken_faces():
    a, b = wall("A", (3000, 0), (0, 0), 300), wall("B", (0, 0), at(135, 3000), 100)
    one, two = wall_polygons([a, b])
    shared = [p for p in one.exterior.coords[:-1] if has_corner(two, p)]
    assert len(shared) == 2 and one.intersection(two).area < 1
    assert sorted(abs(p[1]) for p in shared) == pytest.approx([150, 150])


def test_ends_that_miss_each_other_a_little_still_make_a_corner():
    shapes = wall_polygons([wall("A", (60, 0), (3000, 0)), wall("B", at(120, 40), at(120, 3000))])
    assert all(has_corner(s, at(240, 100 / math.sin(math.radians(60)))) for s in shapes)


def test_a_wall_that_ends_against_another_does_not_stick_out_behind_it():
    host = wall("A", (-3000, 0), (3000, 0), 100)
    slanting = wall("B", (0, 0), at(30, 3000), 300)
    solid = unary_union(wall_polygons([host, slanting]))
    assert solid.bounds[1] == pytest.approx(-50)
    assert solid.contains(Point(at(120, 100, at(30, 160))))  # filled right up to the host


def test_a_loose_end_is_square():
    shape, = wall_polygons([wall("A", (0, 0), at(45, 3000))])
    assert len(shape.exterior.coords) == 5 and shape.area == pytest.approx(3000 * 200)


def test_level_and_plumb_walls_are_drawn_as_before():
    walls = [wall("A", (0, 0), (3000, 0)), wall("B", (3000, 0), (3000, 2000)), wall("C", (1000, 0), (1000, 2000), 100)]
    alone = [w.polygon() for w in walls]
    assert all(p.equals(q) for p, q in zip(wall_polygons(walls), alone))
    away = wall("D", (9000, 9000), at(45, 500, (9000, 9000)))
    assert all(p.equals_exact(q, 1e-6) or p.symmetric_difference(q).area < 1 for p, q in zip(wall_polygons([*walls, away]), alone))


def test_a_corner_between_an_outer_and_an_inner_wall_has_no_overlap():
    ext, inner = wall_solids([wall("A", (0, 0), (3000, 0), exterior=True), wall("B", (0, 0), at(120, 3000))])
    assert ext.intersection(inner).area < 1 and ext.distance(inner) < 0.01

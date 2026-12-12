"""Paredes de soporte (M8, paper §6.3): qué ejes alcanza una pared sin cruzar piezas."""

import pytest

pytest.importorskip("ortools")

from mechchar.core.layerbuild import build_layer_problem, plan_input_train  # noqa: E402
from mechchar.core.layerplan import solve_rig_layers  # noqa: E402
from mechchar.core.support import (  # noqa: E402
    layer_occupancy,
    plan_support,
    support_shafts,
)
from mechchar.export.stl import fabrication_kwargs  # noqa: E402
from tests.test_export_axles import biped_rig, leg_mechanism  # noqa: E402,F401,F811

SCALE = 30.0


@pytest.fixture(scope="module")
def res(biped_rig):  # noqa: F811
    train, axes = plan_input_train(biped_rig, "right")
    out = solve_rig_layers(biped_rig, train, axes, n_steps=12, **fabrication_kwargs(SCALE))
    assert out.ok
    return out


def test_the_problem_lists_the_pivots_against_the_frame(biped_rig):  # noqa: F811
    train, axes = plan_input_train(biped_rig, "right")
    p = build_layer_problem(biped_rig, train, axes)
    assert {w.body for w in p.wall_pins} == {
        "l_leg:crank", "r_leg:crank", "l_leg:rocker", "r_leg:rocker"
    }  # fmt: skip
    assert all(w.radius == 0.08 for w in p.wall_pins)


def test_the_shafts_are_the_gear_axles_and_one_pivot_shared_by_both_rockers(res):
    shafts = support_shafts(res)
    by = {s.name: s for s in shafts}
    assert set(by) == {"entrada", "l_leg", "intermedio 1.1", "pivote 1"}
    assert by["pivote 1"].kind == "pivot" and set(by["pivote 1"].members) == {
        "l_leg:rocker", "r_leg:rocker"
    }  # fmt: skip
    # los pivotes de las manivelas son el eje del engranaje: no se repiten
    assert not any(s.kind == "pivot" and "l_leg:crank" in s.members for s in shafts)
    for s in shafts:
        assert 0 <= s.first_layer <= s.last_layer < res.plan.n_layers


def test_the_occupancy_has_one_swept_region_per_layer(res):
    occ = layer_occupancy(res)
    assert len(occ) == res.plan.n_layers and all(not g.is_empty for g in occ)


def test_auto_picks_the_fewest_walls_and_reports_what_it_cannot_hold(res):
    plan = plan_support(res)
    assert [w.side for w in plan.walls] == ["bottom"]
    assert set(plan.walls[0].shafts) == {"entrada", "intermedio 1.1", "pivote 1"}
    assert plan.unsupported == ("l_leg",) and not plan.ok
    # el eje de las piernas lo tapan la capa de abajo y la de arriba (el feedback del paper)
    below, above = plan.blocked_by["l_leg"]
    assert below and above and plan.reach["l_leg"] == (False, False)
    assert plan.posts == ()


def test_two_walls_share_the_outline_and_get_four_posts_outside_the_swept_area(res):
    plan = plan_support(res, sides=("bottom", "top"))
    assert [w.side for w in plan.walls] == ["bottom", "top"]
    assert (plan.walls[0].outline == plan.walls[1].outline).all()
    assert len(plan.posts) == 4
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union

    swept = unary_union(layer_occupancy(res))
    plate = Polygon(plan.walls[0].outline)
    for q in plan.posts:
        disc = Point(q.x, q.y).buffer(q.radius)
        assert plate.contains(disc) and not swept.intersects(disc)


def test_one_side_only_and_validation(res):
    top = plan_support(res, sides=("top",))
    assert [w.side for w in top.walls] == ["top"]
    assert plan_support(res, sides=("bottom", "top"), posts=2).posts.__len__() == 2
    for bad in ({"sides": "left"}, {"sides": ()}, {"sides": ("top", "top")}, {"margin": 0.0},
                {"posts": 5}, {"clearance": -1.0}, {"post_radius": -0.1}):
        with pytest.raises(ValueError):
            plan_support(res, **bad)


def test_support_walls_asks_the_solver_for_a_free_end_on_every_axle(biped_rig):  # noqa: F811
    train, axes = plan_input_train(biped_rig, "right")
    plain = build_layer_problem(biped_rig, train, axes)
    walled = build_layer_problem(biped_rig, train, axes, support_walls=True)
    assert sum(p.open_end for p in plain.pins) == 1  # solo el eje de entrada
    # el eje de entrada, el de las piernas, el intermedio y el pivote de los balancines
    assert sum(p.open_end for p in walled.pins) == 4
    assert all(a.pin is not None for a in walled.axles)

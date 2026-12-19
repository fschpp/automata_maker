"""Capas de un rig de punta a punta (M6, bundle 3)."""

import pytest

pytest.importorskip("ortools")

from mechchar.core import layerplan  # noqa: E402
from mechchar.core.character import Character, Part, biped_character  # noqa: E402
from mechchar.core.gearlink import plan_rig_train  # noqa: E402
from mechchar.core.layerbuild import z_order  # noqa: E402
from mechchar.core.layerplan import solve_rig_layers  # noqa: E402
from mechchar.core.layers import collisions, pin_conflicts  # noqa: E402
from mechchar.core.rig import MultiRig  # noqa: E402
from tests.test_layerbuild import chassis, fake_rig  # noqa: E402
from tests.test_rig import leg_mechanism, make_specs  # noqa: E402,F401


def box(cx, h=0.5):
    return [(cx - h, -h), (cx + h, -h), (cx + h, h), (cx - h, h)]


def planes(*zs):
    """Un personaje con una pieza por z (a, b, c, …), separadas en x."""
    parts = [Part(chr(97 + i), 0.0, 0.0, 0.0, box(3.0 * i), z=float(z)) for i, z in enumerate(zs)]
    return fake_rig([], character=Character("planos", parts=parts))


# --- z_order -----------------------------------------------------------------------------------


def test_z_order_pairs_each_part_with_the_parts_of_the_next_plane():
    assert z_order(planes(0, 0, 1)) == (("a", "c"), ("b", "c"))
    assert set(z_order(planes(2, 0, 1))) == {("b", "c"), ("c", "a")}  # b(0) < c(1) < a(2)


def test_z_order_is_empty_with_one_plane_and_ignores_close_values():
    assert z_order(planes(0, 0, 0)) == ()
    assert z_order(planes(0.0, 5e-7)) == ()  # dentro de la tolerancia: el mismo plano
    assert len(z_order(planes(0.0, 5e-7), tol=0.0)) == 1


def test_z_order_validates_tol():
    with pytest.raises(ValueError, match="tol"):
        z_order(planes(0, 1), tol=-1.0)


# --- el bípedo real ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def biped(leg_mechanism):  # noqa: F811
    rig = MultiRig(biped_character(), make_specs(leg_mechanism))
    return rig, solve_rig_layers(rig, n_steps=12, time_limit=10.0)


def test_the_biped_solves_and_every_collision_and_pin_is_respected(biped):
    _, res = biped
    assert res.ok and res.plan.n_layers >= 2
    p, layers = res.problem, res.plan.layers
    for pair in collisions(p.bodies):
        i, j = sorted(pair)
        assert layers[p.bodies[i].name] != layers[p.bodies[j].name]
    for k, i in pin_conflicts(p.bodies, p.pins):
        ls = [layers[n] for n in p.pins[k].members]
        assert not (min(ls) <= layers[p.bodies[i].name] <= max(ls))


def test_the_left_leg_sits_below_the_right_one_by_part_z(biped):
    rig, res = biped
    assert res.used_part_z and res.notes == ()
    layers = res.plan.layers
    left = [layers[q.name] for q in rig.character.parts if q.name.startswith("l_")]
    right = [layers[q.name] for q in rig.character.parts if q.name.startswith("r_")]
    assert max(left) <= min(right)


def test_ignoring_part_z_still_gives_a_valid_plan(leg_mechanism):  # noqa: F811
    rig = MultiRig(biped_character(), make_specs(leg_mechanism))
    res = solve_rig_layers(rig, n_steps=12, use_part_z=False)
    assert res.ok and not res.used_part_z and res.notes == ()


def test_heights_stack_without_gaps_and_cover_every_body(biped):
    _, res = biped
    assert len(res.bodies) == len(res.problem.bodies)
    assert [b.name for b in res.bodies] == [b.name for b in res.problem.bodies]
    assert res.layer_z[0] == 0.0
    for k in range(1, len(res.layer_z)):
        assert res.layer_z[k] == pytest.approx(res.layer_z[k - 1] + res.thickness[k - 1])
    assert res.total_height == pytest.approx(sum(res.thickness))
    for b, src in zip(res.bodies, res.problem.bodies, strict=True):
        assert b.z0 == pytest.approx(res.layer_z[b.layer])
        assert b.z1 - b.z0 == pytest.approx(res.thickness[b.layer])
        assert b.z1 - b.z0 >= src.thickness - 1e-12
    assert sorted(n for names in res.by_layer() for n in names) == sorted(
        b.name for b in res.problem.bodies
    )
    assert all(res.by_layer())  # no hay capas vacías


# --- sin personaje, con red de engranajes ------------------------------------------------------


def test_two_mechanisms_with_a_gear_train_solve_with_the_gears_on_their_layers():
    rig = fake_rig([(0.0, 0.0), (16.0, 3.0)])
    train, axes = plan_rig_train(rig)
    res = solve_rig_layers(rig, train, axes, n_steps=12)
    assert res.ok and not res.used_part_z  # sin personaje no hay orden z que respetar
    gears = [b for b in res.bodies if b.name.startswith("engranaje")]
    assert gears
    for a, b in res.problem.meshes:
        assert res.plan.layers[a] == res.plan.layers[b]


# --- si el orden de z no alcanza ---------------------------------------------------------------


def test_a_part_z_order_without_solution_falls_back_and_says_so(monkeypatch):
    rig = fake_rig([], character=chassis())  # base y tapa se pisan: capas distintas
    monkeypatch.setattr(layerplan, "z_order", lambda r: (("base", "tapa"), ("tapa", "base")))
    res = solve_rig_layers(rig, n_steps=4)
    assert res.ok and not res.used_part_z
    assert len(res.notes) == 1 and "sin ese orden" in res.notes[0]
    assert res.plan.layers["base"] != res.plan.layers["tapa"]


def _without_free_ends(monkeypatch):
    """Un ``assign_layers`` al que le falla todo lo que pide extremos libres (``open_ends``)."""
    real = layerplan.assign_layers

    def fake(*args, open_ends=True, **kw):
        if open_ends:
            return layerplan.LayerPlan({}, 0, 0, False, ("no hay capas con los extremos libres",))
        return real(*args, open_ends=False, **kw)

    monkeypatch.setattr(layerplan, "assign_layers", fake)


def test_dropping_the_free_ends_to_find_layers_is_reported_in_a_flag(monkeypatch):
    rig = fake_rig([(0.0, 0.0), (16.0, 3.0)])
    train, axes = plan_rig_train(rig)
    assert not solve_rig_layers(rig, train, axes, n_steps=12).open_ends_dropped
    _without_free_ends(monkeypatch)
    res = solve_rig_layers(rig, train, axes, n_steps=12)
    assert res.ok and res.open_ends_dropped
    assert any("sin esa condición" in n for n in res.notes)
    # si el que pide el lado libre no es el del eje de entrada, no hay nada que soltar
    assert not solve_rig_layers(
        rig, train, axes, n_steps=12, free_input_axle=False
    ).open_ends_dropped


def test_no_solution_at_all_returns_the_reason_and_no_layers():
    rig = fake_rig([], character=chassis())
    res = solve_rig_layers(rig, n_steps=4, max_layers=1)
    assert not res.ok and res.plan.problems
    assert res.bodies == () and res.thickness == () and res.layer_z == ()
    assert res.total_height == 0.0 and res.by_layer() == []


def test_build_errors_still_raise():
    with pytest.raises(ValueError, match="positivo"):
        solve_rig_layers(fake_rig([], character=chassis()), link_width=0.0)

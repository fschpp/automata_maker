"""Agregar ejes a una red ya planificada sin tocar lo ya fijado (M5, restricciones duras)."""

from dataclasses import replace

import numpy as np
import pytest

from mechchar.core.gearnet import (
    Axis,
    extend_train,
    plan_train,
    simulate_train,
    train_problems,
)


def base_train():
    """Entrada en el origen y un eje a 10: módulo 0,5, 16 dientes en los extremos."""
    return plan_train([Axis("in", 0, 0), Axis("A", 10, 0)], 0)


def speeds(train) -> np.ndarray:
    angles = simulate_train(train, 12)
    return angles[5] / angles[5, train.root]


def wanted(train) -> np.ndarray:
    return np.array([1.0 if a.same_direction else -1.0 for a in train.axes])


def good(train) -> None:
    assert train.ok, train.problems
    assert train_problems(train) == []
    assert speeds(train) == pytest.approx(wanted(train), abs=1e-6)


def test_the_base_network_is_what_the_tests_assume():
    t = base_train()
    assert t.ok and t.module == pytest.approx(0.5) and t.end_teeth == 16 and len(t.connections) == 1


# ---- lo ya fijado no cambia -------------------------------------------------------------------


def test_the_new_axis_is_added_and_the_old_connections_are_the_very_same_objects():
    t = base_train()
    out = extend_train(t, [Axis("B", 20, 0)])
    good(out)
    assert len(out.connections) == 2
    assert out.connections[0] is t.connections[0]  # no se copió ni se recalculó
    assert out.module == t.module and out.end_teeth == t.end_teeth
    assert [a.name for a in out.axes] == ["in", "A", "B"]


def test_a_closer_axis_that_still_fits_does_not_shrink_the_module_like_a_full_replan_does():
    t = base_train()
    new = Axis("N", 10, 8.5)  # más cerca que los 10 de la red original
    out = extend_train(t, [new])
    good(out)
    assert out.module == pytest.approx(0.5) and out.connections[0] is t.connections[0]
    replanned = plan_train([*t.axes, new], 0)  # recalcular todo: achica el módulo común
    assert replanned.module == pytest.approx(0.425)
    assert replanned.connections[0] != t.connections[0]  # y cambia los engranajes ya decididos


def test_an_axis_too_close_for_the_fixed_gears_is_reported_not_squeezed_in():
    t = base_train()
    out = extend_train(t, [Axis("N", 10, 3)])
    assert not out.ok and len(out.connections) == 1  # el eje nuevo no se unió
    assert out.connections[0] is t.connections[0] and out.module == t.module
    assert "sin cambiar los engranajes ya fijados" in out.problems[0]
    assert "'N'" in out.problems[0] and "'A'" in out.problems[0]
    assert plan_train(
        [*t.axes, Axis("N", 10, 3)], 0
    ).ok  # recalcular todo sí lo logra, cambiando todo


def test_the_new_gears_do_not_touch_the_old_ones():
    t = base_train()
    out = extend_train(t, [Axis("B", 10, 10), Axis("C", 0, 10)])
    good(out)  # train_problems revisa que ningún engranaje de la misma capa se pise
    assert len(out.connections) == 3


# ---- varios pasos ------------------------------------------------------------------------------


def test_extending_twice_keeps_everything_from_both_earlier_steps():
    t = base_train()
    one = extend_train(t, [Axis("B", 20, 0)])
    two = extend_train(one, [Axis("C", 10, 10)])
    good(two)
    assert two.connections[0] is t.connections[0]
    assert two.connections[1] is one.connections[1]
    assert len(two.connections) == 3 and two.module == t.module


def test_extending_with_nothing_returns_the_same_network():
    t = base_train()
    assert extend_train(t, []) is t


def test_the_problems_the_network_already_had_are_kept():
    t = replace(base_train(), problems=("un problema anterior",))
    out = extend_train(t, [Axis("B", 20, 0)])
    assert out.problems == ("un problema anterior",)
    assert out.connections[0] is t.connections[0]


# ---- sentido de giro y qué eje se une a cuál -------------------------------------------------


def test_the_requested_direction_decides_the_parity_of_the_intermediates():
    t = base_train()
    same = extend_train(t, [Axis("S", 20, 0, same_direction=True)]).connections[-1]
    opposite = extend_train(t, [Axis("O", 20, 0, same_direction=False)]).connections[-1]
    assert same.same_direction and same.intermediates % 2 == 1
    assert not opposite.same_direction and opposite.intermediates % 2 == 0
    good(extend_train(t, [Axis("O", 20, 0, same_direction=False)]))


def test_by_default_each_new_axis_joins_the_nearest_one_already_connected():
    t = base_train()
    out = extend_train(t, [Axis("N", 10, 10), Axis("M", -1, 10)])
    by_child = {c.b: c.a for c in out.connections[1:]}
    assert by_child == {2: 1, 3: 0}  # N a A (10), M a la entrada (10,05; a N sería 11)


def test_parents_can_force_which_axis_a_new_one_joins():
    t = base_train()
    out = extend_train(t, [Axis("N", 10, 10), Axis("M", -1, 10)], parents={3: 2})
    good(out)
    by_child = {c.b: c.a for c in out.connections[1:]}
    assert by_child == {2: 1, 3: 2}


def test_a_chain_of_new_axes_that_wait_for_each_other_is_reported():
    t = base_train()
    out = extend_train(t, [Axis("N", 10, 10), Axis("M", 0, 10)], parents={2: 3, 3: 2})
    assert not out.ok and len(out.connections) == 1
    assert "no se pudo unir" in out.problems[-1]


@pytest.mark.parametrize(
    "parents", [{1: 0}, {2: 2}, {2: 9}, {9: 0}], ids=["no es nuevo", "consigo", "no existe", "hijo"]
)
def test_bad_parents_are_rejected(parents):
    with pytest.raises(ValueError):
        extend_train(base_train(), [Axis("N", 10, 10)], parents=parents)


def test_a_parent_that_coincides_with_the_child_is_rejected():
    with pytest.raises(ValueError, match="coinciden"):
        extend_train(base_train(), [Axis("N", 10, 0)], parents={2: 1})


# ---- ejes que coinciden -------------------------------------------------------------------------


def test_a_new_axis_at_an_existing_axis_shares_it_without_new_gears():
    t = base_train()
    out = extend_train(t, [Axis("same spot", 10, 0)])
    good(out)
    assert len(out.connections) == 1 and out.shared == ((1, 2),)


def test_a_new_axis_at_an_existing_one_that_turns_the_other_way_is_a_problem():
    out = extend_train(base_train(), [Axis("back", 10, 0, same_direction=False)])
    assert not out.ok and "sentidos opuestos" in out.problems[-1]


# ---- sin nada que fijar ------------------------------------------------------------------------


def test_a_network_with_no_connections_yet_is_planned_from_scratch():
    alone = plan_train([Axis("in", 0, 0)], 0)
    out = extend_train(alone, [Axis("A", 10, 0)])
    ref = plan_train([Axis("in", 0, 0), Axis("A", 10, 0)], 0)
    assert out.module == ref.module and out.connections == ref.connections


def test_the_parents_are_honoured_when_there_is_nothing_yet_to_fix():
    alone = plan_train([Axis("in", 0, 0)], 0)
    out = extend_train(alone, [Axis("A", 10, 0), Axis("B", 10, 10)], parents={2: 0})
    assert {(c.a, c.b) for c in out.connections} == {(0, 1), (0, 2)}


def test_a_non_finite_position_is_rejected():
    with pytest.raises(ValueError):
        extend_train(base_train(), [Axis("bad", float("nan"), 0)])


def test_a_module_chosen_by_hand_is_the_one_that_stays_fixed():
    t = plan_train([Axis("in", 0, 0), Axis("A", 10, 0)], 0, module=0.4)
    assert t.module == pytest.approx(0.4) and t.end_teeth == 20  # no es el de por defecto (0,5)
    out = extend_train(t, [Axis("B", 20, 0)])
    good(out)
    assert out.module == pytest.approx(0.4) and out.end_teeth == 20
    assert {g.teeth for g in (out.connections[-1].gears[0], out.connections[-1].gears[-1])} == {
        20
    }  # el extremo nuevo, igual de grande


def test_an_old_problem_about_shared_axes_is_not_repeated_by_extending():
    old = plan_train(
        [Axis("in", 0, 0), Axis("A", 10, 0), Axis("A2", 10, 0, same_direction=False)], 0
    )
    assert sum("sentidos opuestos" in p for p in old.problems) == 1
    out = extend_train(old, [Axis("B", 20, 0)])
    assert sum("sentidos opuestos" in p for p in out.problems) == 1
    assert out.connections[0] is old.connections[0]

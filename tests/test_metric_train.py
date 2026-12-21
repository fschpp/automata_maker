"""Entrenamiento de la métrica entre curvas (paper §5.2)."""

import math

import numpy as np
import pytest
from scipy.optimize import minimize

from mechchar.db import metric_train as mt
from mechchar.db.metric_train import (
    CLASSES,
    GAMMA,
    N_ENTRIES,
    MetricTrainer,
    classify,
    learned_distance,
    pair_vector,
    sample_pairs,
    train_metric,
)


def circle(m=200, r=1.0):
    t = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False)
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def ellipse(a=2.0, b=1.0, m=200, rot=0.0):
    t = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False)
    p = np.column_stack([a * np.cos(t), b * np.sin(t)])
    c, s = math.cos(rot), math.sin(rot)
    return p @ np.array([[c, s], [-s, c]])


def wobbly(k=3, amp=0.08, m=200):
    t = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False)
    r = 1.0 + amp * np.sin(k * t)
    return np.column_stack([r * np.cos(t), r * np.sin(t)])


def eight(m=200, scale=1.0):
    # el desfase hace que el cruce del centro caiga entre dos segmentos (no justo en un vértice)
    t = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False) + 0.3
    return scale * np.column_stack([np.sin(t), np.sin(t) * np.cos(t)])


# ---- el vector de diferencias ----------------------------------------------------------------


def test_the_pair_vector_has_the_paper_entries():
    x = pair_vector(circle(), ellipse())
    assert x.shape == (N_ENTRIES,) == (8,) and len(mt.ENTRY_NAMES) == N_ENTRIES
    assert np.all(np.isfinite(x))


def test_a_curve_against_itself_is_all_zeros():
    assert pair_vector(wobbly(), wobbly()) == pytest.approx(np.zeros(N_ENTRIES), abs=1e-9)


def test_the_vector_ignores_position_size_rotation_start_and_direction():
    base = ellipse(2.0, 1.0)
    moved = (base * 3.7) @ np.array([[0.6, -0.8], [0.8, 0.6]]) + np.array([5.0, -2.0])
    shifted = np.roll(moved, 37, axis=0)
    reversed_ = shifted[::-1]
    for other in (moved, shifted, reversed_):
        x = pair_vector(base, other)
        assert x[:6] == pytest.approx(np.zeros(6), abs=1e-3)  # las características no cambian
        assert np.abs(x[6:]).max() < 0.05  # posición y dirección: solo el error de muestrear


def test_the_vector_notices_a_different_shape():
    x = pair_vector(circle(), ellipse(2.0, 1.0))
    assert 0.3 < x[2] < 0.5  # elipticidad: 1 contra algo menos de 0,7 (puntos equiespaciados)
    assert x[6] > 0.05 and x[7] > 0.05  # posición y dirección alineadas no coinciden
    cross = pair_vector(circle(), eight())
    assert abs(cross[5]) == pytest.approx(1.0)  # una autointersección contra ninguna


def test_the_squared_entries_do_not_depend_on_the_order_of_the_pair():
    a, b = wobbly(), ellipse(1.5, 1.0, rot=0.4)
    assert pair_vector(a, b) ** 2 == pytest.approx(pair_vector(b, a) ** 2, rel=1e-6, abs=1e-9)


def test_curves_of_different_sampling_are_normalized_the_same_way():
    x = pair_vector(circle(120), circle(300, 5.0))
    assert x == pytest.approx(np.zeros(N_ENTRIES), abs=5e-3)


# ---- el entrenamiento -------------------------------------------------------------------------


def unit(m):
    v = np.zeros(N_ENTRIES)
    v[m] = 1.0
    return v


def test_a_case_solved_by_hand():
    # los parecidos solo difieren en las entradas 0 y 1; los distintos solo en la 2: el óptimo
    # pone todo el peso en la entrada 2 (justo γ² / 1) y cero en las demás
    sim = [0.5 * unit(0), 0.3 * unit(1)]
    dis = [unit(2), 2.0 * unit(2)]
    res = train_metric(sim, dis)
    assert res.success and res.ignored == ()
    expect = np.zeros(N_ENTRIES)
    expect[2] = GAMMA**2 / 4.0  # el par con diferencia 2 es el que más exige: 4·A ≥ 1... no
    expect[2] = GAMMA**2  # el de diferencia 1 manda: A·1 ≥ 1
    assert res.weights == pytest.approx(expect, abs=1e-8)
    assert res.objective == pytest.approx(mt.K_REG * 1.0)


def test_the_weights_satisfy_the_constraints_and_are_not_negative():
    rng = np.random.default_rng(3)
    sim = list(rng.normal(0.0, 0.3, (12, N_ENTRIES)))
    dis = list(rng.normal(0.0, 1.0, (12, N_ENTRIES)))
    res = train_metric(sim, dis)
    assert res.success and (res.weights >= -1e-12).all()
    for x in dis:
        assert learned_distance(x, res.weights) >= GAMMA - 1e-7


def test_it_finds_the_same_optimum_as_sequential_quadratic_programming():
    rng = np.random.default_rng(11)
    sim = rng.normal(0.0, 0.4, (10, N_ENTRIES))
    dis = rng.normal(0.0, 1.0, (10, N_ENTRIES))
    res = train_metric(list(sim), list(dis))
    sq_s, sq_d = sim**2, dis**2

    def objective(a):
        return float((sq_s @ a).sum() + mt.K_REG * a.sum())

    cons = [{"type": "ineq", "fun": lambda a, q=q: float(q @ a) - GAMMA**2} for q in sq_d]
    slsqp = minimize(
        objective, np.ones(N_ENTRIES), method="SLSQP", bounds=[(0, None)] * N_ENTRIES,
        constraints=cons, options={"maxiter": 500, "ftol": 1e-12},
    )  # fmt: skip
    assert slsqp.success
    assert res.objective == pytest.approx(slsqp.fun, rel=1e-5, abs=1e-8)
    assert res.weights == pytest.approx(slsqp.x, abs=1e-4)


def test_a_larger_gamma_scales_the_weights_with_its_square():
    rng = np.random.default_rng(5)
    sim = list(rng.normal(0.0, 0.3, (8, N_ENTRIES)))
    dis = list(rng.normal(0.0, 1.0, (8, N_ENTRIES)))
    one = train_metric(sim, dis, gamma=1.0).weights
    two = train_metric(sim, dis, gamma=2.0).weights
    assert two == pytest.approx(4.0 * one, rel=1e-6, abs=1e-9)


def test_similar_pairs_pull_the_weights_down_where_they_differ():
    dis = [np.ones(N_ENTRIES)]  # los distintos difieren por igual en todo
    quiet = train_metric([], dis).weights
    # los parecidos difieren mucho en la entrada 4: esa entrada pierde peso
    noisy = train_metric([3.0 * unit(4)] * 5, dis).weights
    assert noisy[4] < quiet[4] - 1e-9 or noisy[4] == pytest.approx(0.0, abs=1e-9)
    assert noisy[4] <= noisy.max() and learned_distance(dis[0], noisy) >= GAMMA - 1e-7


def test_with_no_similar_pairs_the_weights_are_the_smallest_that_separate_the_others():
    res = train_metric([], [unit(1), unit(3)])
    assert res.weights[1] == pytest.approx(1.0) and res.weights[3] == pytest.approx(1.0)
    assert res.weights.sum() == pytest.approx(2.0)


def test_dissimilar_pairs_without_any_difference_are_ignored_and_reported():
    res = train_metric([unit(0) * 0.1], [np.zeros(N_ENTRIES), unit(2)])
    assert res.ignored == (0,) and res.success
    assert res.weights[2] == pytest.approx(1.0)


@pytest.mark.parametrize(
    ("sim", "dis", "kw"),
    [
        ([unit(0)], [], {}),  # sin pares distintos el óptimo es A = 0
        ([], [np.zeros(N_ENTRIES)], {}),  # y si ninguno se puede separar, nada que hacer
        ([], [unit(0)], {"gamma": 0.0}),
        ([], [unit(0)], {"gamma": -1.0}),
        ([], [unit(0)], {"k_reg": -1.0}),
        ([np.ones(5)], [unit(0)], {}),  # forma que no es
        ([], [np.full(N_ENTRIES, np.nan)], {}),
    ],
)
def test_bad_training_data_is_rejected(sim, dis, kw):
    with pytest.raises(ValueError):
        train_metric(sim, dis, **kw)


# ---- clases, muestreo ---------------------------------------------------------------------------


def test_the_four_similarity_classes():
    assert classify(0.0) == CLASSES[0] and classify(0.24) == CLASSES[0]
    assert classify(0.25) == CLASSES[1] and classify(0.49) == CLASSES[1]
    assert classify(0.5) == CLASSES[2] and classify(0.99) == CLASSES[2]
    assert classify(1.0) == CLASSES[3] and classify(50.0) == CLASSES[3]  # d ≥ γ: distintas
    assert classify(1.2, gamma=2.0) == CLASSES[2]  # los umbrales son fracciones de γ


def test_sampled_pairs_are_distinct_sorted_and_reproducible():
    a = sample_pairs(9, 12, np.random.default_rng(1))
    assert a == sample_pairs(9, 12, np.random.default_rng(1)) and len(a) == len(set(a)) == 12
    assert all(i < j for i, j in a) and a == sorted(a)
    assert a != sample_pairs(9, 12, np.random.default_rng(2))
    assert len(sample_pairs(4, 100, np.random.default_rng(0))) == 6  # solo hay 6
    assert sample_pairs(1, 5, np.random.default_rng(0)) == []


# ---- el entrenador ----------------------------------------------------------------------------


def test_the_trainer_starts_with_all_ones_and_waits_for_a_dissimilar_pair():
    t = MetricTrainer()
    assert t.weights == pytest.approx(np.ones(N_ENTRIES))
    t.add(unit(0) * 0.1, True)
    assert t.retrain() is None and t.weights == pytest.approx(np.ones(N_ENTRIES))
    t.add(unit(2), False)
    res = t.retrain()
    assert res is not None and res.success and t.last is res
    assert t.weights[2] == pytest.approx(1.0) and t.weights[0] == pytest.approx(0.0, abs=1e-9)


def test_after_training_each_pair_lands_in_the_right_class():
    t = MetricTrainer()
    sim, dis = 0.05 * unit(0) + 0.02 * unit(1), 1.5 * unit(2)
    t.add(sim, True)
    t.add(dis, False)
    t.retrain()
    assert t.category(sim) == CLASSES[0]
    assert t.category(dis) == CLASSES[3] and t.distance(dis) >= GAMMA


def test_adding_a_pair_to_the_other_list_moves_it_and_discard_removes_it():
    t = MetricTrainer()
    x = unit(3) * 0.7
    t.add(x, True)
    t.add(x, False)  # el usuario cambió de idea
    assert len(t.similar) == 0 and len(t.dissimilar) == 1
    assert t.discard(x) and not t.similar and not t.dissimilar
    assert not t.discard(x)  # ya no estaba


@pytest.mark.parametrize("bad", [np.ones(3), np.full(N_ENTRIES, np.inf)])
def test_the_trainer_rejects_malformed_pairs(bad):
    with pytest.raises(ValueError):
        MetricTrainer().add(bad, True)


def test_the_trainer_round_trips_through_json():
    t = MetricTrainer(gamma=1.5, k_reg=2e-3)
    t.add(unit(0) * 0.2, True)
    t.add(unit(2), False)
    t.add(unit(5) * 2.0, False)
    t.retrain()
    back = MetricTrainer.loads(t.dumps())
    assert back.gamma == 1.5 and back.k_reg == 2e-3
    assert back.weights == pytest.approx(t.weights)
    assert [x.tolist() for x in back.similar] == [x.tolist() for x in t.similar]
    assert [x.tolist() for x in back.dissimilar] == [x.tolist() for x in t.dissimilar]


@pytest.mark.parametrize("w", [[-1.0] + [0.0] * 7, [1.0] * 3, [float("nan")] + [1.0] * 7])
def test_saved_weights_that_do_not_make_a_metric_are_rejected(w):
    data = MetricTrainer().to_dict()
    data["weights"] = w
    with pytest.raises(ValueError):
        MetricTrainer.from_dict(data)


# ---- de punta a punta, con curvas -------------------------------------------------------------


def test_the_learned_metric_separates_what_the_user_called_different():
    t = MetricTrainer()
    similar = [
        (circle(), wobbly(3, 0.05)), (circle(), wobbly(5, 0.04)),
        (ellipse(2.0, 1.0), ellipse(3.0, 1.4, rot=0.7)),
        (ellipse(2.0, 1.0), ellipse(2.5, 1.2)),
    ]  # fmt: skip
    different = [
        (circle(), eight()), (ellipse(2.0, 1.0), eight()),
        (circle(), ellipse(4.0, 1.0)), (wobbly(3, 0.05), eight()),
    ]  # fmt: skip
    for a, b in similar:
        t.add(pair_vector(a, b), True)
    for a, b in different:
        t.add(pair_vector(a, b), False)
    res = t.retrain()
    assert res.success
    for a, b in different:
        assert t.distance_between(a, b) >= GAMMA - 1e-6
    # curvas que no se vieron: lo parecido queda más cerca que lo distinto
    near = t.distance_between(wobbly(4, 0.06), circle(r=2.0))
    near2 = t.distance_between(ellipse(2.2, 1.1, rot=1.0), ellipse(2.0, 1.0))
    far = t.distance_between(eight(scale=2.0), wobbly(4, 0.06))
    assert max(near, near2) < far


def test_training_changes_the_ranking_compared_with_all_coefficients_set_to_one():
    # como la figura 9 del paper: con todo en 1 gana una curva distinta; con los coeficientes
    # entrenados gana la que el usuario considera parecida
    a = ellipse(2.0, 1.0)
    candidates = {"parecida": ellipse(2.4, 1.1, rot=0.5), "distinta": eight(scale=2.0)}
    t = MetricTrainer()
    for x, y in [(circle(), wobbly(3, 0.05)), (ellipse(3, 1), ellipse(2.5, 1.2))]:
        t.add(pair_vector(x, y), True)
    for x, y in [(circle(), eight()), (ellipse(2, 1), eight(scale=2.0))]:
        t.add(pair_vector(x, y), False)
    t.retrain()
    best = min(candidates, key=lambda k: t.distance_between(a, candidates[k]))
    assert best == "parecida"


def test_without_dissimilar_pairs_the_error_says_what_is_missing():
    with pytest.raises(ValueError, match="al menos un par distinto"):
        train_metric([unit(0)], [])
    with pytest.raises(ValueError, match="nada que separar"):
        train_metric([unit(0)], [np.zeros(N_ENTRIES)])


def test_the_learned_distance_is_a_square_root_of_the_weighted_squares():
    w = np.zeros(N_ENTRIES)
    w[0], w[3] = 4.0, 1.0
    assert learned_distance(unit(0), w) == pytest.approx(2.0)  # no 4
    x = np.zeros(N_ENTRIES)
    x[0], x[3] = 3.0, 4.0
    assert learned_distance(x, w) == pytest.approx(math.sqrt(4 * 9 + 16))
    assert learned_distance(x, np.zeros(N_ENTRIES)) == 0.0


def test_if_the_solver_fails_the_trainer_keeps_the_previous_weights(monkeypatch):
    from types import SimpleNamespace

    t = MetricTrainer()
    t.weights = np.full(N_ENTRIES, 2.0)  # unos coeficientes que ya había
    t.add(unit(2), False)
    monkeypatch.setattr(mt, "linprog", lambda *a, **k: SimpleNamespace(success=False))
    res = t.retrain()
    assert res is not None and not res.success and t.last is res
    assert t.weights == pytest.approx(np.full(N_ENTRIES, 2.0))  # no se pisaron con basura

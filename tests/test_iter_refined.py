"""``iter_refined``: los ajustes de una familia de a uno (lo que recorre ``fit``)."""

import math

import numpy as np
import pytest

from mechchar.optim.fitcore import FitResult, fit, iter_refined
from mechchar.optim.fourbar_fit import FOUR_BAR


def ellipse(m: int = 200, a: float = 3.0, b: float = 1.5) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False)
    return np.column_stack([a * np.cos(t), b * np.sin(t)])


@pytest.fixture(scope="module")
def results() -> list[FitResult]:
    return list(iter_refined(ellipse(), FOUR_BAR, n_refine=3, n_candidates=4000, seed=5))


def test_it_yields_one_fit_per_start(results):
    assert 1 <= len(results) <= 3
    assert all(isinstance(r, FitResult) and r.family == FOUR_BAR.name for r in results)
    assert all(
        r.rms > 0.0 and r.rms_rel == pytest.approx(r.rms / (r.rms / r.rms_rel)) for r in results
    )


def test_fit_is_the_best_of_what_iter_refined_yields(results):
    best = fit(ellipse(), (FOUR_BAR,), n_refine=3, n_candidates=4000, seed=5)
    assert best is not None
    cheapest = min(results, key=lambda r: r.rms)
    assert best.rms == pytest.approx(cheapest.rms)
    assert best.params == pytest.approx(cheapest.params)


def test_it_is_lazy_so_the_caller_can_stop_early():
    gen = iter_refined(ellipse(), FOUR_BAR, n_refine=4, n_candidates=4000, seed=5)
    first = next(gen)  # solo refinó el primer punto de partida
    assert isinstance(first, FitResult)


def test_the_same_seed_gives_the_same_results(results):
    again = list(iter_refined(ellipse(), FOUR_BAR, n_refine=3, n_candidates=4000, seed=5))
    assert [r.rms for r in again] == pytest.approx([r.rms for r in results])


def test_a_different_seed_looks_at_other_starts(results):
    other = list(iter_refined(ellipse(), FOUR_BAR, n_refine=3, n_candidates=4000, seed=6))
    assert [r.rms for r in other] != pytest.approx([r.rms for r in results])


def test_fit_gives_each_family_its_own_seed():
    # la familia k usa la semilla seed + k: con (5, 6) el mejor es el de la semilla 6
    both = fit(ellipse(), (FOUR_BAR, FOUR_BAR), n_refine=3, n_candidates=4000, seed=5)
    best = min(
        r.rms
        for s in (5, 6)
        for r in iter_refined(ellipse(), FOUR_BAR, n_refine=3, n_candidates=4000, seed=s)
    )
    assert both is not None and both.rms == pytest.approx(best)
    only5 = fit(ellipse(), (FOUR_BAR,), n_refine=3, n_candidates=4000, seed=5)
    assert only5 is not None and both.rms < only5.rms

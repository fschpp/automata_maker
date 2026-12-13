"""Engranajes no circulares para el tiempo del movimiento (paper §4.3)."""

import math

import numpy as np
import pytest
from shapely.geometry import Polygon

from mechchar.core.noncircular import (
    MAX_RATIO,
    mesh_overlap,
    pair_from_ratio,
    timing_from_speed_profile,
)

THETA = 2.0 * math.pi * np.arange(360) / 360


def wavy(amp: float) -> np.ndarray:
    return 1.0 + amp * np.cos(THETA)


def test_a_constant_ratio_gives_two_equal_round_gears():
    pair = pair_from_ratio(np.ones(64), a=40.0, module=1.5)
    assert pair.ratio_range == (pytest.approx(1.0), pytest.approx(1.0))
    assert pair.r1 == pytest.approx(20.0) and pair.r2 == pytest.approx(20.0)
    assert pair.n_teeth == round(2 * math.pi * 20.0 / (math.pi * 1.5))
    assert pair.perimeter == pytest.approx(2 * math.pi * 20.0, rel=1e-3)


@pytest.mark.parametrize("amp", [0.15, 0.3, 0.5])
def test_the_pitch_curves_roll_without_slipping_and_keep_the_center_distance(amp):
    pair = pair_from_ratio(wavy(amp), a=40.0, module=1.5)
    assert np.allclose(pair.r1 + pair.r2, 40.0)  # r1 + r2 = a
    d_theta = pair.theta[1] - pair.theta[0]
    # r1 dθ = r2 dφ: la rodadura pura
    dphi = np.diff(np.append(pair.phi, 2 * math.pi))
    assert np.allclose(pair.r1 * d_theta, pair.r2 * dphi, rtol=2e-3)
    assert pair.phi[0] == 0.0 and pair.phi[-1] < 2 * math.pi and np.all(dphi > 0)  # cierra y avanza
    assert pair.phi_at(2 * math.pi) == pytest.approx(
        2 * math.pi
    )  # una vuelta del motor = una de la manivela
    assert pair.phi_at(2 * math.pi + 1.0) == pytest.approx(pair.phi_at(1.0) + 2 * math.pi)


@pytest.mark.parametrize("amp", [0.0, 0.3, 0.5])
def test_the_teeth_mesh_all_the_way_round_without_overlapping(amp):
    pair = pair_from_ratio(wavy(amp), a=40.0, module=1.5, backlash=0.2)
    assert mesh_overlap(pair, samples=48) < 0.01  # fracción del área de un diente
    # y no están sueltos: la luz entre los dientes es el juego (0,2) más un poco, nunca un hueco
    dist = []
    for th in np.linspace(0.0, 2 * math.pi, 36, endpoint=False):
        o1, o2 = pair.outlines(float(th))
        dist.append(Polygon(o1).buffer(0).distance(Polygon(o2).buffer(0)))
    assert max(dist) < 0.2 + 0.1 * pair.module


def test_both_gears_have_the_same_perimeter_and_number_of_teeth():
    pair = pair_from_ratio(wavy(0.4), a=50.0, module=2.0)
    assert len(pair.outline1) == len(pair.outline2) == 7 * pair.n_teeth
    assert Polygon(pair.outline1).is_valid and Polygon(pair.outline2).is_valid
    assert Polygon(pair.outline1).area > 0.0 and Polygon(pair.outline2).area > 0.0


@pytest.mark.parametrize(
    "kw",
    [
        {
            "ratio": np.full(32, 3.0) * (1 + 0.9 * np.cos(np.linspace(0, 6.28, 32)))
        },  # fuera de rango
        {"ratio": np.ones(8)},  # muy pocas muestras
        {"ratio": np.zeros(32)},
        {"ratio": np.ones(32), "a": 5.0},  # no caben 10 dientes
        {"ratio": np.ones(32), "a": -1.0},
        {"ratio": np.ones(32), "module": 0.0},
        {"ratio": np.ones(32), "backlash": -0.1},
        {"ratio": np.ones(32), "backlash": 5.0},
    ],
)
def test_bad_inputs_are_rejected(kw):
    args = {"ratio": np.ones(32), "a": 40.0, "module": 1.5} | kw
    with pytest.raises(ValueError):
        pair_from_ratio(**args)


def test_the_ratio_limit_is_documented_by_max_ratio():
    assert MAX_RATIO == 2.5
    pair_from_ratio(wavy(0.6), a=40.0, module=1.5)  # 0.4 … 1.6, dentro
    with pytest.raises(ValueError, match="cociente"):
        pair_from_ratio(wavy(0.8), a=40.0, module=1.5)  # 0.2 … 1.8 → 1/MAX_RATIO = 0.4


# --- de la curva y la velocidad al cociente -----------------------------------------------------


def circle(m: int = 360) -> np.ndarray:
    t = 2 * math.pi * np.arange(m) / m
    return np.column_stack([np.cos(t), np.sin(t)])


def test_a_uniform_speed_needs_no_timing():
    ratio = timing_from_speed_profile(circle())
    assert ratio == pytest.approx(np.ones(360), abs=1e-6)


def test_a_faster_first_half_speeds_up_the_crank_in_that_stretch():
    speed = np.r_[
        np.full(128, 2.0), np.ones(128)
    ]  # el doble de rápido en la primera mitad del arco
    ratio = timing_from_speed_profile(circle(), speed, smooth=0.0)
    n = len(ratio)
    # el primer medio arco ocupa 1/3 del giro del motor: φ' = π / (2π/3) = 1.5 antes, 0.75 después
    assert ratio[n // 6] == pytest.approx(1.5, abs=0.02)
    assert ratio[n // 2] == pytest.approx(0.75, abs=0.02)
    assert ratio.mean() == pytest.approx(1.0)
    # y alcanza para diseñar el par
    pair = pair_from_ratio(ratio, a=40.0, module=1.5, backlash=0.2)
    assert pair.ratio_range[1] > 1.3 and mesh_overlap(pair, samples=36) < 0.02


def test_smoothing_only_rounds_the_steps():
    speed = np.r_[np.full(128, 2.0), np.ones(128)]
    sharp = timing_from_speed_profile(circle(), speed, smooth=0.0)
    soft = timing_from_speed_profile(circle(), speed, smooth=0.08)
    assert soft.mean() == pytest.approx(1.0) and soft.max() < sharp.max()
    assert np.abs(np.diff(soft)).max() < np.abs(np.diff(sharp)).max()


@pytest.mark.parametrize(
    "bad",
    [
        {"curve": circle()[::-1][:7]},  # muy pocos puntos
        {"curve": np.vstack([circle(), circle()[:1]])},  # un punto repetido: se detiene
        {"curve": circle(), "speed": np.array([1.0, -1.0, 1.0, 1.0])},
        {"curve": circle(), "speed": np.array([1.0, 1.0])},
        {"curve": np.ones((10, 3))},
    ],
)
def test_bad_curves_and_profiles_are_rejected(bad):
    with pytest.raises(ValueError):
        timing_from_speed_profile(**bad)


# --- con un mecanismo de verdad -----------------------------------------------------------------


def test_timing_for_a_real_mechanism_makes_the_marker_follow_the_wanted_speed():
    pytest.importorskip("ortools")
    import tests.test_export_axles as ta
    from mechchar.core.noncircular import marker_curve, timing_for_mechanism
    from tests.test_export_axles import biped_rig as _unused  # noqa: F401

    rig = ta.biped_rig.__wrapped__(ta.leg_mechanism.__wrapped__())
    curve = marker_curve(rig, 0, 180)
    assert curve.shape == (180, 2)
    # parejo: lo que el mecanismo hace solo, y la curva ya es la del mecanismo
    natural = timing_for_mechanism(rig, 0, None, n=180, smooth=0.0)
    seg = np.hypot(*np.diff(np.vstack([curve, curve[:1]]), axis=0).T)
    # si la manivela va pareja el marcador va más rápido donde el tramo es más largo
    assert natural.mean() == pytest.approx(1.0) and natural.std() > 0.05
    assert np.argmax(natural) == pytest.approx(np.argmin(seg), abs=8)
    # con la velocidad que ya tiene el mecanismo (por arco) no hace falta un engranaje no circular
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    where = (np.arange(256) + 0.5) / 256 * arc[-1]
    own = seg[np.minimum(np.searchsorted(arc, where, side="right") - 1, len(seg) - 1)]
    flat = timing_for_mechanism(rig, 0, own, n=180, smooth=0.0)
    dev = np.abs(flat - 1.0)
    assert dev.mean() < 0.1 and np.percentile(dev, 95) < 0.3  # salvo donde casi se detiene


def test_a_real_mechanism_may_need_more_than_a_gear_pair_can_give():
    """El marcador del bípedo cambia de velocidad hasta ~60 veces a lo largo de su curva: igualar
    una velocidad pareja pide un cociente de 0,48 a 3,3, más de lo que ``MAX_RATIO`` deja."""
    pytest.importorskip("ortools")
    import tests.test_export_axles as ta
    from mechchar.core.noncircular import timing_for_mechanism

    rig = ta.biped_rig.__wrapped__(ta.leg_mechanism.__wrapped__())
    ratio = timing_for_mechanism(rig, 0, None, n=180)
    assert ratio.max() > MAX_RATIO
    with pytest.raises(ValueError, match="cociente"):
        pair_from_ratio(ratio, a=40.0, module=1.5)
    # un perfil que pide menos (la mitad de la corrección) sí se puede hacer
    gentle = 1.0 + 0.5 * (ratio - 1.0)
    assert pair_from_ratio(gentle, a=40.0, module=1.5, backlash=0.2).n_teeth >= 10

"""Perfil de velocidad de la curva objetivo (M4)."""

import math

import numpy as np
import pytest

from mechchar.core.noncircular import MAX_RATIO, timing_from_speed_profile
from mechchar.core.speedprofile import (
    SpeedProfile,
    from_control_points,
    gaussian_bump,
    observed_speed,
    retime_curve,
    stance_swing,
    timing_range,
    uniform,
)


def ellipse(m: int = 360, a: float = 3.0, b: float = 2.0) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False)
    return np.column_stack([a * np.cos(t), b * np.sin(t)])


def circle(m: int = 360, r: float = 1.0) -> np.ndarray:
    return ellipse(m, r, r)


def steps(pts: np.ndarray) -> np.ndarray:
    return np.hypot(*np.diff(np.vstack([pts, pts[:1]]), axis=0).T)


# ---- la clase -------------------------------------------------------------------------------


def test_values_are_normalized_to_mean_one():
    p = SpeedProfile((1.0, 2.0, 3.0, 6.0))
    assert np.mean(p.values) == pytest.approx(1.0)
    assert p.values[3] / p.values[0] == pytest.approx(6.0)  # las razones no cambian


@pytest.mark.parametrize(
    "bad",
    [(1.0, 1.0, 1.0), (1.0, 2.0, 0.0, 1.0), (1.0, -1.0, 1.0, 1.0), (1.0, math.nan, 1.0, 1.0)],
)
def test_invalid_values_raise(bad):
    with pytest.raises(ValueError):
        SpeedProfile(bad)


def test_ratio_is_max_over_min():
    assert SpeedProfile((1.0, 4.0, 2.0, 2.0)).ratio == pytest.approx(4.0)
    assert uniform().ratio == pytest.approx(1.0)


def test_at_interpolates_linearly_and_wraps():
    p = SpeedProfile((1.0, 3.0, 1.0, 3.0))  # media 2 → (0,5; 1,5; 0,5; 1,5)
    assert p.at(0.0) == pytest.approx(0.5)
    assert p.at(0.125) == pytest.approx(1.0)  # a medio camino entre 0,5 y 1,5
    assert p.at(1.0) == pytest.approx(p.at(0.0))
    assert p.at(-0.75) == pytest.approx(p.at(0.25))
    # tramo entre el último nodo y el primero: periódico
    assert p.at(0.875) == pytest.approx(1.0)


def test_time_of_endpoints_monotonic_and_inverse():
    p = stance_swing()
    s = np.linspace(0.0, 1.0, 201)
    t = p.time_of(s)
    assert t[0] == pytest.approx(0.0) and t[-1] == pytest.approx(1.0)
    assert np.all(np.diff(t) > 0.0)
    assert p.arc_at_time(t) == pytest.approx(s, abs=1e-9)


def test_uniform_time_equals_arc():
    s = np.linspace(0.0, 1.0, 50)
    assert uniform().time_of(s) == pytest.approx(s, abs=1e-12)


def test_the_profile_is_hashable_and_immutable():
    p = uniform(8)
    assert hash(p) == hash(uniform(8))
    with pytest.raises(AttributeError):
        p.values = (1.0,) * 8  # type: ignore[misc]


# ---- constructores --------------------------------------------------------------------------


def test_stance_swing_time_share_matches_the_formula():
    # apoyo 0,6 del arco a velocidad 1 y balanceo 0,4 del arco al doble: 0,6 / (0,6 + 0,4 / 2)
    p = stance_swing(duty=0.6, ratio=2.0, softness=0.0, n=1000)
    expect = 0.6 / (0.6 + 0.4 / 2.0)
    assert float(p.time_of(0.6)) == pytest.approx(expect, abs=2e-3)
    assert p.ratio == pytest.approx(2.0)


def test_stance_swing_softness_removes_the_step():
    hard = stance_swing(softness=0.0)
    soft = stance_swing(softness=0.1)
    assert np.abs(np.diff(soft.array())).max() < 0.25 * np.abs(np.diff(hard.array())).max()
    assert soft.ratio <= hard.ratio + 1e-9  # el suavizado no pasa de los extremos


def test_stance_swing_ratio_one_is_uniform():
    assert stance_swing(ratio=1.0).ratio == pytest.approx(1.0)


@pytest.mark.parametrize(
    "kw", [{"duty": 0.0}, {"duty": 1.0}, {"ratio": 0.5}, {"softness": 0.5}, {"softness": -0.1}]
)
def test_stance_swing_validates(kw):
    with pytest.raises(ValueError):
        stance_swing(**kw)


def test_gaussian_bump_peak_position_gain_and_periodicity():
    p = gaussian_bump(center=0.97, width=0.05, gain=3.0, n=400)
    v = p.array()
    assert np.argmax(v) / len(v) == pytest.approx(0.97, abs=0.01)
    assert p.ratio == pytest.approx(3.0, rel=0.01)
    # la campana cruza el 0 y el 1: a igual distancia del centro, a un lado y al otro, es igual
    assert p.at(0.01) == pytest.approx(p.at(0.93), rel=1e-3)
    assert p.at(0.01) > 1.5 * p.at(0.5)
    slow = gaussian_bump(center=0.5, gain=0.25)
    assert slow.at(0.5) < slow.at(0.0)


@pytest.mark.parametrize("kw", [{"width": 0.0}, {"gain": 0.0}, {"gain": -1.0}])
def test_gaussian_bump_validates(kw):
    with pytest.raises(ValueError):
        gaussian_bump(0.5, **kw)


def test_control_points_pass_through_the_nodes_and_stay_periodic():
    ctrl = np.array([1.0, 2.0, 4.0, 2.0, 1.0])
    p = from_control_points(ctrl, n=500)  # 500 es múltiplo de 5: los nodos caen en muestras
    v = p.array()
    got = v[::100] / v[0]
    assert got == pytest.approx(ctrl / ctrl[0], rel=1e-9)
    assert p.at(0.0) == pytest.approx(p.at(1.0))


def test_control_points_never_go_non_positive_with_a_hard_dip():
    p = from_control_points(np.array([10.0, 0.01, 10.0, 10.0]))
    assert p.array().min() > 0.0


@pytest.mark.parametrize("bad", [[1.0, 2.0], [1.0, 0.0, 1.0], [1.0, -2.0, 1.0], [[1.0, 2.0, 3.0]]])
def test_control_points_validate(bad):
    with pytest.raises(ValueError):
        from_control_points(np.array(bad))


@pytest.mark.parametrize(
    "fn", [uniform, lambda n: stance_swing(n=n), lambda n: gaussian_bump(0.5, n=n)]
)
def test_too_few_samples_raise(fn):
    with pytest.raises(ValueError):
        fn(3)


# ---- medir y reanimar -----------------------------------------------------------------------


def test_observed_speed_of_an_evenly_sampled_circle_is_uniform():
    assert observed_speed(circle()).ratio == pytest.approx(1.0, abs=1e-9)


def test_observed_speed_recovers_a_known_non_uniform_sampling():
    # ángulo = φ + 0,5·sin φ: el marcador va a 1 + 0,5·cos φ del promedio en el ángulo φ
    m = 720
    phi = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False)
    ang = phi + 0.5 * np.sin(phi)
    curve = np.column_stack([np.cos(ang), np.sin(ang)])
    prof = observed_speed(curve, n=360)
    # el arco es el ángulo / 2π; en el ángulo ang la velocidad es 1 + 0,5·cos φ por unidad de
    # tiempo, y el perfil se normaliza a promedio 1 sobre el arco: el promedio de esa velocidad
    # sobre el arco es 1 + 0,5²/2 = 1,125
    s = np.linspace(0.05, 0.95, 40)
    ang_s = 2.0 * math.pi * s
    phi_s = np.array([np.interp(a, ang, phi) for a in ang_s])
    expect = (1.0 + 0.5 * np.cos(phi_s)) / 1.125
    assert prof.at(s) == pytest.approx(expect, rel=0.02)


def test_observed_speed_rejects_a_stopped_or_bad_curve():
    c = circle(40)
    c[10] = c[9]
    with pytest.raises(ValueError, match="se detiene"):
        observed_speed(c)
    with pytest.raises(ValueError):
        observed_speed(np.zeros((5, 2)))
    with pytest.raises(ValueError):
        observed_speed(np.full((10, 2), np.nan))


def test_retime_uniform_gives_equal_arc_per_step():
    out = retime_curve(ellipse(720), uniform(), n=180)
    d = steps(out)
    assert d.std() / d.mean() < 0.01


def test_retime_follows_the_profile_step_ratio():
    # apoyo 1, balanceo 3, sin suavizar: en los pasos de balanceo el marcador avanza 3 veces más
    p = stance_swing(duty=0.5, ratio=3.0, softness=0.0, n=512)
    out = retime_curve(circle(2048), p, n=400)
    d = steps(out)
    ang = np.unwrap(np.arctan2(out[:, 1], out[:, 0]))
    frac = ((ang - ang[0]) / (2.0 * math.pi)) % 1.0
    d, frac = d[:-1], frac[:-1]  # sin el paso que cierra la curva
    stance_steps = d[frac < 0.45]
    swing_steps = d[frac > 0.55][:-2]
    assert swing_steps.mean() / stance_steps.mean() == pytest.approx(3.0, rel=0.03)


def test_retime_starts_at_the_first_point_and_returns_n_points():
    pts = ellipse()
    out = retime_curve(pts, stance_swing(), n=90)
    assert out.shape == (90, 2)
    assert out[0] == pytest.approx(pts[0])


def test_retime_validates():
    with pytest.raises(ValueError):
        retime_curve(circle(), uniform(), n=0)
    c = circle(40)
    c[5] = c[4]
    with pytest.raises(ValueError):
        retime_curve(c, uniform())


# ---- con el tiempo no circular --------------------------------------------------------------


def test_the_mechanisms_own_speed_asks_for_no_correction():
    # una curva recorrida con velocidad desigual: pedirle su propia velocidad da φ' ≡ 1
    m = 360
    phi = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False)
    ang = phi + 0.3 * np.sin(phi)
    curve = np.column_stack([2.0 * np.cos(ang), np.sin(ang)])
    lo, hi = timing_range(curve, observed_speed(curve, n=360), smooth=0.0)
    assert lo == pytest.approx(1.0, abs=0.03) and hi == pytest.approx(1.0, abs=0.03)


def test_stance_swing_on_a_uniform_mechanism_asks_the_crank_to_speed_up_in_the_swing():
    # el mecanismo recorre el círculo parejo; para ir 2 veces más rápido en el balanceo la
    # manivela tiene que ir ≈ 2 veces más rápido ahí
    p = stance_swing(duty=0.5, ratio=2.0, softness=0.0, n=512)
    phi = timing_from_speed_profile(circle(), p.array(), n=360, smooth=0.0)
    theta = np.arange(360) / 360.0
    # el apoyo (mitad del arco a velocidad 1) tarda 0,5 y el balanceo (mitad a 2) 0,25: el apoyo
    # ocupa 2/3 del tiempo
    stance = phi[(theta > 0.05) & (theta < 0.6)].mean()
    swing = phi[(theta > 0.72) & (theta < 0.95)].mean()
    assert swing / stance == pytest.approx(2.0, rel=0.1)


def test_timing_range_flags_a_profile_the_gear_pair_cannot_follow():
    curve = circle()
    lo, hi = timing_range(curve, stance_swing(ratio=1.5, softness=0.1))
    assert 1.0 / MAX_RATIO < lo < 1.0 < hi < MAX_RATIO
    lo, hi = timing_range(curve, stance_swing(ratio=6.0, softness=0.02))
    assert hi > MAX_RATIO or lo < 1.0 / MAX_RATIO


def test_a_profile_array_is_accepted_by_timing_from_speed_profile():
    phi = timing_from_speed_profile(ellipse(), gaussian_bump(0.3).array(), n=120)
    assert len(phi) == 120 and phi.mean() == pytest.approx(1.0)


def test_observed_speed_puts_each_step_at_its_own_arc_position():
    # 9 pasos cortos y uno largo que cierra la curva: la velocidad máxima está en el centro del
    # paso largo (fracción de arco medida con las cuerdas) y la muestra k vale en s = k/n
    gaps = np.array([1.0] * 9 + [9.0]) * (2.0 * math.pi / 18.0)
    ang = np.concatenate([[0.0], np.cumsum(gaps)[:-1]])
    curve = np.column_stack([np.cos(ang), np.sin(ang)])
    seg = steps(curve)
    s_long = (seg[:-1].sum() + 0.5 * seg[-1]) / seg.sum()  # ≈ 0,805
    n = 16
    p = observed_speed(curve, n=n)
    assert int(np.argmax(p.array())) == round(s_long * n)  # la muestra 13 (s = 0,8125)
    assert p.ratio > 3.0  # el paso largo es mucho más veloz que los cortos


def test_stance_swing_changes_speed_at_the_duty_fraction_not_half_a_cell_later():
    # la muestra k vale en s = k/8: con duty = 7/16 la 3 (s = 0,375) es apoyo y la 4 balanceo
    p = stance_swing(duty=0.4375, ratio=2.0, softness=0.0, n=8)
    v = p.array()
    assert v[3] == pytest.approx(v.min()) and v[4] == pytest.approx(v.max())


def test_control_points_are_clipped_when_the_spline_would_go_negative():
    ctrl = np.array([0.01, 0.01, 0.01, 10.0, 0.01, 0.01, 0.01])
    p = from_control_points(ctrl, n=700)
    assert p.array().min() > 0.0
    assert p.ratio <= 1.0 / 0.02 + 1e-6  # el recorte deja el mínimo en 2 % del máximo

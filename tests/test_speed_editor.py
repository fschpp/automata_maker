"""Editor del perfil de velocidad (M4/M7), sin GTK."""

import math

import numpy as np
import pytest

from mechchar.core.noncircular import MAX_RATIO
from mechchar.ui import speed_editor as se
from mechchar.ui.speed_editor import CUSTOM, NODES, SAMPLES, V_MAX, V_MIN, SpeedEditor

W, H = 320.0, 160.0


def circle(m: int = 360) -> np.ndarray:
    t = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False)
    return np.column_stack([np.cos(t), np.sin(t)])


class Rec:
    """Un ``cairo.Context`` de mentira que anota cada llamada."""

    def __init__(self):
        self.calls: list[tuple] = []

    def __getattr__(self, name):
        def call(*a):
            self.calls.append((name, *a))

        return call

    def count(self, name):
        return sum(1 for c in self.calls if c[0] == name)


# ---- datos ---------------------------------------------------------------------------------


def test_it_starts_flat_and_gives_no_values():
    ed = SpeedEditor()
    assert ed.is_flat and ed.values() is None
    assert ed.preset_index() == 0
    assert ed.profile().ratio == pytest.approx(1.0)


def test_values_are_a_normalized_profile_of_the_saved_size():
    ed = SpeedEditor()
    ed.apply_preset(1)
    v = ed.values()
    assert v is not None and len(v) == SAMPLES
    assert np.mean(v) == pytest.approx(1.0)
    assert max(v) / min(v) == pytest.approx(2.0, rel=0.15)


def test_set_values_round_trips_through_the_samples():
    a = SpeedEditor()
    a.nodes = np.array([1.0, 1.4, 2.0, 1.6, 1.0, 0.7, 0.5, 0.8])
    saved = a.values()
    b = SpeedEditor()
    b.set_values(saved)
    assert b.values() == pytest.approx(saved, rel=0.02)
    # solo cuentan las razones entre nodos
    assert b.nodes / b.nodes[2] == pytest.approx(a.nodes / a.nodes[2], rel=0.03)


def test_set_values_none_and_out_of_range_values():
    ed = SpeedEditor()
    ed.apply_preset(1)
    ed.set_values(None)
    assert ed.is_flat
    ed.set_values((0.001, 100.0, 1.0, 1.0))  # nodos dentro del rango del eje
    assert ed.nodes.min() >= V_MIN and ed.nodes.max() <= V_MAX
    with pytest.raises(ValueError):
        ed.set_values((1.0, -1.0, 1.0, 1.0))


def test_presets_and_the_custom_entry():
    ed = SpeedEditor()
    ed.apply_preset(1)
    assert ed.preset_index() == 1 and not ed.is_flat
    # el apoyo (nodos 0 a 4) es más lento que el balanceo (5 a 7)
    assert ed.nodes[:5].max() < ed.nodes[5:].min() + 1e-9
    before = ed.nodes.copy()
    ed.apply_preset(CUSTOM)  # «Personalizado» no cambia nada
    assert ed.nodes == pytest.approx(before)
    ed.nodes = ed.nodes.copy()
    ed.nodes[3] *= 1.5
    assert ed.preset_index() == CUSTOM
    ed.apply_preset(0)
    assert ed.is_flat and ed.preset_index() == 0


def test_preset_ignores_a_scale_change_of_all_the_nodes():
    ed = SpeedEditor()
    ed.apply_preset(1)
    ed.nodes = ed.nodes * 1.7
    assert ed.preset_index() == 1


def test_a_bad_index_applies_nothing():
    ed = SpeedEditor()
    ed.apply_preset(-1)
    ed.apply_preset(99)
    assert ed.is_flat


def test_on_change_is_called_by_presets_values_and_drags():
    ed = SpeedEditor()
    seen = []
    ed.on_change = lambda: seen.append(1)
    ed.apply_preset(1)
    ed.set_values(None)
    ed.drag_begin(*ed.node_xy(2, W, H), W, H)
    ed.drag_update(ed.node_xy(2, W, H)[0], 20.0)
    assert len(seen) == 4
    ed.apply_preset(CUSTOM)  # sin cambio no avisa
    assert len(seen) == 4


# ---- geometría y arrastre -------------------------------------------------------------------


def test_the_value_axis_is_logarithmic_and_one_is_the_middle():
    ed = SpeedEditor()
    ed._size = (W, H)
    top, ph = se.MARGIN[2], H - se.MARGIN[2] - se.MARGIN[3]
    assert ed.v_to_y(1.0, H) == pytest.approx(top + ph / 2)
    assert ed.v_to_y(V_MAX, H) == pytest.approx(top)
    assert ed.v_to_y(V_MIN, H) == pytest.approx(top + ph)
    for v in (0.3, 0.8, 1.0, 1.9, 3.5):
        assert ed.y_to_v(ed.v_to_y(v, H), H) == pytest.approx(v)
    # fuera del trazado se recorta
    assert ed.y_to_v(-50.0, H) == pytest.approx(V_MAX)
    assert ed.y_to_v(5000.0, H) == pytest.approx(V_MIN)


def test_nodes_are_spread_evenly_along_the_arc():
    ed = SpeedEditor()
    xs = [ed.node_xy(k, W, H)[0] for k in range(NODES)]
    assert np.diff(xs) == pytest.approx(np.full(NODES - 1, xs[1] - xs[0]))
    left, right = se.MARGIN[0], se.MARGIN[1]
    assert xs[0] == pytest.approx(left)
    assert xs[-1] < W - right  # el nodo de s = 1 es el primero: no se dibuja dos veces


def test_dragging_a_node_moves_only_that_node_and_follows_the_pointer():
    ed = SpeedEditor()
    x, y = ed.node_xy(3, W, H)
    assert ed.drag_begin(x + 3.0, y, W, H)
    ed.drag_update(x + 40.0, ed.v_to_y(2.0, H))  # solo cuenta la altura
    assert ed.nodes[3] == pytest.approx(2.0)
    assert np.delete(ed.nodes, 3) == pytest.approx(np.ones(NODES - 1))
    ed.drag_end()
    ed.drag_update(x, ed.v_to_y(0.5, H))  # soltado: ya no sigue
    assert ed.nodes[3] == pytest.approx(2.0)


def test_a_click_takes_the_nearest_column_and_jumps_to_that_height():
    ed = SpeedEditor()
    x5, _ = ed.node_xy(5, W, H)
    ed.drag_begin(x5 - 4.0, ed.v_to_y(0.5, H), W, H)
    assert ed.nodes[5] == pytest.approx(0.5)


def test_a_click_far_from_every_column_grabs_nothing():
    ed = SpeedEditor()
    x0, _ = ed.node_xy(0, W, H)
    assert not ed.drag_begin(x0 - se.GRAB_PX - 5.0, 30.0, W, H)
    ed.drag_update(x0, 30.0)
    assert ed.is_flat


def test_the_dragged_value_is_clamped_to_the_axis():
    ed = SpeedEditor()
    x, _ = ed.node_xy(1, W, H)
    ed.drag_begin(x, 0.0, W, H)
    assert ed.nodes[1] == pytest.approx(V_MAX)
    ed.drag_update(x, 10_000.0)
    assert ed.nodes[1] == pytest.approx(V_MIN)


def test_a_disabled_editor_does_not_grab():
    ed = SpeedEditor()
    ed.enabled = False
    x, y = ed.node_xy(2, W, H)
    assert not ed.drag_begin(x, y - 30.0, W, H)
    assert ed.is_flat


def test_dragging_changes_the_values_that_are_saved():
    ed = SpeedEditor()
    x, _ = ed.node_xy(6, W, H)
    ed.drag_begin(x, ed.v_to_y(2.5, H), W, H)
    v = np.array(ed.values())
    assert np.argmax(v) / len(v) == pytest.approx(6 / NODES, abs=0.03)


# ---- el par no circular ---------------------------------------------------------------------


def test_without_a_curve_there_is_no_range_and_the_summary_says_so():
    ed = SpeedEditor()
    assert ed.ratio_range() is None and ed.fits_the_pair() is None
    assert "Elegí un mecanismo" in ed.summary()


def test_a_flat_profile_on_an_even_curve_asks_for_no_correction():
    ed = SpeedEditor()
    ed.set_curve(circle())
    lo, hi = ed.ratio_range()
    assert lo == pytest.approx(1.0, abs=1e-6) and hi == pytest.approx(1.0, abs=1e-6)
    assert ed.fits_the_pair() is True
    assert "1,00 a 1,00" in ed.summary()


def test_a_stance_swing_profile_asks_the_crank_to_vary_and_strength_scales_it():
    ed = SpeedEditor()
    ed.set_curve(circle())
    ed.apply_preset(1)
    lo, hi = ed.ratio_range()
    assert lo < 1.0 < hi
    ed.strength = 0.5
    lo2, hi2 = ed.ratio_range()
    assert lo2 == pytest.approx(1.0 + 0.5 * (lo - 1.0)) and hi2 == pytest.approx(
        1.0 + 0.5 * (hi - 1.0)
    )


def test_a_profile_the_pair_cannot_follow_is_reported():
    ed = SpeedEditor()
    ed.set_curve(circle())
    ed.nodes = np.array([1.0, 1.0, 1.0, 1.0, 4.0, 4.0, 4.0, 4.0])
    lo, hi = ed.ratio_range()
    assert hi > MAX_RATIO or lo < 1.0 / MAX_RATIO
    assert ed.fits_the_pair() is False and "Se pasa" in ed.summary()
    ed.strength = 0.1  # con poca corrección sí entra
    assert ed.fits_the_pair() is True and "Se pasa" not in ed.summary()


def test_a_curve_that_stops_gives_no_range_and_a_clear_message():
    ed = SpeedEditor()
    c = circle(40)
    c[10] = c[9]
    ed.set_curve(c)
    ed.apply_preset(1)
    assert ed.ratio_range() is None
    assert "retrocede" in ed.summary()


# ---- dibujo ---------------------------------------------------------------------------------


def test_the_raw_curve_passes_through_the_nodes():
    ed = SpeedEditor()
    ed.nodes = np.array([1.0, 1.4, 2.0, 1.6, 1.0, 0.7, 0.5, 0.8])
    raw = ed._raw_curve(NODES * 10 + 1)
    assert raw[::10][:-1] == pytest.approx(ed.nodes)
    assert raw[-1] == pytest.approx(ed.nodes[0])  # cierra en el primero
    ed.nodes = np.ones(NODES)
    assert ed._raw_curve(20) == pytest.approx(np.ones(20))


def test_drawing_puts_one_circle_per_node_and_the_gridlines():
    ed = SpeedEditor()
    ed.apply_preset(1)
    cr = Rec()
    ed.draw(cr, W, H)
    assert cr.count("arc") == NODES
    assert cr.count("show_text") == len(se.GRID)
    assert cr.count("paint") == 1
    xs = [c[1] for c in cr.calls if c[0] == "arc"]
    assert xs == pytest.approx([ed.node_xy(k, W, H)[0] for k in range(NODES)])


def test_the_profile_is_drawn_red_when_the_pair_cannot_follow_it_and_blue_otherwise():
    ed = SpeedEditor()
    ed.set_curve(circle())
    ed.nodes = np.array([1.0, 1.0, 1.0, 1.0, 4.0, 4.0, 4.0, 4.0])
    red = Rec()
    ed.draw(red, W, H)
    assert ("set_source_rgb", 0.80, 0.20, 0.15) in red.calls
    ed.strength = 0.1
    blue = Rec()
    ed.draw(blue, W, H)
    assert ("set_source_rgb", 0.80, 0.20, 0.15) not in blue.calls
    assert ("set_source_rgb", 0.15, 0.40, 0.75) in blue.calls


def test_drawing_a_flat_profile_is_a_straight_line_at_one():
    ed = SpeedEditor()
    cr = Rec()
    ed.draw(cr, W, H)
    ys = {
        round(c[2], 6) for c in cr.calls if c[0] in ("move_to", "line_to") and c[1] >= se.MARGIN[0]
    }
    assert round(ed.v_to_y(1.0, H) + 0.5, 6) in ys or round(ed.v_to_y(1.0, H), 6) in ys


def test_a_profile_too_slow_for_the_pair_is_reported_even_if_it_never_runs_too_fast():
    ed = SpeedEditor()
    ed.set_curve(circle())
    ed.nodes = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.25, 1.0, 1.0])  # un solo tramo lento
    lo, hi = ed.ratio_range()
    assert lo < 1.0 / MAX_RATIO and hi <= MAX_RATIO
    assert ed.fits_the_pair() is False


def test_a_missed_click_releases_the_node_that_was_grabbed_before():
    ed = SpeedEditor()
    x, y = ed.node_xy(3, W, H)
    assert ed.drag_begin(x, y, W, H)  # agarra el 3 y no lo suelta
    x0, _ = ed.node_xy(0, W, H)
    assert not ed.drag_begin(x0 - se.GRAB_PX - 5.0, y, W, H)  # el clic nuevo no agarra nada
    before = ed.nodes.copy()
    ed.drag_update(x, 20.0)
    assert ed.nodes == pytest.approx(before)


# ---- vista previa del marcador ----------------------------------------------------------------


def uneven_curve(m: int = 720, k: float = 0.5) -> np.ndarray:
    """Un círculo que la manivela recorre con velocidad desigual: ángulo = φ + k·sen φ."""
    phi = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False)
    ang = phi + k * np.sin(phi)
    return np.column_stack([np.cos(ang), np.sin(ang)])


def chords(pts: np.ndarray) -> np.ndarray:
    return np.hypot(*np.diff(np.vstack([pts, pts[:1]]), axis=0).T)


def turn_fraction(pts: np.ndarray) -> np.ndarray:
    """Fracción de vuelta (0 a 1) de puntos sobre el círculo unidad, desenrollada desde el 0."""
    a = np.unwrap(np.arctan2(pts[:, 1], pts[:, 0]))
    return (a - a[0]) / (2.0 * math.pi)


def test_without_a_curve_there_is_no_preview():
    ed = SpeedEditor()
    assert ed.natural_points() is None and ed.preview_points() is None


def test_natural_points_are_the_curve_at_even_crank_angles():
    ed = SpeedEditor()
    ed.set_curve(circle())
    nat = ed.natural_points(24)
    assert nat.shape == (24, 2) and nat[0] == pytest.approx(ed.curve[0])
    assert np.diff(turn_fraction(nat)) == pytest.approx(np.full(23, 1 / 24), abs=1e-6)
    assert nat[6] == pytest.approx(ed.curve[90])  # 360 puntos: un cuarto de vuelta


def test_preview_with_a_flat_profile_spaces_the_marker_evenly_along_the_curve():
    ed = SpeedEditor()
    ed.set_curve(uneven_curve())
    nat, pre = ed.natural_points(), ed.preview_points()
    # sin corrección la manivela pareja da pasos muy desiguales sobre esta curva…
    assert chords(nat).std() / chords(nat).mean() > 0.2
    # …y con la corrección completa el marcador va parejo (a menos del suavizado del par)
    assert chords(pre).std() / chords(pre).mean() < 0.05
    assert pre[0] == pytest.approx(ed.curve[0])


def test_preview_follows_the_profile_like_the_core_retiming_does():
    from mechchar.core.speedprofile import retime_curve

    ed = SpeedEditor()
    ed.set_curve(circle(720))
    ed.apply_preset(1)
    pre = ed.preview_points(24)
    ref = retime_curve(ed.curve, ed.profile(), n=24)  # lo mismo, por otro camino
    assert np.hypot(*(pre - ref).T).max() < 0.06  # el suavizado del par explica la diferencia


def test_strength_moves_the_marker_proportionally_between_natural_and_corrected():
    ed = SpeedEditor()
    ed.set_curve(circle(3600))
    ed.apply_preset(1)
    ed.strength = 1.0
    full = turn_fraction(ed.preview_points())
    ed.strength = 0.5
    half = turn_fraction(ed.preview_points())
    ed.strength = 0.0001
    near_zero = turn_fraction(ed.preview_points())
    nat = turn_fraction(ed.natural_points())
    assert near_zero == pytest.approx(nat, abs=2e-3)  # casi sin corrección: el natural
    assert half == pytest.approx((nat + full) / 2.0, abs=5e-3)  # y lineal entre los dos


def test_preview_is_none_for_a_curve_that_stops():
    ed = SpeedEditor()
    c = circle(40)
    c[10] = c[9]
    ed.set_curve(c)
    ed.apply_preset(1)
    assert ed.preview_points() is None and ed.natural_points() is not None


def test_preview_count_is_a_parameter():
    ed = SpeedEditor()
    ed.set_curve(circle())
    assert ed.preview_points(7).shape == (7, 2) and ed.natural_points(5).shape == (5, 2)


def test_drawing_the_preview_without_a_curve_only_paints_the_background():
    cr = Rec()
    SpeedEditor().draw_preview(cr, 300.0, 160.0)
    assert cr.count("paint") == 1 and cr.count("arc") == 0 and cr.count("stroke") == 0


def test_drawing_the_preview_puts_the_natural_and_the_corrected_dots():
    ed = SpeedEditor()
    ed.set_curve(circle())
    ed.apply_preset(1)
    cr = Rec()
    ed.draw_preview(cr, 300.0, 160.0)
    assert cr.count("arc") == 2 * se.PREVIEW_STEPS
    assert cr.count("fill") == se.PREVIEW_STEPS  # los grises van huecos (stroke)
    assert cr.calls.count(("set_source_rgb", 0.85, 0.15, 0.15)) == 1  # solo el primero es rojo


def test_the_preview_fits_the_area_keeping_the_aspect_ratio():
    ed = SpeedEditor()
    ed.set_curve(circle())
    cr = Rec()
    ed.draw_preview(cr, 400.0, 160.0)
    xs = [c[1] for c in cr.calls if c[0] == "arc"]
    ys = [c[2] for c in cr.calls if c[0] == "arc"]
    assert min(xs) > 0 and max(xs) < 400.0 and min(ys) > 0 and max(ys) < 160.0
    assert (max(xs) - min(xs)) == pytest.approx(max(ys) - min(ys), rel=0.1)  # un círculo, redondo


def test_a_stopped_curve_draws_only_the_natural_dots():
    ed = SpeedEditor()
    c = circle(40)
    c[10] = c[9]
    ed.set_curve(c)
    ed.apply_preset(1)
    cr = Rec()
    ed.draw_preview(cr, 300.0, 160.0)
    assert cr.count("arc") == se.PREVIEW_STEPS and cr.count("fill") == 0


def test_the_curve_is_read_between_points_and_wraps_around():
    ed = SpeedEditor()
    ed.set_curve(np.array([[0.0, 0.0], [8.0, 0.0], [8.0, 8.0], [0.0, 8.0]] * 2))  # 8 puntos
    mid = ed._at_crank_fraction(np.array([0.0625]))  # medio paso entre los puntos 0 y 1
    assert mid[0] == pytest.approx([4.0, 0.0])
    a = ed._at_crank_fraction(np.array([0.25, 1.25, -0.75]))  # la vuelta es periódica
    assert a[1] == pytest.approx(a[0]) and a[2] == pytest.approx(a[0])

"""Vista 3D de capas (M6/M8), sin GTK."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from mechchar.ui import layer_view as lv
from mechchar.ui.layer_view import LayerScene, LayerView, OrbitCamera, Prism

W, H = 400.0, 300.0


def square(x0=0.0, y0=0.0, s=1.0):
    return np.array([[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s]], dtype=float)


class Rec:
    def __init__(self):
        self.calls: list[tuple] = []

    def __getattr__(self, name):
        return lambda *a: self.calls.append((name, *a))

    def count(self, name):
        return sum(1 for c in self.calls if c[0] == name)


def fake_layers(specs, n_layers=None, notes=()):
    """``RigLayers`` de mentira: ``specs`` = [(nombre, capa, z0, z1, [contornos por paso])]."""
    bodies = tuple(SimpleNamespace(name=n, shapes=tuple(sh)) for n, _l, _a, _b, sh in specs)
    placed = tuple(SimpleNamespace(name=n, layer=layer, z0=a, z1=b) for n, layer, a, b, _s in specs)
    n_layers = n_layers if n_layers is not None else max(s[1] for s in specs) + 1
    by_layer = [[] for _ in range(n_layers)]
    for n, layer, *_ in specs:
        by_layer[layer].append(n)
    return SimpleNamespace(
        problem=SimpleNamespace(bodies=bodies),
        bodies=placed,
        plan=SimpleNamespace(n_layers=n_layers),
        by_layer=lambda: by_layer,
        notes=notes,
    )


def one_box(layer=0, z0=0.0, z1=1.0):
    return fake_layers([("a", layer, z0, z1, [square()])])


def two_layers():
    return fake_layers(
        [("low", 0, 0.0, 1.0, [square()]), ("high", 1, 1.0, 2.0, [square(0.25, 0.25, 0.5)])]
    )


# ---- escena -----------------------------------------------------------------------------------


def test_the_scene_takes_the_pieces_their_layers_and_the_box():
    layers = fake_layers(
        [
            ("fixed", 0, 0.0, 1.0, [square()]),
            ("moving", 1, 1.0, 2.0, [square(2, 0), square(3, 0), square(4, 0), square(5, 0)]),
        ],
        notes=("una nota",),
    )
    s = LayerScene(layers)
    assert [p.name for p in s.prisms] == ["fixed", "moving"] and s.n_layers == 2
    assert s.n_steps == 4  # el de más pasos manda
    assert s.lo == pytest.approx([0.0, 0.0, 0.0]) and s.hi == pytest.approx([6.0, 1.0, 2.0])
    assert s.height == pytest.approx(2.0) and s.notes == ("una nota",)


def test_the_scene_says_which_piece_goes_in_which_layer():
    s = LayerScene(two_layers())
    assert s.describe() == "Capa 1: low\nCapa 2: high"
    empty = fake_layers([("a", 1, 1.0, 2.0, [square()])], n_layers=2)
    assert "Capa 1: (vacía)" in LayerScene(empty).describe()


def test_a_scene_without_pieces_is_rejected():
    with pytest.raises(ValueError, match="no hay piezas"):
        LayerScene(fake_layers([], n_layers=1))


def test_outlines_are_counter_clockwise_and_fixed_pieces_repeat_at_every_step():
    cw = square()[::-1]
    p = Prism("p", 0, 0.0, 1.0, (cw,))
    out = p.outline(0)
    area = 0.5 * np.sum(out[:, 0] * np.roll(out[:, 1], -1) - np.roll(out[:, 0], -1) * out[:, 1])
    assert area == pytest.approx(1.0)
    assert p.outline(7) == pytest.approx(out)  # una sola forma: vale en todos los pasos
    moving = Prism("m", 0, 0.0, 1.0, (square(0), square(1), square(2)))
    assert moving.outline(1)[:, 0].min() == pytest.approx(1.0)
    assert moving.outline(4)[:, 0].min() == pytest.approx(1.0)  # da la vuelta al ciclo


# ---- cámara -----------------------------------------------------------------------------------


def test_the_camera_basis_is_orthonormal():
    cam = OrbitCamera()
    for az, el in ((-60, 35), (10, -20), (170, 80)):
        cam.azimuth, cam.elevation = math.radians(az), math.radians(el)
        r, u, d = cam.basis()
        assert np.linalg.norm(r) == pytest.approx(1.0)
        assert np.linalg.norm(u) == pytest.approx(1.0) and np.linalg.norm(d) == pytest.approx(1.0)
        assert r @ u == pytest.approx(0.0, abs=1e-12) and r @ d == pytest.approx(0.0, abs=1e-12)
        assert u @ d == pytest.approx(0.0, abs=1e-12)
        assert np.cross(r, u) == pytest.approx(d)  # sistema derecho


def test_the_top_view_looks_down_with_x_right_and_y_up():
    cam = OrbitCamera()
    cam.top_view()
    r, u, d = cam.basis()
    assert r == pytest.approx([1.0, 0.0, 0.0], abs=0.02)
    assert u == pytest.approx([0.0, 1.0, 0.0], abs=0.02)
    assert d == pytest.approx([0.0, 0.0, 1.0], abs=0.02)


def test_dragging_turns_the_scene_and_the_elevation_is_clamped():
    cam = OrbitCamera()
    az0, el0 = cam.azimuth, cam.elevation
    cam.drag(50.0, 0.0)
    assert cam.azimuth == pytest.approx(az0 - 0.5) and cam.elevation == pytest.approx(el0)
    cam.drag(0.0, 10_000.0)
    assert cam.elevation == pytest.approx(lv.MAX_ELEVATION)
    cam.drag(0.0, -100_000.0)
    assert cam.elevation == pytest.approx(-lv.MAX_ELEVATION)


def test_zoom_is_multiplicative_and_limited_and_reset_goes_back():
    cam = OrbitCamera()
    cam.zoom_by(2.0)
    assert cam.zoom == pytest.approx(2.0)
    cam.zoom_by(1e6)
    assert cam.zoom == lv.MAX_ZOOM
    cam.zoom_by(1e-9)
    assert cam.zoom == lv.MIN_ZOOM
    cam.drag(30.0, 30.0)
    cam.reset()
    assert (cam.azimuth, cam.elevation, cam.zoom) == OrbitCamera.DEFAULT


def test_the_gesture_drag_is_applied_as_increments():
    v = LayerView(one_box())
    v.drag_begin()
    v.drag_update(10.0, 0.0)
    v.drag_update(25.0, 0.0)  # GTK da lo arrastrado desde el comienzo, no el último tramo
    ref = OrbitCamera()
    ref.drag(25.0, 0.0)
    assert v.camera.azimuth == pytest.approx(ref.azimuth)
    v.drag_begin()  # un gesto nuevo empieza de cero
    v.drag_update(5.0, 0.0)
    ref.drag(5.0, 0.0)
    assert v.camera.azimuth == pytest.approx(ref.azimuth)


# ---- qué se ve ----------------------------------------------------------------------------------


def test_layer_visibility_rules():
    v = LayerView(two_layers())
    assert v.visible(0) and v.visible(1)
    v.last_layer = 0
    assert v.visible(0) and not v.visible(1)  # hasta la capa 0
    v.last_layer, v.only_layer = 1, True
    assert not v.visible(0) and v.visible(1)  # solo la capa 1


def test_the_step_wraps_around_the_cycle():
    v = LayerView(fake_layers([("m", 0, 0.0, 1.0, [square(i) for i in range(4)])]))
    v.set_step(6)
    assert v.step == 2


def test_hidden_layers_produce_no_faces():
    v = LayerView(two_layers())
    v.camera.top_view()
    assert len(v.faces(W, H)) == 2
    v.last_layer = 0
    assert len(v.faces(W, H)) == 1


# ---- geometría ----------------------------------------------------------------------------------


def test_from_above_a_box_shows_only_its_top_at_the_right_screen_positions():
    v = LayerView(one_box())
    v.camera.top_view()
    faces = v.faces(W, H)
    assert len(faces) == 1  # las paredes laterales miran de costado: no se ven
    _depth, _col, pts = faces[0]
    # x a la derecha, y hacia arriba (en pantalla, y crece hacia abajo): el cuadrado unitario
    # (0..1) centrado, a una escala de 0,9 · min(W, H) / diagonal
    scale = 0.9 * min(W, H) / math.sqrt(3.0)  # la caja mide 1 × 1 × 1: diagonal √3
    cx, cy = W / 2, H / 2
    expect = {
        (cx - 0.5 * scale, cy + 0.5 * scale),  # (0, 0): abajo a la izquierda
        (cx + 0.5 * scale, cy + 0.5 * scale),  # (1, 0)
        (cx + 0.5 * scale, cy - 0.5 * scale),  # (1, 1): arriba a la derecha
        (cx - 0.5 * scale, cy - 0.5 * scale),  # (0, 1)
    }
    got = {(round(x, 1), round(y, 1)) for x, y in pts}
    assert got == {(round(x, 1), round(y, 1)) for x, y in expect}


def test_in_the_default_view_a_box_shows_three_faces_and_from_below_it_shows_the_bottom():
    v = LayerView(one_box())
    assert len(v.faces(W, H)) == 3  # arriba y dos costados
    v.camera.elevation = math.radians(-35.0)
    faces = v.faces(W, H)
    assert len(faces) == 3  # abajo y dos costados


def test_the_upper_layer_is_drawn_after_the_lower_one_when_seen_from_above():
    v = LayerView(two_layers())
    v.camera.top_view()
    faces = v.faces(W, H)
    # la capa de arriba está más cerca de la cámara: se pinta última
    assert faces[0][0] < faces[1][0]
    xs_last = [p[0] for p in faces[1][2]]
    assert max(xs_last) - min(xs_last) < max(p[0] for p in faces[0][2]) - min(
        p[0] for p in faces[0][2]
    )


def test_stretching_the_height_multiplies_the_walls_height_over_their_width():
    v = LayerView(one_box())
    v.camera.azimuth, v.camera.elevation = (
        math.radians(-90.0),
        0.0,
    )  # de frente, a la altura de la caja
    for stretch in (1.0, 4.0):
        v.z_scale = stretch
        faces = v.faces(W, H)
        assert len(faces) == 1  # la pared del frente; las tapas miran hacia arriba y abajo
        xs = [p[0] for p in faces[0][2]]
        ys = [p[1] for p in faces[0][2]]
        assert (max(ys) - min(ys)) / (max(xs) - min(xs)) == pytest.approx(stretch)


def test_zoom_scales_the_picture_around_its_center():
    v = LayerView(one_box())
    v.camera.top_view()
    w1 = np.ptp([p[0] for p in v.faces(W, H)[0][2]])
    v.zoom_by(2.0)
    w2 = np.ptp([p[0] for p in v.faces(W, H)[0][2]])
    assert w2 == pytest.approx(2.0 * w1)


def test_a_degenerate_outline_is_skipped_without_failing():
    layers = fake_layers(
        [
            ("line", 0, 0.0, 1.0, [np.array([[0.0, 0.0], [1.0, 0.0]])]),
            ("ok", 0, 0.0, 1.0, [square()]),
        ]
    )
    v = LayerView(layers)
    v.camera.top_view()
    assert len(v.faces(W, H)) == 1


# ---- dibujo -----------------------------------------------------------------------------------


def test_drawing_paints_the_background_and_one_polygon_per_face():
    v = LayerView(two_layers())
    cr = Rec()
    v.draw(cr, W, H)
    assert cr.count("paint") == 1
    n = len(v.faces(W, H))
    assert cr.count("fill_preserve") == n and cr.count("close_path") == n
    assert cr.count("stroke") == n


def test_each_layer_has_its_own_color_and_tops_are_brighter_than_walls():
    v = LayerView(two_layers())
    faces = v.faces(W, H)
    colors = {c for _d, c, _p in faces}
    assert len(colors) > 2  # capas distintas y tapas contra paredes
    one = LayerView(one_box())
    cols = [c for _d, c, _p in one.faces(W, H)]
    top = max(cols, key=sum)
    assert sum(top) > sum(min(cols, key=sum))


def test_the_default_view_is_not_the_top_view():
    v = LayerView(one_box())
    assert math.degrees(v.camera.elevation) == pytest.approx(35.0)


def test_the_screen_is_x_right_y_up_for_an_asymmetric_piece():
    tri = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0]])  # ángulo recto abajo a la izquierda
    v = LayerView(fake_layers([("t", 0, 0.0, 1.0, [tri])]))
    v.camera.top_view()
    _d, _c, pts = v.faces(W, H)[0]
    scale = 0.9 * min(W, H) / math.sqrt(6.0)  # caja 2 × 1 × 1
    expect = [(W / 2 + (x - 1.0) * scale, H / 2 - (y - 0.5) * scale) for x, y in tri]
    assert np.array(sorted(pts)) == pytest.approx(np.array(sorted(expect)), abs=1e-6)


def test_the_walls_that_show_are_the_ones_facing_the_camera():
    v = LayerView(one_box())
    v.camera.azimuth, v.camera.elevation = math.radians(-90.0), math.radians(30.0)  # desde y < 0
    faces = v.faces(W, H)
    assert len(faces) == 2  # la tapa y la pared del frente (la de y = 0)
    depths = [f[0] for f in faces]
    # la pared de frente está más cerca de la cámara que la tapa (0,5·cos 30° contra 0,5·sen 30°)
    assert depths[-1] == pytest.approx(0.5 * math.cos(math.radians(30.0)))
    assert depths[0] == pytest.approx(0.5 * math.sin(math.radians(30.0)))


def test_each_layer_gets_its_own_hue_and_the_same_layer_the_same_one():
    v = LayerView(two_layers())
    v.camera.top_view()
    low, high = (f[1] for f in v.faces(W, H))
    assert low != high  # misma inclinación, otra capa: otro color
    same = fake_layers([("a", 0, 0.0, 1.0, [square()]), ("b", 0, 0.0, 1.0, [square(3, 0)])])
    w = LayerView(same)
    w.camera.top_view()
    first, second = (f[1] for f in w.faces(W, H))
    assert first == second


def test_a_repeated_vertex_does_not_break_the_drawing():
    dup = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])  # vértice doble
    v = LayerView(fake_layers([("d", 0, 0.0, 1.0, [dup])]))
    faces = v.faces(W, H)
    assert len(faces) == 3
    assert all(np.isfinite(f[0]) and np.isfinite(f[1]).all() for f in faces)
    assert all(np.isfinite(p).all() for f in faces for p in f[2])

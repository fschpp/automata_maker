"""Perfil evolvente de los engranajes (M7, bundle 3)."""

import math

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon

from mechchar.core.gearshape import (
    FLANK_POINTS,
    PRESSURE_ANGLE,
    gear_outline,
    involute_outline,
    mesh_phase,
    outline,
    root_radius,
    tip_radius,
)
from mechchar.core.geartrain import Gear

TEETH = [10, 12, 16, 17, 20, 30, 60]


@pytest.mark.parametrize("z", TEETH)
def test_the_outline_is_a_valid_counterclockwise_polygon(z):
    poly = Polygon(involute_outline(Gear(0.0, 0.0, z, 1.0)))
    assert poly.is_valid and poly.exterior.is_ccw


@pytest.mark.parametrize("z", TEETH)
def test_radii_stay_between_root_and_tip(z):
    g = Gear(2.0, -1.0, z, 0.5)
    r = np.hypot(*(involute_outline(g, root_fillet=0.0) - (g.x, g.y)).T)
    assert r.max() == pytest.approx(tip_radius(g), rel=1e-9)
    assert r.min() == pytest.approx(root_radius(g), rel=1e-9)


@pytest.mark.parametrize("z", [10, 16, 17])
def test_below_the_base_circle_the_flank_runs_radially_to_the_root(z):
    """Con el pie por debajo de la circunferencia base (r_b = r·cos α) el flanco sigue en línea
    radial hasta el pie: los puntos intermedios están en el contorno."""
    g = Gear(0.0, 0.0, z, 1.0)
    r_b = g.radius * math.cos(PRESSURE_ANGLE)
    assert root_radius(g) < r_b
    w_b = 0.9 * math.pi / (2.0 * z) + (math.tan(PRESSURE_ANGLE) - PRESSURE_ANGLE)
    boundary = Polygon(involute_outline(g)).boundary
    for r in np.linspace(root_radius(g), r_b, 5)[1:-1]:
        for side in (-1.0, 1.0):
            p = shapely.Point(r * math.cos(side * w_b), r * math.sin(side * w_b))
            assert boundary.distance(p) < 1e-9


@pytest.mark.parametrize("z", [10, 17, 30])
def test_the_outline_repeats_every_tooth_pitch(z):
    g = Gear(0.0, 0.0, z, 1.0)
    a = Polygon(involute_outline(g, 0.0))
    b = Polygon(involute_outline(g, 2.0 * math.pi / z))
    assert a.symmetric_difference(b).area < 1e-9 * a.area


@pytest.mark.parametrize("z", [12, 20, 30, 60])
def test_the_flanks_are_involutes_of_the_base_circle(z):
    """La normal de una evolvente es tangente a la circunferencia base: la recta normal a cada
    tramo del flanco pasa a r_b del centro (se comprueba con la poligonal, sin la fórmula)."""
    g = Gear(0.0, 0.0, z, 1.0)
    r_b = g.radius * math.cos(PRESSURE_ANGLE)
    pts = involute_outline(g, root_fillet=0.0)
    found = 0
    for a, b in zip(pts[: len(pts) // z], pts[1 : len(pts) // z], strict=False):
        ra, rb = math.hypot(*a), math.hypot(*b)
        mid = (a + b) / 2.0
        left_side = -math.pi / z < math.atan2(mid[1], mid[0]) < 0.0
        if not (left_side and ra >= r_b * (1.0 - 1e-9) and rb > ra * (1.0 + 1e-6)):
            continue  # solo el flanco izquierdo del primer diente, subiendo por la evolvente
        d = b - a
        normal = np.array([-d[1], d[0]]) / math.hypot(*d)
        dist = abs(mid[0] * normal[1] - mid[1] * normal[0])
        assert dist == pytest.approx(r_b, rel=0.02)
        found += 1
    assert found == FLANK_POINTS - 1


def test_the_involute_tooth_is_09_of_half_a_pitch_thick_on_the_pitch_circle():
    g = Gear(0.0, 0.0, 20, 1.0)
    poly = Polygon(involute_outline(g))
    half = math.pi / g.teeth
    ang = np.linspace(-half, half, 20001)  # el primer diente está centrado en 0
    inside = shapely.contains_xy(poly, g.radius * np.cos(ang), g.radius * np.sin(ang))
    thickness = inside.sum() * (2.0 * half / (len(ang) - 1))
    # las cuerdas de la poligonal restan ~0,3 %; el perfil recto, en cambio, queda ~6 % más fino
    assert thickness == pytest.approx(0.9 * math.pi / g.teeth, rel=6e-3)


@pytest.mark.parametrize(
    "z1,z2", [(10, 10), (10, 20), (12, 24), (16, 16), (16, 24), (20, 13), (30, 12)]
)
def test_two_meshing_involute_gears_never_overlap_over_a_full_turn(z1, z2):
    g1 = Gear(0.0, 0.0, z1, 1.0)
    g2 = Gear(1.0 * (z1 + z2) / 2.0, 0.0, z2, 1.0)
    phase = mesh_phase(g1, 0.0, g2)
    tooth = Polygon(involute_outline(g1)).area / z1
    worst = 0.0
    for k in range(60):
        th = 2.0 * math.pi / z1 * k / 60.0
        a = Polygon(involute_outline(g1, th))
        b = Polygon(involute_outline(g2, phase - th * z1 / z2))
        worst = max(worst, a.intersection(b).area)
    assert worst < 1e-6 * tooth  # el perfil recto se pisa hasta ~0,15 % del diente


def test_the_involute_profile_overlaps_less_than_the_straight_one():
    g1, g2 = Gear(0.0, 0.0, 10, 1.0), Gear(10.0, 0.0, 10, 1.0)
    phase = mesh_phase(g1, 0.0, g2)

    def worst(fn):
        w = 0.0
        for k in range(60):
            th = 2.0 * math.pi / 10 * k / 60.0
            w = max(w, Polygon(fn(g1, th)).intersection(Polygon(fn(g2, phase - th))).area)
        return w

    assert worst(involute_outline) < worst(gear_outline)


def test_a_wrong_distance_does_make_them_overlap():
    """Si el chequeo de choque no distinguiera, el test anterior no probaría nada."""
    g1, g2 = Gear(0.0, 0.0, 16, 1.0), Gear(15.0, 0.0, 16, 1.0)  # 1 módulo más cerca
    phase = mesh_phase(g1, 0.0, g2)
    w = max(
        Polygon(involute_outline(g1, th))
        .intersection(Polygon(involute_outline(g2, phase - th)))
        .area
        for th in np.linspace(0.0, 2.0 * math.pi / 16, 30)
    )
    assert w > 0.05


def test_outline_dispatches_on_the_profile():
    g = Gear(0.0, 0.0, 12, 1.0)
    assert np.allclose(outline(g, 0.3), gear_outline(g, 0.3))
    assert np.allclose(outline(g, 0.3, "involute"), involute_outline(g, 0.3))
    with pytest.raises(ValueError):
        outline(g, 0.0, "cicloidal")


@pytest.mark.parametrize("angle", [0.0, -0.1, math.radians(45.0), float("nan")])
def test_a_pressure_angle_out_of_range_is_rejected(angle):
    with pytest.raises(ValueError):
        involute_outline(Gear(0.0, 0.0, 16, 1.0), pressure_angle=angle)


def test_a_pointed_tooth_is_rejected():
    # con 25° y pocos dientes la cabeza queda en punta
    with pytest.raises(ValueError):
        involute_outline(Gear(0.0, 0.0, 10, 1.0), pressure_angle=math.radians(40.0))


# --- del rig al STL ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def rig_and_train():
    pytest.importorskip("ortools")
    from mechchar.core.gearlink import plan_rig_train
    from tests.test_layerbuild import fake_rig

    rig = fake_rig([(0.0, 0.0), (16.0, 3.0)])
    train, axes = plan_rig_train(rig)
    return rig, train, axes


def gear_bodies(problem):
    return [b for b in problem.bodies if b.name.startswith("engranaje")]


def test_the_layer_problem_uses_the_straight_profile_by_default(rig_and_train):
    from mechchar.core.layerbuild import build_layer_problem

    rig, train, axes = rig_and_train
    default = build_layer_problem(rig, train, axes, n_steps=4)
    straight = build_layer_problem(rig, train, axes, n_steps=4, gear_profile="straight")
    for a, b in zip(gear_bodies(default), gear_bodies(straight), strict=True):
        assert np.allclose(a.shapes[0], b.shapes[0])
        assert len(a.shapes[0]) == 4 * dict_teeth(train, a.name)


def dict_teeth(train, name):
    ci, gi = (int(v) - 1 for v in name.split()[1].split("."))
    return train.connections[ci].gears[gi].teeth


def test_the_layer_problem_can_use_the_involute_profile(rig_and_train):
    from mechchar.core.layerbuild import build_layer_problem

    rig, train, axes = rig_and_train
    straight = build_layer_problem(rig, train, axes, n_steps=4)
    involute = build_layer_problem(rig, train, axes, n_steps=4, gear_profile="involute")
    for a, b in zip(gear_bodies(straight), gear_bodies(involute), strict=True):
        assert len(b.shapes[0]) > len(a.shapes[0])
        assert Polygon(b.shapes[0]).is_valid
        assert len(b.shapes) == 4  # un contorno por paso del ciclo
    # lo que no son engranajes no cambia
    others = [x.name for x in involute.bodies if not x.name.startswith("engranaje")]
    assert others == [x.name for x in straight.bodies if not x.name.startswith("engranaje")]


def test_an_unknown_gear_profile_is_rejected(rig_and_train):
    from mechchar.core.layerbuild import build_layer_problem

    rig, train, axes = rig_and_train
    with pytest.raises(ValueError, match="gear_profile"):
        build_layer_problem(rig, train, axes, n_steps=4, gear_profile="cicloidal")


def test_involute_gears_go_through_layers_and_export(rig_and_train):
    pytest.importorskip("trimesh")
    pytest.importorskip("mapbox_earcut")
    from mechchar.core.layerplan import solve_rig_layers
    from mechchar.export.stl import build_export

    rig, train, axes = rig_and_train
    res = solve_rig_layers(
        rig, train, axes, n_steps=12, link_width=0.8, pin_radius=0.15, gear_profile="involute"
    )
    assert res.ok
    exp = build_export(res)
    gears = {n: m for n, m in exp.pieces.items() if n.startswith("engranaje")}
    assert gears and all(m.is_watertight for m in gears.values())
    for body in gear_bodies(res.problem):
        key = next(k for k in gears if k.replace("_", " ", 1).startswith(body.name.split(".")[0]))
        assert key  # cada engranaje tiene su pieza
    # el volumen de la pieza es el área del contorno (menos los agujeros) por el espesor, en mm
    body = gear_bodies(res.problem)[0]
    mesh = gears[next(iter(gears))]
    assert mesh.volume < Polygon(body.shapes[0]).area * body.thickness * 10.0**3


@pytest.mark.parametrize("z", [12, 20, 30])
def test_the_root_fillet_adds_material_only_in_the_gaps_and_keeps_the_tip(z):
    g = Gear(0.0, 0.0, z, 1.0)
    sharp = Polygon(involute_outline(g, root_fillet=0.0))
    round_ = Polygon(involute_outline(g))
    assert round_.is_valid and round_.exterior.is_ccw
    assert round_.contains(sharp.buffer(-1e-9))  # solo suma material
    extra = round_.difference(sharp).area
    assert 0.0 < extra < 0.2 * g.module**2 * z  # un redondeo, no un relleno
    r = np.hypot(*(np.asarray(round_.exterior.coords) - (g.x, g.y)).T)
    assert r.max() == pytest.approx(tip_radius(g), rel=1e-9)  # la cabeza queda exacta
    assert r.min() >= root_radius(g) * (1.0 - 1e-3)  # el fondo no se hunde más del pie


def test_the_root_fillet_is_a_rounded_corner_not_a_sharp_one():
    """El ángulo giratorio máximo entre tramos consecutivos baja con el redondeo."""
    g = Gear(0.0, 0.0, 20, 1.0)

    def sharpest_concave_turn(pts):
        d = np.diff(np.vstack([pts, pts[:1]]), axis=0)
        ang = np.arctan2(d[:, 1], d[:, 0])
        turn = (np.diff(np.append(ang, ang[0])) + math.pi) % (2 * math.pi) - math.pi
        return -turn.min()  # giro hacia adentro (antihorario: negativo = cóncavo)

    assert sharpest_concave_turn(involute_outline(g)) < 0.6 * sharpest_concave_turn(
        involute_outline(g, root_fillet=0.0)
    )


@pytest.mark.parametrize("bad", [-0.1, math.nan, 0.3])
def test_the_root_fillet_is_validated(bad):
    with pytest.raises(ValueError):
        involute_outline(Gear(0.0, 0.0, 20, 1.0), root_fillet=bad)

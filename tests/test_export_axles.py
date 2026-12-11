"""Ejes cilíndricos y eje de entrada (M7, bundle 4)."""

import json
import math

import numpy as np
import pytest
from shapely.geometry import Point, Polygon

pytest.importorskip("ortools")
pytest.importorskip("trimesh")

import trimesh  # noqa: E402

from mechchar.core.character import biped_character  # noqa: E402
from mechchar.core.gearlink import plan_rig_train  # noqa: E402
from mechchar.core.gearnet import axles as train_axles  # noqa: E402
from mechchar.core.gearnet import representatives  # noqa: E402
from mechchar.core.layerbuild import AxleSpec, LayerProblem, build_layer_problem  # noqa: E402
from mechchar.core.layerplan import PlacedBody, RigLayers, solve_rig_layers  # noqa: E402
from mechchar.core.layers import Body, LayerPlan, Pin  # noqa: E402
from mechchar.core.rig import MultiRig  # noqa: E402
from mechchar.export.plate import build_plates  # noqa: E402
from mechchar.export.stl import build_export, write_export  # noqa: E402
from tests.test_layerbuild import fake_rig  # noqa: E402
from tests.test_rig import leg_mechanism, make_specs  # noqa: E402,F401

PRINTABLE = {"link_width": 0.8, "pin_radius": 0.15}  # eslabón de 8 mm, pasador de 3 mm
SCALE = 10.0  # mm por unidad


@pytest.fixture(scope="module")
def two():
    """Dos cuadriláteros unidos por una red de un engranaje intermedio."""
    rig = fake_rig([(0.0, 0.0), (16.0, 3.0)])
    train, axes = plan_rig_train(rig)
    res = solve_rig_layers(rig, train, axes, n_steps=12, **PRINTABLE)
    return rig, train, axes, res


@pytest.fixture(scope="module")
def exp(two):
    return build_export(two[3])


def by_name(items, name):
    return next(i for i in items if i.name == name)


# --- los ejes del problema de capas ------------------------------------------------------------


def test_every_axis_and_every_intermediate_gets_an_axle_and_only_the_root_is_the_input(two):
    _, train, _, res = two
    specs = res.problem.axles
    n_intermediates = sum(c.intermediates for c in train.connections)
    assert len(specs) == len(set(representatives(train.axes))) + n_intermediates
    assert [a.name for a in specs] == ["m0", "m1", "intermedio 1.1"]
    assert [a.name for a in specs if a.input] == ["m0"]  # solo el del mecanismo ``root``


def test_an_axle_carries_the_gear_and_the_crank_of_its_axis(two):
    _, _, _, res = two
    m0, m1, mid = res.problem.axles
    assert set(m0.members) == {"engranaje 1.1", "m0:crank"}
    assert set(m1.members) == {"engranaje 1.3", "m1:crank"}
    assert mid.members == ("engranaje 1.2",)  # el intermedio solo lleva su engranaje


def test_axles_of_two_pieces_are_pins_of_the_problem_and_single_ones_are_not(two):
    _, _, _, res = two
    p = res.problem
    for a in p.axles:
        if len(a.members) >= 2:
            pin = p.pins[a.pin]
            assert pin.members == a.members and pin.radius == a.radius
            assert np.allclose(pin.path, [[a.x, a.y]] * p.n_steps)  # el eje no se mueve
        else:
            assert a.pin is None
    assert len({a.pin for a in p.axles if a.pin is not None}) == 2  # no se repiten


def test_axles_agree_with_gearnet_axles(two):
    _, train, _, res = two
    mine = {a.name: a for a in res.problem.axles}
    for a in train_axles(train):
        assert mine[a.name].x == pytest.approx(a.x) and mine[a.name].y == pytest.approx(a.y)
        assert mine[a.name].input == a.input


def test_the_gear_of_an_intermediate_axle_sits_at_its_axis(two):
    _, train, _, res = two
    g = train.connections[0].gears[1]
    mid = by_name(res.problem.axles, "intermedio 1.1")
    assert (mid.x, mid.y) == (g.x, g.y)


def test_a_single_mechanism_has_an_input_axle_that_carries_only_its_crank():
    rig = fake_rig([(0.0, 0.0)])
    train, axes = plan_rig_train(rig)
    assert train.connections == ()
    res = solve_rig_layers(rig, train, axes, n_steps=8, **PRINTABLE)
    (a,) = res.problem.axles
    assert (a.name, a.members, a.input) == ("m0", ("m0:crank",), True)
    # el de entrada es siempre un pasador del solver (aunque lleve una sola pieza): así se le
    # deja un lado libre
    assert a.pin is not None and res.problem.pins[a.pin].open_end


def test_mechanisms_on_the_same_point_share_one_axle_with_both_cranks():
    rig = fake_rig([(0.0, 0.0), (0.0, 0.0)])
    train, axes = plan_rig_train(rig)
    p = build_layer_problem(rig, train, axes, n_steps=8)
    (a,) = p.axles
    assert a.input and set(a.members) == {"m0:crank", "m1:crank"}
    assert p.pins[a.pin].members == a.members


def test_without_a_train_there_are_no_axles():
    assert build_layer_problem(fake_rig([(0.0, 0.0)]), n_steps=8).axles == ()


# --- el eje de entrada exportado ---------------------------------------------------------------


def test_the_input_axle_sticks_out_input_length_above_the_last_piece_it_carries(two, exp):
    _, _, _, res = two
    entry = next(a for a in exp.manifest["axles"] if a["input"])
    placed = {b.name: b for b in res.bodies}
    z0 = min(placed[m].z0 for m in entry["members"]) * SCALE
    z1 = max(placed[m].z1 for m in entry["members"]) * SCALE
    assert entry["side"] == "top" and entry["protrusion_mm"] == 25.0
    assert entry["z1_mm"] == pytest.approx(z1 + 25.0)  # la cara de arriba de la última + 25 mm
    assert entry["z0_mm"] == pytest.approx(z0 - 1.0)  # por abajo solo lo de un pasador
    assert entry["length_mm"] == pytest.approx(z1 - z0 + 26.0)
    mesh = exp.axles["eje_entrada_m0"]
    assert mesh.is_watertight
    assert mesh.bounds[0][2] == pytest.approx(entry["z0_mm"])
    assert mesh.bounds[1][2] == pytest.approx(entry["z1_mm"])
    # eje «D»: el diámetro completo en y, y en x el radio más el plano a 0,65 radios
    assert mesh.extents[1] == pytest.approx(2 * 1.5)
    assert mesh.extents[0] == pytest.approx(1.5 * (1 + 0.65), abs=0.05)
    assert mesh.bounds[0][0] == pytest.approx(-1.5, abs=0.02)


def test_the_input_axle_is_longer_than_any_other_axle(exp):
    lengths = {a["name"]: a["length_mm"] for a in exp.manifest["axles"]}
    inp = next(a["name"] for a in exp.manifest["axles"] if a["input"])
    assert lengths[inp] == max(lengths.values())
    assert all(
        a["protrusion_mm"] == 1.0 for a in exp.manifest["axles"] if not a["input"]
    )  # los demás, como un pasador


def test_input_length_is_configurable(two):
    _, _, _, res = two
    base = build_export(res, input_length_mm=25.0).manifest["axles"][0]
    long = build_export(res, input_length_mm=40.0).manifest["axles"][0]
    assert long["length_mm"] - base["length_mm"] == pytest.approx(15.0)
    assert long["z0_mm"] == pytest.approx(base["z0_mm"])


def test_every_axle_has_a_file_and_the_axles_are_not_repeated_as_pins(two, exp):
    _, _, _, res = two
    assert len(exp.axles) == len(res.problem.axles) == len(exp.manifest["axles"])
    files = {a["file"] for a in exp.manifest["axles"]}
    assert files == {f"ejes/{n}.stl" for n in exp.axles}
    assert set(exp.axles) == {"eje_entrada_m0", "eje_m1", "eje_intermedio_1_1"}
    for p in exp.manifest["pins"]:  # ningún pasador está en el punto de un eje
        xy = (p["x_mm"], p["y_mm"])
        assert not any(
            math.dist(xy, (a["x_mm"], a["y_mm"])) < 1e-6 for a in exp.manifest["axles"]
        )


def test_an_axle_of_two_members_fits_the_holes_of_both(two, exp):
    for a in exp.manifest["axles"]:
        for name in a["members"]:
            entry = next(p for p in exp.manifest["pieces"] if p["name"] == name)
            assert a["name"] in entry["axles"]


def test_the_assembled_model_holds_the_axles(exp):
    top = max(a["z1_mm"] for a in exp.manifest["axles"])
    assert exp.assembled.bounds[1][2] == pytest.approx(top)
    assert exp.assembled.is_watertight


# --- el eje del engranaje intermedio -----------------------------------------------------------


def test_the_intermediate_gear_gets_a_hole_and_an_axle_as_long_as_it_is_thick(two, exp):
    _, _, _, res = two
    gear = by_name(res.bodies, "engranaje 1.2")
    entry = next(p for p in exp.manifest["pieces"] if p["name"] == "engranaje 1.2")
    assert entry["holes"] == [] and entry["axles"] == ["intermedio 1.1"]  # sin pasador del solver
    a = next(x for x in exp.manifest["axles"] if x["name"] == "intermedio 1.1")
    assert a["length_mm"] == pytest.approx((gear.z1 - gear.z0) * SCALE + 2.0)
    assert a["z0_mm"] == pytest.approx(gear.z0 * SCALE - 1.0)
    assert a["side"] is None and not a["input"]
    name = entry["file"].split("/")[1][:-4]
    tight = build_export(res, clearance_mm=0.0, shaft_key="round").pieces[name]
    loose = build_export(res, clearance_mm=0.6, shaft_key="round").pieces[name]
    thickness = (gear.z1 - gear.z0) * SCALE
    removed = math.pi * ((1.5 + 0.6) ** 2 - 1.5**2) * thickness
    assert tight.volume - loose.volume == pytest.approx(removed, rel=0.02)


def test_a_crank_without_gears_gets_its_hole_for_the_input_axle():
    rig = fake_rig([(0.0, 0.0)])
    train, axes = plan_rig_train(rig)
    res = solve_rig_layers(rig, train, axes, n_steps=8, **PRINTABLE)
    exp = build_export(res, shaft_key="round")
    assert exp.ok and list(exp.axles) == ["eje_entrada_m0"]
    crank = next(p for p in exp.manifest["pieces"] if p["name"] == "m0:crank")
    assert crank["axles"] == ["m0"]
    a = exp.manifest["axles"][0]
    assert a["members"] == ["m0:crank"] and a["input"] and a["side"] == "top"


# --- el lado por el que sale el eje de entrada -------------------------------------------------


def synthetic(above=None, below=None, n_layers=5):
    """Una manivela (capa 1) y un engranaje (capa 2) sobre un eje de entrada en el origen, y
    opcionalmente una pieza ``tapa`` arriba (capa 4) y una ``base`` debajo (capa 0). Cada una es
    un cuadrado de lado 2 con centro en ``above`` / ``below``."""

    def square(cx, cy, h):
        pts = [(cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h)]
        return (np.array(pts), np.array(pts))

    bodies = [Body("manivela", square(0, 0, 1.5)), Body("engranaje", square(0, 0, 1.5))]
    layer = {"manivela": 1, "engranaje": 2}
    if above is not None:
        bodies.append(Body("tapa", square(*above, 1.0)))
        layer["tapa"] = 4
    if below is not None:
        bodies.append(Body("base", square(*below, 1.0)))
        layer["base"] = 0
    pin = Pin(("manivela", "engranaje"), np.zeros((2, 2)), 0.15)
    spec = AxleSpec("m0", 0.0, 0.0, ("manivela", "engranaje"), 0.15, input=True, pin=0)
    problem = LayerProblem(tuple(bodies), (pin,), (), 2, (spec,))
    plan = LayerPlan(layer, n_layers, 1, True)
    placed = tuple(PlacedBody(b.name, layer[b.name], float(layer[b.name]), layer[b.name] + 1.0)
                   for b in bodies)  # fmt: skip
    z = tuple(float(i) for i in range(n_layers))
    return RigLayers(problem, plan, (1.0,) * n_layers, z, placed, False)


def axle_of(exp):
    return exp.manifest["axles"][0]


def test_the_axle_goes_out_through_the_top_when_nothing_is_over_it():
    exp = build_export(synthetic(above=(5.0, 0.0)))  # la tapa no está sobre el eje
    a = axle_of(exp)
    assert exp.ok and a["side"] == "top"
    assert a["z1_mm"] == pytest.approx(30.0 + 25.0) and a["z0_mm"] == pytest.approx(10.0 - 1.0)


def test_auto_goes_out_through_the_bottom_when_the_top_is_covered():
    exp = build_export(synthetic(above=(0.0, 0.0), below=(5.0, 0.0)))
    a = axle_of(exp)
    assert exp.ok and a["side"] == "bottom"
    assert a["z0_mm"] == pytest.approx(10.0 - 25.0) and a["z1_mm"] == pytest.approx(30.0 + 1.0)
    # sale por debajo de la primera capa
    assert exp.axles["eje_entrada_m0"].bounds[0][2] == pytest.approx(-15.0)


def test_a_forced_side_that_is_covered_is_reported_and_kept():
    exp = build_export(synthetic(above=(0.0, 0.0), below=(5.0, 0.0)), input_side="top")
    assert not exp.ok and axle_of(exp)["side"] == "top"
    assert any("tapa" in p and "lado libre" in p for p in exp.problems)
    free = build_export(synthetic(above=(5.0, 0.0), below=(0.0, 0.0)), input_side="bottom")
    assert not free.ok and any("base" in p for p in free.problems)


def test_with_both_sides_covered_the_problem_names_what_is_in_the_way():
    exp = build_export(synthetic(above=(0.0, 0.0), below=(0.5, 0.0)))
    assert not exp.ok and axle_of(exp)["side"] == "top"  # se deja arriba, y se avisa
    (msg,) = exp.problems
    assert "m0" in msg and "tapa" in msg and "base" in msg and "arriba" in msg and "abajo" in msg


def test_a_piece_above_only_matters_if_the_axle_reaches_it():
    # la tapa está en z = 4..5: con 25 mm (hasta z = 5,5) la cruza, con 5 mm (hasta 3,5) no
    cover = synthetic(above=(0.0, 0.0), below=(0.0, 0.0))
    assert not build_export(cover, input_length_mm=25.0).ok
    short = build_export(cover, input_length_mm=5.0, input_side="top")
    assert short.ok and axle_of(short)["z1_mm"] == pytest.approx(35.0)


def test_a_piece_that_only_touches_the_axle_disc_does_not_block():
    # el borde izquierdo de la tapa en x = 0,18 (justo el radio 0,15 + holgura 0,03)
    exp = build_export(synthetic(above=(1.18, 0.0)))
    assert exp.ok and axle_of(exp)["side"] == "top"


# --- placas, archivos y validación -------------------------------------------------------------


def test_axles_lie_flat_along_x_on_the_plates(exp):
    ps = build_plates(exp)
    items = [it for p in ps.plates for it in p.items if it.kind == "eje"]
    assert sorted(it.name for it in items) == sorted(exp.axles)
    for it in items:
        length = next(a["length_mm"] for a in exp.manifest["axles"] if a["file"].endswith(
            f"{it.name}.stl"))  # fmt: skip
        assert it.width_mm == pytest.approx(length) and it.height_mm == pytest.approx(3.0)
    for p in ps.plates:
        for name, mesh in p.parts.items():
            if name in exp.axles:
                assert mesh.bounds[0][2] == pytest.approx(0.0, abs=1e-9)
                assert mesh.volume == pytest.approx(exp.axles[name].volume, rel=1e-9)


def test_write_export_writes_the_axles_and_the_manifest_lists_them(exp, tmp_path):
    paths = write_export(exp, tmp_path)
    man = json.loads((tmp_path / "manifiesto.json").read_text(encoding="utf-8"))
    assert man["schema"] == 2
    assert {p.name for p in (tmp_path / "ejes").glob("*.stl")} == {f"{n}.stl" for n in exp.axles}
    assert all(tmp_path / "ejes" / p.name in paths for p in (tmp_path / "ejes").glob("*.stl"))
    for entry in man["axles"]:
        back = trimesh.load(tmp_path / entry["file"])
        area = math.pi * entry["radius_mm"] ** 2
        if entry["key"] == "d":  # el plano «D» recorta un segmento circular
            from mechchar.export.stl import _key_profile

            area = _key_profile(0.0, 0.0, entry["radius_mm"], True).area
        assert back.volume == pytest.approx(area * entry["length_mm"], rel=0.02)


def test_input_validation(two):
    _, _, _, res = two
    with pytest.raises(ValueError, match="input_length_mm"):
        build_export(res, input_length_mm=0.0)
    with pytest.raises(ValueError, match="input_length_mm"):
        build_export(res, input_length_mm=float("nan"))
    with pytest.raises(ValueError, match="input_side"):
        build_export(res, input_side="left")


# --- el bípedo real ----------------------------------------------------------------------------


@pytest.fixture(scope="module")
def biped(leg_mechanism):  # noqa: F811
    rig = MultiRig(biped_character(), make_specs(leg_mechanism))
    train, axes = plan_rig_train(rig)
    res = solve_rig_layers(
        rig, train, axes, n_steps=12, link_width=0.3, pin_radius=0.08, axle_radius=0.08
    )
    return train, res


def test_the_biped_legs_share_one_input_axle_through_both_cranks(biped):
    train, res = biped
    assert train.connections == () and train.shared == ((0, 1),)
    (a,) = res.problem.axles
    assert a.input and set(a.members) == {"l_leg:crank", "r_leg:crank"}
    exp = build_export(res, scale=20.0)
    (entry,) = exp.manifest["axles"]
    placed = {b.name: b for b in res.bodies}
    top = max(placed[m].z1 for m in a.members) * 20.0
    bottom = min(placed[m].z0 for m in a.members) * 20.0
    assert entry["input"] and entry["members"] == list(a.members)
    assert entry["z0_mm"] <= bottom and entry["z1_mm"] >= top  # cruza las dos manivelas
    assert exp.axles["eje_entrada_l_leg"].is_watertight


# --- el solver de capas deja libre el eje de entrada ----------------------------------------------


def test_only_the_input_axle_is_an_open_end_pin(two):
    _, _, _, res = two
    p = res.problem
    for a in p.axles:
        if a.pin is not None:
            assert p.pins[a.pin].open_end == a.input
    assert sum(pin.open_end for pin in p.pins) == 1
    assert not any(pin.open_end for pin in build_layer_problem(two[0]).pins)  # sin red: ninguno


def test_the_input_axle_of_the_two_mechanisms_is_free_and_exports_without_warnings(two, exp):
    _, _, _, res = two
    assert res.notes == () and exp.ok
    (entry,) = (a for a in exp.manifest["axles"] if a["input"])
    assert entry["side"] in ("top", "bottom")
    spec = next(a for a in res.problem.axles if a.input)
    placed = {b.name: b for b in res.bodies}
    z0 = min(placed[m].z0 for m in spec.members)
    z1 = max(placed[m].z1 for m in spec.members)
    # nada que pise al eje de entrada del lado por el que sale, en toda la longitud que sobresale
    band = (z1, z1 + 25.0 / SCALE) if entry["side"] == "top" else (z0 - 25.0 / SCALE, z0)
    for b in res.problem.bodies:
        if b.name in spec.members:
            continue
        pb = placed[b.name]
        if pb.z1 > band[0] + 1e-9 and pb.z0 < band[1] - 1e-9:
            circle = Point(spec.x, spec.y).buffer(spec.radius)
            assert not any(
                Polygon(np.asarray(s)).buffer(0).intersection(circle).area > 1e-12
                for s in b.shapes
            ), f"{b.name} pisa al eje de entrada"


def test_the_biped_input_axle_cannot_be_free_and_the_plan_says_why(leg_mechanism):  # noqa: F811
    """Las dos piernas comparten el eje y el acoplador de cada una pisa el eje y el pasador de
    manivela de la otra: uno tiene que ir de cada lado del eje, así que ningún lado queda libre
    (no es cuestión de la cantidad de capas)."""
    rig = MultiRig(biped_character(), make_specs(leg_mechanism))
    train, axes = plan_rig_train(rig)
    kw = {"n_steps": 12, "link_width": 0.3, "pin_radius": 0.08, "axle_radius": 0.08}
    res = solve_rig_layers(rig, train, axes, **kw)
    assert res.ok  # se cae a la solución de siempre, no se devuelve un plan roto
    assert any("eje de entrada libre" in n and "l_leg:coupler" in n for n in res.notes)
    assert any("r_leg:coupler" in n for n in res.notes)
    raw = solve_rig_layers(rig, train, axes, free_input_axle=False, **kw)
    assert raw.ok and raw.notes == ()
    assert raw.plan.n_layers == res.plan.n_layers


# --- eje de entrada propio, fuera de lo que barren las piezas ----------------------------------


KW = {"link_width": 0.3, "pin_radius": 0.08, "axle_radius": 0.08}


@pytest.fixture(scope="module")
def biped_rig(leg_mechanism):  # noqa: F811
    return MultiRig(biped_character(), make_specs(leg_mechanism))


def test_input_at_adds_its_own_axis_as_the_root_and_joins_the_mechanisms(biped_rig):
    from mechchar.core.layerbuild import free_input_point

    at = free_input_point(biped_rig, **KW)
    train, axes = plan_rig_train(biped_rig, input_at=at)
    assert len(axes.axes) == 3 and axes.root == 2
    assert (axes.axes[-1].name, axes.axes[-1].x, axes.axes[-1].y) == ("entrada", *at)
    assert train.problems == () and len(train.connections) == 1  # las piernas siguen compartiendo
    (c,) = train.connections
    assert {c.a, c.b} == {2, 0}  # de la entrada al eje de las piernas


def test_the_own_input_axle_is_the_input_and_the_leg_axle_is_not(biped_rig):
    from mechchar.core.layerbuild import free_input_point

    train, axes = plan_rig_train(biped_rig, input_at=free_input_point(biped_rig, **KW))
    problem = build_layer_problem(biped_rig, train, axes, **KW)
    inputs = [a for a in problem.axles if a.input]
    assert [a.name for a in inputs] == ["entrada"]
    assert len(inputs[0].members) == 1  # solo el engranaje de la red
    open_pins = [p for p in problem.pins if p.open_end]
    assert len(open_pins) == 1 and open_pins[0].members == inputs[0].members


@pytest.mark.parametrize("side", ["right", "left"])
def test_the_biped_exports_with_a_free_input_axle_and_nothing_to_fall_back_on(biped_rig, side):
    from mechchar.core.layerbuild import free_input_point

    at = free_input_point(biped_rig, side=side, **KW)
    train, axes = plan_rig_train(biped_rig, input_at=at)
    res = solve_rig_layers(biped_rig, train, axes, n_steps=12, **KW)
    assert res.ok and res.notes == () and res.used_part_z
    exp = build_export(res, scale=20.0)
    assert not [p for p in exp.problems if "eje de entrada" in p]
    (entry,) = (a for a in exp.manifest["axles"] if a["input"])
    assert entry["name"] == "entrada" and entry["side"] in ("top", "bottom")


def test_free_input_point_is_outside_everything_that_sweeps(biped_rig):
    from mechchar.core.layerbuild import free_input_point

    problem = build_layer_problem(biped_rig, n_steps=12, **KW)
    xs = np.concatenate([np.asarray(s)[:, 0] for b in problem.bodies for s in b.shapes])
    right = free_input_point(biped_rig, side="right", margin=2.0, **KW)
    left = free_input_point(biped_rig, side="left", margin=2.0, **KW)
    assert right[0] == pytest.approx(xs.max() + 2.0) and left[0] == pytest.approx(xs.min() - 2.0)
    assert right[1] == pytest.approx(left[1])  # a la altura de los ejes


def test_input_at_and_free_input_point_validate(biped_rig):
    from mechchar.core.layerbuild import free_input_point

    with pytest.raises(ValueError, match="finito"):
        plan_rig_train(biped_rig, input_at=(float("nan"), 0.0))
    with pytest.raises(ValueError, match="side"):
        free_input_point(biped_rig, side="up")
    with pytest.raises(ValueError, match="margin"):
        free_input_point(biped_rig, margin=-1.0)


@pytest.mark.parametrize("side", ["right", "left"])
def test_plan_input_train_puts_the_input_axis_outside_on_the_chosen_side(biped_rig, side):
    from mechchar.core.layerbuild import free_input_point, plan_input_train

    train, axes = plan_input_train(biped_rig, side)
    at = free_input_point(biped_rig, side=side)
    assert len(axes.axes) == 3 and axes.root == 2
    assert (axes.axes[-1].x, axes.axes[-1].y) == at
    assert train.problems == ()


def test_plan_input_train_without_side_keeps_the_leg_axis_as_the_input(biped_rig):
    from mechchar.core.layerbuild import plan_input_train

    train, axes = plan_input_train(biped_rig, None)
    assert len(axes.axes) == 2 and axes.root == 0 and train.problems == ()


def test_plan_input_train_validates_side_and_margin(biped_rig):
    from mechchar.core.layerbuild import plan_input_train

    with pytest.raises(ValueError):
        plan_input_train(biped_rig, "up")
    with pytest.raises(ValueError):
        plan_input_train(biped_rig, "right", margin=-1.0)

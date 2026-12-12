"""Anchos de fabricación, altura de capa, una sola pieza y extremo del eje de entrada (M7)."""

import math

import numpy as np
import pytest

pytest.importorskip("ortools")
pytest.importorskip("trimesh")

from mechchar.core.layerbuild import plan_input_train  # noqa: E402
from mechchar.core.layerplan import solve_rig_layers  # noqa: E402
from mechchar.export.stl import build_export, fabrication_kwargs  # noqa: E402
from tests.test_export_axles import biped_rig, leg_mechanism  # noqa: E402,F401,F811

SCALE = 30.0


@pytest.fixture(scope="module")
def printable(biped_rig):  # noqa: F811
    train, axes = plan_input_train(biped_rig, "right")
    return solve_rig_layers(biped_rig, train, axes, n_steps=12, **fabrication_kwargs(SCALE))


def test_fabrication_kwargs_are_in_world_units_and_leave_the_wall():
    kw = fabrication_kwargs(30.0, pin_diameter_mm=3.0, thickness_mm=3.0)
    assert math.isclose(kw["pin_radius"] * 30.0, 1.5) and kw["axle_radius"] == kw["pin_radius"]
    assert math.isclose(kw["part_thickness"] * 30.0, 3.0)
    # el eslabón deja pared a los dos lados del agujero (pasador + holgura + pared mínima)
    assert kw["link_width"] * 30.0 >= 2 * (1.5 + 0.3 + 1.2)


@pytest.mark.parametrize(
    "bad",
    [
        {"scale": 0.0},
        {"scale": 10.0, "pin_diameter_mm": -1.0},
        {"scale": 10.0, "clearance_mm": -0.1},
    ],
)
def test_fabrication_kwargs_validate(bad):
    with pytest.raises(ValueError):
        fabrication_kwargs(**bad)


def test_the_real_biped_exports_with_no_wall_warnings_at_manufacturing_widths(printable):
    assert printable.ok and printable.used_part_z and printable.notes == ()
    exp = build_export(printable, scale=SCALE)
    assert exp.problems == ()  # antes: 32 avisos de pared mínima
    assert printable.total_height * SCALE < 40.0  # una pila de placas de 3 mm, no de 20


# --- altura de capa ----------------------------------------------------------------------------


def _multiple(value: float, step: float) -> bool:
    return math.isclose(value / step, round(value / step), abs_tol=1e-6)


def test_layer_height_rounds_every_layer_and_piece_up_to_a_multiple(printable):
    lh = 0.28  # no divide a 3 mm: obliga a redondear hacia arriba (3 → 3,08)
    exp = build_export(printable, scale=SCALE, layer_height_mm=lh)
    assert exp.manifest["layer_height_mm"] == lh and exp.problems == ()
    layers = exp.manifest["layers"]
    for lay in layers:
        assert _multiple(lay["thickness_mm"], lh) and _multiple(lay["z0_mm"], lh)
    for k in range(len(layers) - 1):  # capas apiladas sin huecos ni cruces
        assert math.isclose(layers[k]["z0_mm"] + layers[k]["thickness_mm"], layers[k + 1]["z0_mm"])
    for piece in exp.manifest["pieces"]:
        assert _multiple(piece["thickness_mm"], lh) and piece["thickness_mm"] >= 3.0 - 1e-6
    assert math.isclose(exp.manifest["total_height_mm"], sum(lay["thickness_mm"] for lay in layers))
    mesh = next(iter(exp.pieces.values()))
    assert _multiple(float(mesh.extents[2]), lh)  # la malla también


def test_without_layer_height_nothing_changes(printable):
    plain = build_export(printable, scale=SCALE)
    assert plain.manifest["layer_height_mm"] == 0.0
    assert math.isclose(plain.manifest["total_height_mm"], printable.total_height * SCALE)


def test_layer_height_must_not_be_negative(printable):
    with pytest.raises(ValueError):
        build_export(printable, scale=SCALE, layer_height_mm=-0.1)


# --- una sola pieza ----------------------------------------------------------------------------


def test_single_piece_separates_the_layers_by_the_gap_and_keeps_everything(printable):
    exp = build_export(printable, scale=SCALE, single_piece=True)
    plain = build_export(printable, scale=SCALE)
    assert plain.single is None and plain.manifest["single_piece"] is None
    n = len(exp.manifest["layers"])
    gap = 0.3  # la holgura
    info = exp.manifest["single_piece"]
    assert info["file"] == "una_pieza.stl" and info["layer_gap_mm"] == gap
    # las luces entre capas lo hacen más alto que el ensamblado (el eje de entrada, que sobresale,
    # marca la altura y cruza solo las luces de las capas que lleva: entre 1 y n-1 luces)
    grow = exp.single.extents[2] - exp.assembled.extents[2]
    assert gap - 1e-6 <= grow <= (n - 1) * gap + 1e-6
    # mismo contorno en planta y todo está
    assert exp.single.extents[:2] == pytest.approx(exp.assembled.extents[:2])
    # las piezas son las mismas; solo los pasadores y ejes se alargan para cruzar las luces
    assert exp.assembled.volume < exp.single.volume < 1.01 * exp.assembled.volume
    assert exp.single.bounds[0][2] == pytest.approx(0.0, abs=1e-9)  # apoyada en la cama


def test_single_piece_layers_do_not_touch(printable):
    import trimesh

    exp = build_export(printable, scale=SCALE, single_piece=True, single_gap_mm=0.4)
    assert exp.manifest["single_piece"]["layer_gap_mm"] == 0.4
    # separar en piezas conexas: las capas no se pegan entre sí por contacto de caras
    parts = exp.single.split(only_watertight=False)
    n_loose = len(exp.pieces) + len(exp.pins) + len(exp.axles)
    assert len(parts) >= n_loose  # nada quedó fundido con otra cosa
    assert isinstance(exp.single, trimesh.Trimesh)


def test_single_piece_is_written_and_the_gap_is_validated(printable, tmp_path):
    from mechchar.export.stl import write_export

    exp = build_export(printable, scale=SCALE, single_piece=True)
    paths = write_export(exp, tmp_path)
    assert (tmp_path / "una_pieza.stl") in paths
    assert not (tmp_path / "una_pieza.stl").parent.joinpath("sobra.stl").exists()
    with pytest.raises(ValueError):
        build_export(printable, scale=SCALE, single_piece=True, single_gap_mm=-1.0)


# --- extremo del eje de entrada ----------------------------------------------------------------


def _input_entry(exp):
    (entry,) = (a for a in exp.manifest["axles"] if a["input"])
    return entry


def test_the_input_axle_ends_round_by_default(printable):
    entry = _input_entry(build_export(printable, scale=SCALE))
    assert entry["end"] == "round" and "across_flats_mm" not in entry


def test_the_hex_end_is_a_prism_with_flats_equal_to_the_shaft_diameter(printable):
    exp = build_export(printable, scale=SCALE, input_end="hex", input_end_mm=10.0)
    entry = _input_entry(exp)
    assert entry["end"] == "hex" and entry["end_length_mm"] == 10.0
    assert entry["across_flats_mm"] == pytest.approx(2.0 * entry["radius_mm"])
    mesh = exp.axles[f"eje_entrada_{entry['name']}"]
    # el largo no cambia con el extremo; sí el ancho: las esquinas del hexágono
    round_mesh = build_export(printable, scale=SCALE).axles[f"eje_entrada_{entry['name']}"]
    assert mesh.extents[2] == pytest.approx(round_mesh.extents[2])
    assert mesh.extents[0] > round_mesh.extents[0] * 1.1
    # a lo largo del prisma el corte es un hexágono: 6 caras laterales planas
    top = mesh.bounds[1][2] if entry["side"] == "top" else mesh.bounds[0][2]
    section = mesh.section(
        plane_origin=(0, 0, top + (-1.0 if entry["side"] == "top" else 1.0)), plane_normal=(0, 0, 1)
    )
    assert section is not None
    from shapely.geometry import MultiPoint

    r = entry["radius_mm"]
    hull = MultiPoint(section.vertices[:, :2]).convex_hull
    assert hull.area == pytest.approx(2.0 * math.sqrt(3.0) * r * r, rel=1e-6)  # hexágono
    assert hull.area > math.pi * r * r  # y no un cilindro


def test_the_hex_end_is_validated(printable):
    with pytest.raises(ValueError):
        build_export(printable, scale=SCALE, input_end="star")
    with pytest.raises(ValueError):
        build_export(
            printable, scale=SCALE, input_end="hex", input_length_mm=5.0, input_end_mm=10.0
        )


# --- ángulo de montaje de las manivelas --------------------------------------------------------


def test_the_manifest_has_the_crank_mount_angles_when_the_rig_is_given(biped_rig, printable):  # noqa: F811
    assert build_export(printable, scale=SCALE).manifest["assembly"] is None
    rig = biped_rig
    exp = build_export(printable, scale=SCALE, rig=rig)
    mechs = exp.manifest["assembly"]["mechanisms"]
    assert [m["mechanism"] for m in mechs] == [sub.name for sub in rig.subs]
    for m, sub in zip(mechs, rig.subs, strict=True):
        assert 0.0 <= m["crank_angle_deg"] < 360.0
        assert m["crank_angle_deg"] == pytest.approx(math.degrees(sub.drive.offset) % 360.0)
        assert m["direction"] in ("ccw", "cw") and m["turns_per_input_turn"] > 0.0


def test_a_phase_shift_turns_the_mount_angle_by_that_fraction_of_a_turn(biped_rig):  # noqa: F811
    from mechchar.export.stl import mount_angles

    rig = biped_rig
    before = mount_angles(rig)[0]
    rig.set_phase(0, 0.25, rig.state0)
    try:
        after = mount_angles(rig)[0]
    finally:
        rig.set_phase(0, 0.0, rig.state0)
    sign = 1.0 if before["direction"] == "ccw" else -1.0
    turn = (after["crank_angle_deg"] - before["crank_angle_deg"]) % 360.0
    assert turn == pytest.approx((sign * 90.0 * before["turns_per_input_turn"]) % 360.0)


# --- eslabones como varillas externas ----------------------------------------------------------

ROD = 2.0
ROD_SCALE = 36.0  # el pasador más grueso que pide la varilla exige más escala al bípedo


@pytest.fixture(scope="module")
def rodded(biped_rig):  # noqa: F811
    pytest.importorskip("manifold3d")  # los agujeros ciegos son una resta booleana
    train, axes = plan_input_train(biped_rig, "right")
    kw = fabrication_kwargs(ROD_SCALE, rod_diameter_mm=ROD)
    res = solve_rig_layers(biped_rig, train, axes, n_steps=12, **kw)
    assert res.ok
    return res, build_export(res, scale=ROD_SCALE, rod_diameter_mm=ROD)


def test_fabrication_kwargs_thicken_the_pin_for_a_rod_socket():
    plain = fabrication_kwargs(30.0)
    kw = fabrication_kwargs(30.0, rod_diameter_mm=2.0)
    assert plain["pin_radius"] * 30.0 == pytest.approx(1.5)
    assert kw["pin_radius"] * 30.0 == pytest.approx(2.5)  # 2 mm + 2 × (0,3 + 1,2) de paredes
    assert kw["link_width"] > plain["link_width"]
    with pytest.raises(ValueError):
        fabrication_kwargs(30.0, thickness_mm=1.5, rod_diameter_mm=2.0)  # la varilla no entra
    with pytest.raises(ValueError):
        fabrication_kwargs(30.0, rod_diameter_mm=-1.0)


def test_the_cranks_become_rods_and_the_rest_stay_printed(rodded):
    res, exp = rodded
    assert exp.ok and exp.problems == ()
    names = {r["name"] for r in exp.manifest["rods"]}
    assert names == {"l_leg:crank", "r_leg:crank"}
    assert not names & {p["name"] for p in exp.manifest["pieces"]}  # ya no se imprimen
    assert not names & set(exp.pieces)
    skipped = {s["name"]: s["reason"] for s in exp.manifest["rods_skipped"]}
    assert set(skipped) == {"l_leg:rocker", "r_leg:rocker"}
    assert all("pared" in why for why in skipped.values())  # el balancín va a la pared (M8)


def test_a_rod_runs_axis_to_axis_at_its_layer_and_is_in_the_assembly(rodded):
    res, exp = rodded
    for rod in exp.manifest["rods"]:
        mesh = exp.rods[rod["name"]]
        assert rod["diameter_mm"] == ROD and mesh.is_watertight
        a, b = rod["from"], rod["to"]
        u = np.array([b["x_mm"] - a["x_mm"], b["y_mm"] - a["y_mm"]])
        u /= np.hypot(*u)
        along = mesh.vertices[:, :2] @ u
        assert along.max() - along.min() == pytest.approx(rod["length_mm"], abs=1e-6)
        assert rod["length_mm"] == pytest.approx(
            math.hypot(a["x_mm"] - b["x_mm"], a["y_mm"] - b["y_mm"])
        )
        layer = next(p for p in res.bodies if p.name == rod["name"])
        z0 = res.layer_z[layer.layer] * ROD_SCALE
        assert z0 < rod["z_mm"] < z0 + res.thickness[layer.layer] * ROD_SCALE
    assert exp.assembled.volume > 0.0


def test_the_pin_and_the_axle_get_a_blind_socket_toward_the_rod(rodded):
    _res, exp = rodded
    (axle,) = (a for a in exp.manifest["axles"] if a["sockets"])
    pin = next(p for p in exp.manifest["pins"] if p["sockets"])
    assert len(axle["sockets"]) == 2  # las dos manivelas, en capas distintas
    assert axle["sockets"][0]["z_mm"] != axle["sockets"][1]["z_mm"]
    sk = pin["sockets"][0]
    assert sk["hole_diameter_mm"] == pytest.approx(ROD + 2 * 0.3)
    assert sk["depth_mm"] == pytest.approx(pin["radius_mm"])
    # la varilla mira del pasador al eje y del eje al pasador: sentidos opuestos
    rod = next(r for r in exp.manifest["rods"] if r["name"] == sk["rod"])
    other = next(s for s in axle["sockets"] if s["rod"] == sk["rod"])
    assert (sk["angle_deg"] - other["angle_deg"]) % 360.0 == pytest.approx(180.0)
    # el agujero quita material, y la malla sigue cerrada
    mesh = exp.pins[pin["file"].split("/")[1].removesuffix(".stl")]
    full = math.pi * pin["radius_mm"] ** 2 * pin["length_mm"]
    hole = math.pi * (sk["hole_diameter_mm"] / 2) ** 2 * pin["radius_mm"]
    assert mesh.is_watertight and mesh.volume < full
    assert full - mesh.volume == pytest.approx(hole, rel=0.35)
    assert rod["z_mm"] == pytest.approx(sk["z_mm"])


def test_rods_need_pins_thick_enough_for_the_socket(printable):
    exp = build_export(printable, scale=SCALE, rod_diameter_mm=ROD)  # pasador de 3 mm: no alcanza
    assert exp.manifest["rods"] == [] and len(exp.pieces) == len(printable.problem.bodies)
    reasons = {s["name"]: s["reason"] for s in exp.manifest["rods_skipped"]}
    assert "fino" in reasons["l_leg:crank"] and "pared" in reasons["l_leg:rocker"]


def test_rods_go_into_the_single_piece_too(rodded):
    res, _exp = rodded
    plain = build_export(res, scale=ROD_SCALE, rod_diameter_mm=ROD, single_piece=True)
    assert plain.single is not None and plain.single.volume > 0.0
    base = build_export(res, scale=ROD_SCALE, rod_diameter_mm=ROD)
    rods_vol = sum(m.volume for m in base.rods.values())
    assert plain.single.volume > rods_vol  # las varillas están dentro


def test_no_rods_by_default_and_a_negative_diameter_is_rejected(printable):
    exp = build_export(printable, scale=SCALE)
    assert exp.manifest["rods"] == [] and exp.rods == {} and exp.manifest["rods_skipped"] == []
    with pytest.raises(ValueError):
        build_export(printable, scale=SCALE, rod_diameter_mm=-1.0)


# --- el eje «D»: los engranajes y manivelas giran con su eje ------------------------------------


def _axle_member_piece(exp):
    ax = next(a for a in exp.manifest["axles"] if len(a["members"]) > 1 or a["members"])
    name = ax["members"][0]
    piece = next(p for p in exp.manifest["pieces"] if p["name"] == name)
    return ax, piece["file"].split("/")[1].removesuffix(".stl")


def test_the_d_shaft_is_the_default_and_the_pieces_it_carries_have_the_same_flat(printable):
    d = build_export(printable, scale=SCALE)
    rnd = build_export(printable, scale=SCALE, shaft_key="round")
    ax, label = _axle_member_piece(d)
    assert ax["key"] == "d" and ax["flat_direction_deg"] == 0.0
    assert ax["flat_distance_mm"] == pytest.approx(0.65 * ax["radius_mm"])
    assert next(a for a in rnd.manifest["axles"] if a["name"] == ax["name"])["key"] == "round"
    # el eje D tiene menos material que el redondo; el agujero D, en cambio, quita menos
    key = ax["file"].split("/")[1].removesuffix(".stl")
    assert d.axles[key].volume < rnd.axles[key].volume
    assert d.pieces[label].volume > rnd.pieces[label].volume
    assert d.problems == () and rnd.problems == ()


def test_the_d_hole_keeps_the_wall_of_the_piece_it_goes_through(printable):
    exp = build_export(printable, scale=SCALE)
    assert exp.problems == ()
    for mesh in exp.pieces.values():
        assert mesh.is_watertight


def test_the_shaft_key_is_validated(printable):
    with pytest.raises(ValueError):
        build_export(printable, scale=SCALE, shaft_key="square")


# --- paredes de soporte (paper §6.3) -----------------------------------------------------------


@pytest.fixture(scope="module")
def walled(printable):
    return {
        "none": build_export(printable, scale=SCALE),
        "auto": build_export(printable, scale=SCALE, walls="auto"),
        "both": build_export(printable, scale=SCALE, walls=("bottom", "top")),
    }


def test_there_are_no_walls_by_default(walled):
    exp = walled["none"]
    assert exp.manifest["walls"] == [] and exp.manifest["posts"] == [] and exp.problems == ()
    assert exp.manifest["support"] is None
    assert "pared_inferior" not in exp.pieces


def test_auto_walls_hold_what_they_reach_and_report_the_axle_nobody_reaches(walled):
    exp = walled["auto"]
    (wall,) = exp.manifest["walls"]
    assert wall["side"] == "bottom" and wall["thickness_mm"] == 3.0
    assert set(wall["shafts"]) == {"entrada", "intermedio 1.1", "pivote 1"}
    mesh = exp.pieces["pared_inferior"]
    assert mesh.is_watertight and mesh.bounds[0][2] == pytest.approx(0.0, abs=1e-9)
    # el eje de las piernas no lo alcanza ninguna pared: se informa con las capas que lo tapan
    (problem,) = exp.problems
    assert problem.startswith("l_leg: ninguna pared lo alcanza") and "capas" in problem
    assert not exp.ok and exp.manifest["support"]["unsupported"] == ["l_leg"]


def test_the_shafts_reach_the_outer_face_of_the_wall_and_the_input_sticks_out_of_it(walled):
    exp = walled["auto"]
    (wall,) = exp.manifest["walls"]
    outer = wall["z0_mm"]  # la pared de abajo: su cara de afuera es la de más abajo
    axles = {a["name"]: a for a in exp.manifest["axles"]}
    assert axles["intermedio 1.1"]["z0_mm"] == pytest.approx(outer)
    assert axles["intermedio 1.1"]["wall_sides"] == ["bottom"]
    assert axles["l_leg"]["wall_sides"] == [] and axles["l_leg"]["z0_mm"] > outer
    (pivot,) = (p for p in exp.manifest["pins"] if p["pivot"])
    assert pivot["wall_sides"] == ["bottom"] and "pivote_" in pivot["file"]
    pin_mesh = exp.pins[pivot["file"].split("/")[1].removesuffix(".stl")]
    assert pin_mesh.bounds[0][2] == pytest.approx(outer, abs=1e-6)


def _hole_radius(mesh, x_mm, y_mm, near):
    """Radio del agujero de ``mesh`` centrado en (x, y): distancia media de los vértices de la cara
    de abajo que están cerca del centro (los del borde del agujero)."""
    v = mesh.vertices[abs(mesh.vertices[:, 2] - mesh.bounds[0][2]) < 1e-6][:, :2]
    d = np.hypot(v[:, 0] - x_mm, v[:, 1] - y_mm)
    return float(d[d < near].mean())


def test_the_wall_has_a_loose_hole_for_a_turning_axle_and_a_snug_one_for_a_pivot(walled, printable):
    exp = walled["auto"]
    wall = exp.pieces["pared_inferior"]
    axles = {a["name"]: a for a in exp.manifest["axles"]}
    mid = axles["intermedio 1.1"]  # gira: radio + holgura (0,3 mm)
    assert _hole_radius(wall, mid["x_mm"], mid["y_mm"], 3.0) == pytest.approx(
        mid["radius_mm"] + 0.3, abs=0.02
    )
    (pivot,) = (p for p in exp.manifest["pins"] if p["pivot"])  # fijo: su radio (ajuste 0)
    assert _hole_radius(wall, pivot["x_mm"], pivot["y_mm"], 3.0) == pytest.approx(
        pivot["radius_mm"], abs=0.02
    )
    snug = build_export(printable, scale=SCALE, walls="auto", pivot_fit_mm=0.2)
    wall2 = snug.pieces["pared_inferior"]
    assert _hole_radius(wall2, pivot["x_mm"], pivot["y_mm"], 3.0) == pytest.approx(
        pivot["radius_mm"] + 0.2, abs=0.02
    )


def test_two_walls_get_four_corner_posts_that_pass_through_both(walled):
    exp = walled["both"]
    assert [w["side"] for w in exp.manifest["walls"]] == ["bottom", "top"]
    assert len(exp.manifest["posts"]) == 4 and {"poste_01", "poste_04"} <= set(exp.pins)
    bottom, top = (w["z0_mm"] for w in exp.manifest["walls"])
    for post in exp.manifest["posts"]:
        assert post["length_mm"] == pytest.approx(top + 3.0 - bottom)
    axles = {a["name"]: a for a in exp.manifest["axles"]}
    assert axles["entrada"]["wall_sides"] == ["bottom", "top"]
    # la entrada sobresale 25 mm de la cara de afuera de la pared de arriba
    assert axles["entrada"]["z1_mm"] == pytest.approx(top + 3.0 + 25.0)


def test_walls_go_into_the_assembly_and_the_single_piece(printable, walled):
    plain = walled["none"].assembled.volume
    assert walled["auto"].assembled.volume > plain
    one = build_export(printable, scale=SCALE, walls="auto", single_piece=True)
    base = build_export(printable, scale=SCALE, single_piece=True)
    assert one.single.volume > base.single.volume


def test_the_walls_pass_through_write_export_and_the_plates(walled, tmp_path):
    from mechchar.export.plate import build_plates
    from mechchar.export.stl import write_export

    write_export(walled["both"], tmp_path)
    assert (tmp_path / "piezas" / "pared_inferior.stl").exists()
    assert (tmp_path / "pasadores" / "poste_01.stl").exists()
    assert build_plates(walled["both"], bed_mm=(300.0, 300.0)).plates


@pytest.mark.parametrize(
    "bad",
    [
        {"wall_thickness_mm": 0.0},
        {"wall_margin_mm": -1.0},
        {"post_radius_mm": 0.0},
        {"wall_gap_mm": -0.1},
        {"pivot_fit_mm": -0.1},
        {"walls": "left"},
    ],
)
def test_the_wall_parameters_are_validated(printable, bad):
    with pytest.raises(ValueError):
        build_export(printable, scale=SCALE, **{"walls": "auto", **bad})


def test_a_pivot_of_a_single_piece_becomes_a_pin_with_a_free_end(printable):
    from types import SimpleNamespace

    from mechchar.core.support import Shaft
    from mechchar.export.stl import _with_pivot_pins

    shaft = Shaft("pivote 9", "pivot", 1.5, 2.5, 0.05, ("l_leg:crank",), 0, 0)
    problem, keys = _with_pivot_pins(printable.problem, SimpleNamespace(shafts=[shaft]))
    kind, k = keys["pivote 9"]
    assert kind == "pin" and k == len(printable.problem.pins)
    pin = problem.pins[k]
    assert pin.members == ("l_leg:crank",) and pin.open_end and tuple(pin.path[0]) == (1.5, 2.5)
    # si ya hay un pasador igual, se reusa en vez de repetirlo
    again, keys2 = _with_pivot_pins(problem, SimpleNamespace(shafts=[shaft]))
    assert keys2["pivote 9"] == (kind, k) and len(again.pins) == len(problem.pins)

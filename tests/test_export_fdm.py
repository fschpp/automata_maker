"""Anchos de fabricación, altura de capa, una sola pieza y extremo del eje de entrada (M7)."""

import math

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


@pytest.mark.parametrize("bad", [{"scale": 0.0}, {"scale": 10.0, "pin_diameter_mm": -1.0},
                                 {"scale": 10.0, "clearance_mm": -0.1}])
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
    section = mesh.section(plane_origin=(0, 0, top + (-1.0 if entry["side"] == "top" else 1.0)),
                           plane_normal=(0, 0, 1))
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
        build_export(printable, scale=SCALE, input_end="hex", input_length_mm=5.0,
                     input_end_mm=10.0)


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

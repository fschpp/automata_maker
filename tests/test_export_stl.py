"""Exportación a STL (M7, bundle 1)."""

import json

import numpy as np
import pytest

pytest.importorskip("ortools")
pytest.importorskip("trimesh")

from shapely.geometry import Polygon  # noqa: E402

from mechchar.core.gearlink import plan_rig_train  # noqa: E402
from mechchar.core.layerplan import RigLayers, solve_rig_layers  # noqa: E402
from mechchar.export.stl import build_export, safe_name, write_export  # noqa: E402
from tests.test_layerbuild import chassis, fake_rig  # noqa: E402

PRINTABLE = {"link_width": 0.8, "pin_radius": 0.15}  # eslabón de 8 mm, pasador de 3 mm de diámetro


@pytest.fixture(scope="module")
def res() -> RigLayers:
    rig = fake_rig([(0.0, 0.0), (16.0, 3.0)])
    train, axes = plan_rig_train(rig)
    return solve_rig_layers(rig, train, axes, n_steps=12, **PRINTABLE)


@pytest.fixture(scope="module")
def exp(res):
    return build_export(res)


# --- nombres -----------------------------------------------------------------------------------


def test_safe_name_drops_accents_spaces_and_signs():
    assert safe_name("m0:crank") == "m0_crank"
    assert safe_name("engranaje 1.2") == "engranaje_1_2"
    assert safe_name("Pierna ñandú") == "Pierna_nandu"
    assert safe_name("::") == "pieza"


# --- las piezas --------------------------------------------------------------------------------


def test_there_is_one_watertight_piece_per_body_and_one_pin_per_pin_that_is_not_an_axle(res, exp):
    axle_pins = [a for a in res.problem.axles if a.pin is not None]
    assert len(exp.pieces) == len(res.problem.bodies)
    assert len(exp.pins) == len(res.problem.pins) - len(axle_pins)  # los ejes salen en ``ejes``
    assert len(exp.axles) == len(res.problem.axles)
    assert all(m.is_watertight for m in [*exp.pieces.values(), *exp.pins.values()])
    assert all(m.is_watertight for m in exp.axles.values())
    assert exp.assembled.is_watertight


def test_a_printable_rig_has_no_problems(exp):
    assert exp.ok and exp.problems == ()


def test_pieces_lie_flat_on_z_zero_with_their_thickness_in_mm(res, exp):
    for mesh in exp.pieces.values():
        assert mesh.bounds[0][2] == pytest.approx(0.0)
    by_file = {p["name"]: p for p in exp.manifest["pieces"]}
    for body in res.problem.bodies:
        entry = by_file[body.name]
        name = entry["file"].split("/")[1][:-4]
        z = exp.pieces[name].bounds[:, 2]
        assert z[1] - z[0] == pytest.approx(body.thickness * 10.0)


def test_each_member_gets_a_hole_of_pin_radius_plus_clearance(res):
    body = res.problem.bodies[0]
    pins = [(k, p) for k, p in enumerate(res.problem.pins) if body.name in p.members]
    assert pins
    exp = build_export(res, clearance_mm=0.3)
    entry = next(p for p in exp.manifest["pieces"] if p["name"] == body.name)
    assert sorted(entry["holes"]) == sorted(k for k, _ in pins)
    name = entry["file"].split("/")[1][:-4]
    mesh = exp.pieces[name]
    outline = Polygon(np.asarray(body.shapes[0], dtype=float))
    full = outline.area * 100.0 * body.thickness * 10.0  # mm² · mm = mm³
    removed = sum(np.pi * ((p.radius * 10.0 + 0.3) ** 2) for _, p in pins) * body.thickness * 10.0
    assert mesh.volume == pytest.approx(full - removed, rel=0.03)  # el círculo es un polígono


def test_clearance_makes_the_holes_bigger_and_the_piece_lighter(res):
    tight = build_export(res, clearance_mm=0.0)
    loose = build_export(res, clearance_mm=0.6)
    with_holes = {
        e["file"].split("/")[1][:-4] for e in tight.manifest["pieces"] if e["holes"] or e["axles"]
    }
    assert with_holes
    for name in tight.pieces:
        if name in with_holes:
            assert loose.pieces[name].volume < tight.pieces[name].volume
        else:
            assert loose.pieces[name].volume == pytest.approx(tight.pieces[name].volume)


def test_scale_is_linear_in_the_coordinates_and_cubic_in_the_volume(res):
    a = build_export(res, scale=10.0, clearance_mm=0.0, min_wall_mm=0.01)
    b = build_export(res, scale=20.0, clearance_mm=0.0, min_wall_mm=0.01)
    name = next(iter(a.pieces))
    assert b.pieces[name].volume == pytest.approx(8.0 * a.pieces[name].volume, rel=1e-6)


# --- pasadores y ensamblado --------------------------------------------------------------------


def test_each_pin_crosses_all_the_layers_of_its_members_and_sticks_out(res, exp):
    extra = 1.0  # mm
    joints = [p for k, p in enumerate(res.problem.pins)
              if k not in {a.pin for a in res.problem.axles}]  # fmt: skip
    assert joints
    for entry, pin in zip(exp.manifest["pins"], joints, strict=True):
        z0 = min(b.z0 for b in res.bodies if b.name in pin.members) * 10.0
        z1 = max(b.z1 for b in res.bodies if b.name in pin.members) * 10.0
        assert entry["length_mm"] == pytest.approx(z1 - z0 + 2 * extra)
        mesh = exp.pins[entry["file"].split("/")[1][:-4]]
        assert mesh.bounds[0][2] == pytest.approx(z0 - extra)
        assert mesh.bounds[1][2] == pytest.approx(z1 + extra)


def test_the_assembled_model_keeps_the_layer_heights(res, exp):
    top = max(b.z1 for b in res.bodies) * 10.0
    assert exp.assembled.bounds[1][2] >= top - 1e-6
    assert exp.assembled.bounds[0][2] <= 0.0 + 1e-6


# --- manifiesto y archivos ---------------------------------------------------------------------


def test_the_manifest_lists_the_layers_bottom_up_with_all_the_pieces(res, exp):
    layers = exp.manifest["layers"]
    assert [x["layer"] for x in layers] == list(range(res.plan.n_layers))
    zs = [x["z0_mm"] for x in layers]
    assert zs == sorted(zs)
    listed = sorted(n for x in layers for n in x["pieces"])
    assert listed == sorted(b.name for b in res.problem.bodies)
    assert exp.manifest["total_height_mm"] == pytest.approx(res.total_height * 10.0)


def test_write_export_creates_the_files_and_the_manifest_matches(exp, tmp_path):
    paths = write_export(exp, tmp_path / "salida")
    root = tmp_path / "salida"
    assert (root / "ensamblado.stl").stat().st_size > 0
    man = json.loads((root / "manifiesto.json").read_text(encoding="utf-8"))
    for entry in [*man["pieces"], *man["pins"], *man["axles"]]:
        assert (root / entry["file"]).stat().st_size > 0
    assert len(paths) == len(exp.pieces) + len(exp.pins) + len(exp.axles) + 2
    assert not list(root.glob("*.tmp"))


def test_exported_stl_files_read_back_with_the_same_volume(exp, tmp_path):
    import trimesh

    write_export(exp, tmp_path)
    name, mesh = next(iter(exp.pieces.items()))
    back = trimesh.load(tmp_path / "piezas" / f"{name}.stl")
    assert back.volume == pytest.approx(mesh.volume, rel=1e-4)


# --- lo que no se puede fabricar ---------------------------------------------------------------


def test_default_collision_widths_are_not_printable_and_say_so():
    rig = fake_rig([(0.0, 0.0)])
    res = solve_rig_layers(rig, n_steps=12)  # link_width 0,12 < diámetro del pasador 0,16
    exp = build_export(res)
    assert not exp.ok
    assert any("se sale del contorno" in p for p in exp.problems)
    assert len(exp.pieces) == len(res.problem.bodies)  # igual se exporta, para verlo


def test_a_thin_wall_around_a_hole_is_reported():
    rig = fake_rig([(0.0, 0.0)])
    res = solve_rig_layers(rig, n_steps=12, link_width=0.5, pin_radius=0.15)
    exp = build_export(res, min_wall_mm=1.2)
    assert any("de pared" in p for p in exp.problems)
    assert build_export(res, min_wall_mm=0.1).ok  # con una pared mínima menor cabe


def test_a_fixed_chassis_without_pins_exports_plain_pieces():
    res = solve_rig_layers(fake_rig([], character=chassis()), n_steps=4)
    exp = build_export(res)
    assert exp.ok and len(exp.pieces) == 2
    assert exp.pins == {} and exp.manifest["pins"] == []


# --- validación --------------------------------------------------------------------------------


def test_input_validation(res):
    with pytest.raises(ValueError, match="scale"):
        build_export(res, scale=0.0)
    with pytest.raises(ValueError, match="clearance_mm"):
        build_export(res, clearance_mm=-0.1)
    with pytest.raises(ValueError, match="min_wall_mm"):
        build_export(res, min_wall_mm=-1.0)
    bad = solve_rig_layers(fake_rig([], character=chassis()), n_steps=4, max_layers=1)
    assert not bad.ok
    with pytest.raises(ValueError, match="nada que exportar"):
        build_export(bad)


def test_each_layer_of_the_assembled_model_holds_its_own_pieces(res, exp):
    """A media altura de cada capa el corte del ensamblado es el de las piezas de esa capa."""
    by_file = {e["name"]: e["file"].split("/")[1][:-4] for e in exp.manifest["pieces"]}
    for k, layer in enumerate(exp.manifest["layers"]):
        zmid = layer["z0_mm"] + layer["thickness_mm"] / 2.0
        expected = 0.0
        for name in layer["pieces"]:
            mesh = exp.pieces[by_file[name]]
            expected += mesh.volume / (mesh.bounds[1][2] - mesh.bounds[0][2])
        for entry in exp.manifest["pins"]:
            half = entry["length_mm"] / 2.0
            z0 = min(b.z0 for b in res.bodies if b.name in entry["members"]) * 10.0 - 1.0
            if z0 <= zmid <= z0 + 2 * half:
                expected += np.pi * entry["radius_mm"] ** 2
        section = exp.assembled.section(plane_origin=[0, 0, zmid], plane_normal=[0, 0, 1])
        area = Polygon()  # agujeros y piezas anidadas: la diferencia simétrica da el área real
        for loop in section.discrete:
            area = area.symmetric_difference(Polygon(loop[:, :2]))
        assert area.area == pytest.approx(expected, rel=0.05), k

"""Placas de impresión (M7, bundle 2)."""

import json
import math

import numpy as np
import pytest

pytest.importorskip("ortools")
trimesh = pytest.importorskip("trimesh")

from mechchar.core.gearlink import plan_rig_train  # noqa: E402
from mechchar.core.layerplan import solve_rig_layers  # noqa: E402
from mechchar.export.plate import A1_BED_MM, build_plates, write_plates  # noqa: E402
from mechchar.export.stl import ExportSet, build_export  # noqa: E402
from tests.test_layerbuild import fake_rig  # noqa: E402


@pytest.fixture(scope="module")
def exp() -> ExportSet:
    rig = fake_rig([(0.0, 0.0), (16.0, 3.0)])
    train, axes = plan_rig_train(rig)
    res = solve_rig_layers(rig, train, axes, n_steps=12, link_width=0.8, pin_radius=0.15)
    return build_export(res)


def bar(length: float, width: float, thickness: float = 5.0, angle_deg: float = 0.0):
    """Barra acostada en z = 0, girada ``angle_deg`` en el plano."""
    mesh = trimesh.creation.box(extents=(length, width, thickness))
    mesh.apply_transform(
        trimesh.transformations.rotation_matrix(math.radians(angle_deg), (0.0, 0.0, 1.0))
    )
    mesh.apply_translation((0.0, 0.0, -mesh.bounds[0][2]))
    return mesh


def synthetic(pieces: dict, pins: dict | None = None) -> ExportSet:
    return ExportSet(pieces, pins or {}, trimesh.Trimesh(), {})


def hull(mesh):
    from shapely.geometry import MultiPoint

    return MultiPoint(np.asarray(mesh.vertices)[:, :2]).convex_hull


def items_of(ps):
    return [it for p in ps.plates for it in p.items]


# --- el ejemplo real ---------------------------------------------------------------------------


def test_every_piece_pin_and_axle_is_on_exactly_one_plate(exp):
    ps = build_plates(exp)
    names = sorted(it.name for it in items_of(ps))
    assert names == sorted([*exp.pieces, *exp.pins, *exp.axles])


def test_everything_lies_on_z_zero_inside_the_bed_with_its_margin(exp):
    ps = build_plates(exp, margin_mm=5.0)
    bw, bh = A1_BED_MM
    for p in ps.plates:
        for mesh in p.parts.values():
            lo, hi = mesh.bounds
            assert lo[2] == pytest.approx(0.0, abs=1e-9)
            assert lo[0] >= 5.0 - 1e-6 and lo[1] >= 5.0 - 1e-6
            assert hi[0] <= bw - 5.0 + 1e-6 and hi[1] <= bh - 5.0 + 1e-6


def test_placing_does_not_change_the_volume_of_any_piece(exp):
    ps = build_plates(exp)
    originals = {**exp.pieces, **exp.pins, **exp.axles}
    for p in ps.plates:
        for name, mesh in p.parts.items():
            assert mesh.volume == pytest.approx(originals[name].volume, rel=1e-9)
    assert all(m.is_watertight for p in ps.plates for m in p.parts.values())


def test_pieces_on_a_plate_keep_the_spacing(exp):
    ps = build_plates(exp, spacing_mm=3.0)
    for p in ps.plates:
        shapes = [hull(m) for m in p.parts.values()]
        for i in range(len(shapes)):
            for j in range(i + 1, len(shapes)):
                assert shapes[i].distance(shapes[j]) >= 3.0 - 1e-6


def test_pins_lie_down_along_x(exp):
    ps = build_plates(exp)
    for p in ps.plates:
        for it in p.items:
            if it.kind != "pasador":
                continue
            ext = p.parts[it.name].extents
            assert ext[0] == pytest.approx(22.0, abs=0.1)  # el largo del pasador, sobre X
            assert ext[2] == pytest.approx(3.0, abs=0.1)  # el diámetro, de alto


def test_standing_pins_when_asked(exp):
    ps = build_plates(exp, pins_flat=False)
    pin = next(m for p in ps.plates for n, m in p.parts.items() if n.startswith("pasador"))
    assert pin.extents[2] == pytest.approx(22.0, abs=0.1)


def test_the_large_gears_need_more_than_one_plate_and_a_smaller_bed_needs_more(exp):
    one = build_plates(exp)
    small = build_plates(exp, bed_mm=(160.0, 160.0))
    assert len(one.plates) >= 2  # dos engranajes de 146 mm no entran en una fila de 246 mm
    assert len(small.plates) > len(one.plates)
    assert small.ok  # 146 mm entra en 150 mm útiles


# --- empaquetado con piezas de geometría conocida ---------------------------------------------


def test_a_diagonal_bar_is_turned_to_lie_along_x():
    ps = build_plates(synthetic({"barra": bar(60.0, 10.0, angle_deg=45.0)}), margin_mm=0.0)
    (item,) = items_of(ps)
    assert item.width_mm == pytest.approx(60.0, abs=1e-6)
    assert item.height_mm == pytest.approx(10.0, abs=1e-6)
    ext = ps.plates[0].parts["barra"].extents
    assert ext[0] == pytest.approx(60.0, abs=1e-6) and ext[1] == pytest.approx(10.0, abs=1e-6)


def test_bars_share_a_row_and_start_a_new_one_when_it_is_full():
    pieces = {f"b{i}": bar(40.0, 10.0) for i in range(5)}
    ps = build_plates(synthetic(pieces), bed_mm=(100.0, 100.0), margin_mm=0.0, spacing_mm=2.0)
    assert len(ps.plates) == 1
    rows = sorted({round(it.y_mm, 6) for it in ps.plates[0].items})
    assert rows == [0.0, 12.0, 24.0]  # 2 por fila (40 + 2 + 40 = 82), la tercera fila con 1
    first = [it for it in ps.plates[0].items if it.y_mm == 0.0]
    assert sorted(it.x_mm for it in first) == [0.0, 42.0]


def test_a_piece_too_wide_for_the_bed_in_x_is_turned_90_degrees_if_that_fits():
    ps = build_plates(synthetic({"larga": bar(120.0, 20.0)}), bed_mm=(50.0, 150.0), margin_mm=0.0)
    assert ps.ok
    (item,) = items_of(ps)
    assert item.width_mm == pytest.approx(20.0) and item.height_mm == pytest.approx(120.0)


def test_a_piece_that_does_not_fit_anywhere_is_reported_and_goes_alone():
    pieces = {"enorme": bar(300.0, 40.0), "chica": bar(20.0, 10.0)}
    ps = build_plates(synthetic(pieces), bed_mm=(100.0, 100.0), margin_mm=0.0)
    assert not ps.ok
    assert any("enorme" in p and "no entra" in p for p in ps.problems)
    by_plate = {it.name: p.index for p in ps.plates for it in p.items}
    assert by_plate["enorme"] != by_plate["chica"]  # no comparte placa


def test_items_are_ordered_by_decreasing_height_so_tall_ones_open_the_rows():
    pieces = {"baja": bar(30.0, 5.0), "alta": bar(30.0, 20.0)}
    ps = build_plates(synthetic(pieces), bed_mm=(200.0, 200.0), margin_mm=0.0)
    first = ps.plates[0].items[0]
    assert first.name == "alta" and (first.x_mm, first.y_mm) == (0.0, 0.0)


def test_an_empty_export_gives_no_plates():
    ps = build_plates(synthetic({}))
    assert ps.plates == () and ps.ok


# --- validación -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kwargs",
    [
        {"bed_mm": (0.0, 100.0)},
        {"bed_mm": (100.0, -1.0)},
        {"bed_mm": (float("nan"), 100.0)},
        {"margin_mm": -1.0},
        {"spacing_mm": -0.1},
        {"bed_mm": (10.0, 10.0), "margin_mm": 5.0},
    ],
)
def test_invalid_parameters_raise_value_error(kwargs):
    with pytest.raises(ValueError):
        build_plates(synthetic({"b": bar(5.0, 5.0)}), **kwargs)


# --- los archivos -----------------------------------------------------------------------------


def test_write_plates_creates_the_files_and_the_manifest_matches(exp, tmp_path):
    ps = build_plates(exp)
    paths = write_plates(ps, tmp_path)
    assert len(paths) == len(ps.plates) + 1
    man = json.loads((tmp_path / "placas.json").read_text(encoding="utf-8"))
    assert [p["file"] for p in man["plates"]] == [
        f"placas/placa_{p.index:02d}.stl" for p in ps.plates
    ]
    assert sum(len(p["items"]) for p in man["plates"]) == (
        len(exp.pieces) + len(exp.pins) + len(exp.axles)
    )
    for plate, entry in zip(ps.plates, man["plates"], strict=True):
        back = trimesh.load(tmp_path / entry["file"])
        assert back.volume == pytest.approx(plate.mesh.volume, rel=1e-4)

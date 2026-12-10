"""Impresión de prueba: cuadrilátero con manivela y tira de holguras (M7)."""

import math

import numpy as np
import pytest

pytest.importorskip("ortools")
pytest.importorskip("trimesh")

from mechchar.export.calibration import (  # noqa: E402
    N_STEPS,
    build_test_print,
    check_crank_rocker,
    clearance_strip,
    fourbar_positions,
    fourbar_test,
)
from mechchar.export.plate import build_plates  # noqa: E402
from mechchar.export.stl import write_export  # noqa: E402

LINKS = (15.0, 50.0, 45.0, 50.0)  # manivela, acoplador, balancín, bancada


def test_the_default_links_are_a_crank_rocker_and_bad_ones_are_rejected():
    check_crank_rocker(*LINKS)
    with pytest.raises(ValueError, match="más corto"):
        check_crank_rocker(20.0, 50.0, 45.0, 10.0)
    with pytest.raises(ValueError, match="Grashof"):
        check_crank_rocker(30.0, 40.0, 35.0, 50.0)
    with pytest.raises(ValueError):
        check_crank_rocker(-1.0, 50.0, 45.0, 50.0)


def test_the_four_bar_keeps_its_lengths_and_turns_without_jumping_branches():
    crank, coupler, rocker, frame = LINKS
    prev = None
    for t in np.linspace(0.0, 2.0 * math.pi, N_STEPS, endpoint=False):
        a, c, e, d = fourbar_positions(*LINKS, t)
        assert np.hypot(*(c - a)) == pytest.approx(crank)
        assert np.hypot(*(e - c)) == pytest.approx(coupler)
        assert np.hypot(*(e - d)) == pytest.approx(rocker)
        assert np.hypot(*(d - a)) == pytest.approx(frame)
        if prev is not None:
            assert np.hypot(*(e - prev)) < 12.0  # sin saltar a la otra rama
        prev = e


def test_the_fourbar_test_exports_with_no_warnings_and_a_free_input_axle():
    exp = fourbar_test(layer_height_mm=0.2)
    assert exp.ok and set(exp.pieces) == {"bancada", "manivela", "acoplador", "balancin"}
    assert len(exp.axles) == 1 and len(exp.pins) == 3  # 3 pasadores y el eje en la bancada
    (axle,) = exp.manifest["axles"]
    assert axle["input"] and axle["end"] == "hex" and axle["protrusion_mm"] == 25.0
    layers = {p["name"]: p["layer"] for p in exp.manifest["pieces"]}
    assert layers["bancada"] == 0 and layers["manivela"] != layers["acoplador"]
    assert exp.manifest["n_layers"] == 3 and exp.manifest["total_height_mm"] == pytest.approx(9.0)
    for mesh in exp.pieces.values():
        assert mesh.is_watertight


def test_the_fourbar_test_rejects_links_that_are_not_a_crank_rocker():
    with pytest.raises(ValueError):
        fourbar_test(crank_mm=30.0, coupler_mm=40.0, rocker_mm=35.0, frame_mm=50.0)


def test_the_clearance_strip_has_one_hole_per_clearance_with_the_right_size():
    clearances = (0.1, 0.2, 0.3, 0.4)
    strip, pin, holes = clearance_strip(pin_diameter_mm=3.0, clearances_mm=clearances)
    assert [h["clearance_mm"] for h in holes] == list(clearances)
    for h, c in zip(holes, clearances, strict=True):
        assert h["hole_diameter_mm"] == pytest.approx(3.0 + 2.0 * c)
    assert strip.is_watertight and pin.is_watertight
    assert pin.extents[0] == pytest.approx(3.0, abs=0.05)
    # un agujero por holgura: el casco de la tira tiene tantos huecos (género 4 - cuerpos)
    assert round(1 - strip.euler_number / 2) == len(clearances)


@pytest.mark.parametrize(
    "bad", [(), (0.3, 0.2), (0.1, 0.1), (-0.1, 0.2), (0.1, float("nan"))]
)
def test_the_clearance_strip_validates_its_clearances(bad):
    with pytest.raises(ValueError):
        clearance_strip(clearances_mm=bad)


def test_the_test_print_has_both_and_writes_and_fits_on_a_bed(tmp_path):
    exp = build_test_print()
    strip = exp.manifest["clearance_strip"]
    assert exp.ok and len(strip["holes"]) == 5 and "tira_holguras" in exp.pieces
    assert "pasador_prueba" in exp.pins
    paths = write_export(exp, tmp_path)
    assert (tmp_path / "piezas" / "tira_holguras.stl") in paths
    plates = build_plates(exp)
    assert plates.ok and len(plates.plates) == 1  # todo en una sola cama

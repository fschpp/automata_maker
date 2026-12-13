"""Piezas imprimibles del par de engranajes no circulares."""

import math

import numpy as np
import pytest

pytest.importorskip("trimesh")

from mechchar.cli import main  # noqa: E402
from mechchar.core.noncircular import pair_from_ratio  # noqa: E402
from mechchar.export.noncircular import build_pair_export  # noqa: E402
from mechchar.export.plate import build_plates  # noqa: E402
from mechchar.export.stl import _key_profile, write_export  # noqa: E402


@pytest.fixture(scope="module")
def pair():
    th = 2 * math.pi * np.arange(360) / 360
    return pair_from_ratio(1.0 + 0.3 * np.cos(th), a=40.0, module=1.5, backlash=0.2)


def test_the_pair_export_has_two_gears_with_a_d_hole_and_two_d_shafts(pair):
    exp = build_pair_export(pair)
    assert exp.ok and set(exp.pieces) == {"engranaje_motor", "engranaje_movido"}
    assert set(exp.axles) == {"eje_motor", "eje_movido"}
    for mesh in (*exp.pieces.values(), *exp.axles.values()):
        assert mesh.is_watertight
    m = exp.manifest
    assert m["kind"] == "noncircular_pair" and m["n_teeth"] == pair.n_teeth
    assert m["shaft_key"] == "d" and m["problems"] == []
    assert m["ratio_min"] < 1.0 < m["ratio_max"] and len(m["timing_deg"]) >= 36
    assert m["timing_deg"][0] == [0.0, 0.0]
    # el engranaje gira con su eje: sin agujero redondo, la «D» más la holgura
    keyed = _key_profile(0.0, 0.0, 2.0, True, 0.3).area
    round_ = math.pi * 2.3**2
    solid = exp.pieces["engranaje_motor"]
    from shapely.geometry import Polygon

    full = Polygon(pair.outline1).buffer(0).area * 4.0
    assert full - solid.volume == pytest.approx(keyed * 4.0, rel=0.02)
    assert keyed < round_


def test_a_round_shaft_makes_a_round_hole(pair):
    exp = build_pair_export(pair, shaft_key="round")
    from shapely.geometry import Polygon

    full = Polygon(pair.outline1).buffer(0).area * 4.0
    assert full - exp.pieces["engranaje_motor"].volume == pytest.approx(
        math.pi * (2.0 + 0.3) ** 2 * 4.0, rel=0.02
    )


def test_a_hole_too_big_for_the_root_is_reported(pair):
    exp = build_pair_export(pair, shaft_diameter_mm=40.0)
    assert not exp.ok and any("pared" in p for p in exp.problems)


@pytest.mark.parametrize(
    "bad",
    [{"thickness_mm": 0.0}, {"shaft_diameter_mm": -1.0}, {"clearance_mm": -0.1},
     {"shaft_key": "square"}, {"shaft_extra_mm": 0.0}],
)  # fmt: skip
def test_the_pair_export_validates_its_options(pair, bad):
    with pytest.raises(ValueError):
        build_pair_export(pair, **bad)


def test_the_pair_writes_and_fits_on_a_bed(pair, tmp_path):
    exp = build_pair_export(pair)
    paths = write_export(exp, tmp_path)
    assert (tmp_path / "piezas" / "engranaje_movido.stl") in paths
    assert (tmp_path / "ejes" / "eje_motor.stl").exists()
    assert build_plates(exp).ok


def test_the_cli_writes_a_non_circular_pair(tmp_path, capsys):
    assert main(["--no-circulares", str(tmp_path), "--amplitud", "0.3", "--distancia", "40"]) == 0
    out = capsys.readouterr().out
    assert "dientes de módulo" in out and "razón de velocidades de 0.70 a 1.30" in out
    assert (tmp_path / "manifiesto.json").exists()


def test_the_cli_rejects_a_pair_that_cannot_be_built(tmp_path, capsys):
    assert main(["--no-circulares", str(tmp_path), "--amplitud", "0.9"]) == 2
    assert "No se pudo armar el par" in capsys.readouterr().err
    assert main(["--no-circulares", str(tmp_path), "--distancia", "5"]) == 2

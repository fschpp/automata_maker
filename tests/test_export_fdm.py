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

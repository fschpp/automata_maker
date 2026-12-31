"""De un rig a una carpeta lista para imprimir en un paso (M7/M8)."""

import json
from dataclasses import replace

import pytest

pytest.importorskip("ortools")
pytest.importorskip("trimesh")

from mechchar.export.pipeline import ExportOptions, export_rig  # noqa: E402
from tests.test_export_axles import biped_rig, leg_mechanism  # noqa: E402,F401,F811

# las pruebas de este archivo son de «capas sueltas»; el autómata está en test_automaton.py
CAPAS = ExportOptions(assembly="capas")


def test_the_default_options_export_the_real_biped(biped_rig, tmp_path):  # noqa: F811
    rep = export_rig(biped_rig, tmp_path, CAPAS)
    assert rep.error is None and rep.n_layers == 9 and rep.total_height_mm == pytest.approx(27.0)
    assert rep.n_walls == 1 and rep.n_rods == 0 and rep.n_plates >= 1
    assert (tmp_path / "manifiesto.json").exists() and (tmp_path / "placas").is_dir()
    assert (tmp_path / "piezas" / "pared_inferior.stl").exists()
    assert json.loads((tmp_path / "manifiesto.json").read_text())["n_layers"] == 9
    # el eje de las piernas queda sin pared: se avisa, pero se escribió todo
    assert any("l_leg" in w and "ninguna pared" in w for w in rep.warnings) and not rep.ok
    text = rep.summary()
    assert "27.0 mm" in text and "Para revisar" in text and "1 pared" in text


def test_the_options_reach_the_export(biped_rig, tmp_path):  # noqa: F811
    opts = ExportOptions(
        assembly="capas",
        scale_mm=36.0, rod_diameter_mm=2.0, walls="both", single_piece=True, input_side="left"
    )
    rep = export_rig(biped_rig, tmp_path, opts)
    assert rep.error is None and rep.n_walls == 2 and rep.n_rods >= 2
    assert (tmp_path / "una_pieza.stl").exists()
    assert rep.manifest["scale_mm_per_unit"] == 36.0
    assert any(a["input"] and a["end"] == "hex" for a in rep.manifest["axles"])


def test_without_walls_there_are_none_and_no_free_axle_condition(biped_rig, tmp_path):  # noqa: F811
    rep = export_rig(biped_rig, tmp_path, ExportOptions(assembly="capas", walls=None))
    assert rep.n_walls == 0 and not (tmp_path / "piezas" / "pared_inferior.stl").exists()
    assert rep.warnings == () and rep.ok and "Sin avisos" in rep.summary()


def test_a_scale_that_leaves_no_wall_is_reported_not_raised(biped_rig, tmp_path):  # noqa: F811
    rep = export_rig(biped_rig, tmp_path, replace(CAPAS, scale_mm=20.0, walls=None))
    assert rep.error is None and any("pared" in w for w in rep.warnings)  # pared mínima


def test_a_failure_of_the_design_comes_back_as_an_error(biped_rig, tmp_path):  # noqa: F811
    rep = export_rig(biped_rig, tmp_path, replace(CAPAS, thickness_mm=1.0, rod_diameter_mm=2.0))
    assert rep.error is not None and "varilla" in rep.error
    assert rep.summary().startswith("No se pudo exportar") and rep.n_files == 0 and not rep.ok
    assert not any(tmp_path.iterdir())  # no escribió nada


@pytest.mark.parametrize(
    "bad",
    [
        {"scale_mm": 0.0}, {"pin_diameter_mm": -1.0}, {"clearance_mm": -0.1},
        {"input_side": "up"}, {"walls": "left"}, {"n_steps": 2}, {"rod_diameter_mm": -1.0},
    ],
)  # fmt: skip
def test_the_options_are_validated(bad):
    with pytest.raises(ValueError):
        ExportOptions(**bad)


def test_wall_sides_map_to_the_support_api():
    assert ExportOptions(walls="both").wall_sides() == ("bottom", "top")
    assert ExportOptions(walls="top").wall_sides() == ("top",)
    assert ExportOptions(walls="auto").wall_sides() == "auto"
    assert ExportOptions(assembly="capas", walls=None).wall_sides() is None


def test_the_window_exports_the_real_biped(biped_rig, tmp_path):  # noqa: F811
    from tests import fakegtk

    with fakegtk.installed():
        from mechchar.ui import export_dialog

        win = export_dialog.ExportWindow(None, rig=biped_rig)
        win.start_export(str(tmp_path), threaded=False)
    assert win.last_report.error is None and (tmp_path / "manifiesto.json").exists()
    assert "Exportado en" in win.status.get_text() and not win.busy


def test_a_single_leg_exports_fully_supported_with_no_warnings(leg_mechanism, tmp_path):  # noqa: F811
    from mechchar.core.character import LEG_ATTACH, LEG_MARKER, leg_character
    from mechchar.core.rig import single_rig
    from tests.test_rig import FOUR_BAR

    p, variant = leg_mechanism
    rig = single_rig(leg_character(), FOUR_BAR, p, variant, LEG_ATTACH, LEG_MARKER)
    rep = export_rig(rig, tmp_path, CAPAS)
    # un solo mecanismo: no hay otro acoplador que le tape el eje, así que la pared lo alcanza todo
    assert rep.error is None and rep.warnings == () and rep.ok
    assert rep.n_layers == 5 and rep.n_walls == 1 and rep.total_height_mm == pytest.approx(15.0)
    assert rep.manifest["support"]["unsupported"] == []
    assert (tmp_path / "piezas" / "pared_inferior.stl").exists()


def test_the_window_exports_the_biped_with_a_timed_mechanism(biped_rig, tmp_path):  # noqa: F811
    from tests import fakegtk

    with fakegtk.installed():
        from mechchar.ui import export_dialog

        win = export_dialog.ExportWindow(None, rig=biped_rig)
        assert win.timed.strings[1].startswith("1: ")
        win.timed.set_selected(1)  # la corrección por defecto (40 %) entra en el par
        win.start_export(str(tmp_path), threaded=False)
    rep = win.last_report
    assert rep.error is None, rep.error
    assert rep.n_layers == 9 and (tmp_path / "manifiesto.json").exists()


# --- las opciones se guardan con el proyecto ----------------------------------------------------


def test_the_options_survive_a_json_round_trip():
    import json

    opts = ExportOptions(
        assembly="capas",
        scale_mm=36.0, rod_diameter_mm=2.0, walls="both", timed_mechanism=1,
        timed_speed=(1.2, 1.0, 0.8), timed_strength=0.5, single_piece=True,
    )  # fmt: skip
    back = ExportOptions.from_dict(json.loads(json.dumps(opts.to_dict())))
    assert back == opts
    assert ExportOptions.from_dict(ExportOptions().to_dict()) == ExportOptions()


def test_from_dict_ignores_unknown_keys_and_rejects_bad_values():
    assert ExportOptions.from_dict({"scale_mm": 40.0, "de_una_version_nueva": 1}).scale_mm == 40.0
    assert ExportOptions.from_dict({}) == ExportOptions()
    for bad in ({"scale_mm": -1.0}, {"walls": "left"}, {"scale_mm": "mucho"}, [], None):
        with pytest.raises(ValueError):
            ExportOptions.from_dict(bad)


# --- capas sin escribir archivos (vista 3D) ------------------------------------------------------


def test_the_layers_are_the_ones_the_export_writes(biped_rig, tmp_path):  # noqa: F811
    from mechchar.export.pipeline import solve_export_layers

    res = solve_export_layers(biped_rig, CAPAS)
    rep = export_rig(biped_rig, tmp_path, CAPAS)
    assert res.ok and res.plan.n_layers == rep.n_layers == 9
    assert len(res.bodies) == len(res.problem.bodies) > 0
    assert solve_export_layers(biped_rig, CAPAS).plan.n_layers == 9  # opciones explícitas


def test_computing_the_layers_writes_nothing(biped_rig, tmp_path, monkeypatch):  # noqa: F811
    from mechchar.export.pipeline import solve_export_layers

    monkeypatch.chdir(tmp_path)
    solve_export_layers(biped_rig, CAPAS)
    assert list(tmp_path.iterdir()) == []


def test_the_layers_follow_the_options_like_the_export_does(biped_rig, tmp_path):  # noqa: F811
    from mechchar.export.pipeline import solve_export_layers

    for opts in (
        ExportOptions(assembly="capas", input_side="left"),
        ExportOptions(assembly="capas", timed_mechanism=0, timed_strength=0.4),
        ExportOptions(assembly="capas", thickness_mm=2.0, scale_mm=36.0),
    ):
        res = solve_export_layers(biped_rig, opts)
        rep = export_rig(biped_rig, tmp_path / str(abs(hash(opts))), opts)
        assert rep.error is None, rep.error
        assert res.ok and res.plan.n_layers == rep.n_layers


def test_asking_for_walls_changes_the_problem_the_same_way_as_in_the_export(biped_rig):  # noqa: F811
    from mechchar.export.pipeline import solve_export_layers

    plain = solve_export_layers(biped_rig, CAPAS)
    strict = solve_export_layers(biped_rig, replace(CAPAS, free_axles=True))
    assert not any(p.open_end for p in plain.problem.pins if len(p.members) > 1)
    assert sum(p.open_end for p in strict.problem.pins) > sum(
        p.open_end for p in plain.problem.pins
    )


def test_a_timed_mechanism_that_does_not_exist_is_a_value_error(biped_rig):  # noqa: F811
    from mechchar.export.pipeline import solve_export_layers

    with pytest.raises((ValueError, IndexError)):
        solve_export_layers(biped_rig, ExportOptions(assembly="capas", timed_mechanism=9))


def test_a_missing_layer_dependency_is_still_reported_by_the_export(
    biped_rig,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    import sys

    monkeypatch.setitem(sys.modules, "mechchar.core.layerplan", None)  # el import falla
    rep = export_rig(biped_rig, tmp_path, CAPAS)
    assert rep.error is not None and "dependencias" in rep.error


def _signature(res):
    """Dónde cae cada pieza (centro de su contorno en el primer paso)."""
    return {
        b.name: tuple(round(float(v), 6) for v in b.shapes[0].mean(axis=0))
        for b in res.problem.bodies
    }


def test_the_input_side_moves_the_input_gears(biped_rig):  # noqa: F811
    from mechchar.export.pipeline import solve_export_layers

    right = _signature(solve_export_layers(biped_rig, replace(CAPAS, input_side="right")))
    left = _signature(solve_export_layers(biped_rig, replace(CAPAS, input_side="left")))
    assert right.keys() == left.keys() and right != left


def test_the_timed_mechanism_and_its_strength_reach_the_shapes(biped_rig):  # noqa: F811
    from mechchar.export.pipeline import solve_export_layers

    def shapes(opts):
        res = solve_export_layers(biped_rig, opts)
        return [tuple(float(s.sum()) for s in b.shapes) for b in res.problem.bodies]

    plain = shapes(CAPAS)
    soft = shapes(ExportOptions(assembly="capas", timed_mechanism=0, timed_strength=0.2))
    hard = shapes(ExportOptions(assembly="capas", timed_mechanism=0, timed_strength=0.5))
    assert (
        plain != soft and soft != hard
    )  # la corrección cambia los engranajes, y su fuerza también

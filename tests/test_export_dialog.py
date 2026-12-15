"""La ventana «Exportar para imprimir» ejecutada contra un GTK de mentira (M7).

No prueba cómo se ve (eso es de probarla con GTK de verdad): prueba que el código de la ventana
se construye, que los controles llegan a ``ExportOptions`` y que exportar deja el resultado en
pantalla y vuelve a habilitar el botón."""

import pytest

from mechchar.export.pipeline import ExportOptions, ExportReport
from tests import fakegtk


@pytest.fixture
def win_mod():
    with fakegtk.installed():
        from mechchar.ui import export_dialog

        yield export_dialog


def test_the_controls_start_with_the_default_options(win_mod):
    win = win_mod.ExportWindow(None, rig=object(), input_side="left")
    # la ventana propone corregir el 40 % (solo cuenta si se elige un mecanismo)
    assert win.options() == ExportOptions(input_side="left", timed_strength=0.4)
    assert win.export_button.get_sensitive() and not win.busy


def test_every_control_reaches_the_options(win_mod):
    win = win_mod.ExportWindow(None, rig=object())
    win.scale.set_value(36.0)
    win.pin.set_value(5.0)
    win.thickness.set_value(4.0)
    win.clearance.set_value(0.2)
    win.layer_height.set_value(0.1)
    win.rod.set_value(2.0)
    win.walls.set_selected(4)
    win.hex_end.set_active(False)
    win.keyed.set_active(False)
    win.single.set_active(True)
    assert win.options() == ExportOptions(
        scale_mm=36.0, pin_diameter_mm=5.0, thickness_mm=4.0, clearance_mm=0.2,
        layer_height_mm=0.1, rod_diameter_mm=2.0, walls="both", input_end="round",
        shaft_key="round", single_piece=True, timed_strength=0.4,
    )  # fmt: skip
    win.walls.set_selected(0)
    assert win.options().walls is None


def test_clicking_export_asks_for_the_folder_only_with_valid_options(win_mod):
    win = win_mod.ExportWindow(None, rig=object())
    asked = []
    win._choose_folder = lambda: asked.append(True)
    win.export_button.emit("clicked")
    assert asked == [True]
    win.input_side = "up"  # un estado que no vale
    win.export_button.emit("clicked")
    assert asked == [True] and "Opciones que no valen" in win.status.get_text()


def test_exporting_shows_the_report_and_frees_the_button(win_mod, monkeypatch):
    calls = []

    def fake_export(rig, folder, options):
        calls.append((rig, folder, options))
        assert win.busy and not win.export_button.get_sensitive()  # mientras trabaja
        return ExportReport(folder, n_files=7, n_plates=1, n_layers=3, total_height_mm=9.0)

    monkeypatch.setattr(win_mod, "export_rig", fake_export)
    rig = object()
    win = win_mod.ExportWindow(None, rig=rig)
    win.start_export("/tmp/salida", threaded=False)
    assert calls == [(rig, "/tmp/salida", win.options())]
    assert not win.busy and win.export_button.get_sensitive()
    assert win.last_report.n_files == 7 and "7 archivos" in win.status.get_text()


def test_an_error_is_shown_and_a_second_export_is_ignored_while_busy(win_mod, monkeypatch):
    monkeypatch.setattr(
        win_mod, "export_rig", lambda rig, folder, options: ExportReport(folder, error="falló")
    )
    win = win_mod.ExportWindow(None, rig=object())
    win.start_export("/tmp/x", threaded=False)
    assert win.status.get_text() == "No se pudo exportar: falló"
    win.busy = True
    win.status.set_text("igual")
    win.start_export("/tmp/y", threaded=False)
    assert win.status.get_text() == "igual"  # no hizo nada


class _Sub:
    def __init__(self, name):
        self.name = name


class _Rig:
    subs = (_Sub("l_leg"), _Sub("r_leg"))


def test_the_dropdown_lists_the_mechanisms_of_the_rig_and_starts_without_timing(win_mod):
    win = win_mod.ExportWindow(None, rig=_Rig())
    assert win.timed.strings == [win_mod.NO_TIMING, "1: l_leg", "2: r_leg"]
    assert win.options().timed_mechanism is None
    assert not win.strength.get_sensitive()  # sin mecanismo elegido, la corrección no cuenta
    # un rig sin mecanismos (o sin ``subs``) solo ofrece «ninguno»
    assert win_mod.ExportWindow(None, rig=object()).timed.strings == [win_mod.NO_TIMING]


def test_choosing_a_mechanism_turns_on_the_correction_and_reaches_the_options(win_mod):
    win = win_mod.ExportWindow(None, rig=_Rig())
    win.timed.set_selected(2)
    assert win.strength.get_sensitive()
    assert win.strength.get_value() == win_mod.TIMED_STRENGTH_PERCENT
    opts = win.options()
    assert opts.timed_mechanism == 1 and opts.timed_strength == pytest.approx(0.4)
    win.strength.set_value(60.0)
    assert win.options().timed_strength == pytest.approx(0.6)
    win.timed.set_selected(0)
    assert not win.strength.get_sensitive() and win.options().timed_mechanism is None


def test_timing_without_an_own_input_axis_is_refused_before_asking_for_the_folder(win_mod):
    win = win_mod.ExportWindow(None, rig=_Rig(), input_side=None)
    win.timed.set_selected(1)
    asked = []
    win._choose_folder = lambda: asked.append(True)
    win.export_button.emit("clicked")
    assert asked == [] and "eje de entrada" in win.status.get_text()
    win.timed.set_selected(0)  # sin temporizar, un rig sin eje de entrada propio vale
    win.export_button.emit("clicked")
    assert asked == [True]


def test_the_window_opens_with_the_saved_options_and_reports_the_ones_it_uses(win_mod, monkeypatch):
    saved = ExportOptions(
        scale_mm=36.0, thickness_mm=4.0, walls="both", single_piece=True, rod_diameter_mm=2.0,
        timed_mechanism=1, timed_strength=0.6, input_side="left",
    )  # fmt: skip
    seen = []
    monkeypatch.setattr(
        win_mod, "export_rig", lambda rig, folder, options: ExportReport(folder, n_files=1)
    )
    win = win_mod.ExportWindow(
        None, rig=_Rig(), input_side="right", options=saved, on_options=seen.append
    )
    opts = win.options()
    # los controles muestran lo guardado; el lado de la entrada lo manda la ventana principal
    assert opts == ExportOptions(**{**saved.to_dict(), "input_side": "right"})
    assert win.timed.get_selected() == 2 and win.strength.get_sensitive()
    assert win.strength.get_value() == 60.0
    win.scale.set_value(30.0)
    win.start_export("/tmp/x", threaded=False)
    assert seen == [win.options()] and seen[0].scale_mm == 30.0


def test_a_saved_mechanism_that_the_rig_no_longer_has_falls_back_to_none(win_mod):
    win = win_mod.ExportWindow(None, rig=_Rig(), options=ExportOptions(timed_mechanism=7))
    assert win.timed.get_selected() == 0 and win.options().timed_mechanism is None

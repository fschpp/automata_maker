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
    assert win.options() == ExportOptions(input_side="left")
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
        shaft_key="round", single_piece=True,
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

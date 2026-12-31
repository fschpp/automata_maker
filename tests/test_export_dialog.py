"""La ventana «Exportar para imprimir» ejecutada contra un GTK de mentira (M7).

No prueba cómo se ve (eso es de probarla con GTK de verdad): prueba que el código de la ventana
se construye, que los controles llegan a ``ExportOptions`` y que exportar deja el resultado en
pantalla y vuelve a habilitar el botón."""

import math
from dataclasses import replace

import numpy as np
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
    # (el bípedo se propone como «capas sueltas»)
    assert opts == ExportOptions(
        **{**saved.to_dict(), "input_side": "right", "assembly": "capas"}
    )
    assert win.timed.get_selected() == 2 and win.strength.get_sensitive()
    assert win.strength.get_value() == 60.0
    win.scale.set_value(30.0)
    win.start_export("/tmp/x", threaded=False)
    # lo que se guarda conserva la elección de armado que había
    assert seen[0].assembly == "automata" and seen[0].scale_mm == 30.0
    assert seen == [replace(win.options(), assembly="automata")]


class _OneRig:
    subs = (_Sub("leg"),)


def test_a_single_mechanism_defaults_to_the_automaton_and_disables_what_it_ignores(win_mod):
    win = win_mod.ExportWindow(None, rig=_OneRig())
    assert win.options().assembly == "automata"
    assert not win.walls.get_sensitive() and not win.rod.get_sensitive()
    win.assembly.set_selected(1)
    win._update_assembly_state()
    assert win.options().assembly == "capas"
    assert win.walls.get_sensitive() and win.rod.get_sensitive()


def test_a_saved_mechanism_that_the_rig_no_longer_has_falls_back_to_none(win_mod):
    win = win_mod.ExportWindow(None, rig=_Rig(), options=ExportOptions(timed_mechanism=7))
    assert win.timed.get_selected() == 0 and win.options().timed_mechanism is None


# ---- perfil de velocidad --------------------------------------------------------------------


def _circle(m=360):
    a = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False)
    return np.column_stack([np.cos(a), np.sin(a)])


class _Rec:
    def __init__(self):
        self.calls = []

    def __getattr__(self, name):
        return lambda *a: self.calls.append((name, *a))


@pytest.fixture
def circle_win(win_mod, monkeypatch):
    """Una ventana con un rig de dos mecanismos cuya curva es un círculo."""
    monkeypatch.setattr(win_mod, "marker_curve", lambda rig, k: _circle())
    return win_mod.ExportWindow(None, rig=_Rig())


def _drag(win, node, value):
    """Arrastra el nodo ``node`` hasta la altura de ``value``, como lo haría el gesto."""
    x, y = win.speed.node_xy(node, *win.speed_area.size)
    win._on_speed_drag_begin(None, x, y)
    win._on_speed_drag_update(None, 12.0, win.speed.v_to_y(value, win.speed_area.size[1]) - y)
    win._on_speed_drag_end(None, 12.0, 0.0)


def test_the_speed_controls_need_a_mechanism(win_mod):
    win = win_mod.ExportWindow(None, rig=_Rig())
    assert not win.speed_area.get_sensitive() and not win.speed_preset.get_sensitive()
    assert "Elegí un mecanismo" in win.speed_info.get_text()
    assert win.options().timed_speed is None
    win.timed.set_selected(1)
    assert win.speed_area.get_sensitive() and win.speed_preset.get_sensitive()
    win.timed.set_selected(0)
    assert not win.speed_area.get_sensitive() and not win.speed.enabled


def test_choosing_a_mechanism_loads_its_curve_and_shows_the_ratio(circle_win):
    win = circle_win
    win.timed.set_selected(2)
    assert win.speed.curve is not None
    assert "Cociente del par: 1,00 a 1,00" in win.speed_info.get_text()


def test_dragging_a_node_reaches_the_options_and_marks_the_preset_as_custom(circle_win):
    win = circle_win
    win.timed.set_selected(1)
    draws = win.speed_area.draws
    _drag(win, 5, 2.0)
    v = win.options().timed_speed
    assert v is not None and len(v) == 64 and np.mean(v) == pytest.approx(1.0)
    assert win.speed_preset.get_selected() == len(win.speed_preset.strings) - 1  # «Personalizado»
    assert win.speed_area.draws > draws
    assert "Cociente del par" in win.speed_info.get_text()


def test_the_preset_dropdown_sets_and_clears_the_profile(circle_win):
    win = circle_win
    win.timed.set_selected(1)
    win.speed_preset.set_selected(1)  # apoyo y balanceo
    assert win.options().timed_speed is not None and not win.speed.is_flat
    assert win.speed_preset.get_selected() == 1  # la propia selección no se pisa
    win.speed_preset.set_selected(0)  # pareja
    assert win.options().timed_speed is None and win.speed.is_flat


def test_the_correction_strength_updates_the_reported_ratio(circle_win):
    win = circle_win
    win.timed.set_selected(1)
    win.speed_preset.set_selected(1)
    full = win.speed.ratio_range()
    win.strength.set_value(100.0)
    assert win.speed.strength == pytest.approx(1.0)
    assert win.speed.ratio_range() != pytest.approx(full)  # estaba al 40 %
    before = win.speed_info.get_text()
    win.strength.set_value(10.0)
    assert win.speed_info.get_text() != before


def test_a_profile_past_the_limit_is_flagged_in_the_window(circle_win):
    win = circle_win
    win.timed.set_selected(1)
    win.strength.set_value(100.0)
    for k, v in ((4, 4.0), (5, 4.0), (6, 4.0), (7, 4.0)):
        _drag(win, k, v)
    assert "Se pasa" in win.speed_info.get_text()


def test_the_saved_profile_comes_back_in_the_editor(win_mod, monkeypatch):
    monkeypatch.setattr(win_mod, "marker_curve", lambda rig, k: _circle())
    first = win_mod.ExportWindow(None, rig=_Rig())
    first.timed.set_selected(1)
    first.speed_preset.set_selected(1)
    saved = first.options()
    # lo que hace el proyecto: a JSON y de vuelta
    again = ExportOptions.from_dict(saved.to_dict())
    win = win_mod.ExportWindow(None, rig=_Rig(), options=again)
    assert win.speed.preset_index() == 1 and win.speed_preset.get_selected() == 1
    assert win.options().timed_speed == pytest.approx(saved.timed_speed, rel=0.03)
    assert win.timed.get_selected() == 1 and win.speed_area.get_sensitive()


def test_a_curve_that_cannot_be_traced_shows_why_and_does_not_break(win_mod, monkeypatch):
    def boom(rig, k):
        raise ValueError("el mecanismo no cierra su ciclo")

    monkeypatch.setattr(win_mod, "marker_curve", boom)
    win = win_mod.ExportWindow(None, rig=_Rig())
    win.timed.set_selected(1)
    assert win.speed.curve is None
    assert "no cierra su ciclo" in win.speed_info.get_text()


def test_the_speed_area_draws_through_the_window(circle_win):
    win = circle_win
    win.timed.set_selected(1)
    cr = _Rec()
    win._draw_speed(None, cr, 300, 150)
    assert sum(1 for c in cr.calls if c[0] == "arc") == 8


def test_loading_a_profile_close_to_a_preset_does_not_snap_it_to_the_preset(win_mod):
    from mechchar.ui.speed_editor import SpeedEditor

    ref = SpeedEditor()
    ref.apply_preset(1)
    ref.nodes = ref.nodes.copy()
    ref.nodes[3] *= 1.005  # casi el preset, pero no igual
    values = ref.values()
    expected = SpeedEditor()
    expected.set_values(values)
    win = win_mod.ExportWindow(None, rig=_Rig())
    win.speed.set_values(values)
    assert win.speed.nodes == pytest.approx(expected.nodes, rel=1e-9)
    assert win.speed_preset.get_selected() == 1  # el desplegable sí dice «apoyo y balanceo»


def test_the_free_axles_option_survives_the_window(win_mod):
    """El criterio «todos los ejes con pared» viaja por la ventana sin perderse."""
    assert not win_mod.ExportWindow(None, rig=_Rig()).options().free_axles
    on = win_mod.ExportWindow(None, rig=_Rig(), options=ExportOptions(free_axles=True))
    assert on.free_axles.get_active() and on.options().free_axles
    on.free_axles.set_active(False)
    assert not on.options().free_axles
    again = ExportOptions.from_dict(
        win_mod.ExportWindow(None, rig=_Rig(), options=ExportOptions(free_axles=True))
        .options()
        .to_dict()
    )
    assert again.free_axles


def test_the_preview_follows_the_mechanism_and_the_profile(circle_win):
    win = circle_win
    cr = _Rec()
    win._draw_preview(None, cr, 300, 170)
    assert sum(1 for c in cr.calls if c[0] == "arc") == 0  # sin mecanismo: solo el fondo
    win.timed.set_selected(1)
    cr = _Rec()
    win._draw_preview(None, cr, 300, 170)
    assert sum(1 for c in cr.calls if c[0] == "arc") == 48  # 24 sin corrección + 24 con ella
    draws = win.preview_area.draws
    win.speed_preset.set_selected(1)
    assert win.preview_area.draws > draws  # cambiar el perfil la redibuja
    draws = win.preview_area.draws
    _drag(win, 5, 2.0)
    assert win.preview_area.draws > draws  # y arrastrar un nodo también
    draws = win.preview_area.draws
    win.strength.set_value(10.0)
    assert win.preview_area.draws > draws  # y cambiar la corrección


# ---- «Ver capas en 3D» ----------------------------------------------------------------------


class _LayerWin:
    """Una ``LayerWindow`` de mentira que anota cómo la abren."""

    made: list = []

    def __init__(self, app, res):
        self.app, self.res, self.parent, self.shown = app, res, None, False
        _LayerWin.made.append(self)

    def set_transient_for(self, parent):
        self.parent = parent

    def present(self):
        self.shown = True


def _layers(ok=True, problems=(), notes=()):
    from types import SimpleNamespace

    return SimpleNamespace(
        ok=ok, plan=SimpleNamespace(n_layers=3, problems=problems), total_height=4.5, notes=notes
    )


@pytest.fixture
def view_win(win_mod, monkeypatch):
    _LayerWin.made = []
    monkeypatch.setattr(win_mod, "LayerWindow", _LayerWin)
    return win_mod


def test_the_layers_button_opens_the_3d_window_with_the_options_of_the_window(
    view_win, monkeypatch
):
    seen = {}

    def fake_solve(rig, options):
        seen["options"] = options
        seen["button_during"] = win.view_button.get_sensitive()
        seen["busy_during"] = win.busy
        return _layers()

    monkeypatch.setattr(view_win, "solve_export_layers", fake_solve)
    win = view_win.ExportWindow(None, rig="el rig")
    win.free_axles.set_active(True)
    win.start_view(threaded=False)
    assert seen["options"] == win.options() and seen["options"].free_axles
    assert (
        seen["busy_during"] and not seen["button_during"]
    )  # mientras arma, no se aprieta otra vez
    (shown,) = _LayerWin.made
    assert shown.shown and shown.parent is win and shown.res.plan.n_layers == 3
    assert not win.busy and win.view_button.get_sensitive() and win.export_button.get_sensitive()
    assert "3 capas" in win.status.get_text() and "4.50" in win.status.get_text()
    assert win.layer_window is shown


def test_the_notes_of_the_layers_are_shown_in_the_status(view_win, monkeypatch):
    monkeypatch.setattr(
        view_win,
        "solve_export_layers",
        lambda rig, o: _layers(notes=("se resolvió sin el orden z",)),
    )
    win = view_win.ExportWindow(None, rig=object())
    win.start_view(threaded=False)
    assert "se resolvió sin el orden z" in win.status.get_text()


def test_when_there_are_no_possible_layers_it_says_why_and_opens_nothing(view_win, monkeypatch):
    monkeypatch.setattr(
        view_win,
        "solve_export_layers",
        lambda rig, o: _layers(ok=False, problems=("no cabe", "otro")),
    )
    win = view_win.ExportWindow(None, rig=object())
    win.start_view(threaded=False)
    assert win.status.get_text() == "No hay capas posibles: no cabe; otro"
    assert _LayerWin.made == [] and win.layer_window is None
    assert not win.busy and win.view_button.get_sensitive()


@pytest.mark.parametrize("exc", [ValueError("rig malo"), ImportError("falta ortools")])
def test_an_error_arming_the_layers_is_shown_and_the_window_stays_usable(
    view_win, monkeypatch, exc
):
    def boom(rig, options):
        raise exc

    monkeypatch.setattr(view_win, "solve_export_layers", boom)
    win = view_win.ExportWindow(None, rig=object())
    win.start_view(threaded=False)
    assert win.status.get_text() == f"No se pudieron armar las capas: {exc}"
    assert _LayerWin.made == [] and not win.busy
    assert win.view_button.get_sensitive() and win.export_button.get_sensitive()


def test_a_second_request_is_ignored_while_the_window_is_busy(view_win, monkeypatch):
    monkeypatch.setattr(view_win, "solve_export_layers", lambda rig, o: _layers())
    win = view_win.ExportWindow(None, rig=object())
    win.busy = True
    win.status.set_text("igual")
    win.start_view(threaded=False)
    assert win.status.get_text() == "igual" and _LayerWin.made == []


def test_bad_options_are_reported_before_arming_anything(view_win, monkeypatch):
    called = []
    monkeypatch.setattr(
        view_win, "solve_export_layers", lambda rig, o: called.append(o) or _layers()
    )
    win = view_win.ExportWindow(None, rig=object())
    monkeypatch.setattr(win, "options", lambda: (_ for _ in ()).throw(ValueError("mal")))
    win.start_view(threaded=False)
    assert win.status.get_text() == "Opciones que no valen: mal"
    assert called == [] and not win.busy


def test_the_button_click_starts_the_view(view_win, monkeypatch):
    monkeypatch.setattr(view_win, "solve_export_layers", lambda rig, o: _layers())
    win = view_win.ExportWindow(None, rig=object())
    monkeypatch.setattr(win, "start_view", lambda: _LayerWin.made.append("clic"))
    win._on_view_clicked(win.view_button)
    assert _LayerWin.made == ["clic"]


def test_the_3d_window_belongs_to_the_application_of_the_export_window(win_mod, monkeypatch):
    _LayerWin.made = []
    monkeypatch.setattr(win_mod, "LayerWindow", _LayerWin)
    monkeypatch.setattr(win_mod, "solve_export_layers", lambda rig, o: _layers())
    win = win_mod.ExportWindow("la aplicación", rig=object())
    win.start_view(threaded=False)
    assert _LayerWin.made[0].app == "la aplicación"

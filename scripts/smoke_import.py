"""Prueba de humo de «Abrir personaje» con la ventana real: SVG de ejemplo, ajuste, animación,
guardar/abrir, deshacer/rehacer, archivo inválido y exportación.

Uso: GSK_RENDERER=cairo GDK_BACKEND=x11 PYTHONPATH=. xvfb-run -a python3 scripts/smoke_import.py
"""

import sys
import tempfile
from pathlib import Path

import cairo
import gi

gi.require_version("Gtk", "4.0")
from gi.repository import GLib, Gtk

from mechchar.export.pipeline import ExportOptions, export_rig
from mechchar.ui.window import CUSTOM_SCENE, MainWindow

EXAMPLE = Path(__file__).parents[1] / "examples" / "brazo.svg"
TMP = Path(tempfile.mkdtemp())
failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print("OK  " if ok else "MAL ", what)
    if not ok:
        failures.append(what)


def render(win, path: str) -> None:
    surface = cairo.ImageSurface(cairo.FORMAT_RGB24, 900, 600)
    cr = cairo.Context(surface)
    cr.set_source_rgb(1, 1, 1)
    cr.paint()
    win.canvas.viewport.fit_bounds(*win.spec.view, 900, 600)
    win._draw_scene(cr, win.canvas.viewport)
    surface.write_to_png(path)


def on_activate(app) -> None:
    win = MainWindow(app, dbs=[])
    win.present()

    def start() -> None:
        check(win.open_character(str(EXAMPLE)), "abre el SVG de ejemplo")
        item = win.scene_dropdown.get_selected_item().get_string()
        check(item == "Mi personaje", f"escena seleccionada: {item}")
        check(win.advice is not None and win.advice.ok, "el personaje se puede ajustar")
        win._start_fit(None)
        GLib.timeout_add(500, fitted)

    def fitted() -> bool:
        if win.runner.busy:
            return True
        print("    ", win.status.get_text())
        check(win.mech is not None and win.playback is not None, "quedó animado")
        render(win, "/tmp/shot_import.png")
        t = win.playback.t
        GLib.timeout_add(1500, after, t)
        return False

    def after(t: float) -> None:
        check(win.playback.t != t, "la fase avanza")
        report = export_rig(win._export_rig(), TMP / "stl", ExportOptions())
        check(report.error is None, f"exporta {report.n_files} archivos {report.warnings}")
        project = str(TMP / "p.json")
        check(win.save_to(project), "guarda el proyecto")
        win._undo()  # deshace el ajuste
        win._undo()  # y la carga del personaje
        check(win.scene_dropdown.get_selected() == 0, "deshacer vuelve a la curva libre")
        win._redo()
        check(win.scene_dropdown.get_selected() == CUSTOM_SCENE, "rehacer vuelve al personaje")
        bad = TMP / "malo.svg"
        bad.write_text("<svg", encoding="utf-8")
        check(not win.open_character(str(bad)), "rechaza un SVG roto")
        check(win.scene_dropdown.get_selected() == CUSTOM_SCENE, "y deja todo como estaba")
        win.destroy()
        other = MainWindow(app, dbs=[])  # ventana nueva: el personaje sale del proyecto
        other.present()
        check(other.open_from(project), "abre el proyecto en una ventana nueva")
        check(other.custom is not None and other.mech is not None, "con personaje y mecanismo")
        other.scene_dropdown.set_selected(3)
        other.scene_dropdown.set_selected(CUSTOM_SCENE)
        check(other.picker.character.name == "brazo", "cambiar de escena y volver funciona")
        print("FALLAS:", failures or "ninguna")
        app.quit()

    GLib.timeout_add(1500, start)


app = Gtk.Application(application_id="io.github.mechchar.smokeimport")
app.connect("activate", on_activate)
app.run([])
sys.exit(1 if failures else 0)

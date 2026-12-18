"""Prueba de humo de «Exportar…» sin pantalla: arma el bípedo, abre la ventana de exportación,
exporta con las opciones por defecto y otra vez con el mecanismo 1 temporizado, y comprueba los
archivos. Guarda una captura de la ventana en /tmp/shot_export_*.png.

Uso (necesita xvfb y GTK4):
    GSK_RENDERER=cairo GDK_BACKEND=x11 PYTHONPATH=. xvfb-run -a python3 scripts/smoke_export.py
"""

import json
import sys
import tempfile
from pathlib import Path

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import GLib, Gtk

from mechchar.core.rig import MultiRig
from mechchar.ui.window import MainWindow

fail: list[str] = []


def check(cond: bool, msg: str) -> None:
    print(("ok   " if cond else "FALLA"), msg)
    if not cond:
        fail.append(msg)


def snap(win, path: str) -> None:
    w, h = win.get_width(), win.get_height()
    snapshot = Gtk.Snapshot()
    Gtk.WidgetPaintable.new(win).snapshot(snapshot, w, h)
    node = snapshot.to_node()
    if node is None:  # ventana aún sin contenido pintable: se omite la captura
        print("sin captura:", path, w, h)
        return
    win.get_native().get_renderer().render_texture(node, None).save_to_png(path)


def on_activate(app):
    win = MainWindow(app, dbs=[])
    win.present()
    tmp = Path(tempfile.mkdtemp(prefix="smoke_export_"))
    ctx: dict = {}

    def start():
        win.scene_dropdown.set_selected(2)  # Bípedo
        win._start_fit(None)
        GLib.timeout_add(500, wait_fit)
        return False

    def wait_fit():
        if win.runner.busy:
            return True
        check(isinstance(win.mech, MultiRig), f"se armó el bípedo ({win.status.get_text()[:60]})")
        # el botón abre la ventana de exportación con los mecanismos del bípedo
        win._on_open_export(None)
        ex = getattr(win, "_export_window", None)
        check(ex is not None and ex.get_visible(), "el botón «Exportar…» abre la ventana")
        if ex is None:
            return finish()
        ctx["ex"] = ex
        print("mecanismos ofrecidos:", ex.timed.get_model().get_n_items())
        GLib.timeout_add(300, export_default)
        return False

    def export_default():
        ex = ctx["ex"]
        snap(ex, "/tmp/shot_export_0_opciones.png")
        ctx["out1"] = tmp / "por_defecto"
        ex.start_export(str(ctx["out1"]))  # en otro hilo: la ventana tiene que seguir viva
        check(
            ex.busy and not ex.export_button.get_sensitive(), "mientras exporta el botón se apaga"
        )
        GLib.timeout_add(500, wait_export, 1)
        return False

    def wait_export(which):
        ex = ctx["ex"]
        if ex.busy:
            return True
        rep = ex.last_report
        print(ex.status.get_text())
        if which == 2 and rep is not None and rep.error is not None:
            # El ajuste del bípedo prefiere el mecanismo de menor error que se pueda fabricar y
            # con el 5-bar con engranajes los engranajes no circulares no tienen capas posibles:
            # es un resultado válido si la ventana lo dice claro y sigue viva.
            check(
                rep.error.startswith("no hay capas posibles"),
                f"exportación 2: sin capas con el tiempo no circular, y lo dice ({rep.error[:40]})",
            )
            check(
                ex.status.get_text().startswith("No se pudo exportar"),
                "exportación 2: la ventana muestra el motivo",
            )
            check(ex.export_button.get_sensitive(), "exportación 2: el botón vuelve a encenderse")
            snap(ex, "/tmp/shot_export_1_resultado.png")
            return finish()
        check(rep is not None and rep.error is None, f"exportación {which} sin error")
        out = ctx[f"out{which}"]
        man = out / "manifiesto.json"
        check(man.exists(), f"exportación {which}: hay manifiesto.json")
        if man.exists():
            n = json.loads(man.read_text())["n_layers"]
            check(n >= 3, f"exportación {which}: {n} capas")
        check((out / "placas").is_dir(), f"exportación {which}: hay carpeta de placas")
        check(
            ex.export_button.get_sensitive(), f"exportación {which}: el botón vuelve a encenderse"
        )
        if which == 1:
            ex.timed.set_selected(1)  # mecanismo 1 con engranajes no circulares
            check(ex.strength.get_sensitive(), "al elegir mecanismo se habilita la corrección")
            ctx["out2"] = tmp / "temporizado"
            ex.start_export(str(ctx["out2"]))
            GLib.timeout_add(500, wait_export, 2)
            return False
        snap(ex, "/tmp/shot_export_1_resultado.png")
        return finish()

    def finish():
        print("FALLAS:", fail if fail else "ninguna", "| salida en", tmp)
        app.quit()
        sys.exit(1 if fail else 0)

    GLib.timeout_add(2000, start)


app = Gtk.Application(application_id="ar.mechchar.smokeexport")
app.connect("activate", on_activate)
app.run([])

"""Prueba de humo del editor del perfil de velocidad con GTK real (M4/M7).

    GSK_RENDERER=cairo GDK_BACKEND=x11 PYTHONPATH=. xvfb-run -a python3 scripts/smoke_speed.py

Abre la ventana «Exportar para imprimir» con un rig de mentira y una curva circular, arrastra los
nodos del perfil como lo haría el gesto, y dibuja el editor con cairo en /tmp/smoke_speed_*.png.
"""

from __future__ import annotations

import math
import sys

import cairo
import gi
import numpy as np

gi.require_version("Gtk", "4.0")
from gi.repository import GLib, Gtk  # noqa: E402

from mechchar.ui import export_dialog  # noqa: E402

FALLAS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("ok    " if ok else "FALLA ") + what)
    if not ok:
        FALLAS.append(what)


class Sub:
    name = "pierna"


class Rig:
    subs = (Sub(),)


def circle(m: int = 360) -> np.ndarray:
    """Una elipse que la manivela recorre con velocidad desigual (ángulo = φ + 0,5·sen φ)."""
    phi = np.linspace(0.0, 2.0 * math.pi, m, endpoint=False)
    a = phi + 0.5 * np.sin(phi)
    return np.column_stack([1.6 * np.cos(a), np.sin(a)])


def png(win: export_dialog.ExportWindow, path: str, w: int = 440, h: int = 170) -> None:
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    cr = cairo.Context(surf)
    win.speed.draw(cr, float(w), float(h))
    surf.write_to_png(path)


def png_preview(win: export_dialog.ExportWindow, path: str, w: int = 440, h: int = 190) -> None:
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    win.speed.draw_preview(cairo.Context(surf), float(w), float(h))
    surf.write_to_png(path)


def main() -> int:
    export_dialog.marker_curve = lambda rig, k: circle()
    app = Gtk.Application(application_id="ar.mechchar.smoke_speed")

    def on_activate(application: Gtk.Application) -> None:
        win = export_dialog.ExportWindow(application, Rig())
        win.present()

        def step() -> bool:
            try:
                check(not win.speed_area.get_sensitive(), "sin mecanismo, el perfil está apagado")
                win.timed.set_selected(1)
                check(win.speed_area.get_sensitive(), "con un mecanismo, el perfil se enciende")
                w = max(win.speed_area.get_width(), 300)
                h = max(win.speed_area.get_height(), 100)
                print(
                    f"área del perfil: {win.speed_area.get_width()}×{win.speed_area.get_height()}"
                )
                win.speed_preset.set_selected(1)
                check(
                    win.options().timed_speed is not None,
                    "el preset apoyo/balanceo llega a las opciones",
                )
                png(win, "/tmp/smoke_speed_preset.png", w, h)
                pre = win.speed.preview_points()
                check(pre is not None and len(pre) == 24, "la vista previa da 24 posiciones")
                png_preview(win, "/tmp/smoke_preview_preset.png")
                win.strength.set_value(100.0)
                x, y = win.speed.node_xy(6, w, h)
                win._on_speed_drag_begin(None, x, y)
                win._on_speed_drag_update(None, 0.0, win.speed.v_to_y(4.0, h) - y)
                win._on_speed_drag_end(None, 0.0, 0.0)
                check(win.speed.nodes[6] > 3.5, "arrastrar el nodo 6 lo sube")
                check(
                    win.speed_preset.get_selected() == 2,
                    "tras arrastrar, el desplegable dice «Personalizado»",
                )
                print("resumen:", win.speed_info.get_text())
                png(win, "/tmp/smoke_speed_custom.png", w, h)
                png_preview(win, "/tmp/smoke_preview_custom.png")
                win.speed_preset.set_selected(0)  # pareja: el marcador va parejo sobre la curva
                png_preview(win, "/tmp/smoke_preview_flat.png")
                win.speed_area.queue_draw()  # que GTK dibuje de verdad por su cuenta
                GLib.timeout_add(300, finish, win, application)
            except Exception as exc:  # noqa: BLE001
                import traceback

                traceback.print_exc()
                check(False, f"excepción: {exc!r}")
                application.quit()
            return False

        GLib.timeout_add(300, step)

    def finish(win: export_dialog.ExportWindow, application: Gtk.Application) -> bool:
        check(True, "GTK dibujó el área sin errores")
        application.quit()
        return False

    app.connect("activate", on_activate)
    app.run(None)
    print("FALLAS:", FALLAS if FALLAS else "ninguna")
    return 1 if FALLAS else 0


if __name__ == "__main__":
    sys.exit(main())

"""Prueba de humo de «Ver capas en 3D» con GTK real (M6/M8).

    GSK_RENDERER=cairo GDK_BACKEND=x11 PYTHONPATH=. xvfb-run -a python3 scripts/smoke_layers3d.py

Ajusta el bípedo (un par de minutos), abre «Exportar…», pide las capas en otro hilo, maneja los
controles de la ventana nueva y guarda imágenes en /tmp/shot_layers3d_*.png.
"""

from __future__ import annotations

import sys

import cairo
import gi

gi.require_version("Gtk", "4.0")
from gi.repository import GLib, Gtk  # noqa: E402

from mechchar.core.rig import MultiRig  # noqa: E402
from mechchar.ui.window import MainWindow  # noqa: E402

FALLAS: list[str] = []


def check(ok: bool, what: str) -> None:
    print(("ok    " if ok else "FALLA ") + what, flush=True)
    if not ok:
        FALLAS.append(what)


def png(view, path: str, w: int = 640, h: int = 440) -> None:
    surf = cairo.ImageSurface(cairo.FORMAT_ARGB32, w, h)
    view.draw(cairo.Context(surf), float(w), float(h))
    surf.write_to_png(path)


def main() -> int:
    app = Gtk.Application(application_id="ar.mechchar.smoke_layers3d")

    def on_activate(application: Gtk.Application) -> None:
        win = MainWindow(application, dbs=[])
        win.present()
        ctx: dict = {}

        def start() -> bool:
            win.scene_dropdown.set_selected(2)  # Bípedo
            win._start_fit(None)
            GLib.timeout_add(500, wait_fit)
            return False

        def wait_fit() -> bool:
            if win.runner.busy:
                return True
            check(
                isinstance(win.mech, MultiRig), f"se armó el bípedo ({win.status.get_text()[:50]})"
            )
            win._on_open_export(None)
            ex = getattr(win, "_export_window", None)
            check(ex is not None, "se abre «Exportar…»")
            if ex is None:
                return finish()
            ctx["ex"] = ex
            check(ex.view_button.get_sensitive(), "el botón «Ver capas en 3D» está disponible")
            ex.start_view()  # en otro hilo: la ventana tiene que seguir viva
            check(
                ex.busy and not ex.view_button.get_sensitive(), "mientras arma, el botón se apaga"
            )
            GLib.timeout_add(300, wait_view)
            return False

        def wait_view() -> bool:
            ex = ctx["ex"]
            if ex.busy:
                return True
            lw = ex.layer_window
            check(
                lw is not None and lw.get_visible(),
                f"se abrió la ventana 3D ({ex.status.get_text()})",
            )
            if lw is None:
                return finish()
            ctx["lw"] = lw
            GLib.idle_add(drive)
            return False

        def drive() -> bool:
            lw = ctx["lw"]
            v = lw.view
            s = v.scene
            print(f"capas: {s.n_layers}  pasos: {s.n_steps}  piezas: {len(s.prisms)}")
            check(s.n_layers > 1 and len(s.prisms) > 5, "la escena tiene capas y piezas")
            nf = len(v.faces(640, 440))
            check(nf > 50, f"hay caras que dibujar ({nf})")
            png(v, "/tmp/shot_layers3d_0_vista3d.png")

            # girar con el gesto, acercar con la rueda
            az0 = v.camera.azimuth
            lw._on_drag_begin(None, 100.0, 100.0)
            lw._on_drag_update(None, 60.0, 20.0)
            check(v.camera.azimuth != az0, "arrastrar gira la vista")
            z0 = v.camera.zoom
            lw._on_scroll(None, 0.0, -1.0)
            check(v.camera.zoom > z0, "la rueda hacia arriba acerca")
            lw._on_scroll(None, 0.0, 1.0)
            lw._on_home(None)
            lw._on_top(None)
            png(v, "/tmp/shot_layers3d_1_desde_arriba.png")
            lw._on_home(None)

            # paso del ciclo
            lw.step_scale.set_value(6.0)
            check(v.step == 6, "el control del paso cambia el ciclo")
            png(v, "/tmp/shot_layers3d_2_paso6.png")

            # capas visibles
            n = s.n_layers
            lw.layer_scale.set_value(float(max(1, n // 2)))
            check(v.last_layer == max(1, n // 2) - 1, "«hasta la capa» oculta las de arriba")
            png(v, "/tmp/shot_layers3d_3_hasta_la_mitad.png")
            lw.only.set_active(True)
            check(v.only_layer, "«solo esa capa» la deja sola")
            png(v, "/tmp/shot_layers3d_4_solo_una.png")
            lw.only.set_active(False)
            lw.layer_scale.set_value(float(n))
            check(v.last_layer is None, "con todas las capas se ve todo")

            # estirar la altura
            lw.stretch.set_value(4.0)
            check(v.z_scale == 4.0, "estirar la altura")
            png(v, "/tmp/shot_layers3d_5_estirada.png")
            lw.stretch.set_value(1.0)

            # reproducir
            lw.play_button.set_active(True)
            check(lw._playing, "reproducir arranca")
            ctx["step0"] = v.step
            GLib.timeout_add(600, after_play)
            return False

        def after_play() -> bool:
            lw = ctx["lw"]
            moved = lw.view.step != ctx["step0"]
            check(moved, "el ciclo avanza solo al reproducir")
            lw.play_button.set_active(False)
            check(not lw._playing, "y se detiene")
            lw.close()
            return finish()

        def finish() -> bool:
            application.quit()
            return False

        GLib.timeout_add(300, start)

    app.connect("activate", on_activate)
    app.run(None)
    print("FALLAS:", FALLAS if FALLAS else "ninguna")
    return 1 if FALLAS else 0


if __name__ == "__main__":
    sys.exit(main())

"""Prueba de humo del criterio «Todos los ejes con pared» al elegir el mecanismo (GTK real).

    GSK_RENDERER=cairo GDK_BACKEND=x11 PYTHONPATH=. xvfb-run -a python3 scripts/smoke_criterion.py [--fit]

Sin ``--fit`` solo prueba el selector y su vínculo con las opciones de exportación. Con ``--fit``
ajusta además el bípedo con cada criterio (tarda minutos) y compara qué mecanismo se elige.
"""

from __future__ import annotations

import sys
import time
from dataclasses import replace

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import GLib, Gtk  # noqa: E402

from mechchar.export.pipeline import ExportOptions  # noqa: E402
from mechchar.ui.window import CRITERIA, MainWindow  # noqa: E402

FALLAS: list[str] = []
FIT = any(a.startswith("--fit") for a in sys.argv)
SCENE = int(next((a.split("=")[1] for a in sys.argv if a.startswith("--scene=")), "2"))
ONLY = next((a.split("=")[1] for a in sys.argv if a.startswith("--fit=")), "both")


def check(ok: bool, what: str) -> None:
    print(("ok    " if ok else "FALLA ") + what, flush=True)
    if not ok:
        FALLAS.append(what)


def main() -> int:
    app = Gtk.Application(application_id="ar.mechchar.smoke_criterion")

    def on_activate(application: Gtk.Application) -> None:
        win = MainWindow(application, dbs=[])
        win.present()
        steps = iter(
            [lambda: basics(win)]
            + ([lambda: fit_with(win, False)] if FIT and ONLY in ("both", "min") else [])
            + ([lambda: fit_with(win, True)] if FIT and ONLY in ("both", "walls") else [])
        )

        def run_next() -> bool:
            try:
                step = next(steps)
            except StopIteration:
                application.quit()
                return False
            result = step()
            if result is not None:  # el paso espera a que termine el ajuste
                GLib.timeout_add(500, wait, result)
            else:
                GLib.idle_add(run_next)
            return False

        def wait(started: float) -> bool:
            if win.runner.busy:
                return True
            print(
                f"   (ajuste: {time.time() - started:.0f} s)\n   {win.status.get_text()}",
                flush=True,
            )
            check("Ajuste listo" in win.status.get_text(), "el ajuste terminó")
            fit_checks(win)
            GLib.idle_add(run_next)
            return False

        win._smoke_next = run_next  # type: ignore[attr-defined]
        GLib.timeout_add(300, run_next)

    def basics(win: MainWindow) -> None:
        dd = win.criterion_dropdown
        check(
            [t for t, _ in CRITERIA] == ["Menor error", "Todos los ejes con pared"],
            "las dos opciones",
        )
        check(dd.get_selected() == 0 and win.export_options is None, "arranca en «Menor error»")
        dd.set_selected(1)
        check(
            win.export_options is not None and win.export_options.free_axles,
            "elegir paredes lo guarda",
        )
        dd.set_selected(0)
        check(not win.export_options.free_axles, "volver a «Menor error» lo apaga")
        # lo que devuelve la ventana de exportación actualiza el selector, sin pisarlo de vuelta
        win._on_export_options(replace(win.export_options, free_axles=True))
        check(
            dd.get_selected() == 1 and win.export_options.free_axles,
            "la ventana de exportación lo sincroniza",
        )
        win._on_export_options(ExportOptions())
        check(dd.get_selected() == 0, "y también al apagarlo")
        # las opciones del proyecto abierto también
        win.export_options = ExportOptions(free_axles=True)
        win._sync_criterion()
        check(dd.get_selected() == 1, "las opciones cargadas se reflejan")
        dd.set_selected(0)

    def fit_with(win: MainWindow, walls: bool) -> float:
        print(
            f"== ajuste con criterio {'«Todos los ejes con pared»' if walls else '«Menor error»'}",
            flush=True,
        )
        win.criterion_dropdown.set_selected(1 if walls else 0)
        if win.scene_dropdown.get_selected() != SCENE:
            win.scene_dropdown.set_selected(SCENE)
        win._start_fit(None)
        return time.time()

    def fit_checks(win: MainWindow) -> None:
        ch = next(iter(win._choices.values()), None)
        if ch is not None:
            print(
                f"   elegido: {ch.result.family} {ch.result.rms_rel * 100:.2f} %  "
                f"sin_paredes={ch.without_walls} rechazados={len(ch.rejected)}",
                flush=True,
            )

    app.connect("activate", on_activate)
    app.run(None)
    print("FALLAS:", FALLAS if FALLAS else "ninguna")
    return 1 if FALLAS else 0


if __name__ == "__main__":
    sys.exit(main())

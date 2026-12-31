"""Ventana «Exportar para imprimir» (M7): las opciones de fabricación y un botón que arma, en otro
hilo, la carpeta lista para imprimir con ``mechchar.export.pipeline.export_rig``.

La lógica está en ``export/pipeline.py`` (con sus tests); acá solo se arma la ventana.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

import gi

gi.require_version("Gtk", "4.0")
from dataclasses import replace  # noqa: E402

from gi.repository import GLib, Gtk  # noqa: E402

from mechchar.core.noncircular import marker_curve  # noqa: E402
from mechchar.export.pipeline import (  # noqa: E402
    ExportOptions,
    ExportReport,
    export_rig,
    solve_export_layers,
)
from mechchar.ui.layer_dialog import LayerWindow  # noqa: E402
from mechchar.ui.speed_editor import PRESET_NAMES, SpeedEditor  # noqa: E402

WALL_CHOICES: tuple[tuple[str, str | None], ...] = (
    ("Sin paredes de soporte", None),
    ("Paredes automáticas", "auto"),
    ("Solo la de abajo", "bottom"),
    ("Solo la de arriba", "top"),
    ("Abajo y arriba (con postes)", "both"),
)


ASSEMBLY_CHOICES: tuple[tuple[str, str], ...] = (
    ("Autómata armable (soporte, manivela y guía)", "automata"),
    ("Capas sueltas (sin soporte)", "capas"),
)
NO_TIMING = "Ninguno (engranajes redondos)"
TIMED_STRENGTH_PERCENT = 40.0  # lo que suele entrar en el par: corregir todo se pasa del límite


def _spin(lo: float, hi: float, step: float, value: float) -> Gtk.SpinButton:
    spin = Gtk.SpinButton.new_with_range(lo, hi, step)
    spin.set_value(value)
    return spin


class ExportWindow(Gtk.ApplicationWindow):
    def __init__(
        self,
        app: Gtk.Application,
        rig: Any,
        input_side: str | None = "right",
        options: ExportOptions | None = None,
        on_options: Callable[[ExportOptions], None] | None = None,
    ) -> None:
        super().__init__(
            application=app, title="Exportar para imprimir", default_width=480, default_height=800
        )
        self.rig = rig
        self.busy = False
        self.last_report: ExportReport | None = None
        # ``options``: las de la última vez (del proyecto); el lado de la entrada lo manda la
        # ventana principal. ``on_options`` se llama con las que se usaron al exportar.
        d = replace(options if options is not None else ExportOptions(), input_side=input_side)
        if options is None:
            d = replace(d, timed_strength=TIMED_STRENGTH_PERCENT / 100.0)
        self.input_side = input_side
        self.on_options = on_options
        # el bípedo no sale como autómata (las dos piernas se chocan sobre los mismos ejes):
        # se le propone «capas sueltas» sin cambiar lo que queda guardado para los demás
        biped = len(getattr(rig, "subs", ())) > 1
        self._kept_assembly = d.assembly if biped else None
        if biped:
            d = replace(d, assembly="capas")

        self.scale = _spin(5.0, 120.0, 1.0, d.scale_mm)
        self.scale.set_tooltip_text(
            "Milímetros por unidad del dibujo: define el tamaño del personaje"
        )
        self.pin = _spin(1.0, 10.0, 0.5, d.pin_diameter_mm)
        self.thickness = _spin(1.0, 10.0, 0.5, d.thickness_mm)
        self.clearance = _spin(0.0, 1.0, 0.05, d.clearance_mm)
        self.clearance.set_tooltip_text(
            "Holgura radial de cada agujero; la da la tira de la prueba de impresión"
        )
        self.layer_height = _spin(0.0, 0.6, 0.05, d.layer_height_mm)
        self.rod = _spin(0.0, 6.0, 0.25, d.rod_diameter_mm)
        self.rod.set_tooltip_text(
            "0 = eslabones impresos; más de 0 = varillas externas de ese diámetro"
        )
        # engranajes no circulares (§4.3): un mecanismo cuya manivela va con la función de tiempo de
        # un par unido directo al eje de entrada, y qué parte de la corrección se aplica
        subs = getattr(rig, "subs", ())
        self.timed = Gtk.DropDown.new_from_strings(
            [NO_TIMING, *(f"{i + 1}: {getattr(sub, 'name', i)}" for i, sub in enumerate(subs))]
        )
        self.timed.set_tooltip_text(
            "El mecanismo cuya manivela se mueve con engranajes no circulares, para que el "
            "marcador recorra su curva con velocidad pareja. Necesita el eje de entrada propio."
        )
        self.strength = _spin(10.0, 100.0, 5.0, round(d.timed_strength * 100.0))
        self.strength.set_tooltip_text(
            "Qué parte de la corrección se aplica: el par solo admite un cociente de velocidades "
            "de 0,4 a 2,5, y corregirlo todo suele pasarse"
        )
        if d.timed_mechanism is not None and d.timed_mechanism + 1 < len(subs) + 1:
            self.timed.set_selected(d.timed_mechanism + 1)
        self.strength.set_sensitive(int(self.timed.get_selected()) > 0)
        # perfil de velocidad del marcador (solo cuenta con un mecanismo elegido)
        self.speed = SpeedEditor()
        self.speed.strength = d.timed_strength
        self.speed.set_values(d.timed_speed)
        self.speed.on_change = self._on_speed_changed
        self._syncing = False
        self.speed_preset = Gtk.DropDown.new_from_strings(list(PRESET_NAMES))
        self.speed_preset.set_selected(self.speed.preset_index())
        self.speed_preset.connect("notify::selected", self._on_speed_preset)
        self.speed_area = Gtk.DrawingArea()
        self.speed_area.set_content_height(150)
        self.speed_area.set_hexpand(True)
        self.speed_area.set_draw_func(self._draw_speed)
        self.speed_area.set_tooltip_text(
            "Velocidad del marcador a lo largo de su curva (1× = pareja); el arco empieza donde "
            "la manivela está en 0°. Arrastrá los puntos hacia arriba o abajo."
        )
        drag = Gtk.GestureDrag()
        drag.connect("drag-begin", self._on_speed_drag_begin)
        drag.connect("drag-update", self._on_speed_drag_update)
        drag.connect("drag-end", self._on_speed_drag_end)
        self.speed_area.add_controller(drag)
        self.speed_info = Gtk.Label(label="", xalign=0.0, wrap=True)
        self.preview_area = Gtk.DrawingArea()
        self.preview_area.set_content_height(170)
        self.preview_area.set_hexpand(True)
        self.preview_area.set_draw_func(self._draw_preview)
        self.preview_area.set_tooltip_text(
            "Dónde está el marcador cada 1/24 de vuelta del motor: más juntos = más lento. "
            "Círculos huecos: sin engranajes no circulares; llenos: con el perfil y la "
            "corrección elegidos (el rojo es el comienzo de la vuelta)."
        )
        self._drag_origin = (0.0, 0.0)
        self._curve_error = ""
        self.strength.connect("value-changed", self._on_strength_changed)
        grid = Gtk.Grid(column_spacing=8, row_spacing=4)
        rows = (
            ("Escala (mm por unidad)", self.scale),
            ("Diámetro de pasadores y ejes (mm)", self.pin),
            ("Espesor de las piezas (mm)", self.thickness),
            ("Holgura de los agujeros (mm)", self.clearance),
            ("Altura de capa del laminador (mm)", self.layer_height),
            ("Varillas en lugar de eslabones: diámetro (mm)", self.rod),
            ("Engranajes no circulares en el mecanismo", self.timed),
            ("  Corrección aplicada (%)", self.strength),
        )
        for i, (text, widget) in enumerate(rows):
            grid.attach(Gtk.Label(label=text, xalign=0.0), 0, i, 1, 1)
            grid.attach(widget, 1, i, 1, 1)

        speed_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
        for w in (
            Gtk.Label(
                label="Perfil de velocidad del marcador (con engranajes no circulares)", xalign=0.0
            ),
            self.speed_preset,
            self.speed_area,
            self.speed_info,
            Gtk.Label(label="Vista previa del marcador (una vuelta del motor)", xalign=0.0),
            self.preview_area,
        ):
            speed_box.append(w)
        self._update_speed_state()
        self.timed.connect("notify::selected", self._on_timed_changed)

        self.assembly = Gtk.DropDown.new_from_strings([t for t, _ in ASSEMBLY_CHOICES])
        self.assembly.set_selected(
            next(k for k, (_t, v) in enumerate(ASSEMBLY_CHOICES) if v == d.assembly)
        )
        self.assembly.set_tooltip_text(
            "Autómata armable: pared trasera, platina, personaje a la vista, pasadores con "
            "cabeza, manivela, base y guía de armado; la escala sube sola si no caben los ejes. "
            "Capas sueltas: las piezas apiladas, con paredes y varillas opcionales."
        )
        self.walls = Gtk.DropDown.new_from_strings([t for t, _ in WALL_CHOICES])
        self.walls.set_selected(next(k for k, (_t, v) in enumerate(WALL_CHOICES) if v == d.walls))
        self.hex_end = Gtk.CheckButton(label="Extremo hexagonal en el eje de entrada (mandril)")
        self.hex_end.set_active(d.input_end == "hex")
        self.keyed = Gtk.CheckButton(label="Engranajes y manivelas fijos al eje (eje «D»)")
        self.keyed.set_active(d.shaft_key == "d")
        self.single = Gtk.CheckButton(
            label="Además, todo armado en una pieza (impresión en el lugar)"
        )
        self.single.set_active(d.single_piece)
        self.free_axles = Gtk.CheckButton(label="Todos los ejes con un lado libre para una pared")
        self.free_axles.set_tooltip_text(
            "Le pide al armado de capas que ningún eje quede tapado por los dos lados, para que "
            "una pared lo alcance (solo cuenta con paredes). Si el mecanismo no lo permite, se "
            "arma sin esa condición y se avisa qué ejes quedan sin pared."
        )
        self.free_axles.set_active(d.free_axles)

        self.export_button = Gtk.Button(label="Exportar…")
        self.export_button.set_tooltip_text(
            "Elige la carpeta y escribe las piezas, las placas y el manifiesto"
        )
        self.export_button.connect("clicked", self._on_export_clicked)
        self.view_button = Gtk.Button(label="Ver capas en 3D")
        self.view_button.set_tooltip_text(
            "Arma las capas con estas opciones (sin escribir archivos) y las muestra apiladas, "
            "para girarlas y revisarlas antes de exportar."
        )
        self.view_button.connect("clicked", self._on_view_clicked)
        self._app = app
        self.layer_window: Any = None
        self.status = Gtk.Label(
            label="Elegí las opciones y la carpeta donde escribir.", xalign=0.0, wrap=True
        )
        self.status.add_css_class("monospace")
        if biped:
            self.status.set_text(
                "El bípedo todavía no sale como autómata armable (las dos piernas se chocan): "
                "queda elegido «capas sueltas»."
            )

        panel = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=8)
        for margin in ("start", "end", "top", "bottom"):
            getattr(panel, f"set_margin_{margin}")(10)
        self.assembly.connect("notify::selected", lambda *_: self._update_assembly_state())
        self._update_assembly_state()

        for w in (
            self.assembly,
            grid,
            speed_box,
            self.walls,
            self.hex_end,
            self.keyed,
            self.single,
            self.free_axles,
            self.view_button,
            self.export_button,
            self.status,
        ):
            panel.append(w)
        scroller = Gtk.ScrolledWindow()
        scroller.set_child(panel)
        self.set_child(scroller)

    # --- opciones -------------------------------------------------------------------------------
    def options(self) -> ExportOptions:
        """Las opciones que muestran los controles. Lanza ``ValueError`` si alguna no vale."""
        sel = int(self.walls.get_selected())
        timed = int(self.timed.get_selected())
        return ExportOptions(
            scale_mm=self.scale.get_value(),
            pin_diameter_mm=self.pin.get_value(),
            thickness_mm=self.thickness.get_value(),
            clearance_mm=self.clearance.get_value(),
            layer_height_mm=self.layer_height.get_value(),
            rod_diameter_mm=self.rod.get_value(),
            input_side=self.input_side,
            input_end="hex" if self.hex_end.get_active() else "round",
            shaft_key="d" if self.keyed.get_active() else "round",
            walls=WALL_CHOICES[sel][1] if 0 <= sel < len(WALL_CHOICES) else None,
            assembly=ASSEMBLY_CHOICES[int(self.assembly.get_selected())][1],
            single_piece=self.single.get_active(),
            free_axles=self.free_axles.get_active(),
            timed_mechanism=timed - 1 if timed > 0 else None,
            timed_speed=self.speed.values(),
            timed_strength=self.strength.get_value() / 100.0,
        )

    def _on_timed_changed(self, dropdown: Gtk.DropDown, _param: Any) -> None:
        """La corrección y el perfil solo cuentan si hay un mecanismo elegido."""
        self._update_speed_state()
        self._update_assembly_state()

    def _update_assembly_state(self) -> None:
        """Deshabilita lo que el autómata armable no usa. Con engranajes no circulares sale como
        capas sueltas, así que esas opciones vuelven a contar."""
        automaton = (
            ASSEMBLY_CHOICES[int(self.assembly.get_selected())][1] == "automata"
            and int(self.timed.get_selected()) == 0
        )
        for widget in (
            self.walls,
            self.hex_end,
            self.keyed,
            self.single,
            self.free_axles,
            self.rod,
            self.layer_height,
        ):
            widget.set_sensitive(not automaton)

    # --- perfil de velocidad ----------------------------------------------------------------------
    def _update_speed_state(self) -> None:
        """Habilita los controles según haya mecanismo y carga su curva en el editor."""
        sel = int(self.timed.get_selected())
        on = sel > 0
        self.strength.set_sensitive(on)
        self.speed_preset.set_sensitive(on)
        self.speed_area.set_sensitive(on)
        self.speed.enabled = on
        self._curve_error = ""
        curve = None
        if on:
            try:
                curve = marker_curve(self.rig, sel - 1)
            except ValueError as exc:
                self._curve_error = str(exc)
            except AttributeError:
                pass  # un rig sin ciclo que recorrer (no hay curva que mostrar)
        self.speed.set_curve(curve)
        self._refresh_speed()

    def _refresh_speed(self) -> None:
        text = self.speed.summary() if not self._curve_error else self._curve_error
        if int(self.timed.get_selected()) == 0:
            text = "Elegí un mecanismo para editar el perfil y ver el cociente que pide."
        self.speed_info.set_text(text)
        self.speed_area.queue_draw()
        self.preview_area.queue_draw()

    def _on_strength_changed(self, _spin: Gtk.SpinButton) -> None:
        self.speed.strength = self.strength.get_value() / 100.0
        self._refresh_speed()

    def _on_speed_changed(self) -> None:
        """Se movió algún nodo (o se aplicó un preset): redibuja y deja el desplegable al día."""
        self._syncing = True
        try:
            self.speed_preset.set_selected(self.speed.preset_index())
        finally:
            self._syncing = False
        self._refresh_speed()

    def _on_speed_preset(self, dropdown: Gtk.DropDown, _param: Any) -> None:
        if not self._syncing:
            self.speed.apply_preset(int(dropdown.get_selected()))

    def _draw_speed(self, _area: Gtk.DrawingArea, cr: Any, width: int, height: int) -> None:
        self.speed.draw(cr, float(width), float(height))

    def _draw_preview(self, _area: Gtk.DrawingArea, cr: Any, width: int, height: int) -> None:
        self.speed.draw_preview(cr, float(width), float(height))

    def _on_speed_drag_begin(self, gesture: Gtk.GestureDrag, x: float, y: float) -> None:
        self._drag_origin = (x, y)
        area = self.speed_area
        self.speed.drag_begin(x, y, float(area.get_width()), float(area.get_height()))

    def _on_speed_drag_update(self, _g: Gtk.GestureDrag, dx: float, dy: float) -> None:
        ox, oy = self._drag_origin
        self.speed.drag_update(ox + dx, oy + dy)

    def _on_speed_drag_end(self, _g: Gtk.GestureDrag, _dx: float, _dy: float) -> None:
        self.speed.drag_end()

    # --- exportar -------------------------------------------------------------------------------
    def _on_export_clicked(self, _button: Gtk.Button) -> None:
        if self.busy:
            return
        try:
            self.options()
        except ValueError as exc:
            self.status.set_text(f"Opciones que no valen: {exc}")
            return
        self._choose_folder()

    def _choose_folder(self) -> None:
        dialog = Gtk.FileDialog()
        dialog.set_title("Carpeta donde exportar")
        dialog.select_folder(self, None, self._on_folder_chosen)

    def _on_folder_chosen(self, dialog: Gtk.FileDialog, result: Any) -> None:
        try:
            path = dialog.select_folder_finish(result).get_path()
        except GLib.Error:
            return  # canceló
        self.start_export(path)

    def start_export(self, folder: str, threaded: bool = True) -> None:
        """Exporta a ``folder``; con ``threaded`` en otro hilo, para no congelar la ventana."""
        if self.busy:
            return
        try:
            options = self.options()
        except ValueError as exc:
            self.status.set_text(f"Opciones que no valen: {exc}")
            return
        if self.on_options is not None:
            kept = self._kept_assembly
            if kept is not None and options.assembly == "capas":
                options_to_keep = replace(options, assembly=kept)
            else:
                options_to_keep = options
            self.on_options(options_to_keep)
        self.busy = True
        self.export_button.set_sensitive(False)
        self.status.set_text(
            "Exportando… (arma las capas y las piezas; puede tardar unos segundos)"
        )

        def work() -> None:
            report = export_rig(self.rig, folder, options)
            GLib.idle_add(self._on_done, report)

        if threaded:
            threading.Thread(target=work, daemon=True).start()
        else:
            work()

    # --- capas en 3D ------------------------------------------------------------------------------
    def _on_view_clicked(self, _button: Gtk.Button) -> None:
        self.start_view()

    def start_view(self, threaded: bool = True) -> None:
        """Arma las capas con las opciones de la ventana y abre «Capas en 3D»; con ``threaded`` en
        otro hilo para no congelar la ventana."""
        if self.busy:
            return
        try:
            options = self.options()
        except ValueError as exc:
            self.status.set_text(f"Opciones que no valen: {exc}")
            return
        self.busy = True
        self.view_button.set_sensitive(False)
        self.export_button.set_sensitive(False)
        self.status.set_text("Armando las capas… (puede tardar unos segundos)")

        def work() -> None:
            try:
                res, error = solve_export_layers(self.rig, options), None
            except (ValueError, ImportError) as exc:
                res, error = None, str(exc)
            GLib.idle_add(self._on_view_done, res, error)

        if threaded:
            threading.Thread(target=work, daemon=True).start()
        else:
            work()

    def _on_view_done(self, res: Any, error: str | None) -> bool:
        self.busy = False
        self.view_button.set_sensitive(True)
        self.export_button.set_sensitive(True)
        if error is not None:
            self.status.set_text(f"No se pudieron armar las capas: {error}")
        elif not res.ok:
            self.status.set_text("No hay capas posibles: " + "; ".join(res.plan.problems))
        else:
            self.layer_window = LayerWindow(self._app, res)
            self.layer_window.set_transient_for(self)
            self.layer_window.present()
            note = f" ({'; '.join(res.notes)})" if res.notes else ""
            self.status.set_text(
                f"Capas armadas: {res.plan.n_layers} capas, {res.total_height:.2f} de alto{note}."
            )
        return False  # GLib.SOURCE_REMOVE

    def _on_done(self, report: ExportReport) -> bool:
        self.busy = False
        self.last_report = report
        self.export_button.set_sensitive(True)
        self.status.set_text(report.summary())
        return False  # GLib.SOURCE_REMOVE

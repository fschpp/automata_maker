"""Ventana «Capas en 3D» (M6/M8): las piezas del rig apiladas en capas, de solo lectura.

La lógica (cámara orbital, caras, qué capas se ven) está en ``layer_view`` y se prueba sin
pantalla; acá solo están los controles. Arrastrar con el ratón gira la vista y la rueda acerca o
aleja. Se puede recorrer el ciclo (un paso por vez o reproduciéndolo), ver solo hasta cierta
capa o solo una, y estirar la altura para distinguir las capas finas.
"""

from __future__ import annotations

from typing import Any

import gi

gi.require_version("Gtk", "4.0")
from gi.repository import GLib, Gtk  # noqa: E402

from mechchar.ui.layer_view import LayerView  # noqa: E402

PLAY_MS = 70  # cuánto dura cada paso al reproducir el ciclo
MAX_STRETCH = 10.0


class LayerWindow(Gtk.ApplicationWindow):
    def __init__(
        self, app: Gtk.Application | None, layers: Any, title: str = "Capas en 3D"
    ) -> None:
        super().__init__(application=app, title=title, default_width=760, default_height=700)
        self.view = LayerView(layers)
        n_layers, n_steps = self.view.scene.n_layers, self.view.scene.n_steps
        self._playing = False

        self.area = Gtk.DrawingArea()
        self.area.set_content_width(560)
        self.area.set_content_height(440)
        self.area.set_hexpand(True)
        self.area.set_vexpand(True)
        self.area.set_draw_func(self._draw)
        self.area.set_tooltip_text(
            "Arrastrá para girar la vista y usá la rueda para acercar o alejar. Las capas van de "
            "abajo hacia arriba y cada una tiene su color."
        )
        drag = Gtk.GestureDrag()
        drag.connect("drag-begin", self._on_drag_begin)
        drag.connect("drag-update", self._on_drag_update)
        self.area.add_controller(drag)
        scroll = Gtk.EventControllerScroll.new(Gtk.EventControllerScrollFlags.VERTICAL)
        scroll.connect("scroll", self._on_scroll)
        self.area.add_controller(scroll)

        self.step_scale = Gtk.Scale.new_with_range(
            Gtk.Orientation.HORIZONTAL, 0.0, float(max(n_steps - 1, 1)), 1.0
        )
        self.step_scale.set_hexpand(True)
        self.step_scale.set_sensitive(n_steps > 1)
        self.step_scale.connect("value-changed", self._on_step)
        self.play_button = Gtk.ToggleButton(label="Reproducir")
        self.play_button.set_sensitive(n_steps > 1)
        self.play_button.connect("toggled", self._on_play)

        self.layer_scale = Gtk.Scale.new_with_range(
            Gtk.Orientation.HORIZONTAL, 1.0, float(max(n_layers, 2)), 1.0
        )
        self.layer_scale.set_value(float(n_layers))
        self.layer_scale.set_hexpand(True)
        self.layer_scale.set_sensitive(n_layers > 1)
        self.layer_scale.connect("value-changed", self._on_layers)
        self.only = Gtk.CheckButton(label="Solo esa capa")
        self.only.connect("toggled", self._on_layers)

        self.stretch = Gtk.Scale.new_with_range(Gtk.Orientation.HORIZONTAL, 1.0, MAX_STRETCH, 0.5)
        self.stretch.set_value(1.0)
        self.stretch.set_hexpand(True)
        self.stretch.connect("value-changed", self._on_stretch)

        top = Gtk.Button(label="Desde arriba")
        top.connect("clicked", self._on_top)
        home = Gtk.Button(label="Vista en 3D")
        home.connect("clicked", self._on_home)

        grid = Gtk.Grid(column_spacing=8, row_spacing=4)
        rows: tuple[tuple[str, Gtk.Widget, Gtk.Widget | None], ...] = (
            ("Paso del ciclo", self.step_scale, self.play_button),
            ("Mostrar hasta la capa", self.layer_scale, self.only),
            ("Estirar la altura", self.stretch, None),
        )
        for r, (label, scale, extra) in enumerate(rows):
            grid.attach(Gtk.Label(label=label, xalign=0.0), 0, r, 1, 1)
            grid.attach(scale, 1, r, 1, 1)
            if extra is not None:
                grid.attach(extra, 2, r, 1, 1)
        buttons = Gtk.Box(orientation=Gtk.Orientation.HORIZONTAL, spacing=6)
        buttons.append(top)
        buttons.append(home)

        s = self.view.scene
        text = s.describe()
        if s.notes:
            text += "\n\nAvisos:\n" + "\n".join(s.notes)
        legend = Gtk.Label(label=text, xalign=0.0, wrap=True, selectable=True)
        legend.set_margin_top(6)
        box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=6)
        for w in (self.area, grid, buttons, legend):
            box.append(w)
        box.set_margin_top(8)
        box.set_margin_bottom(8)
        box.set_margin_start(8)
        box.set_margin_end(8)
        self.set_child(box)
        self.connect("close-request", self._on_close)

    # --- dibujo y cámara -------------------------------------------------------------------------
    def _draw(self, _area: Gtk.DrawingArea, cr: Any, width: int, height: int) -> None:
        self.view.draw(cr, float(width), float(height))

    def _on_drag_begin(self, _g: Gtk.GestureDrag, _x: float, _y: float) -> None:
        self.view.drag_begin()

    def _on_drag_update(self, _g: Gtk.GestureDrag, dx: float, dy: float) -> None:
        self.view.drag_update(dx, dy)
        self.area.queue_draw()

    def _on_scroll(self, _c: Gtk.EventControllerScroll, _dx: float, dy: float) -> bool:
        self.view.zoom_by(0.9 if dy > 0 else 1.0 / 0.9)  # la rueda hacia abajo aleja
        self.area.queue_draw()
        return True

    def _on_top(self, _b: Gtk.Button) -> None:
        self.view.camera.top_view()
        self.area.queue_draw()

    def _on_home(self, _b: Gtk.Button) -> None:
        self.view.camera.reset()
        self.area.queue_draw()

    # --- qué se ve ------------------------------------------------------------------------------
    def _on_step(self, scale: Gtk.Scale) -> None:
        self.view.set_step(int(round(scale.get_value())))
        self.area.queue_draw()

    def _on_layers(self, *_args: Any) -> None:
        n = self.view.scene.n_layers
        upto = int(round(self.layer_scale.get_value()))
        only = self.only.get_active()
        # con todas las capas y sin «solo esa»: se ve todo; si no, la capa elegida (de 1 a n)
        self.view.last_layer = None if (upto >= n and not only) else upto - 1
        self.view.only_layer = only
        self.area.queue_draw()

    def _on_stretch(self, scale: Gtk.Scale) -> None:
        self.view.z_scale = float(scale.get_value())
        self.area.queue_draw()

    # --- reproducir -----------------------------------------------------------------------------
    def _on_play(self, button: Gtk.ToggleButton) -> None:
        self._playing = button.get_active()
        if self._playing:
            GLib.timeout_add(PLAY_MS, self._tick)

    def _tick(self) -> bool:
        if not self._playing:
            return False
        step = (self.view.step + 1) % self.view.scene.n_steps
        self.step_scale.set_value(float(step))  # su señal actualiza la vista
        return True

    def _on_close(self, _w: Gtk.Window) -> bool:
        self._playing = False  # corta la reproducción
        return False

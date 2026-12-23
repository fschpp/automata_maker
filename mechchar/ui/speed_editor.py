"""Editor del perfil de velocidad de la curva (M4/M7), sin GTK.

El diseñador arrastra ``NODES`` nodos parejos del arco (el arco empieza donde la manivela está
en 0°) y el perfil pasa por ellos con una spline periódica (``speedprofile.from_control_points``).
Solo cuentan las razones entre nodos: la línea de 1 es «velocidad pareja». Con la curva que dibuja
el mecanismo elegido, el editor dice entre qué valores quedaría el cociente φ' del par no circular
y si se pasa de lo que el par admite (``noncircular.MAX_RATIO``).

La ventana de exportación pone un ``Gtk.DrawingArea`` con un ``Gtk.GestureDrag`` y llama a
``draw``, ``drag_begin``, ``drag_update`` y ``drag_end``; todo lo demás vive acá y se prueba sin
pantalla.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.interpolate import CubicSpline

from mechchar.core.noncircular import MAX_RATIO, timing_from_speed_profile
from mechchar.core.speedprofile import (
    SpeedProfile,
    from_control_points,
    stance_swing,
    timing_range,
    uniform,
)

NODES = 8  # nodos de control sobre el arco
SAMPLES = 64  # muestras que se guardan en ``ExportOptions.timed_speed``
V_MIN, V_MAX = 0.25, 4.0  # rango del eje vertical (escala logarítmica)
GRID = (0.25, 0.5, 1.0, 2.0, 4.0)
PREVIEW_STEPS = 24  # posiciones del marcador que muestra la vista previa (una vuelta del motor)
GRAB_PX = 24.0  # un clic a menos de esto (en x) de un nodo lo agarra
MARGIN = (36.0, 10.0, 10.0, 8.0)  # izquierda, derecha, arriba, abajo (px)
FLAT_TOL = 1e-6  # nodos que difieren menos que esto (en razón) son «pareja»

PRESET_NAMES = ("Pareja", "Apoyo y balanceo (60 % de apoyo, balanceo al doble)", "Personalizado")
CUSTOM = len(PRESET_NAMES) - 1


def _preset_nodes(index: int) -> np.ndarray:
    if index == 0:
        return np.ones(NODES)
    prof = stance_swing(duty=0.6, ratio=2.0, softness=0.05)
    return np.array([float(prof.at(k / NODES)) for k in range(NODES)])


class SpeedEditor:
    """Nodos del perfil, la curva del mecanismo y cuánta corrección se aplica."""

    def __init__(self) -> None:
        self.nodes = np.ones(NODES)
        self.curve: np.ndarray | None = None
        self.strength = 1.0
        self.enabled = True
        self.on_change: Callable[[], None] | None = None  # al cambiar algún nodo
        self._grab: int | None = None
        self._size = (1.0, 1.0)

    # --- datos --------------------------------------------------------------------------------
    @property
    def is_flat(self) -> bool:
        return float(np.max(self.nodes) / np.min(self.nodes)) < 1.0 + FLAT_TOL

    def profile(self, n: int = SAMPLES) -> SpeedProfile:
        """El perfil (normalizado a promedio 1) que dan los nodos."""
        if self.is_flat:
            return uniform(max(n, 4))
        return from_control_points(self.nodes, n=n)

    def values(self) -> tuple[float, ...] | None:
        """Lo que va a ``ExportOptions.timed_speed``: ``SAMPLES`` muestras, o ``None`` si el
        perfil es parejo (que el marcador vaya parejo)."""
        return None if self.is_flat else tuple(self.profile(SAMPLES).values)

    def set_values(self, values: tuple[float, ...] | list[float] | None) -> None:
        """Pone los nodos a partir de las muestras guardadas (``None`` = pareja)."""
        if values is None:
            self.nodes = np.ones(NODES)
        else:
            prof = SpeedProfile(tuple(float(v) for v in values))
            self.nodes = np.array([float(prof.at(k / NODES)) for k in range(NODES)])
            self.nodes = np.clip(self.nodes, V_MIN, V_MAX)
        self._changed()

    def apply_preset(self, index: int) -> None:
        """Pone los nodos de un preset (el de «Personalizado» no cambia nada)."""
        if not 0 <= index < CUSTOM:
            return
        self.nodes = _preset_nodes(index)
        self._changed()

    def preset_index(self) -> int:
        """El preset que coincide con los nodos (``CUSTOM`` si ninguno)."""
        for i in range(CUSTOM):
            ref = _preset_nodes(i)
            if np.allclose(self.nodes / self.nodes.mean(), ref / ref.mean(), rtol=1e-2):
                return i
        return CUSTOM

    def set_curve(self, curve: np.ndarray | None) -> None:
        self.curve = None if curve is None else np.asarray(curve, dtype=float)

    def _changed(self) -> None:
        if self.on_change is not None:
            self.on_change()

    # --- el par ---------------------------------------------------------------------------------
    def ratio_range(self) -> tuple[float, float] | None:
        """Mínimo y máximo del cociente φ' con la corrección aplicada (``None`` si no hay curva o
        no se puede calcular: una curva que retrocede también da ``None``)."""
        if self.curve is None:
            return None
        try:
            lo, hi = timing_range(self.curve, self.profile(SAMPLES))
        except ValueError:
            return None
        s = self.strength
        return 1.0 + s * (lo - 1.0), 1.0 + s * (hi - 1.0)

    def fits_the_pair(self) -> bool | None:
        """``True`` si el cociente queda dentro de lo que el par admite, ``False`` si se pasa,
        ``None`` si no se sabe (sin curva)."""
        r = self.ratio_range()
        if r is None:
            return None
        return r[0] >= 1.0 / MAX_RATIO and r[1] <= MAX_RATIO

    def summary(self) -> str:
        if self.curve is None:
            return "Elegí un mecanismo para ver el cociente de velocidades que pide el perfil."
        r = self.ratio_range()
        if r is None:
            return "La curva del mecanismo se detiene o retrocede: no se le puede corregir."
        lo, hi = (f"{x:.2f}".replace(".", ",") for x in r)
        lim = (
            f"{1.0 / MAX_RATIO:.2f}".replace(".", ",")
            + " a "
            + f"{MAX_RATIO:.2f}".replace(".", ",")
        )
        msg = f"Cociente del par: {lo} a {hi} (el par admite {lim})."
        if self.fits_the_pair() is False:
            msg += " Se pasa: bajá la corrección o suavizá el perfil."
        return msg

    # --- geometría ------------------------------------------------------------------------------
    def _plot(self, w: float, h: float) -> tuple[float, float, float, float]:
        left, right, top, bottom = MARGIN
        return left, top, max(w - left - right, 1.0), max(h - top - bottom, 1.0)

    def v_to_y(self, v: float, h: float) -> float:
        _x, top, _pw, ph = self._plot(self._size[0], h)
        v = min(max(v, V_MIN), V_MAX)
        f = (math.log(v) - math.log(V_MIN)) / (math.log(V_MAX) - math.log(V_MIN))
        return top + (1.0 - f) * ph

    def y_to_v(self, y: float, h: float) -> float:
        _x, top, _pw, ph = self._plot(self._size[0], h)
        f = 1.0 - (y - top) / ph
        f = min(max(f, 0.0), 1.0)
        return math.exp(math.log(V_MIN) + f * (math.log(V_MAX) - math.log(V_MIN)))

    def s_to_x(self, s: float, w: float) -> float:
        left, _t, pw, _ph = self._plot(w, self._size[1])
        return left + s * pw

    def node_xy(self, k: int, w: float, h: float) -> tuple[float, float]:
        self._size = (w, h)
        return self.s_to_x(k / NODES, w), self.v_to_y(float(self.nodes[k]), h)

    # --- arrastre -------------------------------------------------------------------------------
    def drag_begin(self, x: float, y: float, w: float, h: float) -> bool:
        """Agarra el nodo cuya columna está más cerca de ``x`` (a menos de ``GRAB_PX``) y lo
        lleva a la altura de ``y``. Devuelve si agarró alguno."""
        self._grab = None
        if not self.enabled:
            return False
        self._size = (w, h)
        xs = [self.s_to_x(k / NODES, w) for k in range(NODES)]
        k = int(np.argmin([abs(x - nx) for nx in xs]))
        if abs(x - xs[k]) > GRAB_PX:
            return False
        self._grab = k
        self._set_node(k, y, h)
        return True

    def drag_update(self, x: float, y: float) -> None:
        if self._grab is not None:
            self._set_node(self._grab, y, self._size[1])

    def drag_end(self) -> None:
        self._grab = None

    def _set_node(self, k: int, y: float, h: float) -> None:
        self.nodes = self.nodes.copy()
        self.nodes[k] = self.y_to_v(y, h)
        self._changed()

    # --- dibujo ---------------------------------------------------------------------------------
    def _raw_curve(self, n: int) -> np.ndarray:
        """La spline de los nodos sin normalizar (para que los puntos queden bajo el cursor)."""
        if self.is_flat:
            return np.full(n, float(self.nodes[0]))
        spline = CubicSpline(
            np.linspace(0.0, 1.0, NODES + 1),
            np.append(self.nodes, self.nodes[0]),
            bc_type="periodic",
        )
        return np.clip(spline(np.linspace(0.0, 1.0, n)), V_MIN, V_MAX)

    def draw(self, cr: Any, w: float, h: float) -> None:
        self._size = (w, h)
        cr.set_source_rgb(0.97, 0.97, 0.97)
        cr.paint()
        left, top, pw, ph = self._plot(w, h)
        # grilla horizontal en 1/4, 1/2, 1, 2, 4
        cr.set_font_size(9.0)
        for g in GRID:
            y = self.v_to_y(g, h)
            cr.set_line_width(1.5 if g == 1.0 else 1.0)
            cr.set_source_rgb(*((0.55, 0.55, 0.55) if g == 1.0 else (0.82, 0.82, 0.82)))
            cr.move_to(left, round(y) + 0.5)
            cr.line_to(left + pw, round(y) + 0.5)
            cr.stroke()
            cr.set_source_rgb(0.35, 0.35, 0.35)
            cr.move_to(4.0, y + 3.0)
            cr.show_text(f"{g:g}×".replace(".", ","))
        # el perfil
        n = 120
        vals = self._raw_curve(n)
        ok = self.fits_the_pair()
        cr.set_line_width(2.0)
        cr.set_source_rgb(*((0.80, 0.20, 0.15) if ok is False else (0.15, 0.40, 0.75)))
        for i, v in enumerate(vals):
            x, y = left + pw * i / (n - 1), self.v_to_y(float(v), h)
            (cr.move_to if i == 0 else cr.line_to)(x, y)
        cr.stroke()
        # los nodos
        for k in range(NODES):
            x, y = self.node_xy(k, w, h)
            cr.set_source_rgb(1.0, 1.0, 1.0)
            cr.arc(x, y, 5.0, 0.0, 2.0 * math.pi)
            cr.fill_preserve()
            cr.set_source_rgb(0.1, 0.1, 0.1)
            cr.set_line_width(1.5)
            cr.stroke()

    # --- vista previa del marcador ----------------------------------------------------------------
    def _at_crank_fraction(self, frac: np.ndarray) -> np.ndarray:
        """Puntos de la curva con la manivela en esa fracción de vuelta (periódica)."""
        assert self.curve is not None
        m = len(self.curve)
        x = (np.asarray(frac, dtype=float) % 1.0) * m
        i = np.floor(x).astype(int) % m
        f = (x - np.floor(x))[:, None]
        return self.curve[i] * (1.0 - f) + self.curve[(i + 1) % m] * f

    def natural_points(self, n: int = PREVIEW_STEPS) -> np.ndarray | None:
        """Dónde está el marcador a ``n`` tiempos parejos sin engranajes no circulares (la manivela
        a ángulos parejos), o ``None`` sin curva."""
        if self.curve is None:
            return None
        return self._at_crank_fraction(np.arange(n) / n)

    def preview_points(self, n: int = PREVIEW_STEPS) -> np.ndarray | None:
        """Dónde está el marcador a ``n`` tiempos parejos de la vuelta del motor con el perfil y
        la corrección elegidos: la manivela va por ``ψ(τ) = ∫φ'``, con ``φ'`` llevado a
        ``1 + fuerza·(φ' − 1)``, y el marcador está en la curva a ese ángulo. ``(n, 2)``, o
        ``None`` sin curva o si la curva se detiene o retrocede."""
        if self.curve is None:
            return None
        try:
            phi = timing_from_speed_profile(self.curve, self.profile(SAMPLES).array(), 360)
        except ValueError:
            return None
        eff = 1.0 + self.strength * (phi - 1.0)  # φ' en los nodos τ = k/len(eff)
        k = len(eff)
        psi = np.concatenate([[0.0], np.cumsum(eff) / k])  # fracción de vuelta en τ = j/k
        tau = np.arange(n) / n * k
        return self._at_crank_fraction(np.interp(tau, np.arange(k + 1), psi))

    def draw_preview(self, cr: Any, w: float, h: float) -> None:
        """La curva del mecanismo con ``PREVIEW_STEPS`` puntos a tiempos parejos: más juntos =
        más lento. Círculos huecos grises: sin corrección; llenos: con ella (el primero, rojo, es
        el comienzo de la vuelta)."""
        cr.set_source_rgb(0.97, 0.97, 0.97)
        cr.paint()
        if self.curve is None:
            return
        pts = self.curve
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        span = np.maximum(hi - lo, 1e-9)
        pad = 14.0
        scale = min((w - 2 * pad) / span[0], (h - 2 * pad) / span[1])
        ox = (w - span[0] * scale) / 2.0
        oy = (h + span[1] * scale) / 2.0  # y hacia arriba, como en el lienzo

        def xy(p: np.ndarray) -> tuple[float, float]:
            return ox + (p[0] - lo[0]) * scale, oy - (p[1] - lo[1]) * scale

        cr.set_line_width(1.5)
        cr.set_source_rgb(0.65, 0.65, 0.65)
        for i, p in enumerate(np.vstack([pts, pts[:1]])):
            (cr.move_to if i == 0 else cr.line_to)(*xy(p))
        cr.stroke()
        nat = self.natural_points()
        if nat is not None:
            cr.set_source_rgb(0.55, 0.55, 0.55)
            cr.set_line_width(1.0)
            for p in nat:
                cr.arc(*xy(p), 2.5, 0.0, 2.0 * math.pi)
                cr.stroke()
        pre = self.preview_points()
        if pre is None:
            return
        for k, p in enumerate(pre):
            cr.set_source_rgb(*((0.85, 0.15, 0.15) if k == 0 else (0.15, 0.40, 0.75)))
            cr.arc(*xy(p), 3.5 if k else 4.5, 0.0, 2.0 * math.pi)
            cr.fill()

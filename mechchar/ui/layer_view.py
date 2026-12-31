"""Vista 3D de solo lectura de las capas de un rig (M6/M8), sin GTK.

Para revisar a ojo lo que arma el solver de capas: cada pieza es un prisma (su contorno en el paso
del ciclo elegido, extruido entre ``z0`` y ``z1``), coloreado por capa, que se mira con una cámara
orbital (se arrastra para girar y se acerca o aleja con la rueda). Se ven todas las capas, hasta
cierta capa o solo una, y se puede estirar la altura para distinguir las capas finas.

El dibujo usa el algoritmo del pintor. Primero ordena por altura (desde arriba, de abajo hacia
arriba; desde abajo, al revés), para que una pared grande no tape lo que tiene encima, y dentro de
una misma altura por distancia. No es un renderizador exacto y puede equivocarse con piezas que se
interpenetran.

La ventana de ``layer_dialog`` pone un ``Gtk.DrawingArea`` con un ``Gtk.GestureDrag`` y llama a
``draw``, ``drag_begin``, ``drag_update`` y ``zoom_by``; todo lo demás vive acá y se prueba sin
pantalla.
"""

from __future__ import annotations

import colorsys
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

ORBIT_RAD_PER_PX = 0.01  # cuánto gira la cámara por píxel que se arrastra
MAX_ELEVATION = math.radians(89.0)
MIN_ZOOM, MAX_ZOOM = 0.2, 20.0
LIGHT = np.array([-0.4, -0.6, 0.7]) / np.linalg.norm([-0.4, -0.6, 0.7])  # fija, en el mundo
HUE_STEP = 0.137  # el matiz cambia así de una capa a la siguiente (≈ razón áurea / 4)


@dataclass(frozen=True)
class Prism:
    """Una pieza: su capa, entre qué alturas va y su contorno (N, 2) en cada paso del ciclo."""

    name: str
    layer: int
    z0: float
    z1: float
    shapes: tuple[np.ndarray, ...]

    def outline(self, step: int) -> np.ndarray:
        """El contorno en el paso ``step`` (las piezas fijas tienen uno solo) en sentido
        antihorario."""
        poly = np.asarray(self.shapes[step % len(self.shapes)], dtype=float)
        x, y = poly[:, 0], poly[:, 1]
        area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
        return poly if area >= 0.0 else poly[::-1]


class LayerScene:
    """Los prismas de un ``RigLayers`` y su caja."""

    def __init__(self, layers: Any) -> None:
        bodies = layers.problem.bodies
        placed = layers.bodies
        self.prisms = tuple(
            Prism(b.name, p.layer, float(p.z0), float(p.z1), tuple(b.shapes))
            for b, p in zip(bodies, placed, strict=True)
        )
        if not self.prisms:
            raise ValueError("no hay piezas que mostrar")
        self.n_layers = int(layers.plan.n_layers)
        self.n_steps = max(len(p.shapes) for p in self.prisms)
        pts = np.vstack([np.asarray(s, dtype=float) for p in self.prisms for s in p.shapes])
        self.lo = np.array([pts[:, 0].min(), pts[:, 1].min(), min(p.z0 for p in self.prisms)])
        self.hi = np.array([pts[:, 0].max(), pts[:, 1].max(), max(p.z1 for p in self.prisms)])
        self.by_layer: tuple[tuple[str, ...], ...] = tuple(
            tuple(names) for names in layers.by_layer()
        )
        self.notes: tuple[str, ...] = tuple(getattr(layers, "notes", ()))

    @property
    def height(self) -> float:
        return float(self.hi[2] - self.lo[2])

    def describe(self) -> str:
        """Qué pieza va en qué capa, de abajo hacia arriba."""
        return "\n".join(
            f"Capa {k + 1}: {', '.join(names) if names else '(vacía)'}"
            for k, names in enumerate(self.by_layer)
        )


class OrbitCamera:
    """Cámara que gira alrededor del centro de la escena: ``azimuth`` y ``elevation`` (radianes;
    90° = mirando desde arriba, como el dibujo plano) y un ``zoom`` multiplicador."""

    DEFAULT = (math.radians(-60.0), math.radians(35.0), 1.0)

    def __init__(self) -> None:
        self.azimuth, self.elevation, self.zoom = self.DEFAULT

    def reset(self) -> None:
        self.azimuth, self.elevation, self.zoom = self.DEFAULT

    def top_view(self) -> None:
        """Desde arriba y con x a la derecha, y arriba: como el dibujo plano del mecanismo."""
        self.azimuth, self.elevation = math.radians(-90.0), math.pi / 2.0  # exacto: sin paredes

    def drag(self, dx: float, dy: float) -> None:
        """Arrastrar a la derecha gira la escena hacia la derecha; hacia abajo, inclina para mirar
        desde más arriba."""
        self.azimuth -= dx * ORBIT_RAD_PER_PX
        self.elevation = float(
            np.clip(self.elevation + dy * ORBIT_RAD_PER_PX, -MAX_ELEVATION, MAX_ELEVATION)
        )

    def zoom_by(self, factor: float) -> None:
        self.zoom = float(np.clip(self.zoom * factor, MIN_ZOOM, MAX_ZOOM))

    def basis(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(derecha, arriba, hacia la cámara) de la pantalla, en el mundo."""
        a, e = self.azimuth, self.elevation
        d = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        r = np.array([-math.sin(a), math.cos(a), 0.0])
        u = np.array([-math.sin(e) * math.cos(a), -math.sin(e) * math.sin(a), math.cos(e)])
        return r, u, d


class LayerView:
    """Escena, cámara y qué se ve (paso del ciclo, capas, estiramiento de la altura)."""

    def __init__(self, layers: Any) -> None:
        self.scene = LayerScene(layers)
        self.camera = OrbitCamera()
        self.step = 0
        self.z_scale = 1.0
        self.last_layer: int | None = None  # se ven las capas 0 a ``last_layer``; None = todas
        self.only_layer = False  # solo la capa ``last_layer``
        self._drag_from: tuple[float, float] | None = None
        self._last_drag = (0.0, 0.0)

    # --- qué se ve ----------------------------------------------------------------------------
    def set_step(self, step: int) -> None:
        self.step = int(step) % self.scene.n_steps

    def visible(self, layer: int) -> bool:
        if self.last_layer is None:
            return True
        return layer == self.last_layer if self.only_layer else layer <= self.last_layer

    # --- cámara ---------------------------------------------------------------------------------
    def drag_begin(self) -> None:
        self._last_drag = (0.0, 0.0)

    def drag_update(self, dx: float, dy: float) -> None:
        """``dx``, ``dy``: lo arrastrado desde que empezó el gesto (como los da GTK)."""
        self.camera.drag(dx - self._last_drag[0], dy - self._last_drag[1])
        self._last_drag = (dx, dy)

    def zoom_by(self, factor: float) -> None:
        self.camera.zoom_by(factor)

    # --- geometría ------------------------------------------------------------------------------
    def _transform(self, w: float, h: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        r, u, d = self.camera.basis()
        extent = float(np.linalg.norm((self.scene.hi - self.scene.lo) * [1, 1, self.z_scale]))
        scale = 0.9 * min(w, h) / max(extent, 1e-9) * self.camera.zoom
        return r, u, d, scale

    def _center(self) -> np.ndarray:
        c = (self.scene.lo + self.scene.hi) / 2.0
        return c

    def faces(
        self, w: float, h: float
    ) -> list[tuple[float, tuple[float, float, float], list[tuple[float, float]]]]:
        """Las caras visibles ``(profundidad, color, puntos en pantalla)``, en el orden en que se
        pintan."""
        r, u, d, scale = self._transform(w, h)
        c = self._center()
        zc = np.array([1.0, 1.0, self.z_scale])
        out: list[tuple[float, tuple[float, float, float], list[tuple[float, float]]]] = []
        heights: list[float] = []  # la altura de la pieza de cada cara, vista desde la cámara
        height = 0.0

        def emit(world: np.ndarray, normal: np.ndarray, rgb: tuple[float, float, float]) -> None:
            if float(normal @ d) <= 1e-9:
                return  # cara que mira hacia el otro lado
            rel = (world - c) * zc
            sx = w / 2.0 + (rel @ r) * scale
            sy = h / 2.0 - (rel @ u) * scale
            shade = 0.45 + 0.55 * max(0.0, float(normal @ LIGHT))
            col = (rgb[0] * shade, rgb[1] * shade, rgb[2] * shade)
            heights.append(height)
            out.append(
                (float((rel @ d).mean()), col, list(zip(sx.tolist(), sy.tolist(), strict=True)))
            )

        for p in self.scene.prisms:
            if not self.visible(p.layer):
                continue
            poly = p.outline(self.step)
            n = len(poly)
            if n < 3:
                continue
            rgb = colorsys.hsv_to_rgb((p.layer * HUE_STEP) % 1.0, 0.45, 1.0)
            height = p.z0 if d[2] >= 0.0 else -p.z1
            z0 = np.full((n, 1), p.z0)
            z1 = np.full((n, 1), p.z1)
            low, high = np.hstack([poly, z0]), np.hstack([poly, z1])
            emit(high, np.array([0.0, 0.0, 1.0]), rgb)
            emit(low, np.array([0.0, 0.0, -1.0]), rgb)
            nxt = np.roll(poly, -1, axis=0)
            edge = nxt - poly
            length = np.hypot(edge[:, 0], edge[:, 1])
            for i in range(n):
                if length[i] < 1e-12:
                    continue
                normal = np.array([edge[i, 1], -edge[i, 0], 0.0]) / length[i]  # antihorario: afuera
                quad = np.array([low[i], low[(i + 1) % n], high[(i + 1) % n], high[i]])
                emit(quad, normal, rgb)
        # primero por altura y después de más lejos (profundidad menor) a más cerca
        order = sorted(range(len(out)), key=lambda i: (heights[i], out[i][0]))
        return [out[i] for i in order]

    # --- dibujo ---------------------------------------------------------------------------------
    def draw(self, cr: Any, w: float, h: float) -> None:
        cr.set_source_rgb(0.96, 0.96, 0.96)
        cr.paint()
        cr.set_line_width(0.6)
        cr.set_line_join(1)  # redondeado
        for _depth, col, pts in self.faces(w, h):
            for i, (x, y) in enumerate(pts):
                (cr.move_to if i == 0 else cr.line_to)(x, y)
            cr.close_path()
            cr.set_source_rgb(*col)
            cr.fill_preserve()
            cr.set_source_rgb(0.15, 0.15, 0.15)
            cr.stroke()

"""Placas de impresión (M7, bundle 2). Sin GTK; necesita ``trimesh`` (extra ``export``).

Toma las piezas, los pasadores y los ejes de ``stl.ExportSet`` y los reparte sobre una o más
camas:

* cada pieza se **gira en el plano** hasta que su rectángulo mínimo orientado queda alineado con
  los ejes (el lado largo sobre X), así ocupa lo menos posible; si así no entra en la cama prueba
  girada 90°;
* cada **pasador y cada eje se acuesta** (eje a lo largo de X): impreso de pie las capas quedarían
  perpendiculares a su esfuerzo y se parte; acostado es más fuerte y no necesita soporte;
* el reparto es por **estantes** (filas), con las piezas de mayor a menor alto, y una pieza pasa a
  la placa siguiente cuando no entra en ninguna de las abiertas. Es un empaquetado simple y
  conservador: reserva el rectángulo orientado de cada pieza, no su contorno, así que con piezas
  muy cóncavas desperdicia cama;
* una pieza que no entra ni sola en una cama vacía se informa en ``problems`` y se coloca igual,
  sola en su placa, para poder verla.

Unidades: mm. El origen de cada placa es la esquina de la cama; las piezas quedan con su cara
inferior en ``z`` = 0 (el laminador las centra solo). La cama por defecto es la de una Bambu Lab
A1 (256 × 256 mm).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import MultiPoint

from mechchar.export.stl import ExportSet, _trimesh

SCHEMA = 1
A1_BED_MM = (256.0, 256.0)


@dataclass(frozen=True)
class PlacedItem:
    name: str
    kind: str  # "pieza" | "pasador" | "eje"
    x_mm: float  # esquina mínima del rectángulo que ocupa, en coordenadas de la cama
    y_mm: float
    width_mm: float
    height_mm: float
    rotation_deg: float  # giro en el plano respecto de la malla exportada


@dataclass(frozen=True)
class Plate:
    index: int  # desde 1
    items: tuple[PlacedItem, ...]
    mesh: Any  # trimesh.Trimesh con todo lo de la placa
    parts: dict[str, Any]  # nombre -> malla ya colocada (la misma que está dentro de ``mesh``)


@dataclass(frozen=True)
class PlateSet:
    plates: tuple[Plate, ...]
    manifest: dict
    problems: tuple[str, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not self.problems


class _Shelf:
    """Una cama llena de estantes: una fila abierta a la vez."""

    def __init__(self, width: float, height: float, spacing: float) -> None:
        self.w, self.h, self.gap = width, height, spacing
        self.x = 0.0
        self.y = 0.0
        self.row_h = 0.0
        self.empty = True

    def try_place(self, w: float, h: float) -> tuple[float, float] | None:
        eps = 1e-9
        if w > self.w + eps or h > self.h + eps:
            return None
        if self.empty:
            self.empty = False
            self.x, self.y, self.row_h = w + self.gap, 0.0, h
            return 0.0, 0.0
        if self.x + w <= self.w + eps and h <= self.h - self.y + eps:
            pos = (self.x, self.y)
            self.x += w + self.gap
            self.row_h = max(self.row_h, h)
            return pos
        y = self.y + self.row_h + self.gap
        if y + h > self.h + eps:
            return None
        self.x, self.y, self.row_h = w + self.gap, y, h
        return 0.0, y


def _footprint(mesh):
    return MultiPoint(np.asarray(mesh.vertices)[:, :2]).convex_hull


def _long_axis_angle(mesh) -> float:
    """Ángulo (rad) que hay que girar la malla para que el lado largo de su rectángulo mínimo
    orientado quede sobre X."""
    rect = _footprint(mesh).minimum_rotated_rectangle
    pts = np.asarray(rect.exterior.coords)
    if len(pts) < 4:  # contorno degenerado (un punto o un segmento)
        return 0.0
    e0, e1 = pts[1] - pts[0], pts[2] - pts[1]
    e = e0 if np.linalg.norm(e0) >= np.linalg.norm(e1) else e1
    return -math.atan2(float(e[1]), float(e[0]))


def _rotated(mesh, angle: float):
    trimesh = _trimesh()
    out = mesh.copy()
    if angle:
        out.apply_transform(trimesh.transformations.rotation_matrix(angle, (0.0, 0.0, 1.0)))
    return out


def _lay_pin_down(mesh):
    """Gira un pasador o un eje (eje Z) para que su eje quede a lo largo de X."""
    trimesh = _trimesh()
    out = mesh.copy()
    out.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, (0.0, 1.0, 0.0)))
    return out


def build_plates(
    exp: ExportSet,
    *,
    bed_mm: tuple[float, float] = A1_BED_MM,
    margin_mm: float = 5.0,
    spacing_mm: float = 3.0,
    pins_flat: bool = True,
) -> PlateSet:
    """Reparte las piezas, los pasadores y los ejes de ``exp`` sobre camas de ``bed_mm``.

    ``margin_mm``: borde libre de la cama. ``spacing_mm``: separación entre piezas (que no se
    peguen entre sí al imprimir). ``pins_flat``: acostar los pasadores y los ejes (por defecto
    sí)."""
    bw, bh = (float(v) for v in bed_mm)
    for name, v in (("el ancho de la cama", bw), ("el alto de la cama", bh)):
        if not (math.isfinite(v) and v > 0.0):
            raise ValueError(f"{name} debe ser positivo")
    if not (math.isfinite(margin_mm) and margin_mm >= 0.0):
        raise ValueError("margin_mm no puede ser negativo")
    if not (math.isfinite(spacing_mm) and spacing_mm >= 0.0):
        raise ValueError("spacing_mm no puede ser negativo")
    uw, uh = bw - 2.0 * margin_mm, bh - 2.0 * margin_mm
    if uw <= 0.0 or uh <= 0.0:
        raise ValueError("el margen no deja lugar en la cama")
    trimesh = _trimesh()

    # 1) orientar cada ítem y medir el rectángulo que ocupa
    oriented: list[tuple[str, str, Any, float, float, float]] = []  # name, kind, mesh, w, h, deg
    sources = [("pieza", n, m) for n, m in exp.pieces.items()]
    sources += [("pasador", n, m) for n, m in exp.pins.items()]
    sources += [("eje", n, m) for n, m in exp.axles.items()]
    for kind, name, mesh in sources:
        base = _lay_pin_down(mesh) if (kind in ("pasador", "eje") and pins_flat) else mesh
        angle = _long_axis_angle(base)
        for extra in (0.0, math.pi / 2.0):  # primero con el lado largo sobre X, si no, girada 90°
            cand = _rotated(base, angle + extra)
            w, h = (float(v) for v in cand.extents[:2])
            if w <= uw + 1e-9 and h <= uh + 1e-9:
                break
        else:
            cand = _rotated(base, angle)
            w, h = (float(v) for v in cand.extents[:2])
            extra = 0.0
        oriented.append((name, kind, cand, w, h, math.degrees(angle + extra)))
    oriented.sort(key=lambda t: (-t[4], -t[3], t[0]))

    # 2) estantes, primera placa donde entre
    problems: list[str] = []
    shelves: list[_Shelf] = []
    contents: list[list[tuple[str, str, Any, float, float, float, float, float]]] = []
    for name, kind, mesh, w, h, deg in oriented:
        spot = None
        target = -1
        for k, shelf in enumerate(shelves):
            spot = shelf.try_place(w, h)
            if spot is not None:
                target = k
                break
        if spot is None:
            shelf = _Shelf(uw, uh, spacing_mm)
            spot = shelf.try_place(w, h)
            if spot is None:  # no entra ni sola: se informa y va sola en su placa
                problems.append(
                    f"{name}: mide {w:.1f} × {h:.1f} mm y no entra en la cama "
                    f"({uw:.1f} × {uh:.1f} mm útiles)"
                )
                shelf.empty = False
                shelf.x, shelf.y, shelf.row_h = uw, uh, 0.0  # cerrada: nada más entra
                spot = (0.0, 0.0)
            shelves.append(shelf)
            contents.append([])
            target = len(shelves) - 1
        contents[target].append((name, kind, mesh, w, h, deg, spot[0], spot[1]))

    # 3) colocar las mallas (cara inferior en z = 0)
    plates: list[Plate] = []
    for index, group in enumerate(contents, start=1):
        items: list[PlacedItem] = []
        parts: dict[str, Any] = {}
        for name, kind, mesh, w, h, deg, x, y in group:
            placed = mesh.copy()
            lo = placed.bounds[0]
            placed.apply_translation((margin_mm + x - lo[0], margin_mm + y - lo[1], -lo[2]))
            parts[name] = placed
            items.append(PlacedItem(name, kind, margin_mm + x, margin_mm + y, w, h, deg))
        combined = trimesh.util.concatenate(list(parts.values()))
        plates.append(Plate(index, tuple(items), combined, parts))

    manifest = {
        "schema": SCHEMA,
        "bed_mm": [bw, bh],
        "margin_mm": margin_mm,
        "spacing_mm": spacing_mm,
        "pins_flat": pins_flat,
        "plates": [
            {
                "file": f"placas/placa_{p.index:02d}.stl",
                "items": [
                    {
                        "name": it.name, "kind": it.kind, "x_mm": it.x_mm, "y_mm": it.y_mm,
                        "width_mm": it.width_mm, "height_mm": it.height_mm,
                        "rotation_deg": it.rotation_deg,
                    }
                    for it in p.items
                ],
            }
            for p in plates
        ],
        "problems": problems,
    }  # fmt: skip
    return PlateSet(tuple(plates), manifest, tuple(problems))


def write_plates(ps: PlateSet, directory: str | Path) -> list[Path]:
    """Escribe ``placas/placa_NN.stl`` y ``placas.json``."""
    root = Path(directory)
    (root / "placas").mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for p in ps.plates:
        path = root / "placas" / f"placa_{p.index:02d}.stl"
        p.mesh.export(path)
        written.append(path)
    man = root / "placas.json"
    tmp = man.with_suffix(".tmp")
    tmp.write_text(json.dumps(ps.manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(man)
    written.append(man)
    return written

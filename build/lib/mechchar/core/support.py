"""Paredes de soporte (M8, paper §6.3).

Los ejes de los engranajes y los pivotes contra la bancada tienen que quedar sostenidos por una
pared. Como en el paper, una pared es una lámina plana de espacio libre, perpendicular a los ejes
(paralela al plano del movimiento), y un eje se conecta a ella si puede llegar hasta allí sin
cruzar nada de lo que se mueve. El paper lo decide voxelizando el volumen barrido en un ciclo; acá
el barrido de cada capa es la unión exacta de los contornos de sus piezas en todos los pasos (más
los discos de los pasadores que la cruzan), así que no hay resolución de grilla que elegir.

Las paredes salen por debajo de la primera capa («bottom») o por encima de la última («top»): el
resto del espacio entre capas está ocupado. Un eje llega a la pared de abajo si ninguna capa por
debajo de la suya le pisa el disco, y a la de arriba si ninguna capa por encima se lo pisa.
Sin GTK.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

from mechchar.core.layerplan import RigLayers

SIDES = ("bottom", "top")
POS_TOL = 1e-6


@dataclass(frozen=True)
class Shaft:
    """Un eje que una pared tiene que sostener. ``kind``: ``"axle"`` (gira, lleva engranajes) o
    ``"pivot"`` (queda fijo y las piezas giran sueltas sobre él)."""

    name: str
    kind: str
    x: float
    y: float
    radius: float
    members: tuple[str, ...]
    first_layer: int
    last_layer: int


@dataclass(frozen=True)
class Wall:
    side: str  # "bottom" o "top"
    shafts: tuple[str, ...]  # los ejes que la atraviesan
    outline: np.ndarray  # contorno (N, 2) de la lámina, en mundo


@dataclass(frozen=True)
class Post:
    x: float
    y: float
    radius: float


@dataclass(frozen=True)
class SupportPlan:
    shafts: tuple[Shaft, ...]
    walls: tuple[Wall, ...]
    unsupported: tuple[str, ...]  # ejes que ninguna pared elegida alcanza
    reach: dict[str, tuple[bool, bool]]  # por eje: (llega a la de abajo, llega a la de arriba)
    posts: tuple[Post, ...] = ()
    notes: tuple[str, ...] = ()
    # por eje: capas que le tapan el paso hacia la pared de abajo y hacia la de arriba
    blocked_by: dict[str, tuple[tuple[int, ...], tuple[int, ...]]] | None = None

    @property
    def ok(self) -> bool:
        return not self.unsupported and not self.notes


def support_shafts(res: RigLayers) -> list[Shaft]:
    """Los ejes de ``res`` que necesitan pared: los ejes de engranajes y los pivotes de piezas
    contra la bancada (los que coinciden con un eje de engranajes no se repiten)."""
    layer_of = {b.name: b.layer for b in res.bodies}
    shafts: list[Shaft] = []
    for spec in res.problem.axles:
        layers = [layer_of[m] for m in spec.members if m in layer_of]
        if not layers:
            continue
        shafts.append(
            Shaft(spec.name, "axle", spec.x, spec.y, spec.radius, tuple(spec.members),
                  min(layers), max(layers))
        )  # fmt: skip
    by_pos: list[tuple[tuple[float, float], float, list[str]]] = []
    for wp in res.problem.wall_pins:
        if any(
            math.hypot(s.x - wp.x, s.y - wp.y) < POS_TOL and wp.body in s.members for s in shafts
        ):
            continue  # el pivote de la manivela es el eje del engranaje
        for pos, _r, names in by_pos:
            if math.hypot(pos[0] - wp.x, pos[1] - wp.y) < POS_TOL:
                names.append(wp.body)
                break
        else:
            by_pos.append(((wp.x, wp.y), wp.radius, [wp.body]))
    for k, ((x, y), r, names) in enumerate(by_pos):
        layers = [layer_of[n] for n in names if n in layer_of]
        shafts.append(
            Shaft(f"pivote {k + 1}", "pivot", x, y, r, tuple(names), min(layers), max(layers))
        )
    return shafts


def layer_occupancy(res: RigLayers) -> list[Any]:
    """Lo que se mueve en cada capa durante un ciclo: la unión de los contornos de sus piezas en
    todos los pasos y de los discos de los pasadores que la cruzan."""
    n = res.plan.n_layers
    layer_of = {b.name: b.layer for b in res.bodies}
    parts: list[list[Any]] = [[] for _ in range(n)]
    for body in res.problem.bodies:
        for ring in body.shapes:
            poly = Polygon(np.asarray(ring, dtype=float))
            parts[layer_of[body.name]].append(poly if poly.is_valid else poly.buffer(0))
    for pin in res.problem.pins:
        layers = [layer_of[m] for m in pin.members if m in layer_of]
        discs = [Point(float(x), float(y)).buffer(pin.radius) for x, y in pin.path]
        for ell in range(min(layers), max(layers) + 1):
            parts[ell].extend(discs)
    return [unary_union(p) if p else Polygon() for p in parts]


def _blockers(
    occ: list[Any], shaft: Shaft, clearance: float
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Capas que le pisan el disco al eje por debajo de la suya y por encima de la suya."""
    disc = Point(shaft.x, shaft.y).buffer(shaft.radius + clearance)

    def hit(layers: range) -> tuple[int, ...]:
        return tuple(ell for ell in layers if occ[ell].intersection(disc).area >= 1e-9)

    return hit(range(0, shaft.first_layer)), hit(range(shaft.last_layer + 1, len(occ)))


def plan_support(
    res: RigLayers,
    *,
    sides: str | tuple[str, ...] = "auto",
    clearance: float = 0.0,
    margin: float = 0.3,
    posts: int = 4,
    post_radius: float = 0.1,
) -> SupportPlan:
    """Elige las paredes y qué ejes atraviesa cada una.

    ``sides``: ``"auto"`` (las menos que sostengan todo lo que se pueda: solo la de abajo, solo la
    de arriba o las dos) o una tupla con ``"bottom"`` y/o ``"top"``. Cada eje se conecta a todas
    las paredes que alcanza. ``clearance``: espacio de aire alrededor del disco del eje al
    revisar el paso. ``margin``: cuánto sobresale la lámina del eje más externo. Con dos paredes
    la lámina de las dos cubre todo lo que se mueve y hasta 4 (``posts``, uno por esquina) postes de
    ``post_radius``, afuera de ese recuadro, las unen en una caja. Unidades del mundo."""
    if isinstance(sides, str):
        if sides != "auto":
            raise ValueError("sides debe ser 'auto' o una tupla con 'bottom' y/o 'top'")
    elif not sides or any(s not in SIDES for s in sides) or len(set(sides)) != len(sides):
        raise ValueError("sides debe ser 'auto' o una tupla con 'bottom' y/o 'top'")
    for name, v in (("margin", margin), ("post_radius", post_radius)):
        if not (math.isfinite(v) and v > 0.0):
            raise ValueError(f"{name} debe ser positivo")
    if not (math.isfinite(clearance) and clearance >= 0.0):
        raise ValueError("clearance no puede ser negativo")
    if not 0 <= posts <= 4:
        raise ValueError("posts tiene que estar entre 0 y 4")
    shafts = support_shafts(res)
    occ = layer_occupancy(res)
    blocked = {s.name: _blockers(occ, s, clearance) for s in shafts}
    reach = {name: (not below, not above) for name, (below, above) in blocked.items()}
    if sides == "auto":
        coverable = [s for s in shafts if any(reach[s.name])]
        if all(reach[s.name][0] for s in coverable):
            chosen: tuple[str, ...] = ("bottom",)
        elif all(reach[s.name][1] for s in coverable):
            chosen = ("top",)
        else:
            chosen = ("bottom", "top")
        if not coverable:
            chosen = ()
    else:
        chosen = tuple(sides)
    idx = {"bottom": 0, "top": 1}
    attached = {side: [s for s in shafts if reach[s.name][idx[side]]] for side in chosen}
    unsupported = tuple(
        s.name for s in shafts if not any(reach[s.name][idx[side]] for side in chosen)
    )
    walls: list[Wall] = []
    union = [s for side in chosen for s in attached[side]]
    notes: list[str] = []
    post_list: tuple[Post, ...] = ()
    if union:
        two = len(set(chosen) & {w for w in chosen if attached[w]}) == 2
        pad = max(margin, 2.0 * post_radius + 0.12) if two else margin
        boxes = [Point(s.x, s.y).buffer(s.radius) for s in union]
        if two:  # con dos paredes, la lámina cubre todo lo que se mueve y los postes van afuera
            boxes += [g for g in occ if not g.is_empty]
        x0, y0, x1, y1 = unary_union(boxes).bounds
        outline = np.asarray(box(x0 - pad, y0 - pad, x1 + pad, y1 + pad).exterior.coords)[:-1]
        for side in chosen:
            if attached[side]:
                walls.append(Wall(side, tuple(s.name for s in attached[side]), outline))
        if two and posts > 0:
            off = post_radius + 0.05  # el poste queda afuera de la caja de lo que se mueve
            corners = [
                (x0 - off, y0 - off),
                (x1 + off, y1 + off),
                (x1 + off, y0 - off),
                (x0 - off, y1 + off),
            ]
            post_list = tuple(Post(float(x), float(y), post_radius) for x, y in corners[:posts])
    return SupportPlan(
        tuple(shafts), tuple(walls), unsupported, reach, post_list, tuple(notes), blocked
    )

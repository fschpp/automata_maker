"""Capas sin colisión (M6, paper §6.2). Sin GTK.

Todas las piezas se mueven en planos paralelos, así que dos piezas que se pisan en algún
instante del ciclo tienen que ir en capas distintas. Este módulo recibe, por cada pieza, su
contorno proyectado en cada paso del ciclo y devuelve la capa de cada una:

* ``collisions``: pares de piezas que se pisan en el mismo paso (shapely + STRtree sobre las cajas
  de lo que barre cada pieza, y recién después el chequeo exacto paso por paso). Tocarse por el
  borde no es pisarse; ``clearance`` agrega una holgura (por ejemplo la de impresión).
* ``Pin``: un pasador atraviesa todas las capas entre la más baja y la más alta de las piezas que
  une (``members``). Ninguna otra pieza puede estar entre ellas **ni en las capas de los
  extremos** si en algún paso pisa al pasador (``pin_conflicts``): es el «C no entre A y B» del
  paper. Los extremos se prohíben también porque en la capa de una pieza del pasador ya está su
  agujero; con un pasador dentro de sus piezas es lo mismo que prohibir solo «en medio» (esa
  pieza chocaría con la del extremo), y si el pasador no está dentro de ellas es la opción segura.
* ``Pin.open_end``: el pasador es un eje que sobresale por un extremo (el eje de entrada, donde se\
  acopla la manivela o el motor). Con ``assign_layers(open_ends=True)`` el solver elige un lado\
  (arriba o abajo) y ninguna pieza que pise al eje puede quedar de ese lado: las que lo pisan van\
  todas por debajo de la capa más baja del eje (sale por arriba) o todas por encima de la más\
  alta (sale por abajo).\
* ``meshes``: pares de piezas que engranan (dos engranajes vecinos de una cadena). Tienen que ir
  en la **misma** capa y sus dientes, que se tocan a propósito, no cuentan como choque entre sí.
* ``order``: pares ``(abajo, arriba)`` que piden ``capa[abajo] <= capa[arriba]`` (por ejemplo los
  planos ``z`` del personaje); pueden compartir capa si no chocan.
* ``assign_layers``: CP-SAT. Prueba con 1, 2, … capas hasta que haya solución (el mínimo) y con
  ese número minimiza el largo total de los pasadores (suma de ``max − min`` de capa de sus
  piezas) con un límite de tiempo.
* ``layer_offsets``: el espesor de una capa es el de su pieza más gruesa; devuelve el espesor y
  el ``z`` (de la cara inferior) de cada capa.

Las capas que ya trae una pieza (``Body.layer``, por ejemplo la del tren de engranajes de M5) se
respetan.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field

import numpy as np
from ortools.sat.python import cp_model
from shapely import STRtree, prepare
from shapely.geometry import Point, Polygon
from shapely.ops import unary_union

OVERLAP_TOL = 1e-9  # área mínima de intersección para contar como pisarse (unidades del mundo²)


@dataclass(frozen=True)
class Body:
    """Una pieza: su contorno (N, 2) en cada paso del ciclo, el espesor y, opcional, la capa."""

    name: str
    shapes: tuple[np.ndarray, ...]
    thickness: float = 1.0
    layer: int | None = None

    def __post_init__(self) -> None:
        if not self.shapes:
            raise ValueError(f"{self.name}: hace falta el contorno de al menos un paso")
        if not (math.isfinite(self.thickness) and self.thickness > 0.0):
            raise ValueError(f"{self.name}: el espesor debe ser positivo")
        if self.layer is not None and self.layer < 0:
            raise ValueError(f"{self.name}: la capa no puede ser negativa")


@dataclass(frozen=True)
class Pin:
    """Pasador (o eje) que une las piezas ``members``; ``path`` es su posición (n_pasos, 2)."""

    members: tuple[str, ...]
    path: np.ndarray
    radius: float = 0.1
    # sobresale por un extremo: ese lado tiene que quedar libre (puede llevar una sola pieza)
    open_end: bool = False
    # con ``open_end``, de qué lado sale: "top", "bottom" o None (el solver elige)
    side: str | None = None
    # radio que ocupa al chocar (el de sus separadores), si es mayor que ``radius``. Los pasadores
    # que lo dan tampoco pueden cruzarse entre sí en una misma capa
    guard: float | None = None
    # piezas que pueden pisarlo sin que sea un choque (se les abre una ventana)
    ignore: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if len(set(self.members)) < (1 if self.open_end else 2):
            raise ValueError("un pasador une al menos dos piezas distintas")
        if not (math.isfinite(self.radius) and self.radius > 0.0):
            raise ValueError("el radio del pasador debe ser positivo")
        if self.side not in (None, "top", "bottom"):
            raise ValueError("side debe ser 'top', 'bottom' o None")
        if self.side is not None and not self.open_end:
            raise ValueError("side solo vale con open_end")
        if self.guard is not None and not self.guard >= self.radius:
            raise ValueError("guard no puede ser menor que el radio")


@dataclass(frozen=True)
class LayerPlan:
    layers: dict[str, int]  # nombre de la pieza -> capa (0 = la de abajo)
    n_layers: int
    pin_length: int  # suma de capas que cruza cada pasador
    optimal: bool  # el largo de pasadores es el mínimo (no se cortó por tiempo)
    problems: tuple[str, ...] = field(default=())

    @property
    def ok(self) -> bool:
        return not self.problems


def _polys(body: Body) -> list[Polygon]:
    out = []
    for s in body.shapes:
        p = Polygon(np.asarray(s, dtype=float))
        out.append(p if p.is_valid else p.buffer(0))
    return out


def _check_steps(bodies: Sequence[Body]) -> int:
    names = [b.name for b in bodies]
    if len(set(names)) != len(names):
        raise ValueError("hay piezas con el mismo nombre")
    steps = {len(b.shapes) for b in bodies}
    if len(steps) > 1:
        raise ValueError(f"las piezas tienen distinta cantidad de pasos: {sorted(steps)}")
    return steps.pop() if steps else 0


def collisions(
    bodies: Sequence[Body],
    clearance: float = 0.0,
    tol: float = OVERLAP_TOL,
    ignore: Collection[frozenset[int]] = (),
) -> set[frozenset[int]]:
    """Pares (índices) de piezas que se pisan en algún paso del ciclo.

    Con ``clearance`` > 0 también cuentan las que quedan a menos de esa distancia. Los pares de
    ``ignore`` (por ejemplo los engranajes que engranan) no se consideran."""
    if clearance < 0.0:
        raise ValueError("la holgura no puede ser negativa")
    _check_steps(bodies)
    polys = [_polys(b) for b in bodies]
    swept = [unary_union(ps).buffer(clearance) for ps in polys]  # lo que barre cada pieza
    tree = STRtree(swept)
    out: set[frozenset[int]] = set()
    for i, sw in enumerate(swept):
        for j in tree.query(sw, predicate="intersects"):
            j = int(j)
            if j <= i or frozenset((i, j)) in out or frozenset((i, j)) in ignore:
                continue
            for p, q in zip(polys[i], polys[j], strict=True):
                grown = p.buffer(clearance) if clearance else p
                prepare(grown)
                if grown.intersection(q).area > tol or (clearance and grown.intersects(q)):
                    out.add(frozenset((i, j)))
                    break
    return out


def pin_conflicts(
    bodies: Sequence[Body], pins: Sequence[Pin], clearance: float = 0.0
) -> list[tuple[int, int]]:
    """Pares (pasador, pieza) en los que la pieza, que no es del pasador, pisa al pasador en
    algún paso. Esa pieza no puede quedar en ninguna capa de las que cruza el pasador."""
    n_steps = _check_steps(bodies)
    index = {b.name: i for i, b in enumerate(bodies)}
    polys = [_polys(b) for b in bodies]
    out: list[tuple[int, int]] = []
    for k, pin in enumerate(pins):
        path = np.asarray(pin.path, dtype=float)
        if path.ndim != 2 or path.shape[1] != 2 or len(path) != n_steps:
            raise ValueError(f"el recorrido del pasador {k} no tiene {n_steps} pasos de (x, y)")
        for name in pin.members:
            if name not in index:
                raise ValueError(f"el pasador {k} une una pieza que no existe: {name!r}")
        reach = pin.radius if pin.guard is None else pin.guard
        discs = [Point(*p).buffer(reach + clearance) for p in path]
        for i in range(len(bodies)):
            if bodies[i].name in pin.members or bodies[i].name in pin.ignore:
                continue
            if any(d.intersects(p) for d, p in zip(discs, polys[i], strict=True)):
                out.append((k, i))
    return out


def crossing_pins(pins: Sequence[Pin]) -> list[tuple[int, int]]:
    """Pares de pasadores con ``guard``, sin piezas en común, que se pisan en algún paso: no
    pueden cruzar las mismas capas."""
    out: list[tuple[int, int]] = []
    paths = [np.asarray(p.path, dtype=float) for p in pins]
    for k, a in enumerate(pins):
        for j in range(k + 1, len(pins)):
            b = pins[j]
            if a.guard is None or b.guard is None or set(a.members) & set(b.members):
                continue
            gap = np.hypot(*(paths[k] - paths[j]).T)
            if float(gap.min()) < a.guard + b.guard:
                out.append((k, j))
    return out


def pin_length(layers: dict[str, int], pins: Sequence[Pin]) -> int:
    """Suma, sobre los pasadores, de las capas que cruza cada uno (``max − min``)."""
    total = 0
    for pin in pins:
        ls = [layers[n] for n in pin.members]
        total += max(ls) - min(ls)
    return total


def _solve(
    bodies: Sequence[Body],
    pairs: set[frozenset[int]],
    pins: Sequence[Pin],
    conflicts: Sequence[tuple[int, int]],
    m: int,
    time_limit: float,
    minimize_pins: bool,
    same_layer: Collection[frozenset[int]] = (),
    order: Collection[tuple[int, int]] = (),
    open_ends: bool = False,
) -> tuple[dict[str, int], int, bool] | None:
    index = {b.name: i for i, b in enumerate(bodies)}
    model = cp_model.CpModel()
    lay = [model.new_int_var(0, m - 1, f"l{i}") for i in range(len(bodies))]
    for i, b in enumerate(bodies):
        if b.layer is not None:
            if b.layer >= m:
                return None
            model.add(lay[i] == b.layer)
    for pair in pairs:
        i, j = sorted(pair)
        model.add(lay[i] != lay[j])
    for pair in same_layer:
        i, j = sorted(pair)
        model.add(lay[i] == lay[j])
    for lo_i, hi_i in order:
        model.add(lay[lo_i] <= lay[hi_i])
    lows, highs = [], []
    for pin in pins:
        ids = [index[n] for n in pin.members]
        for a in range(len(ids)):
            for c in range(a + 1, len(ids)):
                model.add(lay[ids[a]] != lay[ids[c]])  # dos piezas en un pasador no comparten capa
        lo = model.new_int_var(0, m - 1, "lo")
        hi = model.new_int_var(0, m - 1, "hi")
        model.add_min_equality(lo, [lay[i] for i in ids])
        model.add_max_equality(hi, [lay[i] for i in ids])
        lows.append(lo)
        highs.append(hi)
    # lado libre de cada eje que sobresale: ``top_free`` = sale por arriba (nada que lo pise arriba)
    top_free = {
        k: model.new_bool_var(f"top_free{k}")
        for k, pin in enumerate(pins)
        if open_ends and pin.open_end
    }
    for k, i in conflicts:
        below = model.new_bool_var(f"below{k}_{i}")
        above = model.new_bool_var(f"above{k}_{i}")
        model.add(lay[i] < lows[k]).only_enforce_if(below)
        model.add(lay[i] > highs[k]).only_enforce_if(above)
        model.add_bool_or([below, above])  # nunca en [lo, hi]
        if k in top_free:
            model.add_implication(top_free[k], below)  # sale por arriba: la pieza queda debajo
            model.add_implication(top_free[k].negated(), above)  # sale por abajo: queda encima
    for k, top in top_free.items():
        if pins[k].side is not None:
            model.add(top == (1 if pins[k].side == "top" else 0))

    def span(k: int) -> tuple:
        """Capas que ocupa el pasador: las de sus piezas y, si sale por un lado fijo, hasta el
        borde de ese lado."""
        lo_k = 0 if pins[k].side == "bottom" else lows[k]
        hi_k = m - 1 if pins[k].side == "top" else highs[k]
        return lo_k, hi_k

    for k, j in crossing_pins(pins):
        (lo_k, hi_k), (lo_j, hi_j) = span(k), span(j)
        first = model.new_bool_var(f"first{k}_{j}")
        model.add(hi_k < lo_j).only_enforce_if(first)
        model.add(hi_j < lo_k).only_enforce_if(first.negated())
    total = sum(highs[k] - lows[k] for k in range(len(pins))) if pins else 0
    if minimize_pins and pins:
        model.minimize(total)
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = time_limit
    solver.parameters.num_workers = 1
    solver.parameters.random_seed = 0
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        return None
    layers = {b.name: int(solver.value(lay[i])) for i, b in enumerate(bodies)}
    length = sum(int(solver.value(highs[k]) - solver.value(lows[k])) for k in range(len(pins)))
    return layers, length, status == cp_model.OPTIMAL


def assign_layers(
    bodies: Sequence[Body],
    pins: Sequence[Pin] = (),
    *,
    max_layers: int = 12,
    clearance: float = 0.0,
    time_limit: float = 10.0,
    meshes: Sequence[tuple[str, str]] = (),
    order: Sequence[tuple[str, str]] = (),
    open_ends: bool = True,
) -> LayerPlan:
    """Capa de cada pieza con el mínimo de capas y, con ese mínimo, pasadores lo más cortos.

    ``open_ends`` (por defecto sí): los pasadores con ``open_end`` dejan libre un extremo. Si con
    ``max_layers`` no hay solución, el plan trae el motivo en ``problems`` y ninguna capa
    inventada."""
    if max_layers < 1:
        raise ValueError("max_layers debe ser al menos 1")
    _check_steps(bodies)
    if not bodies:
        return LayerPlan({}, 0, 0, True)
    index = {b.name: i for i, b in enumerate(bodies)}
    same: set[frozenset[int]] = set()
    for a, b in meshes:
        for n in (a, b):
            if n not in index:
                raise ValueError(f"un par de engranajes nombra una pieza que no existe: {n!r}")
        if a == b:
            raise ValueError(f"{a!r} no engrana consigo mismo")
        same.add(frozenset((index[a], index[b])))
    ordered: set[tuple[int, int]] = set()
    for a, b in order:
        for n in (a, b):
            if n not in index:
                raise ValueError(f"un orden nombra una pieza que no existe: {n!r}")
        if a == b:
            raise ValueError(f"{a!r} no puede ir antes que sí misma")
        ordered.add((index[a], index[b]))
    pairs = collisions(bodies, clearance, ignore=same)
    for pin in pins:
        for n in pin.members:
            if n not in index:
                raise ValueError(f"un pasador une una pieza que no existe: {n!r}")
    conflicts = pin_conflicts(bodies, pins, clearance)
    floor = max([b.layer + 1 for b in bodies if b.layer is not None], default=1)
    start = max(floor, 2 if pairs or pins else 1)  # (los engranajes engranados comparten capa)
    for m in range(start, max_layers + 1):
        found = _solve(
            bodies, pairs, pins, conflicts, m, time_limit, False, same, ordered, open_ends
        )
        if found is None:
            continue
        best = _solve(
            bodies, pairs, pins, conflicts, m, time_limit, True, same, ordered, open_ends
        )
        layers, _, optimal = best if best is not None else found
        used = sorted(set(layers.values()))
        if all(b.layer is None for b in bodies):
            # Capas vacías no se fabrican: se compactan sin cambiar el orden. Si alguna pieza
            # trae su capa se deja todo como está para no moverla.
            remap = {old: new for new, old in enumerate(used)}
            layers = {k: remap[v] for k, v in layers.items()}
            return LayerPlan(layers, len(used), pin_length(layers, pins), optimal)
        return LayerPlan(layers, max(layers.values()) + 1, pin_length(layers, pins), optimal)
    return LayerPlan(
        {},
        0,
        0,
        False,
        (f"no hay una asignación de capas con {max_layers} capas como máximo",),
    )


def layer_offsets(plan: LayerPlan, bodies: Sequence[Body]) -> tuple[list[float], list[float]]:
    """Espesor de cada capa (el de su pieza más gruesa) y ``z`` de su cara inferior."""
    if not plan.ok:
        raise ValueError("el plan de capas tiene problemas")
    thickness = [0.0] * plan.n_layers
    for b in bodies:
        k = plan.layers[b.name]
        thickness[k] = max(thickness[k], b.thickness)
    z = [0.0]
    for t in thickness[:-1]:
        z.append(z[-1] + t)
    return thickness, z

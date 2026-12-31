"""Autómata armable: de un ``MultiRig`` al diseño de todas las piezas que se imprimen. Sin GTK.

El armado va de atrás hacia adelante sobre el eje ``z`` (el personaje mira hacia ``+z``):

1. **Pared trasera**: sostiene los ejes y los pivotes del mecanismo.
2. **Mecanismo**: engranajes, manivelas y eslabones, en capas.
3. **Platina**: segunda pared. Sostiene la otra punta de los ejes y lleva, fundidas en relieve,
   las **piezas fijas del personaje** (así no quedan sueltas). Los pasadores que unen el
   mecanismo con el personaje la cruzan por **ventanas**.
4. **Personaje**: en sus propias capas, delante de la platina, sin nada que lo tape.

Las dos paredes se unen con postes y se paran sobre una base; una manivela de mano entra al eje
de entrada por detrás. Todo lo que sobresale de una capa queda dentro de un avellanado:

* **pasadores** con cabeza en una punta (hundida en la pieza) y la otra pegada en la última pieza;
* **ejes** en «D»: las piezas que llevan van pegadas; las puntas entran en agujeros ciegos de las
  paredes o, si el eje llega a una sola, tienen cabeza del otro lado de esa pared;
* **separadores** (arandelas) en cada hueco, para que cada pieza quede a la altura de su capa.

Unidades: milímetros. ``design`` no escribe nada; las mallas salen de ``automaton_mesh`` y la
comprobación de que lo diseñado reproduce la animación, de ``automaton_verify``.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box
from shapely.ops import unary_union

from mechchar.core.assembly import FixedState, PointOnLine, world_point
from mechchar.core.assembly import Pin as PinConstraint
from mechchar.core.gearlink import rig_axes
from mechchar.core.gearshape import chain_phases, gear_rotations, outline, root_radius
from mechchar.core.geartrain import Gear, connect
from mechchar.core.layerbuild import build_layer_problem, plan_input_train, z_order
from mechchar.core.layers import Body, Pin, assign_layers

WALL_MM = 4.0  # pared trasera
PLATE_MM = 5.0  # platina
PLAY_MM = 0.3  # juego axial total del mecanismo entre las dos paredes
BLIND_MM = 2.5  # hondo de los agujeros ciegos donde entra la punta de un eje o un poste
FRONT_BLIND_MM = 2.0  # hondo, en la platina, del pasador de un pivote del personaje
TIGHT_MM = 0.1  # holgura radial de un agujero para pegar
HEAD_MM = 1.2  # alto de la cabeza de un pasador o eje
BORE_MM = 1.4  # hondo del avellanado donde se hunde la cabeza
HEAD_EXTRA_MM = 0.8  # cuánto más de radio tiene la cabeza que el vástago
SPACER_WALL_MM = 1.2
POST_R_MM = 3.0
CRANK_MM = 18.0  # del eje al pomo de la manivela de mano
CRANK_WIDTH_MM = 10.0
CRANK_THICK_MM = 4.0
CRANK_GAP_MM = 1.0  # entre la manivela de mano y la pared trasera
SLOT_MM = 5.0  # cuánto entran las paredes en la base
MIN_BORE_WALL_MM = 0.8
MIN_MODULE_MM = 0.8
MAX_LAYERS = 12
MAX_SCALE = 90.0  # mm por unidad: hasta dónde agranda solo
SEG = 8  # segmentos por cuarto de círculo


class DesignError(ValueError):
    """El rig no se puede armar como autómata."""


@dataclass
class Piece:
    """Una pieza plana que se mueve (o una fija del personaje, fundida con la platina)."""

    name: str
    group: str  # "mec" o "fig"
    shapes: tuple[np.ndarray, ...]  # contorno (N, 2) en mm en cada paso del ciclo
    fixed: bool = False
    teeth: int = 0  # engranajes: cantidad de dientes
    layer: int = -1


@dataclass
class Rod:
    """Un cilindro que atraviesa piezas: eje, pivote, pasador, pasador motriz o guía."""

    name: str
    kind: str  # "eje" | "pivote" | "pasador" | "motriz" | "guia"
    group: str  # "mec" o "fig" (el motriz es "mec": nace en el mecanismo)
    path: np.ndarray  # (n_pasos, 2) en mm
    members: tuple[str, ...]  # ordenados de atrás hacia adelante después de armar las capas
    radius: float
    input: bool = False
    walls: tuple[str, ...] = ()  # "back" y/o "front" (la platina)
    z0: float = 0.0
    z1: float = 0.0
    head: tuple[float, float] | None = None  # (z inicial, z final) de la cabeza
    head_member: str | None = None  # la pieza que lleva el avellanado
    head_face: str = ""  # "bottom" o "top" de esa pieza
    glued: str | None = None  # la pieza a la que se pega (agujero sin juego)

    @property
    def xy(self) -> tuple[float, float]:
        return float(self.path[0][0]), float(self.path[0][1])


@dataclass(frozen=True)
class Spacer:
    rod: str
    x: float
    y: float
    z0: float
    z1: float
    r_in: float
    r_out: float
    path: np.ndarray


@dataclass(frozen=True)
class Sizes:
    scale: float
    thickness: float
    pin_r: float
    shaft_r: float
    clearance: float
    min_wall: float

    def spacer_r(self, r: float) -> float:
        return r + SPACER_WALL_MM

    def guard(self, r: float) -> float:
        return self.spacer_r(r) + 0.15

    def head_r(self, r: float) -> float:
        return r + HEAD_EXTRA_MM

    def bore_r(self, r: float) -> float:
        return self.head_r(r) + 0.2


@dataclass
class Geometry:
    """Piezas y cilindros del rig a lo largo del ciclo, todavía sin capas."""

    sizes: Sizes
    pieces: dict[str, Piece]
    rods: list[Rod]
    meshes: list[tuple[str, str]]
    order: tuple[tuple[str, str], ...]  # planos z pedidos por el personaje
    input_sense: float  # sentido de giro del eje de entrada (+1 antihorario)
    timed: bool
    n_steps: int


@dataclass
class Design:
    geometry: Geometry
    n_mech: int
    n_fig: int
    plate_z: float  # cara de atrás de la platina
    outline: np.ndarray  # contorno de las dos paredes
    floor_y: float
    windows: list[Polygon]
    posts: list[tuple[float, float]]
    spacers: list[Spacer]
    input_xy: tuple[float, float]
    problems: list[str] = field(default_factory=list)

    @property
    def sizes(self) -> Sizes:
        return self.geometry.sizes

    @property
    def pieces(self) -> dict[str, Piece]:
        return self.geometry.pieces

    @property
    def rods(self) -> list[Rod]:
        return self.geometry.rods

    @property
    def ok(self) -> bool:
        return not self.problems

    def piece_z(self, name: str) -> tuple[float, float]:
        p = self.pieces[name]
        t = self.sizes.thickness
        base = WALL_MM + PLAY_MM / 2.0 if p.group == "mec" else self.plate_z + PLATE_MM
        return base + p.layer * t, base + (p.layer + 1) * t

    @property
    def relief(self) -> Any:
        """Contorno (shapely) de las piezas fijas del personaje, el relieve de la platina."""
        polys = [_poly(p.shapes[0]) for p in self.pieces.values() if p.fixed]
        return unary_union(polys) if polys else Polygon()


def _poly(ring) -> Polygon:
    p = Polygon(np.asarray(ring, dtype=float))
    return p if p.is_valid else p.buffer(0)


def _ring(poly: Polygon) -> np.ndarray:
    return np.asarray(poly.exterior.coords)[:-1]


def disc(x: float, y: float, r: float) -> Polygon:
    return Point(x, y).buffer(r, quad_segs=SEG)


def swept(path: np.ndarray, r: float) -> Any:
    """Lo que barre un disco de radio ``r`` a lo largo de ``path``."""
    pts = [(float(a), float(b)) for a, b in path]
    if np.ptp(path, axis=0).max() < 1e-6:
        return disc(*pts[0], r)
    # tramo por tramo: engrosar de una sola vez una línea que vuelve sobre sí misma (la ranura de
    # una corredera) deja huecos
    closed = [*pts, pts[0]]
    return unary_union(
        [LineString(seg).buffer(r, quad_segs=SEG) for seg in zip(closed, closed[1:], strict=False)]
    )


# --- geometría --------------------------------------------------------------------------------


def _wheels(sizes: Sizes, c1, c2, ratio: float, label: str) -> tuple[list[Gear], list[float]]:
    """Engranajes (en mm) que unen las dos manivelas de un 5-bar con la relación ``ratio``
    (ω₂/ω₁), y su ángulo de montaje. Con ``ratio`` negativo engranan directo; con positivo
    llevan un engranaje loco en el medio para girar para el mismo lado."""
    d = float(np.hypot(c2[0] - c1[0], c2[1] - c1[1]))
    k = abs(ratio)
    gears: list[Gear] | None = None
    for z2 in (24, 20, 16, 14, 12, 10):
        z1 = k * z2
        if abs(z1 - round(z1)) > 1e-9 or round(z1) < 10:
            continue
        z1 = int(round(z1))
        if ratio < 0:
            m = 2.0 * d / (z1 + z2)
            a = Gear(float(c1[0]), float(c1[1]), z1, m)
            b = Gear(float(c2[0]), float(c2[1]), z2, m)
            gears = [a, b]
        else:
            zi = 12
            m = d / ((z1 + z2) / 2.0 + 3.0)  # las dos ruedas casi se tocan: el loco va al lado
            a = Gear(float(c1[0]), float(c1[1]), z1, m)
            b = Gear(float(c2[0]), float(c2[1]), z2, m)
            gears = None
            for side in (1, -1):
                inner = connect(a, b, [zi], side)
                if inner is not None:
                    gears = [a, *inner, b]
                    break
        if gears is not None and gears[0].module >= MIN_MODULE_MM:
            break
    if gears is None:
        raise DesignError(f"{label}: no hay engranajes que den la relación {ratio:g} entre ejes")
    return gears, chain_phases(tuple(gears))


def _spin(ring: np.ndarray, center, angles) -> tuple[np.ndarray, ...]:
    """``ring`` girado cada uno de ``angles`` alrededor de ``center``: el mismo contorno en todos
    los pasos, así cada vértice es el mismo punto de la pieza en todo el ciclo."""
    center = np.asarray(center, dtype=float)
    rel = ring - center
    out = []
    for a in angles:
        c, s = math.cos(a), math.sin(a)
        out.append(rel @ np.array([[c, s], [-s, c]]) + center)
    return tuple(out)


def _bar_shapes(center, tips: np.ndarray, width: float) -> tuple[np.ndarray, ...]:
    """Un brazo del eje ``center`` al pasador que recorre ``tips``."""
    ends = MultiPoint([tuple(center), tuple(tips[0])]).convex_hull
    ring = _ring(ends.buffer(width / 2.0, quad_segs=SEG))
    return _spin(ring, center, _turn(tips, center))


def _turn(path: np.ndarray, center) -> np.ndarray:
    """Cuánto giró, desde el primer paso, el punto ``path`` alrededor de ``center``."""
    a = np.unwrap(np.arctan2(path[:, 1] - center[1], path[:, 0] - center[0]))
    return a - a[0]


def _rigid_error(shapes: tuple[np.ndarray, ...]) -> float:
    """Cuánto se aparta ``shapes`` de ser un mismo contorno movido sin deformarse, vértice a
    vértice (mm)."""
    base = shapes[0] - shapes[0].mean(axis=0)
    worst = 0.0
    for shape in shapes[1:]:
        if shape.shape != base.shape:
            return math.inf
        b = shape - shape.mean(axis=0)
        a = math.atan2(
            float(np.sum(base[:, 0] * b[:, 1] - base[:, 1] * b[:, 0])), float(np.sum(base * b))
        )
        c, s = math.cos(a), math.sin(a)
        worst = max(worst, float(np.abs(base @ np.array([[c, s], [-s, c]]) - b).max()))
    return worst


def _carried(ring: np.ndarray, p: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, ...]:
    """``ring`` (en el paso 0) llevado por dos puntos de la pieza, ``p`` y ``q``."""
    turn = _turn(q - p + p[0], p[0])
    return tuple(
        _spin(ring, p[0], [a])[0] + (p[k] - p[0]) for k, a in enumerate(turn)
    )


def _near(a, b, tol: float = 1e-4) -> bool:
    return math.hypot(a[0] - b[0], a[1] - b[1]) < tol


def geometry(rig: Any, sizes: Sizes, *, n_steps: int, input_side: str | None = "right",
             timing: Any = None, timed_mechanism: int | None = None) -> Geometry:  # fmt: skip
    """Las piezas y cilindros de ``rig`` en ``n_steps`` pasos del ciclo, en mm."""
    s = sizes.scale
    # con un solo eje de entrada la manivela de mano va directo a él: no hacen falta engranajes
    # que lo alejen (y el del extremo tapaba al otro eje de los mecanismos de engranajes)
    if timed_mechanism is None and len(rig_axes(rig).members) == 1:
        input_side = None
    train, axes = plan_input_train(rig, input_side, timed=timed_mechanism)
    link_width = 2.0 * (sizes.bore_r(max(sizes.pin_r, 0.0)) + sizes.min_wall)
    prob = build_layer_problem(
        rig, train, axes, n_steps=n_steps, gear_profile="involute", timing=timing,
        link_width=link_width / s, part_thickness=sizes.thickness / s,
        link_thickness=sizes.thickness / s, gear_thickness=sizes.thickness / s,
        pin_radius=sizes.pin_r / s, axle_radius=sizes.shaft_r / s,
    )  # fmt: skip
    if train.problems:
        raise DesignError("la red de engranajes no se puede armar: " + "; ".join(train.problems))

    char = {p.name: p for p in rig.character.parts}
    pieces: dict[str, Piece] = {}
    for body in prob.bodies:
        part = char.get(body.name)
        pieces[body.name] = Piece(
            body.name,
            "mec" if part is None else "fig",
            tuple(np.asarray(sh) * s for sh in body.shapes),
            fixed=part is not None and part.fixed,
        )
    spins = [gear_rotations(train, 2.0 * math.pi * k / n_steps) for k in range(n_steps)]
    for ci, conn in enumerate(train.connections):
        for gi, g in enumerate(conn.gears):
            piece = pieces[f"engranaje {ci + 1}.{gi + 1}"]
            piece.teeth = g.teeth
            first = spins[0][ci][gi]
            piece.shapes = _spin(
                outline(g, first, "involute") * s, (g.x * s, g.y * s),
                [turn[ci][gi] - first for turn in spins],
            )  # fmt: skip
    meshes = list(prob.meshes)

    # puntos de la bancada de los mecanismos (no del chasis del personaje) y quién cuelga de ellos
    fixed_comps = {c.comp for c in rig.asm.constraints if isinstance(c, FixedState)}
    grounds: list[tuple[float, float]] = []
    state0 = rig.start_state()
    for c in rig.asm.constraints:
        if not isinstance(c, PinConstraint):
            continue
        for comp, pt in ((c.a, c.pa), (c.b, c.pb)):
            if comp in fixed_comps and comp >= rig.n_char:
                p = world_point(state0, comp, pt) * s
                grounds.append((float(p[0]), float(p[1])))

    def on_ground(path: np.ndarray) -> bool:
        return np.ptp(path, axis=0).max() < 1e-4 and any(_near(path[0], g) for g in grounds)

    def still(x: float, y: float) -> np.ndarray:
        return np.tile((x, y), (n_steps, 1)).astype(float)

    axle_pins = {a.pin for a in prob.axles if a.pin is not None}
    pins = [
        (tuple(p.members), np.asarray(p.path) * s)
        for k, p in enumerate(prob.pins)
        if k not in axle_pins
    ]
    shafts: list[list[Any]] = [
        [a.name, (a.x * s, a.y * s), list(a.members), a.input] for a in prob.axles
    ]
    if not train.connections:  # sin red, el eje del primer mecanismo es la entrada
        axis = rig_axes(rig).axes[0]
        at = (axis.x * s, axis.y * s)
        found = next((sh for sh in shafts if _near(sh[1], at)), None)
        if found is None:
            raise DesignError("no encuentro el eje de entrada")
        found[3] = True
    frame: list[tuple[tuple[float, float], list[str]]] = []
    for wp in prob.wall_pins:
        xy = (wp.x * s, wp.y * s)
        if any(_near(xy, sh[1]) and wp.body in sh[2] for sh in shafts):
            continue
        for pos, names in frame:
            if _near(pos, xy):
                names.append(wp.body)
                break
        else:
            frame.append((xy, [wp.body]))

    # 5-bar: cada «disco con manivela» pasa a ser un engranaje dentado y una manivela, pegados
    # al mismo eje
    geared = [s_ for s_ in rig.subs if hasattr(s_.mechanism, "gear_radii")]
    all_old = {
        f"{s_.name}:{rig.asm.components[s_.first + g].name}"
        for s_ in geared
        for g in (s_.mechanism.gear1, s_.mechanism.gear2)
    }
    linked: list[tuple[np.ndarray, np.ndarray, float]] = []  # ejes que ya tienen engranajes
    for sub in geared:
        mech = sub.mechanism
        comps = rig.asm.components
        old = [f"{sub.name}:{comps[sub.first + g].name}" for g in (mech.gear1, mech.gear2)]
        if not all(n in pieces for n in old):
            raise DesignError(f"{sub.name}: no encuentro sus dos engranajes")
        centers = [
            world_point(state0, sub.first + g, (0.0, 0.0)) * s for g in (mech.gear1, mech.gear2)
        ]
        tips = []
        for j, name in enumerate(old):
            r = (mech.r1, mech.r2)[j] * s
            found = [
                path for members, path in pins
                if name in members and abs(math.hypot(*(path[0] - centers[j])) - r) < 1e-3
            ]  # fmt: skip
            if not found:
                raise DesignError(f"{sub.name}: no encuentro el pasador de la manivela {j + 1}")
            tips.append(found[0])
        # otro mecanismo ya une estos dos ejes con la misma relación (el bípedo): alcanza con sus
        # engranajes, a este le bastan las manivelas
        shared = any(
            _near(a, centers[0]) and _near(b, centers[1]) and r == mech.ratio
            for a, b, r in linked
        )
        gears, phases = (
            ([], []) if shared else _wheels(sizes, centers[0], centers[1], mech.ratio, sub.name)
        )
        linked.append((centers[0], centers[1], mech.ratio))
        turn1 = _turn(tips[0], centers[0])
        names = [] if shared else [f"{sub.name}:rueda1"]
        if len(gears) == 3:
            names.append(f"{sub.name}:loco")
        if not shared:
            names.append(f"{sub.name}:rueda2")
        for i, (g, phase, wname) in enumerate(zip(gears, phases, names, strict=True)):
            turns = turn1 * ((-1.0) ** i * gears[0].teeth / g.teeth)
            pieces[wname] = Piece(
                wname, "mec",
                _spin(outline(g, phase, "involute"), (g.x, g.y), turns), teeth=g.teeth,
            )  # fmt: skip
        meshes = [m for m in meshes if set(m) != set(old)]
        meshes += list(zip(names, names[1:], strict=False))
        # la manivela va en la propia rueda si el pasador entra dentro del pie de los dientes;
        # si no, es un brazo aparte, pegado al mismo eje
        rename: dict[str, str] = {}
        wheel = {} if shared else dict(zip(old, (names[0], names[-1]), strict=True))
        for j, name in enumerate(old):
            reach = math.hypot(*(tips[j][0] - centers[j])) + sizes.bore_r(sizes.pin_r)
            if not shared and reach + MIN_BORE_WALL_MM <= root_radius(gears[(0, -1)[j]]):
                rename[name] = wheel[name]
            else:
                rename[name] = f"{sub.name}:manivela{j + 1}"
                pieces[rename[name]] = Piece(
                    rename[name], "mec", _bar_shapes(centers[j], tips[j], link_width)
                )
            del pieces[name]
        pins = [(tuple(rename.get(n, n) for n in members), path) for members, path in pins]
        def parts(name: str, wheel: dict = wheel, rename: dict = rename) -> list[str]:
            """Lo que queda pegado al eje en el lugar del disco ``name``."""
            return ([wheel[name]] if name in wheel else []) + [rename[name]]

        for sh in shafts:
            for name in old:
                if name in sh[2]:
                    sh[2] = [n for n in sh[2] if n != name] + parts(name)
        rest = []
        for pos, members in frame:
            hit = [n for n in members if n in old]
            if not hit:
                rest.append((pos, members))
                continue
            keep = [n for n in members if n not in old]
            new = list(dict.fromkeys(x for n in hit for x in parts(n)))
            for sh in shafts:
                if _near(sh[1], pos):
                    sh[2] += new
                    break
            else:
                shafts.append([f"eje2 {sub.name}", pos, new, False])
            if any(n not in all_old for n in keep):
                raise DesignError(f"{sub.name}: el eje del segundo engranaje choca con un pivote")
            if keep:  # los discos de otro mecanismo sobre el mismo eje
                rest.append((pos, keep))
        frame = rest
        if len(gears) == 3:
            idler = gears[1]
            shafts.append([f"loco {sub.name}", (idler.x, idler.y), [names[1]], False])

    # los eslabones de tres puntas salen con los vértices en otro orden según el paso: se rehacen
    # moviendo el contorno del primer paso con dos de sus pasadores
    for name, piece in pieces.items():
        if piece.group != "mec" or piece.teeth or _rigid_error(piece.shapes) < 1e-6:
            continue
        held = [path for members, path in pins if name in members]
        held += [still(*xy) for _n, xy, members, _i in shafts if name in members]
        held += [still(*xy) for xy, members in frame if name in members]
        if len(held) < 2:
            raise DesignError(f"{name}: no sé cómo se mueve (tiene menos de dos uniones)")
        p, q = max(
            itertools.combinations(held, 2),
            key=lambda pq: float(np.hypot(*(pq[0][0] - pq[1][0]))),
        )
        piece.shapes = _carried(piece.shapes[0], p, q)

    rods: list[Rod] = []
    for name, (x, y), members, is_input in shafts:
        rods.append(
            Rod(f"eje {name}", "eje", "mec", still(x, y), tuple(dict.fromkeys(members)),
                sizes.shaft_r, input=is_input)
        )  # fmt: skip
    for (x, y), members in frame:
        rods.append(
            Rod("", "pivote", "mec", still(x, y), tuple(dict.fromkeys(members)), sizes.pin_r)
        )
    for listed, path in pins:
        joined = tuple(listed)
        groups = {pieces[n].group for n in joined}
        if on_ground(path) and groups == {"mec"}:
            rods.append(Rod("", "pivote", "mec", path, joined, sizes.pin_r))
        elif groups == {"mec", "fig"}:
            rods.append(Rod("", "motriz", "mec", path, joined, sizes.pin_r))
        elif groups == {"mec"}:
            rods.append(Rod("", "pasador", "mec", path, joined, sizes.pin_r))
        else:
            kind = "pivote" if any(pieces[n].fixed for n in joined) else "pasador"
            rods.append(Rod("", kind, "fig", path, joined, sizes.pin_r))

    slides = [c for c in rig.asm.constraints if isinstance(c, PointOnLine)]
    if slides:  # correderas: un pasador del eslabón que corre por una ranura de la pared
        cyc = rig.asm.trace_cycle(state0, 360)
        if not cyc.ok:
            raise DesignError(f"no se pudo recorrer el ciclo: {cyc.reason}")
        states = cyc.states[[round(i * 360 / n_steps) % 360 for i in range(n_steps)]]
        comps = rig.asm.components
        for c in slides:
            subname = next(
                sub.name for sub in rig.subs if sub.first <= c.a < sub.first + sub.n_comp
            )
            link = f"{subname}:{comps[c.a].name}"
            path = np.array([world_point(st, c.a, c.pa) for st in states]) * s
            rods.append(Rod("", "guia", "mec", path, (link,), sizes.pin_r))

    count: dict[str, int] = {}
    for rod in rods:
        if not rod.name:
            count[rod.kind] = count.get(rod.kind, 0) + 1
            rod.name = f"{rod.kind} {count[rod.kind]}"

    sense = 1.0
    if train.connections:
        sense = 1.0 if train.axes[train.root].same_direction else -1.0
    elif rig.subs[0].drive.ratio < 0:
        sense = -1.0
    order = tuple(
        (a, b) for a, b in z_order(rig) if not (pieces[a].fixed or pieces[b].fixed)
    )
    return Geometry(sizes, pieces, rods, meshes, order, sense, bool(timing), n_steps)


# --- capas ------------------------------------------------------------------------------------


def _assign(geo: Geometry, group: str) -> int:
    """Capa de cada pieza de ``group`` (la escribe en la pieza) y cuántas capas salieron."""
    sizes = geo.sizes
    pieces = [p for p in geo.pieces.values() if p.group == group]
    fixed = [p.name for p in pieces if p.fixed]
    bodies = [
        Body(p.name, p.shapes, sizes.thickness, 0 if p.fixed else None) for p in pieces
    ]
    names = {p.name for p in pieces}
    pins: list[Pin] = []
    for rod in geo.rods:
        members = tuple(n for n in rod.members if n in names)
        if not members:
            continue
        kw: dict[str, Any] = {"radius": rod.radius, "guard": sizes.guard(rod.radius)}
        if rod.kind == "eje":
            kw |= {"open_end": True, "side": "bottom" if rod.input else None}
        elif rod.kind == "motriz":
            kw |= {"open_end": True, "side": "top" if group == "mec" else "bottom"}
            if group == "fig":
                kw["ignore"] = tuple(fixed)
        elif rod.kind == "guia":
            kw |= {"open_end": True}
        elif rod.kind == "pivote":
            if group == "mec":
                kw |= {"open_end": True}
            else:  # se pega en la platina
                kw |= {"open_end": True, "side": "bottom"}
        pins.append(Pin(members, rod.path, **kw))
    meshes = [(a, b) for a, b in geo.meshes if a in names and b in names]
    meshes += [(fixed[0], other) for other in fixed[1:]]  # las fijas, en la misma capa
    order = [(a, b) for a, b in geo.order if a in names and b in names]
    plan = assign_layers(bodies, pins, max_layers=MAX_LAYERS, meshes=meshes, order=order)
    if not plan.ok and order:
        plan = assign_layers(bodies, pins, max_layers=MAX_LAYERS, meshes=meshes)
    if not plan.ok:
        what = "el mecanismo" if group == "mec" else "el personaje"
        raise DesignError(f"{what} no se puede repartir en capas sin choques ({MAX_LAYERS} máx.)")
    for name, layer in plan.layers.items():
        geo.pieces[name].layer = layer
    return plan.n_layers


def assign(geo: Geometry) -> tuple[int, int]:
    return _assign(geo, "mec"), _assign(geo, "fig")


# --- apoyo de los ejes y alturas --------------------------------------------------------------


def _occupancy(geo: Geometry, n_mech: int) -> list[list[tuple[str, frozenset, Any]]]:
    """Por capa del mecanismo: (dueño, piezas de ese dueño, lo que barre)."""
    out: list[list[tuple[str, frozenset, Any]]] = [[] for _ in range(n_mech)]
    for p in geo.pieces.values():
        if p.group == "mec":
            sweep = unary_union([_poly(sh) for sh in p.shapes])
            out[p.layer].append((p.name, frozenset((p.name,)), sweep))
    for rod in geo.rods:
        layers = [geo.pieces[n].layer for n in rod.members if geo.pieces[n].group == "mec"]
        if not layers:
            continue
        lo, hi = min(layers), max(layers)
        if rod.kind == "motriz":
            hi = n_mech - 1
        if rod.input:
            lo = 0
        area = swept(rod.path, geo.sizes.guard(rod.radius))
        for k in range(lo, hi + 1):
            out[k].append((rod.name, frozenset(rod.members), area))
    return out


def _free_sides(geo: Geometry, occ, rod: Rod, n_mech: int) -> tuple[bool, bool]:
    """(¿llega a la pared trasera?, ¿llega a la platina?) sin cruzar nada que se mueva."""
    layers = [geo.pieces[n].layer for n in rod.members]
    area = swept(rod.path, geo.sizes.guard(rod.radius))

    def clear(rng: range) -> bool:
        for k in rng:
            for owner, _members, other in occ[k]:
                if owner == rod.name or owner in rod.members:
                    continue
                if area.intersects(other) and area.intersection(other).area > 1e-6:
                    return False
        return True

    return clear(range(0, min(layers))), clear(range(max(layers) + 1, n_mech))


def _stack(design: Design) -> None:
    """Paredes que sostienen cada cilindro, sus alturas y sus cabezas."""
    geo, sizes = design.geometry, design.sizes
    occ = _occupancy(geo, design.n_mech)
    pz = design.plate_z
    front = pz + PLATE_MM
    relief = design.relief

    def face_at(xy) -> float:
        """Altura de la cara de adelante de la platina en ``xy`` (con o sin relieve)."""
        return front + (sizes.thickness if relief.intersects(Point(xy)) else 0.0)

    for rod in design.rods:
        rod.members = tuple(sorted(rod.members, key=lambda n: design.piece_z(n)[0]))
        lo_name, hi_name = rod.members[0], rod.members[-1]
        lo = design.piece_z(lo_name)[0]
        hi = design.piece_z(hi_name)[1]

        def head_on(name: str, face: str, rod: Rod = rod) -> tuple[float, float]:
            z0, z1 = design.piece_z(name)
            at = z0 + 0.2 if face == "bottom" else z1 - 0.2 - HEAD_MM
            head = (at, at + HEAD_MM)
            rod.head, rod.head_member, rod.head_face = head, name, face
            return head

        if rod.group == "fig":
            fixed = [n for n in rod.members if design.pieces[n].fixed]
            if fixed:  # pegado en la platina, cabeza arriba
                rod.z1 = head_on(hi_name, "top")[1]
                rod.walls, rod.glued = ("front",), fixed[0]
                rod.z0 = front - FRONT_BLIND_MM + 0.1
            else:
                rod.glued = hi_name
                rod.z0, rod.z1 = head_on(lo_name, "bottom")[0], hi
            continue
        if rod.kind == "motriz":
            rod.glued = hi_name
            rod.z0, rod.z1 = head_on(lo_name, "bottom")[0], hi
            continue
        if rod.kind == "pasador":
            rod.glued = hi_name
            rod.z0, rod.z1 = head_on(lo_name, "bottom")[0], hi
            continue
        back_ok, front_ok = _free_sides(geo, occ, rod, design.n_mech)
        if rod.input and not back_ok:
            design.problems.append("el eje de entrada no tiene paso libre hacia atrás")
        if not (back_ok or front_ok):
            design.problems.append(f"{rod.name}: no llega a ninguna pared sin cruzar piezas")
            back_ok = True
        blind_back = WALL_MM - BLIND_MM + 0.1
        blind_front = pz + BLIND_MM - 0.1
        if rod.kind == "eje":
            if rod.input:
                rod.walls = ("back", "front") if front_ok else ("back",)
                rod.z0 = -(CRANK_GAP_MM + CRANK_THICK_MM)
                rod.z1 = blind_front if front_ok else hi
            elif back_ok and front_ok:
                rod.walls, rod.z0, rod.z1 = ("back", "front"), blind_back, blind_front
            elif back_ok:  # cabeza hundida en la cara de atrás de la pared
                rod.walls, rod.head = ("back",), (0.2, 0.2 + HEAD_MM)
                rod.z0, rod.z1 = 0.2, hi
            else:  # cabeza por delante de la platina
                face = face_at(rod.xy)
                rod.walls, rod.head = ("front",), (face - 0.2 - HEAD_MM, face - 0.2)
                rod.z0, rod.z1 = lo, face - 0.2
        elif rod.kind == "pivote":
            if back_ok and front_ok:
                rod.walls, rod.z0, rod.z1 = ("back", "front"), blind_back, blind_front
            elif back_ok:
                rod.z1 = head_on(hi_name, "top")[1]
                rod.walls, rod.z0 = ("back",), blind_back
            else:
                rod.z0 = head_on(lo_name, "bottom")[0]
                rod.walls, rod.z1 = ("front",), blind_front
        else:  # guía
            rod.glued = hi_name
            if back_ok:
                rod.walls, rod.head = ("back",), (0.2, 0.2 + HEAD_MM)
                rod.z0, rod.z1 = 0.2, hi
            else:
                face = face_at(rod.xy)
                rod.walls, rod.head = ("front",), (face - 0.2 - HEAD_MM, face - 0.2)
                rod.z0, rod.z1 = lo, face - 0.2


def _spacers(design: Design) -> list[Spacer]:
    out: list[Spacer] = []
    sizes, pz = design.sizes, design.plate_z
    for rod in design.rods:
        filled = [design.piece_z(n) for n in rod.members]
        if "back" in rod.walls:
            filled.append((0.0, WALL_MM))
        if "front" in rod.walls:
            filled.append((pz, pz + PLATE_MM))
            if rod.group == "fig" and any(design.pieces[n].fixed for n in rod.members):
                filled.append((pz, pz + PLATE_MM + sizes.thickness))
        if rod.input:
            filled.append((-(CRANK_GAP_MM + CRANK_THICK_MM), -CRANK_GAP_MM))
        filled.sort()
        top = filled[0][1]
        for a, b in filled[1:]:
            a_clip = min(a, rod.z1)
            if a_clip - max(top, rod.z0) >= 0.5:
                out.append(
                    Spacer(rod.name, *rod.xy, max(top, rod.z0), a_clip - 0.1,
                           rod.radius + sizes.clearance, sizes.spacer_r(rod.radius), rod.path)
                )  # fmt: skip
            top = max(top, b)
    return out


def _frame(design: Design) -> None:
    """Ventanas, contorno de las paredes, postes y altura del piso."""
    geo, sizes = design.geometry, design.sizes
    design.windows = [
        swept(r.path, sizes.spacer_r(r.radius) + 0.4).convex_hull
        for r in design.rods
        if r.kind == "motriz"
    ]
    mech: list[Any] = []
    fig: list[Any] = []
    for p in geo.pieces.values():
        target = mech if p.group == "mec" else fig
        target.extend(_poly(sh) for sh in p.shapes)
    for rod in design.rods:
        (mech if rod.group == "mec" else fig).append(swept(rod.path, sizes.guard(rod.radius)))
    mx0, my0, mx1, my1 = unary_union([*mech, *design.windows]).bounds
    off = POST_R_MM + 1.5
    design.posts = [(mx0 - off, my0 - off), (mx1 + off, my0 - off),
                    (mx0 - off, my1 + off), (mx1 + off, my1 + off)]  # fmt: skip
    fixed_pins = [
        disc(*r.xy, sizes.guard(r.radius))
        for r in design.rods
        if r.group == "fig" and r.kind == "pivote"
    ]
    relief = design.relief
    inside = [disc(x, y, POST_R_MM + 2.0) for x, y in design.posts]
    inside += fixed_pins + ([relief] if not relief.is_empty else [])
    x0, y0, x1, y1 = unary_union(inside).bounds
    ix, iy = design.input_xy
    fig_y0 = unary_union(fig).bounds[1] if fig else y0
    design.floor_y = float(
        min(my0 - off - POST_R_MM - 2.0, fig_y0 - 1.0, iy - CRANK_MM - CRANK_WIDTH_MM, y0)
    )
    x0, x1 = min(x0, ix - 8.0), max(x1, ix + 8.0)
    design.outline = _ring(box(x0 - 1.0, design.floor_y - SLOT_MM, x1 + 1.0, y1 + 1.0))


def _checks(design: Design) -> None:
    """Paredes de material suficientes alrededor de los agujeros y ventanas que no rompan nada."""
    sizes = design.sizes
    for rod in design.rods:
        for name in rod.members:
            piece = design.pieces[name]
            poly = _poly(piece.shapes[0])
            x, y = rod.xy
            grow = TIGHT_MM if name == rod.glued or rod.kind == "eje" else sizes.clearance
            if not poly.buffer(-sizes.min_wall).contains(disc(x, y, rod.radius + grow)):
                design.problems.append(
                    f"{name}: queda menos de {sizes.min_wall:g} mm de pared junto a {rod.name}"
                )
            elif rod.head_member == name and not poly.buffer(-MIN_BORE_WALL_MM).contains(
                disc(x, y, sizes.bore_r(rod.radius))
            ):
                design.problems.append(
                    f"{name}: es muy angosta para hundir la cabeza de {rod.name}; "
                    "subí la escala"
                )
    modules = [
        float(np.linalg.norm(p.shapes[0] - p.shapes[0].mean(axis=0), axis=1).max())
        / (p.teeth / 2.0 + 1.0)
        for p in design.pieces.values()
        if p.teeth
    ]
    if modules and min(modules) < MIN_MODULE_MM * 0.95:
        design.problems.append(
            f"hay dientes de módulo {min(modules):.2f} mm, muy finos para imprimir; "
            "subí la escala"
        )

    windows = unary_union(design.windows) if design.windows else Polygon()
    if windows.is_empty:
        return
    holes: list[tuple[str, Any]] = [
        (r.name, disc(*r.xy, r.radius + sizes.clearance))
        for r in design.rods
        if "front" in r.walls
    ]
    holes += [("un poste", disc(x, y, POST_R_MM)) for x, y in design.posts]
    for name, hole in holes:
        if windows.distance(hole) < sizes.min_wall:
            design.problems.append(f"la ventana de un pasador motriz rompe el agujero de {name}")
    plate = _poly(design.outline).difference(windows)
    if plate.geom_type != "Polygon":
        design.problems.append("las ventanas de los pasadores motrices parten la platina")


def hole_gaps(geo: Geometry) -> list[tuple[float, float, str]]:
    """Por cada par de cilindros que atraviesan una misma pieza: distancia entre sus ejes, la
    mínima para que los agujeros (con el avellanado de una cabeza) no se rompan, y la pieza."""
    sizes = geo.sizes

    def radii(rod: Rod) -> tuple[float, float]:
        grow = TIGHT_MM if rod.kind == "eje" else sizes.clearance
        hole = rod.radius + grow
        return hole, hole if rod.kind == "eje" else max(hole, sizes.bore_r(rod.radius))

    out = []
    for a, b in itertools.combinations(geo.rods, 2):
        shared = [n for n in a.members if n in b.members]
        if not shared:
            continue
        (ha, ba), (hb, bb) = radii(a), radii(b)
        need = max(ha + bb, ba + hb) + MIN_BORE_WALL_MM
        out.append((math.hypot(a.xy[0] - b.xy[0], a.xy[1] - b.xy[1]), need, shared[0]))
    return out


def minimum_scale(geo: Geometry) -> tuple[float, str]:
    """La escala (mm por unidad) con la que todos los agujeros quedan separados, y la pieza que
    la impone. Las distancias crecen con la escala; los agujeros no."""
    need_scale, where = 0.0, ""
    for gap, need, name in hole_gaps(geo):
        if gap < 1e-6:
            raise DesignError(f"{name}: tiene dos agujeros en el mismo punto")
        if geo.sizes.scale * need / gap > need_scale:
            need_scale, where = geo.sizes.scale * need / gap, name
    return need_scale, where


def design_automaton(
    rig: Any,
    sizes: Sizes,
    *,
    n_steps: int = 72,
    auto_scale: bool = True,
    max_scale: float = MAX_SCALE,
    verify: bool = True,
    **geometry_kwargs: Any,
) -> Design:
    """El autómata de ``rig``. Con ``auto_scale`` agranda la escala lo necesario para que quepan
    ejes y pasadores (hasta ``max_scale``). Con ``verify`` agrega a ``problems`` lo que encuentre
    la comprobación independiente (movilidad y choques)."""
    scale = sizes.scale
    for _attempt in range(4):
        geo = geometry(rig, replace(sizes, scale=scale), n_steps=n_steps, **geometry_kwargs)
        need, where = minimum_scale(geo)
        if need <= scale + 1e-9:
            break
        if not auto_scale:
            raise DesignError(
                f"{where}: sus agujeros quedan demasiado juntos; hace falta una escala de "
                f"{math.ceil(need)} mm por unidad"
            )
        if need > max_scale:
            raise DesignError(
                f"{where}: haría falta una escala de {math.ceil(need)} mm por unidad para que "
                f"quepan sus agujeros (el máximo es {max_scale:g})"
            )
        scale = float(math.ceil(need + 0.5))
    else:
        raise DesignError("no encuentro una escala en la que quepan los agujeros")
    design = build_design(geo)
    if verify and not design.problems:
        from mechchar.export.automaton_verify import verification_problems

        design.problems += verification_problems(design)
    return design


def build_design(geo: Geometry) -> Design:
    """Reparte en capas y arma el diseño. ``DesignError`` si no hay forma de armarlo; lo que se
    puede construir pero hay que revisar queda en ``Design.problems``."""
    n_mech, n_fig = assign(geo)
    t = geo.sizes.thickness
    plate_z = WALL_MM + PLAY_MM + n_mech * t
    inputs = [r for r in geo.rods if r.input]
    if not inputs:
        raise DesignError("no hay un eje de entrada")
    design = Design(
        geo, n_mech, n_fig, plate_z, np.zeros((0, 2)), 0.0, [], [], [], inputs[0].xy
    )
    _stack(design)
    design.spacers = _spacers(design)
    _frame(design)
    _checks(design)
    design.problems = list(dict.fromkeys(design.problems))
    return design


def automaton_layers(design: Design) -> Any:
    """El diseño como un ``RigLayers`` para la vista 3D: de abajo hacia arriba la pared trasera,
    el mecanismo, la platina (con las piezas fijas del personaje) y las piezas móviles del
    personaje."""
    from mechchar.core.layerbuild import LayerProblem
    from mechchar.core.layerplan import PlacedBody, RigLayers
    from mechchar.core.layers import Body, LayerPlan

    pz, t = design.plate_z, design.sizes.thickness
    wall = (np.asarray(design.outline, dtype=float),)
    plate = design.n_mech + 1
    entries: list[tuple[str, tuple[np.ndarray, ...], int, float, float]] = [
        ("pared trasera", wall, 0, 0.0, WALL_MM),
        ("platina", wall, plate, pz, pz + PLATE_MM),
    ]
    for name, piece in design.pieces.items():
        z0, z1 = design.piece_z(name)
        if piece.group == "mec":
            layer = piece.layer + 1
        else:  # las fijas van fundidas en la platina
            layer = plate if piece.fixed else plate + 1 + piece.layer
        entries.append((name, piece.shapes, layer, z0, z1))
    n_layers = 1 + max(e[2] for e in entries)
    bodies = tuple(Body(n, shapes, thickness=z1 - z0) for n, shapes, _l, z0, z1 in entries)
    layer_z = tuple(
        min((e[3] for e in entries if e[2] == k), default=0.0) for k in range(n_layers)
    )
    thickness = tuple(
        max((e[4] for e in entries if e[2] == k), default=t) - layer_z[k] for k in range(n_layers)
    )
    plan = LayerPlan({e[0]: e[2] for e in entries}, n_layers, 0, True, tuple(design.problems))
    problem = LayerProblem(bodies, (), (), design.geometry.n_steps, ())
    placed = tuple(PlacedBody(n, layer, z0, z1) for n, _s, layer, z0, z1 in entries)
    return RigLayers(problem, plan, thickness, layer_z, placed, False, ())

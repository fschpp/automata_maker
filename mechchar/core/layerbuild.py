"""Del rig y la red de engranajes al problema de capas (M6, bundle 2). Sin GTK.

``build_layer_problem`` recorre un ciclo del ``MultiRig`` y arma lo que ``layers.assign_layers``
necesita: las piezas con su contorno en cada paso, los pasadores con su recorrido y los pares de
engranajes que engranan.

* **Piezas del personaje**: su contorno (``Character.part_polygon``), fijas o no.
* **Engranajes del mecanismo** (el 5-bar): los dos engranajes engranan entre sí, así que van como
  ``meshes`` (misma capa, sin chocar entre ellos).
* **Eslabones de los mecanismos**: los eslabones son segmentos, no tienen polígono; se les da
  ancho (``link_width``): el casco convexo de los puntos donde se clavan sus pasadores, con ese
  ancho. Un engranaje del mecanismo (el 5-bar con dos engranajes) suma su disco. Las bancadas de
  los mecanismos (componentes de estado fijo) no son piezas: son el soporte (M8).
* **Pasadores**: cada pasador entre dos piezas con cuerpo; los que comparten el mismo punto de
  una pieza (tres eslabones en un mismo pasador) son uno solo con varios miembros. Un pasador
  contra una pieza sin cuerpo (la bancada) es un eje que entra a la pared y no se modela acá.
* **Red de engranajes** (opcional): cada engranaje con sus dientes girando con el eje de entrada,
  los vecinos de cada cadena como ``meshes``, y un eje común por cada eje con engranajes que
  une los engranajes de ese eje y las manivelas de los mecanismos que lo comparten.
* **Ejes cilíndricos** (``LayerProblem.axles``, M7): uno por cada punto donde gira algo de la red,
  con las piezas que lleva. Los que unen dos piezas o más son además un ``Pin`` del problema (el
  solver cuida que nada se meta entre ellas); los de una sola pieza —un engranaje intermedio, o
  la manivela de un mecanismo sin engranajes— no condicionan las capas y solo existen para
  exportarlos. Uno es el **eje de entrada** (el del mecanismo ``root``): el que recibe la manivela
  o el motor.

No se asigna ninguna capa acá (eso es ``layers.assign_layers``). ``Part.z`` del personaje no
va como capa fija (dos piezas unidas por un pivote comparten ``z`` y tienen que ir en capas
distintas) sino como **orden** entre planos: ``z_order`` da los pares ``(abajo, arriba)`` que
``assign_layers(order=...)`` respeta.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from shapely.geometry import MultiPoint, Point
from shapely.ops import unary_union

from mechchar.core.assembly import Assembly, Drive, FixedState, PointOnLine, world_point
from mechchar.core.assembly import Pin as PinConstraint
from mechchar.core.gearlink import RigAxes, plan_rig_train, rig_axes, timed_connection
from mechchar.core.gearnet import GearTrain, representatives
from mechchar.core.gearshape import PROFILES, gear_rotations, outline
from mechchar.core.layers import Body, Pin
from mechchar.core.noncircular import pair_from_ratio
from mechchar.core.rig import MultiRig

CYCLE_RESOLUTION = 360  # pasos con que se recorre el ciclo antes de tomar los pedidos
KEY_DECIMALS = 9  # dos puntos locales que coinciden hasta aquí son el mismo pasador


@dataclass(frozen=True)
class AxleSpec:
    """Eje cilíndrico perpendicular a las capas, fijo en (``x``, ``y``).

    ``members``: las piezas que lleva (engranajes y manivelas). ``pin``: su índice en
    ``LayerProblem.pins`` si une dos piezas o más (entonces el solver ya lo conoce), o ``None``.
    ``input``: es el eje de entrada de la red (donde se acopla la manivela o el motor).
    ``loose``: miembros que giran sobre el eje en vez de ir fijos a él (el bastidor); su agujero
    es redondo aunque el eje sea en «D»."""

    name: str
    x: float
    y: float
    members: tuple[str, ...]
    radius: float
    input: bool = False
    pin: int | None = None
    loose: tuple[str, ...] = ()


@dataclass(frozen=True)
class LinkSpec:
    """Un eslabón recto de dos articulaciones (una barra), que se puede reemplazar por una varilla.

    ``p0`` y ``p1``: los centros de sus dos articulaciones en el primer paso (mundo).
    """

    name: str
    p0: tuple[float, float]
    p1: tuple[float, float]


@dataclass(frozen=True)
class WallPin:
    """Pivote de una pieza contra la bancada: el eje que una pared de soporte tiene que sostener."""

    body: str
    x: float
    y: float
    radius: float


@dataclass(frozen=True)
class LayerProblem:
    bodies: tuple[Body, ...]
    pins: tuple[Pin, ...]
    meshes: tuple[tuple[str, str], ...]
    n_steps: int
    axles: tuple[AxleSpec, ...] = ()
    links: tuple[LinkSpec, ...] = ()
    wall_pins: tuple[WallPin, ...] = ()


def _ring(geom) -> np.ndarray:
    """Contorno (N, 2) de un polígono de shapely, sin repetir el primer punto."""
    return np.asarray(geom.exterior.coords)[:-1]


def _disc_radii(rig: MultiRig) -> dict[int, float]:
    """Radio del engranaje de cada componente que lo tiene (el 5-bar con dos engranajes)."""
    out: dict[int, float] = {}
    for sub in rig.subs:
        mech = sub.mechanism
        if hasattr(mech, "gear_radii") and hasattr(mech, "gear1") and hasattr(mech, "gear2"):
            r1, r2 = mech.gear_radii()
            out[sub.first + mech.gear1] = float(r1)
            out[sub.first + mech.gear2] = float(r2)
    return out


def _local_points(rig: MultiRig) -> dict[int, list[tuple[float, float]]]:
    """Puntos locales de cada componente donde se clava algo (sin repetir)."""
    pts: dict[int, list[tuple[float, float]]] = {}

    def add(comp: int, p) -> None:
        q = (round(float(p[0]), KEY_DECIMALS), round(float(p[1]), KEY_DECIMALS))
        if q not in pts.setdefault(comp, []):
            pts[comp].append(q)

    for c in rig.asm.constraints:
        if isinstance(c, PinConstraint):
            add(c.a, c.pa)
            add(c.b, c.pb)
        elif isinstance(c, PointOnLine):
            add(c.a, c.pa)  # el punto que desliza; la guía es de la otra pieza
    return pts


def build_layer_problem(
    rig: MultiRig,
    train: GearTrain | None = None,
    axes: RigAxes | None = None,
    *,
    n_steps: int = 24,
    link_width: float = 0.12,
    part_thickness: float = 1.0,
    link_thickness: float = 1.0,
    gear_thickness: float = 1.0,
    pin_radius: float = 0.08,
    axle_radius: float = 0.15,
    gear_profile: str = "straight",
    support_walls: bool = False,
    timing: Mapping[int, np.ndarray] | None = None,
) -> LayerProblem:
    """Piezas, pasadores y engranajes del rig a lo largo de un ciclo.

    ``train`` y ``axes`` (de ``gearlink.plan_rig_train``) agregan la red de engranajes. Lanza
    ``ValueError`` si el ciclo del rig no se puede recorrer.

    ``support_walls``: todos los ejes (los de engranajes, los intermedios y los pivotes de piezas
    contra la bancada) entran al solver como pasadores con un extremo libre: así queda al menos un
    lado, por arriba o por abajo, por el que una pared de soporte (``support.plan_support``) los
    alcanza sin cruzar piezas. Es más restrictivo y puede pedir más capas.

    ``timing`` (``{mecanismo: φ'(θ)}``, de ``noncircular.timing_for_mechanism``): ese mecanismo
    no gira pareja sino con la función de tiempo de un par de engranajes no circulares que lo une
    directo al eje de entrada (``plan_rig_train(timed=)``). Los dos engranajes de esa conexión
    pasan a ser los del par (``noncircular.pair_from_ratio``) y la manivela del mecanismo, y las
    de los que comparten su eje, avanzan con ``φ(θ)``; así las capas se calculan con las poses
    y los dientes de verdad."""
    for name, v in (
        ("link_width", link_width),
        ("part_thickness", part_thickness),
        ("link_thickness", link_thickness),
        ("gear_thickness", gear_thickness),
        ("pin_radius", pin_radius),
        ("axle_radius", axle_radius),
    ):
        if not (math.isfinite(v) and v > 0.0):
            raise ValueError(f"{name} debe ser positivo")
    if gear_profile not in PROFILES:
        raise ValueError(f"gear_profile debe ser uno de {PROFILES}")
    if n_steps < 2:
        raise ValueError("hacen falta al menos 2 pasos del ciclo")
    if (train is None) != (axes is None):
        raise ValueError("la red de engranajes necesita el tren y sus ejes (plan_rig_train)")

    # Se recorre con la resolución con que se validan las ramas y de ahí se toman los pasos
    # pedidos: con pocos pasos el salto entre fases consecutivas parecería un cambio de rama.
    fine = max(CYCLE_RESOLUTION, n_steps)
    timed: dict[int, _TimedEdge] = {}
    asm = rig.asm
    if timing:
        if train is None or axes is None:
            raise ValueError("el tiempo no circular necesita la red de engranajes")
        timed, asm = _timed_edges(rig, train, axes, timing)
    cyc = asm.trace_cycle(rig.start_state(), fine)
    if not cyc.ok:
        raise ValueError(f"no se pudo recorrer el ciclo del rig: {cyc.reason}")
    picks = [round(k * fine / n_steps) % fine for k in range(n_steps)]
    states = cyc.states[picks]
    phases = [p / fine for p in picks]  # la fase t de cada paso
    fixed = {c.comp for c in rig.asm.constraints if isinstance(c, FixedState)}
    radii = _disc_radii(rig)
    local = _local_points(rig)
    comps = rig.asm.components

    bodies: list[Body] = []
    body_of: dict[int, str] = {}  # componente del rig -> nombre de su pieza
    links: list[LinkSpec] = []  # eslabones rectos de dos articulaciones

    for i, part in enumerate(rig.character.parts):  # piezas del personaje
        shapes = tuple(rig.character.part_polygon(s, i) for s in states)
        bodies.append(Body(part.name, shapes, part_thickness))
        body_of[i] = part.name

    for sub in rig.subs:  # eslabones de los mecanismos
        for comp in range(sub.first, sub.first + sub.n_comp):
            if comp in fixed or comp not in local:
                continue
            link_shapes: list[np.ndarray] = []
            for s in states:
                geom = MultiPoint([world_point(s, comp, p) for p in local[comp]]).convex_hull
                geom = geom.buffer(link_width / 2.0, quad_segs=4)
                if comp in radii:
                    geom = unary_union(
                        [geom, Point(*world_point(s, comp, (0.0, 0.0))).buffer(radii[comp])]
                    ).convex_hull
                link_shapes.append(_ring(geom))
            name = f"{sub.name}:{comps[comp].name}"
            bodies.append(Body(name, tuple(link_shapes), link_thickness))
            body_of[comp] = name
            ends = {
                (round(float(p[0]), KEY_DECIMALS), round(float(p[1]), KEY_DECIMALS))
                for p in local[comp]
            }
            if comp not in radii and len(ends) == 2:  # una barra: la puede reemplazar una varilla
                a, b = (world_point(states[0], comp, p) for p in sorted(ends))
                links.append(LinkSpec(name, (float(a[0]), float(a[1])), (float(b[0]), float(b[1]))))

    # pasadores: se unen los que comparten el mismo punto de una misma pieza
    parent: dict[tuple[int, tuple[float, float]], tuple[int, tuple[float, float]]] = {}

    def find(k):
        parent.setdefault(k, k)
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    joints: list[PinConstraint] = [c for c in rig.asm.constraints if isinstance(c, PinConstraint)]

    def key(comp: int, p) -> tuple[int, tuple[float, float]]:
        return (comp, (round(float(p[0]), KEY_DECIMALS), round(float(p[1]), KEY_DECIMALS)))

    for c in joints:
        parent[find(key(c.a, c.pa))] = find(key(c.b, c.pb))
    groups: dict[tuple[int, tuple[float, float]], list[tuple[int, tuple[float, float]]]] = {}
    for c in joints:
        for k in (key(c.a, c.pa), key(c.b, c.pb)):
            members = groups.setdefault(find(k), [])
            if k not in members:
                members.append(k)

    pins: list[Pin] = []
    wall_pins: list[WallPin] = []
    for members in groups.values():
        with_body = [k for k in members if k[0] in body_of]
        names = sorted({body_of[k[0]] for k in with_body})
        if len(names) < 2:
            # un eje contra la bancada: lo sostiene una pared de soporte (M8)
            if names and any(k[0] in fixed for k in members):
                comp, p = with_body[0]
                x, y = world_point(states[0], comp, p)
                wall_pins.append(WallPin(names[0], float(x), float(y), pin_radius))
            continue
        if all(k[0] in fixed for k in with_body):
            continue  # piezas del chasis unidas entre sí: son una sola cosa rígida
        comp, p = with_body[0]
        path = np.array([world_point(s, comp, p) for s in states])
        pins.append(Pin(tuple(names), path, pin_radius))

    meshes: list[tuple[str, str]] = []
    for sub in rig.subs:  # los dos engranajes de un 5-bar engranan entre sí (R1 + R2 = d)
        mech = sub.mechanism
        if hasattr(mech, "gear_radii") and hasattr(mech, "gear1") and hasattr(mech, "gear2"):
            pair = tuple(body_of.get(sub.first + g) for g in (mech.gear1, mech.gear2))
            if pair[0] is not None and pair[1] is not None:
                meshes.append((pair[0], pair[1]))
    axle_specs: list[AxleSpec] = []
    if train is not None and axes is not None:
        _add_gear_train(
            rig, train, axes, states, bodies, pins, meshes, body_of,
            gear_thickness, axle_radius, gear_profile, axle_specs, support_walls,
            timed, phases,
        )  # fmt: skip
    if support_walls:  # los pivotes contra la bancada también tienen que llegar a una pared
        covered = {
            (round(spec.x, KEY_DECIMALS), round(spec.y, KEY_DECIMALS), m)
            for spec in axle_specs
            for m in spec.members
        }
        groups_by_pos: dict[tuple[float, float], list[WallPin]] = {}
        for wp in wall_pins:
            if (round(wp.x, KEY_DECIMALS), round(wp.y, KEY_DECIMALS), wp.body) in covered:
                continue  # es el eje de un engranaje
            groups_by_pos.setdefault(
                (round(wp.x, KEY_DECIMALS), round(wp.y, KEY_DECIMALS)), []
            ).append(wp)
        for (x, y), grp in groups_by_pos.items():
            pin_names = tuple(dict.fromkeys(wp.body for wp in grp))
            pins.append(Pin(pin_names, np.array([[x, y]] * n_steps), pin_radius, open_end=True))
    return LayerProblem(
        tuple(bodies), tuple(pins), tuple(meshes), n_steps, tuple(axle_specs), tuple(links),
        tuple(wall_pins),
    )  # fmt: skip


def free_input_point(
    rig: MultiRig, *, side: str = "right", margin: float = 1.5, n_steps: int = 12, **build_kwargs
) -> tuple[float, float]:
    """Punto (x, y) fuera de todo lo que barren el personaje y los mecanismos en un ciclo, para
    poner ahí un eje de entrada propio (``gearlink.plan_rig_train(input_at=...)``).

    Queda a ``margin`` (unidades del mundo) del borde ``side`` (``"right"`` o ``"left"``) de lo que
    barren las piezas, a la altura media de los ejes de los mecanismos. El radio del engranaje
    de entrada sale del módulo de la red: si el eje queda muy pegado, el solver de capas lo
    informa (no hay lado libre) y conviene subir ``margin``. ``build_kwargs`` son los de
    ``build_layer_problem`` (``link_width``…)."""
    if side not in ("right", "left"):
        raise ValueError("side debe ser 'right' o 'left'")
    if not (math.isfinite(margin) and margin >= 0.0):
        raise ValueError("margin no puede ser negativo")
    problem = build_layer_problem(rig, n_steps=n_steps, **build_kwargs)
    pts = np.vstack([np.asarray(sh, dtype=float) for b in problem.bodies for sh in b.shapes])
    ys = [a.y for a in rig_axes(rig).axes]
    x = float(pts[:, 0].max() + margin if side == "right" else pts[:, 0].min() - margin)
    return x, float(np.mean(ys))


@dataclass(frozen=True)
class _TimedEdge:
    """Una conexión del tren con un par de engranajes no circulares en vez de los redondos."""

    pair: object  # ``noncircular.NonCircularPair``
    origin: tuple[float, float]  # eje del motor del par (el de entrada)
    angle: float  # dirección del eje del motor al del movido
    mirror: bool  # el movido tiene que girar antihorario: se espeja el par

    def shapes(self, phases: list[float]) -> tuple[tuple[np.ndarray, ...], tuple[np.ndarray, ...]]:
        """Contornos (motor, movido) en el mundo, uno por fase del ciclo."""
        c, s = math.cos(self.angle), math.sin(self.angle)
        rot = np.array([[c, s], [-s, c]])
        motor, driven = [], []
        for t in phases:
            o1, o2 = self.pair.outlines(2.0 * math.pi * t)  # type: ignore[attr-defined]
            if self.mirror:
                o1, o2 = o1 * (1.0, -1.0), o2 * (1.0, -1.0)
            motor.append(o1 @ rot + self.origin)
            driven.append(o2 @ rot + self.origin)
        return tuple(motor), tuple(driven)


def _phase_fn(pair: Any, sign: float) -> Callable[[float], float]:
    """La fase de la manivela de un mecanismo temporizado en función del tiempo (0 a 1)."""
    return lambda t: sign * pair.phi_at(2.0 * math.pi * t)


def _timed_edges(
    rig: MultiRig, train: GearTrain, axes: RigAxes, timing: Mapping[int, np.ndarray]
) -> tuple[dict[int, _TimedEdge], Assembly]:
    """Pares no circulares de ``timing`` (por conexión del tren) y una copia del ensamblaje en la
    que los mecanismos de cada eje temporizado giran con la función de tiempo de su par."""
    rep = representatives(train.axes)
    edges: dict[int, _TimedEdge] = {}
    # componente de la manivela -> función de la fase
    timings: dict[int, Callable[[float], float]] = {}
    for k, ratio in timing.items():
        if not 0 <= k < len(rig.subs):
            raise ValueError(f"no hay un mecanismo {k}")
        ci = timed_connection(train, axes, k)
        if ci is None:
            raise ValueError(
                f"el eje del mecanismo {k} no está unido directo al de entrada: hay que pedir "
                "el tren con plan_rig_train(input_at=..., timed=...)"
            )
        if ci in edges:
            raise ValueError(f"el eje del mecanismo {k} ya tiene su par no circular")
        c = train.connections[ci]
        ga, gb = c.gears
        if c.a != rep[train.root]:  # el motor del par es el engranaje del lado de la entrada
            ga, gb = gb, ga
        dist = math.hypot(gb.x - ga.x, gb.y - ga.y)
        pair = pair_from_ratio(ratio, dist, train.module, backlash=0.1 * train.module)
        mirror = rig.subs[k].drive.ratio > 0.0
        edges[ci] = _TimedEdge(pair, (ga.x, ga.y), math.atan2(gb.y - ga.y, gb.x - ga.x), mirror)
        for kk, sub in enumerate(rig.subs):
            if rep[kk] == rep[k]:  # los que comparten el eje giran juntos con la misma función
                sign = 1.0 if sub.drive.ratio > 0.0 else -1.0
                timings[sub.drive.comp] = _phase_fn(pair, sign)
    timed_asm = copy.copy(rig.asm)
    timed_asm.constraints = [
        replace(c, timing=timings[c.comp]) if isinstance(c, Drive) and c.comp in timings else c
        for c in rig.asm.constraints
    ]
    return edges, timed_asm


def plan_input_train(
    rig: MultiRig,
    side: str | None = "right",
    margin: float = 1.5,
    state: np.ndarray | None = None,
    **kwargs: Any,
) -> tuple[GearTrain, RigAxes]:
    """Red de engranajes del ``rig`` con el eje de entrada fuera de la figura.

    ``side`` (``"right"`` o ``"left"``): pone un eje propio en ``free_input_point(rig, side=side,
    margin=margin)`` y la red lo une a los ejes de los mecanismos
    (``plan_rig_train(input_at=...)``). Con ``side=None`` no se agrega ninguno y la entrada es el
    eje del primer mecanismo. ``kwargs`` pasa a ``plan_rig_train`` (``module``,
    ``intermediates``, ``layer_pitch``). Lanza ``ValueError`` como ``plan_rig_train`` y
    ``free_input_point``."""
    if side is None:
        return plan_rig_train(rig, state=state, **kwargs)
    at = free_input_point(rig, side=side, margin=margin)
    return plan_rig_train(rig, state=state, input_at=at, **kwargs)


def z_order(rig: MultiRig, tol: float = 1e-6) -> tuple[tuple[str, str], ...]:
    """Pares ``(abajo, arriba)`` de piezas del personaje en planos ``z`` consecutivos.

    Las piezas con el mismo ``z`` (a menos de ``tol``) forman un plano; cada pieza de un plano va
    por debajo o en la misma capa que cada una del plano siguiente (``capa[abajo] <= capa[arriba]``,
    transitivo entre planos). Dentro de un mismo plano no se pide nada. Con un solo plano no hay
    pares."""
    if not (math.isfinite(tol) and tol >= 0.0):
        raise ValueError("tol debe ser no negativo")
    levels: list[tuple[float, list[str]]] = []
    for part in sorted(rig.character.parts, key=lambda q: q.z):
        if levels and part.z - levels[-1][0] <= tol:
            levels[-1][1].append(part.name)
        else:
            levels.append((part.z, [part.name]))
    return tuple(
        (a, b)
        for (_, below), (_, above) in zip(levels, levels[1:], strict=False)
        for a in below
        for b in above
    )


def _add_gear_train(
    rig: MultiRig,
    train: GearTrain,
    axes: RigAxes,
    states: np.ndarray,
    bodies: list[Body],
    pins: list[Pin],
    meshes: list[tuple[str, str]],
    body_of: dict[int, str],
    gear_thickness: float,
    axle_radius: float,
    profile: str = "straight",
    axle_specs: list[AxleSpec] | None = None,
    open_axles: bool = False,
    timed: Mapping[int, _TimedEdge] | None = None,
    phases: list[float] | None = None,
) -> None:
    n_steps = len(states)
    rotations = [gear_rotations(train, 2.0 * math.pi * k / n_steps) for k in range(n_steps)]
    names: list[list[str]] = []
    for ci, c in enumerate(train.connections):
        row = []
        for gi, g in enumerate(c.gears):
            name = f"engranaje {ci + 1}.{gi + 1}"
            if timed and ci in timed and gi < 2:  # los dos engranajes del par no circular
                shapes = timed[ci].shapes(phases or [k / n_steps for k in range(n_steps)])[gi]
            else:
                shapes = tuple(outline(g, rotations[k][ci][gi], profile) for k in range(n_steps))
            bodies.append(Body(name, shapes, gear_thickness))
            row.append(name)
        names.append(row)
        meshes.extend(zip(row, row[1:], strict=False))

    specs = axle_specs if axle_specs is not None else []
    rep = representatives(train.axes)
    on_axis: dict[int, list[str]] = {}
    for ci, c in enumerate(train.connections):
        on_axis.setdefault(c.a, []).append(names[ci][0])
        on_axis.setdefault(c.b, []).append(names[ci][-1])
    # primero los ejes con engranajes (en el orden de siempre: el de los pasadores del solver no
    # cambia) y después los que solo llevan manivelas, como el de un mecanismo sin red
    order = [*on_axis, *(i for i in sorted(set(rep)) if i not in on_axis)]
    for i in order:
        gears = on_axis.get(i, [])
        cranks = [
            body_of[rig.subs[k].drive.comp]
            for k in range(len(rig.subs))
            if rep[k] == i and rig.subs[k].drive.comp in body_of
        ]
        members = tuple(dict.fromkeys([*gears, *cranks]))
        if not members:
            continue
        ax = train.axes[i]
        pin_index = None
        is_input = i == rep[train.root]
        if len(members) >= 2 or is_input or open_axles:  # el de entrada siempre: lado libre
            pin_index = len(pins)
            pins.append(  # el eje de entrada sobresale por un extremo: ese lado queda libre
                Pin(
                    members,
                    np.array([[ax.x, ax.y]] * n_steps),
                    axle_radius,
                    open_end=is_input or open_axles,
                )
            )
        specs.append(AxleSpec(ax.name, ax.x, ax.y, members, axle_radius, is_input, pin_index))
    for ci, c in enumerate(train.connections):  # cada intermedio gira sobre su propio eje
        for gi, g in enumerate(c.gears[1:-1], start=1):
            idle_pin = None
            if open_axles:  # el intermedio también tiene que llegar a una pared
                idle_pin = len(pins)
                pins.append(
                    Pin(
                        (names[ci][gi],), np.array([[g.x, g.y]] * n_steps), axle_radius,
                        open_end=True,
                    )
                )  # fmt: skip
            specs.append(
                AxleSpec(
                    f"intermedio {ci + 1}.{gi}", g.x, g.y, (names[ci][gi],), axle_radius,
                    False, idle_pin,
                )
            )  # fmt: skip

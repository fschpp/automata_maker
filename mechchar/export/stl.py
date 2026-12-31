"""Exportación a STL (M7, bundle 1). Sin GTK; necesita ``trimesh`` (extra ``export``).

Desde el resultado de capas (``layerplan.RigLayers``) saca:

* **una pieza por cuerpo**: su contorno en el paso 0 del ciclo extruido a su espesor, con un
  agujero por cada pasador que lo atraviesa (radio del pasador + holgura). Va acostada, con la
  cara inferior en ``z`` = 0, lista para imprimir;
* **un pasador por cada ``Pin``** que no es un eje: un cilindro que cruza todas las capas de sus
  piezas;
* **un eje cilíndrico por cada ``AxleSpec``** del problema (M7, bundle 4): el de cada mecanismo,
  que lleva sus engranajes y su manivela, y el de cada engranaje intermedio, que además le
  abre su agujero. Cruza las capas de lo que lleva y sobresale ``pin_extra_mm`` por cada lado;
  el **eje de entrada** sobresale ``input_length_mm`` por el lado que esté libre (arriba, y si
  ahí hay otra pieza sobre el eje, abajo) para acoplar la manivela o el motor;
* **el ensamblado**: todo en su posición del paso 0 y en su altura de capa;
* **un manifiesto** con las capas de abajo hacia arriba (la guía de armado), qué pasador cruza
  qué piezas y qué lleva cada eje.

Unidades: el mundo del rig no tiene unidad; ``scale`` son los mm por unidad del mundo. La
holgura y la pared mínima se dan en mm y se pasan al mundo con ``scale``.

Lo que no se puede fabricar se informa en ``problems`` (el agujero se sale del contorno, o la
pared que queda es menor que la mínima, o la pieza se parte en dos); la pieza se exporta igual
para poder verla. Los **contornos y radios vienen de ``build_layer_problem``**, que usa anchos
pensados para detectar choques y no para imprimir: con los valores por defecto un eslabón es
más angosto que el agujero de su pasador. Hay que construir el problema con ``link_width`` y
``pin_radius`` de fabricación.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import MultiPolygon, Point, Polygon, box
from shapely.ops import unary_union

from mechchar.core.layerbuild import LayerProblem
from mechchar.core.layerplan import PlacedBody, RigLayers
from mechchar.core.layers import Pin
from mechchar.core.support import plan_support

CIRCLE_SEGMENTS = 32
SCHEMA = 2
INPUT_SIDES = ("auto", "top", "bottom")
INPUT_ENDS = ("round", "hex")
SHAFT_KEYS = ("round", "d")
KEY_FLAT = 0.65  # distancia del plano del eje «D» al centro, en radios (corte de 0,35 radios)


@dataclass(frozen=True)
class ExportSet:
    pieces: dict[str, Any]  # nombre de archivo (sin .stl) -> trimesh.Trimesh, acostada en z = 0
    pins: dict[str, Any]  # idem, en su posición de ensamblado
    assembled: Any  # trimesh.Trimesh con todo en su sitio
    manifest: dict
    problems: tuple[str, ...] = field(default=())
    axles: dict[str, Any] = field(default_factory=dict)  # idem, en su posición de ensamblado
    single: Any = None  # trimesh.Trimesh de «una sola pieza» (``single_piece=True``) o None
    rods: dict[str, Any] = field(
        default_factory=dict
    )  # varillas (``rod_diameter_mm`` > 0), en su sitio

    @property
    def ok(self) -> bool:
        return not self.problems


def safe_name(name: str) -> str:
    """Nombre apto para un archivo: sin acentos, espacios ni signos."""
    text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return text or "pieza"


def _trimesh():
    try:
        import trimesh
    except ImportError as exc:  # pragma: no cover - depende del entorno
        raise RuntimeError("exportar STL necesita trimesh: pip install 'mechchar[export]'") from exc
    return trimesh


def _extrude(poly: Polygon, height: float):
    trimesh = _trimesh()
    mesh = trimesh.creation.extrude_polygon(poly, height)
    mesh.merge_vertices()
    return mesh


def _cylinder(x: float, y: float, r: float, z0: float, z1: float):
    trimesh = _trimesh()
    mesh = trimesh.creation.cylinder(radius=r, height=z1 - z0, sections=CIRCLE_SEGMENTS)
    mesh.apply_translation((x, y, (z0 + z1) / 2.0))
    return mesh


def _unique_names(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for n in names:
        base = safe_name(n)
        k = seen.get(base, 0)
        seen[base] = k + 1
        out.append(base if k == 0 else f"{base}_{k + 1}")
    return out


def _snap(value_mm: float, layer_height_mm: float) -> float:
    """``value_mm`` redondeado hacia arriba a un múltiplo de la altura de capa (0 = no redondea)."""
    if layer_height_mm <= 0.0:
        return value_mm
    return math.ceil(value_mm / layer_height_mm - 1e-6) * layer_height_mm


def _placement(
    res: RigLayers, scale: float, layer_height_mm: float, gap_mm: float = 0.0
) -> tuple[list[float], list[float], dict[str, PlacedBody]]:
    """``z`` de la cara inferior y espesor de cada capa, y la altura de cada pieza, todo en mundo.

    Con ``layer_height_mm`` > 0 el espesor de cada capa (el de su pieza más gruesa) sube hasta un
    múltiplo de la altura de capa del laminador, y ``gap_mm`` separa capas consecutivas (para
    imprimir todo en una pieza, con las capas sin tocarse)."""
    thick = [_snap(t * scale, layer_height_mm) / scale for t in res.thickness]
    z = [0.0]
    for t in thick[:-1]:
        z.append(z[-1] + t + gap_mm / scale)
    placed = {
        b.name: PlacedBody(b.name, b.layer, z[b.layer], z[b.layer] + thick[b.layer])
        for b in res.bodies
    }
    return thick, z, placed


def _blockers(problem, placed, spec, z_lo: float, z_hi: float, radius: float) -> list[str]:
    """Piezas que el eje ``spec`` no lleva y que, dentro de la franja ``z_lo``–``z_hi``, pisan su
    disco (``radius`` incluye la holgura) en algún paso del ciclo."""
    disc = Point(spec.x, spec.y).buffer(radius, quad_segs=CIRCLE_SEGMENTS // 4)
    out = []
    for body in problem.bodies:
        if body.name in spec.members:
            continue
        pb = placed[body.name]
        if pb.z1 <= z_lo + 1e-9 or pb.z0 >= z_hi - 1e-9:
            continue
        for shape in body.shapes:
            poly = Polygon(np.asarray(shape, dtype=float))
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.intersects(disc) and poly.intersection(disc).area > 1e-12:
                out.append(body.name)
                break
    return out


def fabrication_kwargs(
    scale: float,
    *,
    pin_diameter_mm: float = 3.0,
    thickness_mm: float = 3.0,
    clearance_mm: float = 0.3,
    min_wall_mm: float = 1.2,
    extra_wall_mm: float = 0.3,
    rod_diameter_mm: float = 0.0,
) -> dict[str, Any]:
    """Anchos y espesores de fabricación, en unidades del mundo, para ``build_layer_problem`` y
    ``solve_rig_layers``: ``solve_rig_layers(rig, train, axes, **fabrication_kwargs(scale))``.

    ``scale``: mm por unidad del mundo (el mismo de ``build_export``). El pasador y el eje miden
    ``pin_diameter_mm``; el eslabón es lo bastante ancho para que, alrededor del agujero (pasador
    + ``clearance_mm``), queden ``min_wall_mm`` de pared más ``extra_wall_mm`` de reserva; todas
    las piezas tienen ``thickness_mm`` de espesor. Con los defaults del solver (pasador de 1,6 mm
    de radio a 20 mm por unidad y espesores de 20 mm) la pieza sale muy gruesa y el agujero se
    sale del contorno.

    Ojo con las siluetas del personaje: su pivote está a una distancia fija del borde (0,12
    unidades en el bípedo), y hace falta ``pin_diameter_mm / 2 + clearance_mm + min_wall_mm`` mm
    hasta el borde; con esos defaults el bípedo real necesita ``scale`` ≥ 25.

    ``rod_diameter_mm`` > 0 (eslabones como varillas, ``build_export(rod_diameter_mm=)``): el
    pasador se engrosa lo necesario para el agujero ciego de la varilla (varilla + 2 × (holgura +
    pared)) y el espesor tiene que ser al menos el de la varilla."""
    for name, v in (
        ("scale", scale), ("pin_diameter_mm", pin_diameter_mm), ("thickness_mm", thickness_mm),
        ("min_wall_mm", min_wall_mm),
    ):  # fmt: skip
        if not (math.isfinite(v) and v > 0.0):
            raise ValueError(f"{name} debe ser positivo")
    if not (math.isfinite(clearance_mm) and clearance_mm >= 0.0):
        raise ValueError("clearance_mm no puede ser negativo")
    if not (math.isfinite(extra_wall_mm) and extra_wall_mm >= 0.0):
        raise ValueError("extra_wall_mm no puede ser negativo")
    if not (math.isfinite(rod_diameter_mm) and rod_diameter_mm >= 0.0):
        raise ValueError("rod_diameter_mm no puede ser negativo")
    if rod_diameter_mm > 0.0:
        if thickness_mm < rod_diameter_mm:
            raise ValueError("thickness_mm tiene que ser al menos el diámetro de la varilla")
        pin_diameter_mm = max(pin_diameter_mm, rod_diameter_mm + 2.0 * (clearance_mm + min_wall_mm))
    pin_r = pin_diameter_mm / 2.0 / scale
    link = 2.0 * (pin_diameter_mm / 2.0 + clearance_mm + min_wall_mm + extra_wall_mm) / scale
    t = thickness_mm / scale
    return {
        "link_width": link, "pin_radius": pin_r, "axle_radius": pin_r,
        "part_thickness": t, "link_thickness": t, "gear_thickness": t,
    }  # fmt: skip


def mount_angles(rig: Any) -> list[dict[str, Any]]:
    """Ángulo de montaje de la manivela de cada mecanismo de ``rig`` (``MultiRig``).

    Todos los mecanismos giran con la fase global ``t`` del único motor, así que el desfase de cada
    uno es el ángulo con que su manivela se monta sobre el eje: la manivela del mecanismo ``k`` está
    en ``crank_angle_deg`` (de 0 a 360, antihorario desde el eje x del plano de montaje) cuando el
    eje de entrada está en su posición de referencia (``t`` = 0). ``direction`` es el sentido en
    que la manivela debe girar y ``turns_per_input_turn`` cuántas vueltas da por cada una del
    eje de entrada. Es una propuesta a validar con una impresión: el eje gira suelto en sus
    piezas, y fijar la manivela a ese ángulo necesita una chaveta o un ajuste a presión que el
    exportador todavía no genera."""
    out = []
    for sub in rig.subs:
        drive = sub.drive
        out.append(
            {
                "mechanism": sub.name,
                "crank_angle_deg": math.degrees(drive.offset) % 360.0,
                "direction": "ccw" if drive.ratio >= 0.0 else "cw",
                "turns_per_input_turn": abs(drive.ratio),
                "phase_cycles": sub.phase,
            }
        )
    return out


@dataclass(frozen=True)
class _Socket:
    """Agujero ciego donde entra la punta de una varilla, en un pasador o en un eje."""

    rod: str
    body: str  # el eslabón que reemplaza la varilla: de él sale la altura (z)
    ux: float  # hacia dónde mira la varilla desde el centro del pasador (mundo)
    uy: float


@dataclass(frozen=True)
class _Rod:
    name: str
    p0: tuple[float, float]
    p1: tuple[float, float]
    ends: tuple[tuple[str, Any], tuple[str, Any]]  # ("pin", índice) o ("axle", nombre)


def _choose_rods(problem, placed, axle_of_pin, geometry):
    """Eslabones rectos que pueden ser varillas, y por qué no pueden los demás.

    Una varilla se mete en un agujero ciego (de la mitad del pasador, hacia ella) en cada
    extremo, así que el pasador gira con la varilla: en un pasador entra a lo sumo una (el otro
    eslabón gira suelto en su agujero), y en un eje pueden entrar varias en capas distintas.
    ``geometry`` = (radio de la varilla + holgura, pared mínima, {eslabón: espesor}), en mundo.
    Devuelve (varillas elegidas, {destino: sockets}, [(nombre, motivo)])."""
    hole_r, wall, thick = geometry
    tol = 1e-6
    targets: dict[tuple[str, Any], tuple[float, float, float, tuple[str, ...]]] = {}
    for k, pin in enumerate(problem.pins):
        if k in axle_of_pin:
            continue
        x, y = (float(v) for v in pin.path[0])
        targets[("pin", k)] = (x, y, pin.radius, tuple(pin.members))
    for spec in problem.axles:
        targets[("axle", spec.name)] = (spec.x, spec.y, spec.radius, tuple(spec.members))
    chosen: list[_Rod] = []
    sockets: dict[tuple[str, Any], list[_Socket]] = {}
    skipped: list[tuple[str, str]] = []
    zones: dict[Any, list[tuple[float, float]]] = {}
    for link in problem.links:
        ends = []
        why = None
        for p in (link.p0, link.p1):
            hit = [
                key
                for key, (x, y, _r, members) in targets.items()
                if link.name in members and math.hypot(x - p[0], y - p[1]) < tol
            ]
            if not hit:
                why = "una articulación va a la pared: no tiene pasador donde enchufar la varilla"
                break
            ends.append(hit[0])
        if why is None and ends[0] == ends[1]:
            why = "las dos articulaciones son el mismo pasador"
        if why is None:
            for key in ends:
                _x, _y, r, _m = targets[key]
                if r < hole_r + wall - 1e-9:
                    what = "pasador" if key[0] == "pin" else "eje"
                    why = f"el {what} {key[1]} es muy fino para el agujero de la varilla"
                elif key[0] == "pin" and sockets.get(key):
                    why = f"el pasador {key[1]} ya tiene otra varilla"
                if why:
                    break
        pb = placed[link.name]
        if why is None and thick[link.name] < 2.0 * hole_r - 1e-9:
            why = "la varilla es más gruesa que la capa del eslabón"
        if why is None:
            zc = pb.z0 + thick[link.name] / 2.0
            for key in ends:
                if key[0] == "axle" and any(
                    zc - hole_r < b and a < zc + hole_r for a, b in zones.get(key, [])
                ):
                    why = f"dos varillas se pisan en el eje {key[1]}"
        if why is not None:
            skipped.append((link.name, why))
            continue
        zc = pb.z0 + thick[link.name] / 2.0
        d = np.array(link.p1) - np.array(link.p0)
        u = d / float(np.hypot(*d))
        for key, direction in ((ends[0], u), (ends[1], -u)):
            sockets.setdefault(key, []).append(
                _Socket(link.name, link.name, float(direction[0]), float(direction[1]))
            )
            zones.setdefault(key, []).append((zc - hole_r, zc + hole_r))
        chosen.append(_Rod(link.name, link.p0, link.p1, (ends[0], ends[1])))
    return chosen, sockets, skipped


def _unit_to(vec):
    """Rotación que lleva el eje z de un cilindro de trimesh a la dirección ``vec``."""
    trimesh = _trimesh()
    return trimesh.geometry.align_vectors([0.0, 0.0, 1.0], vec)


def _with_sockets(mesh, x_mm, y_mm, r_mm, hole_r_mm, sockets, zc_mm):
    """``mesh`` con un agujero ciego por cada ``sockets``: cilindro de radio ``hole_r_mm`` que
    sale del eje del pasador hacia afuera, a la altura ``zc_mm(socket)``."""
    trimesh = _trimesh()
    out = mesh
    for sk in sockets:
        length = r_mm + 1.0
        hole = trimesh.creation.cylinder(radius=hole_r_mm, height=length, sections=CIRCLE_SEGMENTS)
        hole.apply_transform(_unit_to([sk.ux, sk.uy, 0.0]))
        hole.apply_translation(
            (x_mm + sk.ux * length / 2.0, y_mm + sk.uy * length / 2.0, zc_mm(sk))
        )
        try:
            out = trimesh.boolean.difference([out, hole], engine="manifold")
        except Exception as exc:  # falta manifold3d u otro motor booleano
            raise ValueError(
                "las varillas necesitan un motor booleano para los agujeros: "
                "pip install manifold3d (extra «export»)"
            ) from exc
    return out


def _rod_mesh(rod: _Rod, rod_r_mm: float, zc_mm: float, scale: float):
    """Cilindro de la varilla entre los ejes de sus dos pasadores, en milímetros."""
    trimesh = _trimesh()
    p0 = np.array(rod.p0) * scale
    p1 = np.array(rod.p1) * scale
    d = p1 - p0
    length = float(np.hypot(*d))
    mesh = trimesh.creation.cylinder(radius=rod_r_mm, height=length, sections=CIRCLE_SEGMENTS)
    mesh.apply_transform(_unit_to([d[0], d[1], 0.0]))
    mid = (p0 + p1) / 2.0
    mesh.apply_translation((mid[0], mid[1], zc_mm))
    return mesh


def _with_pivot_pins(
    problem: LayerProblem, plan
) -> tuple[LayerProblem, dict[str, tuple[str, int]]]:
    """``problem`` con un pasador por cada pivote contra la bancada que una pared sostiene y que el
    solver no conocía (con ``support_walls=True`` ya vienen), y el índice del pasador de cada
    pivote por su nombre."""
    pins = list(problem.pins)
    keys: dict[str, tuple[str, int]] = {}
    for sh in plan.shafts:
        if sh.kind != "pivot":
            continue
        found = next(
            (
                k
                for k, pin in enumerate(pins)
                if math.hypot(float(pin.path[0][0]) - sh.x, float(pin.path[0][1]) - sh.y) < 1e-6
                and set(pin.members) == set(sh.members)
            ),
            None,
        )
        if found is None:
            path = np.array([[sh.x, sh.y]] * problem.n_steps)
            pins.append(Pin(tuple(sh.members), path, sh.radius, open_end=True))  # una pieza sola
            found = len(pins) - 1
        keys[sh.name] = ("pin", found)
    return replace(problem, pins=tuple(pins)), keys


def _key_profile(x: float, y: float, r: float, keyed: bool, grow: float = 0.0) -> Polygon:
    """Sección del eje (o de su agujero, con ``grow`` de holgura): un círculo, o con ``keyed`` un
    círculo cortado por un plano a ``KEY_FLAT`` radios del centro, del lado +x (un eje «D»)."""
    disc = Point(x, y).buffer(r + grow, quad_segs=CIRCLE_SEGMENTS // 4)
    if not keyed:
        return disc
    big = 2.0 * (r + grow)
    return disc.intersection(box(x - big, y - big, x + KEY_FLAT * r + grow, y + big))


def _shaft(spec, z0: float, z1: float, keyed: bool):
    """Cilindro (o prisma «D») del eje ``spec`` entre ``z0`` y ``z1``."""
    if not keyed:
        return _cylinder(spec.x, spec.y, spec.radius, z0, z1)
    mesh = _extrude(_key_profile(spec.x, spec.y, spec.radius, True), z1 - z0)
    mesh.apply_translation((0.0, 0.0, z0))
    return mesh


def _axle_mesh(
    spec, lo: float, hi: float, side: str | None, end: str, end_len: float, keyed: bool = False
):
    """Malla del eje ``spec`` entre ``lo`` y ``hi`` (mundo). El eje de entrada con ``end`` =
    ``"hex"`` termina, del lado ``side``, en un prisma hexagonal de ``end_len`` de largo."""
    if not (spec.input and end == "hex" and side is not None):
        return _shaft(spec, lo, hi, keyed)
    trimesh = _trimesh()
    end_len = min(end_len, hi - lo)
    r_hex = _hex_circumradius(spec.radius)
    z_cut = hi - end_len if side == "top" else lo + end_len
    round_part = _shaft(spec, lo, z_cut, keyed) if side == "top" else _shaft(spec, z_cut, hi, keyed)
    z0, z1 = (z_cut, hi) if side == "top" else (lo, z_cut)
    hexa = trimesh.creation.cylinder(radius=r_hex, height=z1 - z0, sections=6)
    hexa.apply_translation((spec.x, spec.y, (z0 + z1) / 2.0))
    return trimesh.util.concatenate([round_part, hexa])


def _hex_circumradius(radius: float) -> float:
    """Radio del círculo que pasa por las esquinas del hexágono cuya distancia entre caras
    paralelas es el diámetro del eje (el mandril agarra de cara a cara)."""
    return radius * 2.0 / math.sqrt(3.0)


def build_export(
    res: RigLayers,
    *,
    scale: float = 10.0,
    clearance_mm: float = 0.3,
    min_wall_mm: float = 1.2,
    pin_extra_mm: float = 1.0,
    input_length_mm: float = 25.0,
    input_side: str = "auto",
    input_end: str = "round",
    input_end_mm: float = 10.0,
    layer_height_mm: float = 0.0,
    single_piece: bool = False,
    single_gap_mm: float | None = None,
    rig: Any = None,
    rod_diameter_mm: float = 0.0,
    shaft_key: str = "d",
    walls: str | tuple[str, ...] | None = None,
    wall_thickness_mm: float = 3.0,
    wall_gap_mm: float = 0.5,
    wall_margin_mm: float = 6.0,
    post_radius_mm: float = 2.0,
    pivot_fit_mm: float = 0.0,
) -> ExportSet:
    """Mallas de las piezas, los pasadores, los ejes y el ensamblado del resultado de capas.

    ``scale``: mm por unidad del mundo. ``clearance_mm``: holgura radial de cada agujero.
    ``min_wall_mm``: pared mínima alrededor de un agujero. ``pin_extra_mm``: lo que cada pasador o
    eje sobresale por encima y por debajo de las capas que cruza. ``input_length_mm``: cuánto
    sobresale el eje de entrada de la cara de la última pieza que lleva, para acoplar la manivela
    o el motor. ``input_side``: ``"top"``, ``"bottom"`` o ``"auto"`` (arriba si está libre, si no
    abajo); el lado tiene que estar libre de otras piezas sobre el eje, y si no lo está se informa
    en ``problems``.

    ``input_end``: forma del extremo del eje de entrada, ``"round"`` (cilindro) o ``"hex"``: los
    últimos ``input_end_mm`` son un prisma hexagonal con la distancia entre caras igual al
    diámetro del eje, que un mandril de taladro agarra sin patinar.

    ``layer_height_mm`` (0 = sin redondear): altura de capa del laminador; el espesor de cada
    capa y de cada pieza sube hasta un múltiplo, para que el laminador no lo redondee solo y
    cambie las holguras entre capas (conviene 0,2).

    ``single_piece``: además de las piezas sueltas arma ``ExportSet.single``, todo el mecanismo
    en una sola malla para imprimirlo armado: las capas quedan separadas ``single_gap_mm`` (por
    defecto la holgura) y cada pieza gira suelta sobre su pasador o eje con el juego del agujero.
    La capa de arriba se imprime en el aire sobre esa luz: conviene imprimir con soportes o
    puentes. Es una impresión «en el lugar» y no hay chavetas: las piezas giran sobre el eje.

    ``rig``: el ``MultiRig`` del que salió el resultado. Con él el manifiesto trae ``assembly``, el
    ángulo de montaje de la manivela de cada mecanismo (``mount_angles``).

    ``shaft_key``: cómo se fijan al eje sus engranajes y manivelas (el paper los pide soldados al
    eje, §6.1). ``"d"`` (por defecto): el eje tiene un plano («D») del lado +x y los agujeros de las
    piezas que lleva son del mismo perfil, así que giran con él y quedan en el ángulo en que están
    dibujadas con el eje en su posición de referencia (la de ``mount_angles``). ``"round"``: eje
    redondo y piezas sueltas (hay que pegarlas).

    ``walls`` (``None`` = sin paredes): paredes de soporte del paper (§6.3,
    ``support.plan_support``).
    ``"auto"``, o una tupla con ``"bottom"`` y/o ``"top"``. Cada eje de engranajes y cada pivote
    de una pieza contra la bancada que alguna pared alcanza sin cruzar piezas la atraviesa; los
    demás se informan en ``problems`` con las capas que los tapan. La lámina (``wall_thickness_mm``
    de espesor, ``wall_gap_mm`` de luz con la pila de capas) lleva un agujero por eje: con
    holgura en los ejes que giran y de ``pivot_fit_mm`` en los pivotes, que quedan fijos. Con dos
    paredes hay hasta cuatro postes de ``post_radius_mm`` en las esquinas. Ejes y pivotes llegan
    hasta la cara de afuera de la pared (``manifest["walls"]``, ``["posts"]``, ``["support"]``).

    ``rod_diameter_mm`` (0 = no hay varillas): los eslabones rectos de dos articulaciones que
    puedan (``manifest["rods"]``; los demás, con el motivo, en ``rods_skipped``) no se imprimen:
    pasan a ser varillas externas (filamento, varilla metálica, brocheta) de ese diámetro, tan
    largas como la distancia entre los ejes de sus dos pasadores. En cada extremo el pasador o el
    eje lleva un agujero ciego de la mitad hacia la varilla (radio = varilla + ``clearance_mm``)
    a la altura de su capa, y la varilla entra hasta el eje. El pasador queda fijo a la varilla y
    gira suelto en el otro eslabón. Hace falta que el pasador tenga ``radio`` ≥ varilla/2 +
    holgura + pared (``fabrication_kwargs(rod_diameter_mm=)`` lo calcula), y ``manifold3d``."""
    for name, v in (
        ("scale", scale), ("min_wall_mm", min_wall_mm), ("pin_extra_mm", pin_extra_mm),
        ("input_length_mm", input_length_mm), ("input_end_mm", input_end_mm),
    ):  # fmt: skip
        if not (math.isfinite(v) and v > 0.0):
            raise ValueError(f"{name} debe ser positivo")
    if not (math.isfinite(clearance_mm) and clearance_mm >= 0.0):
        raise ValueError("clearance_mm no puede ser negativo")
    if not (math.isfinite(layer_height_mm) and layer_height_mm >= 0.0):
        raise ValueError("layer_height_mm no puede ser negativo")
    if input_side not in INPUT_SIDES:
        raise ValueError(f"input_side debe ser uno de {INPUT_SIDES}")
    if input_end not in INPUT_ENDS:
        raise ValueError(f"input_end debe ser uno de {INPUT_ENDS}")
    if shaft_key not in SHAFT_KEYS:
        raise ValueError(f"shaft_key debe ser uno de {SHAFT_KEYS}")
    for name, v in (
        ("wall_thickness_mm", wall_thickness_mm),
        ("wall_margin_mm", wall_margin_mm),
        ("post_radius_mm", post_radius_mm),
    ):
        if not (math.isfinite(v) and v > 0.0):
            raise ValueError(f"{name} debe ser positivo")
    for name, v in (("wall_gap_mm", wall_gap_mm), ("pivot_fit_mm", pivot_fit_mm)):
        if not (math.isfinite(v) and v >= 0.0):
            raise ValueError(f"{name} no puede ser negativo")
    if not (math.isfinite(rod_diameter_mm) and rod_diameter_mm >= 0.0):
        raise ValueError("rod_diameter_mm no puede ser negativo")
    if input_end == "hex" and input_end_mm > input_length_mm:
        raise ValueError("input_end_mm no puede ser mayor que input_length_mm")
    gap_mm = clearance_mm if single_gap_mm is None else single_gap_mm
    if not (math.isfinite(gap_mm) and gap_mm >= 0.0):
        raise ValueError("single_gap_mm no puede ser negativo")
    if not res.ok:
        raise ValueError("el resultado de capas tiene problemas: no hay nada que exportar")
    trimesh = _trimesh()

    problem = res.problem
    clear = clearance_mm / scale
    wall = min_wall_mm / scale
    layer_thick, layer_z, placed = _placement(res, scale, layer_height_mm)
    plan = None
    pivot_key: dict[str, tuple[str, int]] = {}
    att: dict[
        tuple[str, Any], list[str]
    ] = {}  # lados de pared de cada eje: ("axle", nombre) o ("pin", k)
    if walls is not None:
        plan = plan_support(
            res, sides=walls, margin=wall_margin_mm / scale, post_radius=post_radius_mm / scale
        )
        problem, pivot_key = _with_pivot_pins(problem, plan)
        for sh in plan.shafts:
            key = ("axle", sh.name) if sh.kind == "axle" else pivot_key[sh.name]
            att[key] = [w.side for w in plan.walls if sh.name in w.shafts]
    axle_of_pin = {a.pin: a for a in problem.axles if a.pin is not None}
    rod_r = rod_diameter_mm / 2.0 / scale
    rods: list[_Rod] = []
    rod_sockets: dict[tuple[str, Any], list[_Socket]] = {}
    rods_skipped: list[tuple[str, str]] = []
    body_t_of = {
        b.name: _snap(b.thickness * scale, layer_height_mm) / scale for b in problem.bodies
    }
    if rod_diameter_mm > 0.0:
        rods, rod_sockets, rods_skipped = _choose_rods(
            problem, placed, axle_of_pin, (rod_r + clear, wall, body_t_of)
        )
    rod_names = {r.name for r in rods}
    # (x, y, radio, qué es, índice del pasador o None si es el agujero de un eje sin pasador)
    keyed = shaft_key == "d"
    holes: dict[str, list[tuple[float, float, float, bool, str, int | None]]] = {
        b.name: [] for b in problem.bodies
    }
    for k, pin in enumerate(problem.pins):
        x, y = (float(v) for v in pin.path[0])
        what = f"eje {axle_of_pin[k].name}" if k in axle_of_pin else f"pasador {k}"
        axle = axle_of_pin.get(k)
        for name in pin.members:
            flat = keyed and axle is not None and name not in axle.loose
            holes[name].append((x, y, pin.radius + clear, flat, what, k))
    for spec in problem.axles:
        if spec.pin is None:  # un eje de una sola pieza: el solver no lo conoce, el agujero sí
            for name in spec.members:
                flat = keyed and name not in spec.loose
                holes[name].append(
                    (spec.x, spec.y, spec.radius + clear, flat, f"eje {spec.name}", None)
                )

    problems: list[str] = []
    file_names = dict(zip((b.name for b in problem.bodies), _unique_names(
        [b.name for b in problem.bodies]), strict=True))  # fmt: skip
    pieces: dict[str, Any] = {}
    flats: dict[str, Any] = {}  # por nombre de cuerpo, acostadas en z = 0
    assembled_parts = []
    manifest_pieces = []
    for body in problem.bodies:
        if body.name in rod_names:
            continue  # lo reemplaza una varilla
        poly = Polygon(np.asarray(body.shapes[0], dtype=float))
        if not poly.is_valid:
            poly = poly.buffer(0)
        discs = [_key_profile(x, y, r - clear, key, clear) for x, y, r, key, *_ in holes[body.name]]
        for (*_, what, _k), d in zip(holes[body.name], discs, strict=True):
            if not poly.contains(d):
                problems.append(f"{body.name}: el agujero del {what} se sale del contorno")
            elif not poly.buffer(-wall).contains(d):
                problems.append(
                    f"{body.name}: queda menos de {min_wall_mm:g} mm de pared junto al {what}"
                )
        solid = poly.difference(unary_union(discs)) if discs else poly
        if isinstance(solid, MultiPolygon):
            problems.append(f"{body.name}: los agujeros parten la pieza en {len(solid.geoms)}")
            solid = max(solid.geoms, key=lambda g: g.area)
        if solid.is_empty or not isinstance(solid, Polygon):
            problems.append(f"{body.name}: no queda material")
            continue
        body_t = body_t_of[body.name]
        flat = _extrude(solid, body_t)
        flat.apply_scale(scale)
        pieces[file_names[body.name]] = flat
        flats[body.name] = flat
        pb = placed[body.name]
        up = flat.copy()
        up.apply_translation((0.0, 0.0, pb.z0 * scale))
        assembled_parts.append(up)
        manifest_pieces.append(
            {
                "name": body.name, "file": f"piezas/{file_names[body.name]}.stl",
                "layer": pb.layer, "z0_mm": pb.z0 * scale, "thickness_mm": body_t * scale,
                "holes": [k for *_, k in holes[body.name] if k is not None],
                "axles": [a.name for a in problem.axles if body.name in a.members],
            }
        )  # fmt: skip

    extra = pin_extra_mm / scale

    def pin_extent(pin, pl: dict[str, PlacedBody]) -> tuple[float, float, float, float]:
        z0 = min(pl[n].z0 for n in pin.members)
        z1 = max(pl[n].z1 for n in pin.members)
        return z0 - extra, z1 + extra, z0, z1

    wall_gap = wall_gap_mm / scale
    wall_t = wall_thickness_mm / scale

    def wall_planes(pl: dict[str, PlacedBody]) -> dict[str, tuple[float, float]]:
        """Por lado: (z de la cara de adentro, z de la cara de afuera) de la pared, en mundo."""
        lo = min(b.z0 for b in pl.values())
        hi = max(b.z1 for b in pl.values())
        return {
            "bottom": (lo - wall_gap, lo - wall_gap - wall_t),
            "top": (hi + wall_gap, hi + wall_gap + wall_t),
        }

    def reach_walls(key, lo: float, hi: float, pl: dict[str, PlacedBody]) -> tuple[float, float]:
        """``lo`` y ``hi`` de un eje que atraviesa paredes: llega a la cara de afuera."""
        wz = wall_planes(pl)
        sides_att = att.get(key, [])
        if "bottom" in sides_att:
            lo = min(lo, wz["bottom"][1])
        if "top" in sides_att:
            hi = max(hi, wz["top"][1])
        return lo, hi

    def socket_z(sk: _Socket, pl: dict[str, PlacedBody]) -> float:
        return pl[sk.body].z0 + body_t_of[sk.body] / 2.0

    def socketed(mesh, key, x, y, r, pl):
        sks = rod_sockets.get(key)
        if not sks:
            return mesh
        return _with_sockets(
            mesh, x * scale, y * scale, r * scale, (rod_r + clear) * scale, sks,
            lambda sk: socket_z(sk, pl) * scale,
        )  # fmt: skip

    def socket_info(key, pl, r):
        return [
            {
                "rod": sk.rod, "z_mm": socket_z(sk, pl) * scale,
                "angle_deg": math.degrees(math.atan2(sk.uy, sk.ux)) % 360.0,
                "diameter_mm": rod_diameter_mm, "hole_diameter_mm": 2.0 * (rod_r + clear) * scale,
                "depth_mm": r * scale,
            }
            for sk in rod_sockets.get(key, [])
        ]  # fmt: skip

    pins: dict[str, Any] = {}
    manifest_pins = []
    for k, pin in enumerate(problem.pins):
        if k in axle_of_pin:  # los ejes salen aparte, con su largo y su nombre
            continue
        lo_p, hi_p, _z0, _z1 = pin_extent(pin, placed)
        lo_p, hi_p = reach_walls(("pin", k), lo_p, hi_p, placed)
        x, y = (float(v) for v in pin.path[0])
        mesh = _cylinder(x, y, pin.radius, lo_p, hi_p)
        mesh.apply_scale(scale)
        mesh = socketed(mesh, ("pin", k), x, y, pin.radius, placed)
        label = f"pivote_{k + 1:02d}" if ("pin", k) in att else f"pasador_{k + 1:02d}"
        pins[label] = mesh
        assembled_parts.append(mesh)
        manifest_pins.append(
            {
                "file": f"pasadores/{label}.stl", "members": list(pin.members),
                "pivot": ("pin", k) in att, "wall_sides": att.get(("pin", k), []),
                "radius_mm": pin.radius * scale, "length_mm": (hi_p - lo_p) * scale,
                "x_mm": x * scale, "y_mm": y * scale,
                "sockets": socket_info(("pin", k), placed, pin.radius),
            }
        )  # fmt: skip

    axles: dict[str, Any] = {}
    manifest_axles = []
    sides: dict[str, str | None] = {}  # lado por el que sale cada eje de entrada
    labels = _unique_names([f"eje {'entrada ' if a.input else ''}{a.name}" for a in problem.axles])
    length = input_length_mm / scale
    end_len = input_end_mm / scale

    def axle_range(spec, pl: dict[str, PlacedBody], side: str | None) -> tuple[float, float]:
        z0 = min(pl[n].z0 for n in spec.members)
        z1 = max(pl[n].z1 for n in spec.members)
        lo, hi = z0 - extra, z1 + extra
        if spec.input and side == "top":
            hi = z1 + length
        elif spec.input and side == "bottom":
            lo = z0 - length
        lo, hi = reach_walls(("axle", spec.name), lo, hi, pl)
        wz = wall_planes(pl)
        if spec.input and side == "top" and "top" in att.get(("axle", spec.name), []):
            hi = wz["top"][1] + length  # la entrada sobresale de la cara de afuera de la pared
        if spec.input and side == "bottom" and "bottom" in att.get(("axle", spec.name), []):
            lo = wz["bottom"][1] - length
        return lo, hi

    for spec, label in zip(problem.axles, labels, strict=True):
        z0 = min(placed[n].z0 for n in spec.members)
        z1 = max(placed[n].z1 for n in spec.members)
        side = None
        if spec.input:
            # el prisma hexagonal es más ancho que el eje: el lado libre se mide con él
            reach = _hex_circumradius(spec.radius) if input_end == "hex" else spec.radius
            tried: dict[str, list[str]] = {}
            for sd in ("top", "bottom") if input_side == "auto" else (input_side,):
                band = (z1, z1 + length) if sd == "top" else (z0 - length, z0)
                tried[sd] = _blockers(problem, placed, spec, *band, reach + clear)
                if not tried[sd]:
                    side = sd
                    break
            if side is None:  # sin lado libre: se informa y se deja arriba (o el pedido)
                side = "top" if input_side == "auto" else input_side
                where = "; ".join(
                    f"por {'arriba' if sd == 'top' else 'abajo'} cruza {', '.join(names)}"
                    for sd, names in tried.items()
                )
                problems.append(f"eje de entrada {spec.name}: no tiene un lado libre ({where})")
        sides[spec.name] = side
        lo, hi = axle_range(spec, placed, side)
        mesh = _axle_mesh(spec, lo, hi, side, input_end, end_len, keyed)
        mesh.apply_scale(scale)
        mesh = socketed(mesh, ("axle", spec.name), spec.x, spec.y, spec.radius, placed)
        axles[label] = mesh
        assembled_parts.append(mesh)
        entry = {
            "file": f"ejes/{label}.stl", "name": spec.name, "input": spec.input,
            "members": list(spec.members), "radius_mm": spec.radius * scale,
            "length_mm": (hi - lo) * scale, "x_mm": spec.x * scale, "y_mm": spec.y * scale,
            "z0_mm": lo * scale, "z1_mm": hi * scale, "side": side,
            "protrusion_mm": input_length_mm if spec.input else pin_extra_mm,
            "wall_sides": att.get(("axle", spec.name), []),
            "sockets": socket_info(("axle", spec.name), placed, spec.radius),
            "key": shaft_key,
        }  # fmt: skip
        if keyed:
            entry["flat_distance_mm"] = KEY_FLAT * spec.radius * scale
            entry["flat_direction_deg"] = 0.0
        if spec.input:
            entry["end"] = input_end
            if input_end == "hex":
                entry["end_length_mm"] = input_end_mm
                entry["across_flats_mm"] = 2.0 * spec.radius * scale
        manifest_axles.append(entry)

    def build_walls(pl: dict[str, PlacedBody]) -> list[tuple[str, Any, float, str]]:
        """Láminas (etiqueta, malla acostada en z = 0, z0 en mm, lado) con un agujero por eje."""
        out: list[tuple[str, Any, float, str]] = []
        if plan is None:
            return out
        wz = wall_planes(pl)
        shaft_by_name = {sh.name: sh for sh in plan.shafts}
        for w in plan.walls:
            holes = []
            for name in w.shafts:
                sh = shaft_by_name[name]
                fit = clear if sh.kind == "axle" else pivot_fit_mm / scale
                holes.append(
                    Point(sh.x, sh.y).buffer(sh.radius + fit, quad_segs=CIRCLE_SEGMENTS // 4)
                )
            if len(plan.walls) == 2:
                holes += [
                    Point(q.x, q.y).buffer(q.radius + clear, quad_segs=CIRCLE_SEGMENTS // 4)
                    for q in plan.posts
                ]
            solid = Polygon(w.outline).difference(unary_union(holes))
            flat = _extrude(solid, wall_t)
            flat.apply_scale(scale)
            z0 = wz[w.side][0] if w.side == "top" else wz[w.side][1]
            label = "pared_inferior" if w.side == "bottom" else "pared_superior"
            out.append((label, flat, z0 * scale, w.side))
        return out

    def build_posts(pl: dict[str, PlacedBody]) -> list[tuple[str, Any]]:
        if plan is None or len(plan.walls) < 2:
            return []
        wz = wall_planes(pl)
        out = []
        for i, q in enumerate(plan.posts):
            m = _cylinder(q.x, q.y, q.radius, wz["bottom"][1], wz["top"][1])
            m.apply_scale(scale)
            out.append((f"poste_{i + 1:02d}", m))
        return out

    manifest_walls = []
    manifest_posts = []
    for label, flat, z0_mm, side in build_walls(placed):
        pieces[label] = flat
        up = flat.copy()
        up.apply_translation((0.0, 0.0, z0_mm))
        assembled_parts.append(up)
        assert plan is not None  # build_walls no da láminas sin plan
        w = next(w for w in plan.walls if w.side == side)
        manifest_walls.append(
            {
                "side": side, "file": f"piezas/{label}.stl", "z0_mm": z0_mm,
                "thickness_mm": wall_thickness_mm, "shafts": list(w.shafts),
                "width_mm": float(flat.extents[0]), "depth_mm": float(flat.extents[1]),
            }
        )  # fmt: skip
    for label, m in build_posts(placed):
        pins[label] = m
        assembled_parts.append(m)
        manifest_posts.append(
            {
                "file": f"pasadores/{label}.stl", "radius_mm": post_radius_mm,
                "length_mm": float(m.extents[2]),
            }
        )  # fmt: skip
    if plan is not None:
        for name in plan.unsupported:
            assert plan.blocked_by is not None  # lo llena el mismo plan que ``unsupported``
            below, above = plan.blocked_by[name]
            why = "; ".join(
                f"por {where} lo tapan las capas {', '.join(map(str, ls))}"
                for where, ls in (("abajo", below), ("arriba", above))
                if ls
            )
            problems.append(f"{name}: ninguna pared lo alcanza ({why})")
        problems.extend(plan.notes)

    rod_meshes: dict[str, Any] = {}
    manifest_rods = []
    for rod in rods:
        zc = placed[rod.name].z0 + body_t_of[rod.name] / 2.0
        mesh = _rod_mesh(rod, rod_diameter_mm / 2.0, zc * scale, scale)
        rod_meshes[rod.name] = mesh
        assembled_parts.append(mesh)
        d = np.array(rod.p1) - np.array(rod.p0)
        manifest_rods.append(
            {
                "name": rod.name, "diameter_mm": rod_diameter_mm,
                "length_mm": float(np.hypot(*d)) * scale, "z_mm": zc * scale,
                "from": {"kind": rod.ends[0][0], "id": rod.ends[0][1],
                         "x_mm": rod.p0[0] * scale, "y_mm": rod.p0[1] * scale},
                "to": {"kind": rod.ends[1][0], "id": rod.ends[1][1],
                       "x_mm": rod.p1[0] * scale, "y_mm": rod.p1[1] * scale},
            }
        )  # fmt: skip

    single = None
    manifest_single = None
    if single_piece:
        _t, _z, spaced = _placement(res, scale, layer_height_mm, gap_mm)
        parts = []
        for name, flat in flats.items():
            m = flat.copy()
            m.apply_translation((0.0, 0.0, spaced[name].z0 * scale))
            parts.append(m)
        for k, pin in enumerate(problem.pins):
            if k in axle_of_pin:
                continue
            lo_p, hi_p, _a, _b = pin_extent(pin, spaced)
            lo_p, hi_p = reach_walls(("pin", k), lo_p, hi_p, spaced)
            x, y = (float(v) for v in pin.path[0])
            m = _cylinder(x, y, pin.radius, lo_p, hi_p)
            m.apply_scale(scale)
            parts.append(socketed(m, ("pin", k), x, y, pin.radius, spaced))
        for spec in problem.axles:
            ax_side = sides[spec.name]
            lo, hi = axle_range(spec, spaced, ax_side)
            m = _axle_mesh(spec, lo, hi, ax_side, input_end, end_len, keyed)
            m.apply_scale(scale)
            parts.append(socketed(m, ("axle", spec.name), spec.x, spec.y, spec.radius, spaced))
        for rod in rods:  # las varillas van en su sitio (a la altura de la capa con la luz)
            zc = spaced[rod.name].z0 + body_t_of[rod.name] / 2.0
            parts.append(_rod_mesh(rod, rod_diameter_mm / 2.0, zc * scale, scale))
        for _label, flat, z0_mm, _side in build_walls(spaced):
            m = flat.copy()
            m.apply_translation((0.0, 0.0, z0_mm))
            parts.append(m)
        parts.extend(m for _label, m in build_posts(spaced))
        single = trimesh.util.concatenate(parts) if parts else trimesh.Trimesh()
        if parts:  # apoyada en la cama: lo más bajo (la punta de un pasador o eje) en z = 0
            single.apply_translation((0.0, 0.0, -float(single.bounds[0][2])))
        ext = single.extents
        manifest_single = {
            "file": "una_pieza.stl", "layer_gap_mm": gap_mm,
            "extents_mm": [float(ext[0]), float(ext[1]), float(ext[2])],
        }  # fmt: skip

    assembled = trimesh.util.concatenate(assembled_parts) if assembled_parts else trimesh.Trimesh()
    manifest = {
        "schema": SCHEMA,
        "scale_mm_per_unit": scale,
        "clearance_mm": clearance_mm,
        "layer_height_mm": layer_height_mm,
        "n_layers": res.plan.n_layers,
        "total_height_mm": (layer_z[-1] + layer_thick[-1]) * scale if layer_z else 0.0,
        "layers": [
            {"layer": i, "z0_mm": z * scale, "thickness_mm": t * scale, "pieces": names}
            for i, (z, t, names) in enumerate(
                zip(layer_z, layer_thick, res.by_layer(), strict=True)
            )
        ],
        "pieces": manifest_pieces,
        "pins": manifest_pins,
        "axles": manifest_axles,
        "single_piece": manifest_single,
        "walls": manifest_walls,
        "posts": manifest_posts,
        "support": None
        if plan is None
        else {
            "unsupported": list(plan.unsupported),
            "shafts": [
                {"name": sh.name, "kind": sh.kind, "reach_bottom": plan.reach[sh.name][0],
                 "reach_top": plan.reach[sh.name][1], "walls": att.get(
                    ("axle", sh.name) if sh.kind == "axle" else pivot_key[sh.name], [])}
                for sh in plan.shafts
            ],
        },
        "rods": manifest_rods,
        "rods_skipped": [{"name": n, "reason": why} for n, why in rods_skipped],
        "assembly": {"mechanisms": mount_angles(rig)} if rig is not None else None,
        "problems": problems,
    }  # fmt: skip
    return ExportSet(pieces, pins, assembled, manifest, tuple(problems), axles, single, rod_meshes)


def write_export(exp: ExportSet, directory: str | Path) -> list[Path]:
    """Escribe ``piezas/*.stl``, ``pasadores/*.stl``, ``ejes/*.stl``, ``ensamblado.stl``,
    ``una_pieza.stl`` (si se pidió) y ``manifiesto.json``."""
    root = Path(directory)
    written: list[Path] = []
    for sub, group in (("piezas", exp.pieces), ("pasadores", exp.pins), ("ejes", exp.axles)):
        (root / sub).mkdir(parents=True, exist_ok=True)
        for name, mesh in group.items():
            path = root / sub / f"{name}.stl"
            mesh.export(path)
            written.append(path)
    root.mkdir(parents=True, exist_ok=True)
    asm = root / "ensamblado.stl"
    exp.assembled.export(asm)
    written.append(asm)
    if exp.single is not None:
        one = root / "una_pieza.stl"
        exp.single.export(one)
        written.append(one)
    man = root / "manifiesto.json"
    tmp = man.with_suffix(".tmp")
    tmp.write_text(json.dumps(exp.manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(man)
    written.append(man)
    return written

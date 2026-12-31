"""Impresión de prueba (M7): un cuadrilátero con manivela y una tira para elegir la holgura.

Antes de imprimir un personaje entero conviene imprimir esto, que es chico: la tira de holguras
da la holgura radial que tiene que usar la impresora (la menor en que el pasador gira suelto) y
el cuadrilátero de manivela y balancín prueba el mecanismo armado, con el eje de entrada para
acoplar la manivela o un taladro. Todo en milímetros (``scale`` = 1), sin GTK.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from shapely.geometry import MultiPoint, Point, Polygon, box
from shapely.ops import unary_union

from mechchar.core.layerbuild import AxleSpec, LayerProblem
from mechchar.core.layerplan import PlacedBody, RigLayers
from mechchar.core.layers import Body, Pin, assign_layers, layer_offsets
from mechchar.export.stl import (
    CIRCLE_SEGMENTS,
    ExportSet,
    _cylinder,
    _extrude,
    build_export,
)

N_STEPS = 36  # posiciones de la manivela en un giro


def fourbar_positions(
    crank_mm: float, coupler_mm: float, rocker_mm: float, frame_mm: float, theta: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Articulaciones A (bancada, manivela), C (manivela, acoplador), E (acoplador, balancín) y
    D (bancada, balancín) con la manivela a ``theta``. A en el origen y D sobre el eje x; E es la
    intersección de los círculos de C y D que queda arriba."""
    a = np.zeros(2)
    d = np.array([frame_mm, 0.0])
    c = crank_mm * np.array([math.cos(theta), math.sin(theta)])
    v = d - c
    dist = float(np.hypot(*v))
    if dist > coupler_mm + rocker_mm or dist < abs(coupler_mm - rocker_mm):
        raise ValueError("el cuadrilátero no se puede armar con esos largos")
    along = (coupler_mm**2 - rocker_mm**2 + dist**2) / (2.0 * dist)
    h = math.sqrt(max(coupler_mm**2 - along**2, 0.0))
    base = c + v * (along / dist)
    e = base + h * np.array([-v[1], v[0]]) / dist  # la rama de arriba
    return a, c, e, d


def check_crank_rocker(crank_mm: float, coupler_mm: float, rocker_mm: float, frame_mm: float):
    """Lanza ``ValueError`` si la manivela no da vueltas completas (Grashof con manivela corta)."""
    links = [crank_mm, coupler_mm, rocker_mm, frame_mm]
    if any(not (math.isfinite(v) and v > 0.0) for v in links):
        raise ValueError("los largos tienen que ser positivos")
    if crank_mm != min(links):
        raise ValueError("la manivela tiene que ser el eslabón más corto")
    if min(links) + max(links) >= sum(links) - min(links) - max(links):
        raise ValueError("no cumple Grashof: la manivela no daría una vuelta completa")


def _stadium(p: np.ndarray, q: np.ndarray, width_mm: float) -> Polygon:
    """Eslabón de ``width_mm`` de ancho entre los centros ``p`` y ``q``."""
    hull = MultiPoint([tuple(p), tuple(q)]).convex_hull
    return hull.buffer(width_mm / 2.0, quad_segs=CIRCLE_SEGMENTS // 4)


def fourbar_test(
    *,
    crank_mm: float = 15.0,
    coupler_mm: float = 50.0,
    rocker_mm: float = 45.0,
    frame_mm: float = 50.0,
    pin_diameter_mm: float = 3.0,
    thickness_mm: float = 3.0,
    clearance_mm: float = 0.3,
    min_wall_mm: float = 1.2,
    layer_height_mm: float = 0.0,
    input_length_mm: float = 25.0,
    input_end: str = "hex",
) -> ExportSet:
    """Cuadrilátero con manivela listo para imprimir: bancada, manivela, acoplador y balancín
    con sus pasadores y el eje de entrada (en la articulación de la manivela con la bancada).

    Las capas salen del mismo solver que usa el personaje, así que la prueba también ejercita
    el apilado y el largo de los pasadores. Lanza ``ValueError`` si los largos no arman un
    cuadrilátero de manivela y balancín."""
    check_crank_rocker(crank_mm, coupler_mm, rocker_mm, frame_mm)
    if not (math.isfinite(pin_diameter_mm) and pin_diameter_mm > 0.0):
        raise ValueError("pin_diameter_mm debe ser positivo")
    pin_r = pin_diameter_mm / 2.0
    width = 2.0 * (pin_r + clearance_mm + min_wall_mm + 0.3)
    thetas = np.linspace(0.0, 2.0 * math.pi, N_STEPS, endpoint=False)
    joints = [fourbar_positions(crank_mm, coupler_mm, rocker_mm, frame_mm, t) for t in thetas]

    def shapes(i: int, j: int) -> tuple[np.ndarray, ...]:
        out = []
        for jt in joints:
            ring = np.asarray(_stadium(jt[i], jt[j], width).exterior.coords)[:-1]
            out.append(ring)
        return tuple(out)

    names = ("bancada", "manivela", "acoplador", "balancin")
    # índices de articulación: 0 = A, 1 = C, 2 = E, 3 = D
    ends = {"bancada": (0, 3), "manivela": (0, 1), "acoplador": (1, 2), "balancin": (3, 2)}
    bodies = tuple(Body(n, shapes(*ends[n]), thickness=thickness_mm) for n in names)
    path = {k: np.array([jt[k] for jt in joints]) for k in range(4)}
    pins = (
        Pin(("bancada", "manivela"), path[0], radius=pin_r, open_end=True),
        Pin(("manivela", "acoplador"), path[1], radius=pin_r),
        Pin(("acoplador", "balancin"), path[2], radius=pin_r),
        Pin(("bancada", "balancin"), path[3], radius=pin_r),
    )
    # la manivela va fija al eje (eje «D») y la bancada gira libre sobre él (agujero redondo):
    # con las dos en «D» el eje las trabaría entre sí
    axles = (
        AxleSpec(
            "manivela", 0.0, 0.0, ("bancada", "manivela"), pin_r,
            input=True, pin=0, loose=("bancada",),
        ),
    )  # fmt: skip
    problem = LayerProblem(bodies, pins, (), N_STEPS, axles)
    plan = assign_layers(bodies, pins, open_ends=True)
    if not plan.ok:
        raise ValueError(f"no hay capas posibles: {'; '.join(plan.problems)}")
    thick, z = layer_offsets(plan, bodies)
    placed = tuple(
        PlacedBody(b.name, plan.layers[b.name], z[plan.layers[b.name]],
                   z[plan.layers[b.name]] + thick[plan.layers[b.name]])
        for b in bodies
    )  # fmt: skip
    res = RigLayers(problem, plan, tuple(thick), tuple(z), placed, False, ())
    return build_export(
        res,
        scale=1.0,
        clearance_mm=clearance_mm,
        min_wall_mm=min_wall_mm,
        input_length_mm=input_length_mm,
        input_end=input_end,
        input_end_mm=min(10.0, input_length_mm),
        layer_height_mm=layer_height_mm,
    )


def clearance_strip(
    *,
    pin_diameter_mm: float = 3.0,
    thickness_mm: float = 3.0,
    clearances_mm: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5),
    min_wall_mm: float = 1.2,
    pin_length_mm: float | None = None,
):
    """Tira con un agujero por cada holgura de ``clearances_mm`` (de menor a mayor, el borde
    biselado marca el lado de la menor) y un pasador de prueba. Devuelve (tira, pasador,
    descripción de los agujeros)."""
    if not clearances_mm or list(clearances_mm) != sorted(set(clearances_mm)):
        raise ValueError("las holguras tienen que ser distintas y estar de menor a mayor")
    if any(not (math.isfinite(c) and c >= 0.0) for c in clearances_mm):
        raise ValueError("las holguras no pueden ser negativas")
    if not (math.isfinite(pin_diameter_mm) and pin_diameter_mm > 0.0):
        raise ValueError("pin_diameter_mm debe ser positivo")
    pin_r = pin_diameter_mm / 2.0
    r_max = pin_r + max(clearances_mm)
    pitch = 2.0 * r_max + 2.0 * min_wall_mm + 0.5
    height = 2.0 * (r_max + min_wall_mm + 0.3)
    length = pitch * len(clearances_mm) + 0.5
    bar = box(0.0, 0.0, length, height)
    # un bisel en la esquina de la menor holgura, para no confundir el orden al sacarla de la cama
    bar = bar.difference(Polygon([(0.0, 0.0), (0.0, height * 0.35), (height * 0.35, 0.0)]))
    info = []
    discs = []
    for i, c in enumerate(clearances_mm):
        cx, cy = 0.25 + pitch * (i + 0.5), height / 2.0
        discs.append(Point(cx, cy).buffer(pin_r + c, quad_segs=CIRCLE_SEGMENTS // 4))
        info.append({"index": i + 1, "clearance_mm": c, "hole_diameter_mm": 2.0 * (pin_r + c),
                     "x_mm": cx, "y_mm": cy})  # fmt: skip
    strip = _extrude(bar.difference(unary_union(discs)), thickness_mm)
    p_len = pin_length_mm if pin_length_mm is not None else thickness_mm + 4.0
    pin = _cylinder(0.0, 0.0, pin_r, 0.0, p_len)
    return strip, pin, info


def build_test_print(
    *,
    pin_diameter_mm: float = 3.0,
    thickness_mm: float = 3.0,
    clearances_mm: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5),
    **fourbar_kwargs,
) -> ExportSet:
    """El cuadrilátero de prueba más la tira de holguras, en un solo ``ExportSet`` (para
    ``write_export`` y ``build_plates``). ``manifest["clearance_strip"]`` dice qué agujero
    tiene cada holgura. ``fourbar_kwargs`` va a ``fourbar_test``."""
    exp = fourbar_test(pin_diameter_mm=pin_diameter_mm, thickness_mm=thickness_mm, **fourbar_kwargs)
    strip, pin, holes = clearance_strip(
        pin_diameter_mm=pin_diameter_mm,
        thickness_mm=thickness_mm,
        clearances_mm=clearances_mm,
        min_wall_mm=fourbar_kwargs.get("min_wall_mm", 1.2),
    )
    manifest = dict(exp.manifest)
    manifest["clearance_strip"] = {
        "piece": "tira_holguras",
        "pin": "pasador_prueba",
        "holes": holes,
        "how_to_read": "la holgura a usar es la del primer agujero (de menor a mayor) en que el "
        "pasador de prueba gira suelto, sin trabarse ni jugar de más; el bisel marca el lado de "
        "la menor",
    }
    pieces = {**exp.pieces, "tira_holguras": strip}
    pins = {**exp.pins, "pasador_prueba": pin}
    return replace(exp, pieces=pieces, pins=pins, manifest=manifest)

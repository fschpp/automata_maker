"""Piezas imprimibles del par de engranajes no circulares (§4.3): los dos engranajes con el
agujero «D» de su eje, los ejes y el manifiesto con la tabla de la función de tiempo.

Todo en milímetros (el par ya viene en milímetros). Se escribe con ``write_export`` y se acomoda en
la cama con ``build_plates`` como cualquier otro ``ExportSet``.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
from shapely.geometry import Polygon

from mechchar.core.noncircular import NonCircularPair
from mechchar.export.stl import (
    SCHEMA,
    SHAFT_KEYS,
    ExportSet,
    _extrude,
    _key_profile,
    _shaft,
    _trimesh,
)


def build_pair_export(
    pair: NonCircularPair,
    *,
    thickness_mm: float = 4.0,
    shaft_diameter_mm: float = 4.0,
    clearance_mm: float = 0.3,
    min_wall_mm: float = 1.2,
    shaft_key: str = "d",
    shaft_extra_mm: float = 3.0,
) -> ExportSet:
    """Engranajes, ejes y ensamblado del par ``pair`` (en milímetros).

    Cada engranaje lleva un agujero para su eje de ``shaft_diameter_mm`` más ``clearance_mm``; con
    ``shaft_key="d"`` el eje tiene un plano del lado +x y el agujero el mismo perfil, así que el
    engranaje gira con el eje y queda en el ángulo de montaje en que está dibujado (motor y movido
    a ``θ`` = 0). Los ejes sobresalen ``shaft_extra_mm`` de cada cara. ``problems`` avisa si el
    agujero deja menos de ``min_wall_mm`` de pared hasta el fondo de los dientes."""
    for name, v in (
        ("thickness_mm", thickness_mm),
        ("shaft_diameter_mm", shaft_diameter_mm),
        ("min_wall_mm", min_wall_mm),
        ("shaft_extra_mm", shaft_extra_mm),
    ):
        if not (math.isfinite(v) and v > 0.0):
            raise ValueError(f"{name} debe ser positivo")
    if not (math.isfinite(clearance_mm) and clearance_mm >= 0.0):
        raise ValueError("clearance_mm no puede ser negativo")
    if shaft_key not in SHAFT_KEYS:
        raise ValueError(f"shaft_key debe ser uno de {SHAFT_KEYS}")
    trimesh = _trimesh()
    keyed = shaft_key == "d"
    r = shaft_diameter_mm / 2.0
    problems: list[str] = []
    pieces = {}
    axles = {}
    parts = []
    shaft_len = thickness_mm + 2.0 * shaft_extra_mm
    for label, outline, cx in (
        ("engranaje_motor", pair.outline1, 0.0),
        ("engranaje_movido", pair.outline2, pair.a),
    ):
        gear = Polygon(outline).buffer(0)
        hole = _key_profile(0.0, 0.0, r, keyed, clearance_mm)
        root = float(np.hypot(*outline.T).min())
        if root - (r + clearance_mm) < min_wall_mm:
            problems.append(
                f"{label}: queda menos de {min_wall_mm:g} mm de pared entre el agujero y el fondo"
            )
        solid = gear.difference(hole)
        if not isinstance(solid, Polygon):  # el agujero parte (o se come) el engranaje
            problems.append(f"{label}: el agujero parte el engranaje")
            solid = max(getattr(solid, "geoms", [gear]), key=lambda g: g.area)
        flat = _extrude(solid, thickness_mm)
        pieces[label] = flat
        placed = flat.copy()
        # el movido está dibujado en su marco: en θ = 0 va sin girar, a distancia a del motor
        placed.apply_translation((cx, 0.0, 0.0))
        parts.append(placed)
        shaft = _shaft(
            SimpleNamespace(x=cx, y=0.0, radius=r),
            -shaft_extra_mm,
            thickness_mm + shaft_extra_mm,
            keyed,
        )
        axles[label.replace("engranaje", "eje")] = shaft
        parts.append(shaft)
    assembled = trimesh.util.concatenate(parts)
    table = [
        [float(math.degrees(t)), float(math.degrees(p))]
        for t, p in zip(
            pair.theta[:: len(pair.theta) // 36], pair.phi[:: len(pair.phi) // 36], strict=True
        )
    ]
    manifest = {
        "schema": SCHEMA,
        "kind": "noncircular_pair",
        "center_distance_mm": pair.a,
        "n_teeth": pair.n_teeth,
        "module_mm": pair.module,
        "perimeter_mm": pair.perimeter,
        "ratio_min": pair.ratio_range[0],
        "ratio_max": pair.ratio_range[1],
        "thickness_mm": thickness_mm,
        "shaft_diameter_mm": shaft_diameter_mm,
        "clearance_mm": clearance_mm,
        "shaft_key": shaft_key,
        "pieces": [
            {"name": "engranaje_motor", "file": "piezas/engranaje_motor.stl", "x_mm": 0.0},
            {"name": "engranaje_movido", "file": "piezas/engranaje_movido.stl", "x_mm": pair.a},
        ],
        "axles": [
            {"file": f"ejes/{k}.stl", "length_mm": shaft_len, "diameter_mm": shaft_diameter_mm}
            for k in axles
        ],
        "timing_deg": table,  # [ángulo del motor, ángulo del movido], unos 37 puntos por vuelta
        "problems": problems,
    }
    return ExportSet(pieces, {}, assembled, manifest, tuple(problems), axles)

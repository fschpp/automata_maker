"""Personaje propio desde un archivo (JSON o SVG), listo para usarlo en la ventana. Sin GTK.

El JSON es el de ``Character.save`` más ``marker`` y, opcionales, ``attach`` y ``ellipse`` (curva
inicial: centro x, y y semiejes). Sin ``pose``, el contorno de una pieza va en coordenadas del
mundo. Para el SVG, ver ``core/svgimport.py``.

``CharacterFile.data`` es el personaje completo como diccionario: se guarda dentro del proyecto,
así que un proyecto se abre aunque el archivo original ya no esté.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import Point, Polygon

from mechchar.core.actuation import advise, suggest_attach_points
from mechchar.core.assembly import rot
from mechchar.core.character import (
    Character,
    CharacterSpec,
    PartOverride,
    PointRef,
    apply_overrides,
)

KEY = "propio"  # prefijo del mecanismo en la exportación
DEFAULT_SEMIAXES = (0.3, 0.18)
SIZE_RANGE = (1.5, 6.0)  # fuera de esto las tolerancias del solver quedan mal puestas


@dataclass(frozen=True)
class CharacterFile:
    data: dict[str, Any]
    character: Character
    attach: PointRef
    marker: PointRef
    ellipse: tuple[float, float, float, float]
    warnings: tuple[str, ...] = ()

    def bounds(self) -> tuple[float, float, float, float]:
        state = self.character.build()[1]
        pts = np.vstack(
            [self.character.part_polygon(state, i) for i in range(len(self.character.parts))]
        )
        (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
        return float(x0), float(y0), float(x1), float(y1)


def _numbers(values: Any, n: int, what: str) -> list[float]:
    out = [float(v) for v in values]
    if len(out) != n or not all(math.isfinite(v) for v in out):
        raise ValueError(f"{what}: se esperaban {n} números")
    return out


def _local_frame(world: list[list[float]]) -> tuple[list[float], list[list[float]]]:
    """Pose y contorno local de una pieza dada en el mundo: origen en el centroide y eje x a lo
    largo de la pieza (``suggest_attach_points`` busca puntos sobre ese eje)."""
    poly = Polygon(world)
    c = np.array([poly.centroid.x, poly.centroid.y])
    corners = np.array(poly.minimum_rotated_rectangle.exterior.coords[:3])
    e1, e2 = corners[1] - corners[0], corners[2] - corners[1]
    axis = e1 if np.linalg.norm(e1) >= np.linalg.norm(e2) else e2
    theta = math.atan2(axis[1], axis[0])
    theta = (theta + math.pi / 2) % math.pi - math.pi / 2
    local = (np.array(world) - c) @ rot(-theta).T
    return [float(c[0]), float(c[1]), theta], local.tolist()


def _part(raw: dict[str, Any]) -> dict[str, Any]:
    name = str(raw["name"])
    outline = [_numbers(v, 2, f"contorno de «{name}»") for v in raw["outline"]]
    if len(outline) < 3 or not (Polygon(outline).is_valid and Polygon(outline).area > 1e-6):
        raise ValueError(f"«{name}»: el contorno no es un polígono simple con área")
    if "pose" in raw:
        pose = _numbers(raw["pose"], 3, f"pose de «{name}»")
    else:
        pose, outline = _local_frame(outline)
    return {
        "name": name,
        "pose": pose,
        "outline": outline,
        "fixed": bool(raw.get("fixed", False)),
        "z": _numbers([raw.get("z", 0.0)], 1, f"z de «{name}»")[0],
    }


def _ref(raw: Any, character: Character, what: str) -> PointRef:
    part = str(raw["part"])
    if part not in {p.name for p in character.parts}:
        raise ValueError(f"«{what}» nombra una pieza que no existe: «{part}»")
    x, y = _numbers(raw["point"], 2, what)
    return PointRef(part, (x, y))


def _default_attach(character: Character, marker: PointRef) -> PointRef:
    state = character.build()[1]
    for ref, _score in suggest_attach_points(character, marker, limit=len(character.parts)):
        poly = Polygon(character.part_polygon(state, character.index(ref.part)))
        if poly.covers(Point(ref.point)):
            return ref
    raise ValueError(
        "no encontré dónde unir el mecanismo; agregá «attach» sobre un punto que se mueva en el "
        "plano (revisá que el personaje tenga 2 grados de libertad)"
    )


def _problems(character: Character) -> list[str]:
    out: list[str] = []
    joined = {name for pv in character.pivots for name in (pv.a, pv.b)}
    loose = [p.name for p in character.parts if not p.fixed and p.name not in joined]
    if loose:
        out.append(f"Sin ninguna articulación: {', '.join(loose)}.")
    dof = character.analyze().dof
    if dof != 2:
        out.append(
            f"El personaje tiene {dof} grados de libertad y para un solo mecanismo tienen que "
            "ser 2 (p. ej. cuerpo fijo → brazo → antebrazo)."
        )
    return out


def character_from_data(data: Any) -> CharacterFile:
    """Valida y normaliza el diccionario de un personaje. ``ValueError`` si no sirve."""
    if not isinstance(data, dict) or "parts" not in data:
        raise ValueError("el archivo no es un personaje (le falta «parts»)")
    try:
        full = {
            "version": data.get("version", 1),
            "name": str(data.get("name") or "personaje"),
            "parts": [_part(p) for p in data["parts"]],
            "pivots": [
                {
                    "a": str(v["a"]),
                    "b": str(v["b"]),
                    "point": _numbers(v["point"], 2, "punto de un pivote"),
                }
                for v in data.get("pivots", [])
            ],
        }
        character = Character.from_dict(full)
        if not any(p.fixed for p in character.parts):
            raise ValueError("falta al menos una pieza fija (el chasis)")
        if all(p.fixed for p in character.parts):
            raise ValueError("todas las piezas son fijas: no hay nada que mover")
        if "marker" not in data:
            raise ValueError("falta «marker»: el punto que tiene que seguir la curva")
        marker = _ref(data["marker"], character, "marker")
        attach = (
            _ref(data["attach"], character, "attach")
            if "attach" in data
            else _default_attach(character, marker)
        )
        ellipse = _numbers(
            data.get("ellipse", [*marker.point, *DEFAULT_SEMIAXES]), 4, "ellipse"
        )
    except (KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"personaje incompleto o mal formado ({exc!r})") from exc
    for key, ref in (("attach", attach), ("marker", marker)):
        full[key] = {"part": ref.part, "point": list(ref.point)}
    full["ellipse"] = ellipse
    warnings = _problems(character)
    advice = advise(character, attach, marker)
    if not advice.ok:
        warnings.append(advice.text)
    cx, cy, a, b = ellipse
    out = CharacterFile(full, character, attach, marker, (cx, cy, a, b))
    x0, y0, x1, y1 = out.bounds()
    size = max(x1 - x0, y1 - y0)
    if not SIZE_RANGE[0] <= size <= SIZE_RANGE[1]:
        warnings.append(f"Mide {size:.3g} unidades; conviene que mida entre 2 y 4.")
    return CharacterFile(full, character, attach, marker, (cx, cy, a, b), tuple(warnings))


def load_character_file(path: str | Path) -> CharacterFile:
    """Lee un personaje de un ``.svg`` o un ``.json``."""
    path = Path(path)
    extra: list[str] = []
    if path.suffix.lower() == ".svg":
        from mechchar.core.svgimport import svg_to_data

        data, extra = svg_to_data(path.read_bytes(), path.stem)
    else:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise ValueError("el archivo no es JSON válido (¿era un .svg?)") from exc
        if isinstance(data, dict):
            data.setdefault("name", path.stem)
    out = character_from_data(data)
    return CharacterFile(
        out.data, out.character, out.attach, out.marker, out.ellipse, (*extra, *out.warnings)
    )


def custom_spec(loaded: CharacterFile) -> CharacterSpec:
    """El personaje cargado como escena de la ventana."""

    def factory(overrides: Sequence[PartOverride] = ()) -> Character:
        return apply_overrides(loaded.character, overrides)

    x0, y0, x1, y1 = loaded.bounds()
    return CharacterSpec(
        KEY,
        "Mi personaje",
        factory,
        loaded.attach,
        loaded.marker,
        loaded.ellipse,
        (x0 - 1.0, y0 - 1.0, x1 + 1.0, y1 + 1.0),
        f"«{loaded.character.name}»: arrastrá la curva que debe dibujar el punto rojo; el "
        "naranja es donde se une el mecanismo (cambialos con «Marcador» y «Actuación»). "
        "Presioná «Ajustar».",
        "tu personaje",
        "la zona que alcanza el marcador",
    )

"""Exportación a STL (M7, bundle 1). Sin GTK; necesita ``trimesh`` (extra ``export``).

Desde el resultado de capas (``layerplan.RigLayers``) saca:

* **una pieza por cuerpo**: su contorno en el paso 0 del ciclo extruido a su espesor, con un
  agujero por cada pasador que lo atraviesa (radio del pasador + holgura). Va acostada, con la
  cara inferior en ``z`` = 0, lista para imprimir;
* **un pasador por cada ``Pin``**: un cilindro que cruza todas las capas de sus piezas;
* **el ensamblado**: todo en su posición del paso 0 y en su altura de capa;
* **un manifiesto** con las capas de abajo hacia arriba (la guía de armado) y qué pasador cruza
  qué piezas.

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
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import MultiPolygon, Point, Polygon
from shapely.ops import unary_union

from mechchar.core.layerplan import RigLayers

CIRCLE_SEGMENTS = 32
SCHEMA = 1


@dataclass(frozen=True)
class ExportSet:
    pieces: dict[str, Any]  # nombre de archivo (sin .stl) -> trimesh.Trimesh, acostada en z = 0
    pins: dict[str, Any]  # idem, en su posición de ensamblado
    assembled: Any  # trimesh.Trimesh con todo en su sitio
    manifest: dict
    problems: tuple[str, ...] = field(default=())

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


def build_export(
    res: RigLayers,
    *,
    scale: float = 10.0,
    clearance_mm: float = 0.3,
    min_wall_mm: float = 1.2,
    pin_extra_mm: float = 1.0,
) -> ExportSet:
    """Mallas de las piezas, los pasadores y el ensamblado del resultado de capas.

    ``scale``: mm por unidad del mundo. ``clearance_mm``: holgura radial de cada agujero.
    ``min_wall_mm``: pared mínima alrededor de un agujero. ``pin_extra_mm``: lo que cada pasador
    sobresale por encima y por debajo de las capas que cruza."""
    for name, v in (("scale", scale), ("min_wall_mm", min_wall_mm), ("pin_extra_mm", pin_extra_mm)):
        if not (math.isfinite(v) and v > 0.0):
            raise ValueError(f"{name} debe ser positivo")
    if not (math.isfinite(clearance_mm) and clearance_mm >= 0.0):
        raise ValueError("clearance_mm no puede ser negativo")
    if not res.ok:
        raise ValueError("el resultado de capas tiene problemas: no hay nada que exportar")
    trimesh = _trimesh()

    problem = res.problem
    clear = clearance_mm / scale
    wall = min_wall_mm / scale
    placed = {b.name: b for b in res.bodies}
    holes: dict[str, list[tuple[float, float, float, int]]] = {b.name: [] for b in problem.bodies}
    for k, pin in enumerate(problem.pins):
        x, y = (float(v) for v in pin.path[0])
        for name in pin.members:
            holes[name].append((x, y, pin.radius + clear, k))

    problems: list[str] = []
    file_names = dict(zip((b.name for b in problem.bodies), _unique_names(
        [b.name for b in problem.bodies]), strict=True))  # fmt: skip
    pieces: dict[str, Any] = {}
    assembled_parts = []
    manifest_pieces = []
    for body in problem.bodies:
        poly = Polygon(np.asarray(body.shapes[0], dtype=float))
        if not poly.is_valid:
            poly = poly.buffer(0)
        discs = [
            Point(x, y).buffer(r, quad_segs=CIRCLE_SEGMENTS // 4)
            for x, y, r, _ in holes[body.name]
        ]
        for (*_, k), d in zip(holes[body.name], discs, strict=True):
            if not poly.contains(d):
                problems.append(f"{body.name}: el agujero del pasador {k} se sale del contorno")
            elif not poly.buffer(-wall).contains(d):
                problems.append(
                    f"{body.name}: queda menos de {min_wall_mm:g} mm de pared junto al pasador {k}"
                )
        solid = poly.difference(unary_union(discs)) if discs else poly
        if isinstance(solid, MultiPolygon):
            problems.append(f"{body.name}: los agujeros parten la pieza en {len(solid.geoms)}")
            solid = max(solid.geoms, key=lambda g: g.area)
        if solid.is_empty or not isinstance(solid, Polygon):
            problems.append(f"{body.name}: no queda material")
            continue
        flat = _extrude(solid, body.thickness)
        flat.apply_scale(scale)
        pieces[file_names[body.name]] = flat
        pb = placed[body.name]
        up = flat.copy()
        up.apply_translation((0.0, 0.0, pb.z0 * scale))
        assembled_parts.append(up)
        manifest_pieces.append(
            {
                "name": body.name, "file": f"piezas/{file_names[body.name]}.stl",
                "layer": pb.layer, "z0_mm": pb.z0 * scale, "thickness_mm": body.thickness * scale,
                "holes": [k for *_, k in holes[body.name]],
            }
        )  # fmt: skip

    pins: dict[str, Any] = {}
    manifest_pins = []
    extra = pin_extra_mm / scale
    for k, pin in enumerate(problem.pins):
        zs0 = min(placed[n].z0 for n in pin.members)
        zs1 = max(placed[n].z1 for n in pin.members)
        x, y = (float(v) for v in pin.path[0])
        mesh = _cylinder(x, y, pin.radius, zs0 - extra, zs1 + extra)
        mesh.apply_scale(scale)
        label = f"pasador_{k + 1:02d}"
        pins[label] = mesh
        assembled_parts.append(mesh)
        manifest_pins.append(
            {
                "file": f"pasadores/{label}.stl", "members": list(pin.members),
                "radius_mm": pin.radius * scale, "length_mm": (zs1 - zs0 + 2 * extra) * scale,
                "x_mm": x * scale, "y_mm": y * scale,
            }
        )  # fmt: skip

    assembled = trimesh.util.concatenate(assembled_parts) if assembled_parts else trimesh.Trimesh()
    manifest = {
        "schema": SCHEMA,
        "scale_mm_per_unit": scale,
        "clearance_mm": clearance_mm,
        "n_layers": res.plan.n_layers,
        "total_height_mm": res.total_height * scale,
        "layers": [
            {"layer": i, "z0_mm": z * scale, "thickness_mm": t * scale, "pieces": names}
            for i, (z, t, names) in enumerate(
                zip(res.layer_z, res.thickness, res.by_layer(), strict=True)
            )
        ],
        "pieces": manifest_pieces,
        "pins": manifest_pins,
        "problems": problems,
    }  # fmt: skip
    return ExportSet(pieces, pins, assembled, manifest, tuple(problems))


def write_export(exp: ExportSet, directory: str | Path) -> list[Path]:
    """Escribe ``piezas/*.stl``, ``pasadores/*.stl``, ``ensamblado.stl`` y ``manifiesto.json``."""
    root = Path(directory)
    written: list[Path] = []
    for sub, group in (("piezas", exp.pieces), ("pasadores", exp.pins)):
        (root / sub).mkdir(parents=True, exist_ok=True)
        for name, mesh in group.items():
            path = root / sub / f"{name}.stl"
            mesh.export(path)
            written.append(path)
    root.mkdir(parents=True, exist_ok=True)
    asm = root / "ensamblado.stl"
    exp.assembled.export(asm)
    written.append(asm)
    man = root / "manifiesto.json"
    tmp = man.with_suffix(".tmp")
    tmp.write_text(json.dumps(exp.manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(man)
    written.append(man)
    return written

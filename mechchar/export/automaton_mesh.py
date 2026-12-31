"""Mallas imprimibles de un ``automaton.Design``. Sin GTK; necesita ``trimesh`` y ``manifold3d``.

Cada sólido se arma como «prismas que suman menos prismas que restan» (contorno en ``xy`` y franja
en ``z``), que alcanza para agujeros pasantes y ciegos, avellanados, ventanas y relieves. Las
piezas se exportan como se imprimen (apoyadas en ``z`` = 0); los ejes, pasadores y postes salen en
su posición de armado y ``plate.build_plates`` los acuesta: todos llevan un plano del lado +x que
queda contra la cama.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from shapely.geometry import MultiPoint, Polygon, box
from shapely.geometry.polygon import orient

from mechchar.export.automaton import (
    BLIND_MM,
    BORE_MM,
    CRANK_GAP_MM,
    CRANK_MM,
    CRANK_THICK_MM,
    CRANK_WIDTH_MM,
    FRONT_BLIND_MM,
    PLATE_MM,
    POST_R_MM,
    SLOT_MM,
    TIGHT_MM,
    WALL_MM,
    Design,
    Rod,
    disc,
    swept,
)
from mechchar.export.stl import ExportSet, _trimesh, safe_name

SHAFT_FLAT = 0.65  # distancia del plano de un eje «D» a su centro, en radios
PIN_FLAT = 0.8  # el de un pasador: solo para apoyarlo en la cama, gira igual
PEG_R_MM = 2.0  # espiga de los postes
KNOB_R_MM = 3.0
KNOB_MM = 12.0
BASE_WALL_MM = 3.0  # material de la base debajo y a los costados de las ranuras
SLOT_PLAY_MM = 0.15
BASE_MIN_DEPTH_MM = 45.0
EPS = 0.02

Prism = tuple[Any, float, float]  # (contorno shapely, z inicial, z final)


def _manifold():
    try:
        import manifold3d
    except ImportError as exc:  # pragma: no cover - depende del entorno
        raise RuntimeError("exportar necesita manifold3d: pip install 'mechchar[export]'") from exc
    return manifold3d


def _extrude(shape: Any, z0: float, z1: float) -> Any:
    m3d = _manifold()
    polys = [shape] if shape.geom_type == "Polygon" else list(shape.geoms)
    contours = []
    for poly in polys:
        poly = orient(poly, 1.0)  # el relleno «positivo»: afuera antihorario, huecos al revés
        for ring in (poly.exterior, *poly.interiors):
            contours.append([(float(x), float(y)) for x, y in ring.coords[:-1]])
    cs = m3d.CrossSection(contours)
    return m3d.Manifold.extrude(cs, z1 - z0).translate((0.0, 0.0, z0))


def solid(adds: Sequence[Prism], cuts: Sequence[Prism] = ()) -> Any:
    """Malla (``trimesh``) de la unión de ``adds`` menos ``cuts``."""
    m3d = _manifold()
    total = m3d.Manifold()
    for shape, z0, z1 in adds:
        if not shape.is_empty and z1 > z0:
            total += _extrude(shape, z0, z1)
    for shape, z0, z1 in cuts:
        if not shape.is_empty and z1 > z0:
            total -= _extrude(shape, z0, z1)
    raw = total.to_mesh()
    trimesh = _trimesh()
    return trimesh.Trimesh(
        vertices=np.asarray(raw.vert_properties)[:, :3], faces=np.asarray(raw.tri_verts)
    )


def d_profile(x: float, y: float, r: float, flat: float, grow: float = 0.0) -> Any:
    """Círculo de radio ``r`` + ``grow`` cortado por un plano a ``flat`` + ``grow`` del centro,
    del lado +x."""
    big = 2.0 * (r + grow)
    return disc(x, y, r + grow).intersection(box(x - big, y - big, x + flat + grow, y + big))


def _flat_of(rod: Rod) -> float:
    return rod.radius * (SHAFT_FLAT if rod.kind == "eje" else PIN_FLAT)


def rod_mesh(design: Design, rod: Rod) -> Any:
    x, y = rod.xy
    flat = _flat_of(rod)
    adds = [(d_profile(x, y, rod.radius, flat), rod.z0, rod.z1)]
    if rod.head is not None:
        head_r = design.sizes.head_r(rod.radius)
        adds.append((d_profile(x, y, head_r, flat), rod.head[0], rod.head[1]))
    return solid(adds)


def _hole(design: Design, rod: Rod, piece: str) -> Any:
    """El agujero de ``rod`` en la pieza ``piece``."""
    x, y = rod.xy
    if rod.kind == "eje":
        return d_profile(x, y, rod.radius, _flat_of(rod), TIGHT_MM)
    grow = TIGHT_MM if rod.glued == piece else design.sizes.clearance
    return disc(x, y, rod.radius + grow)


def piece_mesh(design: Design, name: str) -> tuple[Any, bool]:
    """Malla de la pieza móvil ``name`` en su posición de armado y si conviene imprimirla dada
    vuelta (sus avellanados miran hacia abajo y ninguno hacia arriba)."""
    piece = design.pieces[name]
    z0, z1 = design.piece_z(name)
    outline = Polygon(piece.shapes[0]).buffer(0)
    cuts: list[Prism] = []
    faces: set[str] = set()
    for rod in design.rods:
        if name not in rod.members:
            continue
        cuts.append((_hole(design, rod, name), z0 - EPS, z1 + EPS))
        if rod.head_member == name:
            bore = disc(*rod.xy, design.sizes.bore_r(rod.radius))
            faces.add(rod.head_face)
            if rod.head_face == "bottom":
                cuts.append((bore, z0 - EPS, z0 + BORE_MM))
            else:
                cuts.append((bore, z1 - BORE_MM, z1 + EPS))
    return solid([(outline, z0, z1)], cuts), faces == {"bottom"}


def wall_outline(design: Design) -> Any:
    return Polygon(design.outline)


def _wall_cuts(design: Design, rod: Rod, side: str) -> list[Prism]:
    """Agujeros que ``rod`` necesita en la pared trasera (``side`` = "back") o en la platina."""
    sizes, pz = design.sizes, design.plate_z
    relief_top = pz + PLATE_MM + sizes.thickness
    x, y = rod.xy
    out: list[Prism] = []
    turning = rod.kind == "eje"  # gira en la pared; un pivote va pegado
    grow = sizes.clearance if turning else TIGHT_MM
    if rod.kind == "guia":
        slot = swept(rod.path, rod.radius + sizes.clearance)
        if side == "back":
            out.append((slot, -EPS, WALL_MM + EPS))
        else:
            out.append((slot, pz - EPS, relief_top + EPS))
        if rod.head is not None and rod.head_member is None:
            bore = swept(rod.path, sizes.bore_r(rod.radius))
            if side == "back":
                out.append((bore, -EPS, rod.head[1] + 0.2))
            else:
                out.append((bore, rod.head[0] - 0.2, relief_top + EPS))
        return out
    hole = disc(x, y, rod.radius + grow)
    headed = rod.head is not None and rod.head_member is None  # la cabeza va en esta pared
    bore = disc(x, y, sizes.bore_r(rod.radius))
    if side == "back":
        if headed:
            out.append((hole, -EPS, WALL_MM + EPS))
            out.append((bore, -EPS, BORE_MM))
        elif rod.input:
            out.append((hole, -EPS, WALL_MM + EPS))
        else:
            out.append((hole, WALL_MM - BLIND_MM, WALL_MM + EPS))
    elif rod.group == "fig":  # pivote del personaje: agujero ciego desde el frente
        out.append((hole, pz + PLATE_MM - FRONT_BLIND_MM, relief_top + EPS))
    elif headed and rod.head is not None:
        out.append((hole, pz - EPS, relief_top + EPS))
        out.append((bore, rod.head[0] - 0.2, relief_top + EPS))
    else:
        out.append((hole, pz - EPS, pz + BLIND_MM))
    return out


def _post_holes(design: Design, z0: float, z1: float) -> list[Prism]:
    return [(disc(x, y, PEG_R_MM + TIGHT_MM), z0, z1) for x, y in design.posts]


def back_wall_mesh(design: Design) -> Any:
    cuts = [c for r in design.rods if "back" in r.walls for c in _wall_cuts(design, r, "back")]
    cuts += _post_holes(design, WALL_MM - BLIND_MM, WALL_MM + EPS)
    return solid([(wall_outline(design), 0.0, WALL_MM)], cuts)


def plate_mesh(design: Design) -> Any:
    pz = design.plate_z
    front = pz + PLATE_MM
    top = front + design.sizes.thickness
    adds: list[Prism] = [(wall_outline(design), pz, front)]
    relief = design.relief
    if not relief.is_empty:
        adds.append((relief.intersection(wall_outline(design)), front - EPS, top))
    cuts = [c for r in design.rods if "front" in r.walls for c in _wall_cuts(design, r, "front")]
    cuts += [(w, pz - EPS, top + EPS) for w in design.windows]
    cuts += _post_holes(design, pz - EPS, pz + BLIND_MM)
    # los pasadores del personaje entre piezas móviles y fijas ya están; acá van los agujeros de
    # las piezas fijas que atraviesa un eje o un pivote que no toca la pared
    for rod in design.rods:
        fixed = [n for n in rod.members if design.pieces[n].fixed]
        if fixed and "front" not in rod.walls:
            cuts.append((disc(*rod.xy, rod.radius + design.sizes.clearance), front, top + EPS))
    return solid(adds, cuts)


def post_mesh(design: Design, x: float, y: float) -> Any:
    """Poste con hombro: las espigas entran en las dos paredes y el hombro fija la separación."""
    pz = design.plate_z
    body = d_profile(x, y, POST_R_MM, PEG_R_MM * 0.7)
    peg = d_profile(x, y, PEG_R_MM, PEG_R_MM * 0.7)
    return solid(
        [
            (body, WALL_MM, pz),
            (peg, WALL_MM - BLIND_MM + 0.1, pz + BLIND_MM - 0.1),
        ]
    )


def spacer_mesh(x: float, y: float, z0: float, z1: float, r_in: float, r_out: float) -> Any:
    return solid([(disc(x, y, r_out), z0, z1)], [(disc(x, y, r_in), z0 - EPS, z1 + EPS)])


def crank_shaft(design: Design) -> Rod:
    return next(r for r in design.rods if r.input)


def crank_mesh(design: Design) -> Any:
    """La manivela de mano, pegada atrás al eje de entrada, con su pomo hacia atrás."""
    rod = crank_shaft(design)
    x, y = rod.xy
    z1 = -CRANK_GAP_MM
    z0 = z1 - CRANK_THICK_MM
    arm = MultiPoint([(x, y), (x, y - CRANK_MM)]).convex_hull.buffer(CRANK_WIDTH_MM / 2.0)
    return solid(
        [(arm, z0, z1), (disc(x, y - CRANK_MM, KNOB_R_MM), z0 - KNOB_MM, z0 + EPS)],
        [(_hole(design, rod, "manivela"), z0 - EPS, z1 + EPS)],
    )


def base_span(design: Design) -> tuple[float, float]:
    """``z`` de atrás y de adelante de la base."""
    front = design.plate_z + PLATE_MM + design.n_fig * design.sizes.thickness
    z0, z1 = -8.0, front + 6.0
    if z1 - z0 < BASE_MIN_DEPTH_MM:
        z1 = z0 + BASE_MIN_DEPTH_MM
    return z0, z1


def base_mesh(design: Design) -> Any:
    """La base, en coordenadas del autómata (``y`` hacia arriba), con las dos ranuras."""
    trimesh = _trimesh()
    pz, floor = design.plate_z, design.floor_y
    x0, y0, x1, _y1 = wall_outline(design).bounds
    za, zb = base_span(design)
    low = floor - SLOT_MM - BASE_WALL_MM
    m3d = _manifold()

    def cuboid(xa: float, xb: float, ya: float, yb: float, z_a: float, z_b: float) -> Any:
        return m3d.Manifold.cube((xb - xa, yb - ya, z_b - z_a)).translate((xa, ya, z_a))

    body = cuboid(x0 - BASE_WALL_MM, x1 + BASE_WALL_MM, low, floor, za, zb)
    for a, b in ((0.0, WALL_MM), (pz, pz + PLATE_MM)):
        body -= cuboid(
            x0 - SLOT_PLAY_MM, x1 + SLOT_PLAY_MM, y0, floor + 1.0,
            a - SLOT_PLAY_MM, b + SLOT_PLAY_MM,
        )  # fmt: skip
    raw = body.to_mesh()
    return trimesh.Trimesh(
        vertices=np.asarray(raw.vert_properties)[:, :3], faces=np.asarray(raw.tri_verts)
    )


def _turned(mesh: Any, angle: float) -> Any:
    """``mesh`` girada ``angle`` radianes alrededor del eje x."""
    trimesh = _trimesh()
    out = mesh.copy()
    out.apply_transform(trimesh.transformations.rotation_matrix(angle, (1.0, 0.0, 0.0)))
    return out


def _on_bed(mesh: Any) -> Any:
    out = mesh.copy()
    out.apply_translation((0.0, 0.0, -float(out.bounds[0][2])))
    return out


def build_automaton_export(design: Design) -> ExportSet:
    """Todas las mallas del autómata, con los mismos campos que ``stl.build_export``."""
    trimesh = _trimesh()
    pieces: dict[str, Any] = {}
    pins: dict[str, Any] = {}
    axles: dict[str, Any] = {}
    assembled: list[Any] = []
    names: dict[str, str] = {}  # nombre interno -> archivo

    def unique(base: str) -> str:
        used = pieces.keys() | pins.keys() | axles.keys()
        name, k = base, 2
        while name in used:
            name, k = f"{base}_{k}", k + 1
        return name

    def add_piece(key: str, base: str, mesh: Any, printed: Any) -> None:
        name = unique(base)
        names[key] = name
        pieces[name] = _on_bed(printed)
        assembled.append(mesh)

    wall = back_wall_mesh(design)
    add_piece("pared trasera", "pared_trasera", wall, wall)
    plate = plate_mesh(design)
    add_piece("platina", "platina", plate, plate)
    for name, piece in design.pieces.items():
        if piece.fixed:
            continue
        mesh, flip = piece_mesh(design, name)
        add_piece(name, safe_name(name), mesh, _turned(mesh, math.pi) if flip else mesh)
    crank = crank_mesh(design)
    add_piece("manivela", "manivela", crank, _turned(crank, math.pi))
    base = base_mesh(design)
    add_piece("base", "base", base, _turned(base, math.pi / 2.0))

    for rod in design.rods:
        name = unique(safe_name(rod.name))
        names[rod.name] = name
        mesh = rod_mesh(design, rod)
        (axles if rod.kind == "eje" else pins)[name] = mesh
        assembled.append(mesh)
    for i, (x, y) in enumerate(design.posts, start=1):
        name = f"poste_{i}"
        names[name] = name
        pins[name] = post_mesh(design, x, y)
        assembled.append(pins[name])
    spacer_names = []
    for i, sp in enumerate(design.spacers, start=1):
        mesh = spacer_mesh(sp.x, sp.y, sp.z0, sp.z1, sp.r_in, sp.r_out)
        name = f"separador_{i:02d}"
        spacer_names.append(name)
        add_piece(name, name, mesh, mesh)

    for group in (pieces, pins, axles):
        for name, mesh in group.items():
            if len(mesh.faces) == 0 or not mesh.is_watertight:
                raise ValueError(f"la malla de {name} no salió cerrada")

    full = trimesh.util.concatenate(assembled)
    low, high = full.bounds
    fixed = [n for n, p in design.pieces.items() if p.fixed]
    manifest = {
        "schema": 3,
        "assembly_type": "automata",
        "units": "mm",
        "scale_mm_per_unit": design.sizes.scale,
        "clearance_mm": design.sizes.clearance,
        "n_layers": design.n_mech + design.n_fig,
        "mechanism_layers": design.n_mech,
        "character_layers": design.n_fig,
        "total_height_mm": float(high[2] - low[2]),
        "size_mm": [float(v) for v in (high - low)],
        "files": names,
        "fused_into_plate": fixed,
        "spacers": [
            {"file": n, "rod": sp.rod, "height_mm": round(sp.z1 - sp.z0, 2)}
            for n, sp in zip(spacer_names, design.spacers, strict=True)
        ],
        "rods": [],
        "walls": ["pared_trasera", "platina"],
        "input_direction": "antihorario" if design.geometry.input_sense > 0 else "horario",
        "problems": list(design.problems),
    }
    return ExportSet(
        pieces=pieces, pins=pins, assembled=full, manifest=manifest,
        problems=tuple(design.problems), axles=axles,
    )  # fmt: skip

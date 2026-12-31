"""Comprobación de que el autómata diseñado reproduce la animación. Sin GTK.

Dos pruebas independientes de cómo se armó el diseño:

* **movilidad** (``mobility``): con lo que dice la guía de armado (qué va pegado y qué gira) se
  escribe el jacobiano de las uniones. El conjunto tiene que tener un solo grado de libertad,
  ninguno con la manivela trabada, y el movimiento de la animación tiene que cumplir todas las
  uniones en cada paso;
* **choques** (``collisions``): se mueven las mallas que se imprimen a lo largo del ciclo y
  ningún par de sólidos puede compartir volumen.

No reemplaza una impresión: no mira rozamiento, flexión ni la tolerancia de la impresora.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mechchar.export.automaton import Design, Rod

GROUND = "bancada"
OVERLAP_MM3 = 0.02


@dataclass(frozen=True)
class Mobility:
    dof: int  # libertades del conjunto
    locked_dof: int  # libertades que quedan con la manivela trabada
    residual: float  # peor incumplimiento de las uniones por el movimiento animado (mm/rad)
    input_sense: float  # sentido en que gira el eje de entrada en la animación
    rigid_error: float  # cuánto se deforma la pieza que más se aparta de un sólido rígido (mm)


def piece_motion(design: Design, name: str) -> tuple[np.ndarray, np.ndarray, float]:
    """Por cada paso, el ángulo girado y el desplazamiento del primer punto del centro de la
    pieza, respecto del paso 0, y el peor error de tratarla como un sólido rígido."""
    shapes = design.pieces[name].shapes
    base = shapes[0]
    c0 = base.mean(axis=0)
    angles, moves, worst = [], [], 0.0
    for shape in shapes:
        c = shape.mean(axis=0)
        a, b = base - c0, shape - c
        ang = math.atan2(
            float(np.sum(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])), float(np.sum(a * b))
        )
        rot = np.array([[math.cos(ang), -math.sin(ang)], [math.sin(ang), math.cos(ang)]])
        worst = max(worst, float(np.abs(a @ rot.T - b).max()))
        angles.append(ang)
        moves.append(c - c0)
    return np.unwrap(np.array(angles)), np.array(moves), worst


class _Bodies:
    """Unión-búsqueda: qué cosas quedan pegadas entre sí."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {GROUND: GROUND}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def glue(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if ra == GROUND:
            ra, rb = rb, ra
        self.parent[ra] = rb


def _rod_key(rod: Rod) -> str:
    return f"rod:{rod.name}"


def assembly_graph(design: Design) -> tuple[_Bodies, list[tuple[str, str, Rod]]]:
    """Los cuerpos rígidos que quedan al armar y sus articulaciones ``(a, b, cilindro)``."""
    bodies = _Bodies()
    joints: list[tuple[str, str, Rod]] = []
    for name, piece in design.pieces.items():
        bodies.find(name)
        if piece.fixed:
            bodies.glue(name, GROUND)
    for rod in design.rods:
        key = _rod_key(rod)
        bodies.find(key)
        for name in rod.members:
            if rod.kind == "eje" or name == rod.glued:
                bodies.glue(key, name)
            else:
                joints.append((key, name, rod))
        if rod.walls and rod.kind != "guia":
            if rod.kind == "eje":
                joints.append((key, GROUND, rod))
            else:
                bodies.glue(key, GROUND)  # el pivote se pega en la pared
    return bodies, joints


def mobility(design: Design) -> Mobility:
    bodies, joints = assembly_graph(design)
    moving = sorted({bodies.find(n) for n in design.pieces} - {bodies.find(GROUND)})
    moving += sorted(
        {bodies.find(_rod_key(r)) for r in design.rods} - {bodies.find(GROUND), *moving}
    )
    index = {name: 3 * i for i, name in enumerate(moving)}
    n = 3 * len(moving)
    ground = bodies.find(GROUND)
    motions = {name: piece_motion(design, name) for name in design.pieces}
    rigid = max(m[2] for m in motions.values())
    n_steps = design.geometry.n_steps
    dt = 2.0 * math.pi / n_steps

    def rate(name: str, k: int) -> tuple[float, float, float]:
        """(vx, vy, ω) de la pieza, con el punto de referencia en el origen."""
        ang, move, _ = motions[name]
        c0 = design.pieces[name].shapes[0].mean(axis=0)
        nxt, prv = (k + 1) % n_steps, (k - 1) % n_steps
        d_ang = math.remainder(float(ang[nxt] - ang[prv]), 2.0 * math.pi) / (2.0 * dt)
        d_move = (move[nxt] - move[prv]) / (2.0 * dt)
        c = c0 + move[k]
        return float(d_move[0] + d_ang * c[1]), float(d_move[1] - d_ang * c[0]), d_ang

    owner: dict[str, str] = {}  # de cada cuerpo, una pieza que dice cómo se mueve
    for name in design.pieces:
        owner.setdefault(bodies.find(name), name)

    def rows_at(k: int) -> np.ndarray:
        rows: list[np.ndarray] = []

        def point_rows(body: str, p, sign: float, pair: list[np.ndarray]) -> None:
            if body == ground:
                return
            i = index[body]
            pair[0][i] += sign
            pair[0][i + 2] -= sign * p[1]
            pair[1][i + 1] += sign
            pair[1][i + 2] += sign * p[0]

        for a, b, rod in joints:
            p = rod.path[k]
            pair = [np.zeros(n), np.zeros(n)]
            point_rows(bodies.find(a), p, 1.0, pair)
            point_rows(bodies.find(b), p, -1.0, pair)
            rows.extend(pair)
        for rod in design.rods:
            if rod.kind != "guia":
                continue
            tangent = rod.path[(k + 1) % n_steps] - rod.path[k - 1]
            if np.hypot(*tangent) < 1e-9:  # en los extremos la ranura sigue siendo la misma recta
                tangent = rod.path[np.argmax(np.hypot(*(rod.path - rod.path[k]).T))] - rod.path[k]
            normal = np.array([-tangent[1], tangent[0]]) / np.hypot(*tangent)
            pair = [np.zeros(n), np.zeros(n)]
            point_rows(bodies.find(_rod_key(rod)), rod.path[k], 1.0, pair)
            rows.append(normal[0] * pair[0] + normal[1] * pair[1])
        for a, b in design.geometry.meshes:
            row = np.zeros(n)
            for name in (a, b):
                body = bodies.find(name)
                if body != ground:
                    row[index[body] + 2] += design.pieces[name].teeth
            rows.append(row / max(design.pieces[a].teeth, design.pieces[b].teeth))
        return np.array(rows)

    drive = next(r for r in design.rods if r.input)
    driver = bodies.find(_rod_key(drive))
    dof, locked, residual, turns = 0, 0, 0.0, []
    # sin los extremos del ciclo: un engranaje loco no da vueltas enteras por ciclo, así que ahí la
    # derivada numérica del ángulo no vale
    for k in range(1, n_steps - 1, max(1, n_steps // 24)):
        jac = rows_at(k)
        lock = np.zeros(n)
        lock[index[driver] + 2] = 1.0
        # se escalan las columnas de giro para que el rango no dependa de las unidades
        scale = np.tile((1.0, 1.0, 1.0 / 20.0), len(moving))
        rank = np.linalg.matrix_rank(jac * scale, tol=1e-6)
        rank_locked = np.linalg.matrix_rank(np.vstack([jac, lock]) * scale, tol=1e-6)
        dof, locked = max(dof, n - int(rank)), max(locked, n - int(rank_locked))
        vel = np.zeros(n)
        for body, i in index.items():
            if body in owner:
                vel[i : i + 3] = rate(owner[body], k)
        for name in design.pieces:  # las piezas pegadas entre sí se mueven igual
            body = bodies.find(name)
            have = vel[index[body] : index[body] + 3] if body != ground else np.zeros(3)
            residual = max(residual, float(np.abs(np.asarray(rate(name, k)) - have).max()) / 20.0)
        residual = max(residual, float(np.abs(jac @ vel).max()) / 20.0)
        turns.append(vel[index[driver] + 2])
    sense = float(np.sign(np.mean(turns)))
    return Mobility(dof, locked, residual, sense, rigid)


def _transform(angle: float, pivot: Sequence[float], move: Sequence[float]) -> np.ndarray:
    """Matriz 3×4: girar ``angle`` alrededor de ``pivot`` y después correr ``move``."""
    c, s = math.cos(angle), math.sin(angle)
    px, py = float(pivot[0]), float(pivot[1])
    return np.array(
        [
            [c, -s, 0.0, px - c * px + s * py + float(move[0])],
            [s, c, 0.0, py - s * px - c * py + float(move[1])],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )


def collisions(design: Design, export: Any, *, every: int = 3) -> list[str]:
    """Pares de sólidos que comparten volumen en algún paso (se mira uno de cada ``every``)."""
    import manifold3d as m3d

    from mechchar.export import automaton_mesh as am

    def to_manifold(mesh: Any) -> Any:
        return m3d.Manifold(
            m3d.Mesh(
                vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
                tri_verts=np.asarray(mesh.faces, dtype=np.uint32),
            )
        )

    bodies, _ = assembly_graph(design)
    motions = {name: piece_motion(design, name) for name in design.pieces}
    ground = bodies.find(GROUND)
    owner: dict[str, str] = {}
    for name in design.pieces:
        owner.setdefault(bodies.find(name), name)

    def glued_motion(key: str, k: int) -> np.ndarray | None:
        body = bodies.find(key)
        if body == ground or body not in owner:
            return None
        name = owner[body]
        ang, move, _ = motions[name]
        return _transform(float(ang[k]), design.pieces[name].shapes[0].mean(axis=0), move[k])

    parts: list[tuple[str, Any, Any]] = []  # nombre, sólido en el paso 0, transformación(k)
    parts.append(("pared trasera", to_manifold(am.back_wall_mesh(design)), None))
    parts.append(("platina", to_manifold(am.plate_mesh(design)), None))
    parts.append(("base", to_manifold(am.base_mesh(design)), None))
    for name, piece in design.pieces.items():
        if not piece.fixed:
            mesh = am.piece_mesh(design, name)[0]
            parts.append((name, to_manifold(mesh), lambda k, n=name: glued_motion(n, k)))
    for rod in design.rods:
        solid = to_manifold(am.rod_mesh(design, rod))
        parts.append((rod.name, solid, lambda k, r=rod: glued_motion(_rod_key(r), k)))
    drive = next(r for r in design.rods if r.input)
    parts.append(
        (
            "manivela",
            to_manifold(am.crank_mesh(design)),
            lambda k: glued_motion(_rod_key(drive), k),
        )
    )
    for i, (x, y) in enumerate(design.posts, start=1):
        parts.append((f"poste {i}", to_manifold(am.post_mesh(design, x, y)), None))
    for i, sp in enumerate(design.spacers, start=1):
        solid = to_manifold(am.spacer_mesh(sp.x, sp.y, sp.z0, sp.z1, sp.r_in, sp.r_out))
        move = lambda k, p=sp.path: _transform(0.0, (0.0, 0.0), p[k] - p[0])  # noqa: E731
        parts.append((f"separador {i:02d}", solid, move))

    found: dict[tuple[str, str], tuple[float, int]] = {}
    still: set[tuple[int, int]] = set()  # pares de piezas quietas, ya mirados
    for k in range(0, design.geometry.n_steps, every):
        now = []
        for _name, solid, motion in parts:
            matrix = None if motion is None else motion(k)
            moved = solid if matrix is None else solid.transform(matrix)
            now.append((moved, moved.bounding_box(), matrix is not None))
        for i in range(len(parts)):
            for j in range(i + 1, len(parts)):
                (a, box_a, mov_a), (b, box_b, mov_b) = now[i], now[j]
                if not (mov_a or mov_b):
                    if (i, j) in still:
                        continue
                    still.add((i, j))
                if any(
                    box_a[d] >= box_b[d + 3] - 1e-3 or box_b[d] >= box_a[d + 3] - 1e-3
                    for d in range(3)
                ):
                    continue
                volume = float((a ^ b).volume())
                key = (parts[i][0], parts[j][0])
                if volume > OVERLAP_MM3 and volume > found.get(key, (0.0, 0))[0]:
                    found[key] = (volume, k)
    return [
        f"{a} y {b} se pisan ({volume:.2f} mm³ en el paso {k})"
        for (a, b), (volume, k) in sorted(found.items())
    ]


def verification_problems(design: Design) -> list[str]:
    """Lo que las dos comprobaciones encuentran mal, en texto. Lista vacía: el conjunto tiene un
    grado de libertad, ninguno con la manivela trabada, se mueve como la animación y no hay
    sólidos que se pisen en los pasos mirados."""
    out: list[str] = []
    mob = mobility(design)
    if mob.locked_dof:
        out.append(
            f"con la manivela trabada quedan {mob.locked_dof} grados de libertad: "
            "hay piezas sueltas"
        )
    if mob.dof != 1:
        out.append(f"el conjunto tiene {mob.dof} grados de libertad en vez de 1")
    if mob.rigid_error > 0.05 or mob.residual > 0.05:
        out.append("el movimiento animado no respeta las uniones del armado")
    if mob.input_sense != design.geometry.input_sense:
        out.append("el sentido de giro de la manivela no coincide con la animación")
    return out + collisions(design, None)

"""Varios mecanismos sobre un mismo personaje, con un único motor y un desfase por mecanismo (M4).

Todos los mecanismos comparten la fase global ``t`` del Input Driver (el único motor). El control
de desfase del video («Phase Shift Control Box», un slider por sub-ensamblaje) se materializa
como un corrimiento del offset del ``Drive`` de cada mecanismo: con desfase δ (en fracciones de
ciclo) el mecanismo hace en ``t`` lo que habría hecho en ``t + δ``. Sin GTK.

Cambiar un desfase en vivo mueve la pose de ese mecanismo, así que ``MultiRig.set_phase`` lo hace
por continuación (pasos chicos desde la pose actual) para no saltar a otra rama de ensamblado.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from mechchar.core.assembly import TWO_PI, Analysis, Assembly, Drive, Pin, world_point
from mechchar.core.character import Character, PointRef

REST_TOL = 1e-6  # residuo máximo en reposo para no tener que resolver la pose de t = 0
MAX_PHASE_STEP = 0.02  # fracción de ciclo por paso de continuación


@dataclass
class SubSpec:
    """Un mecanismo para unir al personaje: el armado (``Built``), el mecanismo para dibujarlo,
    el punto de actuación del personaje y el marcador cuya curva se controla."""

    name: str
    built: Any  # optim.fitcore.Built (asm, state0, coupler, tracer)
    mechanism: Any  # FourBar | GearedFiveBar
    attach: PointRef
    marker: PointRef
    # Pose inicial de las piezas del personaje que mueve este mecanismo: nombre de pieza en el
    # personaje conjunto -> (x, y, ángulo). Fija la rama del personaje en t = 0 (ver
    # ``CharacterFamily.pose_for``); sin ella queda el reposo y el solver elige la rama.
    pose: dict[str, tuple[float, float, float]] | None = None


@dataclass
class SubAssembly:
    name: str
    mechanism: Any
    attach: PointRef
    marker: PointRef
    first: int  # índice de su primer componente en el ensamblaje conjunto
    n_comp: int
    drive: Drive  # el Input Driver de este mecanismo (copia dentro del ensamblaje conjunto)
    offset0: float  # offset original del Drive, sin desfase
    marker_part: int
    marker_local: tuple[float, float]
    phase: float = 0.0  # desfase actual, en fracciones de ciclo

    def apply_phase(self, phase: float) -> None:
        self.phase = phase
        self.drive.offset = self.offset0 + self.drive.ratio * TWO_PI * phase


class MultiRig:
    """Personaje + N mecanismos accionados por el mismo motor, cada uno con su desfase."""

    def __init__(self, character: Character, specs: Sequence[SubSpec]) -> None:
        if not specs:
            raise ValueError("hace falta al menos un mecanismo")
        names = [sp.name for sp in specs]
        if len(set(names)) != len(names):
            raise ValueError("hay mecanismos con el mismo nombre")
        self.character = character
        self.n_char = len(character.parts)
        asm, s_char = character.build()
        s_char = s_char.copy()
        for sp in specs:
            for part, xya in (sp.pose or {}).items():
                if part not in {p.name for p in character.parts}:
                    raise ValueError(f"{sp.name}: la pose nombra una pieza que no existe: {part}")
                i = 3 * character.index(part)
                s_char[i : i + 3] = xya
        states = [s_char]
        self.subs: list[SubAssembly] = []
        for sp in specs:
            n_before = len(asm.constraints)
            first = asm.append(sp.built.asm)
            drives = [c for c in asm.constraints[n_before:] if isinstance(c, Drive)]
            if len(drives) != 1:
                raise ValueError(f"{sp.name}: el mecanismo debe tener exactamente un Input Driver")
            asm.add(
                Pin(
                    sp.built.coupler + first, sp.built.tracer,
                    character.index(sp.attach.part),
                    character.local_point(sp.attach.part, sp.attach.point),
                )
            )
            states.append(np.asarray(sp.built.state0, dtype=float))
            self.subs.append(
                SubAssembly(
                    sp.name, sp.mechanism, sp.attach, sp.marker, first,
                    len(sp.built.asm.components), drives[0], drives[0].offset,
                    character.index(sp.marker.part),
                    character.local_point(sp.marker.part, sp.marker.point),
                )
            )
        self.asm: Assembly = asm
        self.state0 = np.concatenate(states)
        if float(np.max(np.abs(asm.residual(self.state0, 0.0)))) > REST_TOL:
            # Un mecanismo refinado no suele dejar su marcador exactamente sobre el punto de
            # actuación con el personaje en reposo: la pose de t = 0 se resuelve (como hace la
            # simulación de una sola pierna). Si no hay solución, la unión es infactible.
            res = asm.solve(self.state0, 0.0)
            if not res.ok:
                raise ValueError(
                    f"los pasadores no son factibles en t = 0 (residuo {res.residual_norm:.2e}): "
                    "el mecanismo no alcanza su punto de actuación"
                )
            self.state0 = res.state

    # --- consulta ---------------------------------------------------------------------------
    @property
    def phases(self) -> list[float]:
        return [sub.phase for sub in self.subs]

    def analyze(self, state: np.ndarray | None = None, t: float = 0.0) -> Analysis:
        """Grados de libertad del conjunto: 0 y sin redundancia si cada pierna tiene su motor."""
        return self.asm.analyze(self.state0 if state is None else state, t)

    def mech_state(self, state: np.ndarray, k: int) -> np.ndarray:
        sub = self.subs[k]
        lo = 3 * sub.first
        return state[lo : lo + 3 * sub.n_comp]

    def marker_world(self, state: np.ndarray, k: int) -> np.ndarray:
        sub = self.subs[k]
        return world_point(state, sub.marker_part, sub.marker_local)

    def part_polygons(self, state: np.ndarray) -> list[np.ndarray]:
        return [self.character.part_polygon(state, i) for i in range(self.n_char)]

    def outline_points(self, state: np.ndarray) -> np.ndarray:
        """Todos los puntos del conjunto (personaje y mecanismos) para encuadrar la vista."""
        pts = list(self.part_polygons(state))
        for k, sub in enumerate(self.subs):
            pts.append(np.asarray(sub.mechanism.outline_points(self.mech_state(state, k))))
        return np.vstack(pts)

    # --- desfase ----------------------------------------------------------------------------
    def start_state(self) -> np.ndarray:
        """Pose en t = 0 con los desfases **actuales**.

        ``state0`` es la pose sin desfases: tras ``set_phase`` ya no cumple las restricciones y
        recorrer el ciclo desde ahí puede no converger o caer en otra rama. Se llega por
        continuación desde ``state0`` sobre una copia, sin tocar este rig (la ventana lo anima
        mientras otro hilo exporta). Lanza ``ValueError`` si no se puede."""
        phases = self.phases
        if not any(phases):
            return self.state0
        probe = copy.deepcopy(self)
        for sub in probe.subs:
            sub.apply_phase(0.0)
        state = probe.state0
        for k, phase in enumerate(phases):
            state, ok = probe.set_phase(k, phase, state, 0.0)
            if not ok:
                raise ValueError(f"no se puede armar la pose inicial con los desfases {phases}")
        return state

    def set_phase(
        self, k: int, phase: float, state: np.ndarray, t: float = 0.0
    ) -> tuple[np.ndarray, bool]:
        """Cambia el desfase del mecanismo ``k`` y devuelve la nueva pose en la fase global ``t``.

        Avanza por continuación en pasos de a lo sumo ``MAX_PHASE_STEP`` ciclos. Si algún paso no
        converge, deja el desfase y la pose como estaban y devuelve ``(state, False)``."""
        sub = self.subs[k]
        start = sub.phase
        n = max(1, math.ceil(abs(phase - start) / MAX_PHASE_STEP))
        s = np.asarray(state, dtype=float)
        for i in range(1, n + 1):
            sub.apply_phase(start + (phase - start) * i / n)
            res = self.asm.solve(s, t)
            if not res.ok:
                sub.apply_phase(start)
                return np.asarray(state, dtype=float), False
            s = res.state
        return s, True


def single_rig(
    character: Character,
    base: Any,
    params: Any,
    variant: Any,
    attach: PointRef,
    marker: PointRef,
    name: str = "leg",
    pose: dict[str, tuple[float, float, float]] | None = None,
) -> MultiRig | None:
    """Un ``MultiRig`` de un solo mecanismo: el ajustado (``base``: la familia base, con
    ``build`` y ``to_mechanism``) unido a ``character`` por ``attach`` y con el marcador
    ``marker``. Sirve para tratar la pierna de prueba o el Pushing Man como cualquier otro rig
    (exportar, repartir en capas). ``None`` si el mecanismo no se puede armar."""
    built = base.build(params, variant)
    mech = base.to_mechanism(params, variant)
    if built is None or mech is None:
        return None
    return MultiRig(character, [SubSpec(name, built, mech, attach, marker, pose)])

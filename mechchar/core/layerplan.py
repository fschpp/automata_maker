"""Capas de un rig de punta a punta (M6, bundle 3). Sin GTK.

``solve_rig_layers`` arma el problema (``layerbuild.build_layer_problem``), le pide a
``layers.assign_layers`` las capas y devuelve, por pieza, su capa, su espesor y su ``z`` de
fabricación (cara inferior y superior). Es lo que necesitan una vista de capas, una vista 3D de
solo lectura y, más adelante, la exportación (M7).

**``Part.z`` como orden.** Con ``use_part_z=True`` (por defecto) los planos ``z`` del personaje
piden un orden entre capas (``layerbuild.z_order``): una pierna en ``z`` = 0 queda por debajo o
en la misma capa que una en ``z`` = 1. Si con ese orden no hay solución (o no alcanza el
máximo de capas) se resuelve de nuevo sin él y el resultado lo dice en ``notes`` y en
``used_part_z``: nunca se inventa una capa ni se devuelve un plan roto.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from mechchar.core.gearlink import RigAxes
from mechchar.core.gearnet import GearTrain
from mechchar.core.layerbuild import LayerProblem, build_layer_problem, z_order
from mechchar.core.layers import LayerPlan, assign_layers, layer_offsets, pin_conflicts
from mechchar.core.rig import MultiRig


@dataclass(frozen=True)
class PlacedBody:
    """Una pieza con su capa y su altura de fabricación (``z0`` abajo, ``z1`` arriba)."""

    name: str
    layer: int
    z0: float
    z1: float


@dataclass(frozen=True)
class RigLayers:
    problem: LayerProblem
    plan: LayerPlan
    thickness: tuple[float, ...]  # espesor de cada capa
    layer_z: tuple[float, ...]  # z de la cara inferior de cada capa
    bodies: tuple[PlacedBody, ...]  # en el orden de ``problem.bodies``
    used_part_z: bool  # el orden de ``Part.z`` se respetó
    notes: tuple[str, ...] = field(default=())
    # no hubo solución con los extremos libres (eje de entrada y, con ``support_walls``, los de
    # los demás ejes) y se resolvió sin esa condición: ``ok`` no dice que los ejes lleguen a una
    # pared
    open_ends_dropped: bool = False

    @property
    def ok(self) -> bool:
        return self.plan.ok

    @property
    def total_height(self) -> float:
        return self.layer_z[-1] + self.thickness[-1] if self.layer_z else 0.0

    def by_layer(self) -> list[list[str]]:
        """Nombres de las piezas de cada capa, de abajo hacia arriba."""
        out: list[list[str]] = [[] for _ in range(self.plan.n_layers)]
        for b in self.bodies:
            out[b.layer].append(b.name)
        return out


def solve_rig_layers(
    rig: MultiRig,
    train: GearTrain | None = None,
    axes: RigAxes | None = None,
    *,
    use_part_z: bool = True,
    free_input_axle: bool = True,
    n_steps: int = 24,
    max_layers: int = 12,
    clearance: float = 0.0,
    time_limit: float = 10.0,
    **build_kwargs: Any,
) -> RigLayers:
    """Capas sin colisión del rig (con la red de engranajes si se da).

    ``free_input_axle`` (por defecto sí) le pide al solver que el eje de entrada tenga un lado
    libre de piezas que lo pisen (arriba o abajo), para acoplar la manivela o el motor.
    ``build_kwargs`` son los de ``build_layer_problem`` (anchos, espesores, radios y
    ``gear_profile``). Lanza ``ValueError`` si el ciclo no se puede recorrer o los parámetros no
    valen; un problema de asignación se informa en ``plan.problems`` (``ok`` falso) y no lanza."""
    problem = build_layer_problem(rig, train, axes, n_steps=n_steps, **build_kwargs)
    order = z_order(rig) if use_part_z else ()
    notes: list[str] = []

    def solve(with_order: bool, open_ends: bool) -> LayerPlan:
        return assign_layers(
            problem.bodies, problem.pins, max_layers=max_layers, clearance=clearance,
            time_limit=time_limit, meshes=problem.meshes, order=order if with_order else (),
            open_ends=open_ends,
        )  # fmt: skip

    # Lo que se suelta primero es el orden de ``Part.z`` (una preferencia); el lado libre del eje
    # de entrada es de fabricación y se suelta al final.
    plan = solve(bool(order), free_input_axle)
    used = bool(order)
    dropped = False
    if order and not plan.ok:
        plan = solve(False, free_input_axle)
        used = False
        notes.append(
            "con el orden de los planos z del personaje no hay capas posibles: "
            "se resolvió sin ese orden"
        )
    if free_input_axle and not plan.ok and any(p.open_end for p in problem.pins):
        plan = solve(used, False)
        if not plan.ok and used:
            plan = solve(False, False)
            used = False
        if plan.ok:
            dropped = True
            ends = [k for k, p in enumerate(problem.pins) if p.open_end]
            blockers = sorted(
                {
                    problem.bodies[i].name
                    for k, i in pin_conflicts(problem.bodies, problem.pins, clearance)
                    if k in ends
                }
            )
            notes.append(
                "no hay capas posibles con el eje de entrada libre por un lado (lo pisan "
                f"{', '.join(blockers) or 'otras piezas'}): se resolvió sin esa condición y el "
                "eje puede quedar cubierto"
            )
    if not plan.ok:
        return RigLayers(problem, plan, (), (), (), used, tuple(notes))
    thickness, z = layer_offsets(plan, problem.bodies)
    placed = tuple(
        PlacedBody(
            b.name,
            plan.layers[b.name],
            z[plan.layers[b.name]],
            z[plan.layers[b.name]] + thickness[plan.layers[b.name]],
        )
        for b in problem.bodies
    )
    return RigLayers(problem, plan, tuple(thickness), tuple(z), placed, used, tuple(notes), dropped)

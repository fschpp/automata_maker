"""De un ``MultiRig`` a una carpeta lista para imprimir, en un solo paso y sin GTK.

``export_rig`` encadena lo que hasta ahora había que armar a mano (``plan_input_train`` →
``solve_rig_layers`` → ``build_export`` → ``write_export`` → ``build_plates``) con los anchos de
fabricación de ``fabrication_kwargs``. Lo usa el botón «Exportar» de la ventana y sirve igual desde
un script o una prueba.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

INPUT_SIDES = ("right", "left", None)


@dataclass(frozen=True)
class ExportOptions:
    """Qué y cómo exportar. Todo en milímetros salvo ``scale_mm`` (mm por unidad del mundo)."""

    scale_mm: float = 30.0
    pin_diameter_mm: float = 3.0
    thickness_mm: float = 3.0
    clearance_mm: float = 0.3
    min_wall_mm: float = 1.2
    layer_height_mm: float = 0.2
    input_side: str | None = "right"  # dónde va el eje de entrada: "right", "left" o None
    input_end: str = "hex"  # extremo del eje de entrada: "hex" (mandril) o "round"
    shaft_key: str = "d"  # engranajes fijos al eje ("d") o sueltos ("round")
    rod_diameter_mm: float = 0.0  # 0 = eslabones impresos; > 0 = varillas de ese diámetro
    walls: str | None = "auto"  # paredes de soporte: "auto", "bottom", "top", "both" o None
    single_piece: bool = False  # además, todo armado en una pieza (impresión en el lugar)
    gear_profile: str = "involute"
    n_steps: int = 24
    # pedirle al solver un extremo libre en todos los ejes (para las paredes): si no hay solución
    # cae a una sin esa condición y también sin el orden z del personaje, por eso va apagado
    free_axles: bool = False

    def __post_init__(self) -> None:
        for name in ("scale_mm", "pin_diameter_mm", "thickness_mm", "min_wall_mm"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v > 0.0):
                raise ValueError(f"{name} debe ser positivo")
        for name in ("clearance_mm", "layer_height_mm", "rod_diameter_mm"):
            v = getattr(self, name)
            if not (math.isfinite(v) and v >= 0.0):
                raise ValueError(f"{name} no puede ser negativo")
        if self.input_side not in INPUT_SIDES:
            raise ValueError("input_side debe ser 'right', 'left' o None")
        if self.walls not in (None, "auto", "bottom", "top", "both"):
            raise ValueError("walls debe ser None, 'auto', 'bottom', 'top' o 'both'")
        if self.n_steps < 4:
            raise ValueError("n_steps tiene que ser al menos 4")

    def wall_sides(self) -> str | tuple[str, ...] | None:
        if self.walls == "both":
            return ("bottom", "top")
        if self.walls in ("bottom", "top"):
            return (self.walls,)
        return self.walls


@dataclass(frozen=True)
class ExportReport:
    """Resultado de ``export_rig``. ``error`` no es ``None`` si no se pudo armar nada."""

    out_dir: str
    error: str | None = None
    n_files: int = 0
    n_plates: int = 0
    n_layers: int = 0
    total_height_mm: float = 0.0
    n_rods: int = 0
    n_walls: int = 0
    warnings: tuple[str, ...] = ()
    manifest: dict[str, Any] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        """Se escribió todo y no hay nada que revisar."""
        return self.error is None and not self.warnings

    def summary(self) -> str:
        """Texto para mostrar al usuario."""
        if self.error is not None:
            return f"No se pudo exportar: {self.error}"
        lines = [
            f"Exportado en {self.out_dir}: {self.n_files} archivos, {self.n_plates} placa(s) para "
            f"la cama, {self.n_layers} capas y {self.total_height_mm:.1f} mm de alto."
        ]
        if self.n_walls:
            lines.append(f"{self.n_walls} pared(es) de soporte.")
        if self.n_rods:
            lines.append(f"{self.n_rods} eslabón(es) como varilla externa (ver manifiesto.json).")
        if self.warnings:
            lines.append("Para revisar:")
            lines.extend(f"  · {w}" for w in self.warnings)
        else:
            lines.append("Sin avisos.")
        return "\n".join(lines)


def export_rig(rig: Any, out_dir: str | Path, options: ExportOptions | None = None) -> ExportReport:
    """Exporta ``rig`` a ``out_dir`` (piezas, pasadores, ejes, paredes, placas y manifiesto).

    Nunca lanza por un problema del diseño o de las opciones: lo devuelve en ``error`` (no hay
    capas posibles, los pasadores no caben…). Los avisos que no impiden escribir (una pared que
    no alcanza un eje, un agujero con poca pared, una pieza que no entra en la cama) van en
    ``warnings`` y los archivos se escriben igual."""
    out = str(out_dir)
    opts = options if options is not None else ExportOptions()
    try:
        from mechchar.core.layerbuild import plan_input_train
        from mechchar.core.layerplan import solve_rig_layers
        from mechchar.export.plate import build_plates, write_plates
        from mechchar.export.stl import build_export, fabrication_kwargs, write_export
    except ImportError as exc:
        return ExportReport(
            out, error=f'faltan dependencias ({exc}); instalá "mechchar[layers,export]"'
        )
    try:
        train, axes = plan_input_train(rig, opts.input_side)
        res = solve_rig_layers(
            rig,
            train,
            axes,
            n_steps=opts.n_steps,
            gear_profile=opts.gear_profile,
            support_walls=opts.free_axles and opts.walls is not None,
            **fabrication_kwargs(
                opts.scale_mm,
                pin_diameter_mm=opts.pin_diameter_mm,
                thickness_mm=opts.thickness_mm,
                clearance_mm=opts.clearance_mm,
                min_wall_mm=opts.min_wall_mm,
                rod_diameter_mm=opts.rod_diameter_mm,
            ),
        )
        if not res.ok:
            return ExportReport(out, error="no hay capas posibles: " + "; ".join(res.plan.problems))
        exp = build_export(
            res,
            scale=opts.scale_mm,
            clearance_mm=opts.clearance_mm,
            min_wall_mm=opts.min_wall_mm,
            input_end=opts.input_end,
            layer_height_mm=opts.layer_height_mm,
            single_piece=opts.single_piece,
            rig=rig,
            rod_diameter_mm=opts.rod_diameter_mm,
            shaft_key=opts.shaft_key,
            walls=opts.wall_sides(),
        )
        paths = write_export(exp, out)
        plates = build_plates(exp)
        write_plates(plates, out)
    except (ValueError, OSError) as exc:
        return ExportReport(out, error=str(exc))
    warnings = (*res.notes, *exp.problems, *plates.problems)
    return ExportReport(
        out_dir=out,
        n_files=len(paths),
        n_plates=len(plates.plates),
        n_layers=exp.manifest["n_layers"],
        total_height_mm=exp.manifest["total_height_mm"],
        n_rods=len(exp.manifest["rods"]),
        n_walls=len(exp.manifest["walls"]),
        warnings=tuple(warnings),
        manifest=exp.manifest,
    )

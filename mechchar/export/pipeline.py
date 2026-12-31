"""De un ``MultiRig`` a una carpeta lista para imprimir, en un solo paso y sin GTK.

``export_rig`` encadena lo que hasta ahora había que armar a mano (``plan_input_train`` →
``solve_rig_layers`` → ``build_export`` → ``write_export`` → ``build_plates``) con los anchos de
fabricación de ``fabrication_kwargs``. Lo usa el botón «Exportar» de la ventana y sirve igual desde
un script o una prueba.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import numpy as np

INPUT_SIDES = ("right", "left", None)
ASSEMBLIES = ("automata", "capas")
GUIDE_NAME = "guia_de_armado.html"
LAYERS_HINT = (
    "Para sacar las piezas igual, sin soporte ni garantía de que se muevan, elegí «capas sueltas»"
)
TIMED_NOTE = (
    "los engranajes no circulares todavía no se arman como autómata: se exportaron las capas "
    "sueltas, que no se arman solas"
)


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
    # engranajes no circulares (§4.3): el mecanismo cuya manivela se mueve con la función de
    # tiempo de un par que la une directo al eje de entrada, el perfil de velocidad (muestras
    # del arco; ``None`` = que el marcador vaya parejo) y qué parte de la corrección se aplica
    # (1 = toda; el par admite un cociente de velocidades de hasta 2,5)
    timed_mechanism: int | None = None
    timed_speed: tuple[float, ...] | None = None
    timed_strength: float = 1.0
    # qué se exporta: "automata" (pared trasera, platina, personaje a la vista, ejes con tope y
    # guía de armado) o "capas" (las piezas apiladas del exportador anterior, a las que se aplican
    # las opciones de paredes, varillas, eje «D» y pieza única)
    assembly: str = "automata"
    auto_scale: bool = True  # autómata: agrandar ``scale_mm`` si no caben ejes y pasadores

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
        if self.assembly not in ASSEMBLIES:
            raise ValueError("assembly debe ser 'automata' o 'capas'")
        if self.n_steps < 4:
            raise ValueError("n_steps tiene que ser al menos 4")
        if self.timed_mechanism is not None:
            if self.timed_mechanism < 0:
                raise ValueError("timed_mechanism no puede ser negativo")
            if self.input_side is None:
                raise ValueError(
                    "el par no circular necesita un eje de entrada propio (input_side)"
                )
        if not (math.isfinite(self.timed_strength) and 0.0 < self.timed_strength <= 1.0):
            raise ValueError("timed_strength tiene que estar entre 0 y 1")

    def to_dict(self) -> dict[str, Any]:
        """Las opciones como un diccionario que se guarda en JSON (con el proyecto)."""
        d = asdict(self)
        if d["timed_speed"] is not None:
            d["timed_speed"] = list(d["timed_speed"])
        return d

    @classmethod
    def from_dict(cls, raw: Any) -> ExportOptions:
        """Lo inverso de ``to_dict``. Ignora las claves que no conoce (un proyecto de una versión
        más nueva) y lanza ``ValueError`` si algún valor no vale."""
        if not isinstance(raw, dict):
            raise ValueError("las opciones de exportación tienen que ser un diccionario")
        known = {f.name for f in fields(cls)}
        kw = {k: v for k, v in raw.items() if k in known}
        if kw.get("timed_speed") is not None:
            kw["timed_speed"] = tuple(float(v) for v in kw["timed_speed"])
        try:
            return cls(**kw)
        except TypeError as exc:
            raise ValueError(f"opciones de exportación mal formadas ({exc})") from exc

    @property
    def builds_automaton(self) -> bool:
        """Si esto sale como autómata armable (los engranajes no circulares todavía no)."""
        return self.assembly == "automata" and self.timed_mechanism is None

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
    notes: tuple[str, ...] = ()  # cosas que conviene saber y no son problemas
    guide: str | None = None  # la guía de armado, si se escribió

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
        if self.guide:
            lines.append(f"Guía de armado: {Path(self.guide).name} (abrila en el navegador).")
        lines.extend(self.notes)
        if self.warnings:
            lines.append("Para revisar:")
            lines.extend(f"  · {w}" for w in self.warnings)
        else:
            lines.append("Sin avisos.")
        return "\n".join(lines)


def design_from_options(rig: Any, options: ExportOptions, *, verify: bool = True) -> Any:
    """El autómata armable de ``rig`` con ``options`` (un ``automaton.Design``). Lanza
    ``ValueError`` si no se puede armar e ``ImportError`` si faltan dependencias."""
    from mechchar.export.automaton import Sizes, design_automaton

    sizes = Sizes(
        scale=options.scale_mm,
        thickness=options.thickness_mm,
        pin_r=options.pin_diameter_mm / 2.0,
        shaft_r=options.pin_diameter_mm / 2.0 + 0.5,
        clearance=options.clearance_mm,
        min_wall=options.min_wall_mm,
    )
    return design_automaton(
        rig,
        sizes,
        n_steps=max(options.n_steps, 72),
        auto_scale=options.auto_scale,
        verify=verify,
        input_side=options.input_side or "right",
    )


def solve_export_layers(rig: Any, options: ExportOptions | None = None) -> Any:
    """Las capas del rig tal como las arma el export con ``options`` (el tren de engranajes con el
    tiempo no circular, las paredes y las medidas de fabricación): un ``RigLayers`` (``ok`` dice si
    hay solución). Lo usan el export y la vista 3D de capas. Lanza ``ValueError`` si las opciones
    o el rig no valen e ``ImportError`` si faltan las dependencias de capas."""
    from mechchar.core.layerbuild import plan_input_train
    from mechchar.core.layerplan import solve_rig_layers
    from mechchar.export.stl import fabrication_kwargs

    opts = options if options is not None else ExportOptions()
    if opts.builds_automaton:
        from mechchar.export.automaton import automaton_layers

        return automaton_layers(design_from_options(rig, opts))
    timing = None
    if opts.timed_mechanism is not None:
        from mechchar.core.noncircular import timing_for_mechanism

        k = opts.timed_mechanism
        speed = None if opts.timed_speed is None else np.asarray(opts.timed_speed, float)
        ratio = timing_for_mechanism(rig, k, speed)
        timing = {k: 1.0 + opts.timed_strength * (ratio - 1.0)}
    train, axes = plan_input_train(rig, opts.input_side, timed=opts.timed_mechanism)
    return solve_rig_layers(
        rig,
        train,
        axes,
        n_steps=opts.n_steps,
        gear_profile=opts.gear_profile,
        support_walls=opts.free_axles and opts.walls is not None,
        timing=timing,
        **fabrication_kwargs(
            opts.scale_mm,
            pin_diameter_mm=opts.pin_diameter_mm,
            thickness_mm=opts.thickness_mm,
            clearance_mm=opts.clearance_mm,
            min_wall_mm=opts.min_wall_mm,
            rod_diameter_mm=opts.rod_diameter_mm,
        ),
    )


def export_rig(rig: Any, out_dir: str | Path, options: ExportOptions | None = None) -> ExportReport:
    """Exporta ``rig`` a ``out_dir`` (piezas, pasadores, ejes, paredes, placas y manifiesto).

    Nunca lanza por un problema del diseño o de las opciones: lo devuelve en ``error`` (no hay
    capas posibles, los pasadores no caben…). Los avisos que no impiden escribir (una pared que
    no alcanza un eje, un agujero con poca pared, una pieza que no entra en la cama) van en
    ``warnings`` y los archivos se escriben igual."""
    out = str(out_dir)
    opts = options if options is not None else ExportOptions()
    try:
        import mechchar.core.layerplan  # noqa: F401  (si falta ortools se dice acá, con las demás)
        from mechchar.export.plate import build_plates, write_plates
        from mechchar.export.stl import build_export, write_export
    except ImportError as exc:
        return ExportReport(
            out, error=f'faltan dependencias ({exc}); instalá "mechchar[layers,export]"'
        )
    if opts.builds_automaton:
        return _export_automaton(rig, out, opts)
    try:
        res = solve_export_layers(rig, opts)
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
    if opts.assembly == "automata":
        warnings = (TIMED_NOTE, *warnings)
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


def _export_automaton(rig: Any, out: str, opts: ExportOptions) -> ExportReport:
    try:
        from mechchar.export.automaton_guide import build_guide
        from mechchar.export.automaton_mesh import build_automaton_export
        from mechchar.export.plate import build_plates, write_plates
        from mechchar.export.stl import write_export

        design = design_from_options(rig, opts)
        exp = build_automaton_export(design)
        paths = write_export(exp, out)
        plates = build_plates(exp)
        write_plates(plates, out)
        guide = Path(out) / GUIDE_NAME
        guide.write_text(build_guide(design, exp.manifest), encoding="utf-8")
    except ImportError as exc:
        return ExportReport(
            out, error=f'faltan dependencias ({exc}); instalá "mechchar[layers,export]"'
        )
    except OSError as exc:
        return ExportReport(out, error=str(exc))
    except ValueError as exc:
        return ExportReport(out, error=f"{exc}. {LAYERS_HINT}")
    notes = []
    if design.sizes.scale > opts.scale_mm + 1e-9:
        notes.append(
            f"La escala subió de {opts.scale_mm:g} a {design.sizes.scale:g} mm por unidad para "
            "que quepan ejes y pasadores."
        )
    if opts.rod_diameter_mm > 0.0:
        notes.append("Las varillas externas solo existen exportando «capas sueltas».")
    size = exp.manifest["size_mm"]
    notes.append(f"Tamaño armado: {size[0]:.0f} × {size[1]:.0f} × {size[2]:.0f} mm.")
    return ExportReport(
        out_dir=out,
        n_files=len(paths) + 1,
        n_plates=len(plates.plates),
        n_layers=exp.manifest["n_layers"],
        total_height_mm=exp.manifest["total_height_mm"],
        n_walls=len(exp.manifest["walls"]),
        warnings=(*exp.problems, *plates.problems),
        manifest=exp.manifest,
        notes=tuple(notes),
        guide=str(guide),
    )

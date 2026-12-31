"""Ajustar un personaje y exportarlo sin la ventana (``python -m mechchar --exportar``).

Hace lo mismo que la app con la curva que trae cada personaje al abrirlo: ajusta las familias,
elige un mecanismo que se pueda armar (``export/buildable.py``) y lo exporta. No necesita GTK.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from mechchar.core.character import LEG_SPEC, PUSHING_MAN_SPEC, CharacterSpec
from mechchar.core.charfile import custom_spec, load_character_file
from mechchar.core.rig import MultiRig, single_rig
from mechchar.core.spline import closed_catmull_rom
from mechchar.export.buildable import (
    EXTRA_STARTS,
    CandidateGroup,
    Choice,
    choose_buildable,
    search_buildable,
)
from mechchar.export.pipeline import ExportOptions, ExportReport, export_rig
from mechchar.optim.character_fit import CharacterFamily
from mechchar.optim.families import ALL_FAMILIES, fit_each
from mechchar.optim.fitcore import iter_refined

BUILTIN: dict[str, CharacterSpec] = {"pushing": PUSHING_MAN_SPEC, "pierna": LEG_SPEC}
CONTROL_POINTS = 8  # como la curva inicial de la app


@dataclass(frozen=True)
class HeadlessResult:
    choice: Choice
    report: ExportReport


def character_spec(name: str) -> CharacterSpec:
    """``name``: uno de ``BUILTIN`` o la ruta de un personaje (.svg). Lanza ``ValueError``."""
    if name in BUILTIN:
        return BUILTIN[name]
    path = Path(name)
    if not path.is_file():
        options = ", ".join(sorted(BUILTIN))
        raise ValueError(f"no existe {name!r}: usá {options} o la ruta de un personaje .svg")
    return custom_spec(load_character_file(str(path)))


def default_curve(spec: CharacterSpec) -> np.ndarray:
    """La curva que la app propone al abrir el personaje: una spline sobre su elipse."""
    cx, cy, a, b = spec.ellipse
    t = 2.0 * np.pi * np.arange(CONTROL_POINTS) / CONTROL_POINTS
    points = np.column_stack([cx + a * np.cos(t), cy + b * np.sin(t)])
    return closed_catmull_rom(points, 24)


def fit_and_export(
    spec: CharacterSpec,
    out_dir: str | Path,
    options: ExportOptions | None = None,
    on_progress: Callable[[str], None] | None = None,
) -> HeadlessResult:
    """Ajusta ``spec`` a su curva inicial y exporta el mejor mecanismo que se pueda armar.
    Lanza ``ValueError`` si ningún ajuste da un mecanismo."""
    opts = options if options is not None else ExportOptions()
    say = on_progress if on_progress is not None else (lambda _text: None)
    target = default_curve(spec)
    character = spec.factory(())
    families = tuple(
        CharacterFamily(base, character, spec.attach, spec.marker) for base in ALL_FAMILIES
    )
    say("ajustando los mecanismos (tarda unos minutos)")
    results = fit_each(target, families)  # type: ignore[arg-type]

    def build_rig(result: Any) -> MultiRig | None:
        fam = next(f for f in families if f.name == result.family)
        return single_rig(
            spec.factory(()),
            fam.base,
            result.params,
            result.variant,
            spec.attach,
            spec.marker,
            spec.key,
            fam.pose_for(result.params, result.variant),
        )

    say("comprobando que se pueda armar")
    choice = choose_buildable(results, build_rig, opts)
    if choice is None:
        raise ValueError("el ajuste no dio ningún mecanismo")
    if choice.rejected:
        lowest: dict[str, float] = {}
        for r in choice.rejected:
            lowest[r.family] = min(r.rms, lowest.get(r.family, r.rms))
        order = sorted(
            ((k, fam) for k, fam in enumerate(families) if fam.name in lowest),
            key=lambda kf: lowest[kf[1].name],
        )
        say("buscando otros mecanismos que se puedan armar")
        groups = (
            CandidateGroup(
                lowest[fam.name],
                iter_refined(target, fam, seed=k, n_refine=EXTRA_STARTS),  # type: ignore[arg-type]
            )
            for k, fam in order
        )
        choice = search_buildable(choice, groups, build_rig, opts)
        assert choice is not None
    try:
        rig = build_rig(choice.result)
    except ValueError as exc:
        return HeadlessResult(choice, ExportReport(str(out_dir), error=str(exc)))
    if rig is None:
        error = "no se pudo armar el mecanismo ajustado"
        return HeadlessResult(choice, ExportReport(str(out_dir), error=error))
    say("exportando")
    return HeadlessResult(choice, export_rig(rig, out_dir, opts))

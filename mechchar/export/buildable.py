"""¿Se puede fabricar un ajuste? Elige, entre los mecanismos ajustados, el primero que admite
capas sin colisión (el paper descarta los candidatos que no caben y pasa al siguiente)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from mechchar.export.pipeline import ExportOptions


def layer_error(rig: Any, options: ExportOptions | None = None) -> str | None:
    """Por qué no se puede exportar ``rig`` (no hay capas posibles), o ``None`` si se puede o si
    no se puede saber porque faltan las dependencias de exportación. No escribe nada."""
    try:
        from mechchar.core.layerbuild import plan_input_train
        from mechchar.core.layerplan import solve_rig_layers
        from mechchar.export.stl import fabrication_kwargs
    except ImportError:
        return None
    opts = options if options is not None else ExportOptions()
    try:
        train, axes = plan_input_train(rig, opts.input_side)
        res = solve_rig_layers(
            rig, train, axes, n_steps=opts.n_steps, gear_profile=opts.gear_profile,
            **fabrication_kwargs(  # type: ignore[arg-type]
                opts.scale_mm, pin_diameter_mm=opts.pin_diameter_mm,
                thickness_mm=opts.thickness_mm, clearance_mm=opts.clearance_mm,
                min_wall_mm=opts.min_wall_mm, rod_diameter_mm=opts.rod_diameter_mm,
            ),
        )  # fmt: skip
    except ImportError:
        return None
    except ValueError as exc:
        return str(exc)
    return None if res.ok else "; ".join(res.plan.problems)


@dataclass(frozen=True)
class Choice:
    result: Any  # FitResult elegido
    buildable: bool
    rejected: tuple[Any, ...] = ()  # los de menor error que no se pueden fabricar


def choose_buildable(
    results: Sequence[Any],
    build_rig: Callable[[Any], Any],
    options: ExportOptions | None = None,
) -> Choice | None:
    """El ajuste de menor error (``rms``) cuyo rig admite capas. Si ninguno, el de menor error
    con ``buildable=False``. ``build_rig(result)`` arma el rig (``None`` o ``ValueError`` si no
    se puede). ``None`` si no hay resultados."""
    ordered = sorted(results, key=lambda r: r.rms)
    if not ordered:
        return None
    rejected: list[Any] = []
    for result in ordered:
        try:
            rig = build_rig(result)
        except ValueError:
            rig = None
        if rig is not None and layer_error(rig, options) is None:
            return Choice(result, True, tuple(rejected))
        rejected.append(result)
    return Choice(ordered[0], False, tuple(ordered))


EXTRA_STARTS = 12  # puntos de partida que se refinan por familia cuando hace falta buscar más


def _same_fit(a: Any, b: Any) -> bool:
    """Dos ajustes que son el mismo mínimo (misma familia, variante y error)."""
    return (
        getattr(a, "family", None) == getattr(b, "family", None)
        and getattr(a, "variant", None) == getattr(b, "variant", None)
        and abs(a.rms - b.rms) <= 5e-4 * max(a.rms, b.rms)
    )


def search_buildable(
    first: Choice | None,
    candidates: Iterable[Any],
    build_rig: Callable[[Any], Any],
    options: ExportOptions | None = None,
) -> Choice | None:
    """Mejora ``first`` (lo que dio ``choose_buildable``) con más ajustes cuando el de menor
    error no se pudo fabricar: el paper pasa al siguiente candidato en vez de rendirse con la
    familia entera, y el mejor mínimo local de una familia es solo uno de varios.

    ``candidates`` es un iterable (conviene un generador: se consume de a uno y se deja de pedir
    cuando se corta) de ajustes con ``rms``. Se mira cada uno en el orden en que llega:
    los que no mejoran al mejor fabricable que ya hay (``rms`` mayor o igual) y los repetidos se
    saltean sin armar capas, que es lo caro. Devuelve el fabricable de menor error con los
    descartados de menor error que él en ``rejected``; si ninguno se puede fabricar, ``first``
    sin cambios. Si el de menor error de ``first`` ya se podía fabricar, no consume nada."""
    if first is None or (first.buildable and not first.rejected):
        return first
    best = first.result if first.buildable else None
    rejected = list(first.rejected)
    known = [first.result, *first.rejected]
    for cand in candidates:
        if best is not None and cand.rms >= best.rms:
            continue
        if any(_same_fit(cand, k) for k in known):
            continue
        known.append(cand)
        try:
            rig = build_rig(cand)
        except ValueError:
            rig = None
        if rig is not None and layer_error(rig, options) is None:
            best = cand
        else:
            rejected.append(cand)
    if best is None:
        return first
    lower = sorted((r for r in rejected if r.rms < best.rms), key=lambda r: r.rms)
    return Choice(best, True, tuple(lower))

"""¿Se puede fabricar un ajuste? Elige, entre los mecanismos ajustados, el primero que admite
capas sin colisión (el paper descarta los candidatos que no caben y pasa al siguiente)."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Any, NamedTuple

from mechchar.export.pipeline import ExportOptions, design_from_options

# hasta este error (rms / diagonal de la curva) un mecanismo sin engranajes se prefiere a uno con
# engranajes aunque ajuste un poco peor: son menos piezas y no depende de que los dientes engranen
SIMPLE_TOLERANCE = 0.015


def layer_error(rig: Any, options: ExportOptions | None = None) -> str | None:
    """Por qué no se puede exportar ``rig`` (no hay capas posibles), o ``None`` si se puede o si
    no se puede saber porque faltan las dependencias de exportación. No escribe nada.

    Con ``free_axles`` y paredes juzga de forma estricta: además de que haya capas, todos los
    ejes tienen que poder quedar con un lado libre para una pared (``support_walls``). El export
    es más tolerante (si no se puede, resuelve sin esa condición y avisa qué ejes quedan sin
    pared), pero para *elegir* un mecanismo una solución relajada no sirve: no cumple lo pedido."""
    try:
        from mechchar.core.layerbuild import plan_input_train
        from mechchar.core.layerplan import solve_rig_layers
        from mechchar.export.stl import fabrication_kwargs
    except ImportError:
        return None
    opts = options if options is not None else ExportOptions()
    if opts.builds_automaton:  # tiene que armarse entero y pasar la comprobación
        try:
            design = design_from_options(rig, opts)
        except ImportError:
            return None
        except ValueError as exc:
            return str(exc)
        return "; ".join(design.problems) or None
    strict = opts.free_axles and opts.walls is not None
    try:
        train, axes = plan_input_train(rig, opts.input_side)
        res = solve_rig_layers(
            rig, train, axes, n_steps=opts.n_steps, gear_profile=opts.gear_profile,
            support_walls=strict,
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
    if res.ok and strict and res.open_ends_dropped:
        return "no se pueden dejar todos los ejes con un lado libre para una pared"
    return None if res.ok else "; ".join(res.plan.problems)


@dataclass(frozen=True)
class Choice:
    result: Any  # FitResult elegido
    buildable: bool
    rejected: tuple[Any, ...] = ()  # los de menor error que no se pueden fabricar
    # ningún ajuste dejaba todos los ejes con pared: se eligió sin pedirlo (``free_axles`` apagado)
    without_walls: bool = False


def _preference(result: Any, options: ExportOptions | None) -> tuple[int, int, float]:
    """En qué orden se prueban los ajustes. Para un autómata, los que ya ajustan bien van primero
    y entre ellos los que no llevan engranajes; los demás, por error."""
    opts = options if options is not None else ExportOptions()
    rel = getattr(result, "rms_rel", None)
    if not opts.builds_automaton or rel is None or rel > SIMPLE_TOLERANCE:
        return (1, 0, result.rms)
    return (0, int("geared" in str(getattr(result, "family", ""))), result.rms)


def choose_buildable(
    results: Sequence[Any],
    build_rig: Callable[[Any], Any],
    options: ExportOptions | None = None,
) -> Choice | None:
    """El ajuste de menor error (``rms``) cuyo rig se puede fabricar; al exportar un autómata,
    entre los que ajustan bien (``SIMPLE_TOLERANCE``) pasa primero el que no lleva engranajes. Si
    ninguno, el primero de ese orden con ``buildable=False``. ``build_rig(result)`` arma el rig
    (``None`` o ``ValueError`` si no se puede). ``None`` si no hay resultados."""
    ordered = sorted(results, key=lambda r: _preference(r, options))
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
# Una familia cuyo mejor ajuste de la primera pasada tiene más de PRUNE_FACTOR veces el error del
# mejor fabricable que ya hay no se sigue buscando: refinar 12 candidatos cuesta ~1 min y, en lo
# medido, los demás mínimos de una familia no bajan el error del mejor de ella (5-bar del bípedo:
# 0,41 % de la primera pasada y 0,41 % el menor de 12 candidatos). Es una heurística: con
# ``float("inf")`` se busca siempre.
PRUNE_FACTOR = 1.5


class CandidateGroup(NamedTuple):
    """Los candidatos de una familia (``items``, de preferencia un generador) y el error del
    mejor ajuste que esa familia dio en la primera pasada (``rms``)."""

    rms: float
    items: Iterable[Any]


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
    cuando se corta) de ajustes con ``rms`` y de ``CandidateGroup`` (los de una familia; se
    saltea entera, sin pedirle nada, si ya hay un fabricable y su ``rms`` pasa de
    ``PRUNE_FACTOR`` veces el de ese fabricable). Se mira cada ajuste en el orden en que llega:
    los que no mejoran al mejor fabricable que ya hay (``rms`` mayor o igual) y los repetidos se
    saltean sin armar capas, que es lo caro. Devuelve el fabricable de menor error con los
    descartados de menor error que él en ``rejected``; si ninguno se puede fabricar, ``first``
    sin cambios. Si el de menor error de ``first`` ya se podía fabricar, no consume nada."""
    if first is None or (first.buildable and not first.rejected):
        return first
    best = first.result if first.buildable else None
    rejected = list(first.rejected)
    known = [first.result, *first.rejected]

    def stream() -> Iterable[Any]:
        for c in candidates:
            if isinstance(c, CandidateGroup):
                if best is not None and c.rms > PRUNE_FACTOR * best.rms:
                    continue
                yield from c.items
            else:
                yield c

    for cand in stream():
        if best is not None and _preference(cand, options) >= _preference(best, options):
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


def settle_walls(
    choice: Choice | None,
    results: Sequence[Any],
    build_rig: Callable[[Any], Any],
    options: ExportOptions | None,
) -> Choice | None:
    """Si se pidió que todos los ejes tengan pared (``options.free_axles``) y ningún ajuste lo
    permite, vuelve a elegir sin pedirlo (el de menor error que se pueda fabricar) y lo marca con
    ``without_walls``. Con otra cosa devuelve ``choice`` sin cambios."""
    if options is None or not options.free_axles or choice is None or choice.buildable:
        return choice
    plain = choose_buildable(results, build_rig, replace(options, free_axles=False))
    if plain is None or not plain.buildable:
        return choice  # sin paredes tampoco se puede fabricar: no hay nada mejor que decir
    return replace(plain, without_walls=True)

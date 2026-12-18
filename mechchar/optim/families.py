"""Registro de familias de mecanismos y ajuste automático entre ellas."""

from __future__ import annotations

import numpy as np

from mechchar.optim.fitcore import Family, FitResult, ProgressFn, fit
from mechchar.optim.fivebar_fit import GEARED_FIVE_BAR
from mechchar.optim.fourbar_fit import FOUR_BAR
from mechchar.optim.slidercrank_fit import SLIDER_CRANK

ALL_FAMILIES: tuple[Family, ...] = (FOUR_BAR, GEARED_FIVE_BAR, SLIDER_CRANK)


def family_by_name(name: str) -> Family:
    for fam in ALL_FAMILIES:
        if fam.name == name:
            return fam
    raise KeyError(f"familia desconocida: {name!r}")


def fit_best(
    target: np.ndarray,
    families: tuple[Family, ...] = ALL_FAMILIES,
    *,
    on_progress: ProgressFn | None = None,
    **kwargs: object,
) -> FitResult | None:
    """Ajusta todas las familias y devuelve la de menor error (ver ``fitcore.fit``)."""
    return fit(target, families, on_progress=on_progress, **kwargs)  # type: ignore[arg-type]


def fit_each(
    target: np.ndarray,
    families: tuple[Family, ...] = ALL_FAMILIES,
    *,
    on_progress: ProgressFn | None = None,
) -> list[FitResult]:
    """El mejor mecanismo de **cada** familia (mismas semillas que ``fit_best``, así que el de
    menor error es el que ``fit_best`` devolvería)."""
    found = (
        fit(target, (fam,), seed=k, on_progress=on_progress) for k, fam in enumerate(families)
    )
    return [r for r in found if r is not None]

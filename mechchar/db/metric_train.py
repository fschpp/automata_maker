"""Entrenamiento de los coeficientes de la métrica entre curvas (paper §5.2). Sin GTK.

El paper define la distancia entre dos curvas como ``d(ci, cj) = ||fi − fj||_A = √((fi − fj)ᵀ A
(fi − fj))``, con ``f`` el vector de características de la curva y ``A`` una matriz semidefinida
positiva; por simplicidad solo diagonal, de modo que basta con ``A_m ≥ 0``. Elegir a mano los
coeficientes es muy difícil, así que se calculan a partir de pares que el usuario marca como
parecidos (conjunto S) o distintos (conjunto D), con la formulación de Xing et al. (2002):

    min_A   Σ_{(i,j)∈S} ||fi − fj||²_A + k_reg · Σ A_m
    s.a.    ||fk − fl||_A ≥ γ   para todo (k, l) ∈ D,   A_m ≥ 0        (γ = 1)

El vector de diferencias de un par lleva las diferencias de las 6 características de ``metric.
features`` y además la distancia de posición y la de dirección entre las dos curvas ya alineadas
(el paper agrega las raíces de ``d²_pos`` y ``d²_angle`` como entradas de ``fi − fj``): 8 entradas.

Con ``A`` diagonal la distancia² de un par, ``Σ_m A_m x_m²``, es **lineal** en los coeficientes y
el problema es un programa lineal: se resuelve de forma exacta con ``linprog`` en milisegundos. El
paper habla de programación cuadrática secuencial porque lo plantea para una ``A`` general; con la
diagonal dan el mismo óptimo (los tests lo comprueban contra SLSQP).

El entrenamiento es iterativo (paper): primero el usuario marca unos pocos pares (≈ 5 de cada clase)
entre curvas al azar; luego se muestran pares al azar clasificados en cuatro clases según la
distancia actual —parecidas, probablemente parecidas, probablemente distintas, distintas— y el
usuario marca los que quiera como parecidos o distintos, lo que agrega términos al objetivo o
restricciones, y también reconfirma o descarta pares de las dos clases dudosas. ``MetricTrainer``
guarda las listas y recalcula; la interfaz de pares queda por hacer.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.optimize import linprog

from mechchar.db.metric import (
    LAMBDA_TAN,
    N_FEATURES,
    Normalized,
    features,
    normalize,
    shape_distance_many,
    tangents,
    to_complex,
)

GAMMA = (
    1.0  # distancia mínima de los pares distintos (el paper lo deja en 1 en todos sus experimentos)
)
K_REG = 1e-3  # regularizador: coeficientes pequeños
N_ENTRIES = N_FEATURES + 2
ENTRY_NAMES = (
    "longitud",
    "área",
    "elipticidad",
    "asimetría (eje mayor)",
    "asimetría (eje menor)",
    "autointersecciones",
    "posición",
    "dirección",
)
CLASSES = ("parecidas", "probablemente parecidas", "probablemente distintas", "distintas")
# Fracciones de γ que separan las cuatro clases (el paper no da los umbrales: son una elección
# nuestra). El entrenamiento deja a los pares parecidos cerca de 0 y a los distintos en d ≥ γ, así
# que ``d ≥ γ`` es «distintas» y lo que queda entre medias es lo dudoso.
CLASS_EDGES = (0.25, 0.5, 1.0)
MIN_ENTRY_SQ = 1e-18  # un par con todas las diferencias por debajo de esto no se puede separar


def _prepare(curve: np.ndarray | Normalized) -> Normalized:
    return curve if isinstance(curve, Normalized) else normalize(np.asarray(curve, dtype=float))


def pair_vector(a: np.ndarray | Normalized, b: np.ndarray | Normalized) -> np.ndarray:
    """El vector ``x = fi − fj`` del paper para dos curvas cerradas: diferencias de las 6
    características y las distancias de posición y de dirección con la mejor alineación (punto de
    inicio, rotación y sentido de recorrido). 8 entradas, simétrico en el valor absoluto de cada
    una: ``pair_vector(a, b)`` y ``pair_vector(b, a)`` dan el mismo ``x²``."""
    na, nb = _prepare(a), _prepare(b)
    if na.pts.shape != nb.pts.shape:
        raise ValueError(
            "las curvas tienen que tener el mismo número de puntos: normalizalas igual"
        )
    diff = features(na.pts) - features(nb.pts)
    match = shape_distance_many(na.pts, nb.pts[None], LAMBDA_TAN)
    zb = to_complex(nb.pts)
    if bool(match.reverse[0]):
        zb = zb[::-1]
    shift = int(match.shift[0])
    rot = np.exp(1j * float(match.rotation[0]))
    zb_s = np.roll(zb, -shift)
    tb_s = np.roll(tangents(zb), -shift)
    za = to_complex(na.pts)
    d_pos = float(np.sqrt(np.mean(np.abs(za - rot * zb_s) ** 2)))
    d_dir = float(np.sqrt(np.mean(np.abs(tangents(za) - rot * tb_s) ** 2)))
    return np.concatenate([diff, [d_pos, d_dir]])


@dataclass
class TrainResult:
    weights: np.ndarray  # A_m (N_ENTRIES,)
    objective: float
    ignored: tuple[int, ...] = ()  # índices de pares distintos que no se pueden separar
    success: bool = True


def train_metric(
    similar: Sequence[np.ndarray],
    dissimilar: Sequence[np.ndarray],
    gamma: float = GAMMA,
    k_reg: float = K_REG,
) -> TrainResult:
    """Los coeficientes diagonales de la métrica que minimizan la distancia² de los pares
    parecidos (más ``k_reg`` por la suma de coeficientes) manteniendo a los pares distintos a
    distancia al menos ``gamma``. Cada par es su vector de diferencias ``x`` (``pair_vector``).

    Los pares distintos sin ninguna diferencia no se pueden separar con ningún coeficiente: se
    ignoran y se informan en ``ignored``. Lanza ``ValueError`` si no hay pares distintos (sin esa
    restricción el óptimo es A = 0, una métrica que no distingue nada) o si los datos no valen."""
    if gamma <= 0.0 or k_reg < 0.0:
        raise ValueError("gamma tiene que ser positivo y k_reg no negativo")
    if len(dissimilar) == 0:
        raise ValueError("hace falta al menos un par distinto")
    sq_s = _squares(similar)
    sq_d = _squares(dissimilar)
    ok = sq_d.sum(axis=1) > MIN_ENTRY_SQ
    ignored = tuple(int(i) for i in np.flatnonzero(~ok))
    if not ok.any():
        raise ValueError("ningún par distinto tiene diferencias: no hay nada que separar")
    sq_d = sq_d[ok]
    cost = sq_s.sum(axis=0) + k_reg
    res = linprog(
        cost,
        A_ub=-sq_d,
        b_ub=np.full(len(sq_d), -(gamma**2)),
        bounds=[(0.0, None)] * N_ENTRIES,
        method="highs",
    )
    if not res.success:  # no debería pasar (es factible y acotado) salvo datos degenerados
        return TrainResult(np.ones(N_ENTRIES), float("nan"), ignored, False)
    return TrainResult(np.asarray(res.x, dtype=float), float(res.fun), ignored, True)


def _squares(pairs: Sequence[np.ndarray]) -> np.ndarray:
    if len(pairs) == 0:
        return np.zeros((0, N_ENTRIES))
    x = np.asarray(pairs, dtype=float)
    if x.ndim != 2 or x.shape[1] != N_ENTRIES or not np.all(np.isfinite(x)):
        raise ValueError(f"cada par tiene que ser un vector finito de {N_ENTRIES} entradas")
    return x**2


def learned_distance(x: np.ndarray, weights: np.ndarray) -> float:
    """``||x||_A`` con ``A = diag(weights)``."""
    return float(np.sqrt(max(float(np.asarray(weights) @ (np.asarray(x, dtype=float) ** 2)), 0.0)))


def classify(distance: float, gamma: float = GAMMA) -> str:
    """Una de ``CLASSES`` según la distancia actual (umbrales ``CLASS_EDGES`` por ``gamma``)."""
    for edge, name in zip(CLASS_EDGES, CLASSES, strict=False):
        if distance < edge * gamma:
            return name
    return CLASSES[-1]


def sample_pairs(n_curves: int, n_pairs: int, rng: np.random.Generator) -> list[tuple[int, int]]:
    """``n_pairs`` pares distintos de índices de curvas, al azar y sin repetir (ni invertidos), para
    la segunda etapa del entrenamiento. Si hay menos pares posibles, devuelve todos."""
    if n_curves < 2:
        return []
    total = n_curves * (n_curves - 1) // 2
    take = min(n_pairs, total)
    chosen: set[tuple[int, int]] = set()
    while len(chosen) < take:
        i, j = sorted(int(v) for v in rng.choice(n_curves, size=2, replace=False))
        chosen.add((i, j))
    return sorted(chosen)


@dataclass
class MetricTrainer:
    """Las listas de pares y los coeficientes actuales (comienzan en 1, como el «todo 1,0» del
    paper). Los pares se guardan como sus vectores de diferencias."""

    gamma: float = GAMMA
    k_reg: float = K_REG
    similar: list[np.ndarray] = field(default_factory=list)
    dissimilar: list[np.ndarray] = field(default_factory=list)
    weights: np.ndarray = field(default_factory=lambda: np.ones(N_ENTRIES))
    last: TrainResult | None = None

    def add(self, x: np.ndarray, similar: bool) -> None:
        """Agrega un par a una lista (si estaba en la otra, se pasa: el usuario cambió de idea)."""
        v = np.asarray(x, dtype=float)
        if v.shape != (N_ENTRIES,) or not np.all(np.isfinite(v)):
            raise ValueError(f"el par tiene que ser un vector finito de {N_ENTRIES} entradas")
        other = self.dissimilar if similar else self.similar
        for k, w in enumerate(other):
            if np.array_equal(w, v):
                del other[k]
                break
        (self.similar if similar else self.dissimilar).append(v)

    def discard(self, x: np.ndarray) -> bool:
        """Saca un par de la lista donde esté (descartar uno dudoso); dice si lo encontró."""
        v = np.asarray(x, dtype=float)
        for lst in (self.similar, self.dissimilar):
            for k, w in enumerate(lst):
                if np.array_equal(w, v):
                    del lst[k]
                    return True
        return False

    def retrain(self) -> TrainResult | None:
        """Recalcula los coeficientes con las listas actuales; ``None`` (y no cambia nada) si
        todavía no hay pares distintos."""
        if not self.dissimilar:
            return None
        res = train_metric(self.similar, self.dissimilar, self.gamma, self.k_reg)
        if res.success:
            self.weights = res.weights
        self.last = res
        return res

    def distance(self, x: np.ndarray) -> float:
        return learned_distance(x, self.weights)

    def category(self, x: np.ndarray) -> str:
        return classify(self.distance(x), self.gamma)

    def distance_between(self, a: np.ndarray, b: np.ndarray) -> float:
        """La distancia aprendida entre dos curvas."""
        return self.distance(pair_vector(a, b))

    # --- guardado ------------------------------------------------------------------------------
    def to_dict(self) -> dict[str, Any]:
        return {
            "gamma": self.gamma,
            "k_reg": self.k_reg,
            "weights": [float(w) for w in self.weights],
            "similar": [[float(v) for v in x] for x in self.similar],
            "dissimilar": [[float(v) for v in x] for x in self.dissimilar],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MetricTrainer:
        t = cls(gamma=float(data["gamma"]), k_reg=float(data["k_reg"]))
        for key, flag in (("similar", True), ("dissimilar", False)):
            for x in data.get(key, []):
                t.add(np.asarray(x, dtype=float), flag)
        w = np.asarray(data["weights"], dtype=float)
        if w.shape != (N_ENTRIES,) or not np.all(np.isfinite(w)) or (w < 0).any():
            raise ValueError(f"los coeficientes tienen que ser {N_ENTRIES} números no negativos")
        t.weights = w
        return t

    def dumps(self) -> str:
        return json.dumps(self.to_dict())

    @classmethod
    def loads(cls, text: str) -> MetricTrainer:
        return cls.from_dict(json.loads(text))

"""Perfil de velocidad de la curva objetivo (M4; preparación del tiempo no circular). Sin GTK.

La curva que el diseñador dibuja dice *por dónde* pasa el marcador, no *a qué velocidad*. El perfil
de velocidad lo dice: una función periódica de la posición a lo largo de la curva (fracción de
arco ``s`` en [0, 1)), con promedio 1 (solo importan las razones entre tramos, no la unidad).
Cuando la velocidad no es pareja, ``core/noncircular.timing_from_speed_profile`` calcula el par de
engranajes no circulares que la produce; este módulo arma, mide y previsualiza el perfil.

* ``SpeedProfile``: muestras positivas y periódicas sobre el arco; ``at``, ``time_of`` (qué parte
  del ciclo ha pasado al llegar al arco ``s``) y ``arc_at_time`` (su inversa).
* Constructores: ``uniform``, ``stance_swing`` (tramo lento de apoyo y tramo rápido de balanceo,
  como una pata), ``gaussian_bump`` (acelerar o frenar cerca de un punto) y
  ``from_control_points`` (valores en nodos parejos, con spline periódica: lo que arrastraría el
  usuario en un editor).
* ``observed_speed``: el perfil que una curva ya tiene cuando sus puntos se recorren a tiempos
  parejos (p. ej. la curva de un mecanismo con la manivela a ángulos parejos).
* ``retime_curve``: dónde está el marcador a tiempos parejos con un perfil dado (vista previa).
* ``timing_range``: entre qué valores quedaría el cociente ``φ'`` del par no circular.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

DEFAULT_SAMPLES = 256
MIN_SAMPLES = 4
_FLOOR = 0.02  # una spline de control no baja de esta parte de su máximo


def _as_curve(curve: np.ndarray) -> np.ndarray:
    pts = np.asarray(curve, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 8:
        raise ValueError("la curva tiene que ser un arreglo (m, 2) con al menos 8 puntos")
    if not np.all(np.isfinite(pts)):
        raise ValueError("la curva tiene puntos que no son números")
    return pts


def _closed_segments(pts: np.ndarray) -> np.ndarray:
    return np.hypot(*np.diff(np.vstack([pts, pts[:1]]), axis=0).T)


def _check_n(n: int) -> None:
    if n < MIN_SAMPLES:
        raise ValueError(f"el perfil necesita al menos {MIN_SAMPLES} muestras")


def _periodic_smooth(v: np.ndarray, width: int) -> np.ndarray:
    """Promedio móvil triangular periódico de ``width`` muestras."""
    if width < 2:
        return v
    kern = np.convolve(np.ones(width), np.ones(width)) / width**2
    pad = len(kern) // 2
    ext = np.concatenate([v[-pad:], v, v[:pad]])
    return np.convolve(ext, kern, mode="valid")[: len(v)]


@dataclass(frozen=True)
class SpeedProfile:
    """Velocidad relativa en ``len(values)`` muestras parejas de la fracción de arco, periódica.

    Los valores se normalizan a promedio 1. Lanza ``ValueError`` si hay menos de 4, alguno no es
    finito o alguno no es positivo (una velocidad nula o negativa no la puede seguir el
    mecanismo).
    """

    values: tuple[float, ...]

    def __post_init__(self) -> None:
        v = np.asarray(self.values, dtype=float)
        if v.ndim != 1 or len(v) < MIN_SAMPLES:
            raise ValueError(f"el perfil necesita al menos {MIN_SAMPLES} muestras")
        if not np.all(np.isfinite(v)) or v.min() <= 0.0:
            raise ValueError("el perfil de velocidad tiene que ser positivo y finito")
        v = v / v.mean()
        object.__setattr__(self, "values", tuple(float(x) for x in v))

    def array(self) -> np.ndarray:
        """Las muestras, listas para ``timing_from_speed_profile(curva, perfil.array())``."""
        return np.array(self.values)

    @property
    def ratio(self) -> float:
        """Cuánto más rápido es el tramo más veloz que el más lento (1 = parejo)."""
        v = self.array()
        return float(v.max() / v.min())

    def at(self, s: float | np.ndarray) -> np.ndarray:
        """Velocidad en la fracción de arco ``s`` (periódica, interpolación lineal)."""
        v = self.array()
        n = len(v)
        x = (np.asarray(s, dtype=float) % 1.0) * n
        i = np.floor(x).astype(int) % n
        f = x - np.floor(x)
        return v[i] * (1.0 - f) + v[(i + 1) % n] * f

    def _grid(self) -> tuple[np.ndarray, np.ndarray]:
        """Arco y tiempo acumulado en los nodos: ``dt = ds / promedio de v`` en cada tramo."""
        v = self.array()
        n = len(v)
        s = np.linspace(0.0, 1.0, n + 1)
        vv = np.append(v, v[0])
        dt = (1.0 / n) / (0.5 * (vv[:-1] + vv[1:]))
        t = np.concatenate([[0.0], np.cumsum(dt)])
        return s, t / t[-1]

    def time_of(self, s: float | np.ndarray) -> np.ndarray:
        """Parte del ciclo (0 a 1) que ha pasado cuando el marcador llega a la fracción de arco
        ``s`` (``s`` en [0, 1]; 0 → 0 y 1 → 1)."""
        grid_s, grid_t = self._grid()
        return np.interp(np.asarray(s, dtype=float), grid_s, grid_t)

    def arc_at_time(self, tau: float | np.ndarray) -> np.ndarray:
        """Inversa de ``time_of``: fracción de arco recorrida al tiempo ``tau`` (0 a 1)."""
        grid_s, grid_t = self._grid()
        return np.interp(np.asarray(tau, dtype=float), grid_t, grid_s)


def uniform(n: int = DEFAULT_SAMPLES) -> SpeedProfile:
    """Velocidad pareja."""
    _check_n(n)
    return SpeedProfile(tuple(np.ones(n)))


def stance_swing(
    duty: float = 0.6, ratio: float = 2.0, softness: float = 0.05, n: int = DEFAULT_SAMPLES
) -> SpeedProfile:
    """Tramo lento de apoyo seguido de un tramo rápido de balanceo, como una pata.

    ``duty``: fracción del arco que es apoyo (entre 0 y 1, sin los extremos). ``ratio``: cuántas
    veces más rápido es el balanceo que el apoyo (``≥ 1``; con 1 es parejo). ``softness``:
    fracción de arco sobre la que se suaviza el cambio (0 = escalón). El apoyo empieza en el arco
    0. Con apoyo parejo (``ratio`` = 1) no hay cambio; con ``duty`` = 0,6 y ``ratio`` = 2 el
    apoyo ocupa 0,6 del arco pero solo ≈ 0,43 del tiempo.
    """
    _check_n(n)
    if not 0.0 < duty < 1.0:
        raise ValueError("duty tiene que estar entre 0 y 1, sin los extremos")
    if ratio < 1.0 or not math.isfinite(ratio):
        raise ValueError("ratio tiene que ser al menos 1")
    if not 0.0 <= softness < 0.5:
        raise ValueError("softness tiene que estar en [0, 0,5)")
    s = np.arange(n) / n  # la muestra k vale en s = k/n, como en ``SpeedProfile.at``
    v = np.where(s < duty, 1.0, ratio)
    return SpeedProfile(tuple(_periodic_smooth(v, int(round(softness * n)))))


def gaussian_bump(
    center: float, width: float = 0.1, gain: float = 2.0, n: int = DEFAULT_SAMPLES
) -> SpeedProfile:
    """Velocidad 1 salvo cerca de ``center`` (fracción de arco), donde se multiplica por ``gain``
    (``> 1`` acelera, ``< 1`` frena) en una campana de desviación ``width`` (fracción de arco)."""
    _check_n(n)
    if width <= 0.0 or not math.isfinite(width):
        raise ValueError("width tiene que ser positivo")
    if gain <= 0.0 or not math.isfinite(gain):
        raise ValueError("gain tiene que ser positivo")
    s = np.arange(n) / n
    d = np.abs((s - center + 0.5) % 1.0 - 0.5)  # distancia periódica en el arco
    return SpeedProfile(tuple(1.0 + (gain - 1.0) * np.exp(-0.5 * (d / width) ** 2)))


def from_control_points(values: np.ndarray, n: int = DEFAULT_SAMPLES) -> SpeedProfile:
    """Perfil que pasa por ``values`` en nodos parejos del arco (el primero en ``s = 0``), con
    una spline cúbica periódica. Pide al menos 3 valores positivos. La spline puede pasarse por
    debajo del mínimo entre nodos: se recorta a 2 % de su máximo para que siga siendo positiva."""
    _check_n(n)
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or len(v) < 3:
        raise ValueError("hacen falta al menos 3 valores de control")
    if not np.all(np.isfinite(v)) or v.min() <= 0.0:
        raise ValueError("los valores de control tienen que ser positivos y finitos")
    k = len(v)
    spline = CubicSpline(np.linspace(0.0, 1.0, k + 1), np.append(v, v[0]), bc_type="periodic")
    out = spline(np.arange(n) / n)
    return SpeedProfile(tuple(np.maximum(out, _FLOOR * out.max())))


def observed_speed(curve: np.ndarray, n: int = DEFAULT_SAMPLES) -> SpeedProfile:
    """Perfil de velocidad que ya tiene ``curve`` si sus puntos se recorren a tiempos parejos
    (la curva de un mecanismo con la manivela a ángulos parejos): arco por paso, en función de la
    fracción de arco, remuestreado a ``n`` muestras. Lanza ``ValueError`` si la curva se detiene
    (dos puntos seguidos iguales), porque ahí la velocidad sería cero."""
    _check_n(n)
    pts = _as_curve(curve)
    seg = _closed_segments(pts)
    if seg.min() <= 1e-12:
        raise ValueError("la curva se detiene o retrocede: no tiene una velocidad positiva")
    length = seg.sum()
    s_mid = (np.cumsum(seg) - 0.5 * seg) / length  # arco al medio de cada paso
    speed = seg  # arco por paso (el perfil se normaliza solo)
    s_new = np.arange(n) / n  # la muestra k vale en s = k/n, como en ``SpeedProfile.at``
    # periódico: se repiten los extremos desplazados una vuelta
    xs = np.concatenate([s_mid - 1.0, s_mid, s_mid + 1.0])
    ys = np.tile(speed, 3)
    return SpeedProfile(tuple(np.interp(s_new, xs, ys)))


def retime_curve(curve: np.ndarray, profile: SpeedProfile, n: int = 360) -> np.ndarray:
    """Posición del marcador en ``n`` tiempos parejos de un ciclo cuando recorre ``curve`` con
    ``profile`` (``(n, 2)``; para animar la curva objetivo con el perfil elegido)."""
    pts = _as_curve(curve)
    if n < 1:
        raise ValueError("n tiene que ser al menos 1")
    seg = _closed_segments(pts)
    if seg.min() <= 1e-12:
        raise ValueError("la curva se detiene o retrocede")
    arc = np.concatenate([[0.0], np.cumsum(seg)])
    arc /= arc[-1]
    closed = np.vstack([pts, pts[:1]])
    s = profile.arc_at_time(np.arange(n) / n)
    return np.column_stack([np.interp(s, arc, closed[:, 0]), np.interp(s, arc, closed[:, 1])])


def timing_range(
    curve: np.ndarray, profile: SpeedProfile, n: int = 360, smooth: float = 0.04
) -> tuple[float, float]:
    """Mínimo y máximo del cociente ``φ'`` del par no circular que daría ``profile`` sobre
    ``curve`` (con promedio 1). ``noncircular.MAX_RATIO`` es lo que aguanta el par: si el máximo
    pasa de ``MAX_RATIO`` o el mínimo baja de ``1/MAX_RATIO`` el par no engrana bien."""
    from mechchar.core.noncircular import timing_from_speed_profile

    phi = timing_from_speed_profile(_as_curve(curve), profile.array(), n, smooth)
    return float(phi.min()), float(phi.max())

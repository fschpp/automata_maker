"""Engranajes no circulares para el tiempo del movimiento (paper §4.3). Sin GTK.

El mecanismo recorre su curva con la velocidad que le da su geometría, que no es la que el diseñador
quiere. El paper la corrige con un par de engranajes no circulares entre el motor y la manivela:
el motor gira parejo y la manivela se adelanta o se atrasa según una **función de tiempo**
``φ(θ)`` (ángulo de la manivela cuando el motor va por ``θ``).

* ``timing_from_speed_profile``: de la curva que dibuja el mecanismo y del perfil de velocidad
  que se quiere a lo largo de ella, la función de tiempo ``φ'(θ)`` (la razón de velocidades).
* ``pair_from_ratio``: del cociente ``φ'(θ)`` al par de engranajes. Dos curvas primitivas que
  ruedan sin deslizar a distancia ``a`` cumplen ``r₁(θ) + r₂(φ) = a`` y ``r₁ dθ = r₂ dφ``, de donde
  ``r₁ = a·φ'/(1+φ')`` y ``r₂ = a/(1+φ')``; las dos curvas cierran solas y miden lo mismo, así que
  tienen el mismo número de dientes. Los dientes se ponen sobre cada curva primitiva con un paso
  constante a lo largo del arco (flancos rectos, como los de la red de engranajes).
* ``NonCircularPair.outlines``: los dos contornos cuando el motor va por ``θ``, y
  ``mesh_overlap``: cuánto se pisan al girar (la prueba de que engranan).

A diferencia del paper (una combinación de RBF *thin-plate* optimizada), la función de tiempo sale
directo del perfil de velocidad, sin optimizar; los dientes son una aproximación (rectos sobre una
curva que se curva) que engrana bien mientras el cociente varíe poco: ``MAX_RATIO`` lo limita.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline
from shapely.geometry import Polygon

PRESSURE_ANGLE = math.radians(20.0)
ADDENDUM = 1.0  # cabeza, en módulos
DEDENDUM = 1.25  # pie, en módulos
SAMPLES = 2048  # muestras de la curva primitiva
MAX_RATIO = 2.5  # el cociente φ' tiene que quedar entre 1/MAX_RATIO y MAX_RATIO
MIN_TEETH = 10
FILL = 0.92  # el diente mide esta parte de medio paso sobre la primitiva (el resto es juego)


@dataclass(frozen=True)
class NonCircularPair:
    """Un par de engranajes no circulares con el mismo número de dientes.

    El motor (engranaje 1) está en el origen y el movido (engranaje 2) en ``(a, 0)``; los puntos
    primitivos están en el marco de cada engranaje (``outlines`` los gira y los coloca)."""

    a: float
    n_teeth: int
    module: float
    theta: np.ndarray  # ángulo del motor, de 0 a 2π (sin repetir el final)
    phi: np.ndarray  # ángulo del movido para cada theta
    r1: np.ndarray
    r2: np.ndarray
    perimeter: float
    outline1: np.ndarray  # contorno con dientes del motor, en su marco (en 0 engrana en (a, 0))
    outline2: np.ndarray  # idem del movido

    @property
    def ratio_range(self) -> tuple[float, float]:
        """Menor y mayor cociente de velocidades φ' entre las dos curvas."""
        ratio = self.r1 / self.r2
        return float(ratio.min()), float(ratio.max())

    def phi_at(self, theta: float) -> float:
        """Ángulo del movido cuando el motor va por ``theta`` (periódico: avanza 2π por vuelta)."""
        turns, t = divmod(theta, 2.0 * math.pi)
        ext = np.append(self.theta, 2.0 * math.pi)
        phi = np.append(self.phi, 2.0 * math.pi)
        return float(np.interp(t, ext, phi)) + 2.0 * math.pi * turns

    def outlines(self, theta: float) -> tuple[np.ndarray, np.ndarray]:
        """Contornos de los dos engranajes (mundo) con el motor en ``theta``: el motor gira
        ``+θ`` alrededor del origen y el movido ``-φ(θ)`` alrededor de ``(a, 0)``."""
        phi = self.phi_at(theta)
        return _rotate(self.outline1, theta), _rotate(self.outline2, -phi) + (self.a, 0.0)


def _rotate(xy: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    return xy @ np.array([[c, s], [-s, c]])


def timing_from_speed_profile(
    curve: np.ndarray, speed: np.ndarray | None = None, n: int = 360, smooth: float = 0.04
) -> np.ndarray:
    """Cociente de velocidades ``φ'(θ)`` que hace que el mecanismo recorra su curva con el perfil
    de velocidad ``speed``.

    ``curve``: (m, 2) puntos de la curva cerrada que dibuja el mecanismo con la manivela a ángulos
    parejos (``2π·i/m``); tiene que avanzar siempre, sin volver. ``speed``: velocidad deseada a lo
    largo de la curva, en muestras parejas del arco (``None`` = pareja: el mecanismo la recorre
    con velocidad constante). Devuelve ``n`` valores de ``φ'`` en ``θ = 2π·k/n``, con promedio 1
    (la manivela da una vuelta por vuelta del motor), suavizados con una ventana de ``smooth``
    vueltas para que los dientes no tengan que seguir un escalón. Lanza ``ValueError`` si la curva
    retrocede o el perfil no es positivo."""
    pts = np.asarray(curve, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2 or len(pts) < 8:
        raise ValueError("la curva tiene que ser un arreglo (m, 2) con al menos 8 puntos")
    seg = np.hypot(*np.diff(np.vstack([pts, pts[:1]]), axis=0).T)
    if seg.min() <= 1e-12:
        raise ValueError("la curva se detiene o retrocede: el mecanismo no puede seguirla")
    s_nat = np.concatenate([[0.0], np.cumsum(seg)])  # arco al ángulo de manivela i
    length = s_nat[-1]
    m = len(pts)
    crank = np.linspace(0.0, 2.0 * math.pi, m + 1)
    if speed is None:
        v = np.ones(256)
    else:
        v = np.asarray(speed, dtype=float)
        if v.ndim != 1 or len(v) < 4 or not np.all(np.isfinite(v)) or np.min(v) <= 0.0:
            raise ValueError(
                "el perfil de velocidad tiene que ser positivo, con al menos 4 muestras"
            )
    # tiempo (0..1) para cada arco: dt = ds / v(s)
    s_grid = np.linspace(0.0, length, len(v) + 1)
    vv = np.append(v, v[0])
    dt = np.diff(s_grid) / (0.5 * (vv[:-1] + vv[1:]))
    t_of_s = np.concatenate([[0.0], np.cumsum(dt)])
    t_of_s /= t_of_s[-1]
    # el ángulo de la manivela cuando el motor va por θ: arco s(τ) y de ahí el ángulo natural
    tau = np.linspace(0.0, 1.0, n + 1)
    s_at = np.interp(tau, t_of_s, s_grid)
    phi = np.interp(s_at, s_nat, crank)
    ratio = np.diff(phi) / np.diff(2.0 * math.pi * tau)
    ratio = 0.5 * (ratio + np.roll(ratio, 1))  # a los nodos
    width = int(round(smooth * n))
    if width >= 2:  # promedio móvil periódico (triangular)
        kern = np.convolve(np.ones(width), np.ones(width)) / width**2
        pad = len(kern) // 2
        ext = np.concatenate([ratio[-pad:], ratio, ratio[:pad]])
        ratio = np.convolve(ext, kern, mode="valid")[: len(ratio)]
    return ratio / ratio.mean()


def marker_curve(rig, k: int, n: int = 360) -> np.ndarray:
    """Curva que dibuja el marcador del mecanismo ``k`` del ``MultiRig`` ``rig`` en un ciclo, con
    ``n`` puntos a ángulos de manivela parejos. Lanza ``ValueError`` si el ciclo no se puede
    recorrer."""
    cyc = rig.asm.trace_cycle(rig.start_state(), n)
    if not cyc.ok:
        raise ValueError(f"no se pudo recorrer el ciclo: {cyc.reason}")
    return np.array([rig.marker_world(s, k) for s in cyc.states])


def timing_for_mechanism(
    rig, k: int, speed: np.ndarray | None = None, n: int = 360, smooth: float = 0.04
) -> np.ndarray:
    """``φ'(θ)`` que hace que el marcador del mecanismo ``k`` recorra su curva con el perfil de
    velocidad ``speed`` (``None`` = parejo): ``timing_from_speed_profile`` sobre la curva de
    ``marker_curve``."""
    return timing_from_speed_profile(marker_curve(rig, k, n), speed, n, smooth)


def pair_from_ratio(
    ratio: np.ndarray, a: float, module: float, backlash: float = 0.0
) -> NonCircularPair:
    """Par de engranajes no circulares para el cociente ``ratio`` = ``φ'(θ)``.

    ``ratio``: muestras periódicas de ``φ'`` en ``θ = 2π·k/len(ratio)`` (positivas; se normalizan
    a promedio 1). ``a``: distancia entre los ejes. ``module``: módulo aproximado (el real sale de
    que el perímetro sea un número entero de pasos). ``backlash``: juego extra, en unidades del
    contorno, que se resta al espesor del diente. Lanza ``ValueError`` si el cociente se sale de
    ``1/MAX_RATIO … MAX_RATIO``, si no cierra con ``MIN_TEETH`` dientes o si algún dato no vale."""
    r = np.asarray(ratio, dtype=float)
    if r.ndim != 1 or len(r) < 16 or not np.all(np.isfinite(r)) or r.min() <= 0.0:
        raise ValueError("ratio tiene que ser positivo, con al menos 16 muestras")
    for name, v in (("a", a), ("module", module)):
        if not (math.isfinite(v) and v > 0.0):
            raise ValueError(f"{name} debe ser positivo")
    if not (math.isfinite(backlash) and backlash >= 0.0):
        raise ValueError("backlash no puede ser negativo")
    r = r / r.mean()
    if r.max() > MAX_RATIO or r.min() < 1.0 / MAX_RATIO:
        raise ValueError(
            f"el cociente de velocidades va de {r.min():.2f} a {r.max():.2f}: "
            f"tiene que quedar entre {1 / MAX_RATIO:.2f} y {MAX_RATIO:.2f}"
        )
    k = len(r)
    th0 = 2.0 * math.pi * np.arange(k) / k
    spline = CubicSpline(np.append(th0, 2.0 * math.pi), np.append(r, r[0]), bc_type="periodic")
    theta = 2.0 * math.pi * np.arange(SAMPLES) / SAMPLES
    rr = np.clip(spline(theta), r.min(), r.max())  # el spline no se pasa de los datos
    # φ(θ) = ∫ φ' dθ (trapecio periódico), con φ(2π) = 2π
    step = 2.0 * math.pi / SAMPLES
    inc = 0.5 * (rr + np.roll(rr, -1)) * step
    phi = np.concatenate([[0.0], np.cumsum(inc)[:-1]])
    phi *= 2.0 * math.pi / (phi[-1] + inc[-1])
    r1 = a * rr / (1.0 + rr)
    r2 = a / (1.0 + rr)
    p1 = np.column_stack([r1 * np.cos(-theta), r1 * np.sin(-theta)])
    p2 = np.column_stack([r2 * np.cos(math.pi + phi), r2 * np.sin(math.pi + phi)])
    len1, len2 = _closed_length(p1), _closed_length(p2)
    if abs(len1 - len2) > 2e-3 * len1:  # no debería pasar: las dos curvas ruedan sin deslizar
        raise ValueError("las curvas primitivas no miden lo mismo")
    n_teeth = int(round(len1 / (math.pi * module)))
    if n_teeth < MIN_TEETH:
        raise ValueError(
            f"con el módulo {module:g} caben solo {n_teeth} dientes (mínimo {MIN_TEETH}): "
            "bajar el módulo o subir la distancia entre ejes"
        )
    pitch = len1 / n_teeth
    mod = pitch / math.pi
    if backlash >= pitch / 4.0:
        raise ValueError("backlash es demasiado grande para el paso")
    o1 = _toothed(p1, n_teeth, mod, 0.0, backlash)
    o2 = _toothed(p2, n_teeth, mod, 0.5, backlash)
    return NonCircularPair(a, n_teeth, mod, theta, phi, r1, r2, len1, o1, o2)


def _closed_length(p: np.ndarray) -> float:
    return float(np.hypot(*np.diff(np.vstack([p, p[:1]]), axis=0).T).sum())


def _toothed(
    pitch_curve: np.ndarray, n: int, m: float, shift: float, backlash: float
) -> np.ndarray:
    """Contorno con ``n`` dientes sobre la curva primitiva cerrada: el primero centrado en el arco
    ``shift`` pasos. Cada diente es un trapecio de ángulo de presión ``PRESSURE_ANGLE`` que sale
    del arco por la normal de afuera."""
    seg = np.hypot(*np.diff(np.vstack([pitch_curve, pitch_curve[:1]]), axis=0).T)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    length = s[-1]
    pts = np.vstack([pitch_curve, pitch_curve[:1]])
    pitch = length / n
    m_grid = max(40 * n, 800)
    grid = np.arange(m_grid) * (length / m_grid)  # arco parejo
    x = np.interp(grid, s, pts[:, 0])
    y = np.interp(grid, s, pts[:, 1])
    ds = length / m_grid
    tx = (np.roll(x, -1) - np.roll(x, 1)) / (2.0 * ds)
    ty = (np.roll(y, -1) - np.roll(y, 1)) / (2.0 * ds)
    norm = np.hypot(tx, ty)
    tx, ty = tx / norm, ty / norm
    area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    sign = 1.0 if area > 0 else -1.0  # antihorario: la normal de afuera es (ty, -tx)
    nx, ny = sign * ty, -sign * tx

    def at(sq: float, h: float) -> tuple[float, float]:
        f = (sq % length) / ds
        i = int(f) % m_grid
        j = (i + 1) % m_grid
        w = f - int(f)
        px = x[i] * (1 - w) + x[j] * w
        py = y[i] * (1 - w) + y[j] * w
        qx = nx[i] * (1 - w) + nx[j] * w
        qy = ny[i] * (1 - w) + ny[j] * w
        q = math.hypot(qx, qy)
        return px + h * qx / q, py + h * qy / q

    ha, hd = ADDENDUM * m, DEDENDUM * m
    tan_a = math.tan(PRESSURE_ANGLE)

    def half(y_h: float) -> float:  # semiancho del diente a la altura y_h sobre la primitiva
        return max(FILL * pitch / 4.0 - backlash / 2.0 - y_h * tan_a, 0.05 * m)

    out: list[tuple[float, float]] = []
    for k in range(n):
        sc = (k + shift) * pitch
        # pie izquierdo → cabeza → pie derecho, y el fondo hasta el diente siguiente
        w_root, w_tip = half(-hd), half(ha)
        for u, h in ((-w_root, -hd), (-w_tip, ha), (w_tip, ha), (w_root, -hd)):
            out.append(at(sc + u, h))
        gap = pitch - 2.0 * w_root
        for f in (0.25, 0.5, 0.75):
            out.append(at(sc + w_root + gap * f, -hd))
    return np.asarray(out)


def mesh_overlap(pair: NonCircularPair, samples: int = 72) -> float:
    """El mayor solape entre los dos engranajes al girar una vuelta, como fracción del área de
    un diente. 0 = nunca se pisan. Sirve para decidir si el par engrana (``≤ 0.1``)."""
    tooth = Polygon(pair.outline1).area / pair.n_teeth
    worst = 0.0
    for th in np.linspace(0.0, 2.0 * math.pi, samples, endpoint=False):
        o1, o2 = pair.outlines(float(th))
        g1, g2 = Polygon(o1).buffer(0), Polygon(o2).buffer(0)
        worst = max(worst, g1.intersection(g2).area / tooth)
    return worst

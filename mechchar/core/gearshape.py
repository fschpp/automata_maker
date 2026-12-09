"""Forma de los engranajes de la red y cómo giran (M5, bundle 4). Sin GTK.

* ``gear_outline``: contorno con dientes de flancos rectos (trapecios), pensado para dibujar y
  para chequear choques; **no es un perfil evolvente** (ver ``involute_outline``). La
  circunferencia primitiva es la del ``Gear`` (r = m·z/2), la cabeza sobresale ``ADDENDUM``·m y
  el pie se hunde ``DEDENDUM``·m; el diente mide ``TOOTH_FILL`` de medio paso sobre la primitiva
  (el resto es juego).
* ``involute_outline``: perfil **evolvente** de círculo base r_b = r·cos α (α = 20°): los flancos
  son evolventes de la circunferencia base desde max(r_b, pie) hasta la cabeza, con un tramo
  radial hasta el pie si éste queda por debajo de la base y un arco en el fondo. Es el perfil
  para fabricar (M7): con él dos engranajes a la distancia m·(z₁+z₂)/2 transmiten velocidad
  constante y no se pisan al girar. El espesor del diente sobre la primitiva es el mismo que el
  del recto (``TOOTH_FILL`` de medio paso: el resto es juego de impresión). ``outline`` elige
  entre los dos con ``profile``.
* ``mesh_phase``: ángulo con que hay que girar un engranaje para que sus dientes entren en los
  huecos de su vecino. Sin esto, dos engranajes que engranan en distancia se dibujarían con los
  dientes pisados.
* ``gear_rotations``: ángulo de cada engranaje de la red cuando el eje de entrada gira ``theta``:
  cada engranaje gira ``(-1)^k · z₀/z_k`` veces el del primero de su cadena, y los de un eje giran
  como ese eje (``Axis.same_direction``). La fase de montaje de cada cadena sale de ``mesh_phase``
  y el primer engranaje de cada conexión parte en 0 (los de un mismo eje son piezas distintas y
  su orientación relativa es libre).
"""

from __future__ import annotations

import math

import numpy as np

from mechchar.core.gearnet import Connection, GearTrain
from mechchar.core.geartrain import Gear

ADDENDUM = 1.0  # cabeza del diente, en módulos
DEDENDUM = 1.25  # pie del diente, en módulos
TOOTH_FILL = 0.9  # fracción de medio paso que ocupa el diente sobre la primitiva
TIP_TO_PITCH = 0.55  # ancho en la cabeza respecto del ancho sobre la primitiva
TWO_PI = 2.0 * math.pi
PRESSURE_ANGLE = math.radians(20.0)  # ángulo de presión del perfil evolvente
FLANK_POINTS = 8  # puntos por flanco evolvente
ROOT_POINTS = 3  # puntos intermedios del arco del fondo entre dos dientes
ROOT_FILLET = 0.15  # radio del redondeo del pie del diente, en módulos (0 = esquina viva)
MIN_TIP_WIDTH = 0.2  # ancho mínimo del diente en la cabeza, en módulos (menos = punta)
MAX_ROOT_FILLET = 0.25  # por encima, el redondeo se come el juego del pie
ROUND_SEGMENTS = 4  # segmentos por cuarto de circunferencia del redondeo
PROFILES = ("straight", "involute")


def root_radius(g: Gear) -> float:
    return g.radius - DEDENDUM * g.module


def tip_radius(g: Gear) -> float:
    return g.radius + ADDENDUM * g.module


def gear_outline(g: Gear, rotation: float = 0.0) -> np.ndarray:
    """Contorno del engranaje (N, 2), en sentido antihorario, con un diente centrado en
    ``rotation`` (y uno cada 2π/z). Cada diente son cuatro vértices: pie izquierdo, cabeza
    izquierda, cabeza derecha y pie derecho."""
    z = g.teeth
    w_pitch = TOOTH_FILL * math.pi / (2.0 * z)  # semiancho angular del diente sobre la primitiva
    w_tip = TIP_TO_PITCH * w_pitch
    r_root, r_tip = root_radius(g), tip_radius(g)
    # el semiancho angular varía linealmente con el radio y vale w_pitch en la primitiva
    slope = (w_tip - w_pitch) / (r_tip - g.radius)
    w_root = w_pitch + slope * (r_root - g.radius)
    if not (r_root > 0.0 and 0.0 < w_root < math.pi / z):
        raise ValueError(f"engranaje de {z} dientes sin forma válida")
    pts = []
    for i in range(z):
        c = rotation + i * TWO_PI / z
        pts += [
            (r_root, c - w_root),
            (r_tip, c - w_tip),
            (r_tip, c + w_tip),
            (r_root, c + w_root),
        ]
    a = np.array(pts)
    return np.column_stack([g.x + a[:, 0] * np.cos(a[:, 1]), g.y + a[:, 0] * np.sin(a[:, 1])])


def _inv(a: float) -> float:
    return math.tan(a) - a


def involute_outline(
    g: Gear,
    rotation: float = 0.0,
    pressure_angle: float = PRESSURE_ANGLE,
    flank_points: int = FLANK_POINTS,
    root_fillet: float = ROOT_FILLET,
) -> np.ndarray:
    """Contorno evolvente del engranaje (N, 2), antihorario, con un diente centrado en
    ``rotation`` (y uno cada 2π/z). Lanza ``ValueError`` si el diente no tiene forma válida
    (cabeza en punta, pie que se cruza con el del vecino o ángulo de presión fuera de rango).

    ``root_fillet`` (en módulos): radio con que se redondea el pie del diente, donde el flanco
    se une al fondo (una esquina viva concentra el esfuerzo y se rompe en una pieza impresa). El
    redondeo solo suma material en el hueco, dentro del juego que deja el pie (``DEDENDUM`` -
    ``ADDENDUM`` módulos), así que no choca con la cabeza del engranaje vecino. 0 lo
    desactiva."""
    if not (math.isfinite(root_fillet) and 0.0 <= root_fillet <= MAX_ROOT_FILLET):
        raise ValueError(f"root_fillet tiene que estar entre 0 y {MAX_ROOT_FILLET:g} módulos")
    if not (math.isfinite(pressure_angle) and 0.0 < pressure_angle < math.radians(45.0)):
        raise ValueError("el ángulo de presión tiene que estar entre 0° y 45°")
    if flank_points < 2:
        raise ValueError("hacen falta al menos 2 puntos por flanco")
    z, m = g.teeth, g.module
    r_p, r_root, r_tip = g.radius, root_radius(g), tip_radius(g)
    r_b = r_p * math.cos(pressure_angle)
    w_p = TOOTH_FILL * math.pi / (2.0 * z)  # semiancho angular del diente sobre la primitiva

    def half_width(r: float) -> float:
        return w_p + _inv(pressure_angle) - _inv(math.acos(min(1.0, r_b / r)))

    w_tip = half_width(r_tip)
    if not (r_root > 0.0 and r_tip > r_b and 2.0 * w_tip * r_tip >= MIN_TIP_WIDTH * m):
        raise ValueError(f"engranaje de {z} dientes sin forma válida (cabeza en punta)")
    r_start = max(r_b, r_root)
    w_start = half_width(r_start)
    if not (0.0 < w_start < math.pi / z):
        raise ValueError(f"engranaje de {z} dientes sin forma válida (el pie se cruza)")
    # puntos del flanco: uniformes en el desarrollo de la evolvente (t = tan α_r), de pie a cabeza
    t0 = math.tan(math.acos(min(1.0, r_b / r_start)))
    t1 = math.tan(math.acos(r_b / r_tip))
    radii = [
        r_b * math.hypot(1.0, t0 + (t1 - t0) * k / (flank_points - 1)) for k in range(flank_points)
    ]
    radii[0], radii[-1] = r_start, r_tip
    widths = [half_width(r) for r in radii]
    base_radial = r_root < r_b  # tramo radial entre el pie y la circunferencia base
    pitch = TWO_PI / z
    pts: list[tuple[float, float]] = []
    for i in range(z):
        c = rotation + i * pitch
        if base_radial:
            pts.append((r_root, c - w_start))
        pts += [(r, c - w) for r, w in zip(radii, widths, strict=True)]
        pts.append((r_tip, c))
        pts += [(r, c + w) for r, w in zip(reversed(radii), reversed(widths), strict=True)]
        if base_radial:
            pts.append((r_root, c + w_start))
        a0, a1 = c + w_start, c + pitch - w_start
        pts += [(r_root, a0 + (a1 - a0) * k / (ROOT_POINTS + 1)) for k in range(1, ROOT_POINTS + 1)]
    a = np.array(pts)
    xy = np.column_stack([g.x + a[:, 0] * np.cos(a[:, 1]), g.y + a[:, 0] * np.sin(a[:, 1])])
    return _round_root(xy, root_fillet * m) if root_fillet > 0.0 else xy


def _round_root(xy: np.ndarray, radius: float) -> np.ndarray:
    """Redondea las esquinas cóncavas del contorno ``xy`` con un cierre morfológico de ``radius``.
    Se une con el contorno original para que las esquinas convexas (la cabeza) queden exactas."""
    from shapely.geometry import Polygon
    from shapely.geometry.polygon import orient

    poly = Polygon(xy)
    closed = poly.buffer(radius, quad_segs=ROUND_SEGMENTS).buffer(-radius, quad_segs=ROUND_SEGMENTS)
    rounded = poly.union(closed)
    if rounded.is_empty or rounded.geom_type != "Polygon":  # no debería pasar con un diente válido
        return xy
    return np.asarray(orient(rounded, 1.0).exterior.coords)[:-1]


def outline(g: Gear, rotation: float = 0.0, profile: str = "straight") -> np.ndarray:
    """Contorno del engranaje con el perfil pedido (``"straight"`` o ``"involute"``)."""
    if profile == "straight":
        return gear_outline(g, rotation)
    if profile == "involute":
        return involute_outline(g, rotation)
    raise ValueError(f"perfil desconocido {profile!r}: usar uno de {PROFILES}")


def _wrap(angle: float, period: float) -> float:
    """``angle`` llevado a [-period/2, period/2)."""
    return (angle + period / 2.0) % period - period / 2.0


def mesh_phase(prev: Gear, prev_rotation: float, g: Gear) -> float:
    """Rotación de ``g`` (con un diente en ese ángulo) para engranar con ``prev``, que tiene un
    diente en ``prev_rotation``: donde ``prev`` mete un diente, ``g`` tiene un hueco."""
    psi = math.atan2(g.y - prev.y, g.x - prev.x)  # dirección de prev hacia g
    e = _wrap(psi - prev_rotation, TWO_PI / prev.teeth)  # cuánto se pasa el contacto del diente
    return psi + math.pi + e * prev.radius / g.radius + math.pi / g.teeth


def chain_phases(gears: tuple[Gear, ...]) -> list[float]:
    """Rotaciones de montaje de una cadena (θ = 0): la primera es 0 y cada una engrana con la
    anterior."""
    phases = [0.0]
    for prev, g in zip(gears, gears[1:], strict=False):
        phases.append(mesh_phase(prev, phases[-1], g))
    return phases


def connection_rotations(train: GearTrain, c: Connection, theta: float) -> list[float]:
    """Rotación de cada engranaje de la conexión ``c`` con el eje de entrada girado ``theta``."""
    s_a = 1.0 if train.axes[c.a].same_direction else -1.0
    z0 = c.gears[0].teeth
    out = []
    for k, (g, phase) in enumerate(zip(c.gears, chain_phases(c.gears), strict=True)):
        ratio = (-1.0) ** k * z0 / g.teeth
        out.append(phase + ratio * s_a * theta)
    return out


def gear_rotations(train: GearTrain, theta: float = 0.0) -> list[list[float]]:
    """Rotación de todos los engranajes de la red: una lista por conexión, en el orden de
    ``train.connections`` y de ``Connection.gears``."""
    return [connection_rotations(train, c, theta) for c in train.connections]

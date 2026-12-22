"""Personaje articulado desde un SVG (p. ej. de Inkscape). Sin GTK, solo biblioteca estándar.

Convención (vale el *nombre de la capa/objeto* de Inkscape o, si no tiene, el ``id``):

- ``part_<nombre>``: pieza móvil; ``fixed_<nombre>``: pieza fija (chasis). Puede ser una forma o
  un grupo/capa; sus formas se unen en un solo contorno (los agujeros interiores se ignoran).
- ``pivot_<algo>``: círculo en una articulación, sobre exactamente dos piezas. Si hay más de dos
  debajo, nombralo ``pivot_<a>__<b>``.
- ``marker`` (o ``marker_<pieza>``): el punto que sigue la curva. Obligatorio.
- ``attach`` (o ``attach_<pieza>``): donde se une el mecanismo. Opcional.

El dibujo se escala para que su lado mayor mida ``SIZE`` unidades (las tolerancias del solver son
absolutas) y se da vuelta el eje y (en SVG apunta hacia abajo).
"""

from __future__ import annotations

import cmath
import math
import re
import xml.etree.ElementTree as ET
from typing import Any

import numpy as np
from shapely import make_valid
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

SIZE = 3.0  # lado mayor del personaje, en unidades (como los de ejemplo)
SIMPLIFY = 0.002  # tolerancia al simplificar contornos, relativa a SIZE
TOUCH = 0.005  # margen para considerar que un punto está sobre una pieza, relativo a SIZE
STEPS = 16  # tramos por curva de Bézier o arco

_LABEL = "{http://www.inkscape.org/namespaces/inkscape}label"
_SKIP = {"defs", "clipPath", "mask", "pattern", "symbol", "marker", "metadata", "style",
         "title", "desc", "namedview"}  # fmt: skip
_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_COMMANDS = "MmLlHhVvCcSsQqTtAaZz"

Ring = list[complex]


# --- geometría de cada forma --------------------------------------------------------------------


def _length(raw: str | None, default: float = 0.0) -> float:
    if raw is None:
        return default
    m = _NUMBER.match(raw.strip())
    if m is None:
        raise ValueError(f"medida inválida en el SVG: {raw!r}")
    return float(m.group())  # las unidades (px, mm…) no importan: después se escala


class _Scanner:
    def __init__(self, text: str) -> None:
        self.s, self.i = text, 0

    def skip(self) -> None:
        while self.i < len(self.s) and self.s[self.i] in " \t\r\n,":
            self.i += 1

    def command(self) -> str | None:
        self.skip()
        if self.i < len(self.s) and self.s[self.i] in _COMMANDS:
            self.i += 1
            return self.s[self.i - 1]
        return None

    def number(self) -> float:
        self.skip()
        m = _NUMBER.match(self.s, self.i)
        if m is None:
            raise ValueError(f"trazado SVG mal formado cerca de {self.s[self.i:self.i + 20]!r}")
        self.i = m.end()
        return float(m.group())

    def flag(self) -> bool:  # en los arcos pueden venir pegadas: «a1 1 0 011 1»
        self.skip()
        if self.i >= len(self.s) or self.s[self.i] not in "01":
            raise ValueError("arco SVG mal formado")
        self.i += 1
        return self.s[self.i - 1] == "1"

    def point(self, base: complex) -> complex:
        x = self.number()
        return base + complex(x, self.number())


def _bezier(*p: complex) -> Ring:
    n = len(p) - 1
    return [
        sum(math.comb(n, k) * (1 - t) ** (n - k) * t**k * p[k] for k in range(n + 1))
        for t in (j / STEPS for j in range(1, STEPS + 1))
    ]


def _arc(
    p0: complex, rx: float, ry: float, rot: float, large: bool, sweep: bool, p1: complex
) -> Ring:
    """Arco elíptico de SVG (de extremos a centro, apéndice B.2.4 de la norma)."""
    rx, ry = abs(rx), abs(ry)
    if rx == 0 or ry == 0 or p0 == p1:
        return [p1]
    turn = cmath.exp(1j * math.radians(rot))
    d = (p0 - p1) / 2 / turn
    x, y = d.real, d.imag
    lam = (x / rx) ** 2 + (y / ry) ** 2
    if lam > 1:
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    den = (rx * y) ** 2 + (ry * x) ** 2
    coef = math.sqrt(max(0.0, ((rx * ry) ** 2 - den) / den))
    if large == sweep:
        coef = -coef
    cx, cy = coef * rx * y / ry, -coef * ry * x / rx
    center = turn * complex(cx, cy) + (p0 + p1) / 2
    a0 = math.atan2((y - cy) / ry, (x - cx) / rx)
    delta = math.atan2((-y - cy) / ry, (-x - cx) / rx) - a0
    if sweep and delta < 0:
        delta += 2 * math.pi
    elif not sweep and delta > 0:
        delta -= 2 * math.pi
    angles = (a0 + delta * j / STEPS for j in range(1, STEPS))
    return [center + turn * complex(rx * math.cos(a), ry * math.sin(a)) for a in angles] + [p1]


def path_rings(d: str) -> list[Ring]:
    """Los subtrazados de un atributo ``d``, como listas de puntos (complejos)."""
    scan = _Scanner(d)
    rings: list[Ring] = []
    ring: Ring = []
    pos = start = 0j
    cmd = ""
    last_c: complex | None = None  # control anterior, para S y T
    last_q: complex | None = None
    while True:
        scan.skip()
        if scan.i >= len(scan.s):
            break
        new = scan.command()
        if new is not None:
            cmd = new
        elif not cmd or cmd in "Zz":
            raise ValueError("trazado SVG mal formado")
        up, base = cmd.upper(), pos if cmd.islower() else 0j
        control_c = control_q = None
        if up == "Z":
            pos = start
            if ring:
                rings.append(ring)
            ring = []
        elif up == "M":
            if ring:
                rings.append(ring)
            pos = start = scan.point(base)
            ring = [pos]
            cmd = "l" if cmd == "m" else "L"  # los pares siguientes son rectas
        else:
            if not ring:  # se sigue dibujando después de «Z»
                ring = [pos]
            if up == "L":
                pos = scan.point(base)
                ring.append(pos)
            elif up in "HV":
                v = scan.number()
                if up == "H":
                    pos = complex(v + base.real, pos.imag)
                else:
                    pos = complex(pos.real, v + base.imag)
                ring.append(pos)
            elif up in "CS":
                if up == "C":
                    c1 = scan.point(base)
                else:
                    c1 = 2 * pos - last_c if last_c is not None else pos
                c2, end = scan.point(base), scan.point(base)
                ring += _bezier(pos, c1, c2, end)
                pos, control_c = end, c2
            elif up in "QT":
                if up == "Q":
                    q = scan.point(base)
                else:
                    q = 2 * pos - last_q if last_q is not None else pos
                end = scan.point(base)
                ring += _bezier(pos, q, end)
                pos, control_q = end, q
            else:  # A
                rx, ry, rot = scan.number(), scan.number(), scan.number()
                large, sweep = scan.flag(), scan.flag()
                end = scan.point(base)
                ring += _arc(pos, rx, ry, rot, large, sweep, end)
                pos = end
        last_c, last_q = control_c, control_q
    if ring:
        rings.append(ring)
    return rings


def _ellipse(cx: float, cy: float, rx: float, ry: float) -> Ring:
    n = 4 * STEPS
    return [
        complex(cx + rx * math.cos(2 * math.pi * k / n), cy + ry * math.sin(2 * math.pi * k / n))
        for k in range(n)
    ]


def _shape_rings(tag: str, el: ET.Element) -> list[Ring]:
    def get(name: str) -> float:
        return _length(el.get(name))

    if tag == "path":
        return path_rings(el.get("d", ""))
    if tag in ("polygon", "polyline"):
        v = [float(n) for n in _NUMBER.findall(el.get("points", ""))]
        return [[complex(a, b) for a, b in zip(v[::2], v[1::2], strict=False)]]
    if tag == "circle":
        return [_ellipse(get("cx"), get("cy"), get("r"), get("r"))]
    if tag == "ellipse":
        return [_ellipse(get("cx"), get("cy"), get("rx"), get("ry"))]
    if tag == "rect":
        x, y, w, h = get("x"), get("y"), get("width"), get("height")
        if w <= 0 or h <= 0:
            return []
        rx = _length(el.get("rx"), _length(el.get("ry")))
        ry = _length(el.get("ry"), rx)
        rx, ry = min(rx, w / 2), min(ry, h / 2)
        if rx <= 0 or ry <= 0:
            return [[complex(x, y), complex(x + w, y), complex(x + w, y + h), complex(x, y + h)]]
        return path_rings(
            f"M{x + rx},{y} H{x + w - rx} A{rx},{ry} 0 0 1 {x + w},{y + ry} V{y + h - ry} "
            f"A{rx},{ry} 0 0 1 {x + w - rx},{y + h} H{x + rx} A{rx},{ry} 0 0 1 {x},{y + h - ry} "
            f"V{y + ry} A{rx},{ry} 0 0 1 {x + rx},{y} Z"
        )
    return []


# --- árbol del documento ------------------------------------------------------------------------


def _transform(text: str | None) -> np.ndarray:
    m = np.eye(3)
    for name, raw in re.findall(r"([A-Za-z]+)\s*\(([^)]*)\)", text or ""):
        v = [float(n) for n in _NUMBER.findall(raw)]
        t = np.eye(3)
        if name == "matrix" and len(v) == 6:
            t[:2] = [[v[0], v[2], v[4]], [v[1], v[3], v[5]]]
        elif name == "translate" and v:
            t[:2, 2] = v[0], v[1] if len(v) > 1 else 0.0
        elif name == "scale" and v:
            t[0, 0], t[1, 1] = v[0], v[-1]
        elif name == "rotate" and v:
            a = math.radians(v[0])
            t[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
            if len(v) == 3:
                c = np.array(v[1:])
                t[:2, 2] = c - t[:2, :2] @ c
        elif name in ("skewX", "skewY") and v:
            t[(0, 1) if name == "skewX" else (1, 0)] = math.tan(math.radians(v[0]))
        else:
            raise ValueError(f"transformación SVG no soportada: {name}({raw})")
        m = m @ t
    return m


def _role(el: ET.Element) -> tuple[str, str] | None:
    """(rol, nombre) según la etiqueta de Inkscape o el id; None si no es parte del personaje."""
    for text in (el.get(_LABEL), el.get("id")):
        text = (text or "").strip()
        for role in ("part", "fixed", "pivot"):
            if text.startswith(role + "_") and len(text) > len(role) + 1:
                return role, text[len(role) + 1 :]
        for role in ("attach", "marker"):
            if text == role or text.startswith(role + "_"):
                return role, text[len(role) + 1 :]
    return None


def _hidden(el: ET.Element) -> bool:
    style = (el.get("style") or "").replace(" ", "")
    return el.get("display") == "none" or "display:none" in style


class _Reader:
    def __init__(self) -> None:
        self.shapes: dict[str, list[Ring]] = {}
        self.fixed: dict[str, bool] = {}
        self.marks: list[tuple[str, str, complex]] = []  # (rol, nombre, centro)
        self.ignored: set[str] = set()

    def rings(self, el: ET.Element, matrix: np.ndarray) -> list[Ring]:
        """Todos los contornos dibujados en ``el`` y sus hijos, en coordenadas del documento."""
        tag = el.tag.rsplit("}", 1)[-1]
        if tag in _SKIP or _hidden(el):
            return []
        m = matrix @ _transform(el.get("transform"))
        if tag in ("text", "image", "use"):
            self.ignored.add(tag)
        out = [
            [complex(*(m @ (p.real, p.imag, 1.0))[:2]) for p in ring]
            for ring in _shape_rings(tag, el)
        ]
        for child in el:
            out += self.rings(child, m)
        return out

    def walk(self, el: ET.Element, matrix: np.ndarray) -> None:
        tag = el.tag.rsplit("}", 1)[-1]
        if tag in _SKIP or _hidden(el):
            return
        role = None if tag == "svg" else _role(el)
        m = matrix @ _transform(el.get("transform"))
        if role is None:
            for child in el:
                self.walk(child, m)
            return
        kind, name = role
        if kind in ("part", "fixed"):
            if self.fixed.setdefault(name, kind == "fixed") != (kind == "fixed"):
                raise ValueError(f"«{name}» está como part_ y como fixed_ a la vez")
            self.shapes.setdefault(name, [])
            self._collect(el, matrix, name)
        else:
            pts = [p for ring in self.rings(el, matrix) for p in ring]
            if not pts:
                raise ValueError(f"«{kind}_{name}» no tiene ninguna forma")
            xs, ys = [p.real for p in pts], [p.imag for p in pts]
            center = complex((min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2)
            self.marks.append((kind, name, center))

    def _collect(self, el: ET.Element, matrix: np.ndarray, name: str) -> None:
        """Junta las formas de la pieza ``name``; las marcas dibujadas adentro van aparte."""
        tag = el.tag.rsplit("}", 1)[-1]
        if tag in _SKIP or _hidden(el):
            return
        role = _role(el)
        if role is not None and role[0] not in ("part", "fixed"):
            self.walk(el, matrix)
            return
        if role is not None and role[1] != name:
            raise ValueError(f"la pieza «{name}» tiene adentro la pieza «{role[1]}»")
        m = matrix @ _transform(el.get("transform"))
        if tag in ("text", "image", "use"):
            self.ignored.add(tag)
        self.shapes[name] += [
            [complex(*(m @ (p.real, p.imag, 1.0))[:2]) for p in ring]
            for ring in _shape_rings(tag, el)
        ]
        for child in el:
            self._collect(child, m, name)


def _outline(name: str, rings: list[Ring], warnings: list[str]) -> Polygon:
    polys: list[Any] = []
    for ring in rings:
        if len(ring) >= 3:
            geom = make_valid(Polygon([(p.real, p.imag) for p in ring]))
            polys += [g for g in getattr(geom, "geoms", [geom]) if g.area > 0]
    if not polys:
        raise ValueError(f"la pieza «{name}» no encierra ningún área (¿es solo una línea?)")
    union = unary_union(polys)
    if union.geom_type != "Polygon":
        raise ValueError(f"la pieza «{name}» tiene partes separadas; tiene que ser una sola")
    if union.interiors or any(union.covers(p) and p.area < 0.9 * union.area for p in polys[1:]):
        warnings.append(f"«{name}»: se usa solo el contorno exterior (sin agujeros).")
    return Polygon(union.exterior)


def svg_to_data(text: str | bytes, name: str) -> tuple[dict[str, Any], list[str]]:
    """El personaje de un SVG en el formato JSON de personaje (contornos en el mundo, sin
    ``pose``), y los avisos. ``ValueError`` con un mensaje claro si no se puede leer."""
    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError(f"el SVG está mal formado ({exc})") from exc
    reader = _Reader()
    reader.walk(root, np.eye(3))
    if not reader.shapes:
        raise ValueError("no encontré piezas: nombrá las formas part_… y fixed_…")
    warnings: list[str] = []
    raw = {n: _outline(n, rings, warnings) for n, rings in reader.shapes.items()}
    x0, y0, x1, y1 = unary_union(list(raw.values())).bounds
    k = SIZE / max(x1 - x0, y1 - y0)

    def world(x: float, y: float) -> tuple[float, float]:
        return ((x - (x0 + x1) / 2) * k, -(y - (y0 + y1) / 2) * k)

    polys = {
        n: orient(Polygon([world(*c) for c in p.exterior.coords]).simplify(SIMPLIFY * SIZE))
        for n, p in raw.items()
    }

    def under(point: tuple[float, float]) -> list[str]:
        pt = Point(point)
        found = [n for n, p in polys.items() if p.distance(pt) <= TOUCH * SIZE]
        return sorted(found, key=lambda n: polys[n].area)

    data: dict[str, Any] = {
        "version": 1,
        "name": name,
        "parts": [
            {
                "name": n,
                "outline": [list(c) for c in p.exterior.coords[:-1]],
                "fixed": reader.fixed[n],
            }
            for n, p in polys.items()
        ],
        "pivots": [],
    }
    for kind, label, center in reader.marks:
        point = world(center.real, center.imag)
        here = under(point)
        if kind == "pivot":
            pair = label.split("__")
            if not (len(pair) == 2 and all(p in polys for p in pair)):
                pair = here
            if len(pair) != 2:
                found = ", ".join(pair) or "ninguna"
                raise ValueError(
                    f"«pivot_{label}» está sobre {len(pair)} piezas ({found}); tiene que "
                    "tocar exactamente dos, o llamalo pivot_<a>__<b>"
                )
            data["pivots"].append({"a": pair[0], "b": pair[1], "point": list(point)})
            continue
        if kind in data:
            raise ValueError(f"hay más de un «{kind}»")
        if label and label not in polys:
            raise ValueError(f"«{kind}_{label}»: no hay ninguna pieza «{label}»")
        moving = [n for n in here if not reader.fixed[n]]
        part = label or next(iter(moving or here), None)
        if part is None or part not in here:
            raise ValueError(f"«{kind}» tiene que estar sobre {label or 'alguna pieza'}")
        data[kind] = {"part": part, "point": list(point)}
    if reader.ignored:
        warnings.append(
            f"Se ignoraron elementos {', '.join(sorted(reader.ignored))}: convertilos a trazado."
        )
    return data, warnings

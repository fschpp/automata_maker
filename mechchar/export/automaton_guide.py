"""Guía de armado de un ``automaton.Design``: un HTML autocontenido con un dibujo por paso. Sin GTK.

El orden sale del diseño (de atrás hacia adelante, capa por capa) y dice, en cada paso, qué pieza
va, qué separador va debajo, qué pasador entra y qué se pega.
"""

from __future__ import annotations

import html
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from shapely.geometry import Polygon

from mechchar.export.automaton import (
    CRANK_MM,
    CRANK_WIDTH_MM,
    PLATE_MM,
    POST_R_MM,
    Design,
    Rod,
)

PALETTE = ("#e8833a", "#3a7ee8", "#3aa66b", "#b15bd1", "#d14b5b", "#c2a11f", "#2aa7b8", "#8a6d3b")
@dataclass
class Step:
    title: str
    lines: list[str] = field(default_factory=list)
    pieces: list[str] = field(default_factory=list)  # piezas que se agregan
    rods: list[str] = field(default_factory=list)  # cilindros que se agregan
    plate: bool = False  # a partir de este paso la platina ya está puesta


def assembly_steps(design: Design, files: dict[str, str]) -> list[Step]:
    """Los pasos, en orden. ``files``: nombre interno -> nombre del STL (del manifiesto)."""
    t = design.sizes.thickness
    pz = design.plate_z

    def f(key: str) -> str:
        return f"<b>{html.escape(files.get(key, key))}</b>"

    def rod_text(rod: Rod) -> str:
        return f"el {f(rod.name)}"

    def to(rods: list[Rod]) -> str:
        return ", ".join(f"al {f(r.name)}" for r in rods)

    placed_spacers: set[int] = set()

    def spacers_below(z_top: float, step: Step) -> None:
        for i, sp in enumerate(design.spacers):
            if i not in placed_spacers and sp.z0 < z_top - 1e-6:
                placed_spacers.add(i)
                step.lines.append(
                    f"Poné {f(f'separador_{i + 1:02d}')} ({sp.z1 - sp.z0:.1f} mm) en "
                    f"{f(sp.rod)}."
                )

    from_behind = [
        r
        for r in design.rods
        if "back" in r.walls and (r.input or r.kind == "guia" or (r.head and not r.head_member))
    ]
    steps: list[Step] = []

    first = Step("Pared trasera y postes")
    first.lines.append(
        f"Apoyá {f('pared trasera')} sobre dos tacos, con los agujeros ciegos hacia arriba."
    )
    first.lines.append(
        "Pegá los cuatro postes ("
        + ", ".join(f(f"poste_{i}") for i in range(1, len(design.posts) + 1))
        + ") en los agujeros de las esquinas."
    )
    for rod in from_behind:
        extra = "No lo pegues: tiene que girar." if rod.kind == "eje" else ""
        first.lines.append(
            f"Pasá {rod_text(rod)} desde atrás y sostenelo con un trozo de cinta. {extra}"
        )
        first.rods.append(rod.name)
    for rod in design.rods:
        if "back" not in rod.walls or rod in from_behind or rod.head_face == "top":
            continue
        if rod.kind == "eje":
            first.lines.append(
                f"Apoyá la punta de {rod_text(rod)} en su agujero, con el plano hacia la derecha. "
                "No lo pegues: tiene que girar."
            )
        else:
            first.lines.append(f"Pegá {rod_text(rod)} en su agujero de la pared.")
        first.rods.append(rod.name)
    steps.append(first)

    def place(name: str, step: Step, group: str) -> None:
        for rod in design.rods:
            if rod.head_member == name and rod.head_face == "bottom":
                step.lines.append(
                    f"Antes de poner {f(name)}, pasale {rod_text(rod)} desde atrás, con la cabeza "
                    "hundida en el avellanado."
                )
                step.rods.append(rod.name)
        glued = [
            r for r in design.rods
            if name in r.members and (r.kind == "eje" or r.glued == name)
        ]  # fmt: skip
        onto = [r for r in design.rods if name in r.members and r not in glued]
        text = f"Poné {f(name)}"
        if onto:
            text += " (gira suelta sobre " + ", ".join(f(r.name) for r in onto) + ")"
        if glued:
            text += " y pegala " + to(glued)
        step.lines.append(text + ".")
        step.pieces.append(name)

    def after(name: str, step: Step) -> None:
        """Pasadores con cabeza del lado de adelante: entran cuando ya está su última pieza."""
        for rod in design.rods:
            if rod.head_member == name and rod.head_face == "top":
                wall = "la platina" if rod.group == "fig" else "la pared trasera"
                step.lines.append(
                    f"Pasá {rod_text(rod)} por delante, a través de sus piezas, y pegá solo la "
                    f"punta en {wall}. La cabeza queda hundida en {f(name)}."
                )
                step.rods.append(rod.name)

    for group, count, what in (
        ("mec", design.n_mech, "Mecanismo"),
        ("fig", design.n_fig, "Personaje"),
    ):
        if group == "fig":
            close = Step("Cerrar con la platina", plate=True)
            spacers_below(pz, close)
            turning = [r for r in design.rods if r.kind == "eje" and len(r.walls) == 2]
            close.lines.append(
                f"Apoyá {f('platina')} sobre los postes y los ejes; los pasadores motrices salen "
                "por las ventanas. Pegá los cuatro postes y las puntas de los pivotes"
                + (
                    ", pero no los ejes (" + ", ".join(f(r.name) for r in turning) + ")."
                    if turning
                    else "."
                )
            )
            for rod in design.rods:
                if rod.group == "mec" and rod.walls == ("front",) and rod.head_member is None:
                    close.lines.append(
                        f"Pasá {rod_text(rod)} por delante de la platina y pegalo a "
                        + ", ".join(f(n) for n in rod.members)
                        + " (desde el costado, con las piezas en su lugar)."
                    )
                    close.rods.append(rod.name)
            steps.append(close)
        for layer in range(count):
            names = [
                n for n, p in design.pieces.items()
                if p.group == group and p.layer == layer and not p.fixed
            ]  # fmt: skip
            if not names:
                continue
            step = Step(f"{what}, capa {layer + 1}", plate=group == "fig")
            z0 = design.piece_z(names[0])[0]
            spacers_below(z0 + t - 1e-3, step)
            for name in names:
                place(name, step, group)
            for name in names:
                after(name, step)
            steps.append(step)

    last = Step("Separadores que falten", plate=True)
    spacers_below(float("inf"), last)
    if last.lines:
        steps.append(last)

    drive = next(r for r in design.rods if r.input)
    end = Step("Base y manivela", plate=True)
    end.lines.append(f"Encastrá las dos paredes en las ranuras de {f('base')}.")
    end.lines.append(
        f"Pegá {f('manivela')} en la punta del {f(drive.name)} que asoma por detrás "
        "(el agujero en D solo entra de una manera)."
    )
    sense = "antihorario" if design.geometry.input_sense > 0 else "horario"
    end.lines.append(
        f"Girá la manivela en sentido {sense} <b>mirando desde adelante</b> "
        "(desde atrás, al revés)."
    )
    steps.append(end)
    return steps


def _path(shape: Any, flip: float) -> str:
    polys = [shape] if shape.geom_type == "Polygon" else list(shape.geoms)
    parts = []
    for poly in polys:
        for ring in (poly.exterior, *poly.interiors):
            pts = [f"{x:.2f},{flip - y:.2f}" for x, y in ring.coords]
            parts.append("M" + " L".join(pts) + " Z")
    return " ".join(parts)


def _svg(design: Design, steps: list[Step], index: int, files: dict[str, str]) -> str:
    """Vista de frente con lo ya puesto en gris y lo del paso ``index`` en color."""
    outline = Polygon(design.outline)
    x0, y0, x1, y1 = outline.bounds
    drive = next(r for r in design.rods if r.input)
    low = min(y0, drive.xy[1] - CRANK_MM - CRANK_WIDTH_MM)
    pad = 6.0
    flip = y1
    box = f"{x0 - pad:.1f} {-pad:.1f} {x1 - x0 + 2 * pad:.1f} {y1 - low + 2 * pad:.1f}"
    step = steps[index]
    out = [f'<svg viewBox="{box}" xmlns="http://www.w3.org/2000/svg">']

    def shape(geom: Any, cls: str, color: str = "") -> None:
        style = f' style="fill:{color};stroke:{color}"' if color else ""
        out.append(f'<path class="{cls}" fill-rule="evenodd" d="{_path(geom, flip)}"{style}/>')

    def circle(xy, r: float, cls: str) -> None:
        out.append(f'<circle class="{cls}" cx="{xy[0]:.2f}" cy="{flip - xy[1]:.2f}" r="{r:.2f}"/>')

    shape(outline, "wall")
    for x, y in design.posts:
        circle((x, y), POST_R_MM, "post")
    if step.plate:
        for window in design.windows:
            shape(window, "window")
        relief = design.relief
        if not relief.is_empty:
            shape(relief, "old")
    done_pieces = [n for s in steps[:index] for n in s.pieces]
    for name in done_pieces:
        if step.plate and design.pieces[name].group == "mec":
            continue  # quedó detrás de la platina
        shape(Polygon(design.pieces[name].shapes[0]).buffer(0), "old")
    labels: list[tuple[float, float, str]] = []
    for k, name in enumerate(step.pieces):
        poly = Polygon(design.pieces[name].shapes[0]).buffer(0)
        shape(poly, "new", PALETTE[k % len(PALETTE)])
        at = poly.representative_point()
        labels.append((at.x, at.y, files.get(name, name)))
    for rod in design.rods:
        if rod.name in step.rods:
            circle(rod.xy, design.sizes.head_r(rod.radius), "rodnew")
            labels.append((rod.xy[0], rod.xy[1] + 3.5, files.get(rod.name, rod.name)))
        elif any(n in step.pieces for n in rod.members):
            circle(rod.xy, rod.radius, "rod")
    for x, y, text in labels:
        out.append(f'<text x="{x:.2f}" y="{flip - y:.2f}">{html.escape(text)}</text>')
    out.append("</svg>")
    return "".join(out)


def _thumbnail(shape: np.ndarray, name: str) -> str:
    poly = Polygon(shape).buffer(0)
    x0, y0, x1, y1 = poly.bounds
    return (
        f'<figure><svg viewBox="{x0 - 2:.1f} {-2:.1f} {x1 - x0 + 4:.1f} {y1 - y0 + 4:.1f}" '
        f'xmlns="http://www.w3.org/2000/svg"><path class="new" style="fill:#bbb;stroke:#555" '
        f'd="{_path(poly, y1)}"/></svg><figcaption>{html.escape(name)}</figcaption></figure>'
    )


CSS = """
body{font:15px/1.5 system-ui,sans-serif;max-width:46rem;margin:2rem auto;padding:0 1rem;color:#222}
h2{margin-top:2.5rem;border-top:1px solid #ddd;padding-top:1rem}
svg{width:100%;height:auto;max-height:70vh}
figure{display:inline-block;width:8rem;margin:.5rem;text-align:center;vertical-align:top;
font-size:12px}
figure svg{max-height:6rem}
.wall{fill:#f6f3ee;stroke:#a99;stroke-width:.4}
.window{fill:#fff;stroke:#a99;stroke-width:.3}
.post{fill:#c9b99a;stroke:none}
.old{fill:#d5d5d5;stroke:#999;stroke-width:.3}
.new{fill-opacity:.55;stroke-width:.5}
.rod{fill:#777}
.rodnew{fill:#d11;stroke:#600;stroke-width:.3}
text{font-size:3.4px;text-anchor:middle;paint-order:stroke;stroke:#fff;stroke-width:.9px}
@media print{h2{break-before:page}}
"""


def build_guide(design: Design, manifest: dict) -> str:
    """El HTML de la guía. ``manifest``: el del export (de él salen los nombres de archivo)."""
    files = manifest["files"]
    steps = assembly_steps(design, files)
    s = design.sizes
    w, h, d = manifest["size_mm"]
    out = [
        "<!doctype html><html lang='es'><head><meta charset='utf-8'>",
        "<meta name='viewport' content='width=device-width,initial-scale=1'>",
        f"<title>Guía de armado</title><style>{CSS}</style></head><body>",
        "<h1>Guía de armado</h1>",
        f"<p>Autómata de {w:.0f} × {h:.0f} × {d:.0f} mm (escala {s.scale:g} mm por unidad). "
        f"Holgura de diseño: {s.clearance:g} mm. Platina de {PLATE_MM:g} mm.</p>",
        "<h2>Antes de imprimir</h2><ul>",
        "<li>Imprimí primero la pieza de prueba de holguras y usá la holgura en la que el pasador "
        "gire suelto.</li>",
        "<li>Cada STL ya está en la posición en que se imprime; las placas de la carpeta "
        "<b>placas</b> traen los ejes y pasadores acostados sobre su plano.</li>",
        "<li>PLA, capa de 0,2 mm, 3 perímetros o más. Ejes y pasadores al 100 % de relleno.</li>",
        "<li>Pegamento: cianoacrilato en gel, poca cantidad; que no llegue a los agujeros donde "
        "algo tiene que girar.</li></ul>",
    ]
    if design.problems:
        out.append("<h2>Avisos del diseño</h2><ul>")
        out += [f"<li>{html.escape(p)}</li>" for p in design.problems]
        out.append("</ul>")
    out.append("<h2>Piezas</h2>")
    for name, piece in design.pieces.items():
        if not piece.fixed:
            out.append(_thumbnail(piece.shapes[0], files.get(name, name)))
    fixed = manifest["fused_into_plate"]
    if fixed:
        out.append(
            "<p>Ya vienen fundidas en la platina: " + ", ".join(map(html.escape, fixed)) + ".</p>"
        )
    out.append(
        "<p>En los dibujos, mirando desde adelante: gris = ya puesto, color = lo de este paso, "
        "círculo rojo = eje o pasador que se coloca.</p>"
    )
    for i, step in enumerate(steps):
        out.append(f"<h2>Paso {i + 1}. {html.escape(step.title)}</h2>")
        out.append(_svg(design, steps, i, files))
        out.append("<ul>" + "".join(f"<li>{line}</li>" for line in step.lines) + "</ul>")
    out.append(
        "<h2>Prueba final</h2><p>La manivela tiene que dar la vuelta completa sin trabarse. Si se "
        "traba, buscá el punto: casi siempre es pegamento en un agujero que debía girar, o un "
        "agujero que hay que repasar con una broca del diámetro del pasador más la holgura.</p>"
        "</body></html>"
    )
    return "".join(out)

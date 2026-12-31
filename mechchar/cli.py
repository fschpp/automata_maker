"""Punto de entrada. Sin argumentos abre la GUI; con ``--exportar`` y las otras opciones de
carpeta trabaja sin ella."""

from __future__ import annotations

import argparse
import sys

from mechchar import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mechchar")
    parser.add_argument("--version", action="store_true")
    parser.add_argument(
        "--gears", action="store_true", help="abre solo el editor de la red de engranajes"
    )
    parser.add_argument(
        "--exportar",
        nargs=2,
        metavar=("PERSONAJE", "CARPETA"),
        help="ajusta PERSONAJE (pushing, pierna o un .svg) a su curva inicial y escribe en CARPETA "
        "el autómata armable con su guía; no necesita GTK",
    )
    parser.add_argument(
        "--escala",
        type=float,
        default=None,
        metavar="MM",
        help="mm por unidad del dibujo al exportar (por defecto 30; sube si no caben los ejes)",
    )
    parser.add_argument(
        "--prueba-impresion",
        metavar="CARPETA",
        help="escribe en CARPETA la pieza de prueba (cuadrilátero con manivela y tira de holguras) "
        "para imprimir antes que un personaje; no necesita GTK",
    )
    parser.add_argument(
        "--no-circulares",
        metavar="CARPETA",
        help="escribe en CARPETA un par de engranajes no circulares (§4.3) con una razón de "
        "velocidades 1 + AMPLITUD·cos θ; no necesita GTK",
    )
    parser.add_argument(
        "--amplitud",
        type=float,
        default=0.3,
        metavar="A",
        help="variación de la razón de velocidades del par no circular (0 a 0,6; por defecto 0,3)",
    )
    parser.add_argument(
        "--distancia",
        type=float,
        default=40.0,
        metavar="MM",
        help="distancia entre ejes del par no circular (por defecto 40 mm)",
    )
    parser.add_argument(
        "--pasador",
        type=float,
        default=3.0,
        metavar="MM",
        help="diámetro del pasador al exportar y en la prueba de impresión (por defecto 3 mm)",
    )
    args = parser.parse_args(argv)
    if args.version:
        print(__version__)
        return 0
    if args.exportar:
        name, out = args.exportar
        return _export(name, out, args.escala, args.pasador)
    if args.prueba_impresion:
        return _test_print(args.prueba_impresion, args.pasador)
    if args.no_circulares:
        return _noncircular(args.no_circulares, args.amplitud, args.distancia)

    try:
        from mechchar.ui.app import run
    except (ImportError, ValueError) as exc:
        print(
            f"No se pudo cargar GTK4/PyGObject: {exc!r}\n"
            f"Python en uso: {sys.executable} ({sys.version.split()[0]})\n"
            "En Debian/Ubuntu: sudo apt install python3-gi gir1.2-gtk-4.0 python3-gi-cairo\n"
            "PyGObject de apt solo lo ve el Python del sistema: crea el venv con "
            "/usr/bin/python3 -m venv --system-site-packages .venv",
            file=sys.stderr,
        )
        return 1
    return run(gears=args.gears)


def _export(name: str, out: str, scale: float | None, pin_diameter_mm: float) -> int:
    """Ajusta un personaje y lo exporta (sin GTK)."""
    try:
        from mechchar.export.headless import character_spec, fit_and_export
        from mechchar.export.pipeline import ExportOptions
    except ImportError as exc:
        print(
            f"Faltan dependencias de exportación: {exc}\n"
            'Instalá los extras: pip install "mechchar[layers,export]"',
            file=sys.stderr,
        )
        return 1
    try:
        options = ExportOptions(pin_diameter_mm=pin_diameter_mm)
        if scale is not None:
            options = ExportOptions(pin_diameter_mm=pin_diameter_mm, scale_mm=scale)
        result = fit_and_export(
            character_spec(name), out, options, on_progress=lambda t: print(t + "…", flush=True)
        )
    except (ValueError, OSError) as exc:
        print(f"No se pudo exportar: {exc}", file=sys.stderr)
        return 2
    fit = result.choice.result
    print(f"Mecanismo: {fit.family.split('+')[0]} (error {fit.rms_rel * 100:.1f} %)")
    print(result.report.summary())
    return 0 if result.report.error is None else 2


def _noncircular(out: str, amplitude: float, distance_mm: float) -> int:
    """Escribe un par de engranajes no circulares de ejemplo (sin GTK)."""
    import math

    try:
        import numpy as np

        from mechchar.core.noncircular import mesh_overlap, pair_from_ratio
        from mechchar.export.noncircular import build_pair_export
        from mechchar.export.plate import build_plates, write_plates
        from mechchar.export.stl import write_export
    except ImportError as exc:
        print(
            f"Faltan dependencias de exportación: {exc}\n"
            'Instalá los extras: pip install "mechchar[layers,export]"',
            file=sys.stderr,
        )
        return 1
    try:
        theta = 2.0 * math.pi * np.arange(360) / 360
        pair = pair_from_ratio(
            1.0 + amplitude * np.cos(theta), a=distance_mm, module=1.5, backlash=0.2
        )
        exp = build_pair_export(pair)
    except ValueError as exc:
        print(f"No se pudo armar el par: {exc}", file=sys.stderr)
        return 2
    paths = write_export(exp, out)
    plates = build_plates(exp)
    write_plates(plates, out)
    lo, hi = pair.ratio_range
    print(f"{len(paths)} archivos en {out}/ y {len(plates.plates)} placa en {out}/placas/")
    print(
        f"{pair.n_teeth} dientes de módulo {pair.module:.2f} mm; razón de velocidades de "
        f"{lo:.2f} a {hi:.2f}; solape al girar: {mesh_overlap(pair, 36):.4f}"
    )
    for problem in (*exp.problems, *plates.problems):
        print("  aviso:", problem)
    return 0


def _test_print(out: str, pin_diameter_mm: float) -> int:
    """Escribe la impresión de prueba (sin GTK): piezas, placas de la cama y manifiesto."""
    try:
        from mechchar.export.calibration import build_test_print
        from mechchar.export.plate import build_plates, write_plates
        from mechchar.export.stl import write_export
    except ImportError as exc:
        print(
            f"Faltan dependencias de exportación: {exc}\n"
            'Instalá los extras: pip install "mechchar[layers,export]"',
            file=sys.stderr,
        )
        return 1
    try:
        exp = build_test_print(pin_diameter_mm=pin_diameter_mm, layer_height_mm=0.2)
    except ValueError as exc:
        print(f"No se pudo armar la prueba: {exc}", file=sys.stderr)
        return 2
    paths = write_export(exp, out)
    plates = build_plates(exp)
    write_plates(plates, out)
    print(f"{len(paths)} archivos en {out}/ y {len(plates.plates)} placa en {out}/placas/")
    print("Tira de holguras, de menor a mayor (el bisel marca la menor):")
    for h in exp.manifest["clearance_strip"]["holes"]:
        hole = f"Ø {h['hole_diameter_mm']:.2f}"
        print(f"  agujero {h['index']}: holgura {h['clearance_mm']:g} mm ({hole})")
    print("Usá la holgura del primer agujero en que el pasador de prueba gira suelto.")
    for problem in (*exp.problems, *plates.problems):
        print("  aviso:", problem)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

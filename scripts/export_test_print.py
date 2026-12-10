"""Escribe la impresión de prueba: un cuadrilátero con manivela y una tira de holguras.

    python scripts/export_test_print.py [carpeta] [diámetro_pasador_mm] [holgura_mm ...]

Imprimir esto antes que un personaje entero: la tira dice qué holgura radial necesita la impresora
(la menor con la que el pasador de prueba gira suelto) y el cuadrilátero prueba un mecanismo
armado, con el eje de entrada hexagonal para el mandril de un taladro. Escribe ``piezas/``,
``pasadores/``, ``ejes/``, ``ensamblado.stl``, ``manifiesto.json`` y la cama en ``placas/``.
No necesita GTK; sí ``trimesh`` y ``ortools`` (extras ``export`` y ``layers``).
"""

from __future__ import annotations

import sys

from mechchar.export.calibration import build_test_print
from mechchar.export.plate import build_plates, write_plates
from mechchar.export.stl import write_export


def main() -> None:
    out = sys.argv[1] if len(sys.argv) > 1 else "impresion_prueba"
    pin = float(sys.argv[2]) if len(sys.argv) > 2 else 3.0
    clearances = tuple(float(v) for v in sys.argv[3:]) or (0.1, 0.2, 0.3, 0.4, 0.5)
    exp = build_test_print(pin_diameter_mm=pin, clearances_mm=clearances, layer_height_mm=0.2)
    paths = write_export(exp, out)
    print(
        f"{len(exp.pieces)} piezas, {len(exp.pins)} pasadores, {len(exp.axles)} eje, {len(paths)} archivos"
    )
    print("tira de holguras, de menor a mayor (el bisel marca la menor):")
    for h in exp.manifest["clearance_strip"]["holes"]:
        print(
            f"  agujero {h['index']}: holgura {h['clearance_mm']:g} mm (Ø {h['hole_diameter_mm']:.2f})"
        )
    for p in exp.problems:
        print("  aviso:", p)
    plates = build_plates(exp)
    write_plates(plates, out)
    print(f"{len(plates.plates)} placa en {out}/placas/")


if __name__ == "__main__":
    main()

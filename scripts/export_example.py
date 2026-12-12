"""Exporta a STL un rig de ejemplo (dos cuadriláteros unidos por una red de engranajes).

    python scripts/export_example.py [carpeta] [mm_por_unidad] [perfil: involute|straight] [una_pieza] [paredes]

El eje de entrada termina en un hexágono para el mandril de un taladro, y el espesor de cada capa
sube a un múltiplo de 0,2 mm (altura de capa del laminador). Con ``una_pieza`` escribe además
``una_pieza.stl``: todo el mecanismo armado, para imprimir en el lugar. Con ``paredes`` agrega las
paredes de soporte del paper (§6.3) y, si son dos, los postes que las unen.

Escribe ``piezas/``, ``pasadores/``, ``ejes/`` (con el eje de entrada, que sobresale para acoplar
la manivela o el motor), ``ensamblado.stl`` y ``manifiesto.json``, y además las placas de
impresión (``placas/`` y ``placas.json``, cama de 256 × 256 mm), y muestra los problemas de
fabricación que encuentre. No necesita GTK; sí ``trimesh`` (extra ``export``).
"""

from __future__ import annotations

import sys

from mechchar.core.gearlink import plan_rig_train
from mechchar.core.layerplan import solve_rig_layers
from mechchar.export.plate import build_plates, write_plates
from mechchar.export.stl import build_export, write_export
from scripts.preview_layers import example_rig  # noqa: E402


def main() -> None:
    out = sys.argv[1] if len(sys.argv) > 1 else "export_ejemplo"
    scale = float(sys.argv[2]) if len(sys.argv) > 2 else 10.0
    profile = sys.argv[3] if len(sys.argv) > 3 else "involute"
    flags = set(sys.argv[4:])
    single = "una_pieza" in flags
    rig = example_rig()
    train, axes = plan_rig_train(rig)
    # anchos de fabricación (no los de detección de choques): eslabón de 8 mm, pasador de 3 mm
    res = solve_rig_layers(
        rig, train, axes, n_steps=24, link_width=0.8, pin_radius=0.15, gear_profile=profile
    )
    if not res.ok:
        print("sin capas:", res.plan.problems)
        return
    exp = build_export(
        res,
        scale=scale,
        input_end="hex",
        layer_height_mm=0.2,
        single_piece=single,
        walls="auto" if "paredes" in flags else None,
    )
    paths = write_export(exp, out)
    print(
        f"{res.plan.n_layers} capas, {len(exp.pieces)} piezas, {len(exp.pins)} pasadores, "
        f"{len(exp.axles)} ejes"
    )
    for a in exp.manifest["axles"]:
        role = f"de entrada, sale por {a['side']} {a['protrusion_mm']:g} mm" if a["input"] else ""
        print(f"  eje {a['name']}: {a['length_mm']:.1f} mm {role}".rstrip())
    print(f"{len(paths)} archivos en {out}/")
    for p in exp.problems:
        print("  aviso:", p)
    plates = build_plates(exp)
    write_plates(plates, out)
    print(f"{len(plates.plates)} placas en {out}/placas/")
    for p in plates.problems:
        print("  aviso:", p)


if __name__ == "__main__":
    main()

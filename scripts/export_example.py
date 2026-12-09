"""Exporta a STL un rig de ejemplo (dos cuadriláteros unidos por una red de engranajes).

    python scripts/export_example.py [carpeta] [mm_por_unidad] [perfil: involute|straight]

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
    rig = example_rig()
    train, axes = plan_rig_train(rig)
    # anchos de fabricación (no los de detección de choques): eslabón de 8 mm, pasador de 3 mm
    res = solve_rig_layers(
        rig, train, axes, n_steps=24, link_width=0.8, pin_radius=0.15, gear_profile=profile
    )
    if not res.ok:
        print("sin capas:", res.plan.problems)
        return
    exp = build_export(res, scale=scale)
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

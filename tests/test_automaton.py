"""El autómata armable: que lo exportado se pueda armar y repita la animación.

Los parámetros son ajustes reales de las familias sobre la curva inicial de cada personaje,
fijados acá para no repetir el ajuste (que tarda)."""

import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import Polygon

pytest.importorskip("ortools")
pytest.importorskip("trimesh")
pytest.importorskip("manifold3d")

from mechchar.core.character import LEG_SPEC, PUSHING_MAN_SPEC  # noqa: E402
from mechchar.core.charfile import custom_spec, load_character_file  # noqa: E402
from mechchar.core.rig import single_rig  # noqa: E402
from mechchar.export import buildable  # noqa: E402
from mechchar.export.automaton import DesignError  # noqa: E402
from mechchar.export.automaton_guide import assembly_steps, build_guide  # noqa: E402
from mechchar.export.automaton_mesh import build_automaton_export  # noqa: E402
from mechchar.export.automaton_verify import collisions, mobility  # noqa: E402
from mechchar.export.calibration import build_test_print  # noqa: E402
from mechchar.export.pipeline import (  # noqa: E402
    GUIDE_NAME,
    LAYERS_HINT,
    ExportOptions,
    design_from_options,
    export_rig,
    solve_export_layers,
)
from mechchar.optim.families import family_by_name  # noqa: E402
from mechchar.optim.fitcore import Variant  # noqa: E402
from tests.test_export_axles import biped_rig, leg_mechanism  # noqa: E402,F401

BRAZO = Path(__file__).resolve().parents[1] / "examples" / "brazo.svg"

CASES = {
    "brazo": (
        "four_bar",
        Variant(branch=1, ratio=0.0),
        [0.60735139, 0.91932869, 0.96005806, 0.86915996, 0.12415279,
         0.58144232, 0.44660031, -0.20000592, -0.43633515, 1.07883849],
        {"brazo": (0.08078799, 0.51570298, -0.19966978),
         "antebrazo": (1.10429798, 0.83348881, 0.84449442)},
    ),  # fmt: skip
    "pushing": (
        "slider_crank",
        Variant(branch=-1, ratio=0.0),
        [1.27094135, 0.78787694, -0.62534927, 0.24321413, 1.04988239,
         -0.10368952, 0.58048182, 0.1011033, -0.87904834],
        {"torso": (0.0, 0.0, 1.59605214),
         "arm": (-0.03862986, 1.52921801, -0.55310902),
         "forearm": (0.63406199, 1.11390406, -0.83270674),
         "strut": (-0.35, 0.15, 1.03362037)},
    ),  # fmt: skip
    "pushing_geared": (
        "geared_five_bar",
        Variant(branch=1, ratio=1.0),
        [1.47239994, 1.60648681, 2.65032403, 0.56083154, 0.13355927, 0.15385248,
         0.36172641, 0.28205954, 0.72450607, 0.65313511, -0.39186283, 6.01552482],
        {"torso": (0.0, 0.0, 1.86875174),
         "arm": (-0.44907012, 1.46230504, -0.04247625),
         "forearm": (0.34078622, 1.42873471, -0.84432981),
         "strut": (-0.35, 0.15, 1.31474395)},
    ),  # fmt: skip
    "leg": (
        "four_bar",
        Variant(branch=-1, ratio=0.0),
        [0.0301473, -1.07728461, 0.9368899, 0.72025277, 0.24023997,
         0.49556857, 0.93160154, 0.56829856, -0.7770963, 0.82569116],
        {"thigh": (0.0, 0.0, -2.41368803),
         "shank": (-1.11985516, -0.9979601, -0.73098764),
         "foot": (-0.00308205, -1.999368, 0.10255254),
         "rod": (-0.55992758, -0.49898006, -0.85976623)},
    ),  # fmt: skip
}


def _spec(name):
    if name == "brazo":
        return custom_spec(load_character_file(str(BRAZO)))
    return PUSHING_MAN_SPEC if name.startswith("pushing") else LEG_SPEC


def _rig(name):
    family, variant, params, pose = CASES[name]
    spec = _spec(name)
    return single_rig(
        spec.factory(()), family_by_name(family), np.array(params), variant,
        spec.attach, spec.marker, spec.key, pose,
    )  # fmt: skip


@pytest.fixture(scope="module", params=sorted(CASES))
def built(request):
    rig = _rig(request.param)
    design = design_from_options(rig, ExportOptions())
    return rig, design, build_automaton_export(design)


def test_the_included_characters_build_without_problems(built):
    _rig_, design, exp = built
    assert not design.problems and not exp.problems
    assert all(mesh.is_watertight for mesh in exp.pieces.values())


def test_only_the_crank_moves_the_assembly(built):
    mob = mobility(built[1])
    assert mob.dof == 1 and mob.locked_dof == 0 and mob.residual < 0.05


def test_nothing_collides_while_it_turns(built):
    _rig_, design, exp = built
    assert collisions(design, exp) == []


def test_two_wheels_turning_the_same_way_get_teeth_and_an_idler():
    design = design_from_options(_rig("pushing_geared"), ExportOptions())
    gears = [p for p in design.pieces.values() if p.teeth]
    assert len(gears) == 3  # dos ruedas y la loca entre ellas
    first, idler, second = gears
    for k in range(len(idler.shapes)):
        mid = Polygon(idler.shapes[k])
        for wheel in (first, second):
            other = Polygon(wheel.shapes[k % len(wheel.shapes)])
            # los dientes engranan: casi se tocan, sin meterse uno dentro del otro
            assert mid.distance(other) < 0.3 and mid.intersection(other).area < 0.01


def test_squashing_the_mechanism_into_one_layer_is_detected(built):
    design = copy.deepcopy(built[1])
    for piece in design.pieces.values():
        if piece.group == "mec":
            piece.layer = 0
    assert collisions(design, None)


def test_the_guide_names_every_part(built):
    _rig_, design, exp = built
    files = exp.manifest["files"]
    steps = assembly_steps(design, files)
    html = build_guide(design, exp.manifest)
    assert len(steps) > 3 and html.startswith("<!")
    for stem in files.values():
        assert stem in html
    for spacer in exp.manifest["spacers"]:
        assert spacer["file"] in html


def test_export_rig_writes_parts_plates_and_guide(tmp_path):
    rep = export_rig(_rig("brazo"), tmp_path)
    assert rep.error is None and rep.ok, rep.summary()
    assert rep.guide is not None and (tmp_path / GUIDE_NAME).exists()
    manifest = json.loads((tmp_path / "manifiesto.json").read_text())
    assert manifest["assembly_type"] == "automata"
    assert (tmp_path / "ensamblado.stl").exists() and list((tmp_path / "placas").iterdir())
    # el dibujo por defecto es chico: la escala sube y se dice
    assert manifest["scale_mm_per_unit"] > 30.0
    assert "La escala subió de 30" in rep.summary()


def test_without_auto_scale_a_small_drawing_is_an_error(tmp_path):
    opts = ExportOptions(scale_mm=10.0, auto_scale=False)
    with pytest.raises(DesignError):
        design_from_options(_rig("brazo"), opts)
    rep = export_rig(_rig("brazo"), tmp_path, opts)
    assert rep.error is not None and LAYERS_HINT in rep.error


def test_the_3d_view_shows_the_walls_and_every_part():
    rig = _rig("brazo")
    res = solve_export_layers(rig)
    design = design_from_options(rig, ExportOptions(), verify=False)
    names = {body.name for body in res.problem.bodies}
    assert res.ok and {"pared trasera", "platina", *design.pieces} == names


def test_the_biped_says_how_to_get_the_parts_anyway(biped_rig, tmp_path):  # noqa: F811
    rep = export_rig(biped_rig, tmp_path)
    assert rep.error is not None and LAYERS_HINT in rep.error


def test_the_frame_of_the_test_print_turns_on_its_axle():
    """La bancada tiene sus dos agujeros redondos: en «D» el eje la trabaría con la manivela."""
    exp = build_test_print()

    def holes(name):
        mesh = exp.pieces[name]
        z = float(mesh.bounds[:, 2].mean())
        section = mesh.section(plane_origin=[0.0, 0.0, z], plane_normal=[0.0, 0.0, 1.0])
        out = []
        for loop in section.discrete:
            pts = loop[:-1, :2]
            r = np.linalg.norm(pts - pts.mean(axis=0), axis=1)
            if r.max() < 3.0:  # los agujeros; el contorno de la pieza es mucho mayor
                out.append(float(r.max() - r.min()))
        return sorted(out)

    frame = holes("bancada")
    assert len(frame) == 2 and max(frame) < 0.1
    assert max(holes("manivela")) > 0.2  # la manivela sí va fija, con el plano de la «D»


class _Fit:
    def __init__(self, family, rms_rel):
        self.family, self.rms, self.rms_rel = family, rms_rel, rms_rel


def test_an_automaton_prefers_a_good_fit_without_gears(monkeypatch):
    geared = _Fit("geared_five_bar+x", 0.002)
    plain = _Fit("four_bar+x", 0.01)
    bad = _Fit("slider_crank+x", 0.04)
    monkeypatch.setattr(buildable, "layer_error", lambda rig, opts: None)

    def pick(options):
        return buildable.choose_buildable([geared, bad, plain], lambda r: r, options).result

    assert pick(ExportOptions()) is plain
    assert pick(replace(ExportOptions(), assembly="capas")) is geared


def test_searching_more_fits_does_not_swap_in_a_geared_one(monkeypatch):
    plain = _Fit("four_bar+x", 0.01)
    geared = _Fit("geared_five_bar+x", 0.002)
    first = buildable.Choice(plain, True, (_Fit("four_bar+x", 0.005),))
    monkeypatch.setattr(buildable, "layer_error", lambda rig, opts: None)
    found = buildable.search_buildable(first, [geared], lambda r: r, ExportOptions())
    assert found.result is plain

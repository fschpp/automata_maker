"""Personaje propio desde SVG o JSON (core/charfile.py y core/svgimport.py)."""

import json
import math
from pathlib import Path

import pytest

from mechchar.core.charfile import character_from_data, custom_spec, load_character_file
from mechchar.core.project import ProjectState, load_project, save_project
from mechchar.core.svgimport import path_rings, svg_to_data

EXAMPLE = Path(__file__).parents[1] / "examples" / "brazo.svg"


def _svg(body: str) -> str:
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" '
        f'xmlns:inkscape="http://www.inkscape.org/namespaces/inkscape">{body}</svg>'
    )


def _rect(ident: str, x: float, y: float, w: float, h: float) -> str:
    return f'<rect id="{ident}" x="{x}" y="{y}" width="{w}" height="{h}"/>'


def _dot(ident: str, x: float, y: float) -> str:
    return f'<circle id="{ident}" cx="{x}" cy="{y}" r="1"/>'


CHAIN = (
    _rect("fixed_base", 0, 0, 40, 100)
    + _rect("part_a", 30, 10, 80, 10)
    + _rect("part_b", 100, 10, 10, 60)
    + _dot("pivot_1", 35, 15)
    + _dot("pivot_2", 105, 15)
)


def test_the_example_svg_is_a_two_dof_arm_scaled_to_three_units():
    loaded = load_character_file(EXAMPLE)
    assert loaded.warnings == ()
    assert loaded.character.analyze().dof == 2
    assert [p.name for p in loaded.character.parts if p.fixed] == ["cuerpo"]
    x0, y0, x1, y1 = loaded.bounds()
    assert max(x1 - x0, y1 - y0) == pytest.approx(3.0, abs=0.01)
    assert loaded.marker.part == "antebrazo"
    assert loaded.marker.point[1] > loaded.attach.point[1]  # el eje y quedó hacia arriba


def test_inkscape_labels_layers_and_transforms():
    body = CHAIN.replace('id="part_b"', 'id="rect7" inkscape:label="part_b"')
    data, warnings = svg_to_data(
        _svg(f'<g transform="translate(5,7) scale(2)">{body}{_dot("marker", 105, 65)}</g>'), "x"
    )
    assert warnings == []
    assert [p["name"] for p in data["parts"]] == ["base", "a", "b"]
    assert [{v["a"], v["b"]} for v in data["pivots"]] == [{"base", "a"}, {"a", "b"}]
    assert data["marker"]["part"] == "b"


def test_missing_attach_is_chosen_on_a_point_that_moves_in_the_plane():
    loaded = character_from_data(svg_to_data(_svg(CHAIN + _dot("marker", 105, 65)), "x")[0])
    assert loaded.attach.part == "b"
    assert not any("se pueden" in w for w in loaded.warnings)


def test_path_commands_relative_curves_and_packed_arc_flags():
    rings = path_rings("m10,10 h20 v20 h-20 z m40 0 a5 5 0 1110 0 q5,5 0,10 t-10,0 z")
    assert [len(r) > 3 for r in rings] == [True, True]
    assert rings[0][:4] == [10 + 10j, 30 + 10j, 30 + 30j, 10 + 30j]
    assert rings[1][0] == 50 + 10j  # «m» es relativa al inicio del subtrazado anterior
    half = path_rings("M0,0 A5 5 0 0 1 10 0")[0]
    assert min(p.imag for p in half) == pytest.approx(-5.0, abs=0.05)


@pytest.mark.parametrize(
    "extra, message",
    [
        (_dot("marker", 105, 65) + _dot("pivot_x", 300, 300), "0 piezas"),
        ("", "falta «marker»"),
        (_dot("marker_nadie", 105, 65), "no hay ninguna pieza"),
        ('<path id="part_linea" d="M0 0 L10 10"/>', "no encierra"),
    ],
)
def test_broken_drawings_explain_what_is_wrong(extra, message):
    with pytest.raises(ValueError, match=message):
        character_from_data(svg_to_data(_svg(CHAIN + extra), "x")[0])


def test_a_loose_part_is_reported_but_loads():
    body = CHAIN + _rect("part_suelta", 200, 200, 10, 10) + _dot("marker", 105, 65)
    loaded = character_from_data(svg_to_data(_svg(body), "x")[0])
    assert any("suelta" in w for w in loaded.warnings)
    assert any("grados de libertad" in w for w in loaded.warnings)


def test_json_without_pose_gets_a_local_frame_and_survives_a_round_trip(tmp_path):
    source = load_character_file(EXAMPLE).data
    plain = json.loads(json.dumps(source))
    for part in plain["parts"]:
        x, y, theta = part.pop("pose")
        c, s = math.cos(theta), math.sin(theta)
        part["outline"] = [[x + c * u - s * v, y + s * u + c * v] for u, v in part["outline"]]
    del plain["attach"]
    path = tmp_path / "brazo.json"
    path.write_text(json.dumps(plain), encoding="utf-8")
    loaded = load_character_file(path)
    assert loaded.character.analyze().dof == 2
    again = character_from_data(json.loads(json.dumps(loaded.data)))
    assert again.data == loaded.data
    assert custom_spec(again).factory().name == "brazo"


def test_the_project_keeps_the_whole_character(tmp_path):
    data = load_character_file(EXAMPLE).data
    state = ProjectState(4, ((0, 0), (1, 0), (0, 1)), character=data)
    save_project(tmp_path / "p.json", state)
    assert load_project(tmp_path / "p.json") == state


def test_bad_json_and_non_characters_are_value_errors(tmp_path):
    for text in ("{", "[]", '{"version": 1}', '{"parts": [{"name": "a"}]}'):
        path = tmp_path / "x.json"
        path.write_text(text, encoding="utf-8")
        with pytest.raises(ValueError):
            load_character_file(path)

"""El par de engranajes no circulares dentro del tren y de las capas (paper §4.3, integrado)."""

import math

import numpy as np
import pytest
from shapely.geometry import Polygon

pytest.importorskip("ortools")

from mechchar.core.assembly import Drive  # noqa: E402
from mechchar.core.character import LEG_ATTACH, LEG_MARKER, leg_character  # noqa: E402
from mechchar.core.gearlink import plan_rig_train, timed_connection  # noqa: E402
from mechchar.core.gearnet import Axis, plan_train  # noqa: E402
from mechchar.core.layerbuild import (  # noqa: E402
    _timed_edges,
    build_layer_problem,
    plan_input_train,
)
from mechchar.core.layerplan import solve_rig_layers  # noqa: E402
from mechchar.core.noncircular import timing_for_mechanism  # noqa: E402
from mechchar.core.rig import single_rig  # noqa: E402
from mechchar.export.pipeline import ExportOptions, export_rig  # noqa: E402
from mechchar.export.stl import build_export, fabrication_kwargs  # noqa: E402
from tests.test_rig import FOUR_BAR, leg_mechanism  # noqa: E402,F401,F811

SCALE = 30.0


@pytest.fixture(scope="module")
def rig(leg_mechanism):  # noqa: F811
    p, variant = leg_mechanism
    return single_rig(leg_character(), FOUR_BAR, p, variant, LEG_ATTACH, LEG_MARKER)


@pytest.fixture(scope="module")
def ratio(rig):
    """Una corrección parcial: la mitad de lo que haría falta para que el marcador vaya parejo."""
    return 1.0 + 0.4 * (timing_for_mechanism(rig, 0, None, n=180) - 1.0)


# --- planificación ------------------------------------------------------------------------------


def test_direct_links_two_equal_gears_that_mesh_exactly_at_any_distance():
    axes = [Axis("a", 0.0, 0.0, True), Axis("b", 2.7, 0.4, False)]
    train = plan_train(axes, 0, direct=[(0, 1)])
    assert train.ok
    (c,) = train.connections
    assert c.intermediates == 0 and not c.same_direction and len(c.gears) == 2
    g1, g2 = c.gears
    assert g1.teeth == g2.teeth and g1.module == pytest.approx(math.hypot(2.7, 0.4) / g1.teeth)
    # radios primitivos que suman la distancia: engranan
    assert g1.teeth * g1.module / 2 + g2.teeth * g2.module / 2 == pytest.approx(
        math.hypot(2.7, 0.4)
    )


def test_direct_needs_opposite_directions():
    axes = [Axis("a", 0.0, 0.0, True), Axis("b", 2.0, 0.0, True)]
    with pytest.raises(ValueError, match="invierte"):
        plan_train(axes, 0, direct=[(0, 1)])


def test_timed_input_axis_turns_against_the_mechanism_and_joins_it_directly(rig):
    train, axes = plan_rig_train(rig, input_at=(3.0, -1.0), timed=0)
    assert train.ok and axes.axes[-1].name == "entrada"
    assert axes.axes[-1].same_direction != axes.axes[0].same_direction
    ci = timed_connection(train, axes, 0)
    assert ci is not None and train.connections[ci].intermediates == 0


def test_timed_needs_an_input_axis_and_a_real_mechanism(rig):
    with pytest.raises(ValueError, match="input_at"):
        plan_rig_train(rig, timed=0)
    with pytest.raises(ValueError, match="no hay un mecanismo"):
        plan_rig_train(rig, input_at=(3.0, -1.0), timed=5)


# --- el mecanismo gira con la función de tiempo -------------------------------------------------


def test_the_drive_follows_the_timing_function_instead_of_a_steady_turn(rig, ratio):
    train, axes = plan_input_train(rig, "right", timed=0)
    edges, asm = _timed_edges(rig, train, axes, {0: ratio})
    (edge,) = edges.values()
    pair = edge.pair
    sub = rig.subs[0]
    sign = 1.0 if sub.drive.ratio > 0 else -1.0
    drive = next(c for c in asm.constraints if isinstance(c, Drive) and c.comp == sub.drive.comp)
    assert drive.timing is not None and sub.drive.timing is None  # la copia, no el original
    cyc = asm.trace_cycle(rig.state0, 36)
    assert cyc.ok
    for i, state in enumerate(cyc.states):
        want = sign * pair.phi_at(2 * math.pi * i / 36) + drive.offset
        assert state[3 * sub.drive.comp + 2] == pytest.approx(want, abs=1e-6)
    # y no es una vuelta pareja: se adelanta y se atrasa
    steady = np.array([sign * 2 * math.pi * i / 36 + drive.offset for i in range(36)])
    assert np.abs(cyc.states[:, 3 * sub.drive.comp + 2] - steady).max() > 0.05


def test_the_timed_gears_replace_the_round_ones_and_mesh_through_the_cycle(rig, ratio):
    train, axes = plan_input_train(rig, "right", timed=0)
    kw = fabrication_kwargs(SCALE)
    problem = build_layer_problem(rig, train, axes, n_steps=24, timing={0: ratio}, **kw)
    plain = build_layer_problem(rig, train, axes, n_steps=24, **kw)
    gears = [b for b in problem.bodies if b.name.startswith("engranaje")]
    assert [b.name for b in gears] == ["engranaje 1.1", "engranaje 1.2"]
    round_ = [b for b in plain.bodies if b.name.startswith("engranaje")]
    assert gears[0].shapes[0].shape != round_[0].shapes[0].shape  # otro contorno (otros dientes)
    worst = 0.0
    for i in range(24):
        a, b = (Polygon(g.shapes[i]).buffer(0) for g in gears)
        worst = max(worst, a.intersection(b).area / (a.area / 20))
    assert worst < 0.02  # fracción de un diente
    assert problem.meshes == (("engranaje 1.1", "engranaje 1.2"),)


def test_timing_without_the_gear_train_or_a_direct_link_is_rejected(rig, ratio):
    train, axes = plan_input_train(rig, "right")  # sin timed: el par no es directo
    with pytest.raises(ValueError, match="red de engranajes"):
        build_layer_problem(rig, timing={0: ratio})
    with pytest.raises(ValueError, match="directo"):
        build_layer_problem(rig, train, axes, timing={0: ratio})


# --- de punta a punta ---------------------------------------------------------------------------


def test_the_layers_and_the_export_work_with_the_timed_pair(rig, ratio):
    train, axes = plan_input_train(rig, "right", timed=0)
    res = solve_rig_layers(
        rig, train, axes, n_steps=24, timing={0: ratio}, **fabrication_kwargs(SCALE)
    )
    assert res.ok and res.notes == ()
    exp = build_export(res, scale=SCALE, rig=rig)
    assert exp.problems == ()
    assert {"engranaje 1.1", "engranaje 1.2"} <= {p["name"] for p in exp.manifest["pieces"]}
    for a in exp.manifest["axles"]:
        assert a["key"] == "d"  # los engranajes quedan fijos a su eje igual que los redondos


def test_the_pipeline_exports_a_timed_mechanism(rig, tmp_path):
    speed = np.r_[np.full(40, 1.4), np.ones(40), np.full(40, 0.8)]  # un poco más rápido al inicio
    opts = ExportOptions(
        timed_mechanism=0, timed_speed=tuple(speed), timed_strength=0.4, walls=None
    )
    rep = export_rig(rig, tmp_path, opts)
    assert rep.error is None, rep.error
    assert rep.manifest["pieces"] and (tmp_path / "manifiesto.json").exists()


def test_the_pipeline_reports_a_correction_the_gears_cannot_make(rig, tmp_path):
    rep = export_rig(
        rig, tmp_path, ExportOptions(timed_mechanism=0, walls=None)
    )  # parejo: ~0,5-3,3
    assert rep.error is not None and "cociente" in rep.error
    # con una parte de la corrección sí se puede
    ok = export_rig(rig, tmp_path, ExportOptions(timed_mechanism=0, timed_strength=0.3, walls=None))
    assert ok.error is None


@pytest.mark.parametrize(
    "bad",
    [
        {"timed_mechanism": -1},
        {"timed_mechanism": 0, "input_side": None},
        {"timed_strength": 0.0},
        {"timed_strength": 1.5},
    ],
)
def test_the_timed_options_are_validated(bad):
    with pytest.raises(ValueError):
        ExportOptions(**bad)

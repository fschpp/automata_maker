from types import SimpleNamespace

from mechchar.export import buildable


def _results(*rms):
    return [SimpleNamespace(name=f"r{v}", rms=v) for v in rms]


def test_picks_the_lowest_error_that_has_layers(monkeypatch):
    monkeypatch.setattr(buildable, "layer_error", lambda rig, opts: None if rig.rms > 1 else "no")
    choice = buildable.choose_buildable(_results(3.0, 0.5, 2.0), lambda r: r)
    assert choice.buildable and choice.result.rms == 2.0
    assert [r.rms for r in choice.rejected] == [0.5]


def test_keeps_the_best_and_says_so_when_none_can_be_built(monkeypatch):
    monkeypatch.setattr(buildable, "layer_error", lambda rig, opts: "no")
    choice = buildable.choose_buildable(_results(2.0, 1.0), lambda r: r)
    assert not choice.buildable and choice.result.rms == 1.0


def test_a_rig_that_cannot_be_assembled_is_rejected(monkeypatch):
    monkeypatch.setattr(buildable, "layer_error", lambda rig, opts: None)

    def build(result):
        if result.rms < 1:
            raise ValueError("no arma")
        return result

    assert buildable.choose_buildable(_results(0.5, 2.0), build).result.rms == 2.0


def test_no_results():
    assert buildable.choose_buildable([], lambda r: r) is None

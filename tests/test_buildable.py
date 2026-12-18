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


# ---- search_buildable -----------------------------------------------------------------------


def _fit(rms, family="f", variant=0):
    return SimpleNamespace(name=f"{family}{rms}", rms=rms, family=family, variant=variant)


class _Spy:
    """``layer_error`` que anota qué ajustes se miraron; ``ok`` dice cuáles tienen capas."""

    def __init__(self, ok):
        self.ok = ok
        self.checked: list[float] = []

    def __call__(self, rig, options):
        self.checked.append(rig.rms)
        return None if self.ok(rig) else "no hay capas posibles"


def _first(*rms, ok):
    """El ``Choice`` que da ``choose_buildable`` sobre ajustes de esos errores."""
    return buildable.choose_buildable([_fit(v, family=f"f{v}") for v in rms], lambda r: r)


def test_search_leaves_a_buildable_best_alone_and_does_not_consume_the_candidates(monkeypatch):
    monkeypatch.setattr(buildable, "layer_error", _Spy(lambda r: True))
    first = _first(0.5, 2.0, ok=None)
    pulled = []

    def extra():
        pulled.append(1)
        yield _fit(0.1)

    out = buildable.search_buildable(first, extra(), lambda r: r)
    assert out is first and pulled == []


def test_search_with_no_first_choice_returns_none():
    assert buildable.search_buildable(None, [_fit(1.0)], lambda r: r) is None


def test_search_picks_the_lowest_error_buildable_among_the_extra_candidates(monkeypatch):
    # a (0.4) no tiene capas y b (3.0) sí: ya hay un fabricable, pero con mucho error
    monkeypatch.setattr(buildable, "layer_error", _Spy(lambda r: r.rms in (3.0, 1.4, 0.9, 0.5)))
    first = buildable.choose_buildable([_fit(0.4, "a"), _fit(3.0, "b")], lambda r: r)
    assert first.buildable and first.result.rms == 3.0
    extra = [_fit(0.7, "a"), _fit(1.4, "a"), _fit(0.9, "a"), _fit(0.5, "a"), _fit(2.0, "a")]
    out = buildable.search_buildable(first, extra, lambda r: r)
    assert out.buildable and out.result.rms == 0.5
    # solo se informan los descartados con menos error que el elegido (0,7 tiene más)
    assert [r.rms for r in out.rejected] == [0.4]


def test_search_skips_layers_for_candidates_that_cannot_improve_the_best(monkeypatch):
    spy = _Spy(lambda r: r.rms == 1.0)
    monkeypatch.setattr(buildable, "layer_error", spy)
    first = buildable.choose_buildable([_fit(0.4, "a"), _fit(3.0, "b")], lambda r: r)
    spy.checked.clear()
    # 1.0 se puede fabricar y es el mejor; 1.5 y 2.5 ya no lo pueden mejorar y no se miran
    out = buildable.search_buildable(
        first, [_fit(1.0, "a"), _fit(1.5, "a"), _fit(2.5, "a")], lambda r: r
    )
    assert out.result.rms == 1.0
    assert spy.checked == [1.0]


def test_search_ignores_a_candidate_that_repeats_a_known_minimum(monkeypatch):
    spy = _Spy(lambda r: False)
    monkeypatch.setattr(buildable, "layer_error", spy)
    first = buildable.choose_buildable([_fit(0.4, "a")], lambda r: r)
    spy.checked.clear()
    buildable.search_buildable(
        first, [_fit(0.4, "a"), _fit(0.40001, "a"), _fit(0.4, "b")], lambda r: r
    )
    assert spy.checked == [0.4]  # solo el de la otra familia; los otros dos son el mismo mínimo


def test_search_gives_back_the_first_choice_when_nothing_can_be_built(monkeypatch):
    monkeypatch.setattr(buildable, "layer_error", _Spy(lambda r: False))
    first = buildable.choose_buildable([_fit(0.4, "a"), _fit(3.0, "b")], lambda r: r)
    out = buildable.search_buildable(first, [_fit(0.5, "a"), _fit(0.6, "a")], lambda r: r)
    assert out is first and not out.buildable


def test_search_treats_a_rig_that_cannot_be_assembled_as_rejected(monkeypatch):
    monkeypatch.setattr(buildable, "layer_error", _Spy(lambda r: True))
    first = buildable.choose_buildable([_fit(3.0, "a")], lambda r: None)  # no arma: no fabricable

    def build(r):
        if r.rms < 1.0:
            raise ValueError("no arma")
        return r

    out = buildable.search_buildable(first, [_fit(0.5, "a"), _fit(1.5, "a")], build)
    assert out.buildable and out.result.rms == 1.5


def test_search_stops_asking_for_candidates_only_when_the_iterable_ends(monkeypatch):
    monkeypatch.setattr(buildable, "layer_error", _Spy(lambda r: r.rms >= 0.8))
    first = buildable.choose_buildable([_fit(0.4, "a")], lambda r: r)
    seen = []

    def extra():
        for v in (0.6, 1.2, 0.9):
            seen.append(v)
            yield _fit(v, "a")

    out = buildable.search_buildable(first, extra(), lambda r: r)
    assert seen == [0.6, 1.2, 0.9] and out.result.rms == 0.9


def test_search_ignores_a_candidate_that_repeats_another_extra_one(monkeypatch):
    spy = _Spy(lambda r: False)
    monkeypatch.setattr(buildable, "layer_error", spy)
    first = buildable.choose_buildable([_fit(0.4, "a")], lambda r: r)
    spy.checked.clear()
    buildable.search_buildable(first, [_fit(0.6, "a"), _fit(0.60001, "a")], lambda r: r)
    assert spy.checked == [0.6]

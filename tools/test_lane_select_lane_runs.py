"""A lane that runs its base lane through the registry takes the base lane's reach (lane shared-lanes-1, 2026-11-28).

The `<base>-score` and `<base>-methods` lanes (tools/identity_lanes/m_score.py, m_predict.py, m_transform.py) fit
by calling `LANES["kde"](ml, X, yc, yr, Xh)` and digest methods of the estimator the base lane returns. The seed
walk (`lane_select._code_names`) followed module-level FUNCTIONS only, `LANES` is a dict, so kde-score seeded no
door, loaded no family binding, and tools/release_families.py derive charged 64 such lanes `shared` (they recorded
on every change). The harness call graph and the fragment rule had the same gap the other way round: an edit to
`kde`'s body selected `kde` and not `kde-score`. Every test here fails on the code before the fix.

    python3 -m pytest tools/test_lane_select_lane_runs.py -q
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lane_select as ls                                        # noqa: E402


# ------------------------------------------------------------------ a miniature registry (this module's globals)

def _base_lane(ml):
    return ml.KernelDensity(bandwidth=0.5)


def _extension_lane(ml):
    est = LANES["base"](ml)
    return est.score(None)


def _computed_lane(ml, name="base"):
    return LANES[name](ml)


def _get_lane(ml):
    return LANES.get("base")(ml)


def _membership_lane(ml):
    return "base" in LANES


def _base_fit(name, ml):
    return LANES[name](ml)


def _memo_lane(ml):
    est = _base_fit("base", ml)
    return est.score(None)


def _memo_computed_lane(ml, name="base"):
    return _base_fit(name, ml)


LANES = {"base": _base_lane, "ext": _extension_lane, "computed": _computed_lane, "get": _get_lane,
         "member": _membership_lane, "memo": _memo_lane, "memo-computed": _memo_computed_lane}


def test_a_literal_registry_subscript_follows_the_base_lane():
    assert ls._lane_subscripts(_extension_lane) == frozenset({"base"})
    assert "KernelDensity" in ls._code_names(_extension_lane, globals())
    assert "KernelDensity" in ls._seed_names(_extension_lane, globals())


def test_a_registry_read_that_cannot_be_placed_follows_every_lane():
    """THE ARM THAT MUST WIDEN: a computed key or a `.get` can run any lane."""
    for fn in (_computed_lane, _get_lane):
        assert ls._lane_subscripts(fn) is None, fn.__name__
        assert "KernelDensity" in ls._code_names(fn, globals()), fn.__name__


def test_a_base_fit_call_follows_the_base_lane_it_names():
    """`_base_fit("base", ...)` (lane light-fixtures, 2026-12-02) reaches exactly what `LANES["base"]` reaches; the
    helper's own computed `LANES[name]` must not widen every caller to the whole registry."""
    assert ls._lane_subscripts(_memo_lane) == frozenset({"base"})
    assert "KernelDensity" in ls._code_names(_memo_lane, globals())
    assert ls._lane_subscripts(_memo_computed_lane) is None
    assert "KernelDensity" in ls._code_names(_memo_computed_lane, globals())


def test_a_membership_test_runs_no_lane():
    """THE EXACT ARM: `name in LANES` runs nothing, so it seeds nothing of the base lane."""
    assert ls._lane_subscripts(_membership_lane) == frozenset()
    assert "KernelDensity" not in ls._code_names(_membership_lane, globals())


# ------------------------------------------------------------------ the real harness

PAIRS = (("kde-score", "kde"), ("trees-voting-reg-methods", "trees-voting-reg"),
         ("x-prep-qda-methods", "x-prep-qda"), ("x-prep-label-encoder-inverse", "x-prep-label-encoder"))


def test_every_lane_that_runs_a_base_lane_seeds_at_least_what_the_base_lane_seeds():
    ib = ls.identity_break()
    runners = {n: fn for n, fn in ib.LANES.items() if ls._lane_subscripts(fn)}
    assert len(runners) >= 60, sorted(runners)           # the m_score / m_predict / m_transform extension lanes
    for ext, base in PAIRS:
        assert ls._lane_subscripts(ib.LANES[ext]) == frozenset({base}), ext
    for name, fn in sorted(runners.items()):
        own = ls._seed_names(fn, vars(ib))
        for base in ls._lane_subscripts(fn):
            missing = ls._seed_names(ib.LANES[base], vars(ib)) - own
            assert not missing, f"{name} runs {base} and does not seed {sorted(missing)[:6]}"


def test_a_lane_that_runs_a_base_lane_loads_its_family():
    import release_families as rf
    lanes = {n for pair in PAIRS for n in pair}
    loads = rf.lane_loads(lanes)
    for ext, base in PAIRS:
        assert set(loads[base]) <= set(loads[ext]), (ext, sorted(set(loads[base]) - set(loads[ext])))
    derived, _ = rf.derive(rf.load(), loads)
    for ext, base in PAIRS:
        assert derived[ext] != rf.SHARED, (ext, derived[ext])


def test_an_edit_to_a_base_lane_selects_the_lanes_that_run_it():
    runs = ls.lane_runs()
    # no lane reads the registry in a way that follows every lane (a computed key in a helper every lane calls
    # would hand each of them the whole registry: correct, and the end of every family split)
    widest = max(runs, key=lambda n: len(runs[n]))
    assert len(runs[widest]) < 8, (widest, len(runs[widest]))
    for ext, base in PAIRS:
        assert base in runs[ext], (ext, sorted(runs[ext]))
        assert ext in ls.with_lane_runners({base}), ext
    # a lane no other lane runs brings nobody with it
    assert ls.with_lane_runners({"kde-score"}) == {"kde-score"}
    every = ls.all_lanes()
    assert "trees-voting-reg-methods" in ls.fragment_lanes(os.path.join(ls.IDENTITY_FRAGMENTS, "trees.py"), None,
                                                           every)
    assert "x-prep-qda-methods" in ls.fragment_lanes(os.path.join(ls.IDENTITY_FRAGMENTS, "prep.py"), None, every)


if __name__ == "__main__":
    for _name, _fn in sorted(globals().items()):
        if _name.startswith("test_") and callable(_fn):
            _fn()
            print("ok", _name)

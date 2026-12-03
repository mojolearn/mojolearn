# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""tools/fast_only_modules.py: which Mojo modules no identical build can feel, and its two users (lane_select's
select, release_reuse's identical view). No device, no network, no compile."""
import os
import sys
import textwrap
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fast_only_modules as fom  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

DECISION = textwrap.dedent('''\
    # SPDX-License-Identifier: Apache-2.0
    """A fast-only decision module (it's a docstring, with "quotes")."""

    from std.sys.compile import is_defined
    from checks.mode_policy import FAST_BUILD
    from core.accelerator_target import TARGET_HAS_AMD_GPU, TARGET_HAS_APPLE_GPU, TARGET_HAS_NVIDIA_GPU

    #: the columns (a comment with an apostrophe: Andrew's)
    comptime XF_NVAMD = (
        FAST_BUILD
        and (TARGET_HAS_NVIDIA_GPU or TARGET_HAS_AMD_GPU)
        and not TARGET_HAS_APPLE_GPU
        and not is_defined["MOJOLEARN_COLUMN_CPU"]()
    )
    comptime XF_ONE = XF_NVAMD
    comptime XF_TWO: Bool = XF_ONE or XF_NVAMD
    comptime XF_THREE = FAST_BUILD and TARGET_HAS_AMD_GPU
    """A docstring after a constant."""
    ''')


def test_a_decision_module_is_proven():
    ok, why = fom.proof(DECISION)
    assert ok, why
    assert why.startswith("4 constant(s)")


def test_the_repository_decision_modules_are_proven_and_code_modules_are_not():
    for rel in ("core/classical_fast_nvamd.mojo", "core/neural_fast_nvamd.mojo", "gbdt/fast_pass_switches.mojo",
                "xtrees/fast_pass_switches.mojo", "ensemble/decisiontree/batched_levelalgo/fast_pass_switches.mojo"):
        ok, why = fom.proof((ROOT / rel).read_text())
        assert ok, (rel, why)
    # the predicate itself, a fast-only file with code, and a shared file stay in every closure
    for rel in ("checks/mode_policy.mojo", "spectral/impl/sparse/solver/detail/lanczos_fast_wave.mojo",
                "x_decomp/mcd_bgemm.mojo", "x_linear/device.mojo"):
        assert not fom.proof((ROOT / rel).read_text())[0], rel


def _unproven(text):
    ok, why = fom.proof(text)
    assert not ok, text
    return why


def test_it_fails_closed():
    head = DECISION.split("#: the columns")[0]
    # a constant that is not False when FAST_BUILD is False
    assert "not False" in _unproven(head + "comptime A = FAST_BUILD or TARGET_HAS_AMD_GPU\n")
    assert "not False" in _unproven(head + "comptime A = not FAST_BUILD\n")
    assert "not False" in _unproven(head + "comptime A = True\n")
    assert "not False" in _unproven(head + "comptime A = TARGET_HAS_AMD_GPU == TARGET_HAS_AMD_GPU\n")
    # an Int constant, a conditional value, a call, a body, a string, an import that brings code
    _unproven(head + "comptime W = 128\n")
    _unproven(head + "comptime W = 128 if FAST_BUILD else 64\n")
    _unproven(head + "comptime A = FAST_BUILD and probe()\n")
    _unproven(head + "comptime A = FAST_BUILD\n\ndef f() -> Int:\n    return 1\n")
    _unproven(head + 'comptime A = FAST_BUILD\ncomptime S = "x"\n')
    _unproven(head + "from x_linear.device import ridge\ncomptime A = FAST_BUILD\n")
    _unproven(head + "from checks.mode_policy import FAST_BUILD, CONTRACT_IDENTICAL\ncomptime A = FAST_BUILD\n")
    # FAST_BUILD bound anywhere but checks.mode_policy is unknown; rebinding a name is refused
    no_pred = head.replace("from checks.mode_policy import FAST_BUILD\n", "")
    assert "not False" in _unproven(no_pred + "comptime A = FAST_BUILD\n")
    assert "bound twice" in _unproven(head + "comptime FAST_BUILD = False\n")
    assert "bound twice" in _unproven(head + "comptime A = FAST_BUILD\ncomptime A = FAST_BUILD\n")
    # a module-scope comptime if, and a module with nothing to prove
    _unproven(head + "comptime if FAST_BUILD:\n    comptime A = FAST_BUILD\n")
    assert _unproven(head) == "no constant"


def test_an_edit_counts_only_when_both_sides_are_proven():
    edited = DECISION.replace("comptime XF_THREE = FAST_BUILD and TARGET_HAS_AMD_GPU",
                              "comptime XF_THREE = XF_NVAMD\ncomptime XF_FOUR = XF_NVAMD")
    assert fom.fast_only_change(DECISION, edited)
    # a new file, a deleted file or an unread old side: the ordinary rules
    assert fom.fast_only_change(None, edited) is None
    assert fom.fast_only_change(DECISION, None) is None
    # leaving the proven shape on either side
    code = DECISION + "\ndef f() -> Int:\n    return 1\n"
    assert fom.fast_only_change(code, DECISION) is None
    assert fom.fast_only_change(DECISION, code) is None
    opened = DECISION.replace("comptime XF_ONE = XF_NVAMD", "comptime XF_ONE = TARGET_HAS_AMD_GPU")
    assert fom.fast_only_change(DECISION, opened) is None


def test_lane_select_selects_no_lane_for_a_fast_only_edit():
    import lane_select as ls
    path, ref = "core/classical_fast_nvamd.mojo", "0000000000fast-only-test"
    old = (ROOT / path).read_text()
    new = old.replace("comptime CF_EIGH_TRIDIAG = CLASSICAL_FAST_NVAMD", "comptime CF_EIGH_TRIDIAG = False")
    assert new != old
    saved_read, saved_git = dict(ls._read.cache), dict(ls._GIT_SHOW)
    try:
        ls._GIT_SHOW[f"{ref}:{path}"] = old
        ls._read.cache[path] = new
        out = ls.select([path], ref=ref, sources={"lane_a": {path}})
    finally:
        ls._read.cache.clear()
        ls._read.cache.update(saved_read)
        ls._GIT_SHOW.clear()
        ls._GIT_SHOW.update(saved_git)
    assert out["lanes"] == []
    assert not out["unattributed"]
    assert "fast-only decision module" in out["reasons"][path]


FASTMOD = textwrap.dedent('''\
    from checks.mode_policy import FAST_BUILD
    from core.accelerator_target import TARGET_HAS_APPLE_GPU
    comptime CF_DEV = FAST_BUILD and not TARGET_HAS_APPLE_GPU


    def fast_mul(a: Int, b: Int) -> Int:
        return a * b
    ''')

SHARED_OLD = textwrap.dedent('''\
    from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL
    from core.accelerator_target import TARGET_HAS_APPLE_GPU
    from core.helpers import slow_mul, re_exported

    comptime GATE = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU


    def mul(a: Int, b: Int) -> Int:
        """Product."""
        comptime if TARGET_HAS_APPLE_GPU:
            return a + b
        elif is_gpu():
            return slow_mul(a, b)
        else:
            return a * b


    def sq(a: Int) -> Int:
        return slow_mul(a, a)


    def gated() -> Int:
        comptime if GATE:
            return 1
        return 0
    ''')

# the fast-4-classical shape: an import, a new head branch, an inserted elif, an `or` term on a gate, comments
SHARED_NEW = textwrap.dedent('''\
    from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST, NUMERIC_IDENTICAL
    from core.accelerator_target import TARGET_HAS_APPLE_GPU
    from core.helpers import slow_mul, re_exported
    from core.fastmod import CF_DEV, fast_mul

    # lane fast-x: NV/AMD fast too
    comptime GATE = (GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU) or CF_DEV


    def mul(a: Int, b: Int) -> Int:
        """Product."""
        comptime if TARGET_HAS_APPLE_GPU:
            return a + b
        elif CF_DEV and is_gpu():
            return fast_mul(a, b)
        elif is_gpu():
            return slow_mul(a, b)
        else:
            return a * b


    def sq(a: Int) -> Int:
        comptime if CF_DEV:
            return fast_mul(a, a)
        else:
            return slow_mul(a, a)


    def gated() -> Int:
        comptime if GATE:
            return 1
        return 0
    ''')


def _reader(files):
    return fom.dotted_text_reader(lambda rel: files.get(rel))


def _view(text, files):
    return fom.identical_view(text, fom.false_names_for(text, _reader(files)))


def test_the_identical_view_of_a_dispatch_only_edit_is_unchanged():
    files = {"core/fastmod.mojo": FASTMOD}
    old, new = _view(SHARED_OLD, files), _view(SHARED_NEW, files)
    assert old and new and old[0] == new[0]
    assert ("core.fastmod", "fast_mul", False) in new[2] and ("core.fastmod", "CF_DEV", True) in new[2]
    # the gate folds to False in identical (numeric facts + the CF term), so its branch goes in both views
    assert "return 1" not in new[0]
    # a pure re-export (imported, never used) is kept
    assert "re_exported" in new[0]


def test_a_real_identical_change_moves_the_view():
    files = {"core/fastmod.mojo": FASTMOD}
    base = _view(SHARED_NEW, files)[0]
    for edit in (("return a * b", "return b * a"), ("elif is_gpu():", "elif is_gpu() or True:"),
                 ("comptime if CF_DEV:\n        return fast_mul(a, a)", "comptime if not CF_DEV:\n        return fast_mul(a, a)")):
        changed = SHARED_NEW.replace(*edit)
        assert changed != SHARED_NEW, edit
        v = _view(changed, files)
        assert v is None or v[0] != base, edit
    # a fast term that is not proven False (the module is not FAST_BUILD-keyed) keeps the branch
    loose = {"core/fastmod.mojo": FASTMOD.replace("FAST_BUILD and not", "not")}
    assert _view(SHARED_NEW, loose)[0] != _view(SHARED_OLD, loose)[0]
    # a false name the file binds again is not taken as False
    rebound = SHARED_NEW.replace("def sq(a: Int) -> Int:", "def sq(a: Int, CF_DEV: Bool = True) -> Int:")
    assert _view(rebound, files)[0] != _view(SHARED_OLD.replace("def sq(a: Int) -> Int:",
                                                                "def sq(a: Int, CF_DEV: Bool = True) -> Int:"), files)[0]


def test_inertness():
    assert fom.inert_text(FASTMOD)
    assert not fom.inert_text(FASTMOD + "\nvar counter = 0\n")
    assert not fom.inert_text(FASTMOD + "\n@export\ndef f() -> Int:\n    return 1\n")
    assert not fom.inert_text(FASTMOD + "\ncomptime assert CF_DEV\n")


def _tree(root, shared, extra=None):
    files = {"bindings/build_x.sh": "mojo build -I . -I bindings bindings/entry_x.mojo -o x.so\n",
             "bindings/entry_x.mojo": "from core.shared import mul, sq, gated\n",
             "core/helpers.mojo": "def slow_mul(a: Int, b: Int) -> Int:\n    return a * b\n\n\ncomptime re_exported = 1\n",
             "core/fastmod.mojo": FASTMOD, "core/shared.mojo": shared,
             "checks/numerics.mojo": "comptime GLOBAL_NUMERIC_MODE = 1\ncomptime NUMERIC_FAST = 0\ncomptime NUMERIC_IDENTICAL = 1\n",
             "checks/mode_policy.mojo": "comptime FAST_BUILD = False\n",
             "core/accelerator_target.mojo": "comptime TARGET_HAS_APPLE_GPU = False\n"}
    files.update(extra or {})
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)


def test_release_reuse_identical_view_follows_the_identical_build(tmp_path):
    import bincache
    import release_reuse as rr

    def view_digest(root):
        rr._VIEW_MEMO.clear()
        rr._READERS.clear()
        info, rels = bincache.source_digest(root, str(root / "bindings/build_x.sh"), [])
        return info["digest"], rr.identical_view(root, "build_x.sh", rels, info["digest"])
    a, b, c, d = (tmp_path / n for n in "abcd")
    _tree(a, SHARED_OLD)
    _tree(b, SHARED_NEW)
    _tree(c, SHARED_NEW.replace("return a * b", "return b * a"))
    _tree(d, SHARED_NEW, {"bindings/entry_x.mojo": "from core.shared import mul, sq, gated, fast_mul\n"})
    full_a, view_a = view_digest(a)
    full_b, view_b = view_digest(b)
    assert full_a != full_b and view_a == view_b != full_b      # dispatch-only edit + new fast file: same view
    assert view_digest(c)[1] != view_b                          # an identical body changed
    full_d, view_d = view_digest(d)
    assert view_d == full_d                                     # fast_mul re-exported through core.shared: fail closed
    # a module left behind that is not inert: fail closed
    (b / "core" / "fastmod.mojo").write_text(FASTMOD + "\nvar counter = 0\n")
    full_b2, view_b2 = view_digest(b)
    assert view_b2 == full_b2


def test_only_identical_and_host_bindings_read_the_identical_view():
    import release_reuse as rr
    facts = dict(closures={"build_x.sh": dict(scope="closure", digest="a" * 64, identical_digest="b" * 64,
                                              sources=["core/fast.mojo"])},
                 builders={}, builder_views={}, image={"cuda": "img", "hip": "img"},
                 toolchain={rr.LINUX: {"packages": ["mojo"]}, rr.MACOS: {"packages": ["mojo"]}},
                 generators=None, generated_inputs={})

    class B:
        target, vendor, arch, name, script, host = rr.LINUX, "cuda", "sm_89", "_mojolearn_x", "build_x.sh", False

        def __init__(self, tier):
            self.tier = tier
            self.host = tier == "host"

        def flags(self):
            return {"numeric_mode": self.tier}

    assert rr.identity(B("identical"), facts)["closure"] == dict(scope="closure", digest="b" * 64, view="identical")
    assert rr.identity(B("host"), facts)["closure"]["digest"] == "b" * 64
    assert rr.identity(B("fast"), facts)["closure"] == dict(scope="closure", digest="a" * 64)
    # an older facts record without the view: the full digest
    del facts["closures"]["build_x.sh"]["identical_digest"]
    assert rr.identity(B("identical"), facts)["closure"] == dict(scope="closure", digest="a" * 64)

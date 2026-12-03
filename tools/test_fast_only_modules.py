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


def test_release_reuse_identical_view_leaves_out_only_proven_modules(tmp_path):
    import bincache
    import release_reuse as rr
    (tmp_path / "core").mkdir()
    (tmp_path / "core" / "fast.mojo").write_text(DECISION)
    (tmp_path / "core" / "shared.mojo").write_text("from core.fast import XF_ONE\ncomptime G = XF_ONE\n")
    rels = ["core/fast.mojo", "core/shared.mojo"]
    full = "f" * 64
    view = rr.identical_view(tmp_path, rels, full)
    assert view != full
    # a fast-only edit leaves the identical view alone
    (tmp_path / "core" / "fast.mojo").write_text(DECISION.replace("comptime XF_ONE = XF_NVAMD",
                                                                  "comptime XF_ONE = FAST_BUILD"))
    assert rr.identical_view(tmp_path, rels, "e" * 64) == view
    # a shared edit moves it
    (tmp_path / "core" / "shared.mojo").write_text("from core.fast import XF_ONE\ncomptime G = not XF_ONE\n")
    assert rr.identical_view(tmp_path, rels, full) != view
    # nothing proven: the closure's own digest, unchanged (fail closed)
    (tmp_path / "core" / "fast.mojo").write_text(DECISION + "\ndef f() -> Int:\n    return 1\n")
    assert rr.identical_view(tmp_path, rels, full) == full
    assert bincache.sha256_file(tmp_path / "core" / "fast.mojo")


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

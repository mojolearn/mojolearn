# SPDX-License-Identifier: Apache-2.0
"""tools/ops/verdict_table.py, THE EVIDENCE TABLE (lane w26-evidence, 2026-12-12): the keys of every row, the plan that
carries what did not change and runs the rest, the update that records only what really ran, the repository copy written
only all green for one sha, the release gate over it, and tools/cpu_central.sh check <sha> main. No compiler, no box:
a git tree in tmp and fetched-run directories built here."""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "ops")]


def _load(name: str, rel: str):
    mod = importlib.import_module(name)   # (never a second copy: test_check_tiers.py says why)
    assert Path(mod.__file__).resolve() == ROOT / rel
    return mod


ncr = _load("native_checks_report", "tools/ops/native_checks_report.py")
VT = _load("verdict_table", "tools/ops/verdict_table.py")
CT = VT.CT

SHA = "abcdef0123" + "4" * 30
OLD = "0" * 40
HEAD = "# SPDX-License-Identifier: Apache-2.0\n# native-check: cpu\n"
FLAGS = ["-j", "1", "-D", "MOJOLEARN_NUMERIC_IDENTICAL=1"]
ENV = {"PATH": os.environ.get("PATH", "")}
UNITS = {"cluster": "u-cluster", "linear": "u-linear"}


def _git(root: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(root), *args], check=True, capture_output=True, text=True,
                          env=dict(os.environ, GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t",
                                   GIT_COMMITTER_EMAIL="t@t")).stdout.strip()


def _tree(root: Path, extra: dict | None = None) -> str:
    """Checks ta (core-compiled) and tl (linked), adapter files, a compiler stub; committed. The sha."""
    files = {"src/checks/__init__.mojo": "", "src/checks/native_tests/__init__.mojo": "", "src/core/__init__.mojo": "",
             "src/core/a.mojo": "def a() -> Int:\n    return 1\n", "src/mojo_api/__init__.mojo": "def api() -> Int:\n    return 2\n",
             "src/checks/native_tests/ta.mojo": HEAD + "from core.a import a\n",
             "tests/native/tl.mojo": HEAD + "from mojo_api import api\n",
             "go/mojolearn/x.go": "package mojolearn\n", "julia/src/x.jl": "# julia\n",
             "src/capi/tests/smoke.c": "/* the C runner */\n", "src/capi/mojolearn_api.json": "{}\n",
             "tools/ops/adapter_templates/go_template.py": "# go\n",
             "tools/ops/adapter_templates/julia_template.py": "# julia\n",
             "tools/ops/capi_units.json": json.dumps({"units": [{"unit": u} for u in sorted(UNITS)]})}
    files.update(extra or {})
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    mojo = root / ".pixi/envs/default/bin/mojo"
    mojo.parent.mkdir(parents=True, exist_ok=True)
    mojo.write_text("#!/bin/sh\necho 'Mojo 1.2.0 (test)'\n")
    mojo.chmod(0o755)
    (root / ".gitignore").write_text(".pixi/\n")
    if not (root / ".git").exists():
        _git(root, "init", "-q")
    _git(root, "add", "-A")
    _git(root, "commit", "-q", "-m", "tree")
    return _git(root, "rev-parse", "HEAD")


def _keys(root: Path, sha: str, units=UNITS) -> list:
    return VT.compute_keys(root.resolve(), sha, ["ta", "tl"], FLAGS, "900", CT.ADAPTERS, dict(units), ENV)


# ---- 1. the keys: what decides each row's answer ---------------------------------------------------------------------

def test_every_row_has_a_key_that_moves_only_with_its_own_inputs(tmp_path):
    root = tmp_path / "r"
    s1 = _tree(root)
    k1 = {(k, n): key for k, n, key, _ in _keys(root, s1)}
    assert set(k1) == ({("native", "ta"), ("native", "tl"), ("verify", "cpu/cluster"), ("verify", "cpu/linear")}
                       | {("adapter", a) for a in CT.ADAPTERS})
    assert VT.NO_KEY not in k1.values()   # the linked check tl is keyed (with the library key)
    # an adapter file moves that adapter only; its template too; another adapter's template never (edits accumulate)
    # (2026-12-14: the adapter row is the one replay, the C program's; a language adapter's file, the Mojo adapter's
    # included, and its template move its forms key only, VT.forms_key, never a row here)
    edits = {"src/mojo_api/x.mojo": "# edited\n", "go/mojolearn/x.go": "package mojolearn // edited\n"}
    s2 = _tree(root, edits)
    k2 = {(k, n): key for k, n, key, _ in _keys(root, s2)}
    assert [r for r in k1 if k1[r] != k2[r]] == []
    edits["tools/ops/adapter_templates/mojo_template.py"] = "# mojo edited\n"
    edits["tools/ops/adapter_templates/julia_template.py"] = "# julia edited\n"
    s3 = _tree(root, edits)
    k3 = {(k, n): key for k, n, key, _ in _keys(root, s3)}
    assert [r for r in k2 if k2[r] != k3[r]] == []
    # a shared adapter input moves every adapter and nothing native
    edits["src/capi/mojolearn_api.json"] = '{"x": 1}\n'
    s4 = _tree(root, edits)
    k4 = {(k, n): key for k, n, key, _ in _keys(root, s4)}
    assert sorted(n for (k, n) in k3 if k3[(k, n)] != k4[(k, n)]) == sorted(CT.ADAPTERS)
    assert k3[("native", "ta")] == k4[("native", "ta")] and k3[("native", "tl")] == k4[("native", "tl")]
    # one unit's key moves its verify row, the linked check and every adapter (the library key), never ta
    k5 = {(k, n): key for k, n, key, _ in _keys(root, s4, dict(UNITS, cluster="u-cluster-2"))}
    moved = {r for r in k4 if k4[r] != k5[r]}
    assert ("verify", "cpu/cluster") in moved and ("verify", "cpu/linear") not in moved
    assert ("native", "tl") in moved and ("native", "ta") not in moved and ("adapter", "c") in moved
    # the C runner's files move every verify row
    edits["src/capi/tests/smoke.c"] = "/* edited */\n"
    s6 = _tree(root, edits)
    k6 = {(k, n): key for k, n, key, _ in _keys(root, s6)}
    assert {n for (k, n) in k4 if k == "verify" and k4[(k, n)] != k6[(k, n)]} == {"cpu/cluster", "cpu/linear"}
    # lane w1113: the replay's case data beside it (an edit of any family's schema writes conformance.cases again) moves the
    # replay's row and no verify row; a file of a kind the key does not know moves them
    for rel in ("src/capi/tests/conformance.cases", "src/capi/tests/member_cases_x.json",
                "src/capi/tests/stand_in/canned.json", "src/capi/tests/cross_language/c.c"):
        assert VT.C_CASE_DATA.fullmatch(rel) and VT.runner_blobs({rel: "1"}) == {}, rel
    for rel in ("src/capi/tests/capi_smoke.c", "src/capi/tests/smoke_verify.h", "src/capi/tests/conformance_load.h",
                "src/capi/tests/verify_smoke_lanes.txt", "src/capi/tests/words.bin", "src/capi/tests/more/x.json",
                "tools/ops/capi_smoke.sh"):
        assert VT.runner_blobs({rel: "1"}) == {rel: "1"}, rel
    cases = dict(edits, **{"src/capi/tests/conformance.cases": "# schema_hash 2 function_schema_hash 2\n"})
    kc = {(k, n): key for k, n, key, _ in _keys(root, _tree(root, cases))}
    moved = {r for r in k6 if k6[r] != kc[r]}
    assert ("adapter", "c") in moved and {kind for kind, _name in moved} == {"adapter"}
    # what RUNS the adapters (their scheduler, the toolchain installs) moves no key (lane w32-tools-audit)
    for rel in VT.ADAPTER_MACHINERY:
        edits[rel] = "# edited\n"
    s7 = _tree(root, edits)
    k7 = {(k, n): key for k, n, key, _ in _keys(root, s7)}
    assert kc == k7   # (against the tree just before: `_tree` adds files and takes none away, the cases of `kc` included)


def test_a_stack_units_edit_moves_the_verify_rows_of_the_units_reaching_it(tmp_path):
    """lane w80-verify-stack-keys (audit w60a-verify-units): a stack unit (linalg: no lane of its own) is called by
    cluster through a seam. Its edit moves its own unit key only; cluster's verify row must go stale with it, linear's
    not, and a unit that reaches none keeps the key it had before the reach was keyed."""
    root = tmp_path / "r"
    sha = _tree(root)
    units = dict(UNITS, linalg="u-linalg")
    reach = {"cluster": ["linalg"], "linear": [], "linalg": []}

    def verify(units_now, reach_now):
        rows = VT.compute_keys(root.resolve(), sha, ["ta"], FLAGS, "900", ("c",), dict(units_now), ENV,
                               reach=reach_now)
        return {n: key for k, n, key, _ in rows if k == "verify"}
    k1 = verify(units, reach)
    k2 = verify(dict(units, linalg="u-linalg-2"), reach)
    assert sorted(n for n in k1 if k1[n] != k2[n]) == ["cpu/cluster", "cpu/linalg"]
    # without the reach (the hole): the stack unit's edit leaves cluster's row carried at its old key
    k3, k4 = verify(units, None), verify(dict(units, linalg="u-linalg-2"), None)
    assert sorted(n for n in k3 if k3[n] != k4[n]) == ["cpu/linalg"]
    # a unit reaching none is keyed as before; a unit reaching one is not
    assert k1["cpu/linear"] == k3["cpu/linear"] and k1["cpu/cluster"] != k3["cpu/cluster"]
    # a reached name that is no unit adds nothing
    assert verify(units, {"cluster": ["nosuch"]})["cpu/cluster"] == k3["cpu/cluster"]


def test_a_reached_units_verify_edit_moves_no_other_row(tmp_path):
    """lane w591 (AGENTS.md part 5 "Compilation and verification are untangled"): with the library build keys known, a
    row's seam reach is keyed by the reached units' BUILD keys. A verify-only edit of the reached unit (a test added to
    linalg: its verify key moves, its build key does not) re-runs linalg's row only; a code edit of it (its build key
    moves) re-runs cluster's row too."""
    root = tmp_path / "r"
    sha = _tree(root)
    units = dict(UNITS, linalg="u-linalg")
    build = {"front": "b-front", "cluster": "b-cluster", "linear": "b-linear", "linalg": "b-linalg"}
    reach = {"cluster": ["linalg"], "linear": [], "linalg": []}

    def verify(units_now, build_now):
        rows = VT.compute_keys(root.resolve(), sha, ["ta"], FLAGS, "900", ("c",), dict(units_now), ENV,
                               build=dict(build_now), reach=reach)
        return {n: key for k, n, key, _ in rows if k == "verify"}
    k1 = verify(units, build)
    k2 = verify(dict(units, linalg="u-linalg-test-added"), build)
    assert sorted(n for n in k1 if k1[n] != k2[n]) == ["cpu/linalg"]
    k3 = verify(dict(units, linalg="u-linalg-code"), dict(build, linalg="b-linalg-code"))
    assert sorted(n for n in k1 if k1[n] != k3[n]) == ["cpu/cluster", "cpu/linalg"]


def test_a_reached_unit_is_keyed_by_its_product_key(tmp_path):
    """lane w1113: every unit reaches the evidence unit, whose library compiles the word of the whole schema: its build key
    moves with any family's schema and its product key (capi_split.verify_keys, which leaves the word out under its proof)
    does not. Given the product keys, a build key moved alone moves no row; the reached unit's code moves the caller's."""
    root = tmp_path / "r"
    sha = _tree(root)
    units = dict(UNITS, evidence="u-evidence")
    build = {"front": "b-front", "cluster": "b-cluster", "linear": "b-linear", "evidence": "b-evidence"}
    product = {"cluster": "p-cluster", "linear": "p-linear", "evidence": "p-evidence"}
    reach = {"cluster": ["evidence"], "linear": ["evidence"], "evidence": []}

    def verify(build_now, product_now):
        rows = VT.compute_keys(root.resolve(), sha, ["ta"], FLAGS, "900", ("c",), dict(units), ENV,
                               build=dict(build_now), reach=reach, product=product_now)
        return {n: key for k, n, key, _ in rows if k == "verify"}
    k1 = verify(build, product)
    assert verify(dict(build, front="b-front-word", evidence="b-evidence-word"), product) == k1
    k2 = verify(build, dict(product, evidence="p-evidence-code"))
    assert sorted(n for n in k1 if k1[n] != k2[n]) == ["cpu/cluster", "cpu/linear"]
    # the command gives them, from the verify keys it computed
    text = (ROOT / "tools/ops/verdict_table.py").read_text()
    assert 'product={u: v["product_key"] for u, v in facts.items()})' in text


def test_the_verify_part_of_the_c_runner_reads_no_case():
    """lane w1113: why the case data is in no verify row's key. src/capi/tests/conformance_load.h loads the case file into
    tables that all begin MOJOLEARN_CONFORMANCE, and the code of smoke_verify.h names none, no loader's function and no
    case file. A name it comes to read is found here."""
    loader = (ROOT / "src/capi/tests/conformance_load.h").read_text()
    tables = [line for line in loader.splitlines() if line.startswith("static ") and line.endswith(";")]
    assert len(tables) >= 9 and all("MOJOLEARN_CONFORMANCE" in line for line in tables), tables
    code = re.sub(r"/\*[\s\S]*?\*/", "", (ROOT / "src/capi/tests/smoke_verify.h").read_text())
    assert "conformance" not in code.lower() and "MOJOLEARN_CASES" not in code and "cr_" not in code


def test_the_rest_of_a_verify_row_holds_every_way_its_tests_read_data(tmp_path):
    """audit w1111a: `verify_rest` (what the built-bytes key and the opened-libraries key hold beside the libraries) over a
    commit's index, tables and packaged files: each way a test reads data moves the units that read it, as the verify row
    keys do (tools/tests/test_release_changed.py holds capi_split.verify_keys to the same)."""
    from test_verify_data import _models  # (this directory: pytest puts it on the path) its index and tables writer
    models = "python_capi/mojolearn_capi/models"
    tests = {"cluster": [("KMeans", 0), ("MiniBatchKMeans", 1)], "linear": [("Ridge", 0)], "trees": [("Forest", 2)]}
    fixtures = [("shared", 1.0), ("counts", 2.0), ("fields", 3.0), ("spare", 4.0)]
    root = tmp_path / "r"
    (root / models).mkdir(parents=True)

    def rest(files=(), which=None, **more):
        changed = [(name, 9.0 if k == which else x) for k, (name, x) in enumerate(fixtures)]
        _models(root / models, tests, changed, twins={"Ridge": "Forest"}, **more)
        sha = _tree(root, {f"{models}/{rel}": text for rel, text in dict(files).items()})
        blobs = VT.tree_blobs(root, sha)
        return {u: VT.verify_rest(blobs, u, repo=root, sha=sha) for u in tests}
    before = rest()

    def moved(**change):
        now = rest(**change)
        return [u for u in tests if now[u] != before[u]]
    assert moved(which=0) == ["cluster", "linear"] and moved(which=1) == ["cluster"]
    assert moved(which=2) == ["linear", "trees"]                   # linear's test is compared with trees'
    assert moved(which=3) == list(tests)                           # no test names it
    assert moved(carried={"Forest": "a file's bytes"}) == ["linear", "trees"]
    assert moved(references={"Ridge": "a" * 64}) == ["linear"]
    assert moved() == []
    assert moved(files={"X-NOTICE.txt": "a licence notice\n"}) == []
    assert moved(files={"tokenizer/vocab.json": "{}\n"}) == list(tests)


def test_a_verify_row_keyed_in_the_old_form_runs(tmp_path):
    """audit w1111a: a passed row whose key, built-bytes key and opened-libraries key were made of the old form's parts is
    carried by none of the three, whatever the libraries' bytes."""
    libs = {"front": "f1", "linear": "l1"}
    old, new = (VT.bytes_spec(["front", "linear"], VT.key_of({"part": form})) for form in ("old", "new"))
    unit = ("verify", "cpu/linear")
    table = tmp_path / "table"
    run = _run(tmp_path / "run", {"c": "green (40s; cases all)"}, {}, _unit_lines("linear", opened="front,linear"))
    VT.update(table, {unit: "K-old", ("adapter", "c"): "KC"}, run, OLD, "job1", "linear", specs={unit: old}, libraries=libs,
              bytes_now={unit: "0" * 64})
    _, rows = VT.read_table(table)
    assert rows[unit]["verdict"] == "passed"

    def runs(key, cell, built):
        return VT.plan({unit: key}, rows, table, adapters=set(), units=True, bytes_now={unit: built},
                       opened=VT.opened_same(table, {unit: cell}, libs))[0]["verify"]
    assert runs("K-new", new, "1" * 64) == ["linear"]
    # (each of the three equal carries it: the row above ran because none was)
    assert runs("K-old", new, "1" * 64) == runs("K-new", new, "0" * 64) == runs("K-new", old, "1" * 64) == []


def _tables(counts: dict) -> dict:
    """The verify index with COUNTS lanes in each unit's table (lane w591: the data file beside the packaged models,
    tools/ops/verify_data.py; was src/core/verify_table_<unit>.mojo) as a tree file. Give every unit at once: the index
    is one file."""
    VD = _load("verify_data", "tools/ops/verify_data.py")
    units = list(counts)
    names, places = [], ""
    for t, u in enumerate(units):
        for k in range(counts[u]):
            names.append(f"{u}.lane{k}")
            places += "%02d%05d" % (t, k)
    n = len(names)
    data = VD.encode("index", "index", [
        ("schema", "1"), ("layout", "1"), ("lanes", str(n)), ("estimators", str(n)), ("names", "\n".join(names)),
        ("tables", "\n".join(units)), ("library", "\n".join(units)), ("places", places), ("references", "-" * 64 * n),
        ("families", "---" * n), ("owners", "-----" * n), ("quick", "0" * n),
        ("table_sha", "\n".join(f"{u} {'0' * 64}" for u in units)), ("fixture_count", "0")])
    return {"python_capi/mojolearn_capi/models/verify_index.rows": data.decode()}


def test_main_and_affected_keys_hold_the_verify_smoke_and_no_unit_row_the_release_every_unit(tmp_path):
    """lane w99-verify-release-only (VERIFICATION IS RECORDED ONCE, AT THE RELEASE): a main or affected keys file has
    no `verify cpu/<unit>` row and one `verify-smoke cpu` row, of the unit with the fewest lanes among those with any
    (a unit with no lane, `evidence`, is never the smoke); the release's has every unit's row and no smoke. The smoke's
    key moves with its unit's key and the C runner's files, never with another unit's."""
    root = tmp_path / "r"
    edits = _tables({"cluster": 7, "linear": 3, "evidence": 0})
    sha = _tree(root, edits)
    units = dict(UNITS, evidence="u-evidence")
    assert VT.smoke_unit(root, units) == ("linear", 3)

    def verify_rows(tier, units_now=units, at=sha):
        rows = VT.compute_keys(root.resolve(), at, ["ta"], FLAGS, "900", ("c",), dict(units_now), ENV, tier=tier)
        return {(k, n): (key, note) for k, n, key, note in rows if k.startswith("verify")}
    for tier in ("main", "affected"):
        got = verify_rows(tier)
        assert list(got) == [VT.SMOKE], tier
        assert got[VT.SMOKE][0] != VT.NO_KEY and got[VT.SMOKE][1] == "smoke unit linear (3 lanes)"
        assert VT.smoke_of({VT.SMOKE: got[VT.SMOKE][1]}) == "linear"
    assert sorted(verify_rows("release")) == [("verify", "cpu/cluster"), ("verify", "cpu/evidence"),
                                              ("verify", "cpu/linear")]
    k1 = verify_rows("main")[VT.SMOKE][0]
    assert verify_rows("main", dict(units, cluster="u-cluster-2"))[VT.SMOKE][0] == k1        # another unit's code
    assert verify_rows("main", dict(units, linear="u-linear-2"))[VT.SMOKE][0] != k1          # its unit's code
    edits["src/capi/tests/smoke.c"] = "/* the C runner, edited */\n"
    s2 = _tree(root, edits)
    assert verify_rows("main", at=s2)[VT.SMOKE][0] != k1                                     # the C runner's files
    # another unit becomes the smallest: the smoke moves to it, and so does its key
    edits.update(_tables({"cluster": 7, "linear": 9, "evidence": 0}))
    s3 = _tree(root, edits)
    got = verify_rows("main", at=s3)
    assert got[VT.SMOKE][1] == "smoke unit cluster (7 lanes)"
    # no unit with a lane: the smoke has no key, and the merge gate's write will name it
    bare = tmp_path / "bare"
    s4 = _tree(bare)
    rows = VT.compute_keys(bare.resolve(), s4, ["ta"], FLAGS, "900", ("c",), dict(UNITS), ENV, tier="main")
    assert [(k, n, key) for k, n, key, _ in rows if k.startswith("verify")] == [(*VT.SMOKE, VT.NO_KEY)]


def test_the_smoke_is_the_smallest_unit_with_a_recorded_reference(tmp_path):
    """audit w99a-verify-release-only (THE SMOKE'S UNIT): a unit whose lanes are all owed never compares a digest with
    a reference, so the smoke is the smallest unit HAVING a recorded reference (src/core/verify_references/<unit>.json),
    the smallest unit with a lane only when none has one; a references file with no digest counts as none. The smoke's
    key moves when a reference recorded elsewhere moves the smoke to another unit."""
    root = tmp_path / "r"

    def refs(n):
        return json.dumps({"unit": "x", "lanes": {f"estimator:E{i}": "ab" * 32 for i in range(n)}})
    edits = {**_tables({"cluster": 7, "linear": 3, "linalg": 0}),
             "src/core/verify_references/linear.json": refs(0), "src/core/verify_references/linalg.json": refs(2)}
    sha = _tree(root, edits)
    units = dict(UNITS, linalg="u-linalg")
    assert VT.reference_counts(root, units) == {"linear": 0, "linalg": 2}
    assert VT.smoke_unit(root, units) == ("linear", 3)        # no unit with a lane has a reference: the smallest

    def smoke_row(at):   # (key, note) of the smoke at AT (the lane and reference counts are read in the checkout)
        rows = VT.compute_keys(root.resolve(), at, ["ta"], FLAGS, "900", ("c",), dict(units), ENV, tier="main")
        return next((key, note) for kind, n, key, note in rows if (kind, n) == VT.SMOKE)
    before = smoke_row(sha)
    assert before[1] == "smoke unit linear (3 lanes)"
    edits["src/core/verify_references/cluster.json"] = refs(1)
    s2 = _tree(root, edits)
    assert VT.smoke_unit(root, units) == ("cluster", 7)       # the smallest with a reference, not the smallest
    after = smoke_row(s2)
    assert after[1] == "smoke unit cluster (7 lanes)" and after[0] != before[0]
    edits["src/core/verify_references/linear.json"] = refs(1)
    _tree(root, edits)
    assert VT.smoke_unit(root, units) == ("linear", 3)        # the smaller unit gets a reference: the smoke moves back


def test_an_opt_in_unit_is_never_the_smoke(tmp_path):
    """lane w955 (tools/ops/opt_in_units.py): an opt-in unit's table is the few tests that ask for one parameter value,
    often the smallest of all; the smoke stays a unit whose tests run its own code."""
    root = tmp_path / "r"
    refs = json.dumps({"unit": "x", "lanes": {"estimator:E": "ab" * 32}})
    edits = {**_tables({"cluster": 7, "linear": 3, "tiny": 1}),
             **{f"src/core/verify_references/{u}.json": refs for u in ("cluster", "linear", "tiny")}}
    _tree(root, edits)
    units = dict(UNITS, tiny="u-tiny")
    assert VT.smoke_unit(root, units) == ("tiny", 1)
    m = {"front": {"overlay": {"x/seam_t.mojo": "split/x/seam_t.mojo"}},
         "units": [{"unit": u} for u in sorted(UNITS)]
         + [{"unit": "tiny", "opt_in": {"seam": "x/seam_t.mojo", "param": "fmt", "value": "small"}}]}
    _tree(root, {**edits, "tools/ops/capi_units.json": json.dumps(m)})
    assert VT.smoke_unit(root, units) == ("linear", 3)


def test_a_key_that_cannot_be_computed_is_named_never_dropped(tmp_path):
    root = tmp_path / "r"
    sha = _tree(root)
    rows = VT.compute_keys(root.resolve(), sha, ["ta", "nosuch"], FLAGS, "900", ("c",), dict(UNITS),
                           {"PATH": "", "MOJOLEARN_SABOTAGE": "1"})   # a fault in the environment: no native key
    assert [(k, n, key) for k, n, key, _ in rows if k == "native"] == [("native", "ta", "-"), ("native", "nosuch", "-")]


# ---- 3. the plan: carried or really run ------------------------------------------------------------------------------

def _row(kind, name, key, verdict="passed", sha=OLD, seconds="10", detail="", log=""):
    return dict(kind=kind, name=name, verdict=verdict, key=key, ran_sha=sha, ran_date="2026-12-01", job="cpuchk-old",
                seconds=seconds, log=log, detail=detail)


def _write_keys(path: Path, keys: dict, sha=SHA, tier="main", notes=None):
    VT.write_keys(path, sha, tier, [(k, n, key, (notes or {}).get((k, n), "")) for (k, n), key in sorted(keys.items())])


def _keyset():
    keys = {("native", "ta"): "K-ta", ("native", "tb"): "K-tb", ("native", "tl"): "K-tl",
            ("verify", "cpu/cluster"): "K-vc", ("verify", "cpu/linear"): "K-vl"}
    keys.update({("adapter", a): "K-" + a for a in CT.ADAPTERS})
    return keys


def _table(tmp_path: Path) -> Path:
    """A box table holding ta (passed, same key), tb (failed, same key), tl (stale key), no adapter row (the C replay
    missing), verify cluster at its key, linear stale."""
    table = tmp_path / "table"
    rows = {("native", "ta"): _row("native", "ta", "K-ta", log="logs/native/ta.log"),
            ("native", "tb"): _row("native", "tb", "K-tb", "failed", detail="FAIL [ 0.1 ] test_x",
                                   log="logs/native/tb.log"),
            ("native", "tl"): _row("native", "tl", "K-old", log="logs/native/tl.log"),
            ("verify", "cpu/cluster"): _row("verify", "cpu/cluster", "K-vc"),
            ("verify", "cpu/linear"): _row("verify", "cpu/linear", "K-old")}
    rows.update({("adapter", a): _row("adapter", a, "K-" + a, detail="(3s; cases all)", seconds="300")
                 for a in CT.ADAPTERS if a != "c"})
    VT.write_table(table, rows, sha=OLD, job="cpuchk-old")
    for n, rc in (("ta", 0), ("tb", 1), ("tl", 0)):
        (table / "logs/native").mkdir(parents=True, exist_ok=True)
        (table / f"logs/native/{n}.txt").write_text(f"check: {n}\nrc: {rc}\nseconds: 10\n--- first error ---\n"
                                                    f"{'FAIL [ 0.1 ] test_x' if rc else ''}\n")
        (table / f"logs/native/{n}.log").write_text(f"log of {n}\n")
    return table


def test_the_plan_carries_unchanged_keys_and_runs_only_stale_or_missing_rows(tmp_path, capsys):
    table = _table(tmp_path)
    keys = tmp_path / "keys.tsv"
    _write_keys(keys, _keyset(), notes={("native", "tb"): "tree-hash fallback: core/x.mojo: import gone.module"})
    (tmp_path / "planned.txt").write_text("ta\ntb\ntl\n")
    out, results = tmp_path / "ev", tmp_path / "native/results"
    assert VT.main(["plan", "--keys", str(keys), "--table", str(table), "--out", str(out), "--native",
                    str(tmp_path / "planned.txt"), "--adapters", "all", "--units", "all", "--results", str(results),
                    "--cores", "4"]) == 0
    printed = capsys.readouterr().out
    # tl's key moved; tb FAILED at the same key and runs again (lane w32-tools-audit: no key holds the tooling, so a
    # machinery fix must be able to turn a red row green); ta carried
    assert (out / "run-native.txt").read_text() == "tb\ntl\n"
    # the C replay is missing and verify linear stale: the C runner runs (its log is the verify's too)
    assert (out / "run-adapters.txt").read_text().strip() == "c"
    assert (out / "run-units.txt").read_text().strip() == "linear"
    # (no run-forms.txt: the forms run on the laptop, never on a rented box; lane w131-tools-off-box)
    assert not (out / "run-forms.txt").exists()
    # (2026-12-14: the C replay is the one adapter row and is missing here, so it runs as missing, not for the verify
    # lanes; the missing Mojo replay beside a carried C replay, which counted both, went with the Mojo replay)
    assert "EVIDENCE PLAN: 4 rows really run (2 stale, 1 missing, 1 failed before), 2 carried;" in printed
    assert "estimated time of the runs about" in printed and "(no compile in it: the PLAN lines" in printed
    assert "EVIDENCE tree-hash fallbacks: 1 (native tb: core/x.mojo" in printed
    # the estimate holds the last run times of the two checks that run and no compile (lane w976: 90 s a check was
    # counted here and again by the compile plan)
    assert "EVIDENCE seconds %d" % VT.estimate({"native": ["tb", "tl"], "adapter": ["c"], "verify": []},
                                               VT.read_table(table)[1], 4) in printed
    assert VT.estimate({"native": ["tb", "tl"], "adapter": [], "verify": []}, {}, 4) == 2 * 120 // 4
    # a carried check's result is its stored run's, marked reused with that sha; a failed one is not carried
    r = ncr.parse_result(results / "ta.txt")
    assert r["rc"] == 0 and r["reused"].startswith(OLD)
    assert not (results / "tb.txt").exists() and not (out / "carried-red.txt").exists()
    # --all (check <sha> release --all) carries nothing
    assert VT.main(["plan", "--keys", str(keys), "--table", str(table), "--out", str(tmp_path / "all"), "--native",
                    str(tmp_path / "planned.txt"), "--units", "all", "--all"]) == 0
    assert (tmp_path / "all/run-native.txt").read_text() == "ta\ntb\ntl\n"
    assert (tmp_path / "all/run-adapters.txt").read_text().strip() == ",".join(CT.ADAPTERS)
    # the C replay passed at its key: a stale verify unit still makes it run (its log is the verify's), counted for the
    # verify lanes and not carried
    _, rows = VT.read_table(table)
    rows[("adapter", "c")] = _row("adapter", "c", "K-c", detail="(3s; cases all)", seconds="300")
    VT.write_table(table, rows, sha=OLD, job="cpuchk-old")
    out = tmp_path / "ev-c"
    assert VT.main(["plan", "--keys", str(keys), "--table", str(table), "--out", str(out), "--native",
                    str(tmp_path / "planned.txt"), "--adapters", "all", "--units", "all", "--cores", "4"]) == 0
    printed = capsys.readouterr().out
    assert (out / "run-adapters.txt").read_text().strip() == "c" and "adapter c" not in (out / "carried.txt").read_text()
    assert ("EVIDENCE PLAN: 4 rows really run (2 stale, 0 missing, 1 failed before, 1 for the verify lanes), "
            "2 carried;") in printed


def test_an_owed_verify_unit_or_an_unknown_verdict_is_never_carried(tmp_path):
    """lane w46-plan: the release's writer and gate refuse an owed verify row, so the release tier runs an owed unit
    under its strict verify instead of carrying it. Lane w99-verify-release-only: only a release keys file holds verify
    units, so no tier carries an owed one (the main tier's carry went with its unit rows). A row of any verdict but
    passed (a blank cell) is never carried."""
    table = _table(tmp_path)
    _, rows = VT.read_table(table)
    rows[("verify", "cpu/cluster")]["verdict"] = "owed"
    rows[("native", "ta")]["verdict"] = ""
    VT.write_table(table, rows, sha=OLD, job="cpuchk-old")
    (tmp_path / "planned.txt").write_text("ta\n")
    for tier, units in (("main", "cluster,linear"), ("release", "cluster,linear")):
        keys = tmp_path / f"keys-{tier}.tsv"
        _write_keys(keys, _keyset(), tier=tier)
        out = tmp_path / f"ev-{tier}"
        assert VT.main(["plan", "--keys", str(keys), "--table", str(table), "--out", str(out), "--native",
                        str(tmp_path / "planned.txt"), "--adapters", "all", "--units", "all"]) == 0
        assert (out / "run-units.txt").read_text().strip() == units, tier
        assert (out / "run-native.txt").read_text() == "ta\n", tier


def test_the_affected_tier_plans_only_what_it_selected(tmp_path):
    table = _table(tmp_path)
    keys = tmp_path / "keys.tsv"
    _write_keys(keys, _keyset())
    (tmp_path / "sel.txt").write_text("ta\n")
    out = tmp_path / "ev"
    assert VT.main(["plan", "--keys", str(keys), "--table", str(table), "--out", str(out), "--native",
                    str(tmp_path / "sel.txt"), "--adapters", ""]) == 0
    assert (out / "run-native.txt").read_text() == "" and (out / "run-adapters.txt").read_text().strip() == ""
    assert (out / "run-units.txt").read_text().strip() == "none"   # no --units: the verify unit rows are not considered


def _smoke_keyset():
    """A main keys file (lane w99-verify-release-only): the rows of _keyset less the units' verify rows, plus the smoke."""
    keys = {r: k for r, k in _keyset().items() if r[0] != "verify"}
    keys[VT.SMOKE] = "K-smoke"
    return keys, {VT.SMOKE: VT.smoke_note("linear", 3)}


def test_the_merge_gate_plans_the_verify_smoke_and_ignores_the_units_rows_the_box_holds(tmp_path):
    """lane w99-verify-release-only: a main job plans no unit's verify lanes; the box table's `verify cpu/<unit>` rows
    (owed, from the jobs before) are neither run nor carried. The smoke runs, as its unit's lanes and with the C
    runner, when its key moved or it has no row; it is carried at its key like any passed row. The affected tier plans
    it the same way."""
    table = _table(tmp_path)     # holds verify cpu/cluster at its key and cpu/linear stale
    _, rows = VT.read_table(table)
    rows[("verify", "cpu/cluster")]["verdict"] = "owed"
    VT.write_table(table, rows, sha=OLD, job="cpuchk-old")
    keys, notes = _smoke_keyset()
    (tmp_path / "planned.txt").write_text("ta\n")

    def plan(tag, *extra, tier="main"):
        path = tmp_path / f"keys-{tag}.tsv"
        _write_keys(path, keys, tier=tier, notes=notes)
        out = tmp_path / f"ev-{tag}"
        assert VT.main(["plan", "--keys", str(path), "--table", str(table), "--out", str(out), "--native",
                        str(tmp_path / "planned.txt"), *extra]) == 0
        return out
    out = plan("missing", "--adapters", "all", "--units", "all")
    assert (out / "run-units.txt").read_text().strip() == "linear"            # the smoke's unit, nothing else
    assert (out / "run-adapters.txt").read_text().strip() == "c"              # the C runner runs it
    carried = (out / "carried.txt").read_text()
    assert "verify cpu/" not in carried and "verify-smoke" not in carried
    assert "(the verify smoke, unit linear; the per-unit verify is the release's)" in (out / "plan.txt").read_text()
    # the affected tier (no --units): the smoke is planned the same way, the C runner joins the selected adapters
    out = plan("affected", "--adapters", "c", tier="affected")
    assert (out / "run-units.txt").read_text().strip() == "linear"
    assert (out / "run-adapters.txt").read_text().strip() == "c"
    # the smoke passed at its key: carried, no lane runs, the C runner is carried with it
    rows[VT.SMOKE] = _row(*VT.SMOKE, "K-smoke", detail="unit linear: 3 lanes")
    # (the C replay at its key too: the one adapter row; was the Mojo replay missing beside it, deleted 2026-12-14)
    rows[("adapter", "c")] = _row("adapter", "c", "K-c", detail="(3s; cases all)", seconds="300")
    VT.write_table(table, rows, sha=OLD, job="cpuchk-old")
    out = plan("carried", "--adapters", "all", "--units", "all")
    assert (out / "run-units.txt").read_text().strip() == "none"
    assert "c" not in (out / "run-adapters.txt").read_text().strip().split(",")
    assert "CARRIED verify-smoke cpu passed" in (out / "carried.txt").read_text()
    # its key moved (its unit's code, the C runner's files): it runs again; a failed smoke runs again at its key
    keys[VT.SMOKE] = "K-smoke-2"
    assert (plan("moved", "--adapters", "all", "--units", "all") / "run-units.txt").read_text().strip() == "linear"
    keys[VT.SMOKE] = "K-smoke"
    rows[VT.SMOKE]["verdict"] = "failed"
    VT.write_table(table, rows, sha=OLD, job="cpuchk-old")
    assert (plan("red", "--adapters", "all", "--units", "all") / "run-units.txt").read_text().strip() == "linear"


# ---- 1. the update: only what really ran -----------------------------------------------------------------------------

def _run(path: Path, adapters: dict, native: dict, c_verify: str | None) -> Path:
    for name, rc in native.items():
        (path / "native/results").mkdir(parents=True, exist_ok=True)
        (path / f"native/results/{name}.txt").write_text(f"check: {name}\nrc: {rc}\nseconds: 7\n--- first error ---\n"
                                                         f"{'FAIL [ 0.1 ] test_y' if rc else ''}\n")
        (path / "native/logs").mkdir(parents=True, exist_ok=True)
        (path / f"native/logs/{name}.log").write_text(f"/root/cpu-checks/wt/{path.name}/src/core/a.mojo:3: x\n"
                                                      "R2_SECRET_ACCESS_KEY=abc\nthe tokenizer table is fine\n")
    (path / "adapters/logs").mkdir(parents=True, exist_ok=True)
    (path / "adapters/SUMMARY.md").write_text("# adapter tests\n\nadapters: n\n\n"
                                              + "".join(f"- {a}: {line}\n" for a, line in adapters.items()))
    for a in adapters:
        (path / f"adapters/logs/{a}.log").write_text(f"log of {a}\n" + ((c_verify or "") if a == "c" else ""))
    return path


def test_an_update_records_only_the_rows_really_run_and_keeps_every_other(tmp_path):
    table = _table(tmp_path)
    keys = _keyset()
    run = _run(tmp_path / "cpuchk-new", {"c": "green (40s; cases all)"},
               {"tl": 0}, "capi_smoke: verify 4 lanes: 4 matched, 0 differ, 0 owed, 0 refused, 0 not on this column\n"
               + ANSWERS)
    (run / "native/results/ta.txt").write_text("check: ta\nreused: " + OLD + " 2026-12-01\nrc: 0\n--- first error ---\n")
    n, total = VT.update(table, keys, run, SHA, "cpuchk-new", "linear")
    _, rows = VT.read_table(table)
    assert n == 3   # tl, adapter c (every case), verify linear
    assert rows[("native", "tl")]["ran_sha"] == SHA and rows[("native", "tl")]["key"] == "K-tl"
    assert rows[("native", "ta")]["ran_sha"] == OLD                    # carried (reused): untouched
    assert rows[("adapter", "c")]["verdict"] == "passed" and rows[("adapter", "c")]["seconds"] == "40"
    # a scoped green replay is not the suite: the row keeps its full run
    run_scoped = _run(tmp_path / "cpuchk-scoped", {"c": "green (20s; cases 5 of 90 records: x)"}, {}, None)
    VT.update(table, keys, run_scoped, SHA, "cpuchk-scoped", "none")
    _, rows = VT.read_table(table)
    assert rows[("adapter", "c")]["seconds"] == "40"
    # a failure is recorded whatever its scope
    run_red = _run(tmp_path / "cpuchk-red", {"c": "red (rc 1, 9s; cases 4 of 90 records: y): FAILED: z"}, {}, None)
    VT.update(table, keys, run_red, SHA, "cpuchk-red", "none")
    _, rows = VT.read_table(table)
    assert rows[("adapter", "c")]["verdict"] == "failed" and rows[("adapter", "c")]["ran_sha"] == SHA
    assert rows[("verify", "cpu/linear")]["verdict"] == "passed" and rows[("verify", "cpu/linear")]["key"] == "K-vl"
    assert rows[("verify", "cpu/cluster")]["ran_sha"] == OLD           # not in this run's units
    assert (table / rows[("native", "tl")]["log"]).read_text().startswith("/root/cpu-checks")   # raw on the box
    assert (table / "logs/native/tl.txt").is_file() and (table / "logs/native/ta.txt").is_file()
    # an owed lane is RECORD OWED (a round never reds on it), a differing lane a failure
    run2 = _run(tmp_path / "cpuchk-n2", {"c": "green (40s; cases all)"}, {},
                "capi_smoke: verify 4 lanes: 3 matched, 0 differ, 1 owed, 0 refused, 0 not on this column\n" + ANSWERS)
    VT.update(table, keys, run2, SHA, "cpuchk-n2", "all")
    _, rows = VT.read_table(table)
    assert rows[("verify", "cpu/cluster")]["verdict"] == "owed" and rows[("verify", "cpu/linear")]["verdict"] == "owed"
    # the old C log no row names any more is gone: overwritten in place, no pile-up
    assert not (table / "logs/verify/cpu.cpuchk-new.log").exists() and (table / "logs/verify/cpu.cpuchk-n2.log").is_file()


#: 2026-12-14: the C runner's answers lines (src/capi/tests/smoke_verify.h): every lane's outputs against its case's
#: stated expectations, judged in the same fit as its digest
ANSWERS = "capi_smoke: verify answers: 1 correct, 0 wrong, 3 state no expectation (digest only), 0 not judged\n"
WRONG_ANSWERS = "capi_smoke: verify answers: 0 correct, 1 wrong, 3 state no expectation (digest only), 0 not judged\n"


def test_a_wrong_answer_fails_the_verify_row_whatever_its_digests(tmp_path):
    """2026-12-14 (Andrew: "imagine every vendor returning exactly the same incorrect answer"): every lane MATCHES its
    reference, and one lane's answer is WRONG against its case's stated expectation: the row fails (never owed); a run
    whose C runner printed no answers line judged none, and fails too."""
    keys = _keyset()
    matched = "capi_smoke: verify 4 lanes: 4 matched, 0 differ, 0 owed, 0 refused, 0 not on this column\n"

    def verdict(tag, text):
        table = _table(tmp_path / tag)
        VT.update(table, keys, _run(tmp_path / tag / "run", {"c": "green (40s; cases all)"}, {}, text), SHA, tag,
                  "linear")
        _, rows = VT.read_table(table)
        return rows[("verify", "cpu/linear")]

    assert verdict("a", matched + ANSWERS)["verdict"] == "passed"
    row = verdict("b", matched + WRONG_ANSWERS)
    assert row["verdict"] == "failed" and "answers 0 correct, 1 wrong" in row["detail"]
    row = verdict("c", matched)
    assert row["verdict"] == "failed" and "no answers line" in row["detail"]


def test_the_units_form_of_the_c_runners_verify_line_records_its_units(tmp_path):
    """Box job cpc1-0011: the main tier names its units, and the C runner then prints the units line, not the whole-run
    line. Lanes with no reference, and lanes the runner itself calls RECORD OWED, are owed; two digests or a refusal,
    or a differ the runner did not call RECORD OWED (the strict release verify), is a failure."""
    keys = _keyset()
    line = ("capi_smoke: verify units cluster,linear: exit 1, {m} matched, {d} differ, {o} owed, {r} refused, {u} unstable\n"
            "capi_smoke: verify units cluster,linear answers: 1 correct, 0 wrong\n")
    owed_word = "capi_smoke: verify RECORD OWED: 2 lanes of units cluster,linear DIFFER from a stale reference (not a pass)\n"

    def verdicts(tag, text):
        table = _table(tmp_path / tag)
        VT.update(table, keys, _run(tmp_path / tag / "run", {"c": "green (40s; cases all)"}, {}, text), SHA, tag,
                  "cluster,linear")
        _, rows = VT.read_table(table)
        return {rows[("verify", "cpu/cluster")]["verdict"], rows[("verify", "cpu/linear")]["verdict"]}, rows

    got, rows = verdicts("a", line.format(m=4, d=0, o=0, r=0, u=0))
    assert got == {"passed"} and rows[("verify", "cpu/linear")]["ran_sha"] == SHA
    assert verdicts("b", line.format(m=4, d=2, o=9, r=0, u=0) + owed_word)[0] == {"owed"}
    assert verdicts("c", line.format(m=4, d=0, o=9, r=0, u=0))[0] == {"owed"}
    assert verdicts("d", line.format(m=4, d=2, o=0, r=0, u=0))[0] == {"failed"}      # strict: no RECORD OWED word
    assert verdicts("e", line.format(m=4, d=0, o=0, r=0, u=1))[0] == {"failed"}
    assert verdicts("f", line.format(m=4, d=0, o=0, r=1, u=0))[0] == {"failed"}
    assert verdicts("g", line.format(m=0, d=0, o=0, r=0, u=0))[0] == {"failed"}
    # 2026-12-14: a wrong answer fails the units' rows in every tier (never RECORD OWED)
    wrong = line.replace("1 correct, 0 wrong", "0 correct, 1 wrong")
    assert verdicts("h", wrong.format(m=4, d=0, o=0, r=0, u=0))[0] == {"failed"}
    assert verdicts("i", wrong.format(m=4, d=2, o=0, r=0, u=0) + owed_word)[0] == {"failed"}


def test_the_verify_smoke_passes_only_when_verify_answered_refused_nothing_and_the_tamper_check_ran(tmp_path):
    """lane w99-verify-release-only: the smoke's row is recorded when the C runner ran exactly its unit. Owed lanes and
    lanes the runner calls RECORD OWED do not fail it; a refusal, an unstable lane, no lane, a differ the runner did not
    call RECORD OWED, a missing tamper line or a failed check of the verify part (smoke_verify.h) do. No unit's
    verify row is written by a main job."""
    keys, _ = _smoke_keyset()
    line = ("capi_smoke: verify units {unit}: exit 5, {m} matched, {d} differ, {o} owed, {r} refused, {u} unstable\n"
            "capi_smoke: verify units {unit} answers: 1 correct, 0 wrong\n")
    # (2026-12-14: and the answer tamper's line: a moved expectation answered wrong, the digest unchanged)
    tamper = ("capi_smoke: verify tamper MinMaxScaler outcome owed (untampered owed)\n"
              "capi_smoke: verify tamper answer metrics.r2_score: untampered correct, expectation moved wrong, digest "
              "unchanged (ValueError: mojolearn core verify: metrics.r2_score: its answer 'score'[0] is 0.9486)\n")
    owed_word = "capi_smoke: verify RECORD OWED: 1 lanes of units linear DIFFER from a stale reference (not a pass)\n"
    fail = ("capi_smoke: FAIL src/capi/tests/smoke_verify.h:321: MinMaxScaler's lane with its X[0] one ULP away gave "
            "the untampered digest\n")

    def smoke(tag, text, units="linear", smoke_unit="linear"):
        table = _table(tmp_path / tag)
        VT.update(table, keys, _run(tmp_path / tag / "run", {"c": "green (40s; cases all)"}, {}, text), SHA, tag,
                  units, smoke=smoke_unit)
        _, rows = VT.read_table(table)
        assert {n for k, n in rows if k == "verify"} == {"cpu/cluster", "cpu/linear"}, tag   # the box's, untouched
        assert all(r["ran_sha"] == OLD for (k, _n), r in rows.items() if k == "verify"), tag
        return rows.get(VT.SMOKE)
    row = smoke("a", line.format(unit="linear", m=0, d=0, o=3, r=0, u=0) + tamper)
    assert row["verdict"] == "passed" and row["key"] == "K-smoke" and row["ran_sha"] == SHA
    assert row["detail"] == ("unit linear: 3 lanes: 0 matched, 0 differ, 3 owed, 0 refused, 0 unstable; tamper owed "
                             "(untampered owed); answers 1 correct, 0 wrong; answer tamper caught on 1 lanes")
    assert row["log"] == "logs/verify/smoke.a.log"
    assert smoke("b", line.format(unit="linear", m=2, d=1, o=0, r=0, u=0) + owed_word + tamper)["verdict"] == "passed"
    assert smoke("c", line.format(unit="linear", m=2, d=1, o=0, r=0, u=0) + tamper)["verdict"] == "failed"
    assert smoke("d", line.format(unit="linear", m=2, d=0, o=0, r=1, u=0) + tamper)["verdict"] == "failed"
    assert smoke("e", line.format(unit="linear", m=2, d=0, o=0, r=0, u=1) + tamper)["verdict"] == "failed"
    assert smoke("f", line.format(unit="linear", m=0, d=0, o=0, r=0, u=0) + tamper)["verdict"] == "failed"
    assert smoke("g", line.format(unit="linear", m=3, d=0, o=0, r=0, u=0))["verdict"] == "failed"   # no tamper line
    row = smoke("h", line.format(unit="linear", m=3, d=0, o=0, r=0, u=0) + fail + tamper)
    assert row["verdict"] == "failed" and "1 failed checks of the verify part" in row["detail"]
    # the C runner ran no lane (the smoke carried: units none) or other units: no smoke row
    assert smoke("i", "capi_smoke: verify scope none: no lane run (the tamper check below still runs)\n" + tamper,
                 units="none") is None
    assert smoke("j", line.format(unit="cluster", m=3, d=0, o=0, r=0, u=0) + tamper, units="cluster") is None
    # 2026-12-14: a wrong answer, or an answer tamper that did not catch its moved expectation, fails the smoke
    wrong = line.replace("1 correct, 0 wrong", "0 correct, 1 wrong")
    assert smoke("k", wrong.format(unit="linear", m=3, d=0, o=0, r=0, u=0) + tamper)["verdict"] == "failed"
    missed = tamper.replace("expectation moved wrong", "expectation moved correct")
    assert smoke("l", line.format(unit="linear", m=3, d=0, o=0, r=0, u=0) + missed)["verdict"] == "failed"
    moved_bits = tamper.replace("digest unchanged", "digest MOVED")
    assert smoke("m", line.format(unit="linear", m=3, d=0, o=0, r=0, u=0) + moved_bits)["verdict"] == "failed"


def test_the_verify_smoke_judges_the_model_import_lanes_and_says_a_reference_owed(tmp_path, monkeypatch):
    """lane w621, audit w621a: THE MODEL-IMPORT LANES (the data file VT.SMOKE_LANES_SOURCE, which the C runner reads)
    are judged with the smoke's unit: their counts line is required, every listed lane must have run, a refusal, an
    unstable lane, a wrong answer or a differ without their own RECORD OWED word fails the row; a lane with no recorded
    reference is REFERENCE OWED: the row passes, the detail counts and says it."""
    keys, _ = _smoke_keyset()
    listed = "# the list\nidentity.a\n\n  identity.b  \nidentity.c\n"
    assert VT.smoke_model_lanes(listed) == ["identity.a", "identity.b", "identity.c"]
    real = VT._data_at
    monkeypatch.setattr(VT, "_data_at", lambda repo, sha, rel: listed.encode() if rel == VT.SMOKE_LANES_SOURCE
                        else real(repo, sha, rel))
    unit = ("capi_smoke: verify units linear: exit 0, 3 matched, 0 differ, 0 owed, 0 refused, 0 unstable\n"
            "capi_smoke: verify units linear answers: 1 correct, 0 wrong\n"
            "capi_smoke: verify tamper MinMaxScaler outcome differs (untampered matched)\n"
            "capi_smoke: verify tamper answer metrics.r2_score: untampered correct, expectation moved wrong, digest "
            "unchanged (ValueError: x)\n")
    models = ("capi_smoke: verify lanes model-import: exit 5, {m} matched, {d} differ, {o} owed, {r} refused, {u} "
              "unstable\ncapi_smoke: verify lanes model-import answers: {c} correct, {w} wrong\n")
    owed_word = "capi_smoke: verify RECORD OWED: 1 lanes of lanes model-import DIFFER from a stale reference (not a pass)\n"

    def smoke(tag, text):
        table = _table(tmp_path / tag)
        VT.update(table, keys, _run(tmp_path / tag / "run", {"c": "green (40s; cases all)"}, {}, text), SHA, tag,
                  "linear", tmp_path, smoke="linear")
        return VT.read_table(table)[1].get(VT.SMOKE)

    row = smoke("a", unit + models.format(m=1, d=0, o=2, r=0, u=0, c=1, w=0))
    assert row["verdict"] == "passed"
    assert "model-import lanes: 3 of 3: 1 matched, 0 differ, 2 owed (REFERENCE OWED: 2 lanes" in row["detail"]
    assert smoke("b", unit)["verdict"] == "failed"                                      # the lanes' line missing
    row = smoke("c", unit + models.format(m=1, d=0, o=1, r=0, u=0, c=1, w=0))          # one listed lane did not run
    assert row["verdict"] == "failed" and "1 listed lanes did not run" in row["detail"]
    assert smoke("d", unit + models.format(m=2, d=0, o=0, r=1, u=0, c=1, w=0))["verdict"] == "failed"
    assert smoke("e", unit + models.format(m=2, d=0, o=0, r=0, u=1, c=1, w=0))["verdict"] == "failed"
    assert smoke("f", unit + models.format(m=3, d=0, o=0, r=0, u=0, c=0, w=1))["verdict"] == "failed"
    assert smoke("g", unit + models.format(m=2, d=1, o=0, r=0, u=0, c=1, w=0))["verdict"] == "failed"
    assert smoke("h", unit + models.format(m=2, d=1, o=0, r=0, u=0, c=1, w=0) + owed_word)["verdict"] == "passed"
    # the unit's differ is not excused by the model-import lanes' RECORD OWED word
    unit_differs = unit.replace("3 matched, 0 differ", "2 matched, 1 differ")
    assert smoke("i", unit_differs + models.format(m=2, d=1, o=0, r=0, u=0, c=1, w=0) + owed_word)["verdict"] == "failed"


def test_a_passed_run_of_fewer_cases_with_its_own_file_unchanged_is_a_failure(tmp_path):
    """lane w46-plan, CASE COUNTS: the table's copy of a result carries the check file's sha256; a later pass that
    really ran fewer cases (tests run less skipped) with that file unchanged is failed and the stored result stays the
    reference; a red run between keeps it too; once the check's own file changes, the new count is taken."""
    repo = tmp_path / "repo"
    _tree(repo)
    table = tmp_path / "table"
    keys = {("native", "ta"): "K1"}

    def run(tag, cases, skipped=0, rc=0):
        d = tmp_path / tag
        (d / "native/results").mkdir(parents=True)
        (d / "native/results/ta.txt").write_text(f"check: ta\nrc: {rc}\nseconds: 3\ncases: {cases}\nfailed_cases: 0\n"
                                                 f"skipped: {skipped}\n--- first error ---\n")
        VT.update(table, keys, d, SHA, tag, "none", repo)
        return VT.read_table(table)[1][("native", "ta")]
    assert run("r1", 10)["verdict"] == "passed"
    assert VT.own_sha((table / "logs/native/ta.txt").read_text()) == VT.bincache_sha(repo / "src/checks/native_tests/ta.mojo")
    row = run("r2", 10, skipped=3)
    assert row["verdict"] == "failed" and row["detail"].startswith("CASES DROPPED: ran 7 cases, 10 at")
    assert ncr.parse_result(table / "logs/native/ta.txt")["skipped"] == 0          # the reference is kept
    assert run("r3", 4, rc=1)["verdict"] == "failed"
    assert ncr.parse_result(table / "logs/native/ta.txt")["cases"] == 10           # a red run does not reset it
    assert run("r4", 9)["verdict"] == "failed"
    assert run("r5", 10)["verdict"] == "passed"
    (repo / "src/checks/native_tests/ta.mojo").write_text(HEAD + "from core.a import a\n# one case removed\n")
    row = run("r6", 8)
    assert row["verdict"] == "passed" and "its own file changed" in row["detail"]
    assert run("r7", 8)["verdict"] == "passed"


def test_last_names_the_sha_each_check_not_run_last_really_ran_at(tmp_path, capsys):
    table = _table(tmp_path)
    (tmp_path / "names.txt").write_text("ta\nzz\n")
    assert VT.main(["last", "--table", str(table), "--names", str(tmp_path / "names.txt")]) == 0
    out = capsys.readouterr().out
    assert "LAST ta: last really ran at 0000000000 (2026-12-01, passed)" in out and "LAST zz: no recorded run" in out


# ---- 2. the repository copy: all green for one sha, or nothing ------------------------------------------------------

def _job(tmp_path: Path, tier="main", rows=None, keys=None, name="job") -> Path:
    """A fetched job: res/verdict-table/{keys.tsv, table/} as the box leaves it."""
    ev = tmp_path / name / "res" / "verdict-table"
    keys = keys if keys is not None else _keyset()
    _write_keys(ev / "keys.tsv", keys, tier=tier)
    rows = rows if rows is not None else {r: _row(r[0], r[1], key, detail="(3s; cases all)" if r[0] == "adapter" else "",
                                                  log=f"logs/native/{r[1]}.log" if r[0] == "native" else "")
                                          for r, key in keys.items()}
    VT.write_table(ev / "table", rows, sha=SHA, job="cpuchk-x")
    for (k, n), row in rows.items():
        if k == "native":
            (ev / "table/logs/native").mkdir(parents=True, exist_ok=True)
            (ev / f"table/logs/native/{n}.log").write_text(f"/root/cpu-checks/wt/x/src/a.mojo:1: ok\nAPI_TOKEN=s\n{n}\n")
            (ev / f"table/logs/native/{n}.txt").write_text(f"check: {n}\nrc: 0\n")
    return tmp_path / name


def test_the_repository_copy_is_written_only_all_green_and_names_every_row_that_is_not(tmp_path, capsys):
    repo = tmp_path / "repo"
    keys = _keyset()
    rows = {r: _row(r[0], r[1], key, detail="(3s; cases all)") for r, key in keys.items()}
    rows[("native", "tb")]["verdict"] = "failed"
    rows[("native", "tl")]["key"] = "K-older"
    del rows[("adapter", "c")]
    bad = _job(tmp_path, rows=rows, name="bad")
    assert VT.main(["--repo", str(repo), "write", "--run", str(bad)]) == 1
    out = capsys.readouterr().out
    assert "native tb: failed at 0000000000" in out and "native tl: stale" in out and "adapter c: missing" in out
    assert not (repo / "docs/tests").exists()                          # nothing written
    # an affected job is never the repository copy
    assert VT.main(["--repo", str(repo), "write", "--run", str(_job(tmp_path, tier="affected", name="aff"))]) == 1
    assert not (repo / "docs/tests").exists()
    # all green: written whole, every row naming the sha that proved it, logs cleaned
    stale = repo / "docs/tests/latest/older-layout/old.txt"            # an older layout: gone with the rewrite
        # (docs/tests/latest/release/ is the release's record and is KEPT by the CPU write since lane w520-c1)
    stale.parent.mkdir(parents=True)
    stale.write_text("old\n")
    good = _job(tmp_path, name="good")
    assert VT.main(["--repo", str(repo), "write", "--run", str(good)]) == 0
    dest = repo / "docs/tests/latest"
    table = (dest / "verdicts.tsv").read_text().splitlines()
    assert table[0] == f"# {VT.FORMAT} sha {SHA} tier main" and table[1] == "\t".join(VT.COLUMNS)
    assert f"native\tta\tpassed\tK-ta\t{OLD}" in "\n".join(table) and not stale.exists()
    log = (dest / "logs/native/ta.log").read_text()
    assert "/root/cpu-checks" not in log and "API_TOKEN" not in log and "src/a.mojo:1: ok" in log
    readme = (dest / "README.md").read_text()
    assert SHA in readme and "A row's sha is the commit at which that exact code last ran." in readme
    assert "tools/cpu_central.sh check <ran_sha> native --filter <name>" in readme
    snapshot = {p: p.read_bytes() for p in dest.rglob("*") if p.is_file()}
    assert VT.main(["--repo", str(repo), "write", "--run", str(good)]) == 0   # idempotent
    assert {p: p.read_bytes() for p in dest.rglob("*") if p.is_file()} == snapshot


def test_an_owed_verify_unit_never_passes_a_write(tmp_path):
    # lane w99-verify-release-only: only a release keys file holds verify units (the merge gate holds the smoke), and
    # the release verifies every unit strictly: an owed unit refuses the write whatever the tier says
    keys = _keyset()
    rows = {r: _row(r[0], r[1], key, detail="(3s; cases all)") for r, key in keys.items()}
    rows[("verify", "cpu/linear")]["verdict"] = "owed"
    repo = tmp_path / "repo"
    for tier in ("main", "release"):
        rc, line = VT.write_latest(repo, _job(tmp_path, tier=tier, rows=rows, name=tier))
        assert rc == 1 and "verify cpu/linear: owed" in line, tier


def test_the_merge_gate_writes_without_unit_verify_rows_and_the_release_still_needs_every_unit_passed(tmp_path):
    """lane w99-verify-release-only: a main job's evidence is written with the smoke and no `verify cpu/<unit>` row
    (the box table's owed unit rows are not in its keys: not refused, not copied), and its README says in words that
    verification is recorded at the release and names the smoke. A release job still needs every unit's row present and
    passed: a missing unit or an owed one refuses the write."""
    repo = tmp_path / "repo"
    keys, _ = _smoke_keyset()
    rows = {r: _row(r[0], r[1], key, detail="(3s; cases all)" if r[0] == "adapter" else "") for r, key in keys.items()}
    rows[VT.SMOKE]["detail"] = "unit linear: 3 lanes: 0 matched, 0 differ, 3 owed, 0 refused, 0 unstable; tamper owed"
    rows[("verify", "cpu/cluster")] = _row("verify", "cpu/cluster", "K-vc", "owed")      # left by an older main job
    rc, line = VT.write_latest(repo, _job(tmp_path, rows=rows, keys=keys, name="m"))
    assert rc == 0, line
    _, written = VT.read_table(repo / "docs/tests/latest")
    assert VT.SMOKE in written and not any(k == "verify" for k, _n in written)
    readme = (repo / "docs/tests/latest/README.md").read_text()
    assert "verification is recorded once, at the release" in readme and "(`verify-smoke cpu`)" in readme
    assert "one unit (`linear`: the smallest unit with a recorded reference" in readme and "tamper check" in readme
    # a failed smoke refuses the merge gate's write like any red row
    rows[VT.SMOKE]["verdict"] = "failed"
    rc, line = VT.write_latest(repo, _job(tmp_path, rows=rows, keys=keys, name="m2"))
    assert rc == 1 and "verify-smoke cpu: failed" in line
    # the release: every unit's row, passed; a missing unit is named, an owed one too
    rkeys = _keyset()
    rrows = {r: _row(r[0], r[1], key, detail="(3s; cases all)" if r[0] == "adapter" else "") for r, key in rkeys.items()}
    del rrows[("verify", "cpu/linear")]
    rrows[("verify", "cpu/cluster")]["verdict"] = "owed"
    rc, line = VT.write_latest(repo, _job(tmp_path, tier="release", rows=rrows, keys=rkeys, name="r"))
    assert rc == 1 and "verify cpu/linear: missing" in line and "verify cpu/cluster: owed" in line
    rrows[("verify", "cpu/linear")] = _row("verify", "cpu/linear", "K-vl")
    rrows[("verify", "cpu/cluster")]["verdict"] = "passed"
    assert VT.write_latest(repo, _job(tmp_path, tier="release", rows=rrows, keys=rkeys, name="r2"))[0] == 0
    readme = (repo / "docs/tests/latest/README.md").read_text()
    assert "- 2 verify rows" in readme and "verification is recorded once" not in readme


# ---- 3. THE RELEASE GATE over the accumulated table ------------------------------------------------------------------

def _forms_run(path: Path, rc=None) -> Path:
    """An adapter_forms.sh output directory: rc/, seconds/, logs/ of every language (rc {language: word}: 0 else)."""
    for a in CT.FORMS_ADAPTERS:
        for d in ("rc", "seconds", "logs"):
            (path / d).mkdir(parents=True, exist_ok=True)
        (path / "rc" / a).write_text(((rc or {}).get(a, "0")) + "\n")
        (path / "seconds" / a).write_text("12\n")
        (path / "logs" / f"{a}.log").write_text(f"{a}: forms\nAPI_TOKEN=s\n")
    return path


def _gate_repo(tmp_path: Path, tier="release") -> Path:
    repo = tmp_path / "repo"
    _tree(repo, {"src/checks/native_tests/tb.mojo": HEAD})
    assert VT.write_latest(repo, _job(tmp_path, tier=tier, name="g"))[0] == 0
    assert VT.write_forms(repo, _forms_run(tmp_path / "forms"))[0] == 0
    return repo


def test_the_forms_rows_are_written_all_green_kept_by_the_cpu_write_and_gated_by_their_keys(tmp_path):
    """THE FORMS ROWS (2026-12-14): every language's forms test over the stub library, from the laptop's run; a red
    or skipped language refuses the write; the CPU column's write keeps them; the gate wants each at its key now."""
    repo = tmp_path / "repo"
    _tree(repo, {"src/checks/native_tests/tb.mojo": HEAD})
    rc, line = VT.write_forms(repo, _forms_run(tmp_path / "red", {"go": "1", "lean": "skip"}))
    assert rc == 1 and "forms go: rc 1" in line and "forms lean: skipped" in line
    assert not (repo / VT.LATEST / VT.FORMS_TABLE).exists()
    assert VT.write_forms(repo, _forms_run(tmp_path / "green"))[0] == 0
    head, rows = VT.read_table(repo / VT.LATEST, VT.FORMS_TABLE)
    assert sorted(n for _k, n in rows) == sorted(CT.FORMS_ADAPTERS) and head["column"] == "forms"
    assert "API_TOKEN" not in (repo / VT.LATEST / "logs/forms/go.log").read_text()
    assert VT.write_latest(repo, _job(tmp_path, tier="release", name="g"))[0] == 0     # kept by the CPU write
    assert (repo / VT.LATEST / VT.FORMS_TABLE).is_file() and (repo / VT.LATEST / "logs/forms/go.log").is_file()
    assert "## The adapters' forms tests" in (repo / VT.LATEST / "README.md").read_text()
    assert VT.release_gate(repo, SHA, ("cpu",)) == (True, [])
    # a language's own file moves its key only: that row is stale at the gate, the others not
    _tree(repo, {"go/mojolearn/x.go": "package mojolearn // edited\n"})
    problems = VT.release_gate(repo, SHA, ("cpu",))[1]
    assert len(problems) == 1 and problems[0].startswith("forms go: stale")
    # a checkout that differs from its commit is refused
    (repo / "go/mojolearn/y.go").write_text("package mojolearn\n")
    assert VT.write_forms(repo, _forms_run(tmp_path / "green"))[0] == 1


def test_a_deliberate_mistake_result_is_reused_only_green_at_its_unchanged_key(tmp_path):
    """THE DELIBERATE-MISTAKE ROWS: an unchanged input reuses a green row; a changed input (the language's own file,
    the stand-in's data or the mistake list) runs it again, and only that language; a red row is never reused; the
    forms write keeps the rows."""
    repo = tmp_path / "repo"
    _tree(repo, {"src/capi/tests/stand_in/canned.json": "{}\n", "tools/ops/stand_in_sabotage.json": "{}\n"})
    langs = ("go", "julia")
    keys = {a: VT.sabotage_key(VT.worktree_blobs(repo), a) for a in langs}
    assert VT.sabotage_reusable(repo, keys) == {}                                   # nothing stored: executed
    VT.write_sabotage(repo, {"go": (True, keys["go"], 30, "build/s/go"), "julia": (False, keys["julia"], 40, "x")})
    assert set(VT.sabotage_reusable(repo, keys)) == {"go"}                          # unchanged: reused; red: never
    (repo / "go/mojolearn/x.go").write_text("package mojolearn // edited\n")
    now = {a: VT.sabotage_key(VT.worktree_blobs(repo), a) for a in langs}
    assert now["go"] != keys["go"] and now["julia"] == keys["julia"]                # only go's key moves
    assert VT.sabotage_reusable(repo, now) == {}
    for rel in ("src/capi/tests/stand_in/canned.json", "tools/ops/stand_in_sabotage.json"):
        (repo / "go/mojolearn/x.go").write_text("package mojolearn\n")
        assert set(VT.sabotage_reusable(repo, keys)) == {"go"}
        (repo / rel).write_text('{"edited": 1}\n')
        moved = {a: VT.sabotage_key(VT.worktree_blobs(repo), a) for a in langs}
        assert moved["go"] != keys["go"] and VT.sabotage_reusable(repo, moved) == {}, rel
        (repo / rel).write_text("{}\n")
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "evidence")
    assert VT.write_forms(repo, _forms_run(tmp_path / "green"))[0] == 0              # the forms write keeps them
    _head, rows = VT.read_table(repo / VT.LATEST, VT.FORMS_TABLE)
    assert rows[("sabotage", "go")]["verdict"] == "passed" and rows[("sabotage", "julia")]["verdict"] == "failed"
    assert set(VT.sabotage_reusable(repo, keys)) == {"go"}


def test_the_gate_takes_rows_proven_at_earlier_shas_for_the_exact_commit_only(tmp_path):
    repo = _gate_repo(tmp_path)
    # every row was proven at OLD with the key it has at SHA: carried, so the gate passes for SHA
    assert VT.release_gate(repo, SHA, ("cpu",)) == (True, [])
    ok, problems = VT.release_gate(repo, "f" * 40, ("cpu",))
    assert not ok and problems[0].startswith("the evidence table is of abcdef012344, not ffffffffffff")
    assert VT.release_gate(repo, SHA, ("cpu", "cuda"))[1] == ["verify cuda: no verdict in the evidence table"]
    assert VT.main(["--repo", str(repo), "gate", "--sha", SHA]) == 0
    assert VT.main(["--repo", str(repo), "gate", "--sha", SHA, "--columns", "cpu,hip"]) == 1


def test_the_gate_names_a_check_or_unit_the_table_lacks(tmp_path):
    repo = _gate_repo(tmp_path)
    (repo / "tests/native/tm.mojo").write_text(HEAD + "from mojo_api import api\n")   # a check no run has proven
    (repo / "tools/ops/capi_units.json").write_text(json.dumps({"units": [{"unit": u} for u in
                                                                          ("cluster", "linear", "trees")]}))
    problems = VT.release_gate(repo, SHA, ("cpu",))[1]
    assert problems == ["native tm: no verdict in the evidence table",
                        "verify cpu/trees: no verdict in the evidence table"]
    assert VT.release_gate(tmp_path / "bare", SHA)[1][0].startswith("no evidence table")
    # lane w46-plan: a marked check outside the discovered directories never ran: the gate names it
    (repo / "src/fam/checks").mkdir(parents=True)
    (repo / "src/fam/checks/lost_check.mojo").write_text(HEAD)
    assert ("native src/fam/checks/lost_check.mojo (marked, outside the discovered directories): a check file no tier "
            "plans (never run)") in VT.release_gate(repo, SHA, ("cpu",))[1]


def test_device_columns_join_the_table_admitted_at_the_commit(tmp_path):
    repo = _gate_repo(tmp_path)
    good = {"exit": 0, "cells": [{"outcome": "MATCHED"}, {"outcome": "NOT_ON_COLUMN"}]}
    bad = {"exit": 1, "cells": [{"outcome": "MATCHED"}, {"outcome": "DIFFERS"}]}
    reports = {}
    # (lane w525) the Arm CPU column joins like every column: its own `verify cpu-arm64-macos` row, admitted at SHA
    for column, doc in (("cpu", good), ("cpu-arm64-macos", good), ("metal", good), ("cuda", good), ("hip", bad)):
        reports[column] = tmp_path / f"{column}.json"
        reports[column].write_text(json.dumps(doc))
    assert VT.add_columns(repo, reports, SHA)[0] == 0
    assert VT.release_gate(repo, SHA, VT.DEVICE_COLUMNS)[1] == ["verify hip: failed (2 lanes, exit 1; outcomes DIFFERS)"]
    # (audit w525a) each CPU column's row names its machine
    assert VT.column_row("cpu", reports["cpu"], SHA)["detail"].startswith("the CPU library on x86-64 Linux; 2 lanes")
    assert VT.column_row("cpu-arm64-macos", reports["cpu-arm64-macos"], SHA)["detail"].startswith(
        "the CPU library on Arm macOS; 2 lanes")
    assert VT.column_row("metal", reports["metal"], SHA)["detail"] == "2 lanes, exit 0"
    assert (repo / "docs/tests/latest/logs/native/ta.log").is_file()   # the logs survived the rewrite
    assert VT.add_columns(repo, reports, "e" * 40)[0] == 1             # never onto another commit's table


def test_the_release_checks_on_the_gpu_columns_are_gated_and_none_needs_a_special_machine(tmp_path):
    """THE RELEASE CHECKS ON THE GPU COLUMNS (2026-12-15, release_device_gate): for each GPU column the publish gate
    names, a device table of the frozen commit holds every release check passed. Lane w507 (Andrew, 2026-12-19): the
    gate asks for no check asserted on a two-GPU machine (the requirement and its stopgap are removed: the multi-GPU
    check left the release tier), and every column's plan carries a NOT ASSERTED pass like any pass."""
    repo = tmp_path / "repo"
    (repo / "tests/native").mkdir(parents=True)
    for n in ("rm", "rt"):
        (repo / f"tests/native/{n}.mojo").write_text(
            "# SPDX-License-Identifier: Apache-2.0\n# native-check: cpu gpu release\n")
    dest = repo / VT.LATEST
    na = "release multi-gpu: NOT ASSERTED on this build: one GPU"

    def device(column, sha, rm_detail, rt_verdict="passed"):
        VT.write_table(dest, {("native", "rm"): _row("native", "rm", "K", detail=rm_detail),
                              ("native", "rt"): _row("native", "rt", "K", rt_verdict)},
                       table_name=VT.column_table(column), sha=sha, column=column, gpu="g", driver="d")
    assert VT.release_device_gate(repo, SHA, ("cpu",)) == []                      # no GPU column named
    assert [p.split(":")[0] for p in VT.release_device_gate(repo, SHA, ("cpu", "cuda", "hip"))] == [
        "device gfx*", "device sm_*"]                                              # no table of either kind
    device("sm_89", SHA, na)
    device("gfx942", SHA, na)
    # NOT ASSERTED passes on every GPU column: passes, no machine of a kind asked for, no stopgap list
    assert VT.release_device_gate(repo, SHA, ("cuda", "hip")) == []
    assert not hasattr(VT, "NOT_A_RELEASE_ASSERTION")
    device("sm_89", SHA, "")
    assert VT.release_device_gate(repo, SHA, ("cuda", "hip")) == []
    device("gfx942", SHA, na, "failed")
    assert VT.release_device_gate(repo, SHA, ("cuda", "hip")) == ["native rt on gfx942: failed (0000000000)"]
    device("gfx942", OLD, na)                                                      # a table of another commit
    problems = VT.release_device_gate(repo, SHA, ("cuda", "hip"))
    assert len(problems) == 1 and problems[0].startswith("device gfx*: no device table of abcdef012344")
    # the plan: a NOT ASSERTED pass is carried like any pass (the device column's exception and its switch are gone)
    table = tmp_path / "table"
    (table / "logs" / "native").mkdir(parents=True)
    (table / "logs" / "native" / "rm.txt").write_text("check: rm\nrc: 0\n")
    keys, rows = {("native", "rm"): "K"}, {("native", "rm"): _row("native", "rm", "K", detail=na)}
    run, carried, _counts = VT.plan(keys, rows, table)
    assert run["native"] == [] and len(carried) == 1
    import inspect
    assert "device" not in inspect.signature(VT.plan).parameters


def _edit_rows(repo: Path, table: str, edit, **head) -> None:
    """The repository copy's TABLE with EDIT(rows) applied (a row removed or its verdict changed), as a tampered or
    partial table would hold it."""
    dest = repo / VT.LATEST
    old_head, rows = VT.read_table(dest, table)
    edit(rows)
    VT.write_table(dest, rows, table, **(head or {k: v for k, v in old_head.items() if k != "format"}))


def test_the_gate_refuses_a_missing_failed_skipped_stale_or_regenerated_forms_row_by_name(tmp_path):
    """2026-12-14 (Andrew): the release gate refuses, naming the language, (1) a missing forms row, (2) a failed one,
    (3) a skipped one (a skip is red: the writer refuses it, test_the_forms_rows_are_written_all_green_kept_by_the_cpu_
    write_and_gated_by_their_keys, and a skipped row in the table is not passed), (4) a row whose adapter's files
    changed since it ran, (5) a row of other generated files: the header, the manifest (the schema) or the stub library
    changed, which are in every language's key."""
    repo = _gate_repo(tmp_path)
    assert VT.release_gate(repo, SHA, ("cpu",)) == (True, [])

    def gate():
        return VT.release_gate(repo, SHA, ("cpu",))[1]

    keep = VT.read_table(repo / VT.LATEST, VT.FORMS_TABLE)[1]
    _edit_rows(repo, VT.FORMS_TABLE, lambda rows: rows.pop(("forms", "julia")))                          # (1)
    assert gate() == ["forms julia: no verdict in the forms table"]
    for word, lang in (("failed", "rust"), ("skipped", "cpp")):                                       # (2), (3)
        def red(rows, word=word, lang=lang):
            rows[("forms", lang)] = dict(keep[("forms", lang)], verdict=word)
        _edit_rows(repo, VT.FORMS_TABLE, red)
        assert f"forms {lang}: {word}" in gate()
    _edit_rows(repo, VT.FORMS_TABLE, lambda rows: rows.update(keep))
    assert VT.release_gate(repo, SHA, ("cpu",)) == (True, [])
    table_file = repo / VT.LATEST / VT.FORMS_TABLE
    saved = table_file.read_text()
    table_file.unlink()                                                                                    # (1), all
    assert gate() == ["forms: no forms table (docs/tests/latest/verdicts-forms.tsv): bash tools/ops/adapter_forms.sh, "
                      "then python3 tools/ops/verdict_table.py forms --run build/adapter_forms"]
    table_file.write_text(saved)
    _tree(repo, {"r/mojolearn/R/model.R": "# edited\n"})                                                   # (4)
    assert gate() == ["forms r: stale (proven at %s; its inputs changed since)" % VT.read_table(
        repo / VT.LATEST, VT.FORMS_TABLE)[1][("forms", "r")]["ran_sha"][:10]]
    for rel in ("src/capi/mojolearn_core.h", "src/capi/mojolearn_api.json",                               # (5)
                "src/capi/tests/stand_in/stand_in.mojo", "src/capi/tests/stand_in/canned.json",
                "src/capi/tests/stand_in/expected_calls.json", "src/capi/tests/stand_in/language_facts.json"):
        assert VT.write_forms(repo, _forms_run(tmp_path / "again"))[0] == 0
        assert VT.release_gate(repo, SHA, ("cpu",)) == (True, [])
        _tree(repo, {rel: "/* %s regenerated */\n" % rel})
        stale = sorted(p.split(":")[0] for p in gate())
        assert stale == sorted(f"forms {a}" for a in CT.FORMS_ADAPTERS), rel
        assert all("stale" in p for p in gate()), rel


ARTIFACTS = "a" * 64   # the sha256 of a release's dist/linux/SHA256SUMS (install_checks.sh's artifacts.sha256)
NATIVE = "d" * 64      # the sha256 of a release's NATIVE-SHA256SUMS (the toolbox workflow's artifacts.sha256)


def _install_run(path: Path, rc=None, artifacts=ARTIFACTS, commit=None) -> Path:
    """A tools/ops/install_checks.sh results directory: the forms run's rc/, seconds/, logs/ (rc {language: word}),
    detail/ of every green language, artifacts.sha256 (ARTIFACTS; None: not written) and commit (COMMIT, the checkout
    the box ran; None: not written)."""
    run = _forms_run(path, rc)
    # (brew on the Linux run: not on this machine, its rc word `elsewhere`; THE BREW ROW is the Mac's, _brew_run)
    (run / "rc" / VT.BREW).write_text("elsewhere\n")
    (run / "seconds" / VT.BREW).write_text("0\n")
    (run / "logs" / f"{VT.BREW}.log").write_text("INSTALL_CHECK not on this machine: brew's row is the Mac's\n")
    for a in CT.FORMS_ADAPTERS:
        (run / "detail").mkdir(parents=True, exist_ok=True)
        if (rc or {}).get(a, "0") == "0":
            (run / "detail" / a).write_text(f"version 0.9.2, schema hash 7, vendor cpu;\tcolumn cpu; 6 rows ({a})\n")
    if artifacts is not None:
        (run / "artifacts.sha256").write_text(artifacts + "\n")
    if commit is not None:
        (run / "commit").write_text(commit + "\n")
    return run


def test_the_publish_gate_needs_every_languages_install_check_executed_at_the_release(tmp_path, monkeypatch):
    """AGENTS.md part 2 "One install check per language at the release" (2026-12-14): the publish gate (install=<the
    sha256 of the release's dist/linux/SHA256SUMS>) refuses, naming the language, (1) a missing install row, (2) a red,
    skipped or not-run one (never written), (3) a row executed at another commit (an install check is of the release's
    packages, never carried), (4) a row of other wheels (another build of the commit), (5) a stale or regenerated one;
    (6) a gate that names no artifacts, and a run that names none, are refused. The freeze's gate (install=False) does
    not ask for them: the packages are built after the freeze."""
    repo = _gate_repo(tmp_path)
    head = _git(repo, "rev-parse", "HEAD")
    assert VT.release_gate(repo, SHA, ("cpu",)) == (True, [])
    problems = VT.release_gate(repo, SHA, ("cpu",), install=ARTIFACTS, native=NATIVE)[1]
    assert len(problems) == 1 and problems[0].startswith("install: no install table (docs/tests/latest/verdicts-install")
    assert VT.main(["--repo", str(repo), "gate", "--sha", SHA, "--install"]) == 1
    not_named = (f"install mltbx: the release's native archives are not named (the sha256 of its NATIVE-SHA256SUMS): "
                 f"the toolbox row cannot be checked for {SHA[:12]}")
    for word in (True, ""):                                                                                 # (6)
        problems = VT.release_gate(repo, SHA, ("cpu",), install=word)[1]
        assert problems == [f"install: the release's artifacts are not named (the sha256 of its dist/linux/SHA256SUMS): "
                            f"no install row can be checked for {SHA[:12]}", not_named]
    # (the publish gate never skips the toolbox's row: a gate that names no native archives is refused by it alone)
    assert VT.release_gate(repo, SHA, ("cpu",), install=ARTIFACTS)[1] == [not_named]
    rc, line = VT.write_install(repo, _install_run(tmp_path / "inone", artifacts=None, commit=head))
    assert rc == 1 and "names no artifacts" in line
    # a run of another commit than the checkout (the box read other sources), or naming none, writes nothing     (3)
    for word in ("e" * 40, None):
        rc, line = VT.write_install(repo, _install_run(tmp_path / f"icommit{word is None}", commit=word))
        assert rc == 1 and f"not the checkout's {head[:12]}" in line, line
    # the writer: nothing written unless every language passed (a skip and a language not run are red)       (2)
    red = _install_run(tmp_path / "ired", {"go": "1", "lean": "skip"}, commit=head)
    (red / "rc" / "r").unlink()
    rc, line = VT.write_install(repo, red)
    assert rc == 1 and "install go: rc 1" in line and "install lean: skipped" in line and "install r: not run" in line
    assert not (repo / VT.LATEST / VT.INSTALL_TABLE).exists()
    assert VT.main(["--repo", str(repo), "install", "--run", str(_install_run(tmp_path / "igreen", commit=head)),
                    "--job", "cpc1-9"]) == 0
    assert VT.install_gate(repo, head, ARTIFACTS) == []
    rows = VT.read_table(repo / VT.LATEST, VT.INSTALL_TABLE)[1]
    # each row carries what its program printed, on one line (no tab: a table field), and the box job that ran it
    assert rows[("install", "go")]["detail"] == "version 0.9.2, schema hash 7, vendor cpu; column cpu; 6 rows (go)"
    assert rows[("install", "go")]["job"] == "cpc1-9"
    # the CLI gate hands the gate the sha256 of the release's SHA256SUMS (the wheels every row must be of), and with
    # --install alone a gate that names no artifacts (refused above, never skipped)
    sums = tmp_path / "SHA256SUMS"
    sums.write_text("b" * 64 + "  mojolearn_core-0.9.2.whl\n")
    native_sums = tmp_path / "NATIVE-SHA256SUMS"
    native_sums.write_text("c" * 64 + "  mojolearn-0.9.2-manylinux_2_35_x86_64.tar.gz\n")
    mac_sums = tmp_path / "MACOS-SHA256SUMS"
    mac_sums.write_text("e" * 64 + "  mojolearn_core-0.9.2-macosx_15_0_arm64.whl\n")
    seen = []
    with monkeypatch.context() as m:
        m.setattr(VT, "release_gate", lambda repo, sha, columns, install=False, brew=None, native="", devices=False:
                  seen.append((install, brew, native, devices)) or (False, ["x"]))
        assert VT.main(["--repo", str(repo), "gate", "--sha", SHA, "--install", "--install-artifacts", str(sums),
                        "--brew-artifacts", str(mac_sums), "--install-native", str(native_sums), "--devices"]) == 1
        assert VT.main(["--repo", str(repo), "gate", "--sha", SHA, "--install"]) == 1
    # (--devices hands the gate devices=True: the release checks' rows of the device tables, release_device_gate)
    assert seen == [(hashlib.sha256(sums.read_bytes()).hexdigest(), hashlib.sha256(mac_sums.read_bytes()).hexdigest(),
                     hashlib.sha256(native_sums.read_bytes()).hexdigest(), True),
                    (True, "", "", False)]
    # executed at the checkout's commit, not at the release's SHA: every language named; the publish gate names no
    # macOS wheels here, so the brew row is refused as not named (THE BREW ROW, its own test); and the toolbox's row,
    # written by its own workflow, not there yet (THE MLTBX ROW, its own test): every row of GATE_INSTALL_ROWS     (3)
    problems = VT.release_gate(repo, SHA, ("cpu",), install=ARTIFACTS, native=NATIVE)[1]
    assert sorted(p.split(":")[0] for p in problems) == sorted(f"install {a}" for a in VT.GATE_INSTALL_ROWS)
    assert all(f"not the release's {SHA[:10]}" in p for p in problems
               if p.split(":")[0] in {f"install {a}" for a in CT.FORMS_ADAPTERS})
    # the linked languages' rows are the GPU gates' (THE LINKED ROWS, their own test): none is written here
    assert all("no verdict in the install table: tools/release_capi.py gate-" in p for p in problems
               if p.split(":")[0][len("install "):] in VT.LINKED_ROWS)
    assert [p for p in problems if p.startswith("install brew:")][0].startswith(
        "install brew: the macOS release's artifacts are not named")
    assert [p for p in problems if p.startswith("install mltbx:")][0].startswith(
        "install mltbx: no verdict in the install table: after the candidate: tools/release_capi.py toolbox "
        "dispatches matlab-toolbox.yml")
    # of other wheels than the release's: every language named                                                 (4)
    problems = VT.install_gate(repo, head, "b" * 64)
    assert sorted(p.split(":")[0] for p in problems) == sorted(f"install {a}" for a in CT.FORMS_ADAPTERS)
    assert all("not the release's bbbbbbbbbbbb" in p for p in problems)
    # kept by the CPU column's write
    assert VT.write_latest(repo, _job(tmp_path, tier="release", name="g2"))[0] == 0
    assert (repo / VT.LATEST / VT.INSTALL_TABLE).is_file() and (repo / VT.LATEST / "logs/install/go.log").is_file()
    keep = VT.read_table(repo / VT.LATEST, VT.INSTALL_TABLE)[1]
    _edit_rows(repo, VT.INSTALL_TABLE, lambda rows: rows.pop(("install", "matlab")))                      # (1)
    assert VT.install_gate(repo, head, ARTIFACTS) == ["install matlab: no verdict in the install table"]
    for word in ("failed", "skipped"):
        def red(rows, word=word):
            rows.update(keep)
            rows[("install", "mojo")] = dict(keep[("install", "mojo")], verdict=word)
        _edit_rows(repo, VT.INSTALL_TABLE, red)
        assert VT.install_gate(repo, head, ARTIFACTS) == [f"install mojo: {word}"]
    _edit_rows(repo, VT.INSTALL_TABLE, lambda rows: rows.update(keep))
    assert VT.install_gate(repo, head, ARTIFACTS) == []
    stale = f"stale (its inputs or the wheels it installed are not the release's {ARTIFACTS[:12]})"
    assert VT.forms_gate(repo, head) == []
    _tree(repo, {"go/install_check/main.go": "package main // edited\n"})       # (5) its own program: its row only
    assert VT.install_gate(repo, head, ARTIFACTS) == [f"install go: {stale}"]
    assert VT.forms_gate(repo, head) == []                                     # no forms key moved
    _tree(repo, {"go/mojolearn/x.go": "package mojolearn // edited\n"})          # (5) the adapter's files changed
    assert VT.install_gate(repo, head, ARTIFACTS) == [f"install go: {stale}"]
    _tree(repo, {"tools/ops/install_checks.sh": "# another install\n"})        # the install script: every row
    assert sorted(VT.install_gate(repo, head, ARTIFACTS)) == sorted(f"install {a}: {stale}" for a in CT.FORMS_ADAPTERS)
    _tree(repo, {"src/capi/mojolearn_core.h": "/* regenerated */\n"})             # the header: every row stale
    assert sorted(VT.install_gate(repo, head, ARTIFACTS)) == sorted(f"install {a}: {stale}" for a in CT.FORMS_ADAPTERS)


MAC_ARTIFACTS = "c" * 64   # the sha256 of a release's dist/macos/SHA256SUMS (the Mac's brew run's artifacts.sha256)


def _brew_run(path: Path, rc="0", artifacts=MAC_ARTIFACTS, commit=None) -> Path:
    """The Mac's `tools/ops/install_checks.sh brew` results directory: rc/, seconds/, logs/, detail/ of brew (RC its
    word; detail only when green), artifacts.sha256 and commit (None: not written)."""
    for d in ("rc", "seconds", "logs", "detail"):
        (path / d).mkdir(parents=True, exist_ok=True)
    (path / "rc" / VT.BREW).write_text(rc + "\n")
    (path / "seconds" / VT.BREW).write_text("30\n")
    (path / "logs" / f"{VT.BREW}.log").write_text("brew install\nAPI_TOKEN=s\nINSTALL_CHECK brew passed version 0.9.2\n")
    if rc == "0":
        (path / "detail" / VT.BREW).write_text("version 0.9.2; brew install and brew test\n")
    if artifacts is not None:
        (path / "artifacts.sha256").write_text(artifacts + "\n")
    if commit is not None:
        (path / "commit").write_text(commit + "\n")
    return path


def test_the_brew_row_is_the_macs_and_the_publish_gate_wants_it(tmp_path):
    """THE BREW ROW (2026-12-15): the Linux run states brew not on this machine (rc word `elsewhere`) and writes the
    languages only, blocked by nothing; the Mac's run writes the brew row (kind brew, its log in logs/brew/), refused
    red or of another commit; each write keeps the other's rows and the CPU column's write keeps both; the publish
    gate (brew = the macOS wheels' digest) wants it, refusing it missing, unnamed, of another commit or of other
    wheels; build-linux's check (brew None) asks for the languages only."""
    repo = _gate_repo(tmp_path)
    head = _git(repo, "rev-parse", "HEAD")
    assert VT.write_install(repo, _install_run(tmp_path / "linux", commit=head))[0] == 0
    rows = VT.read_table(repo / VT.LATEST, VT.INSTALL_TABLE)[1]
    assert sorted(n for _, n in rows) == sorted(CT.FORMS_ADAPTERS)
    assert VT.install_gate(repo, head, ARTIFACTS) == []
    assert VT.install_gate(repo, head, ARTIFACTS, brew=MAC_ARTIFACTS) == ["install brew: no verdict in the install table"]
    rc, line = VT.write_brew(repo, _brew_run(tmp_path / "bred", rc="1", commit=head))
    assert rc == 1 and "brew brew: rc 1" in line
    rc, line = VT.write_brew(repo, _brew_run(tmp_path / "bother", commit="e" * 40))
    assert rc == 1 and f"not the checkout's {head[:12]}" in line
    assert VT.main(["--repo", str(repo), "brew", "--run", str(_brew_run(tmp_path / "bgreen", commit=head))]) == 0
    rows = VT.read_table(repo / VT.LATEST, VT.INSTALL_TABLE)[1]
    assert rows[(VT.BREW_KIND, VT.BREW)]["detail"] == "version 0.9.2; brew install and brew test"
    assert ("install", "go") in rows and (repo / VT.LATEST / "logs/install/go.log").is_file()
    assert (repo / VT.LATEST / "logs/brew/brew.log").is_file()
    assert VT.install_gate(repo, head, ARTIFACTS, brew=MAC_ARTIFACTS) == []
    assert VT.install_gate(repo, head, ARTIFACTS, brew="d" * 64) == [
        f"install brew: stale (its inputs or the wheels it installed are not the release's {'d' * 12})"]
    assert VT.install_gate(repo, head, ARTIFACTS, brew="")[0].startswith(
        "install brew: the macOS release's artifacts are not named")
    other = VT.install_gate(repo, "e" * 40, ARTIFACTS, brew=MAC_ARTIFACTS)
    assert sorted(p.split(":")[0] for p in other) == sorted(f"install {a}" for a in VT.INSTALL_UNITS)
    # the languages' write keeps the brew row, the CPU column's write keeps both
    assert VT.write_install(repo, _install_run(tmp_path / "linux2", commit=head))[0] == 0
    assert VT.write_latest(repo, _job(tmp_path, tier="release", name="g3"))[0] == 0
    assert (repo / VT.LATEST / "logs/brew/brew.log").is_file()
    assert VT.install_gate(repo, head, ARTIFACTS, brew=MAC_ARTIFACTS) == []


def test_the_brew_row_is_keyed_by_the_formula_the_headers_the_archive_tool_and_the_wheels():
    """THE BREW ROW (2026-12-15): the formula's template, the headers the archive carries, the install script, the
    archive and formula tool (tools/ops/native_archive.py) and the macOS wheels move brew's install key; a language's
    adapter or program and the wheel packer (capi_wheel.py, whose output the wheels' digest already is) do not, and
    the formula moves no language's key."""
    assert VT.INSTALL_UNITS[-1] == VT.BREW and VT.BREW not in CT.FORMS_ADAPTERS
    blobs = {"packaging/homebrew/mojolearn.rb.in": "1" * 40, "src/capi/mojolearn_core.h": "2" * 40,
             "tools/ops/native_archive.py": "3" * 40, "tools/ops/install_checks.sh": "4" * 40,
             "go/mojolearn/x.go": "5" * 40, "go/install_check/main.go": "6" * 40, "tools/ops/capi_wheel.py": "7" * 40}
    base = VT.install_key(blobs, VT.BREW, ARTIFACTS)
    for path in ("packaging/homebrew/mojolearn.rb.in", "src/capi/mojolearn_core.h", "tools/ops/native_archive.py",
                 "tools/ops/install_checks.sh",
                 # (2026-12-15) the C++ package and the Mojo API's package the core archive carries
                 "cpp/include/mojolearn/mojolearn.hpp", "cpp/cmake/mojolearnConfig.cmake", "src/mojo_api/member.mojo"):
        assert VT.install_key(dict(blobs, **{path: "9" * 40}), VT.BREW, ARTIFACTS) != base, path
    for path in ("go/mojolearn/x.go", "go/install_check/main.go", "tools/ops/capi_wheel.py"):
        assert VT.install_key(dict(blobs, **{path: "9" * 40}), VT.BREW, ARTIFACTS) == base, path
    assert VT.install_key(blobs, VT.BREW, "b" * 64) != base
    moved = dict(blobs, **{"packaging/homebrew/mojolearn.rb.in": "9" * 40})
    for a in CT.FORMS_ADAPTERS:
        assert VT.install_key(moved, a, ARTIFACTS) == VT.install_key(blobs, a, ARTIFACTS), a


def test_the_julia_artifacts_template_generator_and_licence_move_the_julia_install_row_only():
    """Julia's General registration (2026-12-15): the julia unit writes the package's Artifacts.toml from
    packaging/julia/ with tools/ops/julia_artifacts.jl and compares the package's LICENSE with the repository's, so
    each of the three moves julia's install key, and no other row's install, forms or deliberate-mistake key."""
    blobs = {"packaging/julia/Artifacts.toml.in": "1" * 40, "tools/ops/julia_artifacts.jl": "2" * 40,
             "LICENSE": "3" * 40, "julia/Mojolearn.jl/src/runtime.jl": "4" * 40, "go/mojolearn/x.go": "5" * 40}
    for path in ("packaging/julia/Artifacts.toml.in", "tools/ops/julia_artifacts.jl", "LICENSE"):
        moved = dict(blobs, **{path: "9" * 40})
        for a in VT.INSTALL_UNITS:
            same = VT.install_key(moved, a, ARTIFACTS) == VT.install_key(blobs, a, ARTIFACTS)
            assert same == (a != "julia"), (path, a)
        for a in CT.FORMS_ADAPTERS:
            assert VT.forms_key(moved, a) == VT.forms_key(blobs, a), (path, a)
            assert VT.sabotage_key(moved, a) == VT.sabotage_key(blobs, a), (path, a)


def _mltbx_run(path: Path, rc="0", native=NATIVE, commit=None) -> Path:
    """.github/workflows/matlab-toolbox.yml's artifact `mltbx-result`: rc/, seconds/, logs/, detail/ of the one unit
    mltbx, artifacts.sha256 (the sha256 of the release's NATIVE-SHA256SUMS) and commit (None: not written)."""
    for d in ("rc", "seconds", "logs", "detail"):
        (path / d).mkdir(parents=True, exist_ok=True)
    (path / "rc" / VT.MLTBX).write_text(rc + "\n")
    (path / "seconds" / VT.MLTBX).write_text("900\n")
    (path / "logs" / f"{VT.MLTBX}.log").write_text("==== install-glnxa64.log\nINSTALL_CHECK rows 6\nAPI_TOKEN=s\n")
    (path / "detail" / VT.MLTBX).write_text("mojolearn-0.9.2.mltbx installed into a clean MATLAB R2023b\n")
    (path / "artifacts.sha256").write_text(native + "\n")
    if commit is not None:
        (path / "commit").write_text(commit + "\n")
    return path


def test_the_mltbx_row_is_written_from_the_toolbox_workflow_beside_the_install_checks_and_gated(tmp_path):
    """THE MLTBX ROW (2026-12-15; docs/release/MATLAB.md): the toolbox workflow's result is written on its own
    (`install --unit mltbx`), red refused; the install checks' write and the toolbox's keep each other's rows and logs;
    the gate wants it of the release's native archives (NATIVE), and build-linux's own check (native None) asks only for
    the install checks' rows; the workflow moves its key alone, a MATLAB adapter file moves it and the matlab row."""
    repo = _gate_repo(tmp_path)
    _tree(repo, {"matlab/mojolearn/+mojolearn/Model.m": "% model\n", "matlab/package_toolbox.m": "% package\n",
                 "matlab/install_check/toolbox_check.m": "% check\n",
                 ".github/workflows/matlab-toolbox.yml": "name: MATLAB toolbox\n"})
    head = _git(repo, "rev-parse", "HEAD")
    assert VT.write_install(repo, _install_run(tmp_path / "i1", commit=head))[0] == 0
    rc, line = VT.write_install(repo, _mltbx_run(tmp_path / "m0", commit=head), unit=VT.BREW)
    assert rc == 1 and "only mltbx is written on its own" in line
    rc, line = VT.write_install(repo, _mltbx_run(tmp_path / "mred", rc="1", commit=head), unit=VT.MLTBX)
    assert rc == 1 and "install mltbx: rc 1" in line
    rc, line = VT.write_install(repo, _mltbx_run(tmp_path / "mother", commit="e" * 40), unit=VT.MLTBX)
    assert rc == 1 and f"not the checkout's {head[:12]}" in line
    # a trial of the workflow from a branch (input trial: its result holds `trial`) is never the row, green and at HEAD
    trial = _mltbx_run(tmp_path / "mtrial", commit=head)
    (trial / "trial").write_text("trial on branch lane/x at " + head + ", run 8\n")
    rc, line = VT.write_install(repo, trial, unit=VT.MLTBX)
    assert rc == 1 and "is a trial run of matlab-toolbox.yml" in line and "never makes the publish gate's row" in line
    assert VT.main(["--repo", str(repo), "install", "--unit", "mltbx", "--run", str(trial), "--job", "gh-8"]) != 0
    assert VT.install_gate(repo, head, ARTIFACTS, native=NATIVE)[0].startswith(
        "install mltbx: no verdict in the install table")
    assert VT.main(["--repo", str(repo), "install", "--unit", "mltbx", "--run", str(_mltbx_run(tmp_path / "m", commit=head)),
                    "--job", "gh-7"]) == 0
    rows = VT.read_table(repo / VT.LATEST, VT.INSTALL_TABLE)[1]
    assert sorted(n for _, n in rows) == sorted(tuple(CT.FORMS_ADAPTERS) + (VT.MLTBX,))
    assert rows[("install", VT.MLTBX)]["job"] == "gh-7"
    assert rows[("install", VT.MLTBX)]["detail"] == "mojolearn-0.9.2.mltbx installed into a clean MATLAB R2023b"
    logs = repo / VT.LATEST / "logs/install"
    assert (logs / "mltbx.log").is_file() and (logs / "go.log").is_file()
    assert VT.install_gate(repo, head, ARTIFACTS, native=NATIVE) == []
    assert VT.install_gate(repo, head, ARTIFACTS) == []          # build-linux's check: the install checks' rows only
    # the install checks written again keep the toolbox's row and its log
    assert VT.write_install(repo, _install_run(tmp_path / "i2", commit=head))[0] == 0
    assert VT.install_gate(repo, head, ARTIFACTS, native=NATIVE) == [] and (logs / "mltbx.log").is_file()
    # the Mac's brew write keeps it too: every row of GATE_INSTALL_ROWS but the GPU gates' (THE LINKED ROWS)
    assert VT.write_brew(repo, _brew_run(tmp_path / "b", commit=head))[0] == 0
    rows = VT.read_table(repo / VT.LATEST, VT.INSTALL_TABLE)[1]
    assert sorted(n for _, n in rows) == sorted(set(VT.GATE_INSTALL_ROWS) - set(VT.LINKED_ROWS))
    assert VT.install_gate(repo, head, ARTIFACTS, brew=MAC_ARTIFACTS, native=NATIVE) == []
    # of other native archives than the release's
    assert VT.install_gate(repo, head, ARTIFACTS, native="e" * 64) == [
        f"install mltbx: stale (its inputs or the wheels it installed are not the release's {'e' * 12})"]
    stale = f"install mltbx: stale (its inputs or the wheels it installed are not the release's {NATIVE[:12]})"
    _tree(repo, {".github/workflows/matlab-toolbox.yml": "name: MATLAB toolbox (edited)\n"})   # the workflow: its own
    assert VT.install_gate(repo, head, ARTIFACTS, native=NATIVE) == [stale]
    _tree(repo, {"matlab/package_toolbox.m": "% package (edited)\n"})     # the MATLAB adapter: it and the matlab row
    assert sorted(VT.install_gate(repo, head, ARTIFACTS, native=NATIVE)) == sorted([
        stale, f"install matlab: stale (its inputs or the wheels it installed are not the release's {ARTIFACTS[:12]})"])


def test_an_install_check_program_is_an_input_of_its_install_row_only():
    """The nine install-check programs sit in the adapters' trees (INSTALL_PROGRAMS, the real directories) but no
    adapter builds them: a change of one moves its language's install key, and no forms key, deliberate-mistake key or
    adapter-suite input (2026-12-15: adding them had moved every language's forms and deliberate-mistake key)."""
    assert sorted(VT.INSTALL_PROGRAMS) == sorted(CT.FORMS_ADAPTERS)
    for a, prefix in VT.INSTALL_PROGRAMS.items():
        assert (ROOT / prefix).is_dir(), prefix
    blobs = {"go/mojolearn/x.go": "1" * 40, "rust/mojolearn/src/lib.rs": "2" * 40,
             "src/capi/mojolearn_core.h": "3" * 40}
    blobs.update({prefix + "program": "4" * 40 for prefix in VT.INSTALL_PROGRAMS.values()})
    for a, prefix in VT.INSTALL_PROGRAMS.items():
        moved = dict(blobs, **{prefix + "program": "5" * 40})
        for b in CT.FORMS_ADAPTERS:
            assert VT.forms_key(moved, b) == VT.forms_key(blobs, b), (a, b)
            assert VT.sabotage_key(moved, b) == VT.sabotage_key(blobs, b), (a, b)
            assert not VT.adapter_reads(b, prefix + "program"), (a, b)
            same = VT.install_key(moved, b, ARTIFACTS) == VT.install_key(blobs, b, ARTIFACTS)
            assert same == (a != b), (a, b)


def test_the_gate_refuses_a_missing_failed_skipped_or_partial_c_replay_row_by_name(tmp_path):
    """The C program's replay row (`adapter c`): the gate names (1) a missing row, (2) a failed one, (3) a skipped one
    and one that passed without every conformance case; (4, 5) a stale key never reaches the table (the writer refuses
    it: test_the_repository_copy_is_written_only_all_green_and_names_every_row_that_is_not names `adapter c: missing`,
    and here `adapter c: stale`; the C runner's files and the shared adapter inputs, the header and the manifest, move
    its key: test_every_row_has_a_key_that_moves_only_with_its_own_inputs)."""
    repo = _gate_repo(tmp_path)
    keep = VT.read_table(repo / VT.LATEST)[1][("adapter", "c")]

    def gate():
        return VT.release_gate(repo, SHA, ("cpu",))[1]
    _edit_rows(repo, VT.TABLE, lambda rows: rows.pop(("adapter", "c")))
    assert gate() == ["adapter c: no verdict in the evidence table"]
    for word in ("failed", "skipped"):
        _edit_rows(repo, VT.TABLE, lambda rows: rows.update({("adapter", "c"): dict(keep, verdict=word)}))
        assert len(gate()) == 1 and gate()[0].startswith(f"adapter c: {word} (")
    _edit_rows(repo, VT.TABLE, lambda rows: rows.update({("adapter", "c"): dict(keep, detail="(3s; cases 5 of 90)")}))
    assert gate() == ["adapter c: passed without every conformance case replayed ((3s; cases 5 of 90))"]
    keys = _keyset()
    rows = {r: _row(r[0], r[1], key, detail="(3s; cases all)") for r, key in keys.items()}
    rows[("adapter", "c")]["key"] = "K-older"
    rc, line = VT.write_latest(repo, _job(tmp_path, tier="release", rows=rows, name="stale-c"))
    assert rc == 1 and "adapter c: stale" in line


# ---- 4. tools/cpu_central.sh check <sha> main: the merge gate's pieces ------------------------------------------------

def test_the_merge_gate_is_main_plus_the_evidence_write():
    central = (ROOT / "tools/cpu_central.sh").read_text()
    job = (ROOT / "tools/ops/cpu_box_checks_job.sh").read_text()
    assert "affected|main|release) tier=$1" in central and "verdict_table.py\" --repo \"$ROOT\" write" in central
    assert "affected|main|release) SUITE=all" in job and "--units all" in job
    # the C runner replays every case in the merge gate, and the strict verify stays the release's
    tiers = (ROOT / "tools/ops/check_tiers.py").read_text()
    assert 'a.tier in ("release", "main") or not a.since' in tiers
    # audit w984a (THE RELEASE'S VERIFY SCOPE): the stale units' lanes run strictly, a unit a process; the whole run beside
    # them when every unit is stale; none with the strict word gone when every row is carried
    assert 'none) VERIFY_UNITS=none; VERIFY_STRICT=""' in job
    assert 'all|"$every") VERIFY_UNITS=all; VERIFY_STRICT=1; VERIFY_ROWS=all' in job
    assert "*) VERIFY_UNITS=none; VERIFY_STRICT=1; VERIFY_EACH=$stale; VERIFY_ROWS=$stale" in job
    assert 'cmd=(env MOJOLEARN_VERIFY_EACH="$VERIFY_EACH" bash -c' in job and '--units "${VERIFY_ROWS:-none}"' in job
    assert 'VERIFY_UNITS=${PLAN_UNITS:-none}; VERIFY_STRICT=""; VERIFY_ROWS=$VERIFY_UNITS' in job
    assert '"$VERIFY_STRICT" "$CASE_UNITS" "${SCHED_UNIT_JOBS:-1}" "$TABLE/library-bytes.json") ;;' in job and '"$([ "$TIER" = release ] && echo 1)"' not in job
    smoke_h = (ROOT / "src/capi/tests/smoke_verify.h").read_text()
    assert ('CHECK(!verify_strict() || !strcmp(units, "none"), "MOJOLEARN_VERIFY_STRICT=1 with MOJOLEARN_VERIFY_UNITS=%s'
            in smoke_h)


def _unit_lines(unit, matched=4, differ=0, refused=0, wrong=0, opened=None):
    return (f"capi_smoke: verify units {unit}: exit 0, {matched} matched, {differ} differ, 0 owed, {refused} refused, "
            f"0 unstable\ncapi_smoke: verify units {unit} answers: 1 correct, {wrong} wrong\n"
            + (f"capi_smoke: verify unit {unit} opened {opened}\n" if opened else ""))


def test_a_verify_unit_goes_stale_only_with_a_library_its_lanes_opened(tmp_path):
    """audit w984a (CARRIED BY WHAT IT OPENED, A VERIFY UNIT): the release's processes of one unit each say which built
    libraries they opened; a passed row whose key moved with another library is carried, one whose opened library, runner,
    references or tables moved runs, and so does a row with no such record."""
    libs = {"front": "f1", "cluster": "c1", "linear": "l1", "trees": "t1"}
    units = ("cluster", "linear", "trees")
    rest = {u: ch * 64 for u, ch in zip(units, "abc")}
    # every unit can reach every other: the cell names all of them, and the key moves with any
    specs = {("verify", f"cpu/{u}"): VT.bytes_spec(["front", *units], rest[u]) for u in units}
    keys = {("verify", f"cpu/{u}"): "K1" for u in units} | {("adapter", "c"): "KC"}
    text = (_unit_lines("cluster", opened="cluster,front") + _unit_lines("linear", opened="cluster,front,linear")
            + _unit_lines("trees"))
    table = tmp_path / "table"
    run = _run(tmp_path / "run", {"c": "green (40s; cases all)"}, {}, text)
    VT.update(table, keys, run, OLD, "job1", "cluster,linear,trees", specs=specs, libraries=libs)
    _, rows = VT.read_table(table)
    assert all(rows[k]["verdict"] == "passed" for k in specs)
    assert rows[("verify", "cpu/cluster")]["detail"].startswith("opened_key ")
    assert "opened_key" not in rows[("verify", "cpu/trees")]["detail"]           # its process left no trace

    def runs(libraries, cells=specs, keyed="K2"):
        now = {k: keyed for k in specs}
        got = VT.plan(now, rows, table, adapters=set(), units=True, opened=VT.opened_same(table, cells, libraries))
        return got[0]["verify"]
    assert runs(libs, keyed="K1") == []
    assert runs(dict(libs, trees="t2")) == ["trees"]                              # was: all three
    assert runs(dict(libs, linear="l2")) == ["linear", "trees"]
    assert runs(dict(libs, cluster="c2")) == runs(dict(libs, front="f2")) == ["cluster", "linear", "trees"]
    moved = {**specs, ("verify", "cpu/cluster"): VT.bytes_spec(["front", *units], "d" * 64)}
    assert runs(dict(libs, trees="t2"), moved) == ["cluster", "trees"]            # its references, table or runner
    # the reach itself moving (another unit's seams) is no reason
    narrow = {**specs, ("verify", "cpu/cluster"): VT.bytes_spec(["front", "cluster"], rest["cluster"])}
    assert runs(dict(libs, trees="t2"), narrow) == ["trees"]
    assert runs({}) == list(units)                                                # no library keys: nothing is known
    # an update keeps the carried rows at the commit's key, their record with them; another reading of a trace carries none
    counts = {}
    ran = _run(tmp_path / "run2", {"c": "green (40s; cases all)"}, {}, _unit_lines("trees", opened="front,trees"))
    now = {k: "K2" for k in keys}
    VT.update(table, now, ran, SHA, "job2", "trees", specs=specs, libraries=dict(libs, trees="t2"), counts=counts)
    _, rows = VT.read_table(table)
    assert counts["kept_by_opened"] == 2 and {rows[k]["key"] for k in specs} == {"K2"}
    assert (rows[("verify", "cpu/cluster")]["ran_sha"], rows[("verify", "cpu/trees")]["ran_sha"]) == (OLD, SHA)
    assert runs(dict(libs, trees="t3"), keyed="K3") == ["trees"]
    form, VT.OPENED_FORM = VT.OPENED_FORM, "v0"
    try:
        assert runs(dict(libs, trees="t2"), keyed="K3") == list(units)
    finally:
        VT.OPENED_FORM = form


def test_each_units_own_process_gives_its_row_its_own_verdict(tmp_path, monkeypatch):
    keys = {("verify", f"cpu/{u}"): "K" for u in ("cluster", "linear", "stack", "trees")} | {("adapter", "c"): "KC"}
    monkeypatch.setattr(VT, "unit_names", lambda repo: ["cluster", "linear", "stack", "trees"])
    monkeypatch.setattr(VT, "lane_counts", lambda repo, units: {"cluster": 4, "linear": 4, "trees": 4})

    def verdicts(tag, text, units="cluster,linear,stack,trees"):
        run = _run(tmp_path / tag, {"c": "red (rc 1)"}, {}, text)
        VT.update(tmp_path / f"t-{tag}", keys, run, SHA, tag, units, repo=tmp_path)
        rows = VT.read_table(tmp_path / f"t-{tag}")[1]
        return {n.split("/")[1]: r["verdict"] for (k, n), r in rows.items() if k == "verify"}
    # a differing lane, a wrong answer, a unit with no lane of its own, a process that left no line
    got = verdicts("a", _unit_lines("cluster", differ=1) + _unit_lines("linear") + _unit_lines("stack", matched=0))
    assert got == {"cluster": "failed", "linear": "passed", "stack": "passed", "trees": "failed"}
    assert verdicts("b", _unit_lines("cluster", wrong=1), "cluster") == {"cluster": "failed"}
    assert verdicts("c", _unit_lines("trees", matched=0), "trees") == {"trees": "failed"}      # it holds lanes: none ran
    # beside the whole run (every unit stale) a unit's own failure is its row's
    whole = "capi_smoke: verify 4 lanes: 4 matched, 0 differ, 0 owed, 0 refused, 0 not on this column\n" + ANSWERS
    got = verdicts("d", whole + _unit_lines("cluster", refused=1) + _unit_lines("linear"), "all")
    assert got == {"cluster": "failed", "linear": "passed", "stack": "passed", "trees": "passed"}


def test_a_check_no_runner_plans_is_listed_under_the_table_never_a_row(tmp_path):
    # lane w50-tools: a check marked only for a column no runner plans (`apple`) was named in the job's SUMMARY.md and
    # nowhere in the repository's evidence: the README lists it, neither passed nor failed, and the table has no row
    for rel, mark in (("src/checks/native_tests/gemm_int8_apple_chunk.mojo", "apple"),
                      ("src/checks/native_tests/plain_check.mojo", "cpu gpu")):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(f'"""doc."""\n# native-check: {mark}\n')
    assert VT.not_planned(tmp_path) == {"gemm_int8_apple_chunk": "apple"}
    text = VT.readme(SHA, "main", {}, VT.not_planned(tmp_path))
    assert "## Not run on any column" in text and "- `gemm_int8_apple_chunk` (marked `apple`)" in text
    assert "plain_check" not in text
    assert "Not run on any column" not in VT.readme(SHA, "main", {})


# ---- 5. THE DEVICE COLUMNS (lane w100-gpu-evidence): the device job's keys, plan, update and repository copy ----------

#: ta (core-compiled, reaches no unit), tl (linked: runs in the built library), tu (reaches the split runtime: runs
#: beside the built units)
DEVICE_TREE = {"src/core/split_unit.mojo": "def s() -> Int:\n    return 3\n",
               "src/checks/native_tests/tu.mojo": HEAD + "from core.split_unit import s\n"}
DEV_BUILD = {"front": "f1", "cluster": "c1", "linear": "l1"}
HOST_BUILD = {"front": "h1", "cluster": "hc1", "linear": "hl1"}
L40S = "NVIDIA L40S"


def _device_keys(root: Path, device=DEV_BUILD, host=HOST_BUILD, gpu=L40S, column="sm_89", driver="595.112.07") -> dict:
    library, units = VT.device_library_keys(dict(device) if device else None, dict(host) if host else None)
    rows = VT.compute_device_keys(root.resolve(), column, gpu, ["ta", "tl", "tu"], FLAGS, "900", library, units, ENV,
                                  driver=driver)
    return {(k, n): key for k, n, key, _ in rows}


def test_a_device_key_moves_with_the_libraries_a_check_can_run_in_and_the_gpu_model(tmp_path):
    """THE DEVICE COLUMNS: native rows only; a changed device unit or CPU library makes stale every check that can run
    in it (the linked check and the unit-front one), never the core check that reaches none; the device front moves the
    linked check only (a front program stands in the front's place); the GPU model and the column move every row.
    Without both libraries' build keys a check that runs in them has no key (it always runs, and the write refuses it)."""
    root = tmp_path / "r"
    _tree(root, DEVICE_TREE)
    k1 = _device_keys(root)
    assert set(k1) == {("native", "ta"), ("native", "tl"), ("native", "tu")} and VT.NO_KEY not in k1.values()

    def moved(k2):
        return sorted(n for (_, n) in k1 if k1[("native", n)] != k2[("native", n)])
    assert moved(_device_keys(root)) == []
    assert moved(_device_keys(root, device=dict(DEV_BUILD, cluster="c2"))) == ["tl", "tu"]   # a device unit
    assert moved(_device_keys(root, host=dict(HOST_BUILD, linear="hl2"))) == ["tl", "tu"]    # the CPU library
    assert moved(_device_keys(root, device=dict(DEV_BUILD, front="f2"))) == ["tl"]           # the device front
    assert moved(_device_keys(root, gpu="NVIDIA RTX 4090")) == ["ta", "tl", "tu"]            # another GPU model
    assert moved(_device_keys(root, column="sm_90")) == ["ta", "tl", "tu"]
    # another driver (audit w100a-gpu-evidence: the driver compiles what a check loads): every row is stale
    assert moved(_device_keys(root, driver="580.65.06")) == ["ta", "tl", "tu"]
    # a device the probe could not name is keyed not at all: the job runs every check and updates no table
    for gpu, driver in (("unknown", "595.112.07"), (L40S, "")):
        assert VT.main(["--repo", str(root), "keys", "--sha", SHA, "--tier", "main", "--column", "sm_89", "--gpu", gpu,
                        "--driver", driver, "--out", str(tmp_path / "unknown-keys.tsv")]) == 2
        assert not (tmp_path / "unknown-keys.tsv").exists()
    # one library's build keys missing: no library key at all (a key without the CPU library would carry a pass over
    # a change to it); the linked and the unit-front checks get no key, the core check keeps its own
    assert VT.device_library_keys(DEV_BUILD, None) == (None, None) == VT.device_library_keys(None, HOST_BUILD)
    k3 = _device_keys(root, host=None)
    assert k3[("native", "tl")] == k3[("native", "tu")] == VT.NO_KEY and k3[("native", "ta")] == k1[("native", "ta")]
    assert VT.gpu_word(L40S) == "NVIDIA_L40S" and VT.gpu_word(" ") == "unknown"
    # the CPU column's keys are not these: the same check, keyed for the CPU column, has another key
    cpu = {n: key for k, n, key, _ in _keys(root, _git(root, "rev-parse", "HEAD")) if k == "native"}
    assert cpu["ta"] != k1[("native", "ta")]


def test_a_device_check_goes_stale_only_for_its_program_or_a_library_it_opened(tmp_path):
    """lane w984 (CARRIED BY WHAT IT OPENED, A DEVICE COLUMN): a passed device check whose key moved with some library is
    carried when none of the libraries its process opened moved: the device's own, the CPU column's (device='cpu') and,
    on a fast column, the target's identical one. Another GPU model, driver or program, or no record, runs it."""
    root, tree = tmp_path / "r", tmp_path / "tree"
    _tree(root, DEVICE_TREE)
    shutil.copytree(root / "src", tree)

    def keyed(device=DEV_BUILD, host=HOST_BUILD, identical=None, gpu=L40S, driver="595.112.07", column="sm_89"):
        library, units = VT.device_library_keys(dict(device), dict(host), identical)
        specs: dict = {}
        rows = VT.compute_device_keys(root.resolve(), column, gpu, ["ta", "tl", "tu"], FLAGS, "900", library, units, ENV,
                                      check_tree=tree, driver=driver, specs=specs)
        return {(k, n): key for k, n, key, _ in rows}, specs, VT.device_libraries(device, host, identical)

    def table_of(name, opened, **kw):
        keys, specs, libs = keyed(**kw)
        assert set(specs) == {("native", "tl"), ("native", "tu")}   # ta compiles its own code and opens no library
        assert specs[("native", "tl")].startswith("*|") and specs[("native", "tu")].startswith("*units|")
        run = _device_run(tmp_path / f"run-{name}", {"ta": 0, "tl": 0, "tu": 0})
        for check, line in opened.items():
            path = run / f"results/{check}.txt"
            path.write_text(VT.with_head_line(path.read_text(), VT.OPENED_LINE, line))
        table = tmp_path / f"table-{name}"
        VT.update(table, keys, run, OLD, run.name, native_dir=run, specs=specs, libraries=libs,
                  head=VT.device_head(kw.get("column", "sm_89"), L40S, "595.112.07"))
        return table

    def runs(table, **kw):
        now, specs, libs = keyed(**kw)
        _, rows = VT.read_table(table)
        return VT.plan(now, rows, table, opened=VT.opened_same(table, specs, libs))[0]["native"]
    t = table_of("a", {"tl": "cluster,cpu:front,cpu:linear,front", "tu": "front,linear"})
    assert runs(t) == []
    assert runs(t, device=dict(DEV_BUILD, cluster="c2")) == ["tl"]
    assert runs(t, device=dict(DEV_BUILD, linear="l2")) == ["tu"]
    assert runs(t, device=dict(DEV_BUILD, front="f2")) == ["tl"]            # tu's own program stands in the front's place
    assert runs(t, host=dict(HOST_BUILD, cluster="hc2")) == []              # a CPU unit neither opened
    assert runs(t, host=dict(HOST_BUILD, linear="hl2")) == ["tl"]           # the device's `linear` is not the CPU's
    assert runs(t, gpu="NVIDIA RTX 4090") == runs(t, driver="580.65.06") == ["ta", "tl", "tu"]
    # no record, or a name no key has: decided by its key
    t = table_of("b", {"tu": "front,cpu:core_sm_80_fast"})
    assert runs(t) == [] and runs(t, host=dict(HOST_BUILD, cluster="hc2")) == ["tl", "tu"]
    # a fast column: the identical library beside it is in the key, and a check that opened it goes stale with it alone
    ident = {"front": "i1", "cluster": "ic1", "linear": "il1"}
    fast = dict(column="sm_89_fast", identical=ident)
    t = table_of("c", {"tl": "front,identical:cluster,identical:front", "tu": "cluster,front"}, **fast)
    moved = dict(fast, identical=dict(ident, cluster="ic2"))
    assert keyed(**moved)[0][("native", "tu")] != keyed(**fast)[0][("native", "tu")]
    assert runs(t, **moved) == ["tl"] and runs(t, **dict(fast, identical=dict(ident, linear="il2"))) == []
    # without both build key sets nothing is carried by what it opened
    assert VT.device_libraries(DEV_BUILD, None) == VT.device_libraries(None, HOST_BUILD) == {}


def _device_table(path: Path, rows: dict, job="nvc-old-20261213T080000Z-aaaaaa") -> Path:
    VT.write_table(path, rows, sha=OLD, job=job, column="sm_89", gpu="NVIDIA_L40S", driver="595.112.07")
    for (_k, n), row in rows.items():
        (path / "logs/native").mkdir(parents=True, exist_ok=True)
        rc = 0 if row["verdict"] == "passed" else 1
        (path / f"logs/native/{n}.txt").write_text(f"check: {n}\nrc: {rc}\nseconds: 10\n--- first error ---\n")
        (path / f"logs/native/{n}.log").write_text(f"log of {n} on the device\n")
    return path


def test_a_device_plan_carries_a_passed_row_of_the_same_key_and_reruns_a_stale_one(tmp_path):
    """The device job's plan (the same `plan`, --adapters ''): ta passed at its key is carried (its stored result
    written, marked reused), tl's key moved (a unit of the library it runs in changed), tu has no row: both run. The
    same pass on another GPU model is not carried."""
    root = tmp_path / "r"
    _tree(root, DEVICE_TREE)
    keys = _device_keys(root)
    moved = _device_keys(root, device=dict(DEV_BUILD, cluster="c2"))
    table = _device_table(tmp_path / "table", {
        ("native", "ta"): _row("native", "ta", keys[("native", "ta")], log="logs/native/ta.log"),
        ("native", "tl"): _row("native", "tl", keys[("native", "tl")], log="logs/native/tl.log")})
    (tmp_path / "planned.txt").write_text("ta\ntl\ntu\n")

    def plan(tag, now):
        path = tmp_path / f"keys-{tag}.tsv"
        VT.write_keys(path, SHA, "main", [(k, n, key, "") for (k, n), key in sorted(now.items())], column="sm_89",
                      gpu="NVIDIA_L40S", filter="*")
        out, res = tmp_path / f"ev-{tag}", tmp_path / f"res-{tag}"
        assert VT.main(["plan", "--keys", str(path), "--table", str(table), "--out", str(out), "--native",
                        str(tmp_path / "planned.txt"), "--adapters", "", "--results", str(res / "results"),
                        "--cores", "2"]) == 0
        return out, res
    out, res = plan("moved", moved)
    assert (out / "run-native.txt").read_text() == "tl\ntu\n"
    assert (out / "run-adapters.txt").read_text().strip() == "" and (out / "run-units.txt").read_text().strip() == "none"
    r = ncr.parse_result(res / "results/ta.txt")
    assert r["rc"] == 0 and r["reused"].startswith(OLD) and not (res / "results/tl.txt").exists()
    assert "CARRIED native ta passed" in (out / "carried.txt").read_text()
    out, _ = plan("other-gpu", _device_keys(root, gpu="NVIDIA RTX 4090"))
    assert (out / "run-native.txt").read_text() == "ta\ntl\ntu\n"
    # nothing stale: nothing runs (the job then builds nothing, no library and no program)
    _device_table(table, {r: _row("native", r[1], k, log=f"logs/native/{r[1]}.log") for r, k in keys.items()})
    out, _ = plan("same", keys)
    assert (out / "run-native.txt").read_text() == ""


def _device_run(path: Path, native: dict, reused=()) -> Path:
    """A device job's results directory: results/ and logs/ at its top (tools/ops/native_checks_gpu_job.sh)."""
    (path / "results").mkdir(parents=True, exist_ok=True)
    (path / "logs").mkdir(parents=True, exist_ok=True)
    for name, rc in native.items():
        (path / f"results/{name}.txt").write_text(f"check: {name}\nrc: {rc}\nseconds: 4\n--- first error ---\n"
                                                  f"{'FAIL [ 0.1 ] test_d' if rc else ''}\n")
        (path / f"logs/{name}.log").write_text(f"{name} ran on the device\n")
    for name in reused:
        (path / f"results/{name}.txt").write_text(f"check: {name}\nreused: {OLD} 2026-12-13\nrc: 0\n--- first error ---\n")
    (path / "results/build-gpu.txt").write_text("check: build-gpu\nrc: 0\nseconds: 300\n--- first error ---\n")
    return path


def test_a_filtered_device_run_updates_only_the_rows_it_really_ran(tmp_path):
    """NC_FILTER: the job keys and plans only the filtered checks; `update` records only the rows that really ran
    (a carried row keeps its old run, an unplanned or unrun one is not added, the build's result is no row), and the
    table's header names the column, the GPU model and the driver."""
    keys = {("native", "ta"): "K-ta", ("native", "tl"): "K-tl", ("native", "tu"): "K-tu"}
    table = _device_table(tmp_path / "table", {("native", "tl"): _row("native", "tl", "K-tl", log="logs/native/tl.log")})
    run = _device_run(tmp_path / "nvc-lane-20261214T100000Z-bbbbbb", {"ta": 0}, reused=("tl",))
    n, total = VT.update(table, keys, run, SHA, run.name, native_dir=run, head=VT.device_head("sm_89", L40S, "595.1"))
    head, rows = VT.read_table(table)
    assert (n, total) == (1, 2) and set(rows) == {("native", "ta"), ("native", "tl")}
    assert rows[("native", "ta")]["ran_sha"] == SHA and rows[("native", "ta")]["log"] == "logs/native/ta.log"
    assert rows[("native", "tl")]["ran_sha"] == OLD                            # carried: untouched
    assert (head["column"], head["gpu"], head["driver"]) == ("sm_89", "NVIDIA_L40S", "595.1")
    assert (table / "logs/native/ta.txt").is_file() and (table / "logs/native/tl.txt").is_file()
    assert VT.device_head("cpu", L40S, "1") == {}                              # the CPU table's header is unchanged


def test_the_merge_takes_the_later_run_of_each_row_and_refuses_another_column(tmp_path):
    early, late = "nvc-a-20261214T090000Z-aaaaaa", "nvc-b-20261214T120000Z-bbbbbb"
    pod = _device_table(tmp_path / "pod", {("native", "ta"): _row("native", "ta", "K1", "failed",
                                                                   log="logs/native/ta.log")}, job=early)
    _, rows = VT.read_table(pod)
    rows[("native", "ta")]["job"] = early
    VT.write_table(pod, rows, sha=OLD, job=early, column="sm_89", gpu="NVIDIA_L40S", driver="1")
    mac = _device_table(tmp_path / "mac", {r: dict(_row("native", r[1], "K1", log=f"logs/native/{r[1]}.log"), job=late)
                                           for r in (("native", "ta"), ("native", "tl"))}, job=late)
    assert VT.merge(pod, mac)[:2] == (2, 2)
    _, rows = VT.read_table(pod)
    assert rows[("native", "ta")]["verdict"] == "passed" and rows[("native", "ta")]["job"] == late
    assert (pod / "logs/native/tl.txt").is_file() and (pod / "logs/native/tl.log").read_text() == "log of tl on the device\n"
    assert VT.merge(pod, mac)[0] == 0                                          # the same runs: nothing taken
    assert VT.merge(mac, pod)[0] == 0                                          # never an earlier run over a later one
    other = tmp_path / "amd"
    VT.write_table(other, {}, sha=OLD, job=late, column="gfx942", gpu="MI300X", driver="1")
    n, _, why = VT.merge(other, mac)
    assert n == 0 and "is of column sm_89" in why
    assert VT.stamp({"job": "nvc1c-0001", "ran_date": "2026-12-14"}) == "20261214T000000Z"


def _device_job(tmp_path: Path, keys: dict, rows: dict, name: str, filt="*", planned=None) -> Path:
    """A fetched device job: res/{planned.txt, verdict-table/{keys.tsv (column sm_89), table/}} as the pod leaves it
    (PLANNED: the job's planned checks, default the keys' names)."""
    ev = tmp_path / name / "res" / "verdict-table"
    VT.write_keys(ev / "keys.tsv", SHA, "main", [(k, n, key, "") for (k, n), key in sorted(keys.items())],
                  column="sm_89", gpu="NVIDIA_L40S", driver="595.112.07", filter=filt)
    (ev.parent / "planned.txt").write_text("".join(f"{n}\n" for n in (planned if planned is not None
                                                                      else sorted(n for _k, n in keys))))
    _device_table(ev / "table", rows, job=f"nvc-{name}-20261214T110000Z-cccccc")
    for (_k, n) in rows:
        (ev / f"table/logs/native/{n}.log").write_text(
            f"/root/cpu-checks/wt/x/src/a.mojo:2: ok\nAPI_TOKEN=s\n{n} gpu\n"
            f"/root/mojolearn-measure/box-out/nvc-measure-20261214T120502Z-a905ed.work/bin/tsgen/ts_{n}.mojo:3: built\n")
    return tmp_path / name


def test_the_device_write_refuses_a_failed_or_missing_row_and_keeps_the_other_columns_files(tmp_path):
    """`write` of a device job: docs/tests/latest/verdicts-sm_89.tsv and logs/sm_89/ only when every planned row is
    present, of its key and passed and the job was not filtered (else nothing written, every row named); the CPU
    column's files stay; the CPU write keeps the device column's; README.md states each column; the Mac's copy takes
    the job's table, red rows included; the committed copy seeds a new pod's table."""
    repo = tmp_path / "repo"
    assert VT.write_latest(repo, _job(tmp_path, name="cpu"))[0] == 0                      # the CPU column first
    dest = repo / "docs/tests/latest"
    cpu_files = {p: p.read_bytes() for p in dest.rglob("*") if p.is_file() and p.name != "README.md"}
    keys = {("native", "ta"): "D-ta", ("native", "tb"): "D-tb", ("native", "tl"): "D-tl"}
    rows = {r: _row("native", r[1], k, log=f"logs/native/{r[1]}.log") for r, k in keys.items()}
    bad = dict(rows)
    bad[("native", "tb")] = _row("native", "tb", "D-tb", "failed", detail="FAIL [ 0.1 ] test_d", log="logs/native/tb.log")
    del bad[("native", "tl")]
    copy = tmp_path / "mac-tables"
    rc, line = VT.write_latest(repo, _device_job(tmp_path, keys, bad, "red"), table_copy=copy)
    assert rc == 1 and "native tb: failed at 0000000000" in line and "native tl: missing" in line
    assert not (dest / "verdicts-sm_89.tsv").exists() and not (dest / "logs/sm_89").exists()
    assert VT.read_table(copy / "sm_89/table")[1][("native", "tb")]["verdict"] == "failed"   # the Mac's copy took it
    rc, line = VT.write_latest(repo, _device_job(tmp_path, keys, rows, "filtered", filt="spectral_*"))
    assert rc == 1 and "filtered to spectral_*" in line and not (dest / "verdicts-sm_89.tsv").exists()
    # a check the job planned but keyed no row for never vanishes from a green table (audit w100a-gpu-evidence)
    rc, line = VT.write_latest(repo, _device_job(tmp_path, keys, rows, "unkeyed", planned=["ta", "tb", "tl", "tz"]))
    assert rc == 1 and "native tz: planned by the job, no key row" in line and not (dest / "verdicts-sm_89.tsv").exists()
    # `write --device` (tools/nvidia_central.sh evidence) refuses a CPU column job: its write is cpu_central's
    rc, line = VT.write_latest(repo, _job(tmp_path, name="cpu-on-device"), device_only=True)
    assert rc == 1 and "tools/cpu_central.sh evidence" in line
    # all green: the device column written, the CPU column's files untouched
    assert VT.write_latest(repo, _device_job(tmp_path, keys, rows, "green"))[0] == 0
    table = (dest / "verdicts-sm_89.tsv").read_text().splitlines()
    assert table[0] == f"# {VT.FORMAT} sha {SHA} tier main column sm_89 gpu NVIDIA_L40S driver 595.112.07"
    head, written = VT.read_table(dest, "verdicts-sm_89.tsv")
    assert written[("native", "ta")]["log"] == "logs/sm_89/native/ta.log"
    log = (dest / "logs/sm_89/native/ta.log").read_text()
    assert "API_TOKEN" not in log and "/root/cpu-checks" not in log and "ta gpu" in log
    assert "/root/mojolearn-" not in log and "box-out/nvc-measure-20261214T120502Z-a905ed.work/bin/tsgen/ts_ta.mojo" in log
    assert (dest / "logs/sm_89/native/ta.txt").is_file()
    assert {p: p.read_bytes() for p in cpu_files} == cpu_files
    readme = (dest / "README.md").read_text()
    assert f"This directory shows that commit `{SHA}`" in readme and "## Device column `sm_89`" in readme
    assert "GPU: `NVIDIA_L40S`, driver `595.112.07`" in readme and "- 3 native checks, every one passed" in readme
    # the CPU column written again: the device column's files stay, and the README still states them
    assert VT.write_latest(repo, _job(tmp_path, name="cpu2"))[0] == 0
    assert (dest / "verdicts-sm_89.tsv").is_file() and (dest / "logs/sm_89/native/ta.log").is_file()
    assert "## Device column `sm_89`" in (dest / "README.md").read_text()
    # the committed copy seeds a new pod's table (logs back under logs/), and plans carry from it
    assert VT.main(["--repo", str(repo), "merge", "--table", str(tmp_path / "new-pod"), "--from-repo", "--column",
                    "sm_89"]) == 0
    _, seeded = VT.read_table(tmp_path / "new-pod")
    assert seeded[("native", "ta")]["log"] == "logs/native/ta.log" and (tmp_path / "new-pod/logs/native/ta.txt").is_file()
    assert VT.main(["--repo", str(repo), "merge", "--table", str(tmp_path / "x"), "--from-repo", "--column",
                    "native"]) == 2


def test_the_import_takes_a_finished_device_job_as_the_rows_it_ran_at_its_sha(tmp_path):
    """THE SEED: a finished job's results (job-nvc1c-0001 had no table) become rows at its sha with a keys file of that
    sha; the build's result is no row; a keys file of another sha, of another GPU model or driver, of another compiler,
    of a tree that is not that commit (but the evidence tooling, SEED_OVERLAY), with no tree record, or for a dirty run,
    is refused (audit w100a-gpu-evidence)."""
    root = tmp_path / "r"
    sha = _tree(root, dict(DEVICE_TREE, **{VT.SEED_OVERLAY[0]: "# the commit's own evidence tooling\n"}))
    run = _device_run(tmp_path / "job-nvc1c-0001/final", {"ta": 0, "tl": 1})
    (run / "source-commit.txt").write_text(sha + "\n")
    notes = ("host: a7c44e0533b7 NVIDIA L40S, 595.112.07\n"
             f"source: {sha} (synced commit (box HEAD x is its merge base; worktree_dirty=0, patch sha256 y))\n")
    (run / "notes.txt").write_text(notes)
    (run / "compiler-version.log").write_text("1700 tcmalloc warning\nMojo 1.2.0 (2016d0cd)\n")
    # the keys job's results: verdict-table/{keys.tsv, tree-blobs.tsv} and its compiler line; its tree is the commit
    # with the evidence tooling checked out over it (SEED_OVERLAY may differ, nothing else)
    kjob = tmp_path / "keys-job"
    keys = kjob / "verdict-table" / "keys.tsv"
    rows = [("native", "ta", "K-ta", ""), ("native", "tl", "K-tl", ""), ("native", "tu", "K-tu", "")]
    VT.write_keys(keys, sha, "main", rows, column="sm_89", gpu="NVIDIA_L40S", driver="595.112.07", filter="*")
    (kjob / "compiler-version.log").write_text("Mojo 1.2.0 (2016d0cd)\n")
    blobs = VT.worktree_blobs(root)
    assert blobs and VT.seed_tree_problems(root, sha, blobs) == []
    VT.write_blobs(keys.parent / VT.TREE_BLOBS, dict(blobs, **{VT.SEED_OVERLAY[0]: "f" * 40}))
    table = tmp_path / "mac/sm_89/table"
    assert VT.main(["--repo", str(root), "import", "--keys", str(keys), "--run", str(run), "--table", str(table),
                    "--job", "nvc1c-0001", "--date", "2026-12-14"]) == 0
    head, got = VT.read_table(table)
    assert set(got) == {("native", "ta"), ("native", "tl")}                       # tu never ran: no row
    assert got[("native", "ta")]["verdict"] == "passed" and got[("native", "tl")]["verdict"] == "failed"
    assert {(r["ran_sha"], r["ran_date"], r["job"]) for r in got.values()} == {(sha, "2026-12-14", "nvc1c-0001")}
    assert (head["column"], head["gpu"], head["driver"]) == ("sm_89", "NVIDIA_L40S", "595.112.07")
    # the case-count reference names the check's own file AT THE RUN'S SHA
    assert VT.own_sha((table / "logs/native/ta.txt").read_text()) == VT.bincache_sha(root / "src/checks/native_tests/ta.mojo")

    def refused(tag, want):
        rc, line = VT.import_run(root, keys, run, tmp_path / tag, "nvc1c-0001")
        assert rc == 1 and want in line and not (tmp_path / tag).exists(), line
    VT.write_keys(keys, OLD, "main", rows, column="sm_89", gpu="NVIDIA_L40S", driver="595.112.07", filter="*")
    refused("t2", "a keys file of the run's own commit is needed")
    VT.write_keys(keys, sha, "main", rows, column="sm_89", gpu="NVIDIA_RTX_4090", driver="595.112.07", filter="*")
    refused("t3", "ran on NVIDIA_L40S")
    VT.write_keys(keys, sha, "main", rows, column="sm_89", gpu="NVIDIA_L40S", driver="580.65.06", filter="*")
    refused("t4", "ran on driver 595.112.07")
    VT.write_keys(keys, sha, "main", rows, column="sm_89", gpu="NVIDIA_L40S", driver="595.112.07", filter="*")
    (kjob / "compiler-version.log").write_text("Mojo 1.3.0 (aaaa)\n")
    refused("t5", "the run's compiler is `Mojo 1.2.0 (2016d0cd)`")
    (kjob / "compiler-version.log").write_text("Mojo 1.2.0 (2016d0cd)\n")
    # a product file of the keys job's tree that is not the commit's: its keys are of other inputs
    VT.write_blobs(keys.parent / VT.TREE_BLOBS, dict(blobs, **{"src/core/a.mojo": "e" * 40}))
    refused("t6", "src/core/a.mojo: other bytes in the keys job's tree")
    (keys.parent / VT.TREE_BLOBS).unlink()
    refused("t7", "the keys job recorded no tree")
    VT.write_blobs(keys.parent / VT.TREE_BLOBS, blobs)
    (run / "notes.txt").write_text(notes.replace("worktree_dirty=0", "worktree_dirty=1"))
    refused("t8", "a dirty sync")
    (run / "notes.txt").write_text("source: x\n")
    refused("t9", "names no GPU model and driver")
    (run / "notes.txt").write_text(notes)
    VT.write_keys(keys, sha, "main", rows)                                       # a CPU column's keys
    refused("t10", "no device column's keys")


def test_the_device_job_keys_and_plans_before_it_builds_and_updates_only_after_its_runs():
    job = (ROOT / "tools/ops/native_checks_gpu_job.sh").read_text()
    at = [job.index(s) for s in ("verdict_table.py blobs --out", "tools/generated_sources.py prepare",
                                 "verdict_table.py keys --sha",
                                 "NC_KEYS_ONLY=1: the keys only, no build",
                                 "verdict_table.py plan --keys", "bash tools/ops/native_testsuite.sh build gpu",
                                 'xargs -a "$RUN_LIST"', "verdict_table.py update --table")]
    assert at == sorted(at)                             # the seed's tree record before any generator writes
    assert '--gpu "$GPU_MODEL" --driver "$GPU_DRIVER"' in job and '&& cp -R "$TABLE" "$EV/table"' in job
    assert 'merge --table "$TABLE" --from "$NC_TABLE_SEED" --column "$COLUMN"' in job and "flock 9" not in job.replace(
        "then flock 9; fi", "")                         # every lock through tlock (no flock on macOS)
    assert 'if [ "$nrun" -gt 0 ]; then' in job          # nothing stale: no build, no library
    assert 'IN_FILTER_FILE="$([ "$RUN_LIST" = "$RES/planned.txt" ] || echo "$RUN_LIST")"' in job
    assert '--native-dir "$RES"' in job and "printf '%s\\n' 'verdict-table/*' >> \"$RES/persist-keep.txt\"" in job
    assert 'merge --table "$TABLE" --from-repo --column "$COLUMN"' in job and 'merge --table "$TABLE" --from "$NC_TABLE_SEED"' in job
    assert 'read -r COLUMN LIBDIR LIBFRONT < <(bash tools/ops/native_testsuite.sh lib gpu)' in job   # column-generic
    central = (ROOT / "tools/nvidia_central.sh").read_text()
    assert 'write --run "$src" --device --table-copy "$NVC_HOME/tables"' in central and 'NC_TABLE_SEED=$seed/table' in central
    assert 'grep -l "^$id"$' in central and "COPYFILE_DISABLE=1 tar" in central   # the whole id; no ._ files


def test_the_tamper_line_is_read_in_both_wordings():
    """The C program's tamper line was reworded on 2026-12-14; the unchanged pattern then read a green verify smoke as
    "tamper not run" and refused the table. Both wordings, and the form whose parenthesis carries a reason, are read."""
    old = "capi_smoke: verify tamper MinMaxScaler outcome differs (untampered matched)"
    new = ("capi_smoke: verify tamper MinMaxScaler digest differs from this run's untampered digest; "
           "outcome differs (untampered matched)")
    stale = ("capi_smoke: verify tamper MinMaxScaler digest differs from this run's untampered digest; "
             "outcome differs (untampered differs: a stale or missing reference, so the outcome proves nothing)")
    assert VT._C_TAMPER.search(old).groups() == ("differs", "matched")
    assert VT._C_TAMPER.search(new).groups() == ("differs", "matched")
    assert VT._C_TAMPER.search(stale).groups() == ("differs", "differs")
    assert VT._C_TAMPER.search("capi_smoke: verify units nnscvi: exit 0, 5 matched") is None


def test_the_framework_rows_move_with_the_wheels_the_framework_tests_and_adapters_only():
    """THE FRAMEWORK ROWS (2026-12-16): an extra and side's row moves with the wheels' bytes (artifacts), the framework
    tests, the package's pytest settings, the adapters' sources and the checkers the adapters step runs; never with
    the smoke's own runner, the forms test or another language. The framework tests move no forms or install key."""
    blobs = {"python_capi/tests/framework/test_anndata_adapter.py": "1" * 40,
             "python_capi/tests/framework/conftest.py": "2" * 40, "python_capi/tests/conftest.py": "3" * 40,
             "python_capi/mojolearn_capi/adapters/anndata.py": "4" * 40, "tools/check_anndata_adapter.py": "5" * 40,
             "python_capi/pyproject.toml": "6" * 40, "tools/ops/wheel_verify_smoke.py": "7" * 40,
             "python_capi/tests/test_stub_forms.py": "8" * 40, "go/mojolearn/x.go": "9" * 40}
    base = VT.framework_key(blobs, "anndata@cpu", ARTIFACTS)
    for path in ("python_capi/tests/framework/test_anndata_adapter.py", "python_capi/tests/framework/conftest.py",
                 "python_capi/tests/conftest.py", "python_capi/mojolearn_capi/adapters/anndata.py",
                 "tools/check_anndata_adapter.py", "python_capi/pyproject.toml"):
        assert VT.framework_key(dict(blobs, **{path: "0" * 40}), "anndata@cpu", ARTIFACTS) != base, path
    for path in ("tools/ops/wheel_verify_smoke.py", "python_capi/tests/test_stub_forms.py", "go/mojolearn/x.go"):
        assert VT.framework_key(dict(blobs, **{path: "0" * 40}), "anndata@cpu", ARTIFACTS) == base, path
    assert VT.framework_key(blobs, "anndata@cpu", "b" * 64) != base
    assert VT.framework_key(blobs, "anndata@gpu", ARTIFACTS) != base
    moved = dict(blobs, **{"python_capi/tests/framework/test_anndata_adapter.py": "0" * 40})
    assert VT.forms_key(moved, "python") == VT.forms_key(blobs, "python")
    assert VT.install_key(moved, "python", ARTIFACTS) == VT.install_key(blobs, "python", ARTIFACTS)


def _linked_run(path: Path, vendor: str, names=None, rc=None, artifacts=ARTIFACTS, commit=None) -> Path:
    """A GPU gate job's install-linked/ (tools/ops/install_checks.sh under INSTALL_EXPECT_AUTO): rc/, seconds/, logs/ and
    detail/ of the VENDOR's rows (or NAMES), artifacts.sha256 and commit."""
    names = names or [f"{x}-{vendor}" for x in VT.LINKED_LANGUAGES] + ([VT.BOUND] if vendor == "hip" else [])
    for d in ("rc", "seconds", "logs", "detail"):
        (path / d).mkdir(parents=True, exist_ok=True)
    for n in names:
        (path / "rc" / n).write_text((rc or {}).get(n, "0") + "\n")
        (path / "seconds" / n).write_text("9\n")
        (path / "logs" / f"{n}.log").write_text(f"INSTALL_CHECK {n}\n")
        (path / "detail" / n).write_text(f"version 0.9.2, vendor {vendor} ({n})\n")
    if artifacts is not None:
        (path / "artifacts.sha256").write_text(artifacts + "\n")
    (path / "commit").write_text((commit or "") + "\n")
    return path


def test_the_linked_rows_are_written_beside_the_others_and_the_publish_gate_wants_them(tmp_path):
    """THE LINKED ROWS: a GPU gate's go-hip, rust-cuda, ..., bound-hip are written by vendor, red or unnamed refused;
    no write touches another's rows or logs; each vendor's are asked for by its own gate step and all of them at the
    publish gate; another commit, other wheels or a changed input is named."""
    repo = _gate_repo(tmp_path)
    _tree(repo, {"adapters/select/mojolearn_select.c": "#define SEL_LINKED_AMD 1\n"})
    head = _git(repo, "rev-parse", "HEAD")
    cuda = [f"{x}-cuda" for x in VT.LINKED_LANGUAGES]
    hip = [f"{x}-hip" for x in VT.LINKED_LANGUAGES] + ["bound-hip"]
    assert VT.write_install(repo, _install_run(tmp_path / "linux", commit=head))[0] == 0
    linux = VT.read_table(repo / VT.LATEST, VT.INSTALL_TABLE)[1]
    assert VT.install_gate(repo, head, ARTIFACTS) == []          # build-linux asks for none of them
    problems = VT.install_gate(repo, head, ARTIFACTS, linked=("cuda", "hip"), languages=False)
    assert [p.split(":")[0] for p in problems] == [f"install {n}" for n in cuda + hip]
    assert "gate-amd" in problems[-1] and "--unit hip" in problems[-1] and "--unit cuda" in problems[0]
    # nothing is written from a red row, from a missing one, or from a run that names no wheels or another commit
    for bad in (_linked_run(tmp_path / "r1", "hip", rc={"bound-hip": "3"}, commit=head),
                _linked_run(tmp_path / "r2", "hip", names=hip[:-1], commit=head),
                _linked_run(tmp_path / "r3", "hip", artifacts=None, commit=head),
                _linked_run(tmp_path / "r4", "hip", commit="e" * 40)):
        assert VT.write_install(repo, bad, unit="hip")[0] == 1
    assert VT.read_table(repo / VT.LATEST, VT.INSTALL_TABLE)[1] == linux
    assert VT.main(["--repo", str(repo), "install", "--unit", "hip", "--job", "amd-1",
                    "--run", str(_linked_run(tmp_path / "hip", "hip", commit=head))]) == 0
    assert VT.install_gate(repo, head, ARTIFACTS, linked=("hip",), languages=False) == []
    assert VT.write_install(repo, _linked_run(tmp_path / "cuda", "cuda", commit=head), unit="cuda")[0] == 0
    rows = VT.read_table(repo / VT.LATEST, VT.INSTALL_TABLE)[1]
    assert {k: rows[k] for k in linux} == linux                   # the Linux build's rows, untouched
    assert rows[("install", "go-hip")]["job"] == "amd-1" and "vendor hip" in rows[("install", "go-hip")]["detail"]
    assert VT.install_gate(repo, head, ARTIFACTS, linked=("cuda", "hip")) == []
    # the Linux build's, the toolbox's and the Mac's writes keep them, logs included
    assert VT.write_install(repo, _install_run(tmp_path / "linux2", commit=head))[0] == 0
    assert VT.write_install(repo, _mltbx_run(tmp_path / "m", commit=head), unit=VT.MLTBX)[0] == 0
    assert VT.write_brew(repo, _brew_run(tmp_path / "b", commit=head))[0] == 0
    logs = repo / VT.LATEST / "logs/install"
    assert all((logs / f"{n}.log").is_file() for n in cuda + hip + ["go", "mltbx"])
    assert sorted(n for _, n in VT.read_table(repo / VT.LATEST, VT.INSTALL_TABLE)[1]) == sorted(VT.GATE_INSTALL_ROWS)
    assert VT.install_gate(repo, head, ARTIFACTS, brew=MAC_ARTIFACTS, native=NATIVE, linked=("cuda", "hip")) == []
    # executed at another commit than the release's, and of other wheels
    for problems in (VT.install_gate(repo, "e" * 40, ARTIFACTS, linked=("cuda", "hip"), languages=False),
                     VT.install_gate(repo, head, "b" * 64, linked=("cuda", "hip"), languages=False)):
        assert [p.split(":")[0] for p in problems] == [f"install {n}" for n in cuda + hip]


def test_a_linked_rows_key_holds_its_languages_files_and_the_linked_default(tmp_path):
    repo = _gate_repo(tmp_path)
    switch = "adapters/select/mojolearn_select.c"
    _tree(repo, {switch: "#define SEL_LINKED_AMD 1\n"})
    head = _git(repo, "rev-parse", "HEAD")
    for v in VT.LINKED_VENDORS:
        assert VT.write_install(repo, _linked_run(tmp_path / v, v, commit=head), unit=v)[0] == 0

    def stale():
        return sorted(p.split(":")[0][len("install "):] for p in VT.install_gate(
            repo, head, ARTIFACTS, linked=("cuda", "hip"), languages=False))
    assert stale() == []
    _tree(repo, {"go/mojolearn/x.go": "package mojolearn // edited\n"})
    assert stale() == ["go-cuda", "go-hip"]
    _tree(repo, {"cpp/include/mojolearn/x.hpp": "// edited\n"})                  # the bound row runs the C++ program
    assert stale() == ["bound-hip", "cpp-cuda", "cpp-hip"]                       # (_tree wrote the Go file back)
    _tree(repo, {switch: "#define SEL_LINKED_AMD 0\n"})                          # every row; and no bound row is wanted
    assert stale() == sorted(set(VT.LINKED_ROWS) - {VT.BOUND})
    # with the switch at 0 the AMD run makes no bound row: its write needs none and takes the old one away
    head = _git(repo, "rev-parse", "HEAD")
    run = _linked_run(tmp_path / "off", "hip", names=[f"{x}-hip" for x in VT.LINKED_LANGUAGES], commit=head)
    assert VT.write_install(repo, run, unit="hip")[0] == 0
    assert ("install", VT.BOUND) not in VT.read_table(repo / VT.LATEST, VT.INSTALL_TABLE)[1]
    assert VT.install_gate(repo, head, ARTIFACTS, linked=("hip",), languages=False) == []

# SPDX-License-Identifier: Apache-2.0
"""tools/ops/api_coverage_audit.py on a small fixture tree: the verify, route, guard, fault and declared columns, the
gaps that make it exit 1, and the same rows from one worker and from two."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))
import api_coverage_audit as A  # noqa: E402


def write(root, rel, text):
    # a source path is import-root-relative and lives under src/ (2026-12-09); tools/ paths stay at the root
    path = root / rel if rel.startswith("tools/") else root / "src" / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def coverage_tsv(rows):
    """core/verify_coverage.tsv of ROWS (name, kind, own, covered, lanes, why): the generator's header, no refusals."""
    return ("# GENERATED (a fixture)\nname\tkind\town\tcovered\tlanes\trefused_by\twhy\n"
            + "".join("%s\t%s\t%d\t%d\t%s\t\t%s\n" % r for r in rows))


def tree(tmp_path, with_bad=True, declared=""):
    t = tmp_path / "tree"
    functions = [{"name": "good_fn", "path": "m.good_fn", "module": "m", "devices": ["cpu", "gpu"]}]
    if with_bad:
        functions.append({"name": "bad_fn", "path": "m.bad_fn", "module": "m", "devices": ["cpu", "gpu"]})
    manifest = {
        "estimators": [
            {"name": "Foo", "family": "ALPHA", "devices": ["cpu", "gpu"], "routed": True, "c_pending": None,
             "methods": [{"name": "fit", "op": "FIT"}, {"name": "predict", "op": "PREDICT"}]},
            {"name": "Bar", "family": "BETA", "devices": ["cpu"], "routed": True, "c_pending": None,
             "methods": [{"name": "fit", "op": "FIT"}]},
            {"name": "Bar.from_file", "family": "BETA", "devices": ["cpu"], "routed": True, "c_pending": None,
             "methods": []},
        ],
        "functions": functions,
    }
    write(t, A.MANIFEST, json.dumps(manifest))
    # THE ONE COVERAGE TABLE (lane w520-c1): core/verify_coverage.tsv as tools/ops/gen_verify_table.py writes it
    rows = [("Foo", "estimator", 1, 1, "Foo[fit]", "-"), ("Bar", "estimator", 1, 1, "Bar[fit]", "-"),
            ("Bar.from_file", "estimator", 0, 0, "", "A named constructor from a file the light fixtures do not hold."),
            ("m.good_fn", "function", 1, 1, "m.good_fn[call]", "-")] + (
        [("m.bad_fn", "function", 0, 0, "", "every conformance case is a refusal")] if with_bad else [])
    write(t, A.COVERAGE_TSV, coverage_tsv(rows))
    write(t, A.VERIFY_LANES, json.dumps({"lanes": [{"lane": "foo.extra", "estimator": "Foo"}]}))
    write(t, A.FAMILIES, "comptime MEMBER_FAMILY_ALPHA = 0\ncomptime MEMBER_FAMILY_BETA = 1\n"
                         "comptime MEMBER_FAMILY_COUNT = 2\n")
    write(t, A.MEMBER_RESOLVER, "from core.member_families import MEMBER_FAMILY_ALPHA\n"
                                "from core.member_route_rows_x import x_route_serves\n")
    write(t, "core/member_route_rows_x.mojo", "\n".join([
        "from core.member_families import MEMBER_FAMILY_ALPHA",
        "from alpha.alpha_member import alpha_member_v2",
        "from beta.beta_member import BETA_FAMILY_WORD",
        "", "",
        "def x_route_serves(family: Int) -> Bool:",
        "    return family == MEMBER_FAMILY_ALPHA or family == BETA_FAMILY_WORD",
        "", "",
        "def x_route(family: Int) raises -> Int:",
        "    comptime if not MEMBER_ROUTE_COLUMN_HOST:",
        "        return 1",
        "    return 0", ""]))
    write(t, "alpha/alpha_member.mojo", "def alpha_member_v2():\n    pass\n")
    write(t, "beta/beta_member.mojo", "comptime BETA_FAMILY_WORD = 1\n")
    write(t, A.FUNCTION_ROUTE, "from core.function_rows_y import fn_y_route_serves\n")
    write(t, "core/function_rows_y.mojo", "\n".join([
        "from m.m_entry import M_ABI", "", "",
        "def fn_y_route_serves(table: String) -> Bool:",
        "    return table == M_ABI", "", "",
        "def fn_y_route(table: String) raises -> Int:",
        "    comptime if MEMBER_ROUTE_COLUMN_HOST:",
        "        return 0",
        "    else:",
        "        return 1", ""]))
    write(t, "m/m_entry.mojo", 'comptime M_ABI = "mojolearn.m.functions.v1"\n\n\ndef m_entry_v1():\n    pass\n')
    write(t, "m/m_device.mojo", "\n\ndef m_device_v1():\n    pass\n")
    table = "mojolearn.m.functions.v1"
    write(t, A.FUNCTION_SCHEMA_DIR + "/m.json", json.dumps({"module": "m", "functions": [
        {"name": "good_fn", "entry": {"table": table, "host": "m/m_entry.mojo m_entry_v1",
                                      "device": "m/m_device.mojo m_device_v1"}},
        {"name": "bad_fn", "entry": {"table": table, "host": "m/m_entry.mojo m_entry_v1"}}]}))
    write(t, A.CHECKS_DIR + "/a.checks", "\n".join([
        "# faults-foo: alpha/alpha_member.mojo:1 the fit body; Foo",
        "checks/foo_check.mojo\talpha/sabotage/foo.patch",
        "checks/m_check.mojo\tm/sabotage/m.patch\t# column: cpu",
        "checks/x_check.mojo\tmissing/none.patch", ""]))
    write(t, "alpha/sabotage/foo.patch", "--- a/alpha/alpha_member.mojo\n+++ b/alpha/alpha_member.mojo\n@@ -1,2 +1,2 @@\n"
                                         " def alpha_member_v2():\n-    pass\n+    pass  # SABOTAGE\n")
    write(t, "m/sabotage/m.patch", "--- a/m/m_entry.mojo\n+++ b/m/m_entry.mojo\n@@ -4,2 +4,2 @@\n"
                                   " def m_entry_v1():\n-    pass\n+    pass  # SABOTAGE\n")
    write(t, A.DECLARED, declared)
    return t


def by_entry(rows):
    return {r[0]: dict(zip(A.COLUMNS, r)) for r in rows}


def test_columns_and_gaps(tmp_path):
    t = tree(tmp_path)
    rows, problems, s = A.audit(t, jobs=1)
    r = by_entry(rows)
    assert set(r) == {"Foo.fit", "Foo.predict", "Bar.fit", "Bar.from_file", "m.good_fn", "m.bad_fn"}
    assert r["Foo.fit"]["verify"] == "Foo,foo.extra"
    assert r["Foo.fit"]["cpu"] == "core/member_route_rows_x.mojo:6"
    assert r["Foo.fit"]["gpu"] == "core/member_route_rows_x.mojo:11"
    assert r["Foo.predict"]["fault"] == "alpha/sabotage/foo.patch" and r["Foo.predict"]["checks"] == "a.checks"
    # BETA through an aliased family word; cpu-only with no recorded reason; a lane and no arm
    assert r["Bar.fit"]["cpu"] == "core/member_route_rows_x.mojo:6"
    assert r["Bar.fit"]["gpu"] == "NONE" and r["Bar.fit"]["fault"] == "NONE"
    # no lane by design: n/a fault
    assert r["Bar.from_file"]["verify"] == "-" and r["Bar.from_file"]["fault"] == "n/a"
    assert r["m.good_fn"]["cpu"] == "core/function_rows_y.mojo:4 host m/m_entry.mojo:4"
    assert r["m.good_fn"]["gpu"] == "device m/m_device.mojo:3"
    assert r["m.good_fn"]["fault"] == "m/sabotage/m.patch"
    assert r["m.bad_fn"]["verify"] == "NONE" and r["m.bad_fn"]["reason"] == "every conformance case is a refusal"
    assert r["m.bad_fn"]["gpu"] == "core/function_rows_y.mojo:9"
    assert s["missing_patches"] == 1 and s["arms"] == 2 and not problems
    assert s["gaps"] == {"verify": 1, "cpu": 0, "gpu": 2, "fault": 1}
    assert A.main(["--root", str(t), "--jobs", "1", "--out", str(tmp_path / "out.tsv")]) == 1
    assert (tmp_path / "out.tsv").read_text().splitlines()[0].split("\t") == list(A.COLUMNS)


def test_declared_rows_close_the_gaps(tmp_path):
    declared = ("Bar\tgpu\tA reader of a host file: the GPU column has nothing to run.\n"
                "Bar\tfault\talpha/sabotage/foo.patch\n")
    t = tree(tmp_path, with_bad=False, declared=declared)
    rows, problems, s = A.audit(t, jobs=1)
    r = by_entry(rows)
    assert r["Bar.fit"]["gpu"].startswith("cpu-only by design: A reader")
    assert r["Bar.fit"]["fault"] == "alpha/sabotage/foo.patch"
    assert not problems and not any(s["gaps"].values())
    assert A.main(["--root", str(t), "--jobs", "1"]) == 0


def test_stale_and_unregistered_declared_rows(tmp_path):
    declared = "Foo\tgpu\tnot true: Foo has a GPU column.\nBar\tfault\tmissing/none.patch\n"
    t = tree(tmp_path, with_bad=False, declared=declared)
    _rows, problems, _s = A.audit(t, jobs=1)
    assert any(p.startswith("Foo: declared gpu row is stale") for p in problems)
    assert any("missing/none.patch" in p for p in problems)


def test_unguarded_rows_take_a_declared_guard_or_reason(tmp_path):
    t = tree(tmp_path, with_bad=False)
    manifest = json.loads((t / "src" / A.MANIFEST).read_text())
    for name, fam in (("Baz", "GAMMA"), ("Qux", "DELTA")):
        manifest["estimators"].append({"name": name, "family": fam, "devices": ["cpu", "gpu"], "routed": True,
                                       "c_pending": None, "methods": [{"name": "fit", "op": "FIT"}]})
    write(t, A.MANIFEST, json.dumps(manifest))
    text = (t / "src" / A.COVERAGE_TSV).read_text()
    text += "".join("%s\testimator\t0\t0\t\t\tA spec with nothing to digest.\n" % n for n in ("Baz", "Qux"))
    write(t, A.COVERAGE_TSV, text)
    write(t, A.FAMILIES, (t / "src" / A.FAMILIES).read_text() + "comptime MEMBER_FAMILY_GAMMA = 2\ncomptime MEMBER_FAMILY_DELTA = 3\n")
    write(t, A.MEMBER_RESOLVER, (t / "src" / A.MEMBER_RESOLVER).read_text() + "from core.member_route_rows_z import z_route_serves\n")
    write(t, "core/member_route_rows_z.mojo", "\n".join([
        "from core.member_families import MEMBER_FAMILY_GAMMA, MEMBER_FAMILY_DELTA", "", "",
        "def z_route_serves(family: Int) -> Bool:",
        "    return family == MEMBER_FAMILY_GAMMA or family == MEMBER_FAMILY_DELTA", ""]))
    write(t, "gamma/late.mojo", "def gamma_member_v2():\n    comptime if MEMBER_ROUTE_COLUMN_HOST:\n        pass\n")
    declared = ("Baz\troute_gpu\tgamma/late.mojo:2\nQux\tgpu\tFile work only: one entry reads the file on every "
                "column.\nQux\troute_gpu\tgamma/late.mojo:1\n")
    write(t, A.DECLARED, declared)
    rows, problems, _s = A.audit(t, jobs=1)
    r = by_entry(rows)
    assert r["Baz.fit"]["cpu"] == "core/member_route_rows_z.mojo:4"
    assert r["Baz.fit"]["gpu"] == "gamma/late.mojo:2 (declared)"
    assert r["Qux.fit"]["gpu"].startswith("the same entry on every column, by design: File work only")
    assert r["Baz.fit"]["verify"] == "-" and r["Baz.fit"]["fault"] == "n/a"
    assert problems == ["Qux: declared route_gpu gamma/late.mojo:1 is no column guard line"]


def test_coverage_sabotage_rows_are_arms(tmp_path):
    t = tree(tmp_path)
    write(t, A.CHECKS_DIR + "/coverage_sabotage.tsv",
          "# arm\tpatch\tbindings\tside\tlanes\twhy\n"
          "coverage-bar-fit\tbeta/sabotage/bar.patch\tbuild_beta\tcpu\tbar-lane\tBar's fit moves its digest\n"
          "coverage-gone\tbeta/sabotage/gone.patch\tbuild_beta\tcpu\tbar-lane\tno patch on disk\n")
    write(t, "beta/sabotage/bar.patch", "--- a/beta/other.mojo\n+++ b/beta/other.mojo\n@@ -1 +1 @@\n-x\n+y\n")
    rows, _problems, s = A.audit(t, jobs=1)
    r = by_entry(rows)
    assert "beta/sabotage/bar.patch" in r["Bar.fit"]["fault"]
    assert "coverage_sabotage.tsv" in r["Bar.fit"]["checks"]
    assert s["missing_patches"] == 2 and s["arms"] == 3


def test_a_method_s_body_keeps_its_row_and_is_no_public_function(tmp_path):
    t = tree(tmp_path)
    before = by_entry(A.audit(t, jobs=1)[0])["m.good_fn"]
    manifest = json.loads((t / "src" / A.MANIFEST).read_text())
    manifest["functions"][0]["objects"] = [{"module": "m", "name": "Good", "makes": "Good", "fit": None,
                                            "methods": [{"name": "__call__", "function": "m.good_fn"}]}]
    write(t, A.MANIFEST, json.dumps(manifest))
    rows, _problems, s = A.audit(t, jobs=1)
    assert by_entry(rows)["m.good_fn"] == dict(before, kind="method body")  # (it owes what it owed)
    assert (s["public_functions"], s["method_bodies"]) == (1, 1) and by_entry(rows)["m.bad_fn"]["kind"] == "function"


def test_two_workers_give_the_same_rows(tmp_path):
    t = tree(tmp_path)
    one, _p1, _s1 = A.audit(t, jobs=1)
    two, _p2, s2 = A.audit(t, jobs=2)
    assert one == two and s2["workers"] == 2


def test_the_one_exemption_list_gives_the_reason_and_a_declared_verify_row_is_reported(tmp_path):
    # lane w520-c1 (C6): a name with no lane takes its reason from tools/ops/verify_coverage_exempt.tsv, the list the
    # merge check (tools/ops/check_verify_coverage.py) reads; the declared file's verify property is gone
    t = tree(tmp_path, declared="m.good_fn\tverify\ta reason in the wrong list\n")
    write(t, A.EXEMPT, "# name\tclass\treason\nm.bad_fn\thelper\tIt computes nothing a device could change.\n")
    rows, problems, s = A.audit(t, jobs=1)
    r = by_entry(rows)
    assert r["m.bad_fn"]["verify"] == "-"
    assert r["m.bad_fn"]["reason"] == "helper: It computes nothing a device could change."
    assert s["gaps"]["verify"] == 0
    assert any(p.startswith("m.good_fn: declared verify row") for p in problems), problems

"""Tool tests for tools/ops/native_testsuite_cache.py: what changes a native-check program's key, and the cache store.

No compiler runs: the tree is a temp directory with two TestSuite files, a fake `.pixi/envs/default/bin/mojo` and the
generated files `native_testsuite.sh build` leaves in its gen dir. The end-to-end reuse (a program built in one
checkout, copied into another and run there) was shown with Mojo 1.2.0 on 2026-11-26; see the module docstring.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "tools"), str(ROOT / "tools" / "ops")]
import native_testsuite_cache as cache  # noqa: E402  (never a second copy in its place: test_check_tiers.py says why)

FLAGS = ["-D", "MOJOLEARN_NUMERIC_IDENTICAL=1", "-D", "MOJOLEARN_COLUMN_CPU=1", "--target-cpu", "x86-64-v3"]
ENV = {"PATH": os.environ.get("PATH", "")}


def _tree(root: Path) -> Path:
    """Two checks (ta, tb) importing one shared module and one module of their own; plan: one group each. The sources
    are under src/ (the Mojo import root, 2026-12-09); the toolchain and the gen dir stay at the repository root."""
    files = {
        "src/checks/__init__.mojo": "",
        "src/checks/native_tests/__init__.mojo": "",
        "src/core/__init__.mojo": "",
        "src/core/shared.mojo": "def shared() -> Int:\n    return 1\n",
        "src/core/only_a.mojo": "def a() -> Int:\n    return 2\n",
        "src/core/only_b.mojo": "def b() -> Int:\n    return 3\n",
        "src/checks/native_tests/ta.mojo": "# SPDX-License-Identifier: Apache-2.0\n# native-check: cpu\n"
                                       "from core.shared import shared\nfrom core.only_a import a\n",
        "src/checks/native_tests/tb.mojo": "# SPDX-License-Identifier: Apache-2.0\n# native-check: cpu\n"
                                       "from core.shared import shared\nfrom core.only_b import b\n",
        "build/tsgen/plan.txt": "group 0 ta\ngroup 1 tb\n",
        "build/tsgen/ts_group_0.mojo": "comptime driver = 0\n",
        "build/tsgen/ts_group_1.mojo": "comptime driver = 1\n",
        "build/tsgen/ts_ta.mojo": "comptime copy_of = \"ta\"\n",
        "build/tsgen/ts_tb.mojo": "comptime copy_of = \"tb\"\n",
    }
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    mojo = root / ".pixi/envs/default/bin/mojo"
    mojo.parent.mkdir(parents=True)
    mojo.write_text("#!/bin/sh\necho 'Mojo 1.2.0 (test)'\n")
    mojo.chmod(0o755)
    return root / "build/tsgen"


def _keys(root: Path, flags=FLAGS, env=ENV) -> dict[str, str]:
    return {f"{kind} {ident}": key for kind, ident, key in
            cache.unit_keys(root.resolve(), "cpu", root.resolve() / "build/tsgen", list(flags), env)}


def test_one_key_per_planned_unit_and_the_same_keys_in_another_checkout(tmp_path):
    _tree(tmp_path / "a")
    _tree(tmp_path / "b")
    a, b = _keys(tmp_path / "a"), _keys(tmp_path / "b")
    assert sorted(a) == ["group 0", "group 1"] and len(set(a.values())) == 2
    assert a == b  # no path in the key: a second checkout of the same source reuses the programs


def test_a_source_edit_changes_only_the_keys_of_the_programs_that_import_it(tmp_path):
    _tree(tmp_path)
    before = _keys(tmp_path)
    (tmp_path / "src/core/only_a.mojo").write_text("def a() -> Int:\n    return 20\n")
    after = _keys(tmp_path)
    assert after["group 0"] != before["group 0"] and after["group 1"] == before["group 1"]
    (tmp_path / "src/core/shared.mojo").write_text("def shared() -> Int:\n    return 10\n")
    shared = _keys(tmp_path)
    assert shared["group 0"] != after["group 0"] and shared["group 1"] != after["group 1"]


def test_the_generated_driver_and_member_copy_are_inputs(tmp_path):
    gen = _tree(tmp_path)
    before = _keys(tmp_path)
    (gen / "ts_group_1.mojo").write_text("comptime driver = 11\n")
    assert _keys(tmp_path)["group 1"] != before["group 1"]
    (gen / "ts_ta.mojo").write_text("comptime copy_of = \"ta again\"\n")
    assert _keys(tmp_path)["group 0"] != before["group 0"]


def test_a_comment_compiles_and_runs_nothing_again_and_every_other_edit_does(tmp_path):
    """lane w984 (BY THEIR CODE TOO): a comment, a docstring or a blank line in an imported module, a check's own file,
    its driver or its copy moves no program key and no check key; a code or a string edit does; a file that asks for its
    caller's place is keyed by its bytes, and so is every file when a flag asks for assertions; a data file by its bytes."""
    gen = _tree(tmp_path)
    (tmp_path / "src/core/shared.mojo").write_text('def shared() -> Int:\n    print("a # b")\n    return 1\n')

    def rows(flags=FLAGS):
        return {n: cache.key_of(f) for n, f in cache.check_fields(tmp_path.resolve(), "cpu", ["ta", "tb"], list(flags),
                                                                  "900", ENV)}
    asserts = FLAGS + ["-D", "ASSERT=all"]
    base, checks, raw, raw_checks = _keys(tmp_path), rows(), _keys(tmp_path, asserts), rows(asserts)
    (tmp_path / "src/core/shared.mojo").write_text(
        '# why\ndef shared() -> Int:\n    """One."""\n\n    print("a # b")  # says it\n    return 1\n')
    ta = tmp_path / "src/checks/native_tests/ta.mojo"
    ta.write_text(ta.read_text() + "# a note\n")
    (gen / "ts_group_0.mojo").write_text("# generated\ncomptime driver = 0\n")
    (gen / "ts_ta.mojo").write_text("comptime copy_of = \"ta\"  # a note\n")
    assert _keys(tmp_path) == base and rows() == checks
    now, now_checks = _keys(tmp_path, asserts), rows(asserts)
    assert all(now[u] != raw[u] for u in raw) and all(now_checks[n] != raw_checks[n] for n in raw_checks)
    for text in ('def shared() -> Int:\n    print("a # c")\n    return 1\n', 'def shared() -> Int:\n    return 2\n'):
        (tmp_path / "src/core/shared.mojo").write_text(text)
        assert all(_keys(tmp_path)[u] != base[u] for u in base) and all(rows()[n] != checks[n] for n in checks)
    placed = "def shared() -> Int:\n    return call_location().line()\n"
    (tmp_path / "src/core/shared.mojo").write_text(placed)
    before, before_checks = _keys(tmp_path), rows()
    (tmp_path / "src/core/shared.mojo").write_text("# why\n" + placed)
    assert all(_keys(tmp_path)[u] != before[u] for u in before)
    assert all(rows()[n] != before_checks[n] for n in before_checks)


def test_a_check_that_calls_the_verify_is_keyed_by_the_verifys_index(tmp_path):
    """audit w984a: the library reads the index at run time, so the check's key holds it; no other check's does, and the
    adapter's modules, which hold every function's name, bring it to nobody."""
    index = cache.DataIndex(tmp_path, [cache.VERIFY_INDEX, "bench/x.json"])

    def names(rel, text):
        path = tmp_path / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
        return index.named([path])
    call = 'def f():\n    _ = answer(String("verification.lanes"))\n'
    assert names("tests/native/calls_check.mojo", call) == {cache.VERIFY_INDEX}
    assert names("tree/checks/native_tests/runs_check.mojo", "from core.verify_run import run\n") == {cache.VERIFY_INDEX}
    assert names("src/mojo_api/functions_generated.mojo", call) == set()
    assert names("tests/native/other_check.mojo", 'def f():\n    _ = answer(String("metrics.r2_score"))\n') == set()


def test_the_digests_are_the_library_keys_own(tmp_path):
    """One reading of a Mojo file for every key: core_reach.file_digests of the staged tree says the same word."""
    import core_reach
    _tree(tmp_path)
    fields = {i: f for _, i, f in cache.unit_fields(tmp_path.resolve(), "cpu", tmp_path.resolve() / "build/tsgen",
                                                    list(FLAGS), ENV)}
    rels = sorted(fields["0"]["source"])
    assert "core/shared.mojo" in rels and fields["0"]["source"] == core_reach.file_digests(tmp_path / "src", rels, 1)
    assert core_reach.file_digests(tmp_path / "src", rels, 1, raw=True) == {
        rel: cache.sha256_file(tmp_path / "src" / rel) for rel in rels}


def test_flags_toolchain_and_build_environment_change_every_key(tmp_path):
    _tree(tmp_path)
    base = _keys(tmp_path)
    changed = {
        "define": _keys(tmp_path, flags=FLAGS + ["-D", "MOJOLEARN_OTHER=1"]),
        "environment": _keys(tmp_path, env=dict(ENV, MOJO_SOMETHING="1")),
    }
    mojo = tmp_path / ".pixi/envs/default/bin/mojo"
    mojo.write_text("#!/bin/sh\necho 'Mojo 1.2.1 (test)'\n")
    changed["compiler"] = _keys(tmp_path)
    for why, keys in changed.items():
        assert all(keys[u] != base[u] for u in base), why


def _persist_env(tag: str, res: str) -> dict:
    """What tools/box_persist_run.sh:372-374 and the job controllers export for one job (rel-fix-1)."""
    return dict(ENV, MOJOLEARN_RESULTS_DIR=res, MOJOLEARN_PERSIST_TAG=tag, MOJOLEARN_BOX_PERSIST="1",
                MOJOLEARN_PERSIST_RUNNER="/root/mojolearn-ab/tools/box_persist_run.sh",
                MOJOLEARN_PERSIST_JSON=f"/root/persist/{tag}.json", MOJOLEARN_NVC_HOME=f"/root/nvc/{tag}",
                MOJOLEARN_DEVPOD_DISK_GB="80", MOJOLEARN_REPO_COMMIT=tag, MOJOLEARN_TS_FILE="ta",
                MOJOLEARN_NUMERIC_MODE="identical", MODULAR_NVPTX_COMPILER_PATH=f"/root/{tag}/ptxas")


def test_two_box_jobs_get_the_same_keys(tmp_path):
    """review of 3423ae229e..8f0d9a9642, HIGH: the per-job variables of box_persist_run.sh made every key new."""
    _tree(tmp_path)
    a = _keys(tmp_path, env=_persist_env("nvc-ab-20261126T153033Z-865421", "/root/mojolearn-ab/box-out/a"))
    b = _keys(tmp_path, env=_persist_env("nvc-gpu-smoke-20261126T172919Z-27418f", "/root/mojolearn-ab/box-out/b"))
    assert a and a == b == _keys(tmp_path)



@pytest.mark.parametrize("why,flags,env", [
    ("a define", FLAGS + ["-D", "MOJOLEARN_OTHER=1"], {}),
    ("the target", [f for f in FLAGS if f != "x86-64-v3"] + ["x86-64-v4"], {}),
    ("a MOJO_ variable", FLAGS, {"MOJO_ENABLE_ASSERTIONS": "1"}),
    ("a MODULAR_ variable", FLAGS, {"MODULAR_MOJO_MAX_IMPORT_PATH": "/x"}),
])
def test_every_byte_deciding_input_changes_the_key_under_a_box_job(tmp_path, why, flags, env):
    _tree(tmp_path)
    base = _persist_env("t1", "/r1")
    before = _keys(tmp_path, env=base)
    after = _keys(tmp_path, flags=flags, env=dict(_persist_env("t2", "/r2"), **env))
    assert all(after[u] != before[u] for u in before), why


def test_no_mojolearn_variable_is_a_key_field(tmp_path):
    """rel-fix-1 (2026-11-27): the two-box proof missed all 17 units on build_env.MOJOLEARN_ALLOC_CORES alone (job A
    nvc-ab-20261127T000837Z-6333cc, job B nvc-ab-20261127T023752Z-a99504). Mojo reads none of ours while it compiles."""
    _tree(tmp_path)
    base = _keys(tmp_path)
    for k, v in (("MOJOLEARN_ALLOC_CORES", "14"), ("MOJOLEARN_COMPILE_JOBS", "4"), ("MOJOLEARN_ANY_NEW_EXPORT", "x")):
        assert _keys(tmp_path, env=dict(ENV, **{k: v})) == base, k
    assert _keys(tmp_path, env=dict(ENV, MOJOLEARN_SABOTAGE_X="1")) == {}  # a fault still keeps it out


def test_the_gpu_arch_and_ptxas_version_change_the_key(tmp_path, monkeypatch):
    _tree(tmp_path)
    ptxas = tmp_path / "ptxas"

    def keys(arch, version):
        ptxas.write_text(f"#!/bin/sh\necho 'ptxas {version}'\n")
        ptxas.chmod(0o755)
        monkeypatch.setattr(cache.bincache, "device_arch", lambda: arch)
        env = dict(_persist_env("t", "/r"), MODULAR_NVPTX_COMPILER_PATH=str(ptxas))
        return {k: v for _, k, v in cache.unit_keys(tmp_path.resolve(), "gpu", tmp_path.resolve() / "build/tsgen",
                                                     FLAGS, env)}
    base = keys("sm_89", "12.4")
    assert keys("sm_89", "12.4") == base
    assert all(keys("sm_80", "12.4")[u] != base[u] for u in base)
    assert all(keys("sm_89", "12.6")[u] != base[u] for u in base)


def test_a_fault_build_and_a_checkout_without_a_compiler_get_no_keys(tmp_path):
    _tree(tmp_path)
    assert _keys(tmp_path, flags=FLAGS + ["-D", "MOJOLEARN_SABOTAGE_X=1"]) == {}
    assert _keys(tmp_path, env=dict(ENV, MOJOLEARN_FAULT_INJECT="1")) == {}
    (tmp_path / ".pixi/envs/default/bin/mojo").unlink()
    assert _keys(tmp_path) == {}


def test_store_and_reuse_and_a_damaged_entry_is_a_miss(tmp_path):
    root, key = tmp_path / "c", "ab" + "0" * 62
    src = tmp_path / "prog"
    src.write_bytes(b"\x7fELF program")
    assert cache.get(root, key, tmp_path / "out") is False  # empty cache
    assert cache.put(root, key, src) is True
    dst = tmp_path / "bin/ts/prog"
    assert cache.get(root, key, dst) is True
    assert dst.read_bytes() == src.read_bytes() and os.access(dst, os.X_OK)
    (root / key[:2] / key / "bin").write_bytes(b"\x7fELF")  # truncated
    assert cache.get(root, key, tmp_path / "again") is False
    assert cache.get(None, key, dst) is False  # NC_TS_CACHE unset


def test_old_entries_are_pruned_and_a_bad_key_is_refused(tmp_path):
    root, src = tmp_path / "c", tmp_path / "prog"
    src.write_bytes(b"x")
    old, new = "aa" + "1" * 62, "bb" + "2" * 62
    cache.put(root, old, src)
    meta = root / old[:2] / old / "meta.json"
    os.utime(meta, (1, 1))
    cache.put(root, new, src, days=14)
    assert not meta.exists() and (root / new[:2] / new / "meta.json").is_file()
    try:
        cache.entry(root, "../../etc")
        raise AssertionError("a key that is not a sha256 was accepted")
    except SystemExit:
        pass


def test_keys_command_prints_one_line_per_unit(tmp_path, capsys):
    gen = _tree(tmp_path)
    old = os.environ.copy()
    try:
        for k in [k for k in os.environ if k.startswith(("MOJOLEARN_", "MOJO_", "MODULAR_"))]:
            del os.environ[k]
        assert cache.main(["keys", "--column", "cpu", "--gen", str(gen), "--flags", " ".join(FLAGS),
                           "--repo", str(tmp_path)]) == 0
    finally:
        os.environ.clear()
        os.environ.update(old)
    rows = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert [r[:2] for r in rows] == [["group", "0"], ["group", "1"]] and all(len(r[2]) == 64 for r in rows)


def test_the_build_script_reuses_before_compiling_and_stores_after(tmp_path):
    text = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    unit = text[text.index("compile_unit() {"):text.index("export -f compile_unit")]
    get, build, put = (unit.index("native_testsuite_cache.py get"), unit.index("mojo build"),
                       unit.index("native_testsuite_cache.py put"))
    assert get < build < put and "[ $rc -eq 0 ] && [ -n \"$key\" ]" in unit  # only a successful compile is kept
    assert 'NC_TS_CACHE:-' in text and "native_testsuite_cache.py keys" in text
    run = text[text.index("\nrun)"):]
    assert "LD_LIBRARY_PATH=\"$PWD/.pixi/envs/default/lib" in run
    for job in ("tools/ops/cpu_box_checks_job.sh", "tools/ops/native_checks_gpu_job.sh"):
        assert "NC_TS_CACHE" in (ROOT / job).read_text(), job


def test_the_repository_checks_resolve_every_import():
    # An unresolved import widens a key to the whole tree, so any change reruns the check (lane w26-evidence: the first
    # affected run selected 880 of 880; the linked checks' `native.` package and the generated sources were the forms the
    # walker missed). EVERY check of the repository, both columns: no tree-hash fallback, with or without the generated
    # files present (one parse of the graph, across the cores)
    import native_checks_report as ncr  # on sys.path through the module under test
    picked = sorted(ncr.testsuite_paths(ROOT).items())
    sources = cache.Sources(ROOT, [ROOT / rel for _, (rel, _) in picked])
    unresolved = {name: sources.key_closure(ROOT / rel)[1] for name, (rel, _) in picked}
    assert not any(unresolved.values()), {n: u for n, u in unresolved.items() if u}
    files, _ = sources.key_closure(ROOT / picked[0][1][0])
    assert all(len(h) == 64 for h in sources.hashes(files).values())


# (test_the_github_build_restores_the_cache_before_building_and_saves_it_after tested only the actions cache steps of
# .github/workflows/native-checks.yml; it went with that workflow, lane w13-ci 2026-12-12. The box jobs' NC_TS_CACHE is
# tested above.)


# --- the shared level: R2 through the URL map (a directory reached by file:// URLs stands in for the bucket) ------

class _DirStore:
    """bincache.R2Store's three methods over a directory (the promote transport in the tests)."""

    def __init__(self, root: Path):
        self.root = root

    def fetch(self, name, dest):
        src = self.root / name
        if not src.is_file():
            return False
        import shutil
        shutil.copyfile(src, dest)
        return True

    def copy(self, src, dest):
        import shutil
        (self.root / dest).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(self.root / src, self.root / dest)

    def delete(self, name):
        (self.root / name).unlink()


def _map(path: Path, store: Path, gets=(), leg="job1", slots=3, namespace="ts") -> Path:
    lines = ["#partition\tcpu/linux", "#image\tnvidia_central:test", "#leg\t" + leg]
    if namespace:
        lines.append("#namespace\t" + namespace)
    lines += [f"get\t{k}\tfile://{store}/tscache/v1/cpu/linux/{k}.tar.gz" for k in gets]
    lines += [f"put\t{i:03d}\tfile://{store}/tscache/inbox/{leg}/{i:03d}.tar.gz" for i in range(slots)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def _fields(root: Path) -> dict[str, dict]:
    return {f"{kind} {ident}": f for kind, ident, f in
            cache.unit_fields(root.resolve(), "cpu", root.resolve() / "build/tsgen", list(FLAGS), ENV)}


def test_a_program_built_on_one_box_is_reused_on_another_through_r2(tmp_path):
    import bincache
    store = tmp_path / "r2"
    store.mkdir()
    # box A: compiles group 0, keeps it in its directory and uploads it into the job's inbox
    _tree(tmp_path / "a")
    fa = _fields(tmp_path / "a")["group 0"]
    key = cache.key_of(fa)
    prog = tmp_path / "a-prog"
    prog.write_bytes(b"\x7fELF group 0 program")
    home = cache.local_put(tmp_path / "a-cache", key, prog)
    m = cache.url_map({"NC_TS_URLS": str(_map(tmp_path / "a-map/urls.tsv", store))})
    uploads = tmp_path / "a-results/ts-uploads"
    assert cache.remote_put(m, key, fa, home, prog, uploads) == "uploaded 000"
    assert (store / "tscache/inbox/job1/000.tar.gz").is_file()
    # the Mac: promote re-derives the key from the recorded fields and moves the archive to its content address
    assert bincache.cmd_promote(["--namespace", "ts", str(uploads)], store=_DirStore(store)) == 0
    assert (store / f"tscache/v1/cpu/linux/{key}.tar.gz").is_file()
    assert not (store / "tscache/inbox/job1/000.tar.gz").exists()
    # box B: another path, an empty directory cache; the map lists the promoted key
    _tree(tmp_path / "b")
    fb = _fields(tmp_path / "b")["group 0"]
    assert cache.key_of(fb) == key
    mb = cache.url_map({"NC_TS_URLS": str(_map(tmp_path / "b-map/urls.tsv", store, gets=[key], leg="job2"))})
    dst = tmp_path / "b/bin/tsg/group_0"
    assert cache.remote_get(mb, key, fb, dst, tmp_path / "b-cache") == "hit"
    assert dst.read_bytes() == prog.read_bytes() and os.access(dst, os.X_OK)
    assert cache.local_get(tmp_path / "b-cache", key, tmp_path / "again")  # now in B's own directory too
    # a key already in R2 is not uploaded again
    assert cache.remote_put(mb, key, fb, None, prog, tmp_path / "b-results/ts-uploads") == "present"


def test_r2_refuses_an_archive_of_other_fields_and_promote_refuses_a_fault_build(tmp_path):
    import bincache
    store = tmp_path / "r2"
    store.mkdir()
    _tree(tmp_path / "a")
    fields = _fields(tmp_path / "a")
    key0, key1 = cache.key_of(fields["group 0"]), cache.key_of(fields["group 1"])
    prog = tmp_path / "prog"
    prog.write_bytes(b"program")
    m = cache.url_map({"NC_TS_URLS": str(_map(tmp_path / "map/urls.tsv", store))})
    uploads = tmp_path / "res/ts-uploads"
    assert cache.remote_put(m, key0, fields["group 0"], None, prog, uploads).startswith("uploaded")
    # the archive stored under key1's address holds key0's manifest: a box computing key1 refuses it
    target = store / f"tscache/v1/cpu/linux/{key1}.tar.gz"
    target.parent.mkdir(parents=True)
    (store / "tscache/inbox/job1/000.tar.gz").rename(target)
    mb = cache.url_map({"NC_TS_URLS": str(_map(tmp_path / "mb/urls.tsv", store, gets=[key1], leg="job2"))})
    verdict = cache.remote_get(mb, key1, fields["group 1"], tmp_path / "dst", None)
    assert verdict.startswith("refused") and not (tmp_path / "dst").exists()
    # a row whose recorded fields name a fault is refused by promote, and nothing is written
    bad = dict(fields["group 1"], args=FLAGS + ["-D", "MOJOLEARN_SABOTAGE_X=1"])
    bad_key = cache.key_of(bad)
    (uploads / "keys" / f"{bad_key}.json").write_text(json.dumps(bad))
    (uploads / "uploads.tsv").write_text(f"job1\t001\ttscache/v1/cpu/linux/{bad_key}.tar.gz\t{bad_key}\tsabotage=0\n")
    (store / "tscache/inbox/job1/001.tar.gz").write_bytes(b"x")
    assert bincache.cmd_promote(["--namespace", "ts", str(uploads)], store=_DirStore(store)) == 0
    assert not (store / f"tscache/v1/cpu/linux/{bad_key}.tar.gz").exists()
    # a row naming the binding store is refused in the ts namespace
    try:
        bincache.check_upload_row(f"job1\t000\tbincache/v1/cpu/linux/{key0}.tar.gz\t{key0}\tsabotage=0", uploads / "keys",
                                  "ts")
        raise AssertionError("a ts promote accepted a destination in the binding store")
    except ValueError:
        pass


def test_a_map_of_another_namespace_or_no_slot_left_is_not_used(tmp_path):
    store = tmp_path / "r2"
    assert cache.url_map({"NC_TS_URLS": str(_map(tmp_path / "m1/urls.tsv", store, namespace=None))}) is None
    assert cache.url_map({"NC_TS_URLS": str(tmp_path / "absent.tsv")}) is None
    _tree(tmp_path / "a")
    f = _fields(tmp_path / "a")["group 0"]
    prog = tmp_path / "prog"
    prog.write_bytes(b"p")
    m = cache.url_map({"NC_TS_URLS": str(_map(tmp_path / "m2/urls.tsv", store, slots=1))})
    assert cache.remote_put(m, cache.key_of(f), f, None, prog, tmp_path / "u").startswith("uploaded")
    f1 = _fields(tmp_path / "a")["group 1"]
    assert cache.remote_put(m, cache.key_of(f1), f1, None, prog, tmp_path / "u") == "skipped: every inbox slot of this job is used"


def test_the_submit_stages_the_map_only_for_the_native_check_jobs_and_fetch_promotes():
    central = (ROOT / "tools/nvidia_central.sh").read_text()
    block = central[central.index("THE NATIVE-CHECK PROGRAM CACHE IN R2"):central.index("BOX_PERSIST_JOB_EOF")]
    # (audit w679a: the release build's fast programs by their keys too)
    assert "cpu_box_checks_job.sh|capi_release_build_job.sh) tscol=cpu" in block
    assert "native_checks_gpu_job.sh) tscol=gpu" in block
    assert "plan --namespace ts" in block and "NC_TS_URLS=$tsmap" in block and "umask 077" in block
    assert "with_creds plan" in (ROOT / "tools/bincache_leg.sh").read_text()
    persist = (ROOT / "tools/box_persist.py").read_text()
    assert 'promote_ts(x)' in persist and '"promote", "--namespace", "ts"' in persist
    for job in ("tools/ops/cpu_box_checks_job.sh", "tools/ops/native_checks_gpu_job.sh",
                "tools/ops/capi_release_build_job.sh"):
        assert "NC_TS_UPLOADS=" in (ROOT / job).read_text(), job
    script = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    assert script.count('--fields "$TS_GEN/keys"') == 2


def test_the_build_prints_the_cache_in_one_line_and_the_gpu_job_shows_it():
    """rel-fix-1 (review item 2): hits (local, r2), misses, compiles and uploads on one line; NC_TS_FRESH for the
    two-job R2 proof."""
    text = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    assert ('echo "testsuite cache: column=$column units=$(( ng + ns )) keyed=$keyed hits=$(( hl + hr )) local=$hl '
            'r2=$hr misses=$(( keyed - hl - hr )) compiles=$compiles uploads=$uploads"') in text
    assert "reused ${key:0:12} from $from" in text and "grep -q '^native_testsuite_cache: R2 hit'" in text
    job = (ROOT / "tools/ops/native_checks_gpu_job.sh").read_text()
    assert "grep -m 1 '^testsuite cache:'" in job and 'NC_TS_FRESH:-0}" = 1' in job


def test_the_url_map_never_reaches_the_persisted_results():
    """rel-fix-1 (review item 7): the 0600 presigned map is staged beside job.sh; a results dir that holds the jobs
    directory still never uploads it."""
    # the results bundle's allow-list classes ts-urls.tsv as a secret: never sent (tools/box_persist_run.sh bundle_kind;
    # tools/test_box_persist.py test_results_bundle_allow_list runs it)
    assert any("ts-urls.tsv" in line and "echo secret" in line
               for line in (ROOT / "tools/box_persist_run.sh").read_text().splitlines())
    assert "tsmap=$BP_BOX_ROOT/jobs/$BP_TAG/ts-urls.tsv" in (ROOT / "tools/nvidia_central.sh").read_text()


def test_the_runner_refuses_a_program_with_an_rpath_outside_the_checkout():
    """rel-fix-1 (review item 6): LD_LIBRARY_PATH overrides a DT_RUNPATH, not a DT_RPATH."""
    run = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    run = run[run.index("\nrun)"):]
    assert run.index('LD_LIBRARY_PATH="$PWD/.pixi/envs/default/lib') < run.index("readelf -d \"$prog\"")
    # unit-named groups (w9-test-tiers) and a front program's run-directory link (w44-unit-checks)
    assert "(RPATH)" in run and "refused: DT_RPATH" in run and "ts[gu]/[A-Za-z0-9_./-]*" in run


def test_a_unit_front_program_is_keyed_from_its_closure_in_the_check_tree(tmp_path):
    """lane w44-unit-checks (THE UNIT FRONT FOR CHECKS): a front program compiles the check tree's files (the split
    stage over src/), so its key holds their bytes there and says its form; a whole-core unit of the same plan is keyed
    from src/ as before."""
    gen = _tree(tmp_path)
    tree = tmp_path / "bin/tsstage"
    for rel in ("checks/__init__.mojo", "checks/native_tests/__init__.mojo", "core/__init__.mojo", "core/shared.mojo",
                "core/only_b.mojo", "checks/native_tests/ta.mojo", "checks/native_tests/tb.mojo"):
        (tree / rel).parent.mkdir(parents=True, exist_ok=True)
        (tree / rel).write_bytes((tmp_path / "src" / rel).read_bytes())
    (tree / "core/only_a.mojo").write_text("def a() -> Int:\n    return 20  # the front's form\n")
    (gen / "plan.txt").write_text(f"tree {tree.resolve()}\ngroup 0 ta\nform 0 front\ngroup 1 tb\nform 1 core\n")
    fields = {ident: f for _, ident, f in cache.unit_fields(tmp_path.resolve(), "cpu", gen.resolve(), FLAGS, ENV)}
    assert fields["0"]["form"] == "unit-front" and "form" not in fields["1"]
    assert fields["0"]["source"]["core/only_a.mojo"] == cache.file_key(tree / "core/only_a.mojo")
    assert fields["1"]["source"]["core/only_b.mojo"] == cache.file_key(tmp_path / "src/core/only_b.mojo")
    before = _keys(tmp_path)
    (tmp_path / "src/core/only_a.mojo").write_text("def a() -> Int:\n    return 7\n")   # the checkout moves, the tree not
    after = _keys(tmp_path)
    assert before["group 0"] == after["group 0"]
    (tmp_path / "src/core/only_b.mojo").write_text("def b() -> Int:\n    return 8\n")
    assert _keys(tmp_path)["group 1"] != after["group 1"]


def test_a_check_reaching_a_front_replaced_module_holds_the_library_key(tmp_path):
    """lane w44-unit-checks: a core check whose closure holds a module the split stage replaces (capi_units.json's
    front overlay) runs that part in the built units, so its verdict key holds the library key; the others do not."""
    _tree(tmp_path)
    (tmp_path / "tools/ops").mkdir(parents=True)
    (tmp_path / "tools/ops/capi_units.json").write_text(json.dumps(
        {"front": {"overlay": {"core/only_a.mojo": "capi/split/front/core/only_a.mojo"}}, "units": []}))
    rows = dict(cache.check_fields(tmp_path.resolve(), "cpu", ["ta", "tb"], FLAGS, "900", ENV, library="L"))
    assert rows["ta"]["units"] == "L" and "units" not in rows["tb"]
    # lane w46-plan: without the library key such a check gets no key at all (it always runs), never a key that a pass
    # at another library would match; a check that reaches no such module is keyed as before
    plain = dict(cache.check_fields(tmp_path.resolve(), "cpu", ["ta", "tb"], FLAGS, "900", ENV))
    assert "ta" not in plain and "units" not in plain["tb"]
    # NC_TS_FORM=core compiles every family into the program and opens no unit: keyed as that form, never the library,
    # so a pass in one form is not carried into the other
    core = dict(cache.check_fields(tmp_path.resolve(), "cpu", ["ta", "tb"], FLAGS, "900", dict(ENV, NC_TS_FORM="core"),
                                   library="L"))
    assert core["ta"]["form"] == "whole-core" and "units" not in core["ta"] and "form" not in core["tb"]
    assert cache.key_of(core["tb"]) == cache.key_of(rows["tb"]) and cache.key_of(core["ta"]) != cache.key_of(rows["ta"])


def test_a_unit_front_verdict_holds_its_programs_sources_in_the_check_tree_and_the_units_key(tmp_path):
    """lane w53-core-reach: given the check tree, a unit-front check's verdict holds what its program compiles (the
    check tree's closure: the front's form, never the checkout's original) and the units' key; an edit of the checkout's
    original of a front-replaced module moves nothing; the tree's form does. A check that reaches no such module is
    keyed from the checkout as before; a linked check holds the library key."""
    _tree(tmp_path)
    (tmp_path / "tools/ops").mkdir(parents=True)
    (tmp_path / "tools/ops/capi_units.json").write_text(json.dumps(
        {"front": {"overlay": {"core/only_a.mojo": "capi/split/front/core/only_a.mojo"}}, "units": []}))
    tree = tmp_path / "checktree"
    for rel in ("checks/__init__.mojo", "checks/native_tests/__init__.mojo", "core/__init__.mojo", "core/shared.mojo",
                "core/only_b.mojo", "checks/native_tests/ta.mojo", "checks/native_tests/tb.mojo"):
        (tree / rel).parent.mkdir(parents=True, exist_ok=True)
        (tree / rel).write_bytes((tmp_path / "src" / rel).read_bytes())
    (tree / "core/only_a.mojo").write_text("def a() -> Int:\n    return 20  # the front's form\n")

    def rows(**kw):
        return dict(cache.check_fields(tmp_path.resolve(), "cpu", ["ta", "tb"], FLAGS, "900", ENV, library="L",
                                       units="U", check_tree=tree, **kw))
    r0 = rows()
    assert r0["ta"]["form"] == "unit-front" and r0["ta"]["units"] == "U" and "units" not in r0["tb"]
    assert r0["ta"]["source"]["core/only_a.mojo"] == cache.file_key(tree / "core/only_a.mojo")
    (tmp_path / "src/core/only_a.mojo").write_text("def a() -> Int:\n    return 7\n")   # the checkout's original
    r1 = rows()
    assert cache.key_of(r1["ta"]) == cache.key_of(r0["ta"]) and cache.key_of(r1["tb"]) == cache.key_of(r0["tb"])
    (tree / "core/only_a.mojo").write_text("def a() -> Int:\n    return 21\n")          # the front's form
    assert cache.key_of(rows()["ta"]) != cache.key_of(r0["ta"])
    assert cache.key_of(dict(cache.check_fields(tmp_path.resolve(), "cpu", ["ta"], FLAGS, "900", ENV, library="L",
                                                units="V", check_tree=tree))["ta"]) != cache.key_of(rows()["ta"])
    # without a tree: the checkout closure and the units' key (the old form)
    old = dict(cache.check_fields(tmp_path.resolve(), "cpu", ["ta"], FLAGS, "900", ENV, library="L", units="U"))
    assert old["ta"]["units"] == "U" and "form" not in old["ta"]


def test_a_check_reaching_the_schema_hooks_or_the_split_runtime_holds_the_library_key(tmp_path):
    """lane w46-plan: capi_split.stage rewrites core/member_schema_hooks.mojo into the front's dispatch (a unit's hooks
    asked of that unit) and the seam answers import core/split_unit.mojo, so a check reaching either and no overlaid
    module still runs part of its answer in the units: its verdict holds the library key."""
    _tree(tmp_path)
    (tmp_path / "tools/ops").mkdir(parents=True)
    (tmp_path / "tools/ops/capi_units.json").write_text(json.dumps({"front": {"overlay": {}}, "units": []}))
    (tmp_path / "src/core/member_schema_hooks.mojo").write_text("def hooks() -> Int:\n    return 4\n")
    (tmp_path / "src/core/split_unit.mojo").write_text("def su() -> Int:\n    return 5\n")
    (tmp_path / "src/core/only_a.mojo").write_text("from core.member_schema_hooks import hooks\n\n\ndef a() -> Int:\n"
                                                   "    return hooks()\n")
    (tmp_path / "src/core/only_b.mojo").write_text("from core.split_unit import su\n\n\ndef b() -> Int:\n"
                                                   "    return su()\n")
    rows = dict(cache.check_fields(tmp_path.resolve(), "cpu", ["ta", "tb"], FLAGS, "900", ENV, library="L"))
    assert rows["ta"]["units"] == "L" and rows["tb"]["units"] == "L"
    assert set(cache.overlay_targets(tmp_path)) == {"core/member_schema_hooks.mojo", "core/split_unit.mojo"}


def test_a_miss_names_the_nearest_stored_key_and_the_first_differing_field(tmp_path):
    """rel-fix-1 (2026-11-27): the R2 sidecars (`fields` rows of the map) let a box say why it missed."""
    _tree(tmp_path)
    gen = tmp_path / "build/tsgen"
    here = {f["members"][0]: f for _, _, f in cache.unit_fields(tmp_path.resolve(), "cpu", gen.resolve(), FLAGS, ENV)}
    stored = json.loads(json.dumps(here["ta"]))
    stored["toolchain"]["version"] = "Mojo 1.1.0 (older)"
    side = tmp_path / "r2"
    side.mkdir()
    rows = {}
    for f in (stored, here["tb"]):
        key = cache.key_of(f)
        (side / f"{key}.fields.json").write_text(json.dumps(f, sort_keys=True))
        rows[key] = (side / f"{key}.fields.json").as_uri()
    m = {"get": {k: "file:///nowhere" for k in rows}, "fields": rows, "header": {}}
    report = cache.nearest(m, here["ta"], tmp_path / "fields-cache")
    assert report.startswith(f"nearest stored key {cache.key_of(stored)[:12]} (group ta)"), report
    assert "first differing field toolchain.version" in report and "Mojo 1.1.0 (older)" in report
    assert "no field records" in cache.nearest(dict(m, fields={}), here["ta"], tmp_path / "c2")
    text = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    assert "R2 miss report:" in text and '> "$log.get"' in text
    assert "R2 miss report" in (ROOT / "tools/ops/native_testsuite_cache.py").read_text()


def _column_flags(column: str, env: dict) -> list[str]:
    """TS_FLAGS exactly as tools/ops/native_testsuite.sh composes them (its column_flags, then
    TS_FLAGS="-j $TS_CJ $TS_DEFINES $TS_TARGET" at the default one compiler thread, the string `keys --flags`
    receives), under ENV."""
    text = (ROOT / "tools/ops/native_testsuite.sh").read_text()
    # (w46-build: column_flags calls lib_target, defined just above it, and runs tools/ops/capi_build.sh --print-flags
    # by its repository-relative path: from lib_target through the end of column_flags, run from the repository root)
    start = text.index("lib_target() {") if "lib_target() {" in text else text.index("column_flags() {")
    body = text[start:]
    body = body[:body.index("\n}\n", body.index("column_flags() {")) + 3]
    script = body + f'column_flags {column}\nprintf "%s" "-j 1 $TS_DEFINES $TS_TARGET"\n'
    assert 'TS_FLAGS="-j $TS_CJ $TS_DEFINES $TS_TARGET"' in text and "TS_CJ=${MOJOLEARN_COMPILE_JOBS:-1}" in text
    run_env = {k: v for k, v in os.environ.items() if k not in ("NC_DEFINES", "NC_TARGET")}
    run_env.update(env)
    out = subprocess.run(["bash", "-c", script], capture_output=True, text=True, env=run_env, check=True,
                         cwd=ROOT).stdout
    return out.split()


@pytest.mark.parametrize("why,defines", [
    ("an NC_DEFINES MOJOLEARN_ define", "-D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU=1 -D MOJOLEARN_OTHER=1"),
    ("a FAST experiment arm", "-D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU=1 -D MOJOLEARN_KMEANS_FAST_X=1"),
    ("an _OFF arm", "-D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU=1 -D MOJOLEARN_KMEANS_FAST_X_OFF=1"),
    ("a define's value", "-D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_COLUMN_CPU=2"),
    ("a define dropped", "-D MOJOLEARN_NUMERIC_IDENTICAL=1"),
])
def test_every_nc_defines_define_changes_the_key_through_the_shell_flags(tmp_path, why, defines):
    """w3-integrate-22 (the define condition of rel-fix-1's schema v4): NC_DEFINES reaches the key through the flags the
    job composes (`args`), never through the environment, so a define build can never hit a clean program; the
    variable NC_DEFINES itself is not a key field."""
    _tree(tmp_path)
    clean = _column_flags("cpu", {})
    armed = _column_flags("cpu", {"NC_DEFINES": defines})
    assert "-D" in clean and armed != clean
    before = _keys(tmp_path, flags=clean, env=_persist_env("t1", "/r1"))
    after = _keys(tmp_path, flags=armed, env=dict(_persist_env("t2", "/r2"), NC_DEFINES=defines))
    assert before and all(after[u] != before[u] for u in before), why


def test_the_compiler_thread_count_changes_the_key(tmp_path):
    """One compiler thread per unit (Andrew 2026-12-06): a program built at another `-j` (the old default of every
    thread came out with wrong constants in the core C library) is never reused for a `-j 1` build."""
    _tree(tmp_path)
    one = _column_flags("cpu", {})
    assert one[:2] == ["-j", "1"]
    many = ["-j", "8"] + one[2:]
    before = _keys(tmp_path, flags=one, env=_persist_env("t1", "/r1"))
    after = _keys(tmp_path, flags=many, env=_persist_env("t1", "/r1"))
    assert before and all(after[u] != before[u] for u in before)


@pytest.mark.parametrize("defines", ["-D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_SABOTAGE_KMEANS=1",
                                     "-D MOJOLEARN_NUMERIC_IDENTICAL=1 -D MOJOLEARN_FAULT_INJECT_GBDT=1"])
def test_a_sabotage_or_fault_define_in_nc_defines_gets_no_key(tmp_path, defines):
    _tree(tmp_path)
    assert _keys(tmp_path, flags=_column_flags("cpu", {"NC_DEFINES": defines})) == {}


def test_nc_target_changes_the_key_through_the_shell_flags(tmp_path):
    _tree(tmp_path)
    clean = _column_flags("cpu", {})
    other = _column_flags("cpu", {"NC_TARGET": "--target-cpu x86-64-v4"})
    assert _keys(tmp_path, flags=other) != _keys(tmp_path, flags=clean)


def test_the_rows_are_the_same_for_any_worker_count_and_a_refusal_in_a_worker_keeps_its_words(tmp_path, monkeypatch):
    """2026-12-16: check_fields splits the checks over forked workers (fork_map). The rows, in the names' order, and
    every key are the serial ones for any worker count; an error raised for one check in a worker is raised here with
    its own type and words."""
    _tree(tmp_path)
    for i in range(6):   # six more checks: the shared module and one of their own each
        (tmp_path / f"src/core/own_{i}.mojo").write_text(f"def own() -> Int:\n    return {i}\n")
        (tmp_path / f"src/checks/native_tests/tc{i}.mojo").write_text(
            "# SPDX-License-Identifier: Apache-2.0\n# native-check: cpu\nfrom core.shared import shared\n"
            f"from core.own_{i} import own\n")
    names = ["tb", "ta"] + [f"tc{i}" for i in range(6)]

    def rows(workers):
        return [(n, cache.key_of(f)) for n, f in cache.check_fields(tmp_path.resolve(), "cpu", names, FLAGS, "900",
                                                                     ENV, library="L", workers=workers)]
    serial = rows(1)
    assert [n for n, _ in serial] == names and len({k for _, k in serial}) == len(names)
    assert rows(3) == serial and rows(8) == serial
    copy_sha = cache.member_copy_sha

    def refuse(ntg, path, raw=False):
        if path.name == "tc4.mojo":
            raise ValueError("refused: tc4 has no member copy")
        return copy_sha(ntg, path, raw)
    monkeypatch.setattr(cache, "member_copy_sha", refuse)
    for workers in (1, 3):
        with pytest.raises(ValueError, match=r"^refused: tc4 has no member copy$"):
            rows(workers)


def test_fork_map_answers_in_order_for_any_worker_count():
    items = list(range(37))
    for workers in (None, 1, 2, 5, 64):
        assert cache.fork_map(lambda x: (x, x * x), items, workers) == [(x, x * x) for x in items]
    assert cache.fork_map(str, [], 4) == []


def test_fork_map_works_from_a_second_copy_of_the_module(monkeypatch):
    # audit w984a: the pool sends its worker by module name; with the name leading to another copy it could not be sent
    spec = importlib.util.spec_from_file_location("native_testsuite_cache", cache.__file__)
    second = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "native_testsuite_cache", second)
    spec.loader.exec_module(second)
    for mod in (cache, second):
        assert mod.fork_map(lambda x: x + 1, range(9), 3) == list(range(1, 10))

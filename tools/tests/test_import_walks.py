# SPDX-License-Identifier: Apache-2.0
"""Every walk of Mojo imports follows an import at ANY indentation: a fast-only module is imported inside a function,
under its `comptime if` (tools/ops/fast_only_lint.py), and a walk that misses it leaves the file out of a key, so an edit
of it would take a stale library or verdict. One test per walk, over one small tree; nothing is compiled.

    python3 -m pytest -q tools/tests/test_import_walks.py
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tools"), str(ROOT / "tools" / "ops")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import bincache  # noqa: E402

ROOT_FILE = "capi/mojolearn_core_capi.mojo"
#: the root imports pkg/mod at module level; pkg/mod imports pkg/mod_fast under a function's `comptime if`, pkg/deep
#: under a method's `elif`, and pkg/named as `from pkg import named` in an `else`
FILES = {
    ROOT_FILE: "from pkg.mod import run\n",
    "pkg/__init__.mojo": "",
    "pkg/mod.mojo": (
        "comptime F = False\n\n\ndef run(x: Int) -> Int:\n    comptime if F:\n        from pkg.mod_fast import go\n"
        "        return go(x)\n    else:\n        from pkg import named\n        return x\n\n\n"
        "struct S:\n    def m(self) -> Int:\n        comptime if not F:\n            return 1\n        elif F:\n"
        "            from pkg.deep import (  # a list over lines\n                d,\n            )\n            return d()\n"),
    "pkg/mod_fast.mojo": "def go(x: Int) -> Int:\n    return x\n",
    "pkg/deep.mojo": "def d() -> Int:\n    return 2\n",
    "pkg/named.mojo": "comptime N = 1\n",
}
INSIDE = {"pkg/mod_fast.mojo", "pkg/deep.mojo", "pkg/named.mojo"}


def write(root, files=FILES):
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)
    return Path(root).resolve()


def test_the_reader_takes_imports_at_any_indentation():
    got = bincache.parse_imports(FILES["pkg/mod.mojo"])
    assert got == [("pkg.mod_fast", ["go"]), ("pkg", ["named"]), ("pkg.deep", ["d"])]


def test_the_reader_is_not_put_off_by_a_quoted_docstring_mark_or_a_backslash():
    # a comment line quoting `"""` opened a docstring for the reader, and every import up to the next one was lost
    assert bincache.parse_imports('# the mark """ in a comment\nfrom a.b import c\n') == [("a.b", ["c"])]
    assert bincache.parse_imports('"""doc\n# from no.doc import x\nfrom no.doc import y\n"""\nfrom a.b import c\n') == [
        ("a.b", ["c"])]
    assert bincache.parse_imports("def f():\n    from a import b, \\\n        c as d\n    import e.g\n") == [
        ("a", ["b", "c"]), ("e.g", [])]
    # the mark in a comment after code, in a string, or quoted inside a docstring
    for before in ('x = 1  # the mark """ in a comment\n', "x = '\"\"\"'\n", '"""quotes \\""" once"""\n', "'''it's \"\"\" '''\n"):
        assert bincache.parse_imports(before + "from a.b import c\n") == [("a.b", ["c"])], before
    assert bincache.parse_imports('x = "# no comment"\nimport a.b as c, d  # why; import no\n') == [("a.b", []), ("d", [])]


def test_the_reader_takes_a_second_statement_on_a_line():
    assert bincache.parse_imports("def f():\n    comptime if X: from a.b import c\n    var y = 1; import d.e\n") == [
        ("a.b", ["c"]), ("d.e", [])]
    assert bincache.parse_imports("from a import (  # one; two: from no import q\n    b as c,\n    d,\n)\n") == [("a", ["b", "d"])]
    # a word after a colon that is no import
    assert bincache.parse_imports("def f(x: Int):\n    var important: Int = 1\n    print(important)\n") == []


def test_the_binary_cache_closure(tmp_path):
    tree = write(tmp_path)
    files, _generated = bincache.import_closure(tree, [tree / ROOT_FILE], [tree])
    assert set(files) == set(FILES)


def test_the_staging_walk(tmp_path):
    import stage
    tree = write(tmp_path)
    paths = stage.sources(tree, [ROOT_FILE], adapter_tops=set(stage.ADAPTER_TOPS) - {"capi"})
    assert {p.relative_to(tree).as_posix() for p in paths} == set(FILES)


def test_the_split_builds_closure_digest_and_seams(tmp_path):
    import capi_split
    tree = write(tmp_path, {**FILES, "unit.mojo": "from pkg.mod import run\n"})
    order, missing = capi_split.closure(tree, ROOT_FILE)
    assert {p.relative_to(tree).as_posix() for p in order} == set(FILES) and missing == []
    digest = capi_split._closure_digest(tree, ROOT_FILE)
    seam = capi_split.seam_digests(tree, [("front", ROOT_FILE), ("u", "unit.mojo")], 2)
    for rel in sorted(INSIDE):
        (tree / rel).write_text(FILES[rel] + "# moved\n")
        now = capi_split._closure_digest(tree, ROOT_FILE)
        seam_now = capi_split.seam_digests(tree, [("front", ROOT_FILE), ("u", "unit.mojo")], 2)
        assert now != digest and seam_now != seam, rel
        digest, seam = now, seam_now


def test_the_library_reach_graph_and_its_key_walk(tmp_path):
    import core_reach
    tree = write(tmp_path)
    order, _parent = core_reach.bfs(core_reach.import_graph(tree, [ROOT_FILE], 1), ROOT_FILE)
    assert set(order) == set(FILES)
    assert core_reach.key_walk(tree, [("front", ROOT_FILE)], 1)["front"] == set(FILES)


def test_the_check_programs_source_graph_and_key_closure(tmp_path):
    import check_sources
    import native_testsuite_cache as ntc
    repo = write(tmp_path, {"src/" + rel: text for rel, text in FILES.items()})
    graph = check_sources.SourceGraph(repo / "src", workers=1)
    graph.parse_all([repo / "src" / ROOT_FILE])
    assert {p.relative_to(repo / "src").as_posix() for p in graph.nodes} == set(FILES)
    # what a check's key holds, and what tools/ops/check_tiers.py select_native selects a check by
    sources = ntc.Sources(repo, [repo / "src" / ROOT_FILE])
    files, unresolved = sources.key_closure(repo / "src" / ROOT_FILE)
    assert {p.relative_to(repo / "src").as_posix() for p in files} == set(FILES) and not unresolved


def test_the_fan_out_and_layering_walks(tmp_path):
    import capi_fanout_check
    import check_layering
    tree = write(tmp_path)
    found = {p.relative_to(tree).as_posix() for p in capi_fanout_check.imports_of(tree, tree / "pkg/mod.mojo")}
    assert INSIDE <= found
    edges = check_layering.walk(tree, [ROOT_FILE], 1)
    assert INSIDE <= set(edges) and INSIDE <= set(edges["pkg/mod.mojo"])


def test_each_walk_lists_each_directory_once_and_asks_each_import_once_per_directory(tmp_path, monkeypatch):
    # lane w645 (round 5: three library builds staged for 39 to 70 minutes at one busy core, 122,902 listings): the
    # staging walk, the binary cache's closure and the native-only smoke's closure read the same answers as before,
    # and ask the file system for each directory's names once per walk and resolve each (module, names, directory) once
    import stage
    many = dict(FILES)
    for i in range(6):   # six files of one directory import the same module: one answer for all of them
        many["pkg/user%d.mojo" % i] = "from pkg.named import N\nfrom pkg.deep import d\n"
    many[ROOT_FILE] = "from pkg.mod import run\n" + "".join("from pkg.user%d import x\n" % i for i in range(6))
    tree = write(tmp_path, many)
    listed, asked = [], []
    names_in, resolve = bincache._names_in, stage.resolve

    def counting_names(directory, listings=None):
        cache = listings if listings is not None else bincache._DIR_NAMES   # (bincache._names_in's own rule)
        if cache is None or str(directory) not in cache:
            listed.append(str(directory))
        return names_in(directory, listings)

    def counting_resolve(module, names, importer, roots, listings=None):
        asked.append((module, tuple(names), importer.parent))
        return resolve(module, names, importer, roots, listings)
    monkeypatch.setattr(bincache, "_names_in", counting_names)
    monkeypatch.setattr(stage, "resolve", counting_resolve)
    paths = stage.sources(tree, [ROOT_FILE], adapter_tops=set(stage.ADAPTER_TOPS) - {"capi"})
    assert {p.relative_to(tree).as_posix() for p in paths} == set(many)
    assert len(asked) == len(set(asked)) and len(listed) == len(set(listed))
    listed.clear()
    files, _generated = bincache.import_closure(tree, [tree / ROOT_FILE], [tree])
    assert set(files) == set(many) and len(listed) == len(set(listed)) and bincache._DIR_NAMES is None
    listed.clear()
    sys.path.insert(0, str(ROOT / "tools"))
    import native_only_smoke
    (tmp_path / "src").mkdir(exist_ok=True)
    seen, errors = native_only_smoke.closure(tree, ROOT_FILE)
    assert set(seen) == set(many) and errors == [] and len(listed) == len(set(listed))


def test_the_targeted_rows_closure(tmp_path, monkeypatch):
    import targeted_rows
    tree = write(tmp_path, {"src/" + rel: text for rel, text in FILES.items()})
    monkeypatch.setattr(bincache, "revision_tree", lambda root, revision: tree)
    files = targeted_rows._library_closure((str(tree), "a commit"))
    assert {f[4:] if f.startswith("src/") else f for f in files} == set(FILES)


def test_the_names_check_reads_imports_inside_functions(tmp_path):
    import check_names_used_defined as names
    tree = write(tmp_path, {"src/" + rel: text for rel, text in FILES.items()})
    known = {"src/" + rel for rel in FILES}
    parsed = {f: names.parse_file(f, (tree / f).read_text()) for f in known}
    assert names.build_closure(str(tree), parsed, known) >= {"src/" + rel for rel in INSIDE | {"pkg/mod.mojo"}}


def test_the_names_check_knows_a_parametric_alias_by_its_own_statement():
    import check_names_used_defined as names
    parsed = names.parse_file("src/a.mojo", "comptime Words[W: DType] = MutPointer[Scalar[W], MutAnyOrigin]\n"
                                            "comptime Loose = Scalar[W]\n"
                                            "def f[V: DType](x: Words[V]):\n    pass\n")
    bound = [scope and "W" in parsed["scopes"].get(scope, ()) for name, _line, scope, _call in parsed["uses"] if name == "W"]
    assert bound == [True, 0]  # the alias's own W, and the one of the next statement, which nothing defines
    assert "W" not in parsed["scopes"][0]
    assert [d[:2] for d in parsed["defs"]] == [("Words", "comptime"), ("Loose", "comptime"), ("f", "def")]


def test_the_undefined_import_check_reads_imports_inside_functions(tmp_path):
    files = {"src/" + rel: text for rel, text in FILES.items()}
    tree = write(tmp_path, files)
    subprocess.run(["git", "init", "-q", str(tree)], check=True)
    subprocess.run(["git", "-C", str(tree), "add", "-A"], check=True)
    tool = [sys.executable, str(ROOT / "tools" / "ops" / "check_imports_defined.py"), str(tree)]
    good = subprocess.run(tool, capture_output=True, text=True)
    assert "has no go" not in good.stdout
    (tree / "src/pkg/mod_fast.mojo").write_text("def other(x: Int) -> Int:\n    return x\n")
    bad = subprocess.run(tool, capture_output=True, text=True)
    assert bad.returncode == 1 and "pkg/mod.mojo: pkg.mod_fast has no go" in bad.stdout


def test_the_seam_checks_names_come_from_imports_at_any_indentation():
    import check_split_seams
    got = check_split_seams.imports('"""from no.doc import q"""\ndef f():\n    from a.b import c as d\n')
    assert got == {"d": "a.b"}

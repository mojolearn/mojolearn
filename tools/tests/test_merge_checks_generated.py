# SPDX-License-Identifier: Apache-2.0
"""Self-tests of the two merge checks' GENERATED MODULES (lane w406-merge-checks, 2026-12-16): a module or a file a
generator completes at build time resolves from what that generator writes, and a name the generator does NOT write is
still refused.

  * tools/ops/check_imports_defined.py: the split stage's modules (tools/ops/capi_split.py: core.split_unit_names from
    the unit map, core.split_hooks_<unit> for a unit the map lists) and a fixed-name table
    (tools/tokenizer/gen_unicode_categories.py);
  * tools/ops/check_names_used_defined.py: the stand-in engine's H_<NAME> header words (tools/ops/gen_stand_in.py).

Each case builds a small git tree under pytest's tmp_path and runs the checker on it as merge_checks.sh does (a
subprocess). No compile, no box.

    python3 -m pytest -q tools/tests/test_merge_checks_generated.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IMPORTS = ROOT / "tools" / "ops" / "check_imports_defined.py"
NAMES = ROOT / "tools" / "ops" / "check_names_used_defined.py"
UNIT = {"unit": "alpha", "families": [], "kind_families": [], "words_families": [], "function_rows": [],
        "hook_modules": []}


def tree(tmp_path, files):
    for rel, text in files.items():
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    subprocess.run(["git", "-C", str(tmp_path), "add", "-A"], check=True)
    return tmp_path


def split_tree(tmp_path, importer):
    t = tree(tmp_path, {"tools/ops/capi_units.json": json.dumps({"front": {}, "units": [UNIT]}),
                        "src/core/user.mojo": importer})
    gen = t / "tools" / "tokenizer" / "gen_unicode_categories.py"
    gen.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "tools" / "tokenizer" / "gen_unicode_categories.py", gen)
    return t


def imports(t):
    return subprocess.run([sys.executable, str(IMPORTS), str(t)], capture_output=True, text=True)


def test_split_names_resolve_from_the_unit_map(tmp_path):
    t = split_tree(tmp_path, "from core.split_unit_names import SPLIT_UNIT_COUNT, SPLIT_UNIT_ALPHA, split_unit_name\n"
                             "from core.split_hooks_alpha import split_hooks_answer\n")
    r = imports(t)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "check_imports_defined: 0 unresolved" in r.stdout


def test_a_name_the_split_generator_does_not_write_is_refused(tmp_path):
    t = split_tree(tmp_path, "from core.split_unit_names import SPLIT_UNIT_BETA\n")
    r = imports(t)
    assert r.returncode == 1 and "core/user.mojo: core.split_unit_names has no SPLIT_UNIT_BETA" in r.stdout, r.stdout


def test_the_hooks_of_a_unit_the_map_lacks_are_refused(tmp_path):
    t = split_tree(tmp_path, "from core.split_hooks_beta import split_hooks_answer\n")
    r = imports(t)
    assert r.returncode == 1, r.stdout
    assert "core/user.mojo: generated module core.split_hooks_beta: " in r.stdout and "no unit 'beta'" in r.stdout


def test_a_fixed_name_table_resolves_from_its_generator_text(tmp_path):
    t = split_tree(tmp_path, "from tokenizer.impl.unicode_table_generated import UNICODE_TABLE_TEXT, "
                             "UNICODE_TABLE_SHA256\n")
    r = imports(t)
    assert r.returncode == 0, r.stdout + r.stderr


def test_a_name_the_table_generator_only_reads_is_refused(tmp_path):
    # UNICODE_VERSION_PINNED is a name the generator READS from the pin file (its regex), never one it writes
    t = split_tree(tmp_path, "from tokenizer.impl.unicode_table_generated import UNICODE_VERSION_PINNED\n")
    r = imports(t)
    assert r.returncode == 1 and "has no UNICODE_VERSION_PINNED" in r.stdout, r.stdout


ENGINE = ("# @stand-in-generated-header-words (the header's numbers)\n"
          "comptime _K = H_FOO | H_BAR\n\n\n"
          "def stand_in_k() -> Int:\n"
          "    return _K\n\n\n"
          "# @stand-in-generated-tables (the tables)\n")


def stand_in_tree(tmp_path, header):
    return tree(tmp_path, {"src/capi/mojolearn_core.h": header,
                           "src/capi/tests/stand_in/stand_in.mojo": ENGINE,
                           "src/capi/tests/stand_in/canned.json": "{}",
                           "src/capi/tests/stand_in/expected_calls.json": "{}",
                           "src/capi/tests/stand_in/shells.json": "{}"})


def names(t):
    return subprocess.run([sys.executable, str(NAMES), str(t), "--kinds", "a", "--jobs", "2"], capture_output=True,
                          text=True)


def test_stand_in_header_words_resolve_from_the_generator(tmp_path):
    r = names(stand_in_tree(tmp_path, "#define MOJOLEARN_FOO 1\n#define MOJOLEARN_BAR 2\n"))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "H_FOO" not in r.stdout and "H_BAR" not in r.stdout


def test_a_header_word_the_header_lacks_is_refused(tmp_path):
    r = names(stand_in_tree(tmp_path, "#define MOJOLEARN_FOO 1\n"))
    assert r.returncode == 1, r.stdout
    assert "capi/tests/stand_in/stand_in.mojo:0: a - its generator refuses it:" in r.stdout, r.stdout
    assert "a H_BAR used, not defined or imported" in r.stdout


def switch_tree(tmp_path, field, root):
    """A split form that reads `record.<field>`, the switch that declares `door`, and `root`, the C library's root."""
    return tree(tmp_path, {
        "tools/ops/abi_split_apply.py": 'EDITS = ["    var door: EntryRef\\n"]\n',
        "src/core/member_schema_state.mojo": "struct MemberSchemaRecord:\n    var index: Int\n",
        "src/capi/split/front/core/host_door_api.mojo":
            "from core.member_schema_state import MemberSchemaRecord\n\n\n"
            "def _door(record: MemberSchemaRecord) -> Int:\n    return record.%s\n" % field,
        "src/capi/mojolearn_core_capi.mojo": root})


def members(t):
    return subprocess.run([sys.executable, str(NAMES), str(t), "--kinds", "f", "--jobs", "2"], capture_output=True, text=True)


def test_a_field_the_switch_declares_waits_for_it_only_in_a_file_no_build_compiles(tmp_path):
    r = members(switch_tree(tmp_path / "waits", "door", ""))
    assert r.returncode == 0 and "switch: 1 uses" in r.stdout and "MemberSchemaRecord.door" in r.stdout, r.stdout
    r = members(switch_tree(tmp_path / "other", "gate", ""))
    assert r.returncode == 1 and "has no member gate" in r.stdout, r.stdout
    r = members(switch_tree(tmp_path / "compiled", "door", "from capi.split.front.core.host_door_api import _door\n"))
    assert r.returncode == 1 and "has no member door" in r.stdout, r.stdout


def linked_tree(tmp_path, helper_import):
    """A linked check (it imports mojo_api) whose helper in the package `native` imports `helper_import`; the include
    root's core leaves are read from tools/ops/native_testsuite.sh's TS_LINK_CORE line, as link_prepare sets them."""
    return tree(tmp_path, {
        "tools/ops/native_testsuite.sh": '    TS_LINK_CORE="native_json_value text_utf8"\n',
        "src/mojo_api/capi_extern.mojo": "comptime MEMBER_F32 = 1\n",
        "src/core/native_json_value.mojo": "from core.text_utf8 import ok\n\n\ndef json_parse() -> Int:\n    return 0\n",
        "src/core/text_utf8.mojo": "def ok() -> Int:\n    return 0\n",
        "src/core/other.mojo": "def y() -> Int:\n    return 0\n",
        "tests/native/__init__.mojo": "",
        "tests/native/helper.mojo": helper_import + "\n\ndef h() -> Int:\n    return 0\n",
        "tests/native/a_check.mojo": "from mojo_api.capi_extern import MEMBER_F32\nfrom native.helper import h\n",
    })


def test_a_linked_check_may_reach_the_core_leaves_the_include_root_holds(tmp_path):
    # cpc1-0011: a linked check reads its reference JSON with the core's one reader (link_prepare's TS_LINK_CORE)
    r = imports(linked_tree(tmp_path, "from core.native_json_value import json_parse"))
    assert r.returncode == 0, r.stdout + r.stderr
    assert "check_imports_defined: 0 unresolved" in r.stdout


def test_a_linked_check_that_reaches_another_core_module_is_refused(tmp_path):
    # the planted fault: a helper of the package `native` imports a core module the include root does not hold (the
    # compiler's "unable to locate module 'core'" on the box), found through the chain at the merge
    r = imports(linked_tree(tmp_path, "from core.other import y"))
    assert r.returncode == 1, r.stdout
    assert "tests/native/a_check.mojo: linked check reaches core.other (tests/native/a_check.mojo -> " \
           "tests/native/helper.mojo)" in r.stdout, r.stdout


def test_a_core_leaf_of_the_linked_checks_that_holds_process_state_is_refused(tmp_path):
    # the planted fault: a leaf with a module-level var; a linked program compiles its own copy of the leaf, so it would
    # hold a second copy of that state beside the library's (audit w425a)
    d = linked_tree(tmp_path, "from core.native_json_value import json_parse")
    (d / "src/core/text_utf8.mojo").write_text("var counter: Int = 0\n\n\ndef ok() -> Int:\n    return 0\n")
    r = imports(d)
    assert r.returncode == 1, r.stdout
    assert "src/core/text_utf8.mojo:1: a core leaf of the linked checks (TS_LINK_CORE) holds process state" in r.stdout


def test_the_repository_linked_checks_key_the_core_leaves_they_compile():
    # a linked check's evidence key holds its program's whole source closure (tools/ops/native_testsuite_cache.py
    # check_fields), so an edit of a core leaf it compiles (link_prepare TS_LINK_CORE) moves its key and reruns it
    import importlib.util
    spec = importlib.util.spec_from_file_location("native_testsuite_cache",
                                                  ROOT / "tools/ops/native_testsuite_cache.py")
    cache = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("native_testsuite_cache", cache)
    spec.loader.exec_module(cache)
    check = ROOT / "tests/native/release_hf_tokenizers_check.mojo"
    assert cache.is_linked(check)
    files, unresolved = cache.Sources(ROOT, [check]).key_closure(check)
    names = {str(Path(p).resolve().relative_to(ROOT)) for p in files}
    assert {"src/core/native_json_value.mojo", "src/core/text_utf8.mojo", "src/core/float_text.mojo"} <= names
    assert not unresolved

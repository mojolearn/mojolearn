"""Non-building source checks. Actual public execution remains a separate gate."""
from pathlib import Path

from check_generation_native_boundary import ROOT, audit, missing_sources


def source(path):
    return (ROOT / "src" / path).read_text()  # import-root-relative, under src/ (2026-12-09)


def test_native_dependency_closure_has_no_missing_source():
    seen, problems = missing_sources()  # a module a build writes before it compiles is not a missing source
    assert "transformer.transformer_binding_impl" in seen
    assert not problems, problems


def test_optional_pure_root_assertion_finds_transitive_imports(tmp_path):
    (tmp_path / "runtime").mkdir()
    (tmp_path / "runtime" / "entry.mojo").write_text("from runtime.bridge import run\n")
    (tmp_path / "runtime" / "bridge.mojo").write_text("from std.python import PythonObject as Hidden\n")
    _, problems = audit(tmp_path, ("runtime.entry",), require_native_only=True)
    assert (("runtime.entry", "runtime.bridge", "std.python"), "provider/Python dependency") in problems


def test_optional_pure_root_assertion_rejects_cpython_spelling(tmp_path):
    (tmp_path / "entry.mojo").write_text('from std.ffi import external_call\nexternal_call["PyObject_Call", Int](a, b, c)\n')
    _, problems = audit(tmp_path, ("entry",), require_native_only=True)
    assert (("entry",), "Python/CPython helper token in native code") in problems


def test_optional_pure_root_assertion_and_missing_dependencies(tmp_path):
    (tmp_path / "entry.mojo").write_text("from providers.python.hidden import run\nfrom absent.native import run\n")
    _, problems = audit(tmp_path, ("entry",), require_native_only=True)
    assert {reason for _, reason in problems} == {"provider/Python dependency", "unresolved local dependency"}


def test_default_dependency_inventory_allows_native_capi_in_providers(tmp_path):
    (tmp_path / "providers").mkdir()
    (tmp_path / "entry.mojo").write_text("from providers.execution import run\n")
    (tmp_path / "providers" / "execution.mojo").write_text(
        'from std.python import PythonObject\nfrom std.ffi import external_call\n'
        'def run(value):\n    return external_call["Py_INCREF", Int](value)\n')
    seen, problems = audit(tmp_path, ("entry",))
    assert "providers.execution" in seen
    assert not problems, problems


# Lane transformer-session-native (2026-11-12): the generation session ABI
# (providers/python/generation_session_pyapi.mojo, transformer/session_abi.mojo,
# transformer/native_session_call.mojo, `transformer_native_api_v1`) is deleted;
# a layer's session forward is the block table's op 11 on the session handle.
def test_session_forward_runs_the_native_owner():
    # (The check of the old package's session door went with that door.)
    native = source("transformer/native_block_dispatch.mojo")
    assert "return transformer_session_forward_native(owner[], expanded, p, opts)" in native
    session = source("transformer/session_native_dispatch.mojo")
    assert session.count("return _transformer_run_session(owner, a,") == 1
    assert "owner.clear()" in session

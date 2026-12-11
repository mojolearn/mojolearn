# SPDX-License-Identifier: Apache-2.0
"""tools/ops/capi_wheel.py without a built library: the wheel writer and the audit's refusals (lane old-python-release,
2026-12-08). Pure Python; each case writes its wheels in its own temporary directory, so the cases run in parallel
under pytest -n."""
import importlib.util
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("capi_wheel_tested", ROOT / "tools/ops/capi_wheel.py")
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)

META = {"description": "Machine learning in Mojo.", "requires-python": ">=3.10", "authors": [{"name": "A"}],
        "license": {"text": "Apache-2.0"}, "urls": {}, "classifiers": []}
TAG = W.PLATFORM_TAG["linux"]


def wheel(tmp, project, files, requires=()):
    text = W.metadata(project, "9.9.9", "x", META, list(requires), {})
    return W.write_wheel(tmp, project, "9.9.9", TAG, files, text, "")


def test_the_file_free_mojolearn_passes(tmp_path):
    w = wheel(tmp_path, "mojolearn", {}, ["mojolearn-core==9.9.9", "mojolearn-nvidia==9.9.9", "mojolearn-amd==9.9.9"])
    problems, info = W.audit_one(w, "9.9.9")
    assert problems == []
    assert info["role"] == "meta" and info["libs"] == {}


def test_a_door_of_the_old_package_is_refused(tmp_path):
    w = wheel(tmp_path, "mojolearn-nvidia", {"mojolearn/lib/_mojolearn_native.so": b"\x7fELF",
                                             "mojolearn/cuda/sm_89/x.so": b"\x7fELF"}, ["mojolearn-core==9.9.9"])
    problems, _ = W.audit_one(w, "9.9.9")
    assert any("_mojolearn_native.so belongs to the old Python package" in p for p in problems)
    assert any("mojolearn/cuda/sm_89/x.so belongs to the old Python package" in p for p in problems)


def test_a_module_that_is_not_the_adapters_is_refused(tmp_path):
    w = wheel(tmp_path, "mojolearn-amd", {"mojolearn/_extra.py": b"x = 1\n"}, ["mojolearn-core==9.9.9"])
    problems, _ = W.audit_one(w, "9.9.9")
    assert any("_extra.py is not a file of the package" in p for p in problems)


def test_the_columns_file_has_one_column_per_line(tmp_path):
    # the C selector (adapters/select/mojolearn_select.c) reads columns.json line by line
    rows = [{"library": "mojolearn_core", "file": "libmojolearn_core.so", "project": "mojolearn-core",
             "target": "host", "vendor": "cpu", "numeric_mode": "identical", "sha256": "0" * 64},
            {"library": "mojolearn_core_sm_89_identical", "file": "libmojolearn_core_sm_89_identical.so",
             "project": "mojolearn-nvidia", "target": "sm_89", "vendor": "cuda", "numeric_mode": "identical",
             "sha256": "1" * 64}]
    text = W.columns_text("9.9.9", "linux", rows)
    import json
    assert [c["library"] for c in json.loads(text)["columns"]] == ["mojolearn_core", "mojolearn_core_sm_89_identical"]
    for r in rows:
        line = next(x for x in text.splitlines() if '"library": "%s"' % r["library"] in x)
        for key in ("library", "file", "target", "vendor", "numeric_mode"):
            assert '"%s": "%s"' % (key, r[key]) in line


def test_bytes_that_differ_from_record_are_refused(tmp_path):
    w = wheel(tmp_path, "mojolearn-amd", {"mojolearn/lib/libmojolearn_core_gfx942_identical.so": b"one"},
              ["mojolearn-core==9.9.9"])
    bad = tmp_path / "bad" / w.name
    bad.parent.mkdir()
    with zipfile.ZipFile(w) as src, zipfile.ZipFile(bad, "w") as dst:
        for item in src.infolist():
            data = src.read(item.filename)
            if item.filename.endswith(".so"):
                data = b"two"
            dst.writestr(item, data)
    assert W.audit_one(w, "9.9.9")[0] == []
    problems, _ = W.audit_one(bad, "9.9.9")
    assert any("does not match its bytes" in p for p in problems)


def test_a_vendor_wheel_must_require_its_core_at_the_same_version(tmp_path):
    w = wheel(tmp_path, "mojolearn-nvidia", {}, ["mojolearn-core==9.9.8"])
    problems, _ = W.audit_one(w, "9.9.9")
    assert any("Requires-Dist" in p for p in problems)


def test_the_writer_is_deterministic(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a = wheel(tmp_path / "a", "mojolearn", {}, [])
    b = wheel(tmp_path / "b", "mojolearn", {}, [])
    assert a.read_bytes() == b.read_bytes()


def test_the_set_audit_reads_the_owned_host_math_of_every_shipped_library():
    # tools/ops/host_math.py audit_shipped over the packed bytes (audit of lane host-math): every (library, symbol)
    # pair named, a runtime library's libm dependency refused, a renamed import needing the shipped helper
    from test_host_math import elf  # the byte-written ELF images of tools/tests/test_host_math.py
    libs = {"libmojolearn_core.so": elf(["sin", "memcpy"], ["mojolearn_fit"], ["libc.so.6"]),
            "libKGENCompilerRTShared.so": elf(["mojolearn_log10", "memcpy"], [], ["libm.so.6", "libc.so.6"])}
    problems = W.audit_set([{"platform": "linux", "libs": libs, "columns": None, "units": None, "role": "core"}])
    host = [p for p in problems if p.startswith("wheel audit: host math: ")]
    assert "wheel audit: host math: libmojolearn_core.so: sin" in host
    assert "wheel audit: host math: libKGENCompilerRTShared.so: depends on libm.so.6" in host
    assert any("no wheel ships libMojolearnMath" in p for p in host)


def test_every_front_of_a_split_set_holds_every_unit():
    # lane reuse-probe (2026-12-11): Linux ships the split library; a front opens a unit only at its first use, so a
    # unit missing beside one front is refused by the set audit (a `fast` AMD front: no device-code audit applies)
    from test_host_math import elf
    img = elf(["memcpy"], [], ["libc.so.6"])
    libs = {"libmojolearn_core.so": img, "libmojolearn_unit_linear.so": img, "libmojolearn_unit_trees.so": img,
            "libmojolearn_core_gfx942_fast.so": img, "libmojolearn_unit_linear_gfx942_fast.so": img}

    def lacking(found):
        return [p for p in W.audit_set([{"platform": "linux", "libs": found, "columns": None, "units": None,
                                         "role": "core"}]) if "ships without the units" in p]
    assert lacking(libs) == ["linux: the front libmojolearn_core_gfx942_fast.so ships without the units trees that "
                             "the other fronts carry"]
    assert lacking(dict(libs, **{"libmojolearn_unit_trees_gfx942_fast.so": img})) == []
    # a single library packed beside split ones holds none of them
    single = {"libmojolearn_core.so": img, "libmojolearn_core_gfx942_fast.so": img,
              "libmojolearn_unit_linear_gfx942_fast.so": img}
    assert any("libmojolearn_core.so ships without the units linear" in p for p in lacking(single))

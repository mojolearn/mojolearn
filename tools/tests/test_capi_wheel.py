# SPDX-License-Identifier: Apache-2.0
"""tools/ops/capi_wheel.py without a built library: the wheel writer and the audit's refusals (lane old-python-release,
2026-12-08). Pure Python; each case writes its wheels in its own temporary directory, so the cases run in parallel
under pytest -n."""
import importlib.util
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("capi_wheel_tested", ROOT / "tools/ops/capi_wheel.py")
W = importlib.util.module_from_spec(spec)
spec.loader.exec_module(W)
# the native archives and the Homebrew formula (tools/ops/native_archive.py: outside the verify key capi_wheel.py is in)
spec = importlib.util.spec_from_file_location("native_archive_tested", ROOT / "tools/ops/native_archive.py")
NA = importlib.util.module_from_spec(spec)
spec.loader.exec_module(NA)

META = {"description": "Machine learning in Mojo.", "requires-python": ">=3.10", "authors": [{"name": "A"}],
        "license": {"text": "Apache-2.0"}, "urls": {}, "classifiers": []}
TAG = W.PLATFORM_TAG["linux"]


def wheel(tmp, project, files, requires=(), extras=None):
    if extras is None:
        extras = W.project_extras("meta", "9.9.9", W.pyproject()["optional-dependencies"]) if project == "mojolearn" else {}
    text = W.metadata(project, "9.9.9", "x", META, list(requires), extras)
    return W.write_wheel(tmp, project, "9.9.9", TAG, files, text, "")


def test_the_file_free_mojolearn_passes(tmp_path):
    w = wheel(tmp_path, "mojolearn", {}, ["mojolearn-core==9.9.9", "mojolearn-nvidia==9.9.9", "mojolearn-amd==9.9.9"])
    problems, info = W.audit_one(w, "9.9.9")
    assert problems == []
    assert info["role"] == "meta" and info["libs"] == {}


def test_the_file_free_mojolearn_forwards_every_extra(tmp_path):
    # pip install "mojolearn[torch]" on Linux: the extra the README gives must reach mojolearn-core's
    requires = ["mojolearn-core==9.9.9", "mojolearn-nvidia==9.9.9", "mojolearn-amd==9.9.9"]
    extras = W.project_extras("meta", "9.9.9", W.pyproject()["optional-dependencies"])
    assert extras["torch"] == ["mojolearn-core[torch]==9.9.9"] and {"numpy", "anndata"} <= set(extras)
    for planted in ({}, {k: v for k, v in extras.items() if k != "torch"}):  # what the 0.9.1 builds shipped; one lost
        problems, _ = W.audit_one(wheel(tmp_path, "mojolearn", {}, requires, planted), "9.9.9")
        assert any("extras" in p for p in problems), planted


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


def test_a_wheel_carries_the_licence_of_every_library_that_is_not_ours(tmp_path):
    """(audit w986a) a codec's licence text stands beside the codec, and only there; without it the audit refuses the
    wheel. The versions in the texts' names are the ones pixi.lock installs."""
    w = wheel(tmp_path, "mojolearn-amd", {"mojolearn/lib/libmojolearn_core_gfx942_identical.so": b"one",
                                          "mojolearn/lib/libz.so.1": b"codec"}, ["mojolearn-core==9.9.9"])
    licences = "mojolearn_amd-9.9.9.dist-info/licenses/"
    with zipfile.ZipFile(w) as z:
        held = sorted(n[len(licences):] for n in z.namelist() if n.startswith(licences))
        # (the Apache licence of the Modular sources NOTICE says parts of the libraries are adapted from: Andrew, 2026-01-01)
        assert held == ["LICENSE", "MODULAR-APACHE-2.0-LLVM-EXCEPTIONS-LICENSE.txt", "NOTICE", "UNICODE-LICENSE.txt",
                        "ZLIB-1.3.2-LICENSE.txt"]
        assert z.read(licences + "ZLIB-1.3.2-LICENSE.txt") == W.CODEC_LICENSES[0][1].read_bytes()
    assert not any("the licence of what it ships" in p for p in W.audit_one(w, "9.9.9")[0])
    bad = tmp_path / "bad" / w.name
    bad.parent.mkdir()
    with zipfile.ZipFile(w) as src, zipfile.ZipFile(bad, "w") as dst:
        for item in src.infolist():
            if not item.filename.endswith("/ZLIB-1.3.2-LICENSE.txt"):
                dst.writestr(item, src.read(item.filename))
    assert any("no licenses/ZLIB-1.3.2-LICENSE.txt" in p for p in W.audit_one(bad, "9.9.9")[0])
    lock = (ROOT / "pixi.lock").read_text()
    for package, (_stem, path) in zip(("libzlib", "bzip2", "liblzma", "zstd"), W.CODEC_LICENSES):
        assert "/linux-64/%s-%s-" % (package, path.name.split("-")[1]) in lock, path.name
        assert path.name in (ROOT / "NOTICE").read_text(), path.name


def test_a_vendor_wheel_must_require_its_core_at_the_same_version(tmp_path):
    w = wheel(tmp_path, "mojolearn-nvidia", {}, ["mojolearn-core==9.9.8"])
    problems, _ = W.audit_one(w, "9.9.9")
    assert any("Requires-Dist" in p for p in problems)


def test_the_core_wheel_must_carry_the_selector_and_its_program(tmp_path):
    """(2026-12-15) the package's wheel ships the library choice in both forms: libmojolearn_select for the adapters
    that open the core at run time and its program mojolearn_select (SELECT_PROGRAM, written 0755) for the ones that
    link when they are built; the audit names either one that is missing."""
    w = W.write_wheel(tmp_path, "mojolearn-core", "9.9.9", TAG, {"mojolearn/lib/libmojolearn_select.so": b"\x7fELF"},
                      W.metadata("mojolearn-core", "9.9.9", "core", META, [], {}), "")
    problems, _ = W.audit_one(w, "9.9.9")
    assert any("no mojolearn_select (the library choice" in p for p in problems)
    assert not any("no libmojolearn_select.so" in p for p in problems)
    # the native command line is required only where the package step made it (audit --require command-line): a package
    # without it is whole
    assert not any("command line" in p for p in problems)
    assert any("no mojolearn/lib/mojolearn (the native command line" in p
               for p in W.audit_one(w, "9.9.9", ("command-line",))[0])
    assert W.executable("mojolearn/lib/mojolearn") and not W.executable("mojolearn/lib/mojolearn.json")
    assert W.executable("mojolearn/lib/mojolearn_select") and W.executable("libmojolearn_select.so")
    assert not W.executable("mojolearn/lib/columns.json")
    (tmp_path / "w").mkdir()
    with zipfile.ZipFile(W.write_wheel(tmp_path / "w", "mojolearn-core", "9.9.9", TAG,
                                       {"mojolearn/lib/mojolearn_select": b"\x7fELF"},
                                       W.metadata("mojolearn-core", "9.9.9", "core", META, [], {}), "")) as z:
        assert z.getinfo("mojolearn/lib/mojolearn_select").external_attr >> 16 == 0o100755


def test_the_catalog_ships_with_the_package_and_is_no_library(tmp_path):
    """The package's wheel carries the catalog (tools/ops/gen_catalog.py) of its own version under catalog/, read apart from
    the libraries; without it, of another version, or in a vendor's wheel it is named."""
    def audited(project, version):
        files = {"mojolearn/catalog/%s" % n: b"" for n in W.PP.Catalog.NEEDS + ("shards/fft.jsonl",)}
        files["mojolearn/catalog/installed.json"] = b'{"package_version": "%s"}' % version
        place = tmp_path / (project + version.decode())
        place.mkdir()
        role = "core" if project == "mojolearn-core" else "nvidia"
        w = W.write_wheel(place, project, "9.9.9", TAG, files, W.metadata(project, "9.9.9", role, META, [], {}), "")
        problems, info = W.audit_one(w, "9.9.9")
        assert info["libs"] == {}
        # (less the package's own modules, which this wheel has none of: the module catalog's type stub is one, lane w1214)
        return [p for p in problems if "catalog" in p and "the package's mojolearn/__init__.py" not in p]
    assert audited("mojolearn-core", b"9.9.9") == []
    assert ["is of version 9.9.8" in p for p in audited("mojolearn-core", b"9.9.8")] == [True]
    assert ["a vendor wheel carries the catalog" in p for p in audited("mojolearn-nvidia", b"9.9.9")] == [True]
    assert W.PP.problems(True, {"mojolearn/catalog/index.tsv": b""}, "9.9.9") == [
        "the catalog has no facets.tsv, installed.json, languages.tsv, portability.tsv, languages/python/language.json "
        "(tools/ops/gen_catalog.py, tools/ops/gen_catalog_languages.py)"]
    assert any("the catalog has no index.tsv" in p for p in W.PP.problems(True, {}, "9.9.9"))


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


@pytest.fixture(autouse=True)
def _views_by_a_stand_in(monkeypatch):
    """The wheels written here hold no catalog of this checkout: a line for the views the archive adds to the wheel's."""
    def write(tool, made, *words):
        (made / "languages").mkdir(exist_ok=True)
        (made / "languages" / "index.tsv").write_bytes(b"views\n")
    monkeypatch.setattr(W.PP.Catalog, "write", staticmethod(write))


def _release_dist(tmp):
    """A release's Linux dist/: the core wheel (two libraries, a unit, columns.json), a vendor wheel, the file-free
    mojolearn, and their SHA256SUMS, as pack leaves them."""
    tmp.mkdir(parents=True, exist_ok=True)
    # lane w526: the packaged verify models ride the core wheel here (the macOS layout), so the archive takes the
    # wheel's bytes and the test reads nothing of the checkout's models directory
    models = {"mojolearn/" + rel: ("model " + rel).encode() for rel in W.PACKAGE_DATA if rel.startswith("models/")}
    core = W.write_wheel(tmp, "mojolearn-core", "9.9.9", TAG, dict({
        "mojolearn/__init__.py": b"",
        "mojolearn/lib/libmojolearn_core.so": b"\x7fELF core",
        "mojolearn/lib/libmojolearn_unit_linear.so": b"\x7fELF unit",
        "mojolearn/lib/libKGENCompilerRTShared.so": b"\x7fELF runtime",
        "mojolearn/lib/mojolearn_select": b"\x7fELF selector program",
        "mojolearn/lib/mojolearn": b"\x7fELF command line",
        "mojolearn/catalog/index.tsv": b"an index\n", "mojolearn/catalog/shards/fft.jsonl": b"{}\n",
        "mojolearn/lib/columns.json": b'{"columns": []}\n'}, **models),
        W.metadata("mojolearn-core", "9.9.9", "core", META, [], {}), "")
    nvidia = W.write_wheel(tmp, "mojolearn-nvidia", "9.9.9", TAG, {
        "mojolearn/lib/libmojolearn_core_sm_89_identical.so": b"\x7fELF nvidia"},
        W.metadata("mojolearn-nvidia", "9.9.9", "nvidia", META, ["mojolearn-core==9.9.9"], {}), "")
    meta = wheel(tmp, "mojolearn", {}, ["mojolearn-core==9.9.9"])
    (tmp / "SHA256SUMS").write_text("".join("%s  %s\n" % (W.sha256_file(p), p.name) for p in (core, nvidia, meta)))
    return tmp


def _members(path):
    import tarfile
    with tarfile.open(path) as t:
        return {m.name: (m, t.extractfile(m).read() if m.isfile() else None) for m in t.getmembers()}


def test_the_native_archives_hold_the_wheels_library_bytes_and_are_deterministic(tmp_path):
    """THE NATIVE ARCHIVE (2026-12-15): each wheel with libraries repackaged, never rebuilt: the core archive holds every
    file of the core wheel's mojolearn/lib/ byte for byte under mojolearn-<version>/lib/ (libraries 0755), the headers,
    the licence, VERSION and a SHA256SUMS naming every other member; a vendor archive holds its libraries and its own
    SHA256SUMS-<vendor> under the same top directory; the file-free wheel has none; two runs write the same bytes."""
    dist = _release_dist(tmp_path / "dist")
    assert NA.main(["archive", "--wheels", str(dist), "--out", str(tmp_path / "a")]) == 0
    assert NA.main(["archive", "--wheels", str(dist), "--out", str(tmp_path / "b")]) == 0
    names = sorted(p.name for p in (tmp_path / "a").iterdir())
    core_name = "mojolearn-9.9.9-%s.tar.gz" % TAG
    nv_name = "mojolearn-nvidia-9.9.9-%s.tar.gz" % TAG
    assert names == sorted([core_name, nv_name, NA.NATIVE_SUMS])
    for n in names:
        assert (tmp_path / "a" / n).read_bytes() == (tmp_path / "b" / n).read_bytes(), n
    sums = (tmp_path / "a" / NA.NATIVE_SUMS).read_text().splitlines()
    assert sorted(ln.split()[1] for ln in sums) == sorted([core_name, nv_name])
    assert all(W.sha256_file(tmp_path / "a" / ln.split()[1]) == ln.split()[0] for ln in sums)
    core = _members(tmp_path / "a" / core_name)
    top = "mojolearn-9.9.9/"
    assert core[top + "lib/libmojolearn_core.so"][1] == b"\x7fELF core"
    assert core[top + "lib/libmojolearn_unit_linear.so"][1] == b"\x7fELF unit"
    assert core[top + "lib/libmojolearn_core.so"][0].mode == 0o755 and core[top + "lib/columns.json"][0].mode == 0o644
    assert core[top + "VERSION"][1] == b"9.9.9\n" and (top + "LICENSE") in core
    # lane w526: the packaged verify models once, in the core archive under models/ beside lib/ (the core reads them
    # from <lib>/../models), never in a vendor archive
    for rel in (r for r in W.PACKAGE_DATA if r.startswith("models/")):
        assert core[top + rel][1] == ("model " + rel).encode(), rel
    for h in NA.HEADERS:
        assert core[top + "include/" + h.name][1] == h.read_bytes()
    listed = {}
    for ln in core[top + "SHA256SUMS"][1].decode().splitlines():
        digest, name = ln.split("  ", 1)
        listed[name] = digest
    files = {n[len(top):]: data for n, (m, data) in core.items() if m.isfile() and n != top + "SHA256SUMS"}
    assert sorted(listed) == sorted(files)
    assert all(W.sha256_bytes(files[n]) == listed[n] for n in files)
    assert all(m.mtime == NA.ARCHIVE_TIME and m.uid == 0 for m, _ in core.values())
    nv = _members(tmp_path / "a" / nv_name)
    assert nv[top + "lib/libmojolearn_core_sm_89_identical.so"][1] == b"\x7fELF nvidia"
    assert (top + "SHA256SUMS-nvidia") in nv and (top + "SHA256SUMS") not in nv
    assert not any(n.startswith(top + "include") for n in nv)
    assert not any(n.startswith(top + "models") for n in nv)
    # the catalog beside lib/, in the core archive alone, every directory a member of its own
    assert core[top + "catalog/index.tsv"][1] == b"an index\n" and core[top + "catalog/shards/fft.jsonl"][1] == b"{}\n"
    assert core[top + "catalog/languages/index.tsv"][1] == b"views\n"  # (every language's views, added to the wheel's)
    assert core[top + "catalog"][0].isdir() and core[top + "catalog/shards"][0].isdir()
    assert not any(n.startswith(top + "catalog") for n in nv)
    # (2026-12-15) the selector's program, runnable, for the adapters that link when they are built
    assert core[top + "lib/mojolearn_select"][1] == b"\x7fELF selector program"
    assert core[top + "lib/mojolearn_select"][0].mode == 0o755
    # the native command line, runnable, for every language's package
    assert core[top + "lib/mojolearn"][1] == b"\x7fELF command line" and core[top + "lib/mojolearn"][0].mode == 0o755
    # the C++ adapter without a checkout: its headers beside the C ones, its CMake package (the version file written
    # from its template), every directory a member of its own
    for h in sorted(NA.CPP_HEADER_DIR.glob("*.hpp")):
        assert core[top + "include/mojolearn/" + h.name][1] == h.read_bytes(), h.name
    for name in NA.CPP_CMAKE_FILES:
        assert core[top + "lib/cmake/mojolearn/" + name][1] == (NA.CPP_CMAKE_DIR / name).read_bytes(), name
    version_file = core[top + "lib/cmake/mojolearn/mojolearnConfigVersion.cmake"][1].decode()
    assert 'set(PACKAGE_VERSION "9.9.9")' in version_file and "@VERSION@" not in version_file
    for d in ("include/mojolearn", "lib/cmake", "lib/cmake/mojolearn"):
        assert core[top + d][0].isdir(), d
    assert not any(n.startswith(top + "lib/cmake") for n in nv)
    # without --mojo-package no Mojo package; with it, the core archive alone carries it at lib/mojo/
    assert (top + "lib/mojo/mojo_api.mojoc") not in core
    pkg = tmp_path / "mojo" / NA.MOJO_PACKAGE
    pkg.parent.mkdir()
    pkg.write_bytes(b"precompiled mojo api")
    assert NA.main(["archive", "--wheels", str(dist), "--out", str(tmp_path / "c"), "--mojo-package", str(pkg)]) == 0
    core_c = _members(tmp_path / "c" / core_name)
    assert core_c[top + "lib/mojo/mojo_api.mojoc"][1] == b"precompiled mojo api"
    assert core_c[top + "lib/mojo"][0].isdir()
    assert not any("mojo_api" in n for n in _members(tmp_path / "c" / nv_name))
    other = tmp_path / "mojo" / "other.mojoc"
    other.write_bytes(b"x")
    try:
        NA.main(["archive", "--wheels", str(dist), "--out", str(tmp_path / "d"), "--mojo-package", str(other)])
    except SystemExit as e:
        assert "mojo_api.mojoc" in str(e)
    else:
        raise AssertionError("a Mojo package of another name was archived")


def test_the_mojo_package_is_the_adapters_modules_only():
    """The Mojo API's package (native_archive.py mojo) holds the .mojo files directly in src/mojo_api, never its
    tests/ or install_check/ programs (main() is refused in a package), and none of its modules defines main()."""
    names = [p.name for p in NA.mojo_modules()]
    assert "estimators_generated.mojo" in names and "capi_extern.mojo" in names and "member.mojo" in names
    assert "stub_forms.mojo" not in names and "install_check.mojo" not in names
    assert all(p.parent == NA.MOJO_API for p in NA.mojo_modules())


def test_the_archive_refuses_wheels_that_are_not_the_releases(tmp_path):
    dist = _release_dist(tmp_path / "dist")
    core = next(dist.glob("mojolearn_core-*.whl"))
    core.write_bytes(core.read_bytes() + b"x")
    try:
        NA.main(["archive", "--wheels", str(dist), "--out", str(tmp_path / "a")])
    except SystemExit as e:
        assert "does not match" in str(e)
    else:
        raise AssertionError("a wheel that differs from SHA256SUMS was archived")


def test_the_formula_names_each_platforms_core_archive_and_refuses_what_is_missing(tmp_path):
    """The Homebrew formula from packaging/homebrew/mojolearn.rb.in: the version, each platform's core archive URL and
    sha256, the macOS floor's Homebrew name; a platform not asked is dropped whole; a platform asked with no archive,
    an unknown macOS floor and a placeholder left are refused."""
    template = NA.FORMULA_TEMPLATE.read_text()
    archives = {"linux-x86_64": ("mojolearn-9.9.9-manylinux_2_35_x86_64.tar.gz", "a" * 64, "manylinux_2_35_x86_64"),
                "macos-arm64": ("mojolearn-9.9.9-macosx_15_0_arm64.tar.gz", "b" * 64, "macosx_15_0_arm64")}
    text = NA.formula_text(template, "9.9.9", archives, "https://example.invalid/d/", list(NA.FORMULA_PLATFORMS))
    assert 'version "9.9.9"' in text and "class Mojolearn < Formula" in text
    assert 'url "https://example.invalid/d/mojolearn-9.9.9-manylinux_2_35_x86_64.tar.gz"' in text
    assert 'sha256 "%s"' % ("a" * 64) in text and 'sha256 "%s"' % ("b" * 64) in text
    assert "depends_on macos: :sequoia" in text and "# @begin" not in text and "@" not in text.replace("#{", "")
    linux = NA.formula_text(template, "9.9.9", archives, "file:///x", ["linux-x86_64"])
    assert "on_linux do" in linux and "on_macos do" not in linux and "macosx" not in linux
    for platforms, arch, word in ((["macos-arm64"], {}, "no core archive for macos-arm64"),
                                  (["macos-arm64"], {"macos-arm64": ("m.tar.gz", "c" * 64, "macosx_99_0_arm64")},
                                   "macOS 99")):
        try:
            NA.formula_text(template, "9.9.9", arch, "u", platforms)
        except SystemExit as e:
            assert word in str(e)
        else:
            raise AssertionError(word)
    try:
        NA.formula_text(template + "# @NEW_WORD@\n", "9.9.9", archives, "u", ["linux-x86_64"])
    except SystemExit as e:
        assert "@NEW_WORD@" in str(e)
    else:
        raise AssertionError("a placeholder left was not refused")


def test_the_release_manifest_names_each_archive_its_sha256_and_which_library_each_release_is(tmp_path, monkeypatch):
    """THE RELEASE MANIFEST (native_archive.py manifest -> NATIVE-ARCHIVES.txt on the release v<version>), which the R
    package's install_mojolearn() reads in place of a checksum carried in the package: the release with its C API
    version and schema hash, one `earlier` line per release before it (taken from the manifest published before, an
    entry of this version left out), where the archives are, the core archive by its platform and a vendor archive as
    <vendor>-<platform>, and sha256sum's line of each file. Archives of another version than the checkout's schema
    are refused. The R package holds no record of a release."""
    import re
    dist = _release_dist(tmp_path / "dist")
    assert NA.main(["archive", "--wheels", str(dist), "--out", str(tmp_path / "n")]) == 0
    listed = NA.listed_archives([tmp_path / "n"], "manifest")
    core = "mojolearn-9.9.9-%s.tar.gz" % TAG
    assert listed[("mojolearn", "linux-x86_64")][0] == core
    assert listed[("mojolearn-nvidia", "linux-x86_64")][0] == "mojolearn-nvidia-9.9.9-%s.tar.gz" % TAG
    assert listed[("mojolearn", "linux-x86_64")][1] == W.sha256_file(tmp_path / "n" / core)
    before = NA.manifest_text("9.9.8", 15, 111, "https://example.invalid/c/", {"linux-x86_64": ("o.tar.gz", "c" * 64)},
                              [("9.9.7", "14", "-5")])
    assert NA.manifest_entries(before) == [("9.9.8", "15", "111"), ("9.9.7", "14", "-5")]
    text = NA.manifest_text("9.9.9", 15, 222, "https://example.invalid/d",
                            {"linux-x86_64": (core, "a" * 64), "nvidia-linux-x86_64": ("n.tar.gz", "b" * 64)},
                            NA.manifest_entries(before) + [("9.9.9", "15", "1")])
    lines = text.splitlines()
    assert text.startswith(NA.MANIFEST_HEAD) and "# release 9.9.9 c_api 15 schema 222" in lines
    assert "# earlier 9.9.8 c_api 15 schema 111" in lines and "# earlier 9.9.7 c_api 14 schema -5" in lines
    assert not [ln for ln in lines if ln.startswith("# earlier 9.9.9")]
    assert "# archives https://example.invalid/d/" in lines
    assert "# platform linux-x86_64 %s" % core in lines and "# platform nvidia-linux-x86_64 n.tar.gz" in lines
    assert "%s  %s" % ("a" * 64, core) in lines and "%s  n.tar.gz" % ("b" * 64) in lines
    # every line is a comment or a sha256sum line: `sha256sum -c` reads the file as it is
    assert all(ln.startswith("#") or re.fullmatch(r"[0-9a-f]{64}  \S+", ln) for ln in lines)
    assert NA.manifest_entries(text)[0] == ("9.9.9", "15", "222")
    out = tmp_path / "m" / NA.MANIFEST_NAME
    try:
        NA.main(["manifest", "--native", str(tmp_path / "n"), "--url-base", "https://example.invalid/d/",
                 "--out", str(out)])
    except SystemExit as e:
        assert "mojolearn_api.json" in str(e)
    else:
        raise AssertionError("archives of version 9.9.9 got a manifest from a checkout of another version")
    monkeypatch.setattr(NA, "library_identity", lambda root=None: ("9.9.9", 15, 222))
    (tmp_path / "before.txt").write_text(before)
    assert NA.main(["manifest", "--native", str(tmp_path / "n"), "--url-base", "https://example.invalid/d/",
                    "--out", str(out), "--earlier", str(tmp_path / "before.txt")]) == 0
    written = out.read_text()
    assert "# release 9.9.9 c_api 15 schema 222" in written and "# earlier 9.9.8 c_api 15 schema 111" in written
    assert "%s  %s" % (W.sha256_file(tmp_path / "n" / core), core) in written
    assert not (ROOT / "r" / "mojolearn" / "R" / "native_archives.R").exists()
    library = (ROOT / "r" / "mojolearn" / "R" / "library.R").read_text()
    assert NA.MANIFEST_NAME in library and ".ml_native_archives" not in library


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


# ---- the NVIDIA wheel ships each library once (2026-12-16: the 0.9.1 NVIDIA wheel was 378,301,554 bytes, over PyPI's
# 262,144,000): no sm_89 `fast` set, every Linux library stripped as it is packed, each wheel's share of its limit

def test_the_release_builds_no_sm_89_fast_library(capsys):
    # THE ONE LIST (tools/ops/release_targets.py TARGETS; lane w521, 2026-12-20: sm_75's PTX libraries join it)
    assert W.release_libraries("linux") == [("sm_75", "identical"), ("sm_75", "fast"), ("sm_80", "identical"),
                                            ("sm_80", "fast"), ("sm_89", "identical"),
                                            ("gfx942", "identical"), ("gfx942", "fast")]
    assert W.release_libraries("linux", ("fast",)) == [("sm_75", "fast"), ("sm_80", "fast"), ("gfx942", "fast")]
    assert W.release_libraries("macos") == [("metal", "identical"), ("metal", "fast")]
    # the projects carry their vendor's targets, and the lists this file's readers use are the one list's
    assert dict((p, t) for p, _r, t in W.PROJECTS["linux"]) == {
        "mojolearn-core": ("host",), "mojolearn-nvidia": ("sm_75", "sm_80", "sm_89"), "mojolearn-amd": ("gfx942",),
        "mojolearn": ()}
    assert W.PROJECTS["macos"] == (("mojolearn", "full", ("host", "metal")),)
    assert W.RT.problems() == []
    # ONE VERIFICATION PER VENDOR: the verify columns do not grow with the targets
    # (lane w525: the CPU columns are two, x86-64 Linux and Apple Arm, both of the host library: release_columns)
    assert W.RT.release_columns() == {"cpu": ("host", "mojolearn_core"), "cpu-arm64-macos": ("host", "mojolearn_core"),
                                      "metal": ("metal", "mojolearn_core_metal_identical"),
                                      "cuda": ("sm_80", "mojolearn_core_sm_80_identical"),
                                      "hip": ("gfx942", "mojolearn_core_gfx942_identical")}
    assert W.RT.gate_libraries("cuda") == ("mojolearn_core_sm_89_identical", "mojolearn_core_sm_80_identical",
                                           "mojolearn_core_sm_80_fast")
    assert W.RT.gate_libraries("hip") == ("mojolearn_core_gfx942_identical", "mojolearn_core_gfx942_fast")
    assert W.RT.fast_gate_targets("linux") == ("sm_80", "gfx942")
    # what the release build job asks before it queues a library (tools/ops/capi_release_build_job.sh)
    for target, want in (("sm_89", "identical"), ("sm_80", "identical,fast"), ("sm_75", "identical,fast"),
                         ("gfx942", "identical,fast"), ("host", "identical")):
        assert W.main(["modes", target]) == 0
        assert capsys.readouterr().out.strip() == want
        assert W.RT.main(["modes", target]) == 0
        assert capsys.readouterr().out.strip() == want
    assert W.main(["modes", "sm_61"]) == 2  # PLANTED: an unknown target is refused
    assert W.RT.main(["modes", "sm_61"]) == 2
    capsys.readouterr()
    assert W.RT.main(["list", "--platform", "linux", "--host"]) == 0
    assert capsys.readouterr().out.strip() == "host,sm_75,sm_80,sm_89,gfx942"
    # the form of each target's device code, and what the native cubin stage and the build keys read of it
    assert [W.RT.device_code(t) for t in ("sm_75", "sm_80", "sm_89", "gfx942", "metal", "host")] == [
        "ptx", "ptx", "cubin", "hip", "metallib", "none"]
    assert W.RT.device_code("sm_90a") == "cubin" and W.RT.device_code("gfx90a") == "hip"   # (a build by hand)
    # a GPU front's row of columns.json names it (the selector's PTX rule reads it); the Linux tag follows the machine
    assert W.LIB_RE.match("libmojolearn_core_gfx90a_identical.so") and W.UNIT_RE.match(
        "libmojolearn_unit_linear_gfx90a_fast.so")
    import struct
    assert W.linux_tag(b"\x7fELF" + bytes(14) + struct.pack("<H", 62)) == "manylinux_2_35_x86_64"
    assert W.linux_tag(b"\x7fELF" + bytes(14) + struct.pack("<H", 183)) == "manylinux_2_35_aarch64"
    try:
        W.linux_tag(b"\x7fELF" + bytes(14) + struct.pack("<H", 243))   # PLANTED: RISC-V: no tag
    except SystemExit as e:
        assert "no Linux wheel tag" in str(e)
    else:
        raise AssertionError("a machine with no wheel tag was packed")


def test_pack_takes_no_sm_89_fast_library_and_wants_every_release_one(tmp_path, capsys):
    libs = tmp_path / "libs"
    libs.mkdir()
    for n in ("libmojolearn_core.so", "libmojolearn_core_sm_80_identical.so", "libmojolearn_core_sm_80_fast.so",
              "libmojolearn_core_sm_75_identical.so", "libmojolearn_core_sm_75_fast.so",
              "libmojolearn_core_sm_89_identical.so", "libmojolearn_core_sm_89_fast.so",
              "libmojolearn_core_gfx942_identical.so", "libmojolearn_core_gfx942_fast.so"):
        (libs / n).write_bytes(b"\x7fELF")
    found = W.core_libraries("linux", libs, ("identical", "fast"))
    assert [p.name for p in found["sm_89"]] == ["libmojolearn_core_sm_89_identical.so"]
    assert "libmojolearn_core_sm_89_fast.so is not a library of the release" in capsys.readouterr().out
    # PLANTED: the sm_80 fast library missing is refused by name (it is NVIDIA's only `fast` library)
    (libs / "libmojolearn_core_sm_80_fast.so").unlink()
    try:
        W.core_libraries("linux", libs, ("identical", "fast"))
    except SystemExit as e:
        assert "libmojolearn_core_sm_80_fast.so" in str(e)
    else:
        raise AssertionError("a release without the sm_80 fast library was packed")


def test_the_set_audit_refuses_an_sm_89_fast_library_and_a_native_set_without_fatbins():
    from test_host_math import elf
    from test_cubin_contract import fake_fatbin
    img = elf(["memcpy"], [], ["libc.so.6"])

    def audited(libs):
        return W.audit_set([{"platform": "linux", "libs": libs, "columns": None, "units": None, "role": "nvidia"}])
    # PLANTED: an sm_89 fast front and its unit are no library of the release
    bad = [p for p in audited({"libmojolearn_core_sm_89_fast.so": img, "libmojolearn_unit_linear_sm_89_fast.so": img})
           if "is no library of the release" in p]
    assert bad == ["linux: libmojolearn_core_sm_89_fast.so is no library of the release (sm_89 fast is not built: "
                   "MODES_OF)",
                   "linux: libmojolearn_unit_linear_sm_89_fast.so is no library of the release (sm_89 fast is not "
                   "built: MODES_OF)"]
    assert not [p for p in audited({"libmojolearn_core_sm_80_fast.so": img}) if "no library of the release" in p]
    # the sm_89 identical front with no device code passes alone (the 0.9.1 false alarm) when a unit holds the fatbins
    ok = audited({"libmojolearn_core_sm_89_identical.so": img,
                  "libmojolearn_unit_linear_sm_89_identical.so": img + fake_fatbin(89)})
    assert not [p for p in ok if "fatbin" in p]
    # PLANTED: the whole set without a fatbin is refused, naming the set
    none = audited({"libmojolearn_core_sm_89_identical.so": img, "libmojolearn_unit_linear_sm_89_identical.so": img})
    assert "wheel audit: the set sm_89_identical embeds no fatbin in any of its 2 libraries" in none


def _fake_tools(tmp_path, strip_appends=b""):
    """strip and patchelf stand-ins that log their calls in order; this strip appends `strip_appends` to the file (so
    the stripped bytes differ from the built ones)."""
    log = tmp_path / "calls.log"
    tools = {}
    for name in ("strip", "patchelf"):
        p = tmp_path / name
        body = '#!/bin/sh\necho "%s $*" >> "%s"\n' % (name, log)
        if name == "strip" and strip_appends:
            body += 'for f; do :; done\nprintf "%s" >> "$f"\n' % strip_appends.decode()
        p.write_text(body)
        p.chmod(0o755)
        tools[name] = str(p)
    return tools, log


def test_relocate_strips_every_linux_library_before_patchelf_and_the_digest_is_of_the_stripped_bytes(tmp_path):
    from test_host_math import elf
    tools, log = _fake_tools(tmp_path, strip_appends=b"S")
    built = elf(["memcpy"], ["mojolearn_fit"], ["libc.so.6"])
    src = tmp_path / "libmojolearn_core_sm_80_fast.so"
    src.write_bytes(built)
    (tmp_path / "stage").mkdir()
    dst = tmp_path / "stage" / src.name
    W.relocate("linux", src, dst, tools)
    # strip first, then patchelf (a strip after patchelf can break the image); the built file is never touched
    assert log.read_text().splitlines() == ["strip --strip-unneeded %s" % dst, "patchelf --set-rpath $ORIGIN %s" % dst]
    assert src.read_bytes() == built and dst.read_bytes() == built + b"S"
    # what ships is named by the stripped bytes' digest (columns.json's row of the staged file)
    assert W.column_row(dst)["sha256"] == W.sha256_bytes(built + b"S") != W.sha256_bytes(built)
    # PLANTED: no strip is refused, never a wheel of unstripped libraries
    try:
        W.relocate("linux", src, dst, {"patchelf": tools["patchelf"]})
    except SystemExit as e:
        assert "no strip" in str(e)
    else:
        raise AssertionError("a Linux library was packed without strip")


def test_the_audit_says_each_wheels_size_and_share_warns_at_90_and_fails_over(tmp_path, monkeypatch, capsys):
    import argparse
    w = wheel(tmp_path, "mojolearn", {}, ["mojolearn-core==9.9.9", "mojolearn-nvidia==9.9.9", "mojolearn-amd==9.9.9"])
    size = w.stat().st_size
    text, level = W.size_line(w.name, size, size * 2, "mojolearn")
    assert level == "ok" and text == "%s: %d bytes, 50.0%% of PyPI's %d for mojolearn" % (w.name, size, size * 2)
    assert W.size_line("x", 90, 100, "p") == ("x: 90 bytes, 90.0% of PyPI's 100 for p (WARNING: at 90% of the limit "
                                              "or more)", "warn")
    assert W.size_line("x", 89, 100, "p")[1] == "ok" and W.size_line("x", 101, 100, "p")[1] == "over"
    args = argparse.Namespace(wheels=[str(w)], version="9.9.9", json=str(tmp_path / "audit.json"))
    # PLANTED: at 95 % of the limit the audit names the wheel with a warning in its output and JSON (this lone meta wheel
    # fails the set's other rules; the size is not among its problems)
    limit = int(size / 0.95)
    monkeypatch.setattr(W, "file_limits", lambda: (limit, {}))
    W.audit(args)
    out = capsys.readouterr().out
    assert "capi_wheel audit: size " + W.size_line(w.name, size, limit, "mojolearn")[0] in out and "WARNING" in out
    assert "1 size warnings" in out
    import json
    doc = json.loads((tmp_path / "audit.json").read_text())
    assert doc["sizes"][0]["level"] == "warn" and doc["warnings"] and doc["wheels"][0]["size"] == size
    # PLANTED: one byte over the limit fails, as before
    monkeypatch.setattr(W, "file_limits", lambda: (size - 1, {}))
    assert W.audit(args) == 1
    out = capsys.readouterr().out
    assert "OVER the limit" in out and "over PyPI's %d for mojolearn" % (size - 1) in out


def test_planted_an_unverified_nvidia_library_of_another_device_program_is_refused():
    """(audit w521a) ONE VERIFICATION PER VENDOR, HELD BY THE BYTES: every NVIDIA `identical` library the release does
    not verify (another PTX target's, read from its bytes; the native one's, from the record its build wrote before
    the cubin stage) is the device program of the one library the release verifies, unit for unit, or the release is
    refused."""
    from test_cubin_contract import fake_fatbin
    from test_ptx_contract import PTX_EXACT, blob
    import ptx_contract as pc
    verified = W.RT.verify_target("cuda")
    assert verified == "sm_80" and W.RT.device_code("sm_75") == "ptx" and W.RT.device_code("sm_89") == "cubin"

    def names(target, mode="identical"):
        return ("libmojolearn_core_%s_%s.so" % (target, mode), "libmojolearn_unit_linear_%s_%s.so" % (target, mode))
    (f80, u80), (f75, u75), (f89, u89) = names("sm_80"), names("sm_75"), names("sm_89")
    p80 = PTX_EXACT.replace(b".target sm_90a", b".target sm_80")
    p75 = p80.replace(b".target sm_80", b".target sm_75").replace(b".version 8.5", b".version 6.4")
    front, native = b"\x7fELF" + b"\0" * 60 + b"a front with no kernel\0", b"\x7fELF" + b"\0" * 60 + fake_fatbin(89)
    shipped = {f80: front, u80: blob(p80), f75: front, u75: blob(p75), f89: front, u89: native}
    program = pc.program_digest(shipped[u80])
    assert program and W.same_program_problems(shipped, {u89: program}) == []
    # PLANTED: a kernel of the sm_75 library is not the verified library's (its operands exchanged)
    other = blob(p75.replace(b"%r4, %r2, %r3", b"%r4, %r3, %r2", 1))
    said = W.same_program_problems(dict(shipped, **{u75: other}), {u89: program})
    assert len(said) == 1 and said[0].startswith("same program: %s is not the device program of %s" % (u75, u80))
    assert "tools/ops/release_targets.py" in said[0]
    # PLANTED: the native library's machine code was made from another program; and from nobody knows what
    said = W.same_program_problems(shipped, {u89: pc.PROGRAM_FORM + ":" + "0" * 64})
    assert len(said) == 1 and said[0].startswith("same program: %s is not the device program of %s" % (u89, u80))
    said = W.same_program_problems(shipped, {})
    assert said == ["same program: %s has no record of the PTX its machine code was made from (units.json "
                    "\"program\", written by tools/ops/capi_split.py build): build it again, not from an older store"
                    % u89]
    # PLANTED: machine code in a native library whose verified twin holds no kernel
    said = W.same_program_problems(dict(shipped, **{f89: native}), {u89: program})
    assert len(said) == 1 and f89 in said[0] and "has no record" in said[0]
    # PLANTED: a verified unit with no kernel beside a PTX twin that has one
    said = W.same_program_problems(dict(shipped, **{u80: front}), {u89: ""})
    assert len(said) == 1 and u75 in said[0] and "verified no PTX" in said[0]
    # `fast` libraries are not compared (nothing promises their bits), nor anything without the verified library
    f80f, u80f = names("sm_80", "fast")
    f75f, u75f = names("sm_75", "fast")
    assert W.same_program_problems({f80f: front, u80f: blob(p80), f75f: front, u75f: other}, {}) == []
    assert W.same_program_problems({f89: native, u89: native, f75: front, u75: other}, {}) == []
    # AMD and Apple: one target each, nothing to compare
    assert W.same_program_problems({"libmojolearn_core_gfx942_identical.so": front,
                                    "libmojolearn_core_metal_identical.dylib": front}, {}) == []

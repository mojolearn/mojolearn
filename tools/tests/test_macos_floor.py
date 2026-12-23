# SPDX-License-Identifier: Apache-2.0
"""tools/ops/macos_floor.py: the macOS wheel's tag comes from what the wheel really carries (lane w508, 2026-12-19).

The tag is the highest of every library's Mach-O minimum, every embedded Metal payload's platform version and the Mojo
runtime's floor (15.0); a requested floor below that is refused, never written. Apple's tools (otool, metal-objdump)
are replaced here by fakes that print their output form for small synthetic libraries: no Mac tool, no build, no GPU.
Also the two settings that put the release at macOS 15: the Metal libraries' target (capi_build.sh) and the floor the
release packs at (build_macos.py)."""
from pathlib import Path
import json
import re
import struct
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tools" / "ops"), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import macos_floor as MF  # noqa: E402


def metallib(version):
    """A synthetic metallib: the MTLB magic, its size at byte 16, and a marker naming the platform version the fake
    metal-objdump reports for it (the real tool reads the AIR triple's version)."""
    body = b"V=" + version.encode() + b";"
    size = 88 + len(body)
    head = b"MTLB" + b"\0" * 12 + struct.pack("<Q", size) + b"\0" * (88 - 24)
    return head + body


def library(tmp_path, name, minos, payloads):
    """A file that stands for one dylib: its Mach-O minimum (read by the fake otool) and its embedded metallibs."""
    path = tmp_path / name
    path.write_bytes(b"MINOS=" + minos.encode() + b";" + b"".join(b"pad" + metallib(v) for v in payloads))
    return path


def fake_tools(argv, cwd=None, text=False):
    if argv[0] == "otool":
        minos = re.search(rb"MINOS=([0-9.]+);", Path(argv[2]).read_bytes())[1].decode()
        return ("Mach header\nLoad command 0\n      cmd LC_SEGMENT_64\nLoad command 9\n      cmd LC_BUILD_VERSION\n"
                "  cmdsize 32\n platform 1\n    minos %s\n      sdk 26.0\n" % minos)
    assert argv[:4] == ["xcrun", "metal-objdump", "--metallib", "--all-headers"], argv
    out = b""
    for name in argv[4:]:
        version = re.search(rb"V=([0-9.]+);", (Path(cwd) / name).read_bytes())[1].decode()
        major, minor, update = (version.split(".") + ["0", "0"])[:3]
        out += (name.encode() + b":\nHeader:\nPlatform: MACOS\nPlatformMajor: " + major.encode()
                + b"\nPlatformMinor: " + minor.encode() + b"\nPlatformUpdate: " + update.encode()
                + b"\nSDK Version: 26.0\n")
    return out


@pytest.fixture(autouse=True)
def tools(monkeypatch):
    monkeypatch.setattr(MF.subprocess, "check_output", fake_tools)


def test_metal_payloads_at_macos_15_tag_the_wheel_15(tmp_path):
    libs = [library(tmp_path, "libmojolearn_core.dylib", "11.0", []),
            library(tmp_path, "libmojolearn_core_metal_identical.dylib", "11.0", ["15.0", "15.0"]),
            library(tmp_path, "libmojolearn_unit_a_metal_fast.dylib", "11.0", ["15.0"])]
    report = MF.inspect(libs, "15.0")
    assert report["required_floor"] == "15.0" and report["selected_floor"] == "15.0"
    assert report["tag"] == "macosx_15_0_arm64"
    minimums = [p["minimum"] for r in report["native_files"] for p in r["metal_payloads"]]
    assert minimums == ["15.0", "15.0", "15.0"]


def test_one_macos_26_payload_raises_the_tag_to_26(tmp_path):
    libs = [library(tmp_path, "libmojolearn_core_metal_identical.dylib", "11.0", ["15.0", "26.0"])]
    report = MF.inspect(libs)
    assert report["required_floor"] == "26.0" and report["tag"] == "macosx_26_0_arm64"


def test_a_floor_below_a_payloads_minimum_is_refused(tmp_path):
    libs = [library(tmp_path, "libmojolearn_core.dylib", "11.0", []),
            library(tmp_path, "libmojolearn_core_metal_identical.dylib", "11.0", ["15.0", "26.0"])]
    with pytest.raises(ValueError, match=r"requested macOS floor 15\.0 is below the required native/Metal/runtime "
                                         r"floor 26\.0"):
        MF.inspect(libs, "15.0")


def test_a_floor_below_a_libraries_macho_minimum_is_refused(tmp_path):
    libs = [library(tmp_path, "libmojolearn_select.dylib", "26.0", [])]
    with pytest.raises(ValueError, match=r"requested macOS floor 15\.0 is below .* floor 26\.0"):
        MF.inspect(libs, "15.0")


def test_libraries_below_the_runtime_floor_still_tag_15(tmp_path):
    report = MF.inspect([library(tmp_path, "libmojolearn_core.dylib", "11.0", [])])
    assert report["tag"] == "macosx_15_0_arm64" and report["required_floor"] == MF.SUPPORTED_RUNTIME_FLOOR


def test_a_patch_level_minimum_is_refused_not_rounded_down(tmp_path):
    libs = [library(tmp_path, "libmojolearn_core_metal_fast.dylib", "11.0", ["15.2.1"])]
    with pytest.raises(ValueError, match="patch deployment minimum cannot be represented by the wheel tag: 15.2.1"):
        MF.inspect(libs)


def test_metal_floor_reads_the_one_byte_minor_fields_of_apples_tool():
    out = b"Platform: MACOS\nPlatformMajor: 15\nPlatformMinor: \x00\nPlatformUpdate: \x00\n"
    assert MF.metal_floor(out) == (15, 0, 0)
    with pytest.raises(ValueError, match="not a macOS payload"):
        MF.metal_floor(b"Platform: IOS\nPlatformMajor: 18\n")


def test_tag_problem_refuses_a_tag_below_the_runtime_floor():
    assert MF.tag_problem("macosx_15_0_arm64") is None
    assert MF.tag_problem("macosx_26_0_arm64") is None
    assert MF.tag_problem("macosx_14_0_arm64") == "macosx_14_0_arm64 is below the Mojo runtime's macOS floor 15.0"
    assert MF.tag_problem("macosx_15_0_x86_64") == "macosx_15_0_x86_64 is not macosx_<major>_<minor>_arm64"


def test_the_release_builds_metal_for_apple_m1_and_packs_at_the_runtime_floor():
    # the Metal target without Metal 4 (its AIR is macOS 15), never the family spelling that took Metal 4 on a macOS 26
    # builder; and the pack's floor is the runtime's, so a Metal 4 payload refuses the wheel
    # and the number is stated once (macos_floor.py): the build's target, the pack, the rows and the docs read it
    build = (ROOT / "tools" / "ops" / "capi_build.sh").read_text()
    assert ('apple_accel=${MOJOLEARN_APPLE_ACCELERATOR-$(python3 "$(dirname "$0")/macos_floor.py" --metal-accelerator)}'
            in build)
    assert MF.METAL_ACCELERATOR == "apple-m1"
    from release_tool import build_macos as BM
    assert BM.MACOS_FLOOR == MF.METAL_MINIMUM_MACOS == MF.SUPPORTED_RUNTIME_FLOOR == "15.0"
    assert '"--macos-floor", MACOS_FLOOR' in (ROOT / "tools" / "release_tool" / "build_macos.py").read_text()
    hosted = (ROOT / ".github" / "workflows" / "apple-release-build.yml").read_text()
    assert '--macos-floor "$(python3 tools/ops/macos_floor.py --metal-minimum)"' in hosted


def air(*targets):
    """A metallib whose AIR names TARGETS as the compiler writes them (0.9.1's libraries: one name a payload)."""
    body = b"".join(b"\xde\xc0" + t.encode() + b"\0" for t in targets)
    return b"MTLB" + b"\0" * 12 + struct.pack("<Q", 88 + len(body)) + b"\0" * (88 - 24) + body


def test_the_build_refuses_a_metal_library_compiled_for_another_macos(tmp_path, capsys, monkeypatch):
    """THE MINIMUM IS CHECKED, not inferred: the target in every payload is METAL_MINIMUM_MACOS, or the library is
    refused by name; the split build, the audit of a stored library and the one-library build all ask."""
    import capi_split as CS
    right, wrong = "air64-apple-macosx15.0.0", "air64-apple-macosx26.0.0"
    assert MF.METAL_MINIMUM_MACOS == "15.0"
    good = b"code" + air(right) + b"pad" + air(right)
    assert MF.target_problems("lib.dylib", good) == [] and MF.target_problems("lib.dylib", b"no kernel") == []
    # PLANTED: what 0.9.1 shipped, a newer AIR triple's spelling, a payload of two targets, one that names none
    for payload, words in ((air(wrong), "macOS 26.0"), (air("air64_v28-apple-macosx26.1.0"), "macOS 26.1"),
                           (air(right, wrong), "macOS 15.0 and macOS 26.0"), (air("air64-apple-macosx"), "no macOS")):
        said = MF.target_problems("lib.dylib", good + payload)
        assert len(said) == 1 and "lib.dylib: 1 of its 3 Metal libraries compiled for " + words in said[0], said
        assert "--target-accelerator " + MF.METAL_ACCELERATOR in said[0]
    keep, refuse = tmp_path / "keep.dylib", tmp_path / "refuse.dylib"
    keep.write_bytes(good)
    refuse.write_bytes(good + air(wrong))
    assert MF.main(["--check-target", str(keep)]) == 0 and capsys.readouterr().out == ""
    assert MF.main(["--check-target", str(keep), str(refuse)]) == 1
    assert "REFUSING: refuse.dylib: 1 of its 3" in capsys.readouterr().out
    # the callers: the stored library's audit (both modes), the split build's worker, the one-library build
    # (these files are no Mach-O images: the checks that read their dynamic tables are left out here)
    monkeypatch.setattr(CS, "export_problems", lambda *a, **k: [])
    monkeypatch.setattr(CS, "library_target_problems", lambda *a, **k: [])
    for mode in ("identical", "fast"):
        assert any("compiled for macOS 26.0" in line for line in CS.audit_library(refuse, "metal", mode, []))
        assert not any("Metal libraries compiled for" in line for line in CS.audit_library(keep, "metal", mode, []))
    build = (ROOT / "tools" / "ops" / "capi_split.py").read_text()
    assert "errors = macos_floor.target_problems(out.name, Path(out).read_bytes())" in build
    one = (ROOT / "tools" / "ops" / "capi_build.sh").read_text()
    assert 'python3 tools/ops/macos_floor.py --check-target "$out"' in one


def test_the_stated_minimum_and_target_are_printed_for_the_shell(capsys):
    assert MF.main(["--metal-minimum"]) == 0 and capsys.readouterr().out == MF.METAL_MINIMUM_MACOS + "\n"
    assert MF.main(["--metal-accelerator"]) == 0 and capsys.readouterr().out == MF.METAL_ACCELERATOR + "\n"


def test_the_metal_rows_carry_the_minimum_and_the_probe_the_library_choice_reads(tmp_path):
    """`capi_wheel.py columns` over a directory: each Metal row states the one minimum and names the probe file, which
    is the smallest payload of the first Metal library that has one; the CPU row states neither, and a set with no
    Metal payload names no probe. The audit refuses a row without them and a probe no shipped library holds."""
    import capi_wheel as W
    small, large = metallib("15.0"), metallib("15.0.0")
    library(tmp_path, "libmojolearn_core.dylib", "11.0", [])
    library(tmp_path, "libmojolearn_core_metal_identical.dylib", "11.0", [])
    unit = tmp_path / "libmojolearn_unit_cluster_metal_identical.dylib"
    unit.write_bytes(b"code" + large + b"pad" + small)
    assert W.main(["columns", str(tmp_path), "--version", "9.9.9"]) == 0
    doc = json.loads((tmp_path / "columns.json").read_text())
    rows = {r["vendor"]: r for r in doc["columns"]}
    assert rows["metal"]["minimum_macos"] == MF.METAL_MINIMUM_MACOS and rows["metal"]["probe"] == MF.PROBE_FILE
    assert "minimum_macos" not in rows["cpu"] and "probe" not in rows["cpu"]
    assert (tmp_path / MF.PROBE_FILE).read_bytes() == small
    shipped = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    assert W.metal_row_problems("macos", doc, shipped) == []
    # PLANTED: another file's bytes, no probe file, a row without the minimum
    assert "no payload of a shipped Metal library" in W.metal_row_problems(
        "macos", doc, dict(shipped, **{MF.PROBE_FILE: b"MTLB other"}))[0]
    bare = {n: d for n, d in shipped.items() if n != MF.PROBE_FILE}
    assert "no metal_probe.metallib" in W.metal_row_problems("macos", doc, bare)[0]
    del rows["metal"]["minimum_macos"]
    assert "states no minimum macOS" in W.metal_row_problems("macos", doc, shipped)[0]
    assert W.metal_probe([dict(rows["metal"])], [tmp_path / "libmojolearn_core_metal_identical.dylib"]) == {}

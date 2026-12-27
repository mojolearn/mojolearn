#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The macOS wheel's floor, derived from the shipped native and Metal metadata.

    python3 tools/ops/macos_floor.py LIB.dylib...     # prints the wheel tag (macosx_<major>_<minor>_arm64)
    python3 tools/ops/macos_floor.py --metal-minimum | --metal-accelerator    # the one stated minimum, its target
    python3 tools/ops/macos_floor.py --check-target LIB.dylib...              # 1: a Metal payload of another minimum

RESTORED (audit of lane lost-mechanisms, 2026-12-09, item P3) from the old package's bindings/macos/compatibility.py
(deleted with bindings/ in e8b04101e1; text at e8b04101e1^). The C library's packer (tools/ops/capi_wheel.py pack) had
fixed the macOS tag at macosx_11_0_arm64, the link floor capi_build.sh passes, while the old build derived it: the
highest of every library's Mach-O minimum (LC_BUILD_VERSION minos / LC_VERSION_MIN_MACOSX), every embedded metallib's
deployment platform version (Apple's metal-objdump), and the pinned Mojo runtime's floor, macOS 15.0 (2026-10-22: a
wheel tagged 11.0 carried macOS 26 Metal payloads inside minos-11 libraries, so pip installed it where it could not
run). The rules are the old ones: a requested floor below the derived one is refused, and a patch-level minimum
(the tag holds major and minor only) is refused rather than rounded down.

What changed: the inputs (the staged libraries of a C-library wheel, not a bindings tree), and the metallib scan
checks the MTLB header and size only (the old one also asked check_gpu_embedded.metallib_kernels to classify each
payload; tools/ops/air_contract.py `embedded` asks that question in the build). Packaging inspection only: Apple's
tools read exact existing bytes; nothing is rewritten.
"""
import argparse
import hashlib
import json
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

# Pinned Mojo 1.0 supports macOS 15+. Native dylib minos alone does not describe the runtime/GPU contract:
# https://mojolang.static.modular.com/1.0.0/docs/requirements/
SUPPORTED_RUNTIME_FLOOR = "15.0"
#: THE METAL LIBRARY'S MINIMUM MACOS, stated once (lane w704, 2026-12-22; how it is reached: lane w943, 2026-12-26).
#: It is the runtime's own floor, so no lower minimum is useful. Every kernel is compiled for it because
#: tools/compile_slot.sh gives the compile of a Metal target MACOSX_DEPLOYMENT_TARGET with this value: the Mojo compiler
#: names no macOS to Apple's `metal`, which otherwise takes the installed SDK's newest. Also read by: the build of every
#: Metal library (`target_problems`: one compiled for another macOS is refused), the store key of a Metal library
#: (tools/ops/unit_store.py fields_of),
#: the release's pack (tools/release_tool/build_macos.py, .github/workflows/apple-release-build.yml: a payload above it
#: refuses the wheel, whose tag is this number), the Metal rows of columns.json ("minimum_macos", what the library
#: choice, adapters/select/mojolearn_select.c, compares the Mac with) and the docs (docs-site/conf.py {{macos_minimum}};
#: the README files' generated paragraph, tools/ops/adapter_templates/descriptions.py `mac_minimum`).
METAL_MINIMUM_MACOS = SUPPORTED_RUNTIME_FLOOR
#: the accelerator name of the Metal libraries: Metal 3.2 without Metal 4 (`apple-m1-metal4` would need macOS 26)
METAL_ACCELERATOR = "apple-m1"
#: the set's small Metal library, beside the libraries: the library choice loads it to see whether Metal starts here
PROBE_FILE = "metal_probe.metallib"
TAG = re.compile(r"^macosx_([0-9]+)_([0-9]+)_arm64$")


def version(text):
    if not re.fullmatch(r"[0-9]+(?:\.[0-9]+){0,2}", text):
        raise ValueError("invalid macOS version: " + repr(text))
    words = tuple(map(int, text.split(".")))
    return words + (0,) * (3 - len(words))


def version_text(words):
    return ".".join(map(str, words if words[2] else words[:2]))


def minimum_words():
    """METAL_MINIMUM_MACOS as a text for users says it: "15", "15.4"."""
    return re.sub(r"\.0$", "", METAL_MINIMUM_MACOS)


def macho_floor(output):
    floors = []
    for block in re.split(r"\nLoad command [0-9]+\n", output):
        if re.search(r"\bcmd LC_BUILD_VERSION\b", block):
            platform = re.search(r"\n\s*platform\s+(\S+)", block)
            minimum = re.search(r"\n\s*minos\s+(\S+)", block)
            if not platform or platform[1] not in ("1", "MACOS", "macos") or not minimum:
                raise ValueError("native payload has unsupported/missing macOS build metadata")
            floors.append(version(minimum[1]))
        elif re.search(r"\bcmd LC_VERSION_MIN_MACOSX\b", block):
            minimum = re.search(r"\n\s*version\s+(\S+)", block)
            if not minimum:
                raise ValueError("native payload has no macOS minimum version")
            floors.append(version(minimum[1]))
    if not floors:
        raise ValueError("native payload has no macOS deployment load command")
    return max(floors)


def metal_floor(output):
    if not re.search(rb"(?m)^Platform: MACOS\r?$", output):
        raise ValueError("embedded Metal library is not a macOS payload")
    values = []
    for name in (b"PlatformMajor", b"PlatformMinor", b"PlatformUpdate"):
        # Apple metal-objdump prints major numerically; its current minor and update fields use one-byte characters
        # (including NUL). Accept both this observed tool output and ordinary numeric output, fail closed for anything
        # else. SDK version is deliberately not consulted.
        prefix = rb"(?m)^" + name + rb": "
        number = re.search(prefix + rb"([0-9]+)\r?\n", output)
        octet = re.search(prefix + rb"(.)\n", output, re.DOTALL)
        if number:
            values.append(int(number[1]))
        elif octet:
            values.append(octet[1][0])
        else:
            raise ValueError("Metal tool omitted " + name.decode())
    if values[0] == 0:
        raise ValueError("Metal library has no deployment major version")
    return tuple(values)


def metallibs(data):
    """(offset, bytes) of every embedded metallib: the MTLB magic and a size field that fits the file."""
    offset = 0
    while (offset := data.find(b"MTLB", offset)) >= 0:
        start = offset
        offset += 4
        if start + 88 > len(data):
            continue
        size = struct.unpack_from("<Q", data, start + 16)[0]
        if not 88 <= size <= len(data) - start:
            continue
        yield start, data[start:start + size]


#: the target the compiler writes into every kernel's AIR, kept as text in the metallib: `air64-apple-macosx15.0.0`
_AIR_TARGET = re.compile(rb"air64[\w-]*-apple-macosx([0-9]+(?:\.[0-9]+){0,2})")


def target_problems(name, data):
    """THE MINIMUM CHECKED WHERE IT IS MADE (audit w704a, 2026-12-22): why the library NAME with bytes DATA may not be
    kept, or []: every embedded Metal library must have been compiled for METAL_MINIMUM_MACOS and nothing else, read
    from the target the compiler wrote into it (0.9.1's said macOS 26 while the package promised less). A payload that
    names no target is refused too: its minimum is not known. A library with no Metal payload passes. Read in the
    build (tools/ops/capi_split.py `build` and `audit_library`, capi_build.sh) with no Apple tool; the pack reads the
    same minimum again with Apple's own (`inspect`)."""
    want, found, total = version(METAL_MINIMUM_MACOS), {}, 0
    for _offset, blob in metallibs(data):
        total += 1
        targets = {version(t.decode()) for t in _AIR_TARGET.findall(blob)}
        if targets != {want}:
            words = " and ".join("macOS " + version_text(t) for t in sorted(targets)) or "no macOS it names"
            found[words] = found.get(words, 0) + 1
    return ["%s: %d of its %d Metal libraries compiled for %s, not macOS %s (tools/ops/macos_floor.py METAL_MINIMUM_MACOS; "
            "--target-accelerator %s compiles for it)" % (name, n, total, words, METAL_MINIMUM_MACOS, METAL_ACCELERATOR)
            for words, n in sorted(found.items())]


def probe(paths):
    """The bytes of PROBE_FILE for the Metal libraries PATHS: the smallest metallib embedded in the first of them (by
    name) that embeds any, None when none does. One of the set's own kernels' libraries, so it needs the macOS they
    need. Serial by nature: it stops at the first library with a payload."""
    for path in sorted(Path(p) for p in paths):
        blobs = [blob for _offset, blob in metallibs(path.read_bytes())]
        if blobs:
            return min(blobs, key=len)
    return None


def inspect(paths, requested=None):
    """The floor of the given libraries: {required_floor, selected_floor, tag, native_files, ...}."""
    paths = sorted(Path(p) for p in paths)
    if not paths:
        raise ValueError("a macOS wheel requires staged native payloads before tagging")
    floor = version(SUPPORTED_RUNTIME_FLOOR)
    records, metal_headers = [], {}
    with tempfile.TemporaryDirectory(prefix="mojolearn-metal-metadata-") as temp:
        for path in paths:
            data = path.read_bytes()
            native = macho_floor(subprocess.check_output(["otool", "-l", str(path)], text=True))
            floor = max(floor, native)
            payloads = []
            for offset, blob in metallibs(data):
                # only byte-identical full libraries share inspection; the version comes from Apple's tool
                key = hashlib.sha256(blob).hexdigest()
                if key not in metal_headers:
                    (Path(temp) / (key + ".metallib")).write_bytes(blob)
                    metal_headers[key] = None
                payloads.append(dict(offset=offset, size=len(blob), sha256=key))
            records.append(dict(path=path.name, sha256=hashlib.sha256(data).hexdigest(),
                                macho_minimum=version_text(native), metal_payloads=payloads))
        keys = list(metal_headers)
        # Apple accepts several object files: bounded batches keep argv small without a launch per payload
        for start in range(0, len(keys), 128):
            batch = keys[start:start + 128]
            output = subprocess.check_output(["xcrun", "metal-objdump", "--metallib", "--all-headers",
                                              *(key + ".metallib" for key in batch)], cwd=temp)
            sections = re.split(rb"(?m)^([0-9a-f]{64})\.metallib:\r?\n", output)
            if len(sections) != 1 + 2 * len(batch) or sections[0].strip():
                raise ValueError("Metal tool did not identify every inspected payload")
            seen = set()
            for index in range(1, len(sections), 2):
                key = sections[index].decode()
                if key not in batch or key in seen:
                    raise ValueError("Metal tool returned a missing/duplicate payload identity")
                seen.add(key)
                minimum = metal_floor(sections[index + 1])
                metal_headers[key] = minimum
                floor = max(floor, minimum)
        for record in records:
            for payload in record["metal_payloads"]:
                payload["minimum"] = version_text(metal_headers[payload["sha256"]])
    required = floor
    if requested is not None:
        override = version(requested)
        if override < required:
            raise ValueError("requested macOS floor " + requested + " is below the required native/Metal/runtime "
                             "floor " + version_text(required))
        floor = override
    # the wheel tag holds major and minor: a patch minimum cannot be rounded down into a broader promise
    if floor[2]:
        raise ValueError("macOS patch deployment minimum cannot be represented by the wheel tag: " + version_text(floor))
    return dict(required_floor=version_text(required), selected_floor=version_text(floor),
                tag="macosx_%d_%d_arm64" % (floor[0], floor[1]), supported_runtime_floor=SUPPORTED_RUNTIME_FLOOR,
                native_files=records)


def tag_problem(tag):
    """Why a macOS wheel tag cannot be one this release writes (below the runtime floor, or not the form), or None."""
    m = TAG.match(tag)
    if not m:
        return "%s is not macosx_<major>_<minor>_arm64" % tag
    if (int(m.group(1)), int(m.group(2)), 0) < version(SUPPORTED_RUNTIME_FLOOR):
        return "%s is below the Mojo runtime's macOS floor %s" % (tag, SUPPORTED_RUNTIME_FLOOR)
    return None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="*", type=Path)
    ap.add_argument("--metal-minimum", action="store_true", help="print the Metal libraries' minimum macOS and stop")
    ap.add_argument("--metal-accelerator", action="store_true",
                    help="print the accelerator name that compiles for it and stop")
    ap.add_argument("--check-target", action="store_true",
                    help="exit 1 naming each library whose Metal payloads were not compiled for that minimum")
    ap.add_argument("--requested-floor")
    ap.add_argument("--receipt", type=Path)
    a = ap.parse_args(argv)
    if a.metal_minimum or a.metal_accelerator:
        print(METAL_MINIMUM_MACOS if a.metal_minimum else METAL_ACCELERATOR)
        return 0
    if not a.paths:
        ap.error("name the libraries to inspect")
    if a.check_target:
        problems = [line for p in a.paths for line in target_problems(p.name, p.read_bytes())]
        for line in problems:
            print("macos_floor: REFUSING: " + line)
        return 1 if problems else 0
    report = inspect(a.paths, a.requested_floor)
    if a.receipt:
        a.receipt.write_text(json.dumps(report, indent=2) + "\n")
    print(report["tag"])
    return 0


if __name__ == "__main__":
    sys.exit(main())

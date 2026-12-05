#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE CAPTURE INPUTS FROM THE FROZEN WHEELS WITH THE PATCHED VERIFY FIXTURES (lane verify-getstate-timing,
2026-12-02; Andrew: patch verify, repack, no refreeze).

    python3 tools/verify_fixture_wheels.py --release DIR [--out DIR] [--columns nvidia,amd,apple]

DIR is release/<v>/<commit12>/. For each column it writes OUT/<column>/ (default DIR/identity-wheels/public-in-v2/):
the column's release wheels with every wheel_table_repack.VERIFY_FIXTURE_MODULES member replaced by this checkout's
python/<member> (tools/wheel_table_repack.py: the table and every other member byte for byte, checked by digest;
nothing compiled), the GPU plugin wheel as built, SHA256SUMS, COLUMN, tools/public_reference_capture.py and
tools/ops/public_reference_capture_job.sh, and one repack receipt per patched wheel (*.repack.json, beside it).
  nvidia  linux/final/mojolearn_core-*.whl (patched) + mojolearn_nvidia-*.whl
  amd     linux/final/mojolearn_core-*.whl (patched) + mojolearn_amd-*.whl
  apple   macos/mojolearn-*-macosx_*.whl (patched)
A listed member whose bytes the wheel already carries is not replaced; a wheel with nothing to replace is refused
(the inputs would be the frozen ones: no new capture is needed). Local files only; nothing is installed or run.
The identity-admit step makes the SAME replacement itself (release_identity_wheels.place_verify_fixtures and
extended_members), so these wheels are what the publish ships, byte for byte in every member.
"""
import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import wheel_table_repack as W   # noqa: E402

PLUGIN = dict(nvidia="mojolearn_nvidia", amd="mojolearn_amd")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def one(directory, pattern):
    found = sorted(Path(directory).glob(pattern))
    if len(found) != 1:
        raise W.RepackError("expected one %s under %s, found %d" % (pattern, directory, len(found)))
    return found[0]


def patched_members(wheel):
    """{member: source path} of the listed verify fixtures whose checkout bytes differ from WHEEL's."""
    import zipfile
    out = {}
    with zipfile.ZipFile(wheel) as z:
        names = set(z.namelist())
        for member in W.VERIFY_FIXTURE_MODULES:
            src = ROOT / "bindings" / member
            if member in names and z.read(member) != src.read_bytes():
                out[member] = str(src)
    return out


def column(release, out, col):
    release, dest = Path(release), Path(out) / col
    if col == "apple":
        wheels = [one(release / "macos", "mojolearn-*-macosx_*.whl")]
    else:
        wheels = [one(release / "linux" / "final", "mojolearn_core-*.whl"),
                  one(release / "linux" / "final", PLUGIN[col] + "-*.whl")]
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    receipts = []
    for wheel in wheels:
        members = patched_members(wheel)
        if wheel.name.startswith(("mojolearn_core-", "mojolearn-")):
            if not members:
                raise W.RepackError("%s already carries every listed verify fixture's checkout bytes" % wheel.name)
            doc = W.repack(wheel, None, dest, members)
            receipt = dest / (wheel.name + ".repack.json")
            receipt.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
            receipts.append(receipt)
        else:
            if members:
                raise W.RepackError("the plugin %s carries a verify fixture" % wheel.name)
            shutil.copy2(wheel, dest / wheel.name)
    (dest / "SHA256SUMS").write_text("".join("%s  %s\n" % (sha256(dest / w.name), w.name) for w in wheels))
    (dest / "COLUMN").write_text(col + "\n")
    shutil.copy2(ROOT / "tools" / "public_reference_capture.py", dest / "public_reference_capture.py")
    shutil.copy2(ROOT / "tools" / "ops" / "public_reference_capture_job.sh", dest / "public_reference_capture_job.sh")
    return dest, receipts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--release", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--columns", default="nvidia,amd,apple")
    a = ap.parse_args(argv)
    out = Path(a.out or Path(a.release) / "identity-wheels" / "public-in-v2")
    try:
        for col in [c for c in a.columns.split(",") if c]:
            if col not in ("nvidia", "amd", "apple"):
                raise W.RepackError("column %r: nvidia, amd or apple" % col)
            dest, receipts = column(a.release, out, col)
            for r in receipts:
                doc = json.loads(r.read_text())
                print("VERIFY-FIXTURE-WHEEL %s %s %s -> %s (%s; %d native unchanged)" % (
                    col, doc["output"]["file"], doc["input"]["sha256"][:12], doc["output"]["sha256"][:12],
                    ", ".join(sorted(doc["references"])), len(doc["native_members"])))
            print("VERIFY-FIXTURE-INPUT %s %s" % (col, dest))
    except (W.RepackError, OSError, ValueError) as exc:
        print("verify_fixture_wheels: REFUSED %s" % exc, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

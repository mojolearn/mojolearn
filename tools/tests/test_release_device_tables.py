# SPDX-License-Identifier: Apache-2.0
"""THE RELEASE OWNS THE GPU DEVICE TABLES (lane w507, 2026-12-19): each GPU gate's own box job runs the device column's
checks (tools/ops/capi_gpu_gate_job.sh CAPI_DEVICE_CHECKS) beside the candidate's own libraries, in its own tree, and
the gate step writes the table; the Metal column runs beside smoke-macos. Nothing runs here: the job's words and the
tool's environment words are read."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "tools" / "ops"), str(ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import release_capi as RC  # noqa: E402

GATE = (ROOT / "tools/ops/capi_gpu_gate_job.sh").read_text()


def test_the_gate_job_runs_the_device_checks_beside_the_candidates_libraries_in_its_own_tree():
    part = GATE[GATE.index("THE DEVICE COLUMN'S CHECKS ON THIS GPU"):GATE.index("# the wheels themselves stay on the box")]
    # the three first-run failures of 2026-12-19 cannot happen: the library is the candidate's, named with its
    # directory; the tree is the job's own; the files the release checks read are staged by the submit (dataset_store)
    for words in ('MOJOLEARN_LIB_DIR="$RES.work/device-lib"', 'NC_TS_LIB_COMMIT="$CAPI_DEVICE_CHECKS"',
                  "NC_LINK_BUILD_LIB=0", 'NC_TREE="$TREE"', 'NC_EXPECT_COMMIT="$CAPI_DEVICE_CHECKS"',
                  'MOJOLEARN_RESULTS_DIR="$RES/device-checks"', "native_checks_gpu_job.sh"):
        assert words in part, words
    # (lane w506; Andrew, 2026-12-19 "ship on verify") the gate's device part is the release checks and only they
    assert "env NC_FILTER='release_*'" in part
    VT = RC.VT
    assert VT.release_filter("release_*") and VT.release_filter("release_%,release_hf%")
    assert not VT.release_filter("*") and not VT.release_filter("spectral_%,release_%") and not VT.release_filter("")
    assert VT.DEVICE_GATE_KINDS == ("sm_", "gfx")          # Apple's column is gated by the core verify
    assert "verdict devices: green" in GATE and "device-checks/verdict-table/*" in GATE
    assert "devices" in RC.GATE_PARTS and RC.DEVICE_DIR in RC.PART_DIRS


def test_the_gate_asks_for_the_device_checks_when_the_table_is_owed(tmp_path, monkeypatch):
    monkeypatch.setattr(RC, "EVIDENCE", tmp_path / "evidence")
    r = RC.Release(argparse.Namespace(version="0.9.2", modes="", macos_libs="", publish=None, only="", redo="",
                                      retry="", plan=False, status=True, refreeze=False, record_all=False,
                                      crates=False, fast_pass=False))
    r.state["commit"] = "d" * 40
    words = r.gate_env("nvidia", dict(columns=[], smoke=False, linked=False, fast=False, devices=True))
    assert "CAPI_DEVICE_CHECKS=" + "d" * 40 in words
    words = r.gate_env("amd", dict(columns=[], smoke=False, linked=False, fast=False, devices=False))
    assert not any(w.startswith("CAPI_DEVICE_CHECKS=") for w in words)
    assert any(w.startswith("CAPI_DEVICE_CHECKS=") for w in r.gate_env("amd"))   # a gate of every part


def test_the_metal_column_runs_beside_smoke_macos():
    text = RC.source()
    body = text[text.index("    def metal_devices(self, out):"):text.index("    def metal_column(self, out, lib, key):")]
    for words in ('NC_LIB_TARGET="metal"', "NC_TREE=str(self.repo)", "MOJOLEARN_LIB_DIR=str(lib)",
                  "NC_LINK_BUILD_LIB=\"0\"", "release-keys", "tools/mac_slot.py", "self.write_devices(None"):
        assert words in body, words
    assert "self.metal_devices(out)" in text


def test_a_red_gate_job_still_writes_a_green_device_table():
    """(lane w506) The device table is judged by its own verdict line, as the linked rows and the fast rows are: a job
    that is red for another part writes it, so the gate after the fix does not run the device checks again."""
    import inspect
    read = inspect.getsource(RC.Release.read_gate)
    early = read.index('if asked.get("devices") and self.gate_parts(dest).get("devices") == "green":')
    assert early < read.index('if not result or result.group(1) != "green":')
    assert 'if asked.get("devices") and not devices_written:' in read[early:]

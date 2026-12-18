# SPDX-License-Identifier: Apache-2.0
"""lane w492 (2026-12-18): THE GPU-ONLY RECORD (tools/ops/gen_verify_table.py `record_gpu_only`, the
`--record-gpu-only` run; its module note GPU-ONLY LANES). The references of the `gpu_only` lanes are recorded only from
the `identical` GPU columns of at least two vendors that agree on every such lane's digest, and only when nothing else
in those columns fails. Each case writes the core verify's evidence documents (format mojolearn.core-verify-evidence.v1,
the reader `report_column`) into a temporary directory and calls the function; pure, no build, no core.

    python3 -m pytest -q tools/tests/test_gen_verify_table_gpu_only.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OPS = ROOT / "tools" / "ops"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, OPS / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


table = _load("gen_verify_table")

SCHEMA = 4242
D1 = "a" * 64
D2 = "b" * 64
D3 = "c" * 64
GPU_ONLY = {"estimator:GpuOnlyA", "function:gpu_only_b"}


def _cell(lane, outcome, digest=None, kind=0, answer=""):
    return {"lane": lane, "kind": kind, "outcome": outcome, "digest": digest, "expected": None, "answer": answer}


def _cells(a=D1, b=D2, a_outcome="owed", a_answer="", other_outcome="matched", other_answer=""):
    """A GPU column: the two gpu_only lanes (no reference yet: OWED), a lane that matches its reference and a lane the
    column does not run."""
    return [_cell("GpuOnlyA", a_outcome, a, answer=a_answer),
            _cell("gpu_only_b", "owed", b, kind=1),
            _cell("Shared", other_outcome, D3, answer=other_answer),
            _cell("CpuOnly", "not_on_column")]


def _report(tmp_path, name, vendor, cells, device="2", mode="1", schema=SCHEMA):
    doc = {"format": table.EVIDENCE_FORMAT,
           "provenance": {"device_code": device, "vendor": vendor, "mode_code": mode, "schema_hash": schema},
           "selection": {}, "cells": cells}
    path = tmp_path / ("%s.json" % name)
    path.write_text(json.dumps(doc))
    return path


def test_agreeing_columns_of_two_vendors_are_recorded(tmp_path):
    reports = [_report(tmp_path, "cuda", "nvidia", _cells()), _report(tmp_path, "ptx", "nvidia", _cells()),
               _report(tmp_path, "hip", "amd", _cells())]
    refs = {"estimator:Shared": D3}
    updated, recorded, vendors = table.record_gpu_only(reports, refs, SCHEMA, GPU_ONLY)
    assert recorded == GPU_ONLY
    assert updated["estimator:GpuOnlyA"] == D1 and updated["function:gpu_only_b"] == D2
    assert updated["estimator:Shared"] == D3          # no other lane is touched
    assert "estimator:CpuOnly" not in updated
    assert vendors == ["amd", "nvidia"]
    assert refs == {"estimator:Shared": D3}           # the given mapping is not changed in place


def test_one_vendor_only_is_refused(tmp_path):
    # two NVIDIA columns (cuda and ptx) agree, but they are one vendor
    reports = [_report(tmp_path, "cuda", "nvidia", _cells()), _report(tmp_path, "ptx", "nvidia", _cells())]
    with pytest.raises(table.TableError, match="at least two vendors"):
        table.record_gpu_only(reports, {}, SCHEMA, GPU_ONLY)


def test_a_digest_that_differs_is_refused(tmp_path):
    reports = [_report(tmp_path, "cuda", "nvidia", _cells()), _report(tmp_path, "hip", "amd", _cells(a=D3))]
    with pytest.raises(table.TableError, match="GpuOnlyA has 2 digests"):
        table.record_gpu_only(reports, {}, SCHEMA, GPU_ONLY)


@pytest.mark.parametrize("outcome", ["differs", "unstable", "refused", "owed"])
def test_another_lane_not_matched_is_refused(tmp_path, outcome):
    reports = [_report(tmp_path, "cuda", "nvidia", _cells()),
               _report(tmp_path, "hip", "amd", _cells(other_outcome=outcome))]
    with pytest.raises(table.TableError, match="lane Shared is %s" % outcome.upper()):
        table.record_gpu_only(reports, {}, SCHEMA, GPU_ONLY)


def test_a_wrong_gpu_only_lane_is_refused(tmp_path):
    # the digests agree, but one column's answer is WRONG against its case's expectation
    reports = [_report(tmp_path, "cuda", "nvidia", _cells()),
               _report(tmp_path, "hip", "amd", _cells(a_outcome="matched", a_answer="wrong"))]
    with pytest.raises(table.TableError, match="gpu_only lane GpuOnlyA is MATCHED \\(answer wrong\\)"):
        table.record_gpu_only(reports, {}, SCHEMA, GPU_ONLY)


def test_a_wrong_answer_on_another_lane_is_refused(tmp_path):
    # a lane that is not gpu_only matches its reference digest but answers WRONG: the column records nothing
    reports = [_report(tmp_path, "cuda", "nvidia", _cells(other_answer="wrong")),
               _report(tmp_path, "hip", "amd", _cells())]
    with pytest.raises(table.TableError, match="lane Shared answers WRONG"):
        table.record_gpu_only(reports, {}, SCHEMA, GPU_ONLY)


def test_a_failing_gpu_only_lane_is_refused(tmp_path):
    reports = [_report(tmp_path, "cuda", "nvidia", _cells()),
               _report(tmp_path, "hip", "amd", _cells(a_outcome="refused"))]
    with pytest.raises(table.TableError, match="gpu_only lane GpuOnlyA is REFUSED"):
        table.record_gpu_only(reports, {}, SCHEMA, GPU_ONLY)


def test_a_gpu_only_lane_one_column_did_not_run_is_refused(tmp_path):
    short = [c for c in _cells() if c["lane"] != "gpu_only_b"]
    reports = [_report(tmp_path, "cuda", "nvidia", _cells()), _report(tmp_path, "hip", "amd", short)]
    with pytest.raises(table.TableError, match="gpu_only lane function:gpu_only_b is not in"):
        table.record_gpu_only(reports, {}, SCHEMA, GPU_ONLY)


def test_the_cpu_column_a_fast_library_and_another_schema_are_refused(tmp_path):
    good = _report(tmp_path, "hip", "amd", _cells())
    with pytest.raises(table.TableError, match="is the CPU column"):
        table.record_gpu_only([_report(tmp_path, "cpu", "cpu", _cells(), device="1"), good], {}, SCHEMA, GPU_ONLY)
    with pytest.raises(table.TableError, match="of mode 2"):
        table.record_gpu_only([_report(tmp_path, "fast", "nvidia", _cells(), mode="2"), good], {}, SCHEMA, GPU_ONLY)
    with pytest.raises(table.TableError, match="is of schema 1"):
        table.record_gpu_only([_report(tmp_path, "old", "nvidia", _cells(), schema=1), good], {}, SCHEMA, GPU_ONLY)


def test_an_existing_other_reference_is_refused(tmp_path):
    reports = [_report(tmp_path, "cuda", "nvidia", _cells()), _report(tmp_path, "hip", "amd", _cells())]
    with pytest.raises(table.TableError, match="already has the reference"):
        table.record_gpu_only(reports, {"estimator:GpuOnlyA": D3}, SCHEMA, GPU_ONLY)


def test_a_tampered_run_is_refused(tmp_path):
    path = _report(tmp_path, "cuda", "nvidia", _cells())
    doc = json.loads(path.read_text())
    doc["selection"] = {"tamper": True}
    path.write_text(json.dumps(doc))
    with pytest.raises(table.TableError, match="TAMPERED"):
        table.record_gpu_only([path, _report(tmp_path, "hip", "amd", _cells())], {}, SCHEMA, GPU_ONLY)

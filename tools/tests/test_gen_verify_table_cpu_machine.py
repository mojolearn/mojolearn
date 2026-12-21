# SPDX-License-Identifier: Apache-2.0
"""audit w525a (AGENTS.md "Two CPU architectures at the release": "The Arm run records no references of its own"):
tools/ops/gen_verify_table.py `record` takes references only from a CPU column's document that ran on the reference
column's machine (tools/ops/release_targets.py CPU_COLUMNS[REFERENCE_COLUMN]: Linux x86_64). The column tool's merged
document says where it ran (tools/ops/core_verify_merge.py "machine"); a document of the Arm column is refused in words.
Pure: evidence documents written into a temporary directory, no build, no core.

    python3 -m pytest -q tools/tests/test_gen_verify_table_cpu_machine.py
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


def _report(tmp_path, machine):
    doc = {"format": table.EVIDENCE_FORMAT,
           "provenance": {"device_code": "1", "vendor": "cpu", "mode_code": "1", "schema_hash": SCHEMA},
           "selection": {}, "cells": [{"lane": "Lane", "kind": 0, "outcome": "owed", "digest": "a" * 64,
                                       "expected": None, "answer": ""}]}
    if machine is not None:
        doc["machine"] = {"system": machine[0], "arch": machine[1]}
    path = tmp_path / "cpu.json"
    path.write_text(json.dumps(doc))
    return path


def test_an_arm_cpu_document_is_never_recorded(tmp_path):
    path = _report(tmp_path, ("Darwin", "arm64"))
    with pytest.raises(table.TableError) as e:
        table.record(path, {}, SCHEMA, False)
    words = str(e.value)
    assert "Darwin arm64" in words and "x86-64 Linux" in words and "--record-gpu-only" in words
    # not even with --new-version
    with pytest.raises(table.TableError):
        table.record(path, {}, SCHEMA, True, explained={"Lane"})


def test_the_reference_machine_and_a_document_without_one_pass_this_rule(tmp_path):
    assert table.report_machine_refusal(_report(tmp_path, ("Linux", "x86_64"))) == ""
    assert table.report_machine_refusal(_report(tmp_path, None)) == ""
    assert "Linux aarch64" in table.report_machine_refusal(_report(tmp_path, ("Linux", "aarch64")))

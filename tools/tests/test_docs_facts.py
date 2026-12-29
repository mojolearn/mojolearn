# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The counts the README, SUPPORT_MATRIX.md and the docs site state (tools/docs_facts.py): what is public is counted, what
only a class's method calls is not, and a stale number in a marked span fails the check.

    python3 -m pytest -q tools/tests/test_docs_facts.py"""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import docs_facts  # noqa: E402

BOTH = ["cpu", "gpu"]


def function(name, devices, **more):
    return dict({"name": name, "module": "m", "path": "m." + name, "devices": devices}, **more)


@pytest.fixture()
def manifest(monkeypatch):
    """One estimator, two public functions and the body of Curve's method slope, which runs on the CPU only."""
    curve = {"module": "m", "name": "Curve", "makes": "Curve", "fit": None,
             "methods": [{"name": "slope", "function": "m.curve_slope"}]}
    made = {"estimators": [{"name": "Ridge", "family": "LINEAR", "devices": BOTH}],
            "functions": [function("plain", BOTH), function("host", ["cpu"]),
                          function("curve_slope", ["cpu"], objects=[curve])]}
    read = docs_facts._read
    monkeypatch.setattr(docs_facts, "_read", lambda rel: json.dumps(made) if rel == docs_facts.MANIFEST else read(rel))
    return made


def test_a_method_s_body_is_no_function_of_the_counts(manifest):
    assert docs_facts.library_counts() == ("1", "2")
    facts = docs_facts._device_facts()
    assert facts["cpu_surface_counts"] == ("2 of the 3 estimators and functions run on both the CPU and the GPU, "
                                           "0 on the GPU only and 1 on the CPU only")
    assert facts["cpu_surface_table"].split("\n")[2:] == ["| `host` | function | m | CPU only |",
                                                          "| `Curve.slope` | method | m | CPU only |"]
    manifest["functions"][2]["objects"] = []  # (with no class it is a function like any)
    assert docs_facts.library_counts() == ("1", "3")


def test_the_readme_s_count_is_the_manifest_s():
    spans = {m.group("name"): m.group("value") for m in docs_facts.MARKER.finditer(docs_facts._read("README.md"))}
    assert spans["library_counts"] == "%s estimators and %s functions" % docs_facts.library_counts()


def test_a_stale_count_fails_the_check(manifest, capsys):
    assert docs_facts.check() == 1
    assert "README.md: library_counts marked" in capsys.readouterr().err

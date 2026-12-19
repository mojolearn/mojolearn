# SPDX-License-Identifier: Apache-2.0
"""Language introductions and the public Python wheel description."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools" / "ops"))
from adapter_templates import descriptions as desc
from adapter_templates import citation_template
import capi_wheel


@pytest.mark.parametrize("path,language", desc.GUIDES.items())
def test_guide(path, language):
    text = (desc.REPO / path).read_text()
    assert desc.fields(path, text) == text
    assert desc.introduction(language) in text
    assert text.count(citation_template.MD_BEGIN) == 1
    paragraph = desc.paragraph(language)
    assert paragraph.startswith("By default, Mojolearn produces bitwise-identical training and inference results")
    assert "natively supports" not in paragraph
    assert "M4 MacBook" in paragraph and "over 3× as fast per tree as CatBoost" in paragraph
    assert "fast mode" in paragraph
    assert ("No Python installation is required." in paragraph) == (language != "Python")
    assert ("scikit-learn-style API" in paragraph) == (language == "Python")
    assert ("typed Rust interfaces" in paragraph) == (language == "Rust")
    assert ("raw bindings" in paragraph) == (language == "Rust (sys)")


def test_cran_description():
    text = (desc.REPO / "r/mojolearn/DESCRIPTION").read_text()
    assert desc.fields("r/mojolearn/DESCRIPTION", text) == text
    body = " ".join(text.split("Description: ", 1)[1].split("    Install the library separately", 1)[0].split())
    assert body.startswith("By default, 'Mojolearn'")
    assert "'tidymodels' through a 'parsnip' engine" in body
    assert "No 'Python' installation is required." in body
    assert "'CatBoost'" in body
    assert body.replace("'", "") == desc.paragraph("R")


@pytest.mark.parametrize("language", sorted(set(desc.GUIDES.values())))
def test_deployment_examples(language):
    targets = {"Python": "Rust, Go or C++", "Rust (sys)": "Rust", "Rust": "Rust", "Go": "Go", "C++": "C++", "C": "C"}
    text = desc.paragraph(language)
    if language in targets:
        example = f"Develop and test a model in Python on a laptop and deploy it in {targets[language]} on an NVIDIA or AMD GPU."
        assert desc.FAST + " " + example in text
        assert text.endswith("helps reduce training-serving skew.")
    else:
        assert text.endswith(desc.FAST)
        assert "deploy it in" not in text


def test_edit_reaches_every_output(monkeypatch):
    before = desc.render()
    monkeypatch.setattr(desc, "TITLE", "Another Title")
    monkeypatch.setattr(desc, "BODY", "Changed introduction.")
    for path, after in desc.render().items():
        assert after != before[path], path
        assert desc.fields(path, after) == after
        if path in desc.GUIDES:
            assert "Changed introduction." in after


def test_missing_marker_is_refused():
    with pytest.raises(ValueError):
        desc.fields("python_capi/README.md", "# Python")


def test_python_wheel_uses_python_opening():
    meta = capi_wheel.pyproject()
    text = capi_wheel.metadata("mojolearn", "1.0.0", "full", meta, [], {}).decode()
    assert "Summary: " + desc.TITLE in text
    assert desc.introduction("Python") in text
    assert desc.paragraph("Python") in " ".join(text.split())
    assert "No Python installation is required" not in text
    assert "## Quick start" in text and citation_template.MD_BEGIN in text

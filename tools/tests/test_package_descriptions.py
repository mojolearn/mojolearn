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
    assert paragraph.startswith(desc.BODY)
    assert desc.ALGORITHMS in paragraph
    assert desc.BENCHMARK in paragraph and desc.FAST in paragraph
    assert (desc.NO_PYTHON in paragraph) == (language != "Python")
    assert (desc.PYTHON_INTERFACE in paragraph) == (language == "Python")
    if language != "Python":
        assert desc.INTERFACES[language] in paragraph
    assert desc.INTERFACES["Rust"] != desc.INTERFACES["Rust (sys)"]


def test_the_macos_minimum_in_every_guide_is_the_builds(monkeypatch):
    """The number is stated once (tools/ops/macos_floor.py METAL_MINIMUM_MACOS): every guide's sentence on Apple GPUs is
    the generated one, no guide states a macOS version beside it, and another number reaches every guide and the
    toolbox's description."""
    needs = "macOS " + desc.macos_floor.minimum_words() + " or later"
    guides = [*desc.MAC, "README.md"]
    for path in guides:
        text = (desc.REPO / path).read_text()
        assert desc.fields(path, text) == text and desc.mac_minimum(path) in text, path
        for by_hand in text.replace(desc.mac_minimum(path), "").split("macOS ")[1:]:
            assert not by_hand[:2].isdigit(), (path, by_hand[:60])
    toolbox = "matlab/package_toolbox.m"
    assert needs in (desc.REPO / toolbox).read_text()
    monkeypatch.setattr(desc.macos_floor, "METAL_MINIMUM_MACOS", "27.0")
    after = desc.render()
    for path in (*guides, toolbox):
        assert "macOS 27 or later" in " ".join(after[path].split()) and needs not in " ".join(after[path].split()), path


def test_cran_description():
    text = (desc.REPO / "r/mojolearn/DESCRIPTION").read_text()
    assert desc.fields("r/mojolearn/DESCRIPTION", text) == text
    body = " ".join(text.split("Description: ", 1)[1].split("    Install the library separately", 1)[0].split())
    assert not body.lstrip("'").lower().startswith(("mojolearn", "this package"))
    for name in ("Mojolearn", "tidymodels", "parsnip", "Python", "CatBoost"):
        assert f"'{name}'" in body
    assert body.replace("'", "") == desc.paragraph("R")


@pytest.mark.parametrize("language", sorted(set(desc.GUIDES.values())))
def test_deployment_examples(language):
    target = {"Python": "Rust, Go or C++", "Rust (sys)": "Rust"}.get(language, language)
    parts = list(desc.paragraphs(language))
    if language in {"Python", "Rust", "Rust (sys)", "Go", "C++", "C"}:
        assert parts[-2:] == [desc.FAST, desc.DEPLOY.format(target=target)]
    else:
        assert parts[-1] == desc.FAST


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
    assert desc.NO_PYTHON not in text
    assert "## Quick start" in text and citation_template.MD_BEGIN in text

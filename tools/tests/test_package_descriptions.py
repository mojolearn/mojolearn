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
    assert paragraph.startswith(f"Mojolearn natively supports {language}.")
    assert ("No Python installation is required." in paragraph) == (language != "Python")
    assert ("The Rust crate" in paragraph) == (language == "Rust")


def test_edit_reaches_every_output(monkeypatch):
    before = desc.render()
    monkeypatch.setattr(desc, "TITLE", "Another Title")
    monkeypatch.setattr(desc, "BODY", "Changed {language} introduction.")
    for path, after in desc.render().items():
        assert after != before[path], path
        assert desc.fields(path, after) == after
        if path in desc.GUIDES:
            assert f"Changed {desc.GUIDES[path]} introduction." in after


def test_missing_marker_is_refused():
    with pytest.raises(ValueError):
        desc.fields("python_capi/README.md", "# Python")


def test_python_wheel_uses_python_opening():
    meta = capi_wheel.pyproject()
    text = capi_wheel.metadata("mojolearn", "1.0.0", "full", meta, [], {}).decode()
    assert "Summary: " + desc.TITLE in text
    assert desc.introduction("Python") in text
    # the Python paragraph has no language ending: the body, then the closing sentences on fast (desc.FAST), verbatim
    assert desc.paragraph("Python").endswith("scikit-learn-style API. " + desc.FAST + " " + desc.PYTHON_CLOSING)
    assert desc.PYTHON_CLOSING in text.replace("\n", " ")
    assert desc.FAST in text.replace("\n", " ")
    # the deploy sentence closes the paragraph of the languages a service is deployed in, and only those
    assert set(desc.DEPLOY_LANGUAGES) == {"Go", "Rust", "C++", "C"} <= set(desc.ENDINGS)
    for language in desc.ENDINGS:
        if language in desc.DEPLOY_LANGUAGES:
            assert desc.paragraph(language).endswith(desc.FAST + " " + desc.DEPLOY.format(language=language))
        else:
            assert "deploy with" not in desc.paragraph(language)
            closing = desc.FAST + (" " + desc.PYTHON_CLOSING if language == "Python" else "")
            assert desc.paragraph(language).endswith(closing)
        if language != "Python":   # the Python closing is the Python paragraph's alone
            assert desc.PYTHON_CLOSING not in desc.paragraph(language)
    assert "No Python installation is required" not in text
    assert "## Quick start" in text and citation_template.MD_BEGIN in text

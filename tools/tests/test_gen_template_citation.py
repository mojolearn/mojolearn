# SPDX-License-Identifier: Apache-2.0
"""Self-tests of the citation template (tools/ops/adapter_templates/citation_template.py): one source
(src/capi/citation.json) gives every copy, a marked block keeps the text around it, a file without markers is refused,
and the tree is in step with the source. No R, no Julia, no build.

    python3 -m pytest -q tools/tests/test_gen_template_citation.py

The cases are independent: pytest-xdist splits them (`-n auto`) when it is installed.
"""
import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "ops"))

from adapter_templates import citation_template as ct  # noqa: E402

FILES = ["CITATION.cff", "src/capi/citation.json"] + list(ct.MARKED_MD)


def copy_tree(tmp_path):
    for rel in FILES:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, dst)
    return tmp_path


def test_tree_in_step_with_source():
    for rel, text in ct.render().items():
        assert (ROOT / rel).read_text() == text, rel


def test_one_edit_changes_every_copy(tmp_path):
    repo = copy_tree(tmp_path)
    src = repo / "src" / "capi" / "citation.json"
    c = json.loads(src.read_text())
    c["title"], c["doi"] = "A New Title", "10.5281/zenodo.1"
    src.write_text(json.dumps(c))
    files = ct.render(repo=repo)
    assert set(files) == {"r/mojolearn/inst/CITATION", "julia/Mojolearn.jl/CITATION.bib", "CITATION.cff",
                          "src/core/citation_words.mojo",
                          *ct.MARKED_MD}
    for rel, text in files.items():
        assert "10.5281/zenodo.1" in text and "A New Title" in text, rel
        assert "23829034" not in text, rel


def test_marked_block_keeps_surrounding_text(tmp_path):
    repo = copy_tree(tmp_path)
    before = (repo / "README.md").read_text()
    after = ct.render(repo=repo)["README.md"]
    head = before.split(ct.MD_BEGIN)[0]
    tail = before.split(ct.MD_END)[1]
    assert after.startswith(head) and after.endswith(tail)


def test_missing_markers_refused(tmp_path):
    repo = copy_tree(tmp_path)
    (repo / "src" / "capi" / "README.md").write_text("# no markers here\n")
    with pytest.raises(ct.CitationError):
        ct.render(repo=repo)


def test_missing_field_refused(tmp_path):
    repo = copy_tree(tmp_path)
    src = repo / "src" / "capi" / "citation.json"
    c = json.loads(src.read_text())
    del c["doi"]
    src.write_text(json.dumps(c))
    with pytest.raises(ct.CitationError):
        ct.render(repo=repo)


def test_bibtex_keeps_capitals():
    assert ct.bibtex_title("Across GPUs and CPUs on NVIDIA") == "Across {GPUs} and {CPUs} on {NVIDIA}"


def test_the_core_words_carry_both_entries_and_the_version_mark():
    """core/citation_words.mojo (what `cite` and mojolearn_core_citation answer): the paper's entry, a software entry
    whose version is the mark the core fills, the concept DOI's address, and one Mojo string constant per word."""
    c = ct.load()
    text = ct.cite_text(c)
    assert "@misc{" in text and "@software{mojolearn_software," in text
    assert text.count(ct.VERSION_MARK) == 2  # the note's mention and the version field
    assert ct.doi_url(c["software_doi"]) in text and c["doi"] in text
    # the software entry is complete as printed: the software concept DOI, nothing for the reader to fill in
    assert "10.5281/zenodo.22068632" in text and "  doi       = {10.5281/zenodo.22068632}," in text
    assert "PUT-THE" not in text and "PUT-THE" not in ct.core_words(c)
    words = ct.core_words(c)
    assert 'comptime CITATION_VERSION_MARK = "%s"' % ct.VERSION_MARK in words
    line = [x for x in words.splitlines() if x.startswith("comptime CITATION_TEXT = ")][0]
    assert line.endswith('"') and "\\n" in line and "\n" not in line.replace("\\n", "")

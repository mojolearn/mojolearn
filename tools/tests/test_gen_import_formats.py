# SPDX-License-Identifier: Apache-2.0
"""Self-tests of the import formats generator (lane FORMATS; tools/ops/gen_import_formats.py). No build, no binding,
no core: the generator on the repository's own files (the deciding case) and on a copy of them in a temporary tree
(a stale file is named, an unknown key is refused, drift between the data and the code that decides support is
refused, an excluded name never reaches the page).

    python3 -m pytest -q tools/tests/test_gen_import_formats.py

The cases are independent (each its own temporary tree): pytest-xdist splits them (`-n auto`) when it is installed.
"""
import importlib.util
import json
import shutil
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("gen_import_formats", ROOT / "tools" / "ops" / "gen_import_formats.py")
gen = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(gen)

OUTPUTS = (gen.MOJO_OUT, gen.API_OUT, gen.DOC_OUT, gen.RD_OUT)
#: every file the generator reads or writes (a copy of them is a tree it runs on)
TREE = ([gen.DATA_DIR + "/" + kind + ".json" for kind in gen.KINDS] + list(OUTPUTS)
        + [gen.LOWERING, gen.PLANNER, gen.PRETOKENIZE, gen.EXCLUDE, gen.CLASSICAL])


def _tree(tmp_path):
    for rel in TREE:
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dst)
    return tmp_path


def _edit(root, kind, change):
    path = root / gen.DATA_DIR / (kind + ".json")
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc, indent=1) + "\n")


def _check(root, capsys):
    rc = gen.main(["--check", "--root", str(root)])
    return rc, capsys.readouterr().out


def test_the_committed_files_are_current(capsys):
    """THE DECIDING CASE: --check on the repository itself is rc 0 (every generated file equals what the JSON gives;
    no rule-zero problem, no drift, no excluded name on the page)."""
    assert gen.main(["--check"]) == 0, capsys.readouterr().out


def test_stale_check_names_each_stale_file(tmp_path, capsys):
    root = _tree(tmp_path)
    rc, out = _check(root, capsys)
    assert rc == 0, out
    _edit(root, "onnx_ops", lambda d: d["ops"][0].update(subset="any input, edited"))
    rc, out = _check(root, capsys)
    assert rc == 1
    for rel in OUTPUTS:
        assert "FORMATS %s differs" % rel in out, out
    # writing brings the tree back to rc 0
    assert gen.main(["--root", str(root)]) == 0
    capsys.readouterr()
    rc, out = _check(root, capsys)
    assert rc == 0, out


@pytest.mark.parametrize("kind, change, words", [
    ("onnx_ops", lambda d: d["ops"][0].update(colour="red"), "unknown key 'colour'"),
    ("onnx_ops", lambda d: d.update(extra=1), "unknown key 'extra'"),
    ("hf_architectures", lambda d: d["families"][0].update(planner="transformer"), "unknown key 'planner'"),
    ("weight_formats", lambda d: d["safetensors"]["dtypes"][0].update(endian="<"), "unknown key 'endian'"),
    ("tokenizers", lambda d: d["patterns"][0].update(flags=1), "unknown key 'flags'"),
    ("own_formats", lambda d: d["byte_lm"].update(version=1), "unknown key 'version'"),
    ("onnx_ops", lambda d: d["ops"][0].update(lowering="other"), "lowering 'other'"),
    ("onnx_ops", lambda d: d["ops"].append(dict(d["ops"][0])), "is given twice"),
    ("onnx_ops", lambda d: d["ops"][0].pop("subset"), "needs its subset"),
    ("hf_architectures", lambda d: d["fixed_today"].update(rope_base=1.0), "is not an interface option"),
    ("weight_formats", lambda d: d["safetensors"]["dtypes"][0].pop("storage"), "lacks the key 'storage'"),
    # audit FORMATS: a value of the wrong JSON shape is a problem, never a TypeError (a list is unhashable)
    ("tokenizers", lambda d: d["patterns"][0].update(name=["gpt2"], code=[0]), "is not a lower-case name"),
    ("hf_architectures", lambda d: d["families"][0].update(model_type=["llama"]), "is not a lower-case name"),
    ("weight_formats", lambda d: d["safetensors"]["dtypes"][0].update(dtype=["F32"]), "is not an upper-case"),
])
def test_rule_zero_refuses(tmp_path, capsys, kind, change, words):
    root = _tree(tmp_path)
    _edit(root, kind, change)
    rc, out = _check(root, capsys)
    assert rc == 1 and "RULE ZERO" in out and words in out, out


def test_drift_an_op_the_gate_accepts_without_a_row(tmp_path, capsys):
    root = _tree(tmp_path)
    _edit(root, "onnx_ops", lambda d: d.update(ops=[r for r in d["ops"] if r["op"] != "Einsum"]))
    rc, out = _check(root, capsys)
    assert rc == 1 and "DRIFT: its gates accept op Einsum" in out, out


def test_drift_a_row_no_gate_names(tmp_path, capsys):
    root = _tree(tmp_path)
    _edit(root, "onnx_ops", lambda d: d["ops"].append({"op": "Det", "subset": "a row no lowering has"}))
    rc, out = _check(root, capsys)
    assert rc == 1 and "DRIFT: row Det says lowering 'table', and no gate names it" in out, out


def test_drift_a_masked_row_the_gate_accepts(tmp_path, capsys):
    root = _tree(tmp_path)
    _edit(root, "onnx_ops", lambda d: [r.update(lowering="masked_idiom") for r in d["ops"] if r["op"] == "Relu"])
    rc, out = _check(root, capsys)
    assert rc == 1 and "DRIFT: row Relu says lowering 'masked_idiom', and a gate accepts it" in out, out


def test_drift_a_model_type_the_planner_branches_on(tmp_path, capsys):
    root = _tree(tmp_path)
    _edit(root, "hf_architectures", lambda d: d.update(families=[r for r in d["families"] if r["model_type"] != "phi3"]))
    rc, out = _check(root, capsys)
    assert rc == 1 and "DRIFT: the planner branches on model_type 'phi3'" in out, out


def test_drift_a_tokenizer_code(tmp_path, capsys):
    root = _tree(tmp_path)
    _edit(root, "tokenizers", lambda d: d["patterns"][0].update(code=7))
    rc, out = _check(root, capsys)
    assert rc == 1 and "DRIFT: its PATTERN_* codes" in out, out


def test_drift_an_onnx_ml_operator_the_importer_accepts_without_a_row(tmp_path, capsys):
    # lane onnx-port: core/onnx_ml_import.mojo `_model_op` and onnx_ml_ops.json name the same operators
    root = _tree(tmp_path)
    _edit(root, "onnx_ml_ops", lambda d: d.update(ops=[r for r in d["ops"] if r["op"] != "LinearRegressor"]))
    rc, out = _check(root, capsys)
    assert rc == 1 and "DRIFT: _model_op accepts LinearRegressor" in out, out


def test_drift_an_onnx_ml_row_the_importer_does_not_accept(tmp_path, capsys):
    root = _tree(tmp_path)
    _edit(root, "onnx_ml_ops", lambda d: d["ops"].append({"op": "SVMRegressor", "estimator": "SVR", "subset": "x"}))
    rc, out = _check(root, capsys)
    assert rc == 1 and "lists SVMRegressor, which _model_op does not accept" in out, out


def test_rule_zero_refuses_an_onnx_ml_row_without_its_estimator(tmp_path, capsys):
    root = _tree(tmp_path)
    _edit(root, "onnx_ml_ops", lambda d: d["ops"][0].pop("estimator"))
    rc, out = _check(root, capsys)
    assert rc == 1 and "lacks the key 'estimator'" in out, out


def test_the_page_names_no_excluded_name(tmp_path, capsys):
    root = _tree(tmp_path)
    with open(root / gen.EXCLUDE, "a") as f:
        f.write("Gemm\ttest: a name the public docs exclude\n")
    rc, out = _check(root, capsys)
    assert rc == 1 and "names 'Gemm'" in out, out


def test_the_manifest_is_the_public_rows():
    manifest = json.loads((ROOT / gen.API_OUT).read_text())
    onnx = json.loads((ROOT / gen.DATA_DIR / "onnx_ops.json").read_text())
    assert [(r["op"], r["subset"]) for r in manifest["onnx_ops"]] == [
        (r["op"], r["subset"]) for r in onnx["ops"] if r.get("listed", True)]
    assert manifest["schema"] == gen.SCHEMA
    assert len((ROOT / gen.API_OUT).read_bytes()) <= gen.MANIFEST_CAPACITY

# SPDX-License-Identifier: Apache-2.0
"""tools/block_tables_check.py: the per-layer tables of autograd/model_blocks.mojo agree for every block layer code
(lane mamba2-nan, 2026-11-23). Source reading only; no build.

The live source must be consistent, and the check must fail on the three lines merge 9e745eb1a8 dropped from the
ssd_scan rows (an empty block_tensor_dims branch, the `.D` name, the D init) and on a missing forward rule."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("block_tables_check", ROOT / "tools/block_tables_check.py")
btc = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(btc)
SOURCE = (ROOT / "src/autograd/model_blocks.mojo").read_text(encoding="utf-8")


def _check(tmp_path, text):
    path = tmp_path / "model_blocks.mojo"
    path.write_text(text, encoding="utf-8")
    return btc.check(path)


def test_live_source_is_consistent():
    problems, table = btc.check()
    assert problems == []
    # every code from BLOCK_FIRST to BLOCK_LAST is read, and the scan layers carry their tensors
    values = btc.constants(SOURCE)
    # (with the codes the lanes' own modules define and the never-assigned BLOCK_UNUSED range: lane nn-integrate)
    delegated = {v for v in btc.delegated_values() if values["BLOCK_FIRST"] <= v <= values["BLOCK_LAST"]}
    assert len(table) + len(delegated) + len(btc.unused_codes(values)) == (
        values["BLOCK_LAST"] - values["BLOCK_FIRST"] + 1)
    # (sizes, names, inits, the appends of the dims branch: a shape's axes, 0 without a branch)
    assert table["LAYER_SSD_SCAN"][:3] == (2, 2, 2) and table["LAYER_SSD_SCAN"][3] > 0
    assert table["LAYER_SELECTIVE_SCAN"][:3] == (2, 2, 2) and table["LAYER_SELECTIVE_SCAN"][3] > 0
    assert table["LAYER_BATCH_NORM"][:3] == (4, 4, 4)
    assert table["LAYER_SILU"] == (0, 0, 0, 0)


def _drop(text, function, needle):
    """`text` with the first line containing `needle` inside `function` removed."""
    lines = text.splitlines(keepends=True)
    start = next(i for i, l in enumerate(lines) if l.startswith(f"def {function}"))
    k = next(i for i in range(start, len(lines)) if needle in lines[i])
    return "".join(lines[:k] + lines[k + 1:])


def test_a_dropped_name_is_caught(tmp_path):
    text = _drop(SOURCE, "block_param_names", 'out.append(".D")')
    problems, _ = _check(tmp_path, text)
    assert any("parameter sizes" in p for p in problems), problems


def test_a_dropped_init_is_caught(tmp_path):
    lines = SOURCE.splitlines(keepends=True)
    start = next(i for i, l in enumerate(lines) if l.startswith("def block_init_bounds"))
    head = next(i for i in range(start, len(lines)) if "code == LAYER_SSD_SCAN" in lines[i])
    k = next(i for i in range(head, len(lines)) if "out.append(Float32(-2))" in lines[i])
    problems, _ = _check(tmp_path, "".join(lines[:k] + lines[k + 1:]))
    assert any("LAYER_SSD_SCAN" in p and "inits" in p for p in problems), problems


def test_an_empty_dims_branch_is_caught(tmp_path):
    lines = SOURCE.splitlines(keepends=True)
    start = next(i for i, l in enumerate(lines) if l.startswith("def block_tensor_dims"))
    head = next(i for i in range(start, len(lines)) if "code == LAYER_SSD_SCAN" in lines[i])
    body = lines[head + 1]
    assert "out.append(" in body
    text = "".join(lines[:head + 1] + [body.split("out.append(")[0] + "pass\n"] + lines[head + 2:])
    problems, _ = _check(tmp_path, text)
    assert "block_tensor_dims: the LAYER_SSD_SCAN branch is empty" in problems


# ------------------------------------------------------------------ the shapes a table is written in
LOOPED = """    var dst = List[Int]()
    if code == LAYER_A:
        for _ in range(5 - 2 * _x(xargs, i, 5)):  # driver-loop: over the five tensors (3 without biases)
            dst.append(b)
    elif code == LAYER_B:
        for _ in range(4 - 2 * _x(xargs, i, 3) - 2 * _x(xargs, i, 4)):  # small-loop(at most 4)
            dst.append(c)
    elif code == LAYER_C:
        for _ in range(3):
            dst.append(c)
        other.append(c)
    return dst^
""".splitlines()
GUARDED = """    var out = List[String]()
    if code == LAYER_A:
        out.append(".weight_ih")
        out.append(".weight_hh")
        if _x(xargs, i, 5) == 0:
            out.append(".bias_ih")
            out.append(".bias_hh")
        out.append(".weight_hr")
    return out^
""".splitlines()


def test_a_loop_less_an_argument_word_is_counted():
    a, b, c = (count for _, count in btc.branches(LOOPED))
    assert (a.appends, a.fewer, a.looped) == (5, {"5": 2}, True)
    assert (b.appends, b.fewer) == (4, {"3": 2, "4": 2})
    # only the returned list counts
    assert (c.appends, c.fewer, c.looped) == (3, {}, True)
    ((_, guarded),) = btc.branches(GUARDED)
    assert (guarded.appends, guarded.fewer, guarded.looped) == (5, {"5": 2}, False)
    assert btc.word_problems("LAYER_A", [a, guarded, a]) == []


def _swap(old, new):
    assert SOURCE.count(old) == 1, old
    return SOURCE.replace(old, new)


def test_a_loop_of_the_wrong_count_is_caught(tmp_path):
    problems, _ = _check(tmp_path, _swap("range(5 - 2 * _x(xargs, i, 5))", "range(4 - 2 * _x(xargs, i, 5))"))
    assert problems == ["LAYER_PROJECTED_LSTM: 5 parameter sizes, 5 names and 4 inits"]


def test_a_loop_that_leaves_out_the_wrong_tensors_is_caught(tmp_path):
    # the largest count agrees; a layer without biases would have one init too many
    problems, _ = _check(tmp_path, _swap("range(4 - 2 * _x(xargs, i, 5))", "range(4 - 1 * _x(xargs, i, 5))"))
    assert problems == ["LAYER_RECURRENT: argument word 5 leaves out 2 parameter sizes, 2 names and 1 inits"]
    # the count does not read a word the names do
    problems, _ = _check(tmp_path, _swap("range(4 - 2 * _x(xargs, i, 3) - 2 * _x(xargs, i, 4))",
                                         "range(4 - 2 * _x(xargs, i, 3))"))
    assert problems == ["LAYER_BATCH_NORM: argument word 4 leaves out 0 parameter sizes, 2 names and 2 inits"]


def test_a_loop_no_rule_reads_is_caught(tmp_path):
    problems, _ = _check(tmp_path, _swap("range(5 - 2 * _x(xargs, i, 5))", "range(tensors)"))
    assert any("LAYER_PROJECTED_LSTM branch appends in a loop over range(tensors)" in p for p in problems), problems


def test_a_missing_forward_is_caught(tmp_path):
    text = SOURCE.replace("    if code == LAYER_SSD_SCAN:  # Mamba-2 (lane neural-blocks-3)\n        var wide",
                          "    if code == -43:\n        var wide", 1)
    assert text != SOURCE
    problems, _ = _check(tmp_path, text)
    assert "block_forward: no rule for LAYER_SSD_SCAN" in problems


def test_the_command_exits_zero():
    assert btc.main(["block_tables_check"]) == 0


# ------------------------------------------------------------------ every file (lane layer-tables, 2026-11-23)
def _files(**changed):
    """A reader of the live tree with some files' text replaced: {relative path: text}."""
    live = btc.reader(ROOT)
    return lambda rel: changed[rel] if rel in changed else live(rel)


def _live(rel):
    return (ROOT / "src" / rel).read_text(encoding="utf-8")


def test_every_file_agrees():
    problems, table = btc.check_files(btc.reader(ROOT))
    assert problems == []
    assert "LAYER_BATCH_NORM" in table


# (test_the_literal_code_list_of_load_state_dict_is_caught checked the old door bindings/sequential_weights_pack.mojo;
# it went with that door, old-python-core r4 C1, 2026-12-08)


def test_a_name_without_a_schema_method_is_caught():
    # lane old-python-tools (2026-12-08): the methods are the core schema's (the old package is not read)
    text = _live(btc.SCHEMA).replace('{"name": "lm_head",', '{"name": "lm_head_gone",', 1)
    assert text != _live(btc.SCHEMA)
    problems, _ = btc.check_files(_files(**{btc.SCHEMA: text}))
    assert any("Sequential: no method lm_head()" in p for p in problems), problems


def test_a_code_without_a_layer_name_is_caught():
    text = _live(btc.PYMODEL).replace('"trapezoid_scan", "lm_head", "batch_norm",', '"trapezoid_scan", "lm_head", "",', 1)
    assert text != _live(btc.PYMODEL)
    problems, _ = btc.check_files(_files(**{btc.PYMODEL: text}))
    assert any("layer_names: no name for LAYER_BATCH_NORM" in p for p in problems), problems


def test_a_new_block_code_must_appear_everywhere():
    text = _live(btc.BLOCKS)
    last = btc.constants(text)["BLOCK_LAST"]
    text = text.replace(f"comptime BLOCK_LAST = {last}", f"comptime LAYER_NEW = {last + 1}\ncomptime BLOCK_LAST = {last + 1}", 1)
    problems, _ = btc.check_files(_files(**{btc.BLOCKS: text}))
    # lane old-python-tools (2026-12-08): the names are the core's table (sequential_layer_name); the old
    # package's verify-fixture check ("no constructor for") went with the old verify
    for needle in ("block_shape: no rule for LAYER_NEW", "sequential_layer_name: no name for LAYER_NEW",
                   "layer_names: no name for LAYER_NEW"):
        assert any(needle in p for p in problems), (needle, problems)


def test_the_tree_mode_reads_a_commit():
    problems, table = btc.check_files(btc.reader(ROOT, "HEAD"))
    assert table and isinstance(problems, list)


def test_a_delegated_module_is_checked():
    # lane nn-integrate: codes whose tables live in their own module (autograd/nn_conv_blocks.mojo) are counted,
    # and a name dropped there is caught as in model_blocks' own tables
    _, table = btc.check_files(btc.reader(ROOT))
    assert table["LAYER_CONV_TRANSPOSE2D"][:3] == (2, 2, 2) and table["LAYER_CONV_TRANSPOSE2D"][3] > 0
    assert table["LAYER_UPSAMPLE"] == (0, 0, 0, 0)
    rel = "autograd/nn_conv_blocks.mojo"
    text = _live(rel).replace('        out.append(".bias")\n', "", 1)
    assert text != _live(rel)
    problems, _ = btc.check_files(_files(**{rel: text}))
    assert any("LAYER_CONV_TRANSPOSE2D" in p and "parameter sizes" in p for p in problems), problems


def test_a_delegated_table_may_name_its_list():
    # nn_quadratic and nn_equilibrium return `sizes`, `names`, `bounds`, `dims`, not `out`: counted, and a tensor
    # dropped from any one table is caught
    _, table = btc.check_files(btc.reader(ROOT))
    assert table["LAYER_QUADRATIC_PROGRAM"][:3] == (5, 5, 5) and table["LAYER_QUADRATIC_PROGRAM"][3] > 0
    assert table["LAYER_EQUILIBRIUM"][:3] == (2, 2, 2) and table["LAYER_EQUILIBRIUM"][3] > 0
    for rel, line, found in (
            ("autograd/nn_quadratic.mojo", '        names.append(".z0")\n',
             "LAYER_QUADRATIC_PROGRAM: 5 parameter sizes, 4 names and 5 inits"),
            ("autograd/nn_equilibrium.mojo", "        bounds.append(Float32(-1))\n",
             "LAYER_EQUILIBRIUM: 2 parameter sizes, 2 names and 1 inits"),
            ("autograd/nn_equilibrium.mojo", "        sizes.append(cur.cols())\n",
             "LAYER_EQUILIBRIUM: 1 parameter sizes, 2 names and 2 inits")):
        assert _live(rel).count(line) == 1, line
        problems, _ = btc.check_files(_files(**{rel: _live(rel).replace(line, "")}))
        assert problems == [f"{rel} {found}"]

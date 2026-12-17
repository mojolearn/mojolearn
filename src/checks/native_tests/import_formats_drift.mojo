# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
"""THE IMPORT FORMATS AGAINST THE CODE THAT DECIDES SUPPORT (lane FORMATS, 2026-12-06).

core/import_formats_table.mojo (generated from core/schema/imports/*.json by tools/ops/gen_import_formats.py) is the
one list of what Mojolearn imports. Where support is a table lookup, the core reads that table
(bindings/causal_checkpoint_run.mojo: the safetensors dtypes). Where support is decided by code, this check holds
the code and the table together so the two cannot drift:

  * ONNX: autograd/import_lower.mojo `_in_table` is the gate in front of the lowering's per-op dispatch (a match over
    ops with per-op checks, not rewritten). Every row whose lowering is IMPORT_ONNX_LOWERING_TABLE passes the gate
    (NonMaxSuppression as its switch IMPORT_NMS_PADDED says); the row whose lowering is
    IMPORT_ONNX_LOWERING_MASKED_IDIOM (NonZero) does not, and an op with no row does not. The other direction,
    every op the gate names has a row, is read from the source by the generator's DRIFT check (in --check): a
    compiled gate cannot list the names it accepts.
  * tokenizer patterns: every row's code is the core's PATTERN_* of that name (tokenizer/impl/pretokenize.mojo),
    every PATTERN_* has a row, and every spelling names its own row.
  * the lookups: `import_*_row(name)` inverts each row's name; an unknown name is -1.

Expectations: the table's own rows and the core's own constants (no number is invented here). The rows are
independent: each runs on its own host core (check_cases).
"""
from autograd.import_lower import _in_table, IMPORT_NMS_PADDED
from core.import_formats_table import (
    IMPORT_ONNX_ROWS, IMPORT_ONNX_LOWERING_TABLE, import_onnx_op, import_onnx_subset, import_onnx_listed,
    import_onnx_lowering, import_onnx_switch, import_onnx_row,
    IMPORT_HF_ROWS, import_hf_model_type, import_hf_row,
    IMPORT_SAFETENSORS_ROWS, import_safetensors_dtype, import_safetensors_row,
    IMPORT_TOKENIZER_ROWS, import_tokenizer_pattern, import_tokenizer_code, import_tokenizer_row,
    import_tokenizer_spellings, import_tokenizer_spelling, import_tokenizer_spelling_row,
)
from tokenizer.impl.pretokenize import PATTERN_SPACE_LED, PATTERN_CASELESS_DIGITS3, PATTERN_CASELESS_DIGIT1
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require


def onnx_row_case(row: Int) raises:
    """One ONNX row against the lowering's gate and the lookups."""
    var op = import_onnx_op(row)
    require(op.byte_length() > 0, "onnx row " + String(row) + " has no op")
    var gated: Bool
    if import_onnx_switch(row) == "IMPORT_NMS_PADDED":
        gated = IMPORT_NMS_PADDED
    else:
        gated = import_onnx_lowering(row) == IMPORT_ONNX_LOWERING_TABLE
    require(_in_table(op) == gated, "DRIFT: autograd/import_lower.mojo _in_table(" + op + ") is "
        + String(_in_table(op)) + ", core/schema/imports/onnx_ops.json says " + String(gated))
    require(import_onnx_row(op) == row, "import_onnx_row(" + op + ") is " + String(import_onnx_row(op)) + ", not "
        + String(row))
    require(import_onnx_listed(row) == (import_onnx_subset(row).byte_length() > 0),
        "onnx row " + op + ": listed and its subset disagree")


def test_onnx_rows_and_the_gate() raises:
    check_cases("import_formats_onnx", IMPORT_ONNX_ROWS, onnx_row_case)
    # an op with no row: no row, and the gate refuses it (tests/test_import_lower.py:257 holds "Det" out of the table)
    require(import_onnx_row("Det") == -1, "Det has a row")
    require(not _in_table("Det"), "DRIFT: _in_table accepts Det, which has no row")


def _core_pattern(name: String) -> Int:
    """The core's PATTERN_* of a pattern name (tokenizer/impl/pretokenize.mojo), -1 for none."""
    if name == "gpt2":
        return PATTERN_SPACE_LED
    if name == "llama3":
        return PATTERN_CASELESS_DIGITS3
    if name == "qwen2":
        return PATTERN_CASELESS_DIGIT1
    return -1


def tokenizer_row_case(row: Int) raises:
    """One tokenizer row against the core's pattern codes and the lookups."""
    var name = import_tokenizer_pattern(row)
    require(_core_pattern(name) == import_tokenizer_code(row), "DRIFT: pattern " + name + " has code "
        + String(import_tokenizer_code(row)) + " in the table and " + String(_core_pattern(name)) + " in the core")
    require(import_tokenizer_row(name) == row, "import_tokenizer_row(" + name + ") is not " + String(row))
    require(import_tokenizer_spellings(row) > 0, "pattern " + name + " has no spelling")
    for k in range(import_tokenizer_spellings(row)):  # small-loop(the row's regex spellings)
        require(import_tokenizer_spelling_row(import_tokenizer_spelling(row, k)) == row,
            "spelling " + String(k) + " of pattern " + name + " does not name its row")


def test_tokenizer_rows_and_the_core_codes() raises:
    check_cases("import_formats_tokenizers", IMPORT_TOKENIZER_ROWS, tokenizer_row_case)
    var codes: List[Int] = [PATTERN_SPACE_LED, PATTERN_CASELESS_DIGITS3, PATTERN_CASELESS_DIGIT1]
    for i in range(len(codes)):  # small-loop(the core's three pattern codes)
        var c = codes[i]
        var found = False
        for row in range(IMPORT_TOKENIZER_ROWS):  # small-loop(the table's pattern rows)
            if import_tokenizer_code(row) == c:
                found = True
        require(found, "DRIFT: the core's pattern code " + String(c) + " has no row in tokenizers.json")
    require(import_tokenizer_row("gpt4") == -1, "an unknown pattern name has a row")


def hf_row_case(row: Int) raises:
    require(import_hf_row(import_hf_model_type(row)) == row, "import_hf_row does not invert row " + String(row))


def safetensors_row_case(row: Int) raises:
    require(import_safetensors_row(import_safetensors_dtype(row)) == row,
        "import_safetensors_row does not invert row " + String(row))


def test_lookups_invert_the_rows() raises:
    check_cases("import_formats_hf", IMPORT_HF_ROWS, hf_row_case)
    check_cases("import_formats_safetensors", IMPORT_SAFETENSORS_ROWS, safetensors_row_case)
    require(import_hf_row("mixtral") == -1, "an unknown model_type has a row")
    require(import_safetensors_row("F64") == -1, "an unknown safetensors dtype has a row")


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

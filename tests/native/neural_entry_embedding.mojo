# SPDX-License-Identifier: Apache-2.0
# native-check: cpu gpu
"""The neural-blocks entry table's two Embedding families, reached natively:
the publications the two Embedding host images make at module init
(`_mojolearn_embedding_host`, `_mojolearn_embedding_infer_host`), repeated as
a second module init repeats them, then one case per operation the Embedding
callers make through each published entry, each checked against the entry's
own refusal text for an inadmissible descriptor (which proves the published
pointer is that image's dispatch and that the words reach it unchanged).

Moved here from checks/native_tests/neural_entry.mojo (its units 7 to 9, the
same cases and the same refusal texts; lane SPLIT 2026-12-05): the two images
publish from their PUBLISH modules, whose entries release the GIL around the
host kernels, so the publication cannot move to a Python-free module without
moving that release to the caller. A check that imports an image root needs
the Python adapter to build, so it lives with the adapter's tests (tests/,
outside the core); checks/ is the core's own test tree and imports no
bindings/ module (tools/python_free_dirs.sh, tools/ops/check_python_only_in_adapter.py
--adapter-imports). The native suite reads this directory too
(tools/ops/native_checks_report.py TESTSUITE_DIRS).

No case is added or changed: the unpublished-table precondition stays in
checks/native_tests/neural_entry.mojo (it reads the transformer training
table, which the core images publish).

The cases are independent units: on the host column they run across the
native host worker pool; on a device column one after another.
"""
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import check_cases, require
from checks.kernel_matrix import COLUMN_CPU, TARGET_COLUMN
from checks.numerics import GLOBAL_NUMERIC_MODE
from transformer.neural_entry_table import (
    NeuralEntryKey, neural_entry_call, neural_ref,
    NEURAL_TABLE_EMBEDDING, NEURAL_TABLE_EMBEDDING_INFER, EMB_OP_FORWARD, EMB_OP_BACKWARD,
    EMB_OP_TENSOR_ALLOC,
)
from bindings._mojolearn_embedding_host import publish_neural_embedding_host
from bindings._mojolearn_embedding_infer_host import publish_neural_embedding_infer_host

comptime NEURAL_ENTRY_EMBEDDING_CASES = 3


def _key() -> NeuralEntryKey:
    return NeuralEntryKey(Int(GLOBAL_NUMERIC_MODE), 0)


def _refuses(problem: Error, text: String) raises:
    require(text in String(problem), "unexpected refusal: " + String(problem))


def _expect_refusal[family: Int](operation: Int, addresses: List[Int], ints: List[Int],
    floats: List[Float64], text: String) raises:
    try:
        _ = neural_entry_call(neural_ref[family](_key()), operation, addresses, ints, floats)
    except problem:
        _refuses(problem, text)
        return
    raise Error("an inadmissible descriptor was accepted: " + text)


def run_case(unit: Int) raises:
    var none = List[Int]()
    var no_floats = List[Float64]()
    if unit == 0:
        # Embedding training host, FORWARD: the forward's arity admission
        _expect_refusal[NEURAL_TABLE_EMBEDDING](EMB_OP_FORWARD, none, [3, 2, 1], no_floats,
            "embedding_forward: addrs must contain 3 addresses")
    elif unit == 1:
        # Embedding training host, BACKWARD: the backward's arity admission;
        # the host image serves no resident tensors
        _expect_refusal[NEURAL_TABLE_EMBEDDING](EMB_OP_BACKWARD, [0, 0, 0], [3, 2], no_floats,
            "embedding_backward: params must contain 5 or 6 values")
        _expect_refusal[NEURAL_TABLE_EMBEDDING](EMB_OP_TENSOR_ALLOC, none, [1, 0], no_floats,
            "embedding host entry: unavailable operation")
    elif unit == 2:
        # Embedding inference host: FORWARD admission; no backward
        _expect_refusal[NEURAL_TABLE_EMBEDDING_INFER](EMB_OP_FORWARD, [0, 0], [3, 2, 1], no_floats,
            "embedding_forward: addrs must contain 3 addresses")
        _expect_refusal[NEURAL_TABLE_EMBEDDING_INFER](EMB_OP_BACKWARD, none, none, no_floats,
            "embedding host entry: unavailable operation")
    else:
        raise Error("unknown neural entry embedding case")


# Process-global order (publication before the cases): one test.
def test_published_cases() raises:
    # The publications the two Embedding host images make at module init; a
    # second init publishes the same pointers.
    publish_neural_embedding_host()
    publish_neural_embedding_infer_host()
    publish_neural_embedding_host()
    publish_neural_embedding_infer_host()
    comptime if TARGET_COLUMN == COLUMN_CPU:
        check_cases("neural_entry_embedding", NEURAL_ENTRY_EMBEDDING_CASES, run_case)
    else:
        var failed = String("")
        for unit in range(NEURAL_ENTRY_EMBEDDING_CASES):  # driver-loop: device cases share one device context
            try:
                run_case(unit)
            except problem:
                failed += "\n      neural_entry_embedding row " + String(unit) + ": " + String(problem)
        if failed.byte_length() > 0:
            raise Error("neural_entry_embedding: device cases failed" + failed)


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

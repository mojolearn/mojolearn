# SPDX-License-Identifier: Apache-2.0
# native-check: cpu
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CPU column's Mamba entry has no Mamba-3 prefill session.

One case per rule of the host Mamba entry (mamba/host/native_block_dispatch.mojo
`mamba_host_block_v1`): the capability bits are zero (no session prefill, no
optional reports) and refuse arguments; every former session operation (reserve,
release, the owned ops 8/9/15/16/17, close, create, info) refuses as unavailable
before reading any word. No numerical body runs.
"""
from core.entry_table import EntryRef, entry_ref_call
from transformer.neural_entry_table import (
    NEURAL_MAMBA_RESERVE,
    NEURAL_MAMBA_RELEASE,
    NEURAL_MAMBA3_SESSION_CLOSE,
    NEURAL_MAMBA3_SESSION_CREATE,
    NEURAL_MAMBA3_SESSION_INFO,
    NEURAL_MAMBA3_SESSION_CAPS,
)
from mamba.host.native_block_dispatch import mamba_host_block_v1
from std.testing import TestSuite
from checks.native_tests.testsuite_cases import require, check_cases_serial


# ---- The host column (was mamba3_prefill_session_cpu_suite.mojo) ----
comptime MAMBA3_SESSION_CASES = 3


def _call(op: Int, a: List[Int], words: List[Int]) raises -> Int:
    return entry_ref_call(EntryRef(mamba_host_block_v1, 0), op, a, words, List[Float64]())


def _expect(op: Int, a: List[Int], words: List[Int], text: String) raises:
    try:
        _ = _call(op, a, words)
    except problem:
        require(text in String(problem), "unexpected refusal: " + String(problem))
        return
    raise Error("Mamba-3 host operation " + String(op) + " did not refuse")


def run_case(unit: Int) raises:
    var none = List[Int]()
    if unit == 0:
        # The host image advertises no capability bit.
        require(_call(NEURAL_MAMBA3_SESSION_CAPS, none, none) == 0,
                "the host image advertised a prefill-session capability")
    elif unit == 1:
        # The capability read takes no arguments.
        _expect(NEURAL_MAMBA3_SESSION_CAPS, none, [1], "capabilities take no arguments")
    elif unit == 2:
        # Every former session operation refuses as unavailable, before any
        # word is read (a plausible handle word and addresses are given).
        var ops: List[Int] = [NEURAL_MAMBA_RESERVE, NEURAL_MAMBA_RELEASE, 8, 9, 15, 16, 17,
                              NEURAL_MAMBA3_SESSION_CLOSE, NEURAL_MAMBA3_SESSION_CREATE, NEURAL_MAMBA3_SESSION_INFO]
        var fake: List[Int] = [1, 1, 1, 1, 1, 1]
        var words: List[Int] = [(1 << 32) | 1, 1, 1, 1, 1]
        for i in range(len(ops)):  # small-loop(ten retired session operation codes)
            if ops[i] == NEURAL_MAMBA3_SESSION_CREATE:
                _expect(ops[i], none, none, "unavailable operation")
            else:
                _expect(ops[i], fake, words, "unavailable operation")
    else:
        raise Error("unknown Mamba-3 host session case")


def _run_cpu() raises:
    # check_cases_serial runs the cases in order: cases share the image's registry, one after another
    def ordered_case(unit: Int) raises:
        run_case(unit)
    check_cases_serial("prefill_session", MAMBA3_SESSION_CASES, ordered_case)


def test_prefill_session() raises:
    _run_cpu()


def main() raises:
    TestSuite.discover_tests[__functions_in_module()]().run()

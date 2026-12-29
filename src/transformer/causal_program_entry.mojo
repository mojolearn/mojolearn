# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The CausalLM decode program behind a native registry handle (lane
causal-lm-sessions-native, 2026-11-11). Shared by the transformer and Mamba
images' session entries; each image names its own registry, so a program is
always created, read and destroyed by one image's code.

The read is `causal_lm_program_read_v1`'s body with plain words in place of
the Python owner and lists: reuse the held program when it serves these
weights (`causal_program_matches`), else open a new one; run one read; write
the result words to the caller's output span. The numerical program is
untouched.
"""
from core.state_registry import StateRegistry
from transformer.causal_lm_entry_table_sessions import (
    causal_session_handle_word, causal_session_handle_of,
    CAUSAL_SESSION_PROGRAM_READ, CAUSAL_SESSION_PROGRAM_RELEASE, CAUSAL_SESSION_SEARCH_SCORES, CAUSAL_SESSION_SEARCH_STEP,
    CAUSAL_SESSION_WARP,
)
from core.f32_pointer import FP
from autograd.generation_beam_ops import LM_BEAM_INTS, lm_beam_scores_run, lm_beam_step_run
from autograd.generation_ops import lm_ruled_warp_run, lm_warp_run
from transformer.causal_lm_program import (
    CausalLMProgram, causal_program_open, causal_program_matches, causal_program_read,
)
from transformer.generation_rules import CUT_FLOATS


def _cut_words(f: List[Float64]) -> List[Float32]:
    """The CUT_* words of a descriptor's floats."""
    var fs = List[Float32](capacity=len(f))
    for i in range(len(f)):  # small-loop(a ruled pick's floats)
        fs.append(Float32(f[i]))
    return fs^


def causal_program_operation[name: StaticString](op: Int, a: List[Int], words: List[Int], f: List[Float64]) raises -> Int:
    """PROGRAM_READ: words [held handle or 0, output address, output
    capacity, p...]. Writes [count, result words...] to the output and
    returns the handle that served the read (the held one when reused, else a
    new one the caller now owns; the caller releases the held one when it is
    replaced). PROGRAM_RELEASE: words [handle]. WARP and the SEARCH operations: no
    handle (transformer/causal_lm_entry_table_sessions.mojo)."""
    comptime PROGRAMS = StateRegistry[CausalLMProgram, name]
    if op == CAUSAL_SESSION_PROGRAM_RELEASE:
        if len(words) != 1 or len(a) != 0 or len(f) != 0:
            raise Error("causal lm program: invalid release descriptor")
        PROGRAMS.release(causal_session_handle_of(words[0]))
        return 0
    if op == CAUSAL_SESSION_WARP:
        var ruled = len(a) == 3 and len(words) == 6 and len(f) == CUT_FLOATS and a[2] != 0 and words[4] > 0
        if (not ruled and (len(a) != 2 or len(words) != 3 or len(f) != 2)) or a[0] == 0 or a[1] == 0 or words[0] < 1 or words[1] < 1:
            raise Error("causal lm program: invalid scores descriptor")
        if ruled:
            lm_ruled_warp_run(FP(unsafe_from_address=a[0]), words[0], words[1], words[5] != 0, words[2], _cut_words(f),
                              FP(unsafe_from_address=a[2]), words[3], words[4], FP(unsafe_from_address=a[1]))
            return 0
        lm_warp_run(FP(unsafe_from_address=a[0]), words[0], words[1], Float32(f[0]), words[2], Float32(f[1]),
                    FP(unsafe_from_address=a[1]))
        return 0
    if op == CAUSAL_SESSION_SEARCH_SCORES:
        if (len(a) != 3 or len(words) != 6 or len(f) != CUT_FLOATS or a[0] == 0 or a[1] == 0 or a[2] == 0 or words[0] < 1
                or words[1] < 1):
            raise Error("causal lm program: invalid search scores descriptor")
        lm_beam_scores_run(FP(unsafe_from_address=a[0]), words[0], words[1], words[5] == 0, words[2], _cut_words(f), words[4],
                           FP(unsafe_from_address=a[2]), words[3], FP(unsafe_from_address=a[1]))
        return 0
    if op == CAUSAL_SESSION_SEARCH_STEP:
        var arrays = len(a) - 3
        if arrays < 0 or len(words) != 2 + LM_BEAM_INTS + arrays or a[0] == 0 or a[1] == 0 or a[2] == 0:
            raise Error("causal lm program: invalid search step descriptor")
        var ints = List[Int](capacity=LM_BEAM_INTS)
        for i in range(LM_BEAM_INTS):  # small-loop(the step's integers)
            ints.append(words[2 + i])
        var pieces = List[Int](capacity=arrays)
        var floats = List[Int](capacity=arrays)
        for i in range(arrays):  # small-loop(the model's state arrays: argument words)
            pieces.append(a[3 + i])
            floats.append(words[2 + LM_BEAM_INTS + i])
        lm_beam_step_run(FP(unsafe_from_address=a[0]), words[0], FP(unsafe_from_address=a[1]), words[1], ints, _cut_words(f),
                         FP(unsafe_from_address=a[2]), pieces, floats)
        return 0
    if op != CAUSAL_SESSION_PROGRAM_READ:
        raise Error("causal lm program: unknown operation")
    if len(words) < 3 or words[1] == 0 or words[2] < 5:
        raise Error("causal lm program: invalid read descriptor")
    var held = words[0]
    var output = words[1]
    var capacity = words[2]
    var p = List[Int](capacity=len(words) - 3)
    for i in range(3, len(words)):  # driver-loop: over descriptor words (argument unpacking, no data)
        p.append(words[i])
    var fi = List[Float32](capacity=len(f))
    for i in range(len(f)):  # driver-loop: over descriptor floats (argument unpacking, no data)
        fi.append(Float32(f[i]))
    var reuse = False
    var handle = held
    var ret = List[Int]()
    if held != 0:
        # One lease of the held program serves both the match and, when it
        # matches, the read (no second registry acquire per read).
        var prior = PROGRAMS.acquire(causal_session_handle_of(held))
        reuse = causal_program_matches(prior[], a, p, fi)
        if reuse:
            ret = causal_program_read(prior[], a, p, fi)
        _ = prior
    if reuse:
        if len(ret) + 1 > capacity:
            raise Error("causal lm program: result exceeds the output span")
    else:
        handle = causal_session_handle_word(PROGRAMS.insert(causal_program_open(a, p, fi)))
        try:
            var lease = PROGRAMS.acquire(causal_session_handle_of(handle))
            ret = causal_program_read(lease[], a, p, fi)
            _ = lease
            if len(ret) + 1 > capacity:
                raise Error("causal lm program: result exceeds the output span")
        except problem:
            # A program opened for this read dies with it, as the former
            # Python owner did when the caller discarded it.
            PROGRAMS.release(causal_session_handle_of(handle))
            raise problem
    var dst = MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=output)
    dst[unsafe_offset=0] = len(ret)
    for i in range(len(ret)):  # driver-loop: over result words (no data)
        dst[unsafe_offset=i + 1] = ret[i]
    return handle

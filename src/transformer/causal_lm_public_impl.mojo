# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Typed generation steps behind the CausalLM shell (bindings/causal_lm_public.mojo).

Every loop over batch rows, tokens or bytes lives here, over native pointers
and lists. The shell only unpacks Python objects and calls these functions.
"""
from std.memory import unsafe_memcpy
from core.f32_pointer import FP
from transformer.generation_policy_impl import (
    generation_pick_rows, generation_row_result, generation_ruled_pick_rows, GenerationSamplingScratch,
)
from transformer.generation_rules import GenerationRules, rules_append_unit


def causal_lm_rows_done(finished: List[Bool]) -> Bool:
    for i in range(len(finished)):
        if not finished[i]:
            return False
    return True


def causal_lm_join_resident(
    dst: MutPointer[Int32, MutUntrackedOrigin], prompt: MutPointer[Int32, MutUntrackedOrigin],
    generated: MutPointer[Int32, MutUntrackedOrigin], b: Int, l: Int, n: Int,
):
    for r in range(b):
        unsafe_memcpy(dest=dst + r * (l + n), src=prompt + r * l, count=l)
        unsafe_memcpy(dest=dst + r * (l + n) + l, src=generated + r * n, count=n)


def causal_lm_join_continuation(
    dest: MutPointer[Int32, MutUntrackedOrigin], prompt: MutPointer[Int32, MutUntrackedOrigin],
    tail: MutPointer[Int32, MutUntrackedOrigin], b: Int, l: Int, n: Int,
):
    for r in range(b):
        unsafe_memcpy(dest=dest.unsafe_offset(r * (l + n)), src=prompt.unsafe_offset(r * l), count=l)
        if n > 0:
            unsafe_memcpy(dest=dest.unsafe_offset(r * (l + n)).unsafe_offset(l), src=tail.unsafe_offset(r * n), count=n)


def causal_lm_pick_step(
    raw: MutPointer[Float32, MutUntrackedOrigin], dst: MutPointer[Int32, MutUntrackedOrigin],
    b: Int, l: Int, v: Int, mut finished: List[Bool], mut lengths: List[Int], eos: List[Int],
    pad: Int, greedy: Bool, temperature: Float32, top_k: Int, top_p: Float64, seed: UInt64,
    produced: Int, rules: GenerationRules, mut table: List[Int32], mut tokens: List[Int32],
    mut workspace: GenerationSamplingScratch,
) raises:
    # every row's pick at once on the host pool (rows and the inside of a row over every core), then the commit in
    # row order: rows before the first unfinished row with a non-finite logit commit, that row raises.
    # `table`: the generation's rules and its rows' sequences (transformer/generation_rules.mojo), empty without a rule
    var ruled = len(table) > 0
    if ruled:
        generation_ruled_pick_rows(raw, b, l, v, greedy, temperature, top_k, top_p, seed, produced, rules, table, b, workspace)
    else:
        generation_pick_rows(raw, b, l, v, greedy, temperature, top_k, top_p, seed, 0, produced, workspace)
    for r in range(b):  # driver-loop: over the batch rows' commit (b words)
        var pick = pad
        if not finished[r]:
            var picked = generation_row_result(workspace, b, v, r)
            if picked[1] >= 0:
                raise Error("generation: non-finite logit at token " + String(picked[1]))
            pick = picked[0]
            lengths[r] += 1
            for i in range(len(eos)):
                if pick == eos[i]:
                    finished[r] = True
        dst[unsafe_offset=r] = Int32(pick)
        tokens.append(Int32(pick))
    if ruled:
        causal_lm_sequences_append(table, dst, b, produced)


def causal_lm_sequences_append(mut table: List[Int32], ids: MutPointer[Int32, MutUntrackedOrigin], b: Int, position: Int):
    """One step's ids after the rows' sequences of a ruled generation (transformer/generation_rules.mojo THE TABLE)."""
    var at = FP(unsafe_from_address=Int(table.unsafe_ptr()))
    var step = FP(unsafe_from_address=Int(ids))
    for r in range(b):  # driver-loop: over the batch rows (one id word each)
        rules_append_unit(r, at, position, step)
    _ = len(table)


def causal_lm_tokens_row_major(
    tokens: List[Int32], dst: MutPointer[Int32, MutUntrackedOrigin], b: Int, wrote: Int,
):
    for r in range(b):
        for t in range(wrote):
            dst[unsafe_offset=r * wrote + t] = tokens[t * b + r]


def causal_lm_tokens_from_record(
    record: MutPointer[Int32, MutUntrackedOrigin], dst: MutPointer[Int32, MutUntrackedOrigin], b: Int, wrote: Int,
):
    # The decode program's committed token record (token-major, `wrote` x `b`)
    # into the row-major (b, wrote) result, read in place: the same words as
    # copying the record into a list and calling `causal_lm_tokens_row_major`
    # (moved from the door's `_read_program`, which made that list per read).
    for r in range(b):
        for t in range(wrote):
            dst[r * wrote + t] = record[t * b + r]


def causal_lm_last_ids(
    record: MutPointer[Int32, MutUntrackedOrigin], dst: MutPointer[Int32, MutUntrackedOrigin], b: Int, wrote: Int,
):
    # The last committed id of every row (the stream's next `current`).
    for r in range(b):
        dst[unsafe_offset=r] = record[unsafe_offset=(wrote - 1) * b + r]


def causal_lm_row_flags_put(
    finished: List[Bool], lengths: List[Int], fin: MutPointer[Int32, MutUntrackedOrigin],
    lens: MutPointer[Int32, MutUntrackedOrigin],
):
    # The stream's row words into the decode program's int32 row arrays.
    for r in range(len(finished)):
        fin[unsafe_offset=r] = Int32(1 if finished[r] else 0)
        lens[unsafe_offset=r] = Int32(lengths[r])


def causal_lm_row_flags_take(
    fin: MutPointer[Int32, MutUntrackedOrigin], lens: MutPointer[Int32, MutUntrackedOrigin],
    mut finished: List[Bool], mut lengths: List[Int],
):
    # The decode program's row arrays back into the stream's row words.
    for r in range(len(finished)):
        finished[r] = fin[unsafe_offset=r] != 0
        lengths[r] = Int(lens[unsafe_offset=r])


def causal_lm_span_overlaps(starts: List[Int], sizes: List[Int], start: Int, size: Int) -> Bool:
    # Whether the byte span [start, start + size) overlaps any admitted span
    # (starts[j], sizes[j]): the resident read's disjointness test, one body
    # for its two former copies (KV against KV, weights against KV) in the
    # door's `_resident_read_disjoint_state`.
    for j in range(len(starts)):
        # Differences avoid address+length overflow at the span end.
        if (start <= starts[j] and starts[j] - start < size
                or starts[j] < start and start - starts[j] < sizes[j]):
            return True
    return False


def causal_lm_drop_eos(raw: MutPointer[Int32, MutUntrackedOrigin], n: Int, eos: List[Int]) -> List[Int]:
    var values = List[Int]()
    for i in range(n):
        var special = False
        for j in range(len(eos)):
            special = special or Int(raw[unsafe_offset=i]) == eos[j]
        if not special:
            values.append(Int(raw[unsafe_offset=i]))
    return values^


def causal_lm_utf8_cut(pending: MutPointer[UInt8, MutUntrackedOrigin], size: Int, done: Bool) -> Int:
    var cut = size
    # Preserve an incomplete trailing UTF-8 sequence across tokens. Invalid
    # complete sequences are handled by the normal CPython UTF-8 decoder.
    if not done and size > 0:
        var lead = size - 1
        while lead > max(-1, size - 4) and (Int(pending[unsafe_offset=lead]) & 0xC0) == 0x80:
            lead -= 1
        if lead >= 0:
            var first = Int(pending[unsafe_offset=lead])
            var need = 1
            if first >= 0xC2 and first <= 0xDF:
                need = 2
            elif first >= 0xE0 and first <= 0xEF:
                need = 3
            elif first >= 0xF0 and first <= 0xF4:
                need = 4
            if size - lead < need:
                cut = lead
    return cut


def causal_lm_store_ids(
    ptr: MutPointer[Int32, MutUntrackedOrigin], ids: MutPointer[Int64, MutUntrackedOrigin], n: Int,
):
    for i in range(n):
        ptr[i] = Int32(Int(ids[i]))


def causal_lm_flags_as_ints(finished: List[Bool]) -> List[Int]:
    var out = List[Int](capacity=len(finished))
    for i in range(len(finished)):
        out.append(1 if finished[i] else 0)
    return out^


def causal_lm_restore_rows(
    lengths_src: MutPointer[Int64, MutUntrackedOrigin], finished_src: MutPointer[Int8, MutUntrackedOrigin],
    b: Int, produced: Int, mut lengths: List[Int], mut finished: List[Bool],
) raises:
    for i in range(b):
        lengths[i] = Int(lengths_src[i])
        finished[i] = finished_src[i] != 0
        if lengths[i] < 0 or lengths[i] > produced:
            raise Error("generation: invalid checkpoint row length")

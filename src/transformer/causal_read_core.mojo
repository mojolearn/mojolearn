# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE DECODE PROGRAM READ'S WORDS, ONE BODY (lane lm3c, 2026-12-07): how many forwards a read of the decode program
may run, and what its result words mean, for the Python door (bindings/causal_lm_public_door.mojo `_read_program`)
and the C library (transformer/causal_lm_core.mojo `_read_program`) alike. Both build the same read descriptor (the
door from its Python owner's words, the core from its typed records) and call the same program
(transformer/causal_program_entry.mojo); these two functions are the decisions around the call. Once per read.

THE DESCRIPTOR ITSELF, ONE BODY (lane causal-door, 2026-12-07; docs/plans/NOT_IN_CORE_2026-12-07.md row 53): the read
descriptor's layout (the head part, one section per layer, the read words), the Mamba-1 state admission
and the reply's words are written here once; the door's `_read_program` UNPACKS its Python owner's fields into these
typed values and the core's `_read_program` passes its records' words. Neither caller writes a descriptor word of its
own. CARE: once per read; the layer sections append into the caller's descriptor (no list per layer is made here);
the reply is read in place.
"""
from core.f32_pointer import FP
from transformer.generation_rules import GenerationRules, RULE_COLUMNS, rules_ban_units


def causal_program_head(mut a: List[Int], mut f: List[Float64], embed: Int, norm: Int, head: Int, current: Int,
                        record: Int, fin: Int, lens: Int, eos: List[Int], packed: Bool, head_hi: Int, head_lo: Int,
                        head_ex: Int, norm_eps: Float64, temperature: Float32, top_p: Float64, tail: Int,
                        rules: GenerationRules):
    """The descriptor's head part: the embedding, the final norm (0 none), the head (0 when its int15 planes are
    sent), the current ids, the token record and the two row arrays, the rules' and beams' words (0 none); the end ids;
    the head's plane triple (count 3) or none (count 0). The floats: the norm's eps (0 without a norm), the temperature,
    top_p, the penalty and the five other cuts (the CUT_* words from the second on)."""
    a.append(embed)
    a.append(norm)
    a.append(0 if packed else head)
    a.append(current)
    a.append(record)
    a.append(fin)
    a.append(lens)
    a.append(tail)
    for i in range(len(eos)):  # small-loop(the stream's end ids: argument words)
        a.append(eos[i])
    if packed:
        a.append(3)
        a.append(head_hi)
        a.append(head_lo)
        a.append(head_ex)
    else:
        a.append(0)
    f.append(norm_eps if norm != 0 else 0.0)
    f.append(Float64(temperature))
    f.append(top_p)
    f.append(rules.penalty)
    f.append(rules.typical)
    f.append(rules.epsilon)
    f.append(rules.eta)
    f.append(rules.min_p)
    f.append(rules.top_h)


@always_inline
def _section(mut a: List[Int], values: List[Int]):
    a.append(len(values))
    for k in range(len(values)):  # small-loop(one section of one layer's words)
        a.append(values[k])


def causal_program_layer(mut a: List[Int], code: Int, ints: List[Int], weights: List[Int], planes: List[Int],
                         pieces: List[Int], words: List[Int], report: Int):
    """One layer's section: its step op, then five counted sections (the layer's integer words, its weight addresses
    (0 for a projection sent as planes, 0 for an absent optional weight), the fixed15 planes ([] or the parts mask
    and the seven projections' plane triples), the state's pieces, the counter words), then the Mamba-2 h_last report
    (count 1 and its address) or none (count 0)."""
    a.append(code)
    _section(a, ints)
    _section(a, weights)
    _section(a, planes)
    _section(a, pieces)
    _section(a, words)
    if report != 0:
        a.append(1)
        a.append(report)
    else:
        a.append(0)


def causal_program_mamba1_admit(profile_id: Int, usable: Bool) raises:
    """A Mamba-1 layer state the program runs: profile 1 and not failed."""
    if profile_id != 1 or not usable:
        raise Error("CausalLM: incompatible or failed Mamba1 state profile")


def causal_program_read_words(held: Int, reply: Int, reply_words: Int, b: Int, v: Int, d: Int, layers: Int,
                              eos_count: Int, pad: Int, greedy: Bool, top_k: Int, seed: UInt64, length: Int, n: Int,
                              produced: Int, tail: List[Int]) -> List[Int]:
    """The read call's words: the held program (0 none), the reply array and its length, then the read's own (batch,
    vocabulary, width, layers, end ids, pad, greedy, top_k, the seed's two halves, the current length, the forwards
    allowed, the tokens produced so far) and `tail`, the eight of its rules and beams (`causal_program_tail`)."""
    var w = List[Int](capacity=24)
    w.append(held)
    w.append(reply)
    w.append(reply_words)
    w.append(b)
    w.append(v)
    w.append(d)
    w.append(layers)
    w.append(eos_count)
    w.append(pad)
    w.append(1 if greedy else 0)
    w.append(top_k)
    w.append(Int(seed & UInt64(0xFFFFFFFF)))
    w.append(Int(seed >> 32))
    w.append(length)
    w.append(max(0, n))
    w.append(produced)
    for k in range(len(tail)):  # small-loop(the tail's eight words)
        w.append(tail[k])
    return w^


def causal_program_tail(words: List[Int32], table: Int, rows: Int, beams: Int, most: Int, early: Int,
                        longest: Bool) -> List[Int]:
    """The read words of a read's rules and beams: `words` the rules' table (its first `table` words, 0 for no rule) and
    the beam state (transformer/causal_lm_program.mojo `CausalProgramTail`)."""
    var bans = 0
    var columns = 0
    if table > 0:
        bans = rules_ban_units(FP(unsafe_from_address=Int(words.unsafe_ptr())), rows)
        columns = Int(words[RULE_COLUMNS])
    return [len(words), table, bans, columns, beams, most, early, 1 if longest else 0]


def causal_program_reply_words(layers: Int) -> Int:
    """The reply array's length: its count, the four result words, one counter word per layer (and one spare)."""
    return 5 + 2 * layers


struct CausalProgramReply(Copyable, Movable):
    """The reply's words, read in place: the tokens written, the forwards run, the first non-finite token (-1 none),
    whether a row is still alive, and per layer its counter (a Transformer layer's cached tokens, a Mamba-2 layer's
    buffered tokens; a Mamba-1 layer has none)."""
    var wrote: Int
    var forwards: Int
    var bad: Int
    var alive: Bool
    var count: Int
    var at: Int

    def __init__(out self, reply: List[Int]):
        self.count = reply[0]
        self.wrote = reply[1]
        self.forwards = reply[2]
        self.bad = reply[3]
        self.alive = reply[4] != 0
        self.at = 5

    def counter(mut self, reply: List[Int]) -> Int:
        """The next layer's counter word (layers in order; call it only for a layer that has one)."""
        var value = reply[self.at]
        self.at += 1
        return value


def causal_program_forwards(capacity: Int, positions: Int, length: Int, state_capacity: Int, limited: Bool,
                            max_positions: Int) -> Int:
    """The forwards the read may run: forward f (from 1) ends at positions + length + f - 1, so at most this many fit
    the state's capacity and the position limit (the next one is refused after the read)."""
    var limit = state_capacity
    if limited:
        limit = min(limit, max_positions)
    return min(capacity, limit - positions - length + 1)


def causal_program_failure(bad: Int, alive: Bool, wrote: Int, capacity: Int, n: Int, limited: Bool, positions: Int,
                           length: Int, forwards: Int, max_positions: Int) -> String:
    """The refusal a finished read raises ("" none): a non-finite logit, or a read cut short by the capacity or the
    position limit."""
    if bad >= 0:
        return "generation: non-finite logit at token " + String(bad)
    if alive and wrote < capacity and n < capacity:
        if limited and positions + length + forwards > max_positions:
            return String("CausalLM: max_tokens or sequence exceeds max_positions")
        return String("CausalLM: sequence exceeds allocated state capacity")
    return String("")

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""THE GENERATION CHECKPOINT'S CHECKSUM, ONE BODY (lane lm3c, 2026-12-07): `GenerationStream.state_dict()`'s
"checksum" as the Python door computes it (bindings/causal_lm_public_door.mojo `_snapshot_hash` :4410-4433), for the
door and for the C library alike, so a checkpoint made through one is resumed through the other.

THE RULE (the door's order): for schema, model, options, maximum, produced, positions, lengths, finished, text,
tokenizer: the UTF-8 of Python's str(value) then "\n"; for a v2 checkpoint the sampling policy the same way; the
pending bytes; the prompt's bytes; the current tokens' bytes; then per layer, its keys SORTED (Python's sorted of str
keys: code point order), each key's str + "\n", then for an array str(shape) + "\n", str(dtype) + "\n" and its bytes
in C order, for any other value str(value) + "\n". SHA-256, lower-case hex.

The door UNPACKS its dict into `CausalCheckpointHashInput` (each scalar's str(), each array's shape text, dtype text,
address and byte count: its UNPACK, the Python values read once) and calls `causal_checkpoint_checksum`; the C library
builds the same input from its typed stream (`causal_checkpoint_texts` renders the texts Python's str() gives:
`[True, 12, 1.0, 0, 1.0, [2], 0]`, `[0, 3]`, `[False, True]`, `(2, 16)`).

CARE: once per snapshot / resume; the arrays are hashed in place (no copy); nothing per token.
"""
from core.sha256 import Sha256
from core.member_schema_text import schema_float_repr


struct CausalCheckpointItem(Copyable, Movable):
    """One layer key: its name; an array (`is_array`: shape text, dtype text, bytes at `address`) or a scalar (`text`:
    its str())."""
    var name: String
    var is_array: Bool
    var shape_text: String
    var dtype_text: String
    var address: Int
    var nbytes: Int
    var text: String

    def __init__(out self, var name: String, var text: String):
        self.name = name^
        self.is_array = False
        self.shape_text = String()
        self.dtype_text = String()
        self.address = 0
        self.nbytes = 0
        self.text = text^

    def __init__(out self, var name: String, var shape_text: String, var dtype_text: String, address: Int, nbytes: Int):
        self.name = name^
        self.is_array = True
        self.shape_text = shape_text^
        self.dtype_text = dtype_text^
        self.address = address
        self.nbytes = nbytes
        self.text = String()


struct CausalCheckpointHashInput(Movable):
    """The checkpoint as the checksum reads it (module note). `scalars`: the str() of schema, model, options, maximum,
    produced, positions, lengths, finished, text, tokenizer, in that order; `policy` the v2 sampling policy's str ("":
    a v1 checkpoint); the byte spans; the layers' items (any order: sorted here)."""
    var scalars: List[String]
    var policy: String
    var pending_address: Int
    var pending_count: Int
    var prompt_address: Int
    var prompt_nbytes: Int
    var current_address: Int
    var current_nbytes: Int
    var layers: List[List[CausalCheckpointItem]]

    def __init__(out self):
        self.scalars = List[String]()
        self.policy = String()
        self.pending_address = 0
        self.pending_count = 0
        self.prompt_address = 0
        self.prompt_nbytes = 0
        self.current_address = 0
        self.current_nbytes = 0
        self.layers = List[List[CausalCheckpointItem]]()


def _line(mut h: Sha256, text: String):
    h.update_text(text)
    h.update_text(String("\n"))


def _less(a: String, b: String) -> Bool:
    """Python's str ordering (code points; for UTF-8 the byte order is the code point order)."""
    var x = a.as_bytes()
    var y = b.as_bytes()
    var n = min(len(x), len(y))
    for i in range(n):  # small-loop(one key's bytes)
        if x[i] != y[i]:
            return x[i] < y[i]
    return len(x) < len(y)


def causal_checkpoint_checksum(w: CausalCheckpointHashInput) raises -> String:
    """The checksum (module note)."""
    if len(w.scalars) != 10:
        raise Error("generation: checkpoint checksum needs its ten scalar fields")
    var h = Sha256()
    for i in range(10):  # small-loop(the ten scalar fields, in the door's order)
        _line(h, w.scalars[i])
    if w.policy.byte_length() > 0:
        _line(h, w.policy)
    if w.pending_count > 0:
        h.update(w.pending_address, w.pending_count)
    if w.prompt_nbytes > 0:
        h.update(w.prompt_address, w.prompt_nbytes)
    if w.current_nbytes > 0:
        h.update(w.current_address, w.current_nbytes)
    for i in range(len(w.layers)):  # driver-loop: over the checkpoint's layers
        ref items = w.layers[i]
        var order = List[Int](capacity=len(items))
        for k in range(len(items)):  # small-loop(one layer's keys: insertion sort, at most five)
            var at = len(order)
            order.append(k)
            while at > 0 and _less(items[k].name, items[order[at - 1]].name):
                order[at] = order[at - 1]
                at -= 1
            order[at] = k
        for k in range(len(order)):  # small-loop(one layer's keys, sorted)
            ref item = items[order[k]]
            _line(h, item.name)
            if item.is_array:
                _line(h, item.shape_text)
                _line(h, item.dtype_text)
                if item.nbytes > 0:
                    h.update(item.address, item.nbytes)
            else:
                _line(h, item.text)
    return h.hexdigest()


# ---------------------------------------------------------------- Python's str() of the typed fields


def causal_py_bool(x: Bool) -> String:
    return String("True") if x else String("False")


def causal_py_ints(values: List[Int]) -> String:
    """str(list of ints)."""
    var s = String("[")
    for i in range(len(values)):  # small-loop(a short word list)
        if i > 0:
            s += ", "
        s += String(values[i])
    return s + "]"


def causal_py_bools(values: List[Bool]) -> String:
    """str(list of bools)."""
    var s = String("[")
    for i in range(len(values)):  # small-loop(the batch rows)
        if i > 0:
            s += ", "
        s += causal_py_bool(values[i])
    return s + "]"


def causal_py_shape(shape: List[Int]) -> String:
    """str(tuple of ints): '(n,)' for one axis."""
    if len(shape) == 1:
        return "(" + String(shape[0]) + ",)"
    var s = String("(")
    for i in range(len(shape)):  # small-loop(an array's axes)
        if i > 0:
            s += ", "
        s += String(shape[i])
    return s + ")"


def causal_py_options(greedy: Bool, seed: UInt64, temperature: Float32, top_k: Int, top_p: Float64, eos: List[Int],
                      pad: Int) -> String:
    """str(options): [greedy, seed, float(temperature), top_k, top_p, [eos...], pad] (the door's list :4469-4478)."""
    return ("[" + causal_py_bool(greedy) + ", " + String(seed) + ", " + schema_float_repr(Float64(temperature)) + ", "
            + String(top_k) + ", " + schema_float_repr(top_p) + ", " + causal_py_ints(eos) + ", " + String(pad) + "]")

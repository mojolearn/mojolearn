# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A DICT OF NUMBERS a function's request lends (S-DICT: the values at one address, the keys joined by chr(31) at another), read
ONCE for every family (lane w829, 2026-12-24: moved out of optimize/fn_shared.mojo, which passes its request's places on, when
scipy.stats.power's kwargs became the second reader). Python-free; no state; once per call."""
from core.fn_f5_shared import f5_lent, f5_lent_text
from core.member_schema_text import schema_repr_text

comptime _UNIT_SEPARATOR = 31


struct LentOptions(Movable):
    var keys: List[String]
    var values: List[Float64]
    var given: Bool

    def __init__(out self):
        self.keys = List[String]()
        self.values = List[Float64]()
        self.given = False

    def find(self, key: String, mut seen: Int) -> Int:
        """The index of `key` (counted in `seen`), or -1."""
        for k in range(len(self.keys)):  # small-loop(the caller's option keys)
            if self.keys[k] == key:
                seen += 1
                return k
        return -1

    def has(self, key: String) -> Bool:
        for k in range(len(self.keys)):  # small-loop(the caller's option keys)
            if self.keys[k] == key:
                return True
        return False

    def keys_text(self) -> String:
        """The dict's keys as Python prints them, in its order: the C value carries numbers, not Python's value
        kinds, so a refusal names the keys and leaves the values out (refusals only)."""
        var text = String("(keys ")
        for k in range(len(self.keys)):  # small-loop(the caller's option keys, refusal only)
            text += (", " if k > 0 else "") + schema_repr_text(self.keys[k])
        return text + ")"


def lent_options(values: Int, keys: Int, count: Int, length: Int) raises -> LentOptions:
    """`count` numbers at the address `values`, their keys, `length` bytes, at `keys`; not given: neither."""
    var o = LentOptions()
    if values == 0 and length == 0:
        return o^
    o.given = True
    var text = f5_lent_text(keys, length)
    var bytes = text.as_bytes()
    var start = 0
    if len(bytes) > 0:
        for k in range(len(bytes)):  # small-loop(the caller's option keys, a few bytes)
            if Int(bytes[k]) == _UNIT_SEPARATOR:
                o.keys.append(String(text[byte=start:k]))
                start = k + 1
        o.keys.append(String(text[byte=start:len(bytes)]))
    if len(o.keys) != count:
        raise Error("RuntimeError: mojolearn core: an options dict lent " + String(len(o.keys)) + " keys and "
                    + String(count) + " values")
    if count > 0:
        o.values = f5_lent[DType.float64](values, count)
    return o^

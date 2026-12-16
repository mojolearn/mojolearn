# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The type-free helpers of the parity checks, written ONCE (lane w52-core, 2026-12-13; helper module, no `main`).

Both forms of the parity_b steps import these: the in-place checks/native_tests/parity_b_common.mojo (core types) and
the LINKED tests/native/parity_b_common.mojo (the Mojo adapter's types). Each of those two files held its own copy of
every body below, word for word (w51-native's open item: "the two parity_b_common copies remain duplicates"). Their
remaining bodies differ by type only (the core's `ResultArray` / `SchemaValue` against the adapter's, which are other
structs) or by what each include root can reach, so they stay in their files; everything here touches only std types
and libm, which both include roots hold (checks/ is in the linked include root: tools/ops/native_testsuite.sh
`link_prepare`). The two files re-export these names (`from native.parity_b_common import fl` keeps working).
"""
from checks.libm_ref import sqrt, cos, sin, log  # the reference math (`normals`): libm (tools/identity_math_lint.py)


def fl(*values: Float64) -> List[Float64]:
    """A float64 list of the given values (an expected answer written inline)."""
    var out = List[Float64](capacity=len(values))
    for i in range(len(values)):  # small-loop(a few literal values)
        out.append(values[i])
    return out^


def det(i: Int, seed: Int) -> Float64:
    """A fixed spread value in [-1, 1) for index `i` (a check's stand-in for a seeded normal draw: an integer hash,
    the same on every column)."""
    var h = (i * 7919 + seed * 104729 + 1013) % 2003
    return Float64(h) / 1001.5 - 1.0


def normals(n: Int, seed: Int) -> List[Float64]:
    """n standard normals: Box-Muller over a fixed 64-bit LCG (a check's stand-in for a seeded normal draw where the
    `det` lattice will not do: its values are linear in the index modulo the hash, so features and rows drawn from it
    are affinely related; the same on every column). Was parity_c_blocks2.mojo `_normals` (lane w31-bc: shared)."""
    var state = UInt64(seed) * UInt64(6364136223846793005) + UInt64(1442695040888963407)
    var out = List[Float64](capacity=n)
    while len(out) < n:  # small-loop(a fixture's draws, two at a time)
        state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        var u1 = (Float64(Int(state >> 11)) + 0.5) / 9007199254740992.0
        state = state * UInt64(6364136223846793005) + UInt64(1442695040888963407)
        var u2 = (Float64(Int(state >> 11)) + 0.5) / 9007199254740992.0
        var r = sqrt(-2.0 * log(u1))
        out.append(r * cos(6.283185307179586 * u2))
        if len(out) < n:
            out.append(r * sin(6.283185307179586 * u2))
    return out^


def det_x(rows: Int, cols: Int, seed: Int) -> List[Float32]:
    """A rows x cols float32 fixture of `det` values (row-major)."""
    var x = List[Float32](capacity=rows * cols)
    for i in range(rows * cols):  # small-loop(a check's fixture)
        x.append(Float32(det(i, seed)))
    return x^


def has_words(text: String, words: String) -> Bool:
    return text.find(words) >= 0


def close_to(a: Float64, b: Float64, tol: Float64) -> Bool:
    return abs(a - b) <= tol


def all_close(got: List[Float64], want: List[Float64], tol: Float64) -> Bool:
    if len(got) != len(want):
        return False
    for i in range(len(got)):  # small-loop(a check's few values)
        if not (abs(got[i] - want[i]) <= tol):
            return False
    return True


def same_values(a: List[Float64], b: List[Float64]) -> Bool:
    """Equal element for element (the words compared through their float64 widening: exact for float32 / int32)."""
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a check's few values)
        if a[i] != b[i]:
            return False
    return True


def shown(values: List[Float64]) -> String:
    var text = String("[")
    for i in range(len(values)):  # small-loop(a message's few values)
        if i > 0:
            text += ", "
        text += String(values[i])
    return text + "]"


def shown_texts(values: List[String]) -> String:
    var text = String("[")
    for i in range(len(values)):  # small-loop(a message's few names)
        if i > 0:
            text += ", "
        text += "'" + values[i] + "'"
    return text + "]"


def same_texts(a: List[String], b: List[String]) -> Bool:
    if len(a) != len(b):
        return False
    for i in range(len(a)):  # small-loop(a few names)
        if a[i] != b[i]:
            return False
    return True


struct Failures(Movable):
    """The failures of a family's `run_checks`: each body runs; every failing one is named in the one raised error."""
    var lines: List[String]
    var ran: Int

    def __init__(out self):
        self.lines = List[String]()
        self.ran = 0

    def note(mut self, name: String, error: Error):
        self.lines.append(name + ": " + String(error))

    def raise_if_any(self, family: String) raises:
        if len(self.lines) == 0:
            return
        var text = family + ": " + String(len(self.lines)) + " of " + String(self.ran) + " checks failed"
        for i in range(len(self.lines)):  # small-loop(the failing checks)
            text += "\n      " + self.lines[i]
        raise Error(text)

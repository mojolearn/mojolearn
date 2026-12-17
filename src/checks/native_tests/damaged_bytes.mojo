# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Damaged copies of a valid file or saved state, for the safe_input_* checks: the reader under test is given every one
and must answer or raise, never crash.

Deterministic: the same bytes, seed and n give the same cases (checks/fixture_rng.mojo `splitmix_pair`). Case k is
  k % 4 == 0   a truncation: the n / 4 lengths are spread evenly over 0 .. len - 1, so 0 is always there
  k % 4 == 1   one byte changed to another value
  k % 4 == 2   a 4-byte word of 0xFF, 0x00 or 0x7F at a 4-byte boundary
  k % 4 == 3   an 8-byte word of the same at an 8-byte boundary
Half of the changes fall in the first or last 512 bytes, where headers and directories are; the rest anywhere. Case k with
k % 4 == 2 or 3 whose word already holds the value is left as it was (a valid input): a reader may accept any case. A
format with a checksum hides the code behind it from these cases: the check also damages the payload BEFORE it is sealed,
or calls the inner reader itself.
Not a test file (no main): the checks import it and split the cases over the cores with `check_cases`.
"""
from checks.fixture_rng import splitmix_pair


def damaged_cases(bytes: List[UInt8], seed: Int, n: Int) raises -> List[List[UInt8]]:
    """`n` damaged copies of `bytes` (see the module's text)."""
    var size = len(bytes)
    if size == 0 or n < 0:
        raise Error("damaged_cases: no bytes to damage")
    var truncations = (n + 3) // 4
    var cases = List[List[UInt8]](capacity=n)
    for k in range(n):
        var kind = k % 4
        if kind == 0:
            var keep = (k // 4) * size // truncations
            var short = List[UInt8](capacity=keep)
            for i in range(keep):
                short.append(bytes[i])
            cases.append(short^)
            continue
        var changed = bytes.copy()
        var word = splitmix_pair(k, seed)
        var at = Int((word >> 8) % UInt64(size))
        if (word & 1) != 0:  # the ends of the file: its headers and its directory
            var near = Int((word >> 8) % UInt64(min(size, 512)))
            at = near if (word & 2) != 0 else size - 1 - near
        if kind == 1:
            changed[at] = changed[at] ^ UInt8(1 + Int((word >> 48) % 255))
        else:
            var width = 4 if kind == 2 else 8
            var fills: List[UInt8] = [255, 0, 127]
            var fill = fills[Int((word >> 48) % 3)]
            var first = at - at % width
            for i in range(first, min(first + width, size)):
                changed[i] = fill
        cases.append(changed^)
    return cases^

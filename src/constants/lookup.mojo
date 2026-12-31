# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE CODATA TABLE READ (constants/codata_table.mojo, written by tools/ops/gen_constants.py): one constant by its name, or the
names that hold a text. A read passes over the table's 360 lines once a call. No state."""
from std.memory import bitcast
from constants.codata_table import CODATA_LINES, CODATA_YEAR


struct CodataRow(Movable):
    """One constant."""
    var name: String
    var value: Float64
    var unit: String
    #: the standard uncertainty, 0 for an exact value
    var uncertainty: Float64

    def __init__(out self, line: String) raises:
        var parts = line.split("|")
        if len(parts) != 4:
            raise Error("RuntimeError: mojolearn.constants: a line of the table has " + String(len(parts)) + " parts")
        self.name = String(parts[0])
        self.value = _number(String(parts[1]))
        self.unit = String(parts[2])
        self.uncertainty = _number(String(parts[3]))


def _number(digits: String) raises -> Float64:
    """The float64 whose bits are 16 hexadecimal digits."""
    var word = UInt64(0)
    var bytes = digits.as_bytes()
    if len(bytes) != 16:
        raise Error("RuntimeError: mojolearn.constants: '" + digits + "' is no float64's bits")
    for k in range(16):  # small-loop(a number's digits)
        var c = Int(bytes[k])
        word = (word << 4) | UInt64(c - 48 if c < 58 else c - 87)
    return bitcast[DType.float64](word)


def codata_row(name: String) raises -> CodataRow:
    """The constant `name`; a name the table lacks is refused, with those nearest to it."""
    var table = String(CODATA_LINES)
    for line in table.split("\n"):  # small-loop(the table's lines, once a call)
        var text = String(line)
        if text.startswith(name) and text.startswith(name + "|"):
            return CodataRow(text)
    var near = codata_names(name)
    var words = "KeyError: mojolearn.constants: '" + name + "' is no name of the CODATA " + String(CODATA_YEAR) + " table"
    if len(near) > 0:
        words += "; it has"
        for k in range(min(len(near), 5)):  # small-loop(a refusal's names)
            words += ("" if k == 0 else ",") + " '" + near[k] + "'"
    else:
        words += "; constants.find('') answers its names"
    raise Error(words)


def codata_names(part: String) -> List[String]:
    """The names that hold `part`, letter case apart, in code point order (the table's own); all of them for ""."""
    var sought = part.lower()
    var found = List[String]()
    var table = String(CODATA_LINES)
    for line in table.split("\n"):  # small-loop(the table's lines, once a call)
        if line.byte_length() == 0:  # (after the last line's end)
            continue
        var text = String(line)
        var name = String(text.split("|")[0])
        if sought.byte_length() == 0 or name.lower().find(sought) >= 0:
            found.append(name^)
    return found^

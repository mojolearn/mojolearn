# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE REPLAY OVER MANY UNITS, ALONE (lane w1341, 2026-12-31): usermodel/replay.mojo `ProgramReplay.over_units`, which so far ran
only inside the solver that asks it (vi/solve.mojo). The program is f(x, w) = the sum of x * w for x and w of two numbers, saved
by the verify lane identity.w1341.axis-size-from-the-arrays as w1341-units.prog; x is mapped over three units, w is shared.

BY HAND, with the units (1, 0), (0, 1), (1, 1) and w = (2, 3):
    the values        2, 3, 5
    the gradients     with a seed of three ones, d value_b / d x_b = w: (2, 3), (2, 3), (2, 3)
    the unit alone    the same program opened as it was saved answers 5 at (1, 1), the third unit's bits
    refused           a count of units below 1; a flag missing; the units asked for once the variables are named
Planted fault: w1341-shared-input-mapped (w is said to be mapped too): units 1 and 2 read the words behind w, which hold 100
here, so the values are 2, 100, 200: FAILS.

On the CPU library, whose replay reads and writes host words where they lie (src/checks/replay_points_suite.mojo). A test tool:
no product unit imports it. `main` is in src/checks/replay_units_check.mojo (AGENTS.md part 6: a module with `main` is not
imported)."""
from usermodel.replay import Lent, ProgramReplay

comptime _UNITS = 3


def _require(holds: Bool, what: String) raises:
    if not holds:
        raise Error("replay_units_check: " + what)


def _refused(path: String, units: Int, flags: Int, named: Bool, word: String) raises:
    """over_units with `flags` flags (behind variables_are where `named`) is refused in words that hold `word`."""
    var replay = ProgramReplay(path, String("replay_units_check"))
    var said = String("")
    try:
        if named:
            replay.variables_are(2)
        replay.over_units(units, List[Bool](length=flags, fill=True))
    except problem:
        said = String(problem)
    replay.close()
    _require(word in said, "refused as '" + said + "', which does not say '" + word + "'")


def replay_units_run(directory: String) raises:
    """Every check of the module note; raises at the first that does not hold."""
    var path = directory + "/w1341-units.prog"
    # (w's two words, then the words a fault would read)
    var shared: List[Float32] = [2.0, 3.0, 100.0, 100.0, 100.0, 100.0]
    var rows: List[Float32] = [1.0, 0.0, 0.0, 1.0, 1.0, 1.0]
    var ones = List[Float32](length=_UNITS, fill=Float32(1.0))
    var values = List[Float32](length=_UNITS, fill=Float32(-1.0))
    var slopes = List[Float32](length=2 * _UNITS, fill=Float32(-1.0))
    var alone = List[Float32](length=1, fill=Float32(-1.0))
    var words = String("")

    var mapped = ProgramReplay(path, String("replay_units_check"))
    try:
        var carries: List[Bool] = [True, False]
        mapped.over_units(_UNITS, carries)
        mapped.variables_are(2 * _UNITS)
        mapped.evaluate_slots(Lent(Int(rows.unsafe_ptr()), 0), Lent(Int(shared.unsafe_ptr()), 0),
                              Lent(Int(values.unsafe_ptr()), 0), Lent(Int(slopes.unsafe_ptr()), 0),
                              Lent(Int(ones.unsafe_ptr()), 0), True)
    except problem:
        words = String(problem)
    mapped.close()
    _require(words.byte_length() == 0, "the mapped replay: " + words)

    var single = ProgramReplay(path, String("replay_units_check"))
    try:
        single.variables_are(2)
        # (the third unit's numbers; no gradient is asked, so the value's place stands for the places not read)
        single.evaluate_slots(Lent(Int(rows.unsafe_ptr()), 2 * (_UNITS - 1)), Lent(Int(shared.unsafe_ptr()), 0),
                              Lent(Int(alone.unsafe_ptr()), 0), Lent(Int(alone.unsafe_ptr()), 0),
                              Lent(Int(alone.unsafe_ptr()), 0), False)
    except problem:
        words = String(problem)
    single.close()
    # read and written through their addresses above (AGENTS.md part 6)
    _ = len(rows)
    _ = len(shared)
    _ = len(ones)
    _require(words.byte_length() == 0, "the replay of one unit: " + words)

    var by_hand: List[Float32] = [2.0, 3.0, 5.0]
    for b in range(_UNITS):  # small-loop(the units)
        _require(values[b] == by_hand[b], "unit " + String(b) + " answers " + String(values[b]) + ", by hand "
                 + String(by_hand[b]))
        _require(slopes[2 * b] == Float32(2.0) and slopes[2 * b + 1] == Float32(3.0), "unit " + String(b)
                 + "'s gradient is (" + String(slopes[2 * b]) + ", " + String(slopes[2 * b + 1]) + "), by hand (2, 3)")
    _require(alone[0] == values[_UNITS - 1], "the third unit alone answers " + String(alone[0]) + ", mapped "
             + String(values[_UNITS - 1]))

    _refused(path, 0, 2, False, String("at least one unit"))
    _refused(path, _UNITS, 1, False, String("were said to be mapped or not"))
    _refused(path, _UNITS, 2, True, String("before its variables are named"))
    print("PASS REPLAY_UNITS", _UNITS, "units")

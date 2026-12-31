# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE BATCHED REPLAY ANSWERS EACH POINT THE BITS IT HAS ALONE, PROVED BY A RUN (lane w1261, 2026-12-31; asked by the audit
of lane w1260: a function's "elementwise" was read from its signature, not from every body). For each saved program of
`replay_points_cases` (one call of one elementwise-declared function, its array arguments the program's inputs, one
number each), THROUGH THE SOLVERS' REPLAY DOOR (usermodel/replay.mojo), on the CPU library:

    the answer at a      one replay of the program at one point
    the answer at b      the same
    the answers at [a, b]   ONE replay over two points (`ProgramReplay(path, where, 2)`)

and the two words of the third are compared with the first two BIT FOR BIT. A program the door refuses to batch (its
function's row does not reach the session as elementwise) is counted REFUSED, never passed.

The cases are generated (tools/ops/elementwise_door_check.py writes the case files, one a core, which
src/checks/replay_points_check.mojo reads, and the verify lanes that save the programs: every function that declares
elementwise, lane w1267); the directory the programs were saved in is the environment's MOJOLEARN_REPLAY_POINTS_DIR. A test tool: no product unit imports it. The reusable body is here; `main` is in
src/checks/replay_points_check.mojo (AGENTS.md part 6: a module with `main` is not imported)."""
from std.memory import bitcast
from usermodel.replay import Lent, ProgramReplay


def _at(path: String, inputs: Int, point: List[Float32], points: Int) raises -> List[Float32]:
    """The program's answers at `points` points (0: one, as it was saved), `point` the inputs' words as the door takes
    them. Host words: the CPU library's replay reads and writes them where they lie."""
    var answers = List[Float32](length=max(points, 1), fill=Float32(0.0))
    var held = point.copy()
    var replay = ProgramReplay(path, String("replay_points_check"), points)
    var words = String("")
    try:
        replay.variables_are(replay.words())
        var here = Lent(Int(held.unsafe_ptr()), 0)
        var there = Lent(Int(answers.unsafe_ptr()), 0)
        replay.evaluate_slots(here, here, there, there, there, False)
    except problem:
        words = String(problem)
    replay.close()
    _ = len(held)  # read through its address above (AGENTS.md part 6)
    if words.byte_length() > 0:
        raise Error(words)
    _ = inputs
    return answers^


def replay_points_run(directory: String, files: List[String], counts: List[Int], values: List[Float32]) -> Int:
    """Every case; a line a case on the standard output, a summary line last. The count of cases that are not the same
    bits (REFUSED and ERROR counted with them: a case that did not show the equality did not pass)."""
    var bad = 0
    var refused = 0
    var first = 0
    for c in range(len(files)):  # driver-loop: over the cases (one session a replay: serial by nature, a test tool)
        var d = counts[c]
        var path = directory + "/" + files[c]
        var one = List[Float32](capacity=d)
        var other = List[Float32](capacity=d)
        var both = List[Float32](capacity=2 * d)
        for i in range(d):  # small-loop(the function's array arguments)
            one.append(values[first + 2 * i])
            other.append(values[first + 2 * i + 1])
        for i in range(d):  # small-loop(as above: input i's two numbers side by side, as the door lays many points)
            both.append(values[first + 2 * i])
            both.append(values[first + 2 * i + 1])
        first += 2 * d
        var line = files[c] + ": "
        try:
            var fa = _at(path, d, one, 0)
            var fb = _at(path, d, other, 0)
            var together = List[Float32]()
            var why = String("")
            try:
                together = _at(path, d, both, 2)
            except said:
                why = String(said)
            if why.byte_length() > 0:
                refused += 1
                bad += 1
                print(line + "REFUSED (" + why + ")")
                continue
            var same = (bitcast[DType.uint32](fa[0]) == bitcast[DType.uint32](together[0])
                        and bitcast[DType.uint32](fb[0]) == bitcast[DType.uint32](together[1]))
            if same:
                print(line + "SAME BITS")
            else:
                bad += 1
                print(line + "DIFFERENT BITS: alone " + String(fa[0]) + ", " + String(fb[0]) + "; together "
                      + String(together[0]) + ", " + String(together[1]))
        except problem:
            bad += 1
            print(line + "ERROR (" + String(problem) + ")")
    print("REPLAY_POINTS cases=" + String(len(files)) + " not_same=" + String(bad) + " refused=" + String(refused))
    return bad

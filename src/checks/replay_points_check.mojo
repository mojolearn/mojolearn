# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The program of src/checks/replay_points_suite.mojo (lane w1261): every generated case through the replay door, the
bits of [a, b] against those of a and of b. Exits with an error where one case is not the same bits. The programs'
directory: MOJOLEARN_REPLAY_POINTS_DIR.

THE CASES (lane w1267): MOJOLEARN_REPLAY_POINTS_CASES names one case file tools/ops/elementwise_door_check.py wrote
(replay_points.<k>.tsv: a line a program: its file name, its count of inputs, then each input's a and b as the bits of
their float32, whole numbers, TAB between). The tool writes one file a core of the box and the box runs one process of
this program a file, so the some four thousand programs of every declared function are replayed on every core; the
cases are data, read once, where a generated module of as many statements would be one function of tens of thousands
of lines to compile. Unset: the compiled cases of src/checks/replay_points_cases.mojo (none in the committed form)."""
from std.memory import bitcast
from std.os import getenv
from checks.replay_points_cases import replay_points_cases
from checks.replay_points_suite import replay_points_run


def _cases_read(path: String, mut files: List[String], mut counts: List[Int], mut values: List[Float32]) raises:
    """The cases of one case file (the module note), appended to the three lists. Once a process."""
    var f = open(path, "r")
    var text = f.read()
    f.close()
    var number = 0
    for line in text.splitlines():  # driver-loop: over the case file's lines, once a process
        number += 1
        var row = String(line)
        if row.byte_length() == 0:
            continue
        var parts = row.split("\t")
        if len(parts) < 2:
            raise Error("replay_points_check: " + path + " line " + String(number) + ": a file name and a count are missing")
        var inputs = Int(atol(String(parts[1])))
        if inputs < 1 or len(parts) != 2 + 2 * inputs:
            raise Error("replay_points_check: " + path + " line " + String(number) + ": " + String(inputs)
                        + " inputs need " + String(2 * inputs) + " numbers behind them")
        files.append(String(parts[0]))
        counts.append(inputs)
        for j in range(2 * inputs):  # small-loop(a program's inputs: a and b of each)
            values.append(bitcast[DType.float32](UInt32(atol(String(parts[2 + j])))))


def main() raises:
    var directory = getenv("MOJOLEARN_REPLAY_POINTS_DIR")
    if directory.byte_length() == 0:
        raise Error("replay_points_check: set MOJOLEARN_REPLAY_POINTS_DIR to the directory the programs were saved in")
    var files = List[String]()
    var counts = List[Int]()
    var values = List[Float32]()
    var listed = getenv("MOJOLEARN_REPLAY_POINTS_CASES")
    if listed.byte_length() > 0:
        _cases_read(listed, files, counts, values)
    else:
        replay_points_cases(files, counts, values)
    if len(files) == 0:
        raise Error("replay_points_check: no case (run tools/ops/elementwise_door_check.py first, and name one of its "
                    + "case files in MOJOLEARN_REPLAY_POINTS_CASES)")
    var bad = replay_points_run(directory, files, counts, values)
    if bad > 0:
        raise Error("replay_points_check: " + String(bad) + " of " + String(len(files)) + " cases are not the same bits")

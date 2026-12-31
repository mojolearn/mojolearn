# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The program of src/checks/replay_points_suite.mojo (lane w1261): every generated case through the replay door, the
bits of [a, b] against those of a and of b. Exits with an error where one case is not the same bits. The programs'
directory: MOJOLEARN_REPLAY_POINTS_DIR."""
from std.os import getenv
from checks.replay_points_cases import replay_points_cases
from checks.replay_points_suite import replay_points_run


def main() raises:
    var directory = getenv("MOJOLEARN_REPLAY_POINTS_DIR")
    if directory.byte_length() == 0:
        raise Error("replay_points_check: set MOJOLEARN_REPLAY_POINTS_DIR to the directory the programs were saved in")
    var files = List[String]()
    var counts = List[Int]()
    var values = List[Float32]()
    replay_points_cases(files, counts, values)
    if len(files) == 0:
        raise Error("replay_points_check: no case (run tools/ops/elementwise_door_check.py first)")
    var bad = replay_points_run(directory, files, counts, values)
    if bad > 0:
        raise Error("replay_points_check: " + String(bad) + " of " + String(len(files)) + " cases are not the same bits")

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The program of src/checks/replay_units_suite.mojo (lane w1341), built and linked as src/checks/replay_points_check.mojo is. The
directory the verify lane identity.w1341.axis-size-from-the-arrays saved w1341-units.prog in: MOJOLEARN_REPLAY_POINTS_DIR. Three
replays of one program: one process, nothing to split."""
from std.os import getenv
from checks.replay_units_suite import replay_units_run


def main() raises:
    var directory = getenv("MOJOLEARN_REPLAY_POINTS_DIR")
    if directory.byte_length() == 0:
        raise Error("replay_units_check: set MOJOLEARN_REPLAY_POINTS_DIR to the directory the program was saved in")
    replay_units_run(directory)

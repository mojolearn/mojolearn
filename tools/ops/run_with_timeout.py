#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""A COMMAND UNDER A DEADLINE, WHERE THERE IS NO GNU `timeout` (2026-12-20).

    run_with_timeout.py SECONDS GRACE -- COMMAND [ARG...]

Runs COMMAND in its own process group. When it is still running after SECONDS it is sent TERM, group and all, and KILL
when it is still there GRACE seconds later; the exit code is then 124, GNU timeout's, so a caller reads one code for
"stopped at its deadline" whichever tool stopped it. Otherwise the exit code is the command's own (128 + N when a
signal N ended it, as a shell says it). stdin, stdout and stderr are the caller's.

WHY. macOS ships no `timeout`, and Homebrew's `gtimeout` is on this Mac only when coreutils is installed. The core
verify's column (tools/ops/core_verify_column.sh --unit-timeout) said "NOT enforced" there, so one unit that hung on
the Mac GPU would have hung the release's Apple check with nothing to stop it. With this file the deadline holds on
every machine that has the Python the verify already runs with.

Serial by nature: one child, one wait.
"""

import os
import signal
import subprocess
import sys

STOPPED = 124


def run(seconds, grace, command):
    """COMMAND's exit code, or STOPPED when it was ended at its deadline (the module note)."""
    child = subprocess.Popen(command, start_new_session=True)

    def end(sig):
        try:
            os.killpg(child.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    def passed_on(signum, _frame):
        # the caller's own TERM or INT ends the child's group too: nothing is left behind
        end(signum)

    for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP):
        signal.signal(s, passed_on)
    try:
        code = child.wait(timeout=seconds)
        return code if code >= 0 else 128 - code
    except subprocess.TimeoutExpired:
        pass
    print("run_with_timeout: %s was still running after %g s: stopped" % (os.path.basename(command[0]), seconds),
          file=sys.stderr)
    end(signal.SIGTERM)
    try:
        child.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        end(signal.SIGKILL)
        child.wait()
    # children the command left in its group
    end(signal.SIGKILL)
    return STOPPED


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) < 4 or argv[2] != "--":
        print("usage: run_with_timeout.py SECONDS GRACE -- COMMAND [ARG...]", file=sys.stderr)
        return 2
    try:
        seconds, grace = float(argv[0]), float(argv[1])
    except ValueError:
        print("run_with_timeout: SECONDS and GRACE are numbers, got %r %r" % (argv[0], argv[1]), file=sys.stderr)
        return 2
    if seconds <= 0 or grace < 0:
        print("run_with_timeout: SECONDS is positive and GRACE is not negative", file=sys.stderr)
        return 2
    try:
        return run(seconds, grace, argv[3:])
    except FileNotFoundError:
        print("run_with_timeout: no command %s" % argv[3], file=sys.stderr)
        return 127


if __name__ == "__main__":
    sys.exit(main())

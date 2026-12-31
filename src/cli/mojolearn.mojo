# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""`mojolearn`, the native command line: search and describe what the installed Mojolearn can do, verify it, and print
its version, with no Python. `mojolearn --help` lists the commands.

It is an adapter over the C interface like every language's: cli/cli_run.mojo dispatches, cli/commands_generated.mojo
is the table. Built by tools/ops/cli_program.py in the package step; no library's build reads this directory."""
from std.sys import argv, exit
from cli.cli_run import cli_run


def main():
    var words = argv()
    var args = List[String]()
    for i in range(1, len(words)):  # small-loop(the words of one command line)
        args.append(String(words[i]))
    exit(cli_run(args))

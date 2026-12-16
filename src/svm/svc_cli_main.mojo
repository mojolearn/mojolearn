# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The SVC gates' command line (lane w50-core, wave50-cross.md T2): the last argument names the mode (`oracle`,
`svr-oracle`, `card`, or none: every gate), as svm/svc_main.mojo's main() read it before its gates became
`run_checks(what)` (svm/svc_main.mojo module note: the commands, the card)."""
from std.sys import argv
from svm.svc_main import run_checks


def main() raises:
    var what = String("all")
    var args = argv()
    if len(args) > 1:
        what = String(args[len(args) - 1])
    run_checks(what)

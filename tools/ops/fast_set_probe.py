#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""tools/ops/fast_set_probe.py -- does this interpreter's INSTALLED mojolearn run `fast` from its own fast set?
(lane fast-measure-prep, 2026-12-03; run on the box by tools/ops/paper_compare_job.sh PC_NUMERIC_MODE=fast with each
arm's venv python, after tg-install and before any timing.)

    <venv>/bin/python tools/ops/fast_set_probe.py --arm NAME

A Linux install with no fast set answers the name `fast` with its identical set (bindings/mojolearn/_backend.py
fast_answer: 'identical'): a fast measurement of such a wheel would time identical and label it fast. The probe
imports mojolearn under MOJOLEARN_NUMERIC_MODE=fast and prints one line

    FAST-SET arm=NAME version=V present=True|False answer=None|identical fast_bindings=N/M default=fast missing=...

and exits 0 when the fast set is present and answers `fast` itself, 3 otherwise (the job refuses to time the arm).
N/M counts the bindings of the install's binding list found in its fast set; `missing` names those that are not
(a family whose binding is missing refuses fast by name in its cell). Each timed cell still reads its mode back
(tools/bench_board.py mode_witness, MODE-MISMATCH); this is the job-level check before the first timed race.
A tooling probe, never product execution: it reads the loader's selection, it computes nothing.
"""
import argparse
import os
import sys


def main(argv=None):
    p = argparse.ArgumentParser(prog="fast_set_probe")
    p.add_argument("--arm", required=True)
    a = p.parse_args(argv)
    os.environ["MOJOLEARN_NUMERIC_MODE"] = "fast"
    try:
        import mojolearn
        from mojolearn import _backend as B
        present = bool(B._fast_set_present())
        answer = B.fast_answer()
        names = list(B._MODULES)
        fast_dir = B.tier_dir("fast")
        have = [n for n in names if B._merged.binding_exists(fast_dir, n)]
        default = B.default_mode()
    except Exception as exc:  # noqa: BLE001 (a probe reports every failure as its line)
        print("FAST-SET arm=%s present=False error=%r" % (a.arm, exc))
        return 3
    missing = [n for n in names if n not in have]
    ok = present and answer is None and default == "fast"
    print("FAST-SET arm=%s version=%s present=%s answer=%s fast_bindings=%d/%d default=%s missing=%s%s" % (
        a.arm, getattr(mojolearn, "__version__", "?"), present, answer, len(have), len(names), default,
        ",".join(missing) or "-", "" if ok else " REFUSED: this wheel would time identical under the name fast"))
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())

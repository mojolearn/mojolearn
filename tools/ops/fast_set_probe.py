#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""tools/ops/fast_set_probe.py -- does this interpreter's Mojolearn load a `fast` core library?
(lane fast-measure-prep, 2026-12-03; run on the box by tools/ops/paper_compare_job.sh PC_NUMERIC_MODE=fast with each
arm's venv python, after tg-install and before any timing.)

    <venv>/bin/python tools/ops/fast_set_probe.py --arm NAME

The Python adapter (`mojolearn_capi`, over the C library) loads the one library MOJOLEARN_LIB_DIR /
MOJOLEARN_LIB_NAME name (`mojolearn_core_<target>_fast` for a fast column); the library itself answers its mode
(`column()['numeric_mode']`). A fast measurement of an arm whose library is an identical one would time identical and
label it fast. The probe prints one line

    FAST-SET arm=NAME version=V library=L device=D vendor=W mode=M

and exits 0 when the loaded library's mode is `fast`, 3 otherwise (the job refuses to time the arm). Each timed cell
still reads its mode back (tools/bench_board.py mode_witness, MODE-MISMATCH); this is the job-level check before the
first timed race. A tooling probe, never product execution: it reads the library's column, it computes nothing.
(old-python-tools, 2026-12-08: the old package's fast-set directory, binding list and `_backend` readback are gone
with the C library: one library is one column, so the mode is read from it.)
"""
import argparse
import sys


def main(argv=None):
    p = argparse.ArgumentParser(prog="fast_set_probe")
    p.add_argument("--arm", required=True)
    a = p.parse_args(argv)
    try:
        # the wheels install the adapter as `mojolearn` (tools/ops/capi_wheel.py IMPORT); `mojolearn_capi` is its name in
        # a checkout. Only `mojolearn_capi` was imported, which no installed arm has: every arm answered present=False
        try:
            import mojolearn
        except ModuleNotFoundError as missing:
            if missing.name != "mojolearn":
                raise
            import mojolearn_capi as mojolearn
        col = mojolearn.column()
    except Exception as exc:  # noqa: BLE001 (a probe reports every failure as its line)
        print("FAST-SET arm=%s present=False error=%r" % (a.arm, exc))
        return 3
    mode = col.get("numeric_mode")
    ok = mode == "fast"
    print("FAST-SET arm=%s version=%s library=%s device=%s vendor=%s mode=%s%s" % (
        a.arm, getattr(mojolearn, "__version__", "?"), col.get("library"), col.get("device"), col.get("vendor"), mode,
        "" if ok else " REFUSED: this arm's library is not a fast column; it would time %s under the name fast" % mode))
    return 0 if ok else 3


if __name__ == "__main__":
    sys.exit(main())

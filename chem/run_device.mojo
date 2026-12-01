# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of a chem request on the device column (lane nf-chem, 2026-12-01): the GPU binding's `chem_run(words, count)`
reads the request the door wrote (chem/run.mojo) and runs chem/chem_dev.mojo. Kept apart from chem/run.mojo so the
CPU-only host binding imports no GPU module."""
from chem.run import ChemRequest, RUN_MORGAN, RUN_PATH, RUN_DESC
from chem.chem_dev import dev_morgan, dev_paths, dev_descriptors


def run_device(address: Int, count: Int) raises:
    var r = ChemRequest.read(address, count)
    var l = r.layout()
    if r.op == RUN_MORGAN:
        dev_morgan(r.graph, l, r.p0, r.p1, r.p2, r.p3, r.dst)
    elif r.op == RUN_PATH:
        dev_paths(r.graph, l, r.p0, r.p1, r.p2, r.p3, r.dst)
    elif r.op == RUN_DESC:
        dev_descriptors(r.graph, l, r.dst)
    else:
        raise Error("RuntimeError: unknown chem request " + String(r.op))

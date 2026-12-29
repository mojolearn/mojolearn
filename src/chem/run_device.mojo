# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""RUN of a chem request on the device column (lane nf-chem, 2026-12-01): operation 0 of the GPU image's typed table `chem_native_api_v1` (chem/native_entry.mojo)
reads the request the door wrote (chem/run.mojo) and runs chem/chem_dev.mojo. Kept apart from chem/run.mojo so the
CPU-only host binding imports no GPU module. Butina and MaxMin: p3 says where the fingerprints lie (CHEM_LENT_*)."""
from chem.run import ChemRequest, RUN_MORGAN, RUN_PATH, RUN_DESC, RUN_BUTINA, RUN_MAXMIN
from chem.run import MORGAN_CHIRAL, MORGAN_REDUNDANT
from chem.chem_dev import dev_morgan, dev_paths, dev_descriptors, dev_butina, dev_maxmin


def run_device(address: Int, count: Int) raises:
    var r = ChemRequest.read(address, count)
    var l = r.layout()
    if r.op == RUN_MORGAN:
        if r.p3 & MORGAN_CHIRAL != 0:
            dev_morgan[True](r.graph, l, r.p0, r.p1, r.p2, r.p3 & MORGAN_REDUNDANT, r.dst)
        else:
            dev_morgan(r.graph, l, r.p0, r.p1, r.p2, r.p3, r.dst)
    elif r.op == RUN_PATH:
        dev_paths(r.graph, l, r.p0, r.p1, r.p2, r.p3, r.dst)
    elif r.op == RUN_DESC:
        dev_descriptors(r.graph, l, r.dst)
    elif r.op == RUN_BUTINA:
        var thresh = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=r.p1)[unsafe_offset=0]
        dev_butina(r.graph, r.m, r.a, r.b, thresh, r.dst, r.p0, r.p3, r.p2)
    elif r.op == RUN_MAXMIN:
        dev_maxmin(r.graph, r.m, r.a, r.b, r.p0, r.p1, r.dst, r.p3)
    else:
        raise Error("RuntimeError: unknown chem request " + String(r.op))

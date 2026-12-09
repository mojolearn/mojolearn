# SPDX-License-Identifier: Apache-2.0
"""NMF's init codes (moved UNCHANGED out of x_decomp/nmf_owner.mojo by sub-lane split-stack-linalg, 2026-12-08;
nmf_owner.mojo imports them back). A LEAF of the linalg stack: the words a construction's admission
(x_decomp/nmf_native_run.mojo, the XDecomp member) reads, with no import of the solver and its kit."""

#: the init codes the caller passes
comptime NMF_INIT_RANDOM = 0
comptime NMF_INIT_NNDSVD = 1
comptime NMF_INIT_NNDSVDA = 2
comptime NMF_INIT_NNDSVDAR = 3
comptime NMF_INIT_GIVEN = 4  # W and H given (init='custom')
comptime NMF_TRANSFORM = 5  # H fixed (transform): W from the solver's start

#: the NMF native table's operation count (moved UNCHANGED out of x_decomp/nmf_native_api.mojo by lane
#: untangle-classical, 2026-12-09, which imports it back): the decomposition rows read it, not the solver
comptime NMF_NATIVE_COUNT = 5

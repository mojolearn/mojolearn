# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of Mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The sparse X of LogisticRegression, LinearSVC and LinearSVR: the core's CSR block (core/member_abi.mojo
MEMBER_CAN_X_CSR), its rows' columns ascending and no place stored twice as every X of that form has them, its arrays in
host memory or in hand-off slots (core/member_csr_x.mojo FORM_CSR). Python-free."""
from core.host_finite_scan import host_finite_status
from core.abi.abi_core import MemberCall
from core.abi.abi_sparse import MEMBER_X_CSR
from core.member_csr_x import csr_in_slots, csr_slot_view
from core.io.io_core import member_handoff_finite
from core.request_words import request_int


@always_inline
def qn_sparse(call: MutPointer[MemberCall, MutUntrackedOrigin]) -> Bool:
    """X is the core's CSR block: `call.x.data` its address, which the QN requests carry as they carry a dense X's
    (glm/logistic_native_api.mojo QnFitRequest.csr). One bit test."""
    return (call[].flags & MEMBER_X_CSR) != 0


def qn_sparse_finite(call: MutPointer[MemberCall, MutUntrackedOrigin]) raises -> Bool:
    """Whether every stored value of the block is finite, tested where the values are: one pass a call given a sparse X."""
    var block = call[].x.data
    if request_int(block, 3) < 1:
        return True
    if csr_in_slots(block):
        return member_handoff_finite(call[].route, csr_slot_view(block))
    return host_finite_status(request_int(block, 2), request_int(block, 3)) == 0

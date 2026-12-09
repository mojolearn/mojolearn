# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The portfolio binding's typed operations table ("mojolearn.portfolio.v1"), host image (lane nf-portfolio-rsf, 2026-12-01):
portfolio/native.mojo's operations, words and checks (`portfolio_native_words`, shared), each run on the host column
(portfolio/host/host.mojo). HOST ONLY: no GPU import. Its slot name
differs from the device table's, so a process holding both images (device="cpu" beside a GPU set) keeps one table
per image."""
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_words, native_descriptor_report
from core.shared_slot import SharedSlot
from checks.numerics import GLOBAL_NUMERIC_MODE
from portfolio.words import (
    PORTFOLIO_NATIVE_ABI_NAME, PORTFOLIO_NATIVE_MAX_FLOATS, PF_OP_NUMERIC_MODE, PF_OP_QP, portfolio_native_words,
)
from portfolio.host.host import portfolio_qp_host, portfolio_rp_host, portfolio_cvar_host
from portfolio.words import PF_OP_CVAR


def portfolio_native_operation(op: Int, a: List[Int], p: List[Int], f: List[Float64]) raises -> Int:
    if op == PF_OP_NUMERIC_MODE:
        if len(a) != 0 or len(p) != 0 or len(f) != 0:
            raise Error("portfolio native ABI: metadata takes no descriptors")
        return GLOBAL_NUMERIC_MODE
    portfolio_native_words(op, a, p, f)
    if op == PF_OP_QP:
        portfolio_qp_host(a, p, f)
    elif op == PF_OP_CVAR:
        portfolio_cvar_host(a, p, f)
    else:
        portfolio_rp_host(a, p, f)  # PF_OP_RISK_PARITY (portfolio_native_words refused every other code)
    return 0


def portfolio_native_v1(op: Int, aa: Int, na: Int, pp: Int, np: Int, ff: Int, nf: Int,
                       result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        if result == 0:
            raise Error("portfolio native ABI: null result")
        if nf < 0 or nf > PORTFOLIO_NATIVE_MAX_FLOATS or (nf > 0 and ff == 0):
            raise Error("portfolio native ABI: null or invalid scalar span")
        var a = native_descriptor_words(aa, na)
        var p = native_descriptor_words(pp, np)
        var f = List[Float64]()
        if nf > 0:
            var fp = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=ff)
            for i in range(nf):  # small-loop(at most PORTFOLIO_NATIVE_MAX_FLOATS validated scalar words of one call)
                f.append(fp[i])
        MutPointer[Int, MutUntrackedOrigin](unsafe_from_address=result)[0] = portfolio_native_operation(op, a, p, f)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct PortfolioNativeTable(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(PORTFOLIO_NATIVE_ABI_NAME)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(portfolio_native_v1)


comptime PORTFOLIO_NATIVE_TABLE = SharedSlot[PortfolioNativeTable, ("MojolearnPortfolioHostNativeTableIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnPortfolioHostNativeTableFastV1")]

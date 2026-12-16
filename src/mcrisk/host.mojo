# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""The CPU host binding's Monte Carlo pricing and risk table (`mcrisk_native_api_v1`, mcrisk/api.mojo; lane
nf-montecarlo): every operation on mcrisk/host_run.mojo (and its later files), the same unit bodies the device table
runs. No DeviceContext, no launch."""
from core.shared_slot import SharedSlot
from core.native_descriptor_abi import NativeDescriptorCall, NativeDescriptorError
from core.native_descriptor_call import native_descriptor_report
from checks.numerics import GLOBAL_NUMERIC_MODE
from mcrisk.api import (
    MC_ABI, MC_MODE, MC_BS, MC_IV, MC_SDE, MC_PRICE, MC_AMERICAN, MC_VAR, MC_MCVAR, MC_STRESS, MC_COPULA,
)
from mcrisk.dispatch import mcrisk_check, mcrisk_answer
from mcrisk.host_run import (
    mcrisk_bs_host, mcrisk_iv_host, mcrisk_sde_host, mcrisk_price_host, mcrisk_american_host,
    mcrisk_var_host, mcrisk_mcvar_host, mcrisk_stress_host, mcrisk_copula_host,
)


def mcrisk_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    try:
        mcrisk_check(operation, aa, na, pp, np, ff, nf, result)
        if operation == MC_MODE:
            mcrisk_answer(result, Int(GLOBAL_NUMERIC_MODE))
            return 0
        if operation == MC_BS:
            mcrisk_bs_host(aa, pp)
        elif operation == MC_IV:
            mcrisk_iv_host(aa, pp, ff)
        elif operation == MC_SDE:
            mcrisk_sde_host(aa, pp, ff)
        elif operation == MC_PRICE:
            mcrisk_price_host(aa, pp, ff)
        elif operation == MC_AMERICAN:
            mcrisk_american_host(aa, pp, ff)
        elif operation == MC_VAR:
            mcrisk_var_host(aa, pp)
        elif operation == MC_MCVAR:
            mcrisk_answer(result, mcrisk_mcvar_host(aa, pp, ff))
            return 0
        elif operation == MC_STRESS:
            mcrisk_stress_host(aa, pp)
        elif operation == MC_COPULA:
            mcrisk_answer(result, mcrisk_copula_host(aa, pp))
            return 0
        else:
            raise Error("mcrisk ABI: operation not built in this binding")
        mcrisk_answer(result, -1)
        return 0
    except problem:
        native_descriptor_report(problem, context, sink)
        return 1


struct McriskHostAPI(Defaultable, Movable):
    var name: String
    var entries: List[NativeDescriptorCall]

    def __init__(out self):
        self.name = String(MC_ABI)
        self.entries = List[NativeDescriptorCall]()
        self.entries.append(mcrisk_host_v1)


comptime MCRISK_HOST_API = SharedSlot[McriskHostAPI,
    ("MojolearnMcriskHostIdenticalV1" if GLOBAL_NUMERIC_MODE == 1 else "MojolearnMcriskHostFastV1")]

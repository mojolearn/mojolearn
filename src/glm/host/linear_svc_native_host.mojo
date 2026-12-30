# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""Original per-class host QN solver behind typed LinearSVC requests."""
from core.native_descriptor_abi import NativeDescriptorError
from glm.linear_svc_native_api import (
    LinearSvcFitRequest, LinearSvcFitState,
    LinearSvcOvrKernels, linear_svc_fit_separate, linear_svc_dispatch,
)
from glm.host.logistic_native_host import QnHostKernels


struct LinearSvcHostKernels(LinearSvcOvrKernels):
    @staticmethod
    def fit(r: LinearSvcFitRequest, mut state: LinearSvcFitState) raises:
        linear_svc_fit_separate[QnHostKernels](r, state)


def linear_svc_host_v1(operation: Int, aa: Int, na: Int, pp: Int, np: Int,
    ff: Int, nf: Int, result: Int, context: Int, sink: NativeDescriptorError) abi("C") -> Int:
    return linear_svc_dispatch[QnHostKernels, LinearSvcHostKernels](
        operation, aa, na, pp, np, ff, nf, result, context, sink)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Which instantiation a public call runs (lane nlme-light-1): the width and the objective variant, read once per
public call from the request's spec words. The tests the columns made before (lanes pmx-gaps-1, pmx-gaps-2: `_three`,
`_ext`, `_ext_records`, moved here unchanged) plus the method word the backends read at construction (lane nlme-2),
so every column (nlme/host_column.mojo, nlme/device_column.mojo, the routes of nlme/route_*.mojo) picks the same
one. Typed Mojo only, no allocation."""
from nlme.layout import SP_METHOD, SP_MODEL, MK3, model_width, SP_EXT, SP_ALAG_K, SP_F_K, METHOD_LAPLACE
from nlme.records import NlmeRecords, nlme_dose_param_check
from nlme.fit import NlmeRequest


@always_inline
def nlme_three(req: NlmeRequest) -> Bool:
    """The three-compartment width MK3 (nlme/layout.mojo `model_width`)."""
    return model_width(Int(req.spec[SP_MODEL])) == MK3


@always_inline
def nlme_ext(req: NlmeRequest) -> Bool:
    """Lane pmx-gaps-2: the extended width MKX (nlme/layout.mojo SP_EXT), tested once per public call."""
    return req.spec[SP_EXT] != Int32(0)


@always_inline
def nlme_laplace(req: NlmeRequest) -> Bool:
    """The Laplace objective (METHOD_LAPLACE): the word the backends read once at construction (lane nlme-2)."""
    return Int(req.spec[SP_METHOD]) == METHOD_LAPLACE


def nlme_ext_records(rec: NlmeRecords, req: NlmeRequest) raises:
    """The extended width's admission (ALAG1 / F1: boluses into CMT 1 only)."""
    if Int(req.spec[SP_ALAG_K]) >= 0 or Int(req.spec[SP_F_K]) >= 0:
        nlme_dose_param_check(rec)

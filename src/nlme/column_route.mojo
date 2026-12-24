# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""Which instantiation a public call runs (lane nlme-light-1): the width and the objective variant, read once per
public call from the request's spec words. The tests the columns made before (lanes pmx-gaps-1, pmx-gaps-2: `_three`,
`_ext`, `_ext_records`, moved here unchanged) plus the method word the backends read at construction (lane nlme-2),
so every column (nlme/host_column.mojo, nlme/device_column.mojo, the routes of nlme/route_*.mojo) picks the same
one. Typed Mojo only, no allocation."""
from nlme.layout import SP_METHOD, SP_MODEL, MK3, model_width, SP_EXT, SP_ALAG_K, SP_R_K, SP_D_K, METHOD_LAPLACE
from nlme.records import NlmeRecords, nlme_dose_param_check, nlme_rate_param_check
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


def nlme_rate_records(rec: NlmeRecords, req: NlmeRequest) raises:
    """Lane w802, every public call at every width: the records whose RATE is the model's rate (-1) or duration (-2)
    against the model's R1 and D1 (nlme/records.mojo `nlme_rate_param_check`: two words of the admitted records and
    two spec words, no pass over the records)."""
    nlme_rate_param_check(rec, Int(req.spec[SP_R_K]) >= 0, Int(req.spec[SP_D_K]) >= 0)


def nlme_ext_records(rec: NlmeRecords, req: NlmeRequest) raises:
    """The extended width's admission: with ALAG1 estimated, no SS 2 dose into CMT 1 (nlme/records.mojo
    `nlme_dose_param_check`; lane w802: the estimated F1 alone makes no pass over the records any more)."""
    if Int(req.spec[SP_ALAG_K]) >= 0:
        nlme_dose_param_check(rec)

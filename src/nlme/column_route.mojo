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


def nlme_records_x(rec: NlmeRecords, req: NlmeRequest) raises -> Bool:
    """`nlme_dose_x`'s answer from the words the build of the records noted, on the host or on the device
    (nlme/records_device.mojo), with their refusal: every part of it but the extended width's doses into CMT 1."""
    nlme_rate_param_check(rec, Int(req.spec[SP_R_K]) >= 0, Int(req.spec[SP_D_K]) >= 0)
    return rec.rate_r >= 0 or rec.rate_d >= 0 or rec.steady >= 0 or rec.trains


def nlme_dose_x(rec: NlmeRecords, req: NlmeRequest) raises -> Bool:
    """Lane w802, every public call at every width: THE PASS VARIANT this call runs (nlme/pk.mojo `HdWords`), decided
    here once from the admitted records and the request, with the admission that goes with it.

    First the records whose RATE is the model's rate (-1) or duration (-2) against the model's R1 and D1
    (nlme/records.mojo `nlme_rate_param_check`: two words of the admitted records and two spec words). Then True,
    the X variant, where the call has what the estimators did not serve before the lane:
      - a dose with a modelled rate or duration, or a steady-state infusion record (words `nlme_records` noted);
      - a steady-state regimen whose earlier infusions overflow the dosing queue one by one (`NlmeRecords.trains`);
      - at the extended width (a dose parameter is estimated), an infusion or a steady-state dose into CMT 1
        (nlme/records.mojo `nlme_dose_param_check`: the one pass over the records such a fit made before the lane,
        which refused them; with ALAG1 estimated it still refuses an SS 2 dose into CMT 1).
    Every other call, which is every call served before the lane, answers False and runs the instantiation it ran
    then."""
    var x = nlme_records_x(rec, req)
    if nlme_ext(req):
        x = nlme_dose_param_check(rec, Int(req.spec[SP_ALAG_K]) >= 0) or x
    return x

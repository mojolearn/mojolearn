# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DIGEST'S AND THE VERIFY'S CALLS INTO FAMILY CODE, SINGLE LIBRARY (audit verify-parts, 2026-12-09; lane
untangle-front's OWED items 3 and 4: shared code never imports a family). Each an @always_inline direct call: the same
module edges and cost as the imports they replace. A split build stages capi/split/front/core/seam_verify.mojo over
this file (tools/ops/capi_units.json front.overlay), which asks the unit holding each (core/seam_ids_verify.mojo: the
steps the prep unit since lane seams, the socket the meta unit).
  seam_meta_iterimp_steps   x_prep/meta_iterimp_owner.mojo `meta_iterimp_steps`: once per digest of a fitted
                            IterativeImputer state (core/member_digest.mojo `_iterimp_steps`), never per step
  seam_cross_socket_open    training/cross_vendor_socket_run.mojo `cross_socket_open`: once per loopback peer knock of a
                            cross-vendor verify lane (core/verify_run.mojo `_peer_knock`)
  seam_meta_iterimp_nested_plan  x_prep/meta_iterimp_owner.mojo `meta_iterimp_nested_plan` (lane iterimp-save,
                            2026-12-10): once per loaded IterativeImputer with step states (core/member_meta_archive.mojo
                            `_load_member`); the save reads its steps through `seam_meta_iterimp_steps`
  seam_verify_lend          sequence/verify_lend_run.mojo `verify_lend` (lane w703a): once to make and once to free
                            each device array a verify lane hands to a call (core/verify_run.mojo `_LentArrays`), once
                            more to read back one the lane judges after the call wrote it (lane w703b); a
                            split build asks the evidence unit"""
from core.abi.abi_core import MemberPlan
from core.meta_iterimp_words import MetaIterImpSteps
from x_prep.meta_iterimp_owner import meta_iterimp_steps, meta_iterimp_nested_plan
from training.cross_vendor_socket_run import cross_socket_open
from sequence.verify_lend_run import verify_lend


@always_inline
def seam_meta_iterimp_steps(state: Int) raises -> MetaIterImpSteps:
    return meta_iterimp_steps(state)


@always_inline
def seam_meta_iterimp_nested_plan(state: Int) raises -> MemberPlan:
    return meta_iterimp_nested_plan(state)


@always_inline
def seam_cross_socket_open(host: String, port: Int, timeout: Float64, listening: Bool) raises -> Int:
    return cross_socket_open(host, port, timeout, listening)


@always_inline
def seam_verify_lend(source: Int, n: Int, handle: Int, how: Int, lent: MutPointer[Int, MutUntrackedOrigin]) raises:
    verify_lend(source, n, handle, how, lent)

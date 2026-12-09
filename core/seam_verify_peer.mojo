# SPDX-License-Identifier: Apache-2.0
"""THE VERIFY'S LOOPBACK PEER SEAM (sub-lane split-verify, 2026-12-08): the address of a CrossVendor Coordinator's
bound-port word, which core/verify_run.mojo `_peer_port` polls while the lane's call starts listening (Worker's lane: a
Coordinator's run and a Worker's run in two host tasks). In the single library the direct call, inlined (the same
statements core/core_verify.mojo ran before). A split build stages capi/split/front/core/seam_verify_peer.mojo over
this file: the word's address asked of the CrossVendor family's unit (core/split_verify.mojo
SEAM_VERIFY_PEER_PORT_WORD), so core/verify_run.mojo, compiled into every unit, imports no family. Once per loopback
lane run; the polls read the word itself."""
from core.cross_vendor_member import cross_vendor_slot


@always_inline
def seam_cross_vendor_port_word(server: Int) raises -> Int:
    """The address of the Coordinator `server`'s (its CROSS_VENDOR handle's) bound-port word: its slot is heap-held,
    so the address never moves while the slot lives."""
    var slot = cross_vendor_slot(server, False)
    return Int(UnsafePointer(to=slot[].bound_port))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""SEAM IDS of the verify's and the digest's calls into the meta unit (audit verify-parts, 2026-12-09; lane
untangle-front's OWED items 3 and 4; ids from 450: 400-449 are other lanes'). Both forms of core/seam_verify.mojo and
capi/split/unit_meta.mojo import it. Words only: no import."""

#: core/seam_verify.mojo `seam_meta_iterimp_steps`: addresses [answer MetaIterImpSteps]; ints [state].
comptime SEAM_META_ITERIMP_STEPS = 450
#: core/seam_verify.mojo `seam_cross_socket_open`: addresses [host String, timeout Float64, answer Int]; ints [port,
#: listening 0 / 1].
comptime SEAM_CROSS_SOCKET_OPEN = 451
#: core/seam_verify.mojo `seam_meta_iterimp_nested_plan` (lane iterimp-save): addresses [answer MemberPlan]; ints
#: [state].
comptime SEAM_META_ITERIMP_NESTED_PLAN = 452
#: core/seam_verify.mojo `seam_verify_lend` (lane w703a; answered by the evidence unit): addresses [answer Int[4]]; ints
#: [source address, n, handle, how] (handle 0: made from the source; source 0: freed; both given: read back into it; lane
#: w1043: `how` one of VERIFY_LEND_*).
comptime SEAM_VERIFY_LEND = 453
#: how a lent vector is written: copied from the host; by a kernel on the library's stream, then synchronized; by a kernel on
#: a second stream, behind a delay and not waited for
comptime VERIFY_LEND_COPY = 0
comptime VERIFY_LEND_KERNEL = 1
comptime VERIFY_LEND_LATE = 2
#: the words at a device address another owner holds read into the source; whether a vector's second stream has run
comptime VERIFY_LEND_READ_AT = 3
comptime VERIFY_LEND_DONE = 4

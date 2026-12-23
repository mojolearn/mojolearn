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
#: core/seam_verify.mojo `seam_verify_lend` (lane w703a; answered by the evidence unit): addresses [answer Int[3]]; ints
#: [source address, n, handle] (handle 0: made from the source; source 0: freed; both given: read back into it).
comptime SEAM_VERIFY_LEND = 453

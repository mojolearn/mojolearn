# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""A FIT NOTICE CODE, a leaf (core/member_notices.mojo "A NEW CODE IS A LEAF"; lane w802, 2026-12-23). No import, no
state: one constant, imported by its producer (nlme/fit_entry.mojo `_pack`) and by core/member_notice_text.mojo (its
category and words) only."""

#: A NonlinearMixedEffects fit whose search tried a point at which a subject's infusions overlapped beyond what the
#: dosing engine's queue holds (pkpd/engine.mojo PK_ERR_QUEUE: the modelled duration D1 or rate R1, or the
#: bioavailability F1, made each infusion of an ADDL series last more than 32 dosing intervals). The point was
#: rejected as every point whose objective is not finite is (nlme/driver.mojo: a rejected trial); this notice, one
#: per fit, says so with the subject, so the cause is never a bare NaN. A UserWarning. a: the subject's ID (the
#: first such subject, in ID order, of the first such point); b unused.
comptime MEMBER_NOTICE_NLME_QUEUE = 51

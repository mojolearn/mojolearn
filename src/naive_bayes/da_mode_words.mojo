# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE DISCRIMINANT IMAGE'S MODE WORDS (lane untangle3, 2026-12-09: SPLIT out of naive_bayes/discriminant_member.mojo
with their statements unchanged; that module imports them back; untangle2-meta-RESULT OWED O8, stats -> kernel). The
covariance family's run (covariance/run.mojo) lays out its programs with the same three compile-time words, so it names
this leaf, not the Discriminant member. Words only (compile-time); imports checks/ and x_prep leaves. No state."""
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_IDENTICAL
from x_prep.blocked import IDN_STATS_BLOCKED, IDN_CLASS_ONEPASS
from x_prep.fam2 import IDN_WDRAW, IDN_PERM_DRAW, IDN_WPICK, IDN_PARTIAL_CODES, IDN_LABEL_INV
from x_prep.gram_blocked import IDN_GRAM_BLOCKED, IDN_GRAM_ROWS

# THE IMAGE'S MODE WORDS, from this binary's compile-time switches (lane fam2-b, 2026-12-06; afam1-b need N30):
# the values the Python door packed as NEW words 7-9 from the x_prep image's exports
# (bindings/member_discriminant_boundary_door.mojo:145-147 `cls_da_mode`: `x_prep_idn_fam` bits 1 / 2 and
# `x_prep_idn_fam2` whole, 0 unless the mode is identical, prep_classify_common_door.mojo:168-175 `_bits`). This
# member is compiled into the same binary as those switches (the x_prep images publish it; the C library names it),
# so a Python fit and a C fit on one column lay out the same programs: same bits by construction. The C schema
# packs no value for words 7-9 (0: the serial statistics fold where Python's identical fit is blocked). The door's
# `mode` is the ANSWERED process mode (bindings/mojolearn/_backend.py `select` / `set_default`: a `fast` that the
# identical set answers is stored as 'identical'), so the door never packed 0 beside identical kernels: Python
# bits are unchanged on every column and mode (audit afam2-b).
# Words 7-9 are no longer read (the door still writes them: its removal is the Python pass's, AGENTS.md "The order").
comptime _DA_IDENTICAL = GLOBAL_NUMERIC_MODE == NUMERIC_IDENTICAL
comptime DA_MODE_STATS_BLOCKED = _DA_IDENTICAL and IDN_STATS_BLOCKED
comptime DA_MODE_CLASS_ONEPASS = _DA_IDENTICAL and IDN_CLASS_ONEPASS
comptime DA_MODE_GRAM = (
    ((1 if IDN_WDRAW else 0) | (2 if IDN_PERM_DRAW else 0) | (4 if IDN_WPICK else 0)
     | (8 if IDN_PARTIAL_CODES else 0) | (16 if IDN_GRAM_BLOCKED else 0)
     | (64 if IDN_LABEL_INV else 0) | (IDN_GRAM_ROWS << 16)) if _DA_IDENTICAL else 0
)

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE WORDS AN X_PREP IMAGE PUBLISHES TO ITS DOORS, ONCE (lane afam2-f, 2026-12-06): the compile-time switches and
binding words the Python x_prep images (bindings/_mojolearn_x_prep.mojo, bindings/_mojolearn_x_prep_host.mojo)
register as probes (`x_prep_fast_unique`, `x_prep_spline_fused`, `x_prep_target_scratch`, `x_prep_idn_fam`,
`x_prep_cls2_cat`, `x_prep_c08_routes`) and that the C library's Prep / Select route words
(core/member_route_rows_fam2f.mojo `fam2f_route_words`) read for the same column and mode. ONE body each, so a C
fit packs what a Python fit on the same column packs and the two cannot drift.

Each value is the image's own; WHETHER an image publishes it is the image's column (the host image publishes none
of the fast-only probes and no PT flags; every GPU image publishes them under the same switch). The Python images
still hold their own copies until the Python pass imports these (afam2-f-RESULT.md "bindings/ edits").

  X_PREP_FAST_UNIQUE      the encoders' chunked run scan on the FAST tier on Apple (`x_prep_fast_unique`; measured
                          records and tombstone beside the binding's old copy, bindings/_mojolearn_x_prep.mojo:190)
  SPLINE_FAST_FUSED       SplineTransformer's fused fit / fit_transform program, FAST + Apple (`x_prep_spline_fused`;
                          bindings/_mojolearn_x_prep.mojo:204)
  X_PREP_TARGET_SCRATCH   TargetEncoder's codes in device scratch, FAST + Apple, -D MOJOLEARN_TARGET_SCRATCH_OFF
                          reverts (`x_prep_target_scratch`; bindings/_mojolearn_x_prep.mojo:390)
  X_PREP_IDN_FAM_PUBLISHED  the condition under which both images register `x_prep_idn_fam`,
                          `x_prep_classical_shared` and `x_prep_c08_routes`
  X_PREP_IDN_FAM          `x_prep_idn_fam`: 1 IDN_STATS_BLOCKED, 2 IDN_CLASS_ONEPASS, 4 IDN_SELECT_BLOCKED,
                          8 IDN_PT_BLOCKED, 16 IDN_RR_EIGH
  X_PREP_C08_ROUTES       `x_prep_c08_routes`: 1 TargetEncoder fit codes (2 and 4 retired)
  X_PREP_CLS2_CAT         `x_prep_cls2_cat` (registered under CAT_CLS2_PACK): 1 PACK, 2 PRESENT

Compile-time constants only: nothing runs, nothing is allocated; an image or a library that imports this file pays
nothing at run time.
"""
from std.sys.compile import is_defined
from checks.numerics import GLOBAL_NUMERIC_MODE, NUMERIC_FAST
from core.accelerator_target import TARGET_HAS_APPLE_GPU
from core.classical_identical_controls.shared_controls import C08_TARGET_CODES
from x_prep.blocked import IDN_STATS_BLOCKED, IDN_CLASS_ONEPASS
from x_prep.select_blocked import IDN_SELECT_BLOCKED
from x_prep.pt_blocked import IDN_PT_BLOCKED
from x_prep.host.rr_eigh_host import IDN_RR_EIGH
from x_prep.cat_cls2 import CAT_CLS2_PACK, CAT_CLS2_PRESENT

#: The encoders' category fit takes the chunked per-column run scan on the FAST tier on Apple.
comptime X_PREP_FAST_UNIQUE = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
#: SplineTransformer's fused program on the FAST tier on Apple.
comptime SPLINE_FAST_FUSED = GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU
#: TargetEncoder's codes kept in device scratch on the FAST tier on Apple (default; _OFF reverts).
comptime X_PREP_TARGET_SCRATCH = (
    GLOBAL_NUMERIC_MODE == NUMERIC_FAST and TARGET_HAS_APPLE_GPU and not is_defined["MOJOLEARN_TARGET_SCRATCH_OFF"]()
)
#: Any family switch on: both images register x_prep_idn_fam, x_prep_classical_shared and x_prep_c08_routes.
comptime X_PREP_IDN_FAM_PUBLISHED = (
    IDN_STATS_BLOCKED or IDN_CLASS_ONEPASS or IDN_SELECT_BLOCKED or IDN_PT_BLOCKED or IDN_RR_EIGH
)
#: The bits of `x_prep_idn_fam` (registered only under X_PREP_IDN_FAM_PUBLISHED).
comptime X_PREP_IDN_FAM = (
    (1 if IDN_STATS_BLOCKED else 0) | (2 if IDN_CLASS_ONEPASS else 0) | (4 if IDN_SELECT_BLOCKED else 0)
    | (8 if IDN_PT_BLOCKED else 0) | (16 if IDN_RR_EIGH else 0)
)
#: The word of `x_prep_c08_routes` (registered only under X_PREP_IDN_FAM_PUBLISHED).
comptime X_PREP_C08_ROUTES = 1 if C08_TARGET_CODES else 0
#: The word of `x_prep_cls2_cat` (registered only under CAT_CLS2_PACK).
comptime X_PREP_CLS2_CAT = 1 | (2 if CAT_CLS2_PRESENT else 0)

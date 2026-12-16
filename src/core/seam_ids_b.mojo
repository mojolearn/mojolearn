# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEAM IDS OF LANE split-seams-b (2026-12-08; range 60-99, core/split_unit.mojo SPLIT_OP_SEAM): the front's calls
into a family unit that this lane cut. The front's split forms (capi/split/front/core/seam_*.mojo) send them; the unit
roots answer them (capi/split/unit_<unit>.mojo `_seam`). Words only."""

#: a model file's members of a fitted state (core/seam_archive.mojo `seam_archive_save`): addresses [plan, record, the
#: caller's List[NativeArchiveMember]], ints [seam, state]. Once per model save.
comptime SEAM_ARCHIVE_SAVE = 60
#: a model file's load body (core/seam_archive.mojo `seam_archive_load`): addresses [members, tag, saved, the caller's
#: ArchiveLoad], ints [seam, schema index]. Once per model load.
comptime SEAM_ARCHIVE_LOAD = 61

# THE HOST ADMISSION OF A FAMILY'S ARGUMENTS (core/seam_admit.mojo; core/member_host_surface.mojo asks the family's unit
# only for the families whose old branch called family code). Once per public call each, never per row.
#: addresses [x, est, the caller's Int (1: the family's rule ran; 0: the caller makes the generic empty-X test)],
#: ints [seam, family, kind, operation]
comptime SEAM_ADMIT_SHAPE = 62
#: addresses [x, y, weights, est], ints [seam, family, kind, kind_mask, operation, classes, x_deferred]
comptime SEAM_ADMIT_VALUE = 63
#: addresses [x, est, settings], ints [seam, family, kind, operation, precomputed, mode, fitted_n]
comptime SEAM_ADMIT_SETTINGS = 64
#: addresses [x, y, est, settings], ints [seam, family, kind, kind_mask, operation]
comptime SEAM_ADMIT_AFTER_XY = 65
#: addresses [weights], ints [seam, family, kind, rows]
comptime SEAM_ADMIT_WEIGHTS = 66
#: addresses [plan, the caller's Int (0 / 1)], ints [seam, operation]
comptime SEAM_X_DEFERRED = 67
#: addresses [plan, the caller's List[Int]], ints [seam, state, kind]
comptime SEAM_HOST_SHAPE = 68

#: NonlinearMixedEffects.from_nmtran's named values (core/seam_state.mojo, the stats unit): addresses [e, keys, values,
#: the caller's names, the caller's settings, the caller's Int (1: recorded)], ints [seam]. Once per from_nmtran.
comptime SEAM_NMTRAN_VALUES = 69
#: HostForest / HostForest.from_file / HostGBDT.from_file by name (core/seam_host_forest.mojo, the trees unit):
#: addresses [e, keys, values, the caller's MemberNamed], ints [seam, schema index]. Once per such construction.
comptime SEAM_HOST_FOREST_NEW = 70
#: a fingerprint KernelSvm's X shape (core/seam_admit.mojo `seam_ksvm_fp_admit_shape`, the kernel unit): addresses
#: [x, est], ints [seam]. Once per public call of such a state.
comptime SEAM_KSVM_FP_SHAPE = 71
#: a fingerprint KernelSvm fit's admission (`seam_ksvm_fp_admit_fit`): addresses [plan, settings, x, est, the caller's
#: Int (the FIT flags)], ints [seam]. Once per such fit.
comptime SEAM_KSVM_FP_FIT = 72
#: a splitter state's spec (core/seam_split.mojo `seam_split_spec_of_handle`, the meta unit: SPLIT's): addresses [the
#: caller's MselSplitSpec], ints [seam, handle]. Once per construction / set_params of a state whose cv is a splitter.
comptime SEAM_SPLIT_SPEC = 73
#: (74, a SEQUENCE classifier's valid-step classes, is free: the core reads the valid steps' labels itself,
#: core/member_sequence_steps.mojo `sequence_step_labels`)
#: a SEQUENCE score's step weights (core/seam_seq_steps.mojo, the unit holding SEQUENCE): addresses [lengths, the
#: caller's List[Float32]], ints [seam, n, steps, sw, sw_steps]. Once per such score.
comptime SEAM_SEQ_STEP_WEIGHTS = 75

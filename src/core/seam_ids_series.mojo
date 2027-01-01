# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE SEAM IDS OF LANE w860 (2026-12-25), in its range 760-769 (750-759 is lane w822's, core/seam_ids_tails.mojo): what the
units cut out of the series, stats, optimize and prep units ask of one another under core/split_unit.mojo SPLIT_OP_SEAM. A leaf:
no imports, so each single form, its split form and the answering unit root read the same words. Words only. Each is one call per
answered array or run of a public call, per plan or per process; none stands in a loop over elements."""

# ---- core/seam_special_groups.mojo: a kernel of the elementwise special functions that runs in a family's group
# (core/special_group_run.mojo `special_group_run`), asked by core/special_elem_entry.mojo `_run`; answered by the unit
# specialmore (groups 1 .. SPECIAL_GROUPS_LATER - 1) and the unit speciallast (the rest), on every column.
#: addresses [the caller's SpecialCall (core/special_elem_call.mojo), the caller's List[Int] of the second, third and fourth
#: results' addresses]; ints after the id [the first result's address, the word of the caller's `out` (0: not device memory)];
#: no answer word.
comptime SEAM_SPECIAL_GROUP = 760

#: the first group (core/special_elem_eval.mojo `sx_group`) of the unit speciallast: lane w766's families are below it (the
#: elliptic integrals .. Mathieu's, the spheroidal and the parabolic cylinder functions), lane w792's from it on (the
#: functions of a complex argument, the zeros and sequences, the inverses in a parameter, the noncentral distributions)
comptime SPECIAL_GROUPS_LATER = 13

# ---- image/seam_ndi.mojo: a rank filter's program (image/ndi_ranked_run.mojo), asked by scipy.signal's order_filter, medfilt
# and medfilt2d (signal/samples_fn_entry.mojo) once a call; answered by the image unit on every column.
#: addresses [the caller's array, its NdiProgram (image/ndi_program.mojo), the answer's array] (host); ints after the id
#: [1 float32 words / 0 float64 words], [1 the two arrays are device memory / 0 host memory]; no answer word.
comptime SEAM_NDI_RANKED = 761

# ---- optimize/seam_inner.mojo: what the optsearch unit (scipy.optimize's older names, root finding and global searches) asks of
# the optimize unit, on every column.
#: this column's optimize operation table, once per function plan. addresses [the caller's Int, assigned the table's code
#: address]; no ints after the id; no answer word.
comptime SEAM_OPTIMIZE_TABLE = 762
#: one minimize, minimize_scalar or least_squares run for another function (optimize/inner_run.mojo), once per public call.
#: addresses [the request's addresses (Int words), its ints (Int words), its floats (float64 words), the caller's Int (assigned
#: the RESULT handle)]; ints after the id [the operation]; no answer word.
comptime SEAM_OPTIMIZE_INNER = 763

# ---- statespace/seam_host_run.mojo: a state-space request's run on the host (statespace/host_run.mojo), asked by
# statespace/host.mojo `ss_run_host` once a request; answered by the units kalman (dimension buckets 4 and 8), kalmanwide (16, the
# filters) and kalmanfit (16, the structural models), on the CPU column (a GPU column runs statespace/device.mojo).
#: addresses [the caller's KalmanRequest (statespace/request.mojo)]; no ints after the id; no answer word.
comptime SEAM_STATESPACE_HOST = 764

# ---- x_prep/host/seam_stages.mojo: the prep programs' host stages of a range of op words (the files x_prep/host/stages.mojo
# names), asked by x_prep/host/program.mojo and x_prep/host/seam_ks_tail.mojo once per range per process; answered by the units
# stagebase .. stagelast and stagefunctions (core/host_stage_ranges.mojo) on every column.
#: addresses [the caller's Int64 words, one an op word from 0: the unit stores the code address of each stage it holds]; ints
#: after the id [the number of those words]; no answer word.
comptime SEAM_HOST_STAGES = 765

# ---- x_prep/seam_launch.mojo (lane w956, 2026-12-27): the prep programs' stage kernels of a range of op words on a GPU column
# (x_prep/launch_base.mojo `base_device_launch` and its siblings'), asked by x_prep/device.mojo and x_prep/seam_ks_tail.mojo once
# per range per process; answered by the units launchbase .. launchcensored, launchfunctions, launchcensoredmaps and
# launchcensoredlast (core/device_launch_ranges.mojo) on a GPU column; a CPU column's hold nothing and are never asked.
#: addresses [the caller's Int64 words, one an op word from 0: the unit stores the code address of each launch it holds]; ints
#: after the id [the number of those words]; no answer word.
comptime SEAM_DEVICE_LAUNCHES = 766

# ---- x_prep/seam_law_fit.mojo (lane w961a, 2026-12-27): a distribution's own maximum-likelihood fit for goodness_of_fit
# (x_prep/stats_goodness_entry.mojo), once per call that fits its data; answered by the unit statfit
# (x_prep/stats_fit_entry.mojo `law_fit_row`) on every column.
#: addresses [the float32 sample, one int: the bits of the held words, then of the fitted ones, the parameter row's six float64
#: words]; ints after the id [the distribution's code, the sample's length]; no answer word.
comptime SEAM_LAW_FIT = 767

# ---- optimize/seam_lp64.mojo and optimize/host/seam_lp64.mojo (lane w1434, 2027-01-01): one run of linprog's or milp's float64
# operations, asked by the optimize unit's table and its transport problems once per table call; answered by the unit linprog on
# every column.
#: addresses [the operation's own (optimize/words.mojo)]; ints after the id [the operation, the count of its
#: plan words, those words, the bits of each of its float64 settings]; no answer word.
comptime SEAM_OPTIMIZE_LP64 = 768

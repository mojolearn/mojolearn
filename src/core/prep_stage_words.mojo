# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE OP WORDS OF THE STATISTICS' STAGES, STATED ONCE (audit w956a, 2026-12-27): where each family's run of words begins in the
stage table of the prep programs, and how many words it has. The ranges stand one behind the other: the tests', the measures',
the k-sample tests' with a row a law, the fits', FunctionTransformer's special functions', twelve runs of the summary
statistics, the censored fits', and the laws' logarithms of both tails.

WHY A LEAF. Each family's file took its first word from the file of the family before it, so the twelfth compiled the eleven
others and, through them, every law of core/contin_laws.mojo; and the runner's cuts (core/device_launch_ranges.mojo) could only
be numbers written by hand. A family's file now reads its first word here and imports another family's file for a body it calls,
never for a number. An edit of a unit's body changes nothing here; a word added to a family changes its count, which moves every
range behind it, as it always did.

HELD EQUAL to the families' own counts at compile time, in words, where the families' units are dispatched
(x_prep/stats_tests.mojo `run_tests_unit`, x_prep/units_rows.mojo, x_prep/units_functions.mojo, x_prep/units_censored.mojo,
x_prep/stats_units_fits.mojo and x_prep/stats_units_sums.mojo): a count that moves stops the build of the units that hold it. No
imports, no state."""

#: the tests' (x_prep/stats_tests.mojo), the first of the range
comptime ST_BASE = 500
comptime ST_TESTS_N = 30
#: the measures' (x_prep/stats_measures.mojo SM_BASE, SM_N): 530
comptime SM_FIRST = ST_BASE + ST_TESTS_N
comptime SM_WORDS = 38
#: the k-sample, goodness-of-fit, normality and exact tests' (x_prep/stats_ktests.mojo SK_BASE): 568
comptime SK_FIRST = SM_FIRST + SM_WORDS
comptime SK_TESTS_WORDS = 41
#: the one-sample rows, a word a law code of core/law_codes.mojo (x_prep/stats_rows.mojo; x_prep/stats_ktests.mojo SK_DIST): 609
comptime SK_ROWS = SK_FIRST + SK_TESTS_WORDS
#: the law codes' room (ST_DIST_ROOM of core/law_codes.mojo; lane w1434: the count, 130, moved every range behind it with each added
#: law; a word of the room that no law has is no stage), and where the groups after the first begin: core/contin_d64.mojo's 36
#: (ST_MORE), the two halves of the 56 maps (ST_MAPS, ST_MAPS_MORE), and the further laws on whole numbers with the laws whose tails
#: are an integral behind them (ST_DISC_MORE)
comptime LAW_CODES = 160
comptime LAW_CODE_MORE = 13
comptime LAW_CODE_MAPS = 49
comptime LAW_CODE_MAPS_MORE = 77
comptime LAW_CODE_LAST = 105
#: (THE WORDS FROM HERE ON stand 30 higher than in the notes of the families' files that state one: lane w1434)
#: the maximum-likelihood fits' (x_prep/stats_fit.mojo): 769
comptime SF_BASE = SK_ROWS + LAW_CODES
comptime SF_WORDS = 24
#: FunctionTransformer's special functions' (x_prep/func_special.mojo; x_prep/func_special_words.mojo SE_FIRST_WORD): 793
comptime SE_BASE = SF_BASE + SF_WORDS
comptime SE_WORDS = 63
#: the summary statistics' (x_prep/stats_summary.mojo): 856
comptime SU_BASE = SE_BASE + SE_WORDS
comptime SU_WORDS = 42
#: x_prep/stats_pairs.mojo: 898
comptime SV_BASE = SU_BASE + SU_WORDS
comptime SV_WORDS = 26
#: x_prep/stats_shares.mojo: 924
comptime SW_BASE = SV_BASE + SV_WORDS
comptime SW_WORDS = 35
#: x_prep/stats_ranks.mojo: 959
comptime SR_BASE = SW_BASE + SW_WORDS
comptime SR_WORDS = 45
#: x_prep/stats_goodness.mojo: 1004
comptime SG_BASE = SR_BASE + SR_WORDS
comptime SG_WORDS = 43
#: x_prep/stats_multiple.mojo: 1047
comptime SQ_BASE = SG_BASE + SG_WORDS
comptime SQ_WORDS = 9
#: x_prep/stats_bins.mojo: 1056
comptime SB_BASE = SQ_BASE + SQ_WORDS
comptime SB_WORDS = 25
#: x_prep/stats_vectors.mojo (its SH_BASE is x_prep/stats_bins.mojo's SB_BASE + SB_N, the same word): 1081
comptime SH_FIRST = SB_BASE + SB_WORDS
comptime SH_WORDS = 50
#: x_prep/stats_matrices.mojo: 1131
comptime SZ_BASE = SH_FIRST + SH_WORDS
comptime SZ_WORDS = 21
#: x_prep/stats_space.mojo: 1152
comptime SJ_BASE = SZ_BASE + SZ_WORDS
comptime SJ_WORDS = 28
#: x_prep/stats_transforms.mojo: 1180
comptime SY_BASE = SJ_BASE + SJ_WORDS
comptime SY_WORDS = 37
#: x_prep/stats_nulls.mojo: 1217
comptime SN_BASE = SY_BASE + SY_WORDS
comptime SN_WORDS = 199
#: (lane w1280) the last of them: the finishes of the statistics that ended on the host (x_prep/stats_finish.mojo FI_*)
comptime FI_WORDS = 25
comptime FI_BASE = SN_BASE + SN_WORDS - FI_WORDS
#: (lane w805) the censored fits' (x_prep/stats_censored.mojo): the start's sample (1416), then the likelihood's blocks, a word a law
#: code (x_prep/stage_split.mojo STAGE_CENSORED)
comptime SX_PLACE = SN_BASE + SN_WORDS
comptime SX_CENSORED = SX_PLACE + 1
#: (lane w961a) the logarithms of both tails of every value of goodness_of_fit's samples (x_prep/stats_censored.mojo
#: `tail_logs_block`, by the censored fits' own reads of a law), the LAST words of the table, a word a law code (STAGE_LOGS): 1577
comptime SX_LOGS = SX_CENSORED + LAW_CODES
#: the words of the whole range
comptime ST_N = SX_LOGS + LAW_CODES - ST_BASE
#: (lane w962) THE KS TESTS' TAIL (x_prep/ks_tail.mojo `ks_tail_unit`), the word behind the table: 1737. No program of stages holds
#: it: the scorecard's runners ask for it by name (x_prep/host/seam_ks_tail.mojo, x_prep/seam_ks_tail.mojo). In a split library
#: it has a place in the runners' two tables of addresses, so that it is reached as every stage is
comptime KS_TAIL_WORD = ST_BASE + ST_N
#: (lane w969) THE P-VALUES OF THE SCORECARD AND OF THE `fast` SELECTORS (x_prep/score_tail.mojo), reached the same way behind it
#: (x_prep/host/seam_score_tail.mojo, x_prep/seam_score_tail.mojo): the tail of a chi-squared statistic, 1738, and of
#: f_regression's and f_classif's F, 1739 and 1740
comptime GAMMA_TAIL_WORD = KS_TAIL_WORD + 1
comptime FREG_TAIL_WORD = KS_TAIL_WORD + 2
comptime FCLS_TAIL_WORD = KS_TAIL_WORD + 3
#: the last word of the runners' two tables of addresses
comptime TAIL_WORD_LAST = FCLS_TAIL_WORD

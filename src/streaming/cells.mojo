# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""ONE UNIT OF A LAUNCH of mojolearn.streaming, and where the launches run: the drivers (streaming/drift.mojo, learn.mojo) are written against
optimize/word_column.mojo `WordColumn`, whose two columns run `StreamBody.unit`: `StreamHost` across the host's cores, `StreamDevice` one GPU thread a
unit. The launch is chosen at compile time, so a kernel holds one of these bodies. Every number is a 64-bit word: float64 arithmetic is
core/d64_words.mojo's on every column. No allocation, no state."""
from core.d64_words import D64_ONE, D64_ZERO
from optimize.quad_words import QuadArgs
from optimize.word_column import IntegerP, SingleP, TableP, WordBody, WordDevice, WordHost, WordP
from streaming.alma_cells import alma_answered, alma_folded, alma_margin, alma_pulled
from streaming.back_cells import decided_taped, heir_found, learned_back, members_joined, shares_back
from streaming.drift_cells import adwin_mean, adwin_pulled, detect_rows, quantile_back, quantile_bar, quantile_value
from streaming.micro_back_cells import micro_first_pulled, micro_pulled, micro_replayed, micro_told_pulled
from streaming.micro_cells import (
    group_of_row, group_told, micro_first, micro_grouped, micro_learned, micro_near, micro_of_row, micro_packed, micro_points, micro_restored, micro_told,
)
from streaming.split_cells import bound_of
from streaming.tree_cells import (
    answered, checked, cleared, decided, features_seen, joined, judged, kept, labels_taken, late_answer, line_fitted, member_begun, member_told, node_told, offered,
    pulled, reweighed, routed, rows_counted, rows_left, said, tallied, times_drawn, vote_written,
)
from streaming.words import (
    AD_TOTAL, AD_VARIANCE, AD_WIDTH, DK_ADWIN, DK_QUANTILE, DT_DRIFT, DT_FOUND, DT_WARN, SC_ADD, SC_ANSWER, SC_BOUND, SC_CHECK, SC_CLEAR, SC_DECIDE, SC_DETECT,
    SC_JUDGE, SC_KEEP, SC_LABELS, SC_LATE, SC_LEFT, SC_LINE, SC_MERIT, SC_NODE, SC_OBSERVE, SC_PULL, SC_RESTORE, SC_REWEIGH, SC_ROUTE, SC_SAY, SC_TALLY,
    SC_TELL, SC_TIMES, SC_VOTE, SC_WINDOW_PULL, SC_ALMA_ANSWER, SC_ALMA_FOLD, SC_ALMA_MARGIN, SC_ALMA_PULL, SC_HEIR, SC_LEARN_BACK,
    SC_MACRO_COUNT, SC_MACRO_LABEL, SC_MACRO_NEAREST, SC_MACRO_PACK, SC_MACRO_PICTURE, SC_MACRO_TELL, SC_MICRO_BACK, SC_MICRO_FIRST,
    SC_MICRO_FIRST_BACK, SC_MICRO_LEARN, SC_MICRO_NEAR, SC_MICRO_NEAREST, SC_MICRO_REPLAY, SC_MICRO_TELL, SC_MICRO_TELL_BACK, SC_QUANTILE_BACK, QT_LEN, put_place, whole,
)


struct StreamBody(WordBody):
    """What a turn of a host task and a device thread run."""

    @staticmethod
    @always_inline
    def unit[CELL: Int, KIND: Int](u: Int, a: QuadArgs, plans: WordP, singles: SingleP, words: WordP, integers: IntegerP, table: TableP, own: WordP,
                                   own_singles: SingleP):
        comptime if CELL == SC_DETECT:
            # i0 the records, i1 words each; i2 the values; i3 the flags; i4 the warnings; i5 the first row, i6 the rows, i7 the streams
            detect_rows[KIND](u, words.unsafe_offset(a.i0 + u * a.i1), words.unsafe_offset(a.i2), words.unsafe_offset(a.i3),
                              words.unsafe_offset(a.i4), a.i5, a.i6, a.i7, own)
        elif CELL == SC_TELL:
            # what a record says: i0, i1 as above; i2 its numbers, a run of i3 streams each
            var r = words.unsafe_offset(a.i0 + u * a.i1)
            put_place(words, a.i2 + u, whole(r, DT_DRIFT))
            put_place(words, a.i2 + a.i3 + u, whole(r, DT_WARN))
            put_place(words, a.i2 + 2 * a.i3 + u, whole(r, DT_FOUND))
            comptime if KIND == DK_ADWIN:
                words[unsafe_offset=a.i2 + 3 * a.i3 + u] = adwin_mean(r)
                put_place(words, a.i2 + 4 * a.i3 + u, whole(r, AD_WIDTH))
                words[unsafe_offset=a.i2 + 5 * a.i3 + u] = r[unsafe_offset=AD_TOTAL]
                words[unsafe_offset=a.i2 + 6 * a.i3 + u] = r[unsafe_offset=AD_VARIANCE]
            elif KIND == DK_QUANTILE:
                words[unsafe_offset=a.i2 + 3 * a.i3 + u] = quantile_value(r)
        elif CELL == SC_ROUTE:
            routed(u, words)
        elif CELL == SC_LABELS:
            labels_taken[KIND == 1](u, words)
        elif CELL == SC_OBSERVE:
            features_seen(u, words)
        elif CELL == SC_LINE:
            line_fitted[KIND == 1](u, words)
        elif CELL == SC_SAY:
            said(u, words)
        elif CELL == SC_JUDGE:
            judged[KIND == 1](u, words)
        elif CELL == SC_MERIT:
            offered(u, words, own)
        elif CELL == SC_DECIDE:
            comptime if KIND == 1:
                decided_taped(u, words)
            else:
                decided(u, words)
        elif CELL == SC_KEEP:
            kept(u, False, words)
        elif CELL == SC_RESTORE:
            kept(u, True, words)
        elif CELL == SC_LEFT:
            rows_left[KIND == 1](a.i0, a.i1, words)
        elif CELL == SC_LATE:
            late_answer(words, own)
        elif CELL == SC_TIMES:
            times_drawn(u, a.i0, words)
        elif CELL == SC_REWEIGH:
            reweighed(a.i0, words)
        elif CELL == SC_VOTE:
            vote_written(u, a.i0, words)
        elif CELL == SC_ANSWER:
            answered(u, a.i0, a.i1, a.i2, words, own)
        elif CELL == SC_TALLY:
            tallied(u, a.i0, a.i1, words, own)
        elif CELL == SC_CHECK:
            checked(u, a.i0, a.i1 != 0, words)
        elif CELL == SC_ADD:
            comptime if KIND == 1:
                member_begun(u, words)
            elif KIND == 2:
                rows_counted(words)
            else:
                joined(a.i0, a.i1, a.i2, words)
        elif CELL == SC_CLEAR:
            cleared(u, a.i0, a.i1, D64_ONE if KIND == 1 else D64_ZERO, words)
        elif CELL == SC_NODE:
            comptime if KIND == 1:
                member_told(u, a.i0, words)
            else:
                node_told(u, a.i0, words)
        elif CELL == SC_PULL:
            pulled(u, a.i0, a.i1, a.i2, words, own)
        elif CELL == SC_WINDOW_PULL:
            # value u of the i4 rows of i3 streams at i2; i0 the records, i1 words each; i5 the three gradients, a run of i3 each; i6 the answers
            var row = u // a.i3
            var s = u - row * a.i3
            words[unsafe_offset=a.i6 + u] = adwin_pulled(
                words.unsafe_offset(a.i0 + s * a.i1), words[unsafe_offset=a.i2 + u], a.i4 - 1 - row, words[unsafe_offset=a.i5 + s],
                words[unsafe_offset=a.i5 + a.i3 + s], words[unsafe_offset=a.i5 + 2 * a.i3 + s])
        elif CELL == SC_BOUND:
            # i0 the counts, i1 the bounds, i2 the range, i3 delta
            words[unsafe_offset=a.i1 + u] = bound_of(words[unsafe_offset=a.i2], words[unsafe_offset=a.i3], words[unsafe_offset=a.i0 + u])
        elif CELL == SC_ALMA_MARGIN:
            # ALMA's: i0 the record, i1 the features, i2 the rows; i3 the margins
            words[unsafe_offset=a.i3 + u] = alma_margin(words.unsafe_offset(a.i0), words.unsafe_offset(a.i2 + u * a.i1), a.i1)
        elif CELL == SC_ALMA_FOLD:
            # i3 the labels, i4 the margins, i5 the rows' number, i6 the classes told, i7 the mark of a label that is none
            alma_folded(words.unsafe_offset(a.i0), a.i1, words.unsafe_offset(a.i2), words.unsafe_offset(a.i3), words.unsafe_offset(a.i4), a.i5, a.i6,
                        a.i7, words)
        elif CELL == SC_ALMA_ANSWER:
            # i3 the probabilities, i4 the classes
            alma_answered(words.unsafe_offset(a.i0), words.unsafe_offset(a.i2 + u * a.i1), a.i1, words.unsafe_offset(a.i3), words.unsafe_offset(a.i4), u)
        elif CELL == SC_ALMA_PULL:
            # i3 the gradients in the probabilities, i4 those in the rows
            alma_pulled(words.unsafe_offset(a.i0), words.unsafe_offset(a.i2 + u * a.i1), a.i1, words.unsafe_offset(a.i3 + 2 * u),
                        words.unsafe_offset(a.i4 + u * a.i1))
        elif CELL == SC_HEIR:
            heir_found(u, words)
        elif CELL == SC_LEARN_BACK:
            # i0 the gradients in the members' answers, i1 those in their errors; i2, i3, i4 those in the rows, the targets, the weights
            comptime if KIND == 2:  # i5 the gradients in the forest's answers, i6 its members
                shares_back(u, a.i5, a.i0, a.i1, a.i6, words, own)
            elif KIND == 3:  # i5 the members
                members_joined(u, a.i2, a.i3, a.i4, a.i5, words)
            else:  # i5 the first row, i6 the rows; KIND 1: lines
                learned_back(u, a.i0, a.i1, a.i2, a.i3, a.i4, a.i5, a.i6, KIND == 1, words)
        elif CELL == SC_QUANTILE_BACK:
            # i0 the records; i1 the values; i2 the records kept; i3 the gradients in the heights; i4 the answers, or for KIND 2 what is given;
            # i5 the first row, i6 the rows, i7 the streams
            comptime if KIND == 2:
                quantile_bar(words.unsafe_offset(a.i0 + u * QT_LEN), words[unsafe_offset=a.i4 + u], words.unsafe_offset(a.i3 + 5 * u))
            else:
                quantile_back(u, words.unsafe_offset(a.i0 + u * QT_LEN), words.unsafe_offset(a.i1), words.unsafe_offset(a.i2),
                              words.unsafe_offset(a.i3), words.unsafe_offset(a.i4), a.i5, a.i6, a.i7, KIND)
        elif CELL == SC_MICRO_LEARN:
            # i0 the record, i1 the rows, i2 how many, i3 the places told
            micro_learned(words.unsafe_offset(a.i0), words.unsafe_offset(a.i1), a.i2, words.unsafe_offset(a.i3))
        elif CELL == SC_MICRO_NEAREST:
            # i0 the record, i1 the rows, i2 the answers
            put_place(words, a.i2 + u, micro_of_row(words.unsafe_offset(a.i0), words.unsafe_offset(a.i1), u))
        elif CELL == SC_MICRO_TELL:
            # i0 the record; i1 the centres, i2 the weights, i3 the radii, i4 the kinds
            micro_told(words.unsafe_offset(a.i0), u, words.unsafe_offset(a.i1), words.unsafe_offset(a.i2), words.unsafe_offset(a.i3),
                       words.unsafe_offset(a.i4))
        elif CELL == SC_MACRO_PICTURE:
            micro_restored(u, words)
        elif CELL == SC_MACRO_PACK:
            # the record stands first, of each of these; i0 the points, i1 their weights, i2 the ranks
            micro_packed(words, u, words.unsafe_offset(a.i0), words.unsafe_offset(a.i1), words.unsafe_offset(a.i2))
        elif CELL == SC_MACRO_COUNT:
            # i0 the ranks, i1 of how many, i2 the answer
            micro_points(words.unsafe_offset(a.i0), a.i1, words.unsafe_offset(a.i2))
        elif CELL == SC_MACRO_LABEL:
            # i0 the ranks, i1 the points' labels, i2 the groups
            micro_grouped(words, u, words.unsafe_offset(a.i0), words.unsafe_offset(a.i1), words.unsafe_offset(a.i2))
        elif CELL == SC_MACRO_TELL:
            # i0 the groups, i1 the centres, i2 the weights
            group_told(words, u, words.unsafe_offset(a.i0), words.unsafe_offset(a.i1), words.unsafe_offset(a.i2))
        elif CELL == SC_MACRO_NEAREST:
            # i0 the rows, i1 the groups, i2 the answers
            group_of_row(words, words.unsafe_offset(a.i0), u, words.unsafe_offset(a.i1), words.unsafe_offset(a.i2))
        elif CELL == SC_MICRO_REPLAY:
            # i0 the record, i1 the rows, i2 the first row, i3 how many, i4 the tapes, i5 room for the record as it stood
            micro_replayed(words.unsafe_offset(a.i0), words.unsafe_offset(a.i1), a.i2, a.i3, words.unsafe_offset(a.i4), words.unsafe_offset(a.i5))
        elif CELL == SC_MICRO_BACK:
            # i0 the record, i1 the rows, i2 the first row, i3 how many, i4 the tapes, i5 the gradients in the record, i6 those in the rows
            micro_pulled(words.unsafe_offset(a.i0), words.unsafe_offset(a.i1), a.i2, a.i3, words.unsafe_offset(a.i4), words.unsafe_offset(a.i5),
                         words.unsafe_offset(a.i6))
        elif CELL == SC_MICRO_NEAR:
            # the record stands first, of each of these three; i0 the neighbours' bits
            micro_near(words, u, words.unsafe_offset(a.i0))
        elif CELL == SC_MICRO_FIRST:
            micro_first(words, words.unsafe_offset(a.i0))
        elif CELL == SC_MICRO_FIRST_BACK:
            # i0 the gradients in the record
            micro_first_pulled(u, words, words.unsafe_offset(a.i0))
        elif CELL == SC_MICRO_TELL_BACK:
            # i0 the gradients in the centres, i1 in the weights, i2 in the radii; i3 those in the record; i4 the marks
            micro_told_pulled(u, words, a.i0, a.i1, a.i2, a.i3, a.i4)


comptime StreamHost = WordHost[StreamBody]
comptime StreamDevice = WordDevice[StreamBody]

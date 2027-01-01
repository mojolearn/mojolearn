# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The names of core/io/io_core.mojo and the files beside it, handed on under their old module's name. No file of ours imports this one:
take a name from the file that defines it. A new name never goes here."""
from core.io.io_core import (
    member_device_x_bit, member_device_dst_bit, member_device_x, member_device_dst, member_x_word, member_word_view,
    member_is_handoff, member_slot_of, member_handoff_finite, member_handoff_home, member_handoff_route, MemberHandoff,
    member_handoff_new, member_handoff_put, member_handoff_read, member_handoff_input, member_handoff_write_view,
    member_words_view, member_handoff_write_list, member_handoff_read_view, member_handoff_routes_match,
    member_handoff_free, member_handoffs_free,
)
from core.io.io_answer import (
    MemberAnswer, member_handoff_largest, member_handoff_labelled, member_handoff_widened, member_handoff_widened_into,
)
from core.io.io_block import MemberBlockParts, member_handoff_block, member_handoff_copy
from core.io.io_columns import (
    member_handoff_codes, member_handoff_wide_column, member_handoff_columns, member_handoff_rows,
    member_handoff_rows_at, member_handoff_class_rows, member_handoff_entries, member_identity_columns,
)
from core.io.io_enter import (
    MemberHandoffSaved, member_handoff_enter, member_w_home, member_y_home, member_handoff_fit, MemberHanded,
)
from core.io.io_fit_output import member_slot_unmade, member_slot_asked, member_handoff_adopt
from core.io.io_inspection import (
    member_handoff_shuffles, member_handoff_replaced, member_handoff_sorted, member_handoff_part,
    member_device_averages, member_device_tree_walk,
)
from core.io.io_lent import MemberLent
from core.io.io_tests import (
    member_handoff_below, member_handoff_infinite, HANDED_NEGATIVE, HANDED_NONFINITE, member_handoff_marks,
)
from core.io.io_votes import MemberSlotVotes
from core.io.io_words import (
    member_handoff_weight_marks, HANDED_W_NONFINITE, HANDED_W_NEGATIVE, HANDED_W_POSITIVE, HANDED_W_ZERO,
    member_handoff_class_counts, member_handoff_steps_filled, member_handoff_mapped, _codes_mapped,
    member_handoff_recoded, member_handoff_class_weight_rows, member_y_floats, member_handoff_label_codes,
)
# (lane w1371) the operations whose numbers are leaves, each imported by the wrappers of its topic alone once this file's
# wrappers stand in their topic files (core/io/; tools/ops/abi_split_apply.py carries these lines there)
# THE HAND-OFF COUNTS (RUC_HANDOFF crossings, RUC_HANDOFF_SLOTS slots made): counted in every build, the shipped units
# included (one slot lookup and one atomic add per note; a note is once per hand-off, never per row), so
# checks/native_tests/w25_pipeline.mojo asserts "no host crossing between device steps" in the unit front too.
from core.device_route import DEVICE_CPU, DeviceRoute
from core.entry_table import EntryRef, entry_ref_unresolved
from core.fold_x_word import fold_x_is_wide, fold_x_slot, fold_x_wide_word, fold_x_word
from core.abi.abi_residency import (
    MEMBER_DEVICE_DST_PREDICT, MEMBER_DEVICE_DST_TRANSFORM, MEMBER_DEVICE_X_FIT, MEMBER_DEVICE_X_PREDICT,
    MEMBER_DEVICE_X_STEP, MEMBER_DEVICE_X_TRANSFORM,
)
from core.member_dtypes import MEMBER_F32, MEMBER_F64, MEMBER_I32
from core.abi.abi_core import (
    MEMBER_HOME_HANDOFF, MEMBER_OP_DECISION, MEMBER_OP_FIT, MEMBER_OP_PARTIAL_FIT, MEMBER_OP_PREDICT,
    MEMBER_OP_PREDICT_PROBA, MEMBER_OP_SCORE, MEMBER_OP_SCORE_SAMPLES, MEMBER_OP_TRANSFORM, MEMBER_X_UNTESTED,
    MemberCall, MemberMatrix,
)
from core.abi.abi_fit_output import MEMBER_SLOT_UNMADE
from core.abi.abi_calls import MEMBER_SPLITS_GIVEN
from core.member_dtypes import MEMBER_C64, member_dtype_bytes
from core.prep_entry_table import xp_transport_call
from core.resident_upload_count import handoff_crossing_note, handoff_slot_note
from core.result_array import ResultArray, result_device_field
from core.store_entry_table import xp_store_ref
from core.transport_abi import (
    XP_DEV_COLUMNS, XP_DEV_CREATE, XP_DEV_FINITE, XP_DEV_FREE, XP_DEV_PUT, XP_DEV_READ, XP_DEV_TAKE_ROWS, XP_DEV_WRITE,
)
from core.xp_dev_answer import XP_DEV_ANSWER, XP_DEV_ANSWERED
from core.xp_dev_block import BLOCK_PART_HOST, BLOCK_PART_INTS, BLOCK_PART_SLOT, BLOCK_PART_ZEROS, XP_DEV_BLOCK
from core.xp_dev_codes import (
    XP_DEV_CATEGORY_CODES, XP_DEV_CLASS_ROWS, XP_DEV_CODES_MAPPED, XP_DEV_INTS_F32, XP_DEV_LABELS, XP_DEV_LABEL_CODES,
)
from core.xp_dev_fit_words import XP_DEV_CLASS_COUNTS, XP_DEV_CLASS_WEIGHT_ROWS, XP_DEV_WEIGHT_MARKS
from core.xp_dev_inspection import (
    XP_DEV_AVERAGES, XP_DEV_READ_PART, XP_DEV_REPLACED, XP_DEV_SHUFFLES, XP_DEV_SORTED, XP_DEV_TREE_WALK,
)
from core.xp_dev_lent import XP_DEV_LENT
from core.xp_dev_placed import XP_DEV_WIDENED
from core.xp_dev_sparse import XP_DEV_ENTRIES
from core.xp_dev_steps import XP_DEV_STEPS_FILLED
from core.xp_dev_tests import XP_DEV_BELOW, XP_DEV_FINITE_WIDE, XP_DEV_INFINITE, XP_DEV_MARKS
from core.xp_dev_votes import SLOT_VOTE_LARGEST, SLOT_VOTE_ROUNDED, SLOT_VOTE_WIDE, XP_DEV_VOTED
from std.memory import bitcast

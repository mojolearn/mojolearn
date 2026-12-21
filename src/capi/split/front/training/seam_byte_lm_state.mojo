# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""training/seam_byte_lm_state.mojo IN A SPLIT BUILD (lane w57-trainer, 2026-12-13; staged over it by
tools/ops/capi_split.py, overlay "training/seam_byte_lm_state.mojo", for the front and every unit): the same name, one
call of the lmbyte unit (capi/split/unit_lmbyte.mojo answers SEAM_BYTE_LM_STATE_COPY with
training/byte_lm_member.mojo `byte_lm_trainer_state_copy`, assigned to the caller's value by address). Once per
LanguageModelTrainer(devices=) training cell (lane w540-p4: was a the retired multi-device byte LM trainer class) or
cross_vendor.Worker built from a LanguageModelTrainer state (the single form's note). Imports no family or stack module: the state travels by address."""
from core.split_unit import split_unit_seam
from core.split_unit_names import SPLIT_UNIT_LMBYTE
from core.seam_ids_w57 import SEAM_BYTE_LM_STATE_COPY, SEAM_BYTE_LM_PARALLEL_CELL


def byte_lm_state_copy_into(state: Int, data_at: Int) raises:
    var addresses: List[Int] = [data_at]
    var ints: List[Int] = [state]
    _ = split_unit_seam(SPLIT_UNIT_LMBYTE, SEAM_BYTE_LM_STATE_COPY, addresses, ints^)


def byte_lm_parallel_cell(state: Int) raises -> Int:
    """(lane w540-p4) The training cell of a LanguageModelTrainer made with devices (the single form's note)."""
    var addresses = List[Int]()
    var ints: List[Int] = [state]
    return split_unit_seam(SPLIT_UNIT_LMBYTE, SEAM_BYTE_LM_PARALLEL_CELL, addresses, ints^)

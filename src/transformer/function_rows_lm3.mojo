# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""The function route rows of lane LM3 (2026-12-07; core/function_route.mojo THE ROUTE ROWS): the entry table
`mojolearn.models.hf.v1`, which answers the public functions `models.tokenizer.pattern_name`,
`models.tokenizer.pretokenize`, `models.plan_for` and `models.catalog`, and (lane lm3b) the table
`mojolearn.models.catalog.v1`, which answers `models.verify_catalog_entry` (core/schema/functions/lm_models.json). The
hf.v1 host entry (transformer/hf_models_fn_entry.mojo) on the CPU column, its device entry
(transformer/hf_models_fn_device.mojo: the GPU pre-tokenizer cut) on a GPU column, chosen at compile time
(`comptime if MEMBER_ROUTE_COLUMN_HOST`), so a host build never elaborates the device file; the catalog.v1 entry
(autograd/hf_catalog_verify.mojo) is one function on both columns (its import and replay run in an inference
session of the library's own column). No companion entry. The wiring lane adds the two dispatch lines to
core/function_route.mojo `_rows_route` (RESULT "WIRING"). No state (a plan holds the row it returns)."""
from core.function_route_type import FunctionRoute
from core.entry_table import EntryRef, entry_ref_word
from core.member_route_rule import MEMBER_ROUTE_COLUMN_HOST, MEMBER_ROUTE_MODE, MEMBER_ROUTE_VENDOR
from transformer.hf_models_fn_entry import HF_MODELS_ABI, HF_MODELS_OPERATION_COUNT, hf_models_host_v1
from transformer.hf_models_fn_device import hf_models_device_v1
# the catalog table's words from the leaf, its entry through the nn stack's seam (sub-lane split-stack-nn: once per
# function plan; the same pointer in the single library)
from transformer.hf_catalog_words import HF_CATALOG_ABI, HF_CATALOG_OPERATION_COUNT
from autograd.seam_nnrt_entries import nnrt_entry_hf_catalog

#: the tables this file routes, for the refusal's words (one line)
comptime FN_LM3_ROUTE_TABLES = "mojolearn.models.hf.v1, mojolearn.models.catalog.v1"


def fn_lm3_route_serves(table: String) -> Bool:
    """Two compares per table; no state."""
    return table == HF_MODELS_ABI or table == HF_CATALOG_ABI


def fn_lm3_route(table: String) raises -> FunctionRoute:
    """The row of `mojolearn.models.hf.v1` or `mojolearn.models.catalog.v1` on this library's column (once per function
    per process, at its plan)."""
    comptime m = MEMBER_ROUTE_MODE
    comptime v = MEMBER_ROUTE_VENDOR
    if table == HF_CATALOG_ABI:
        return FunctionRoute(EntryRef(nnrt_entry_hf_catalog(), entry_ref_word(m, v, HF_CATALOG_OPERATION_COUNT)))
    if table != HF_MODELS_ABI:
        raise Error("RuntimeError: mojolearn core: no Hugging Face models row for table '" + table + "'")
    comptime if MEMBER_ROUTE_COLUMN_HOST:
        return FunctionRoute(EntryRef(hf_models_host_v1, entry_ref_word(m, v, HF_MODELS_OPERATION_COUNT)))
    else:
        return FunctionRoute(EntryRef(hf_models_device_v1, entry_ref_word(m, v, HF_MODELS_OPERATION_COUNT)))

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
# Copyright 2026 Andrew Hendel. Part of mojolearn, https://doi.org/10.5281/zenodo.22068632
"""EMBEDDING'S MODEL FILE THROUGH THE C LIBRARY (`mojolearn-embedding-1`; lane nn-graph2, 2026-12-07; was refused
in core/archive_member_entry.mojo `archive_pending` for lack of a C state; the state is lane nn-graph's,
sequence/nn_graph_layer_member.mojo kind 16).

ONE FORMAT, ONE WRITER, ONE READER (core/archive_member_common.mojo): the save writes the members the Python
package's `Embedding.save` writes (bindings/mojolearn/embedding.py `_native_archive_bridge.register(Embedding,
"mojolearn-embedding-1", ...)`: the head, `plan` (text), `weight` (<f4, (V, d)), `meta` (<i8 [num_embeddings,
embedding_dim, padding_idx or -1]) and, for a layer with max_norm, scale_grad_by_freq or sparse, `options` (<f8
[max_norm or 0, norm_type, scale_grad_by_freq, sparse])) through the core's one writer (core/native_archive_writer.mojo
`native_archive_embedding_members`, the ZIP framing of `archive_zip_bytes`); the load reads them through the core's
one reader (core/native_archive_reader.mojo `native_archive_embedding_plan`: its checks in its order and words) and
makes an Embedding BY NAME from the saved values (num_embeddings, embedding_dim, padding_idx, plan, the saved
numeric mode, the table as the `weight` value) through the one tail `archive_load_state`, so a file saved by Python
loads through C and the reverse. The C caller's language holds the file (bytes, not paths: spec section 6), so
`Embedding.save(path)` / `Embedding.load(path, device=)` are mojolearn_model_save / mojolearn_model_load and the
adapter's file write / read.

COST: once per save or load. The save writes the table from the state's exported block in place (no copy here; the
writer reads it once into the ZIP); the load hands the table to the construction as a float64 ARRAY value (one pass
over V * d words, as the construction's own float32 copy is one pass: the binary32 words round-trip exactly).
Serial by nature: one member walk of four members.
"""
from core.native_archive_read import NativeArchiveDecoded
from core.native_archive_reader import native_archive_embedding_plan
from core.native_archive_writer import native_archive_embedding_members
from core.native_archive_write import NativeArchiveMember, archive_string
from core.abi.abi_core import MemberPlan, MemberMatrix, MEMBER_BLOCK_SCALARS, MEMBER_BLOCK_FAMILY
from core.member_dtypes import MEMBER_F32
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import SchemaValue, SCHEMA_VALUE_ARRAY
from core.archive_member_common import (
    ArchiveLoad, archive_block, archive_view_member, archive_is_fast, archive_f64_at, archive_fitted,
    archive_saved_text, archive_block_of, archive_c_ancestry, archive_mode_of_plan, archive_value_int,
    archive_value_none, archive_value_text, archive_value_bool, archive_value_float,
)

def _plan_text(code: Int) -> String:
    """The plan word's saved name (sequence/nn_graph_layer_member.mojo SCALARS[3]: 0 scan, 1 sort, 2 auto)."""
    if code == 0:
        return String("scan")
    if code == 1:
        return String("sort")
    return String("auto")


def archive_save_embedding(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[NativeArchiveMember]:
    """Embedding.save's members from a C state: `plan` (the layer's plan word as its name), `weight` (V x d, the
    state's table in place), then the head and `meta` [V, d, padding_idx or -1] (the writer's)."""
    archive_fitted(plan, state, String("RuntimeError: this Embedding has no table"))
    var est = record.name.copy()
    var scalars = archive_block(plan, state, MEMBER_BLOCK_SCALARS, est)
    var v = Int(archive_f64_at(scalars, 0, est))
    var d = Int(archive_f64_at(scalars, 1, est))
    var pad = Int(archive_f64_at(scalars, 2, est))
    var code = Int(archive_f64_at(scalars, 3, est))
    var table = archive_block(plan, state, MEMBER_BLOCK_FAMILY, est)
    var admitted = List[NativeArchiveMember]()
    admitted.append(archive_string(String("plan"), _plan_text(code)))
    admitted.append(archive_view_member(String("weight"), table, [v, d]))
    var meta: List[Int] = [v, d, pad]
    # max_norm (0: None), norm_type, scale_grad_by_freq, sparse (SCALARS[4 ..]): written when one is not its default
    var options: List[Float64] = [max(archive_f64_at(scalars, 4, est), 0.0), archive_f64_at(scalars, 5, est),
                                  archive_f64_at(scalars, 6, est), archive_f64_at(scalars, 7, est)]
    if options[0] == 0.0 and options[1] == 2.0 and options[2] == 0.0 and options[3] == 0.0:
        options.clear()
    return native_archive_embedding_members(admitted^, est, archive_is_fast(plan), meta, options)


def archive_load_embedding(members: List[NativeArchiveDecoded]) raises -> ArchiveLoad:
    """Embedding.load through C: the reader's checks (meta, its bounds, the plan word, the weight's dtype and shape,
    the saving class, the mode), then an Embedding made by name from the saved values. The loaded table is the
    layer's own copy (the construction copies it, as the Python load copies the file's array)."""
    var plan = native_archive_embedding_plan(members, False, 0, archive_c_ancestry(members))
    var v = plan.ints[0]
    var d = plan.ints[1]
    var pad = plan.ints[2]
    var load = ArchiveLoad(String("Embedding"))
    var mode = archive_mode_of_plan(plan.flags)
    load.mode = mode if mode >= 0 else 1
    load.put(String("num_embeddings"), archive_value_int(v))
    load.put(String("embedding_dim"), archive_value_int(d))
    if pad == -1:
        load.put(String("padding_idx"), archive_value_none())
    else:
        load.put(String("padding_idx"), archive_value_int(pad))
    if plan.reals[0] == 0.0:
        load.put(String("max_norm"), archive_value_none())
    else:
        load.put(String("max_norm"), archive_value_float(plan.reals[0]))
    load.put(String("norm_type"), archive_value_float(plan.reals[1]))
    load.put(String("scale_grad_by_freq"), archive_value_bool(plan.reals[2] != 0.0))
    load.put(String("sparse"), archive_value_bool(plan.reals[3] != 0.0))
    load.put(String("plan"), archive_value_text(archive_saved_text(members, String("plan"))))
    # the table as the construction's `weight` value (float64 words of the float32 file words: exact)
    var weight = archive_block_of(MEMBER_BLOCK_FAMILY, members[plan.blocks[0]], v, d)
    var words = List[Float64](length=v * d, fill=0.0)
    var src = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=weight.data)
    for i in range(v * d):  # data movement of the saved table into the construction's value, once per load
        words[i] = Float64(src[unsafe_offset=i])
    _ = weight^
    load.put(String("weight"), SchemaValue(SCHEMA_VALUE_ARRAY, words^, d, List[String]()))
    return load^

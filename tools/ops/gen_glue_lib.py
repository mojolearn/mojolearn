#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""THE GLUE LIBRARY'S EXPORTS, FROM THE HEADER (lane w120-glue-tests, 2026-12-14; docs/ADAPTERS_GLUE_TESTS.md).

The recorder and the stand-in of the adapter glue tests (src/capi/tests/glue/glue_runtime.c) export EVERY function of
capi/mojolearn_core.h with its exact parameter list, as the real libmojolearn_core does, so every adapter loads them in
its place. This step writes the generic ones from the header and one ROLE TABLE (below: what each parameter is: a
scalar, a state handle, an array with its shape words, a named-values block, an output and its size), so a function
added to the header can never be missing from either library and a parameter whose role nobody stated stops the
build:

    python3 tools/ops/gen_glue_lib.py --out <build>/glue_wrappers_generated.c
    python3 tools/ops/gen_glue_lib.py --list        one line per header function: its class and canonical name

Each generated wrapper canonicalizes the inputs (gi_*), then either forwards the call to the real library (built with
-DGLUE_RECORDER) or finds the recorded call (the stand-in), then reads or writes the outputs (go_*). The functions
whose answer is a store (the RESULT readers, the frees, the refusal text, the one-call answer-and-read entries, the
pseudo-function "glue.report") are written by hand in glue_runtime.c (SPECIAL); the function_* entries the report
intercepts are generated under the name glue_gen_<function> (WRAPPED) and exported by the runtime; the interchange
entries that hand a pointer or a callback across (DLPack, Arrow) are forwarded by the recorder and refused in words
by the stand-in (UNSERVED: docs "limits"). tools/tests/test_gen_glue_lib.py checks the table against the header.

Serial by nature: one pass over one header (113 declarations, milliseconds). Imports nothing of the package.
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gen_capi_stub  # noqa: E402  (the header's parse: one parser for the stub and the glue library)

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HEADER = os.path.join(ROOT, "src", "capi", "mojolearn_core.h")
RUNTIME = os.path.join(ROOT, "src", "capi", "tests", "glue", "glue_runtime.c")

PURE, READ, MUT, NEW = "GLUE_PURE", "GLUE_READ", "GLUE_MUT", "GLUE_NEW"
MEMBER_CLS = "((op == MOJOLEARN_OP_FIT || op == MOJOLEARN_OP_PARTIAL_FIT) ? GLUE_MUT : GLUE_READ)"

SPECIAL = {
    "mojolearn_core_last_error", "mojolearn_core_last_error_result", "mojolearn_member_free", "mojolearn_member_held",
    "mojolearn_estimator_index_base", "mojolearn_result_get", "mojolearn_result_shape", "mojolearn_result_count",
    "mojolearn_result_name", "mojolearn_result_form", "mojolearn_result_fields", "mojolearn_result_read",
    "mojolearn_result_notice", "mojolearn_result_free", "mojolearn_estimator_present_read",
    "mojolearn_estimator_get_params_read", "mojolearn_array_contiguous",
}
WRAPPED = {
    "mojolearn_function_find", "mojolearn_function_describe", "mojolearn_function_param", "mojolearn_function_array",
    "mojolearn_function_output", "mojolearn_function_outputs", "mojolearn_function_output_dtypes",
    "mojolearn_function_call_form", "mojolearn_function_call",
}
UNSERVED = {
    "mojolearn_dlpack_describe", "mojolearn_dlpack_free", "mojolearn_arrow_release", "mojolearn_result_dlpack",
    "mojolearn_result_arrow", "mojolearn_dlpack_lend", "mojolearn_arrow_lend",
}

# ---- the shared parts of the table --------------------------------------------------------------------------------

def named(label="values", n="n", keys="keys", kinds="kinds", numbers="numbers", integers="integers", texts="texts",
          tuples="tuples", handles="handles"):
    return ("named", label, n, keys, kinds, numbers, integers, texts, tuples, handles)


NO_BLOCK = ("block", "arrays", "0", "NULL", "NULL", "NULL", "NULL", "NULL")
NO_X = ("matrix", "x", "NULL", "0", "0", "0")
NEW_AFTER = ["glue_probe_state(family ? *family : -1, state ? *state : 0);"]


def text_out(buf="buf", cap="cap", length="length", label="text"):
    return ("o_text", label, buf, cap, length)


def member_ins(op, flags, fit_output, weights=True):
    return [("set", "c.family = family;"), ("i", "family"), ("state", "state"), ("op", op, flags, fit_output),
            ("matrix", "x", "x", "rows", "cols", "x_dtype"), ("matrix", "y", "y", "y_rows", "y_cols", "y_dtype"),
            ("vector", "weights", "weights", "weights_len", "weights_dtype")]


# ---- THE ROLE TABLE: name -> cls, canon, ins, outs, before (record, before the real call), after (record, success) --

ROLES = {
    "mojolearn_core_abi_version": dict(cls=PURE),
    "mojolearn_core_schema_hash": dict(cls=PURE),
    "mojolearn_core_version": dict(cls=PURE, ins=[("skip", "cap")], outs=[text_out()]),
    "mojolearn_core_citation": dict(cls=PURE, ins=[("skip", "cap")], outs=[text_out()]),
    "mojolearn_core_column": dict(cls=PURE, outs=[("o_i64", "device", "device"), ("o_i64", "vendor", "vendor"),
                                                  ("o_i64", "mode", "mode")]),
    "mojolearn_member_route_check": dict(cls=PURE, ins=[("i", "family"), ("i", "device"), ("i", "mode")]),
    "mojolearn_member_new": dict(cls=NEW, ins=[("i", "family"), ("f64s", "params", "params", "n_params"),
                                               ("i", "device")],
                                 outs=[("o_state", "state", "state")],
                                 after=["glue_probe_state(family, state ? *state : 0);"]),
    "mojolearn_member_capabilities": dict(cls=READ, ins=[("i", "family"), ("state", "state")],
                                          outs=[("o_i64", "mask", "mask"), ("o_i64", "devices", "devices"),
                                                ("o_i64", "modes", "modes")]),
    "mojolearn_member_digest": dict(cls=READ, ins=[("i", "family"), ("state", "state"), ("skip", "cap")],
                                    outs=[text_out()]),
    "mojolearn_member_training_digest": dict(cls=READ, ins=[("i", "family"), ("state", "state"), ("skip", "cap")],
                                             outs=[text_out()]),
    "mojolearn_member_used": dict(cls=READ, ins=[("i", "family"), ("state", "state")],
                                  outs=[("o_i64", "device", "device"), ("o_i64", "vendor", "vendor"),
                                        ("o_i64", "mode", "mode")]),
    # THE ONE MEMBER OPERATION: three entries, one canonical call ("member.op"), its tokens in one order
    "mojolearn_member_fit": dict(
        cls=MUT, canon="member.op",
        ins=member_ins("MOJOLEARN_OP_FIT", "flags", "fit_output")
        + [named("keywords", "n_keywords", "keywords", handles="NULL"), NO_BLOCK, ("classes", "classes")],
        outs=[("o_dst", "dsts.0", "dst", "dst_rows", "dst_cols", "dst_dtype"), ("o_names", "state", "1")],
        # (audit w120a: the probe asks the form as member_call_named takes this fit: a PARTIAL_FIT field is its op, else
        # op FIT with the fit output in the query field, X's steps and the other flag bits kept; was flags = fit_output
        # alone, so a partial fit or a steps X was probed as another call than the one an adapter asks)
        before=["glue_probe_member_call(family, state, (flags & MOJOLEARN_QUERY_MASK) == MOJOLEARN_OP_PARTIAL_FIT ?"
                " MOJOLEARN_OP_PARTIAL_FIT : MOJOLEARN_OP_FIT, (flags & ~(int64_t)MOJOLEARN_QUERY_MASK) |"
                " ((flags & MOJOLEARN_QUERY_MASK) == MOJOLEARN_OP_PARTIAL_FIT ? 0 : (fit_output > 0 ? fit_output : 0)),"
                " x, rows, cols, x_dtype, y, y_rows, y_cols, y_dtype, n_keywords, keywords, kinds, numbers, integers,"
                " tuples, 0);"],
        after=["glue_probe_state(family, state);"]),
    "mojolearn_member_call": dict(
        cls=READ, canon="member.op",
        ins=member_ins("op", "flags", "-1")
        + [named("keywords", "0", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL", "NULL"), NO_BLOCK,
           ("classes", "0")],
        outs=[("o_dst", "dsts.0", "dst", "dst_rows", "dst_cols", "dst_dtype"), ("o_names", "state", "1"),
              ("o_f64", "value", "value")],
        before=["glue_probe_member_call(family, state, op, flags, x, rows, cols, x_dtype, y, y_rows, y_cols, y_dtype, 0,"
                " NULL, NULL, NULL, NULL, NULL, 0);"]),
    "mojolearn_member_call_named": dict(
        cls=MEMBER_CLS, canon="member.op",
        ins=member_ins("op", "flags", "-1")
        + [named("keywords", "n_keywords", "keywords"),
           ("block", "arrays", "n_arrays", "array_keys", "arrays", "ranks", "shapes", "array_dtypes"), ("classes", "0")],
        outs=[("o_dsts", "dsts", "n_dst", "dsts", "dst_ranks", "dst_shapes", "dst_dtypes"),
              ("o_names", "state", "n_dst"), ("o_f64", "value", "value"), ("o_result", "result", "result")],
        before=["glue_probe_member_call(family, state, op, flags, x, rows, cols, x_dtype, y, y_rows, y_cols, y_dtype,"
                " n_keywords, keywords, kinds, numbers, integers, tuples, n_arrays);"],
        after=["if (op == MOJOLEARN_OP_FIT || op == MOJOLEARN_OP_PARTIAL_FIT) glue_probe_state(family, state);"]),
    "mojolearn_member_outputs": dict(cls=READ, ins=[("i", "family"), ("state", "state"), ("i", "op"),
                                                    ("flags", "flags", "flags"), ("i", "rows"), ("i", "features"),
                                                    ("i", "targets")],
                                     outs=[("o_i64", "out_rows", "out_rows"), ("o_i64", "out_cols", "out_cols"),
                                           ("o_i64", "out_dtype", "out_dtype")]),
    "mojolearn_member_output_form": dict(cls=READ, ins=[("i", "family"), ("state", "state"), ("i", "op"),
                                                        ("flags", "flags", "flags"), ("i", "rows"), ("i", "features"),
                                                        ("i", "targets"), ("i", "y_dtype")],
                                         outs=[("o_words", "form", "form", "8")]),
    "mojolearn_member_output_form_x": dict(cls=READ, ins=[("i", "family"), ("state", "state"), ("i", "op"),
                                                          ("flags", "flags", "flags"),
                                                          ("matrix", "x", "x", "0", "0", "x_dtype"), ("i", "targets"),
                                                          ("i", "y_dtype")],
                                           outs=[("o_words", "form", "form", "MOJOLEARN_X_FORM_WORDS")]),
    "mojolearn_member_y_word": dict(cls=PURE, ins=[("matrix", "y", "y", "0", "0", "y_dtype")],
                                    outs=[("o_i64", "word", "word")]),
    "mojolearn_member_call_form": dict(cls=READ, ins=[("i", "family"), ("state", "state"), ("i", "op"),
                                                      ("flags", "flags", "flags"),
                                                      ("matrix", "x", "x", "rows", "cols", "x_dtype"),
                                                      ("matrix", "y", "y", "y_rows", "y_cols", "y_dtype"),
                                                      ("i", "n_keywords")],
                                       outs=[("o_words", "form", "form", "MOJOLEARN_X_FORM_WORDS")]),
    "mojolearn_member_call_form_named": dict(
        cls=READ, ins=[("i", "family"), ("state", "state"), ("i", "op"), ("flags", "flags", "flags"),
                       ("matrix", "x", "x", "rows", "cols", "x_dtype"),
                       ("matrix", "y", "y", "y_rows", "y_cols", "y_dtype"),
                       named("keywords", "n_keywords", "keywords", texts="NULL", handles="NULL"), ("i", "n_arrays")],
        outs=[("o_words", "form", "form", "MOJOLEARN_X_FORM_WORDS")]),
    "mojolearn_member_list_counts": dict(cls=READ, ins=[("i", "family"), ("state", "state"), ("i", "op"),
                                                        ("flags", "flags", "flags"), ("skip", "cap")],
                                         outs=[("o_i64", "t", "t"), ("o_words", "counts", "counts", "cap")]),
    "mojolearn_member_export": dict(cls=READ, ins=[("i", "family"), ("state", "state"), ("i", "block"),
                                                   ("i", "flags"), ("skip", "dst_bytes")],
                                    outs=[("o_i64", "rows", "rows"), ("o_i64", "cols", "cols"),
                                          ("o_i64", "dtype", "dtype"), ("o_i64", "name", "name"),
                                          ("o_i64", "count", "count"),
                                          ("o_dst_sized", "dst", "dst", "dst_bytes", "-1", "rows", "cols", "dtype")]),
    "mojolearn_member_import": dict(cls=MUT, ins=[("i", "family"), ("state", "state"), ("i", "block"),
                                                  ("i", "flags"), ("matrix", "src", "src", "rows", "cols", "dtype"),
                                                  ("i", "classes")],
                                    after=["glue_probe_state(family, state);"]),
    "mojolearn_member_labels_restore": dict(cls=MUT, ins=[("i", "family"), ("state", "state"),
                                                          ("labels", "labels", "labels", "count", "dtype")],
                                            after=["glue_probe_state(family, state);"]),
    "mojolearn_model_save": dict(cls=READ, ins=[("i", "family"), ("state", "state"), ("skip", "cap")],
                                 outs=[("o_bytes", "bytes", "buf", "cap", "length")]),
    # THE LOADS of a model file: two entries, one canonical call ("model.load": bytes, device, expected class).
    # mojolearn_model_load_as with expected NULL or "" IS mojolearn_model_load (mojolearn_core.h); the C runner loads
    # with mojolearn_model_load, an adapter (Go) with _load_as. (w120b: they were two calls, so an adapter's load had no
    # recorded twin.) mojolearn_model_load's expected token is the no-class NULL.
    "mojolearn_model_load": dict(cls=NEW, canon="model.load",
                                 ins=[("bytes", "bytes", "bytes", "length"), ("i", "device"), ("t", "expected", "NULL")],
                                 outs=[("o_i64", "family", "family"), ("o_state", "state", "state")], after=NEW_AFTER),
    "mojolearn_model_format": dict(cls=PURE, ins=[("bytes", "bytes", "bytes", "length"), ("skip", "cap")],
                                   outs=[text_out(length="len")]),
    "mojolearn_state_save": dict(cls=READ, ins=[("i", "family"), ("state", "state"), ("skip", "cap")],
                                 outs=[("o_bytes", "bytes", "buf", "cap", "length")]),
    "mojolearn_state_load": dict(cls=NEW, ins=[("bytes", "bytes", "bytes", "length"), ("i", "device"),
                                               ("t", "expected")],
                                 outs=[("o_i64", "family", "family"), ("o_state", "state", "state")], after=NEW_AFTER),
    "mojolearn_state_class": dict(cls=PURE, ins=[("bytes", "bytes", "bytes", "length"), ("skip", "cap")],
                                  outs=[text_out(length="length_out")]),
    "mojolearn_model_load_as": dict(cls=NEW, canon="model.load",
                                    ins=[("bytes", "bytes", "bytes", "length"), ("i", "device"),
                                         ("t", "expected", "(expected != NULL && expected[0] ? expected : NULL)")],
                                    outs=[("o_i64", "family", "family"), ("o_state", "state", "state")],
                                    after=NEW_AFTER),
    "mojolearn_device_word": dict(cls=PURE, ins=[("t", "device"), ("i", "is_text")], outs=[("o_i64", "word", "word")]),
    "mojolearn_member_defaults": dict(cls=PURE, ins=[("i", "family"), ("i", "kind"), ("skip", "cap")],
                                      outs=[("o_i64", "n", "n"), ("o_doubles", "dst", "dst", "cap")]),
    "mojolearn_member_shape": dict(cls=READ, ins=[("i", "family"), ("state", "state")],
                                   outs=[("o_i64", "features", "features"), ("o_i64", "outputs", "outputs"),
                                         ("o_i64", "classes", "classes")]),
    "mojolearn_estimator_count": dict(cls=PURE),
    "mojolearn_estimator_name": dict(cls=PURE, ins=[("i", "index"), ("skip", "cap")],
                                     outs=[("o_text_trunc", "text", "buf", "cap", "length")]),
    "mojolearn_estimator_describe": dict(cls=PURE, ins=[("t", "name")],
                                         outs=[("o_i64", "family", "family"), ("o_i64", "kind", "kind"),
                                               ("o_i64", "n_params", "n_params")]),
    "mojolearn_estimator_param": dict(cls=PURE, ins=[("t", "name"), ("i", "index"), ("skip", "name_cap"),
                                                     ("skip", "text_cap")],
                                      outs=[("o_text", "name", "name_buf", "name_cap", "NULL"),
                                            ("o_i64", "reads", "reads"), ("o_i64", "default_kind", "default_kind"),
                                            ("o_f64", "default_number", "default_number"),
                                            ("o_text", "default_text", "text_buf", "text_cap", "NULL")]),
    # THE CONSTRUCTIONS: three entries, one canonical call ("estimator.new": name, values, arrays, x)
    "mojolearn_estimator_new_named": dict(cls=NEW, canon="estimator.new",
                                          ins=[("t", "name"), named(handles="NULL"), NO_BLOCK, NO_X],
                                          outs=[("o_i64", "family", "family"), ("o_state", "state", "state")],
                                          after=NEW_AFTER),
    "mojolearn_estimator_new_with_handles": dict(cls=NEW, canon="estimator.new",
                                                 ins=[("t", "name"), named(), NO_BLOCK, NO_X],
                                                 outs=[("o_i64", "family", "family"), ("o_state", "state", "state")],
                                                 after=NEW_AFTER),
    "mojolearn_estimator_new_with_block": dict(
        cls=NEW, canon="estimator.new",
        ins=[("t", "name"), named(),
             ("block", "arrays", "n_arrays", "array_keys", "arrays", "ranks", "shapes", "array_dtypes"),
             ("matrix", "x", "x", "rows", "cols", "x_dtype")],
        outs=[("o_i64", "family", "family"), ("o_state", "state", "state")], after=NEW_AFTER),
    "mojolearn_estimator_new_framework": dict(cls=NEW, ins=[("t", "framework"), ("t", "model"), ("t", "mode"),
                                                            named()],
                                              outs=[("o_i64", "family", "family"), ("o_state", "state", "state")],
                                              after=NEW_AFTER),
    "mojolearn_estimator_method": dict(
        cls=PURE, ins=[("t", "estimator"), ("t", "method"),
                       ("raw", 'if (method == NULL) gi_i64(&c, "index", index);', ["index"]), ("skip", "name_cap")],
        outs=[("o_text", "name", "name_buf", "name_cap", "NULL"), ("o_i64", "count", "count"), ("o_i64", "op", "op"),
              ("o_i64", "fit_output", "fit_output"), ("o_i64", "inputs", "inputs"), ("o_i64", "output", "output"),
              ("o_i64", "output_dtype", "output_dtype"), ("o_i64", "role", "role"), ("o_i64", "query", "query")]),
    "mojolearn_estimator_attribute_info": dict(
        cls=PURE, ins=[("t", "estimator"), ("t", "attribute"),
                       ("raw", 'if (attribute == NULL) gi_i64(&c, "index", index);', ["index"]),
                       ("skip", "name_cap")],
        outs=[("o_text", "name", "name_buf", "name_cap", "NULL"), ("o_i64", "count", "count"),
              ("o_i64", "rank", "rank"), ("o_i64", "dtype", "dtype")]),
    "mojolearn_estimator_attribute": dict(
        cls=READ, ins=[("t", "estimator"), ("state", "state"), ("t", "attribute"), ("skip", "dst_bytes"),
                       ("skip", "dst_dtype")],
        outs=[("o_i64", "rows", "rows"), ("o_i64", "cols", "cols"), ("o_i64", "dtype", "dtype"),
              ("o_dst_sized", "dst", "dst", "dst_bytes", "dst_dtype", "rows", "cols", "dtype")],
        # the attribute's reads an adapter asks (present, form, items, shape) are probed BEFORE the real read, as the
        # member call's are: an `after` probe runs only on success, so a refused read (an unfitted state, an attribute
        # this model does not have: the cases' AttributeErrors) recorded no form, and an adapter that asks the form
        # first matched nothing (Go glue test, second execution: 16 attribute_form lines). Before the call, the probes'
        # own refusals cannot replace the refusal text the C runner reads after it.
        before=["glue_probe_attribute(estimator, state, attribute);"]),
    "mojolearn_estimator_method_for": dict(cls=READ, ins=[("state", "state"), ("i", "method"), named()],
                                           outs=[("o_i64", "chosen", "chosen")]),
    "mojolearn_estimator_method_output": dict(cls=PURE, ins=[("t", "estimator"), ("t", "method"), ("i", "index"),
                                                             ("skip", "cap")],
                                              outs=[("o_text", "name", "name_buf", "cap", "NULL"),
                                                    ("o_i64", "n_outputs", "n_outputs"), ("o_i64", "dtype", "dtype"),
                                                    ("o_i64", "rank", "rank")]),
    "mojolearn_estimator_attribute_items": dict(
        cls=READ, ins=[("t", "estimator"), ("state", "state"), ("t", "attribute"),
                       ("raw", 'gi_i64(&c, "items_in", (items != NULL && *items == MOJOLEARN_ITEMS_REFUSE) ? '
                               'MOJOLEARN_ITEMS_REFUSE : 0);', ["items"])],
        outs=[("o_i64", "items", "items")]),
    "mojolearn_estimator_attribute_form": dict(cls=READ, ins=[("t", "estimator"), ("state", "state"),
                                                              ("t", "attribute")],
                                               outs=[("o_words", "form", "form", "6")]),
    "mojolearn_estimator_attribute_item": dict(
        cls=READ, ins=[("t", "estimator"), ("state", "state"), ("t", "attribute"), ("i", "item"),
                       ("skip", "dst_bytes"), ("skip", "dst_dtype")],
        outs=[("o_i64", "rows", "rows"), ("o_i64", "cols", "cols"), ("o_i64", "dtype", "dtype"),
              ("o_dst_sized", "dst", "dst", "dst_bytes", "dst_dtype", "rows", "cols", "dtype")]),
    "mojolearn_estimator_attribute_shape": dict(cls=READ, ins=[("t", "estimator"), ("state", "state"),
                                                               ("t", "attribute")],
                                                outs=[("o_i64", "rank", "rank"),
                                                      ("o_words", "extents", "extents", "3")]),
    "mojolearn_estimator_attribute_shape_n": dict(cls=READ, ins=[("t", "estimator"), ("state", "state"),
                                                                 ("t", "attribute"), ("skip", "capacity")],
                                                  outs=[("o_i64", "rank", "rank"),
                                                        ("o_words", "extents", "extents", "capacity")]),
    "mojolearn_estimator_result": dict(cls=READ, ins=[("state", "state"), ("t", "name")],
                                       outs=[("o_result", "result", "result")]),
    "mojolearn_estimator_present": dict(cls=READ, ins=[("state", "state"), ("t", "name")],
                                        outs=[("o_result", "result", "result")]),
    "mojolearn_estimator_clone": dict(cls=NEW, ins=[("state", "state")],
                                      outs=[("o_i64", "family", "family"), ("o_state", "clone", "clone")],
                                      after=["glue_probe_state(family ? *family : -1, clone ? *clone : 0);"]),
    "mojolearn_estimator_class": dict(cls=READ, ins=[("state", "state"), ("skip", "cap")], outs=[text_out()]),
    "mojolearn_estimator_model_format": dict(cls=PURE, ins=[("t", "estimator"), ("skip", "cap")], outs=[text_out()]),
    "mojolearn_estimator_closed_text": dict(
        cls=PURE, ins=[("t", "estimator"),
                       ("raw", 'gi_i64(&c, "as_refusal", buf == NULL && cap == -1);', ["cap"])],
        outs=[text_out()]),
    "mojolearn_estimator_set_params": dict(cls=MUT, ins=[("state", "state"), named()],
                                           after=["glue_probe_state(-1, state);"]),
    "mojolearn_estimator_get_param": dict(
        cls=READ, ins=[("state", "state"), ("t", "key"), ("skip", "text_cap")],
        outs=[("o_i64", "kind", "kind"), ("o_f64", "number", "number"), ("o_i64", "integer", "integer"),
              ("o_text", "text", "text_buf", "text_cap", "text_length"), ("o_stateword", "handle", "handle")],
        after=["glue_probe_param(state, key);"]),
    "mojolearn_estimator_param_names": dict(cls=READ, ins=[("state", "state"), ("i", "deep"), ("skip", "cap")],
                                            outs=[text_out(), ("o_i64", "count", "count")]),
    "mojolearn_estimator_get_param_items": dict(
        cls=READ, ins=[("state", "state"), ("t", "key"),
                       ("raw", 'gi_i64(&c, "numbers_order", numbers_cap < 0);', ["numbers_cap"]),
                       ("raw", 'gi_i64(&c, "integers_order", integers_cap < 0);', ["integers_cap"]),
                       ("skip", "texts_cap")],
        outs=[("o_i64", "count", "count"),
              ("o_doubles", "numbers", "numbers", "(numbers_cap < 0 ? -numbers_cap : numbers_cap)"),
              ("o_words", "integers", "integers", "(integers_cap < 0 ? -integers_cap : integers_cap)"),
              ("o_text", "texts", "texts_buf", "texts_cap", "texts_length")]),
    "mojolearn_estimator_get_param_sizes": dict(cls=READ, ins=[("state", "state"), ("t", "key")],
                                                outs=[("o_i64", "n_numbers", "n_numbers"),
                                                      ("o_i64", "n_integers", "n_integers"),
                                                      ("o_i64", "texts_length", "texts_length")]),
    "mojolearn_estimator_get_params": dict(cls=READ, ins=[("state", "state"), ("i", "deep")],
                                           outs=[("o_result", "result", "result")]),
    "mojolearn_estimator_get_param_times": dict(cls=READ, ins=[("state", "state"), ("t", "key"), ("i", "unit"),
                                                               ("i", "unit_count"), ("i", "flags"),
                                                               ("skip", "ticks_cap")],
                                                outs=[("o_i64", "count", "count"),
                                                      ("o_words", "ticks", "ticks", "ticks_cap")]),
    "mojolearn_estimator_grid": dict(cls=MUT, ins=[("state", "state"), ("i", "grid"), ("t", "key"),
                                                   named(keys="NULL")],
                                     after=["glue_probe_state(-1, state);"]),
    "mojolearn_estimator_folds": dict(cls=MUT, ins=[("state", "state"), ("i", "fold"),
                                                    ("i64s", "train", "train", "n_train"),
                                                    ("i64s", "test", "test", "n_test")]),
    "mojolearn_estimator_notice": dict(cls=READ, ins=[("i", "family"), ("state", "state"), ("i", "index"),
                                                      ("skip", "cap")],
                                       outs=[text_out(), ("o_i64", "category", "category"),
                                             ("o_i64", "count", "count")]),
    "mojolearn_function_count": dict(cls=PURE),
    "mojolearn_function_name": dict(cls=PURE, ins=[("i", "index"), ("skip", "cap")],
                                    outs=[("o_text_trunc", "text", "buf", "cap", "length")]),
    "mojolearn_function_find": dict(cls=PURE, ins=[("t", "name")], outs=[("o_i64", "function", "function")]),
    "mojolearn_function_describe": dict(cls=PURE, ins=[("i", "function")],
                                        outs=[("o_i64", "n_params", "n_params"), ("o_i64", "n_arrays", "n_arrays"),
                                              ("o_i64", "n_outputs", "n_outputs"), ("o_i64", "devices", "devices"),
                                              ("o_i64", "modes", "modes"), ("o_i64", "flags", "flags")]),
    "mojolearn_function_param": dict(cls=PURE, ins=[("i", "function"), ("i", "index"), ("skip", "name_cap"),
                                                    ("skip", "text_cap")],
                                     outs=[("o_text", "name", "name_buf", "name_cap", "NULL"),
                                           ("o_i64", "reads", "reads"), ("o_i64", "default_kind", "default_kind"),
                                           ("o_f64", "default_number", "default_number"),
                                           ("o_text", "default_text", "text_buf", "text_cap", "NULL")]),
    "mojolearn_function_array": dict(cls=PURE, ins=[("i", "function"), ("i", "index"), ("skip", "cap")],
                                     outs=[("o_text", "name", "name_buf", "cap", "NULL"),
                                           ("o_i64", "dtypes", "dtypes"), ("o_i64", "rank", "rank"),
                                           ("o_i64", "optional", "optional")]),
    "mojolearn_function_output": dict(cls=PURE, ins=[("i", "function"), ("i", "index"), ("skip", "cap")],
                                      outs=[("o_text", "name", "name_buf", "cap", "length"),
                                            ("o_i64", "kind", "kind"), ("o_i64", "dtype", "dtype"),
                                            ("o_i64", "rank", "rank")]),
    "mojolearn_function_outputs": dict(
        cls=READ, ins=[("set", "c.function = function;"), ("i", "function"), named(),
                       ("shapes", "arrays", "n_arrays", "array_keys", "ranks", "shapes", "NULL")],
        outs=[("o_words", "dst_ranks", "dst_ranks", "glue_n_outputs(function)"),
              ("o_words", "dst_shapes", "dst_shapes", "8 * glue_n_outputs(function)"),
              ("o_words", "dst_dtypes", "dst_dtypes", "glue_n_outputs(function)")]),
    "mojolearn_function_output_dtypes": dict(
        cls=PURE, ins=[("i", "function"), ("shapes", "arrays", "n_arrays", "array_keys", "NULL", "NULL", "array_dtypes"),
                       ("i64s", "dst_in", "dst_dtypes", "n_dst")],
        outs=[("o_words", "dst_dtypes", "dst_dtypes", "n_dst")]),
    "mojolearn_function_call_form": dict(
        cls=READ, ins=[("set", "c.function = function;"), ("i", "function"), named(),
                       ("shapes", "arrays", "n_arrays", "array_keys", "ranks", "shapes", "array_dtypes")],
        outs=[("o_words", "dst_ranks", "dst_ranks", "glue_n_outputs(function)"),
              ("o_words", "dst_shapes", "dst_shapes", "8 * glue_n_outputs(function)"),
              ("o_words", "dst_dtypes", "dst_dtypes", "glue_n_outputs(function)"),
              ("o_words", "dst_forms", "dst_forms", "glue_n_outputs(function)")]),
    "mojolearn_function_call": dict(
        cls=READ, ins=[("set", "c.function = function;"), ("i", "function"), named(),
                       ("block", "arrays", "n_arrays", "array_keys", "arrays", "ranks", "shapes", "dtypes"),
                       ("skip", "dst_ranks"), ("skip", "dst_shapes"), ("skip", "dst_dtypes")],
        outs=[("o_dsts", "dsts", "n_dst", "dsts", "dst_ranks", "dst_shapes", "dst_dtypes"),
              ("o_doubles", "values", "values", "n_values"), ("o_result", "result", "result")]),
    "mojolearn_result_digest": dict(cls=READ, ins=[("result", "result"), ("t", "name"), ("skip", "cap")],
                                    outs=[text_out()]),
    "mojolearn_verify_count": dict(cls=PURE),
    "mojolearn_verify_name": dict(cls=PURE, ins=[("i", "lane"), ("skip", "cap")],
                                  outs=[text_out(), ("o_i64", "kind", "kind")]),
    "mojolearn_verify_find": dict(cls=PURE, ins=[("t", "name")], outs=[("o_i64", "lane", "lane")]),
    "mojolearn_verify_run": dict(cls=PURE, ins=[("i", "lane"), ("i", "flags")],
                                 outs=[("o_result", "result", "result")]),
    "mojolearn_verify_coverage": dict(cls=PURE, outs=[("o_result", "result", "result")]),
    "mojolearn_estimator_set_attribute": dict(cls=MUT, ins=[("t", "estimator"), ("state", "state"),
                                                            ("t", "attribute"),
                                                            ("matrix", "src", "src", "rows", "cols", "dtype")],
                                              after=["glue_probe_state(-1, state);"]),
    "mojolearn_estimator_attribute_item_shaped": dict(
        cls=READ, ins=[("t", "estimator"), ("state", "state"), ("t", "attribute"), ("i", "item"),
                       ("skip", "dst_bytes"), ("skip", "dst_dtype")],
        outs=[("o_i64", "rows", "rows"), ("o_i64", "cols", "cols"), ("o_i64", "dtype", "dtype"),
              ("o_i64", "rank", "rank"), ("o_words", "extents", "extents", "8"),
              ("o_dst_sized", "dst", "dst", "dst_bytes", "dst_dtype", "rows", "cols", "dtype")]),
    "mojolearn_estimator_get_param_shape": dict(cls=READ, ins=[("state", "state"), ("t", "key")],
                                                outs=[("o_i64", "rank", "rank"), ("o_words", "extents", "extents", "2"),
                                                      ("o_i64", "container", "container")]),
    "mojolearn_estimator_get_param_tree": dict(
        cls=READ, ins=[("state", "state"), ("t", "key"), ("skip", "texts_cap")],
        outs=[("o_i64", "n_nodes", "n_nodes"), ("o_words", "words", "words", "2 * (n_nodes ? *n_nodes : 0)"),
              ("o_doubles", "doubles", "doubles", "(n_nodes ? *n_nodes : 0)"),
              ("o_bytes", "texts", "texts_buf", "texts_cap", "texts_length")]),
}

# ---- the parse of a parameter list ----------------------------------------------------------------------------------

_PARAM = re.compile(r"^(.*?)(\w+)$")


def params_of(plist):
    """[(type, name)] of a header parameter list ("void": none)."""
    plist = plist.strip()
    if plist in ("", "void"):
        return []
    out = []
    for part in plist.split(","):
        part = " ".join(part.split())
        m = _PARAM.match(part)
        if m is None:
            raise SystemExit("gen_glue_lib: cannot read the parameter %r" % part)
        out.append((m.group(1).strip(), m.group(2)))
    return out


class TableError(Exception):
    pass


_IDENT = re.compile(r"\b[A-Za-z_]\w*\b")


def _uses(exprs, names):
    """The parameter names the C expressions read."""
    used = set()
    for e in exprs:
        used |= set(_IDENT.findall(e)) & names
    return used


def _c(s):
    return '"%s"' % s


def render_input(spec):
    kind = spec[0]
    if kind in ("i", "f", "t", "state", "result"):
        label = spec[1]
        expr = spec[2] if len(spec) > 2 else spec[1]
        fn = {"i": "gi_i64", "f": "gi_f64", "t": "gi_text", "state": "gi_state", "result": "gi_result"}[kind]
        return "    %s(&c, %s, %s);" % (fn, _c(label), expr), [expr]
    if kind == "skip":
        return "    (void)%s;" % spec[1], [spec[1]]
    if kind == "set":
        return "    " + spec[1], [spec[1]]
    if kind == "raw":
        return "    " + spec[1], [spec[1]] + list(spec[2])
    if kind in ("bytes", "i64s", "f64s"):
        return "    gi_%s(&c, %s, %s, %s);" % (kind, _c(spec[1]), spec[2], spec[3]), list(spec[2:4])
    if kind == "matrix":
        return "    gi_matrix(&c, %s, %s, %s, %s, %s);" % ((_c(spec[1]),) + tuple(spec[2:6])), list(spec[2:6])
    if kind == "vector":
        return "    gi_vector(&c, %s, %s, %s, %s);" % ((_c(spec[1]),) + tuple(spec[2:5])), list(spec[2:5])
    if kind == "labels":
        return "    gi_labels(&c, %s, %s, %s, %s);" % ((_c(spec[1]),) + tuple(spec[2:5])), list(spec[2:5])
    if kind == "named":
        return ("    gi_named(&c, %s, %s, %s, %s, %s, %s, %s, %s, %s);" % ((_c(spec[1]),) + tuple(spec[2:10])),
                list(spec[2:10]))
    if kind == "block":
        return ("    gi_block(&c, %s, %s, %s, %s, %s, %s, %s);" % ((_c(spec[1]),) + tuple(spec[2:8])), list(spec[2:8]))
    if kind == "shapes":
        return ("    gi_shapes(&c, %s, %s, %s, %s, %s, %s);" % ((_c(spec[1]),) + tuple(spec[2:7])), list(spec[2:7]))
    if kind == "op":
        return "    gi_member_op(&c, %s, %s, %s);" % tuple(spec[1:4]), list(spec[1:4])
    if kind == "classes":
        return "    gi_classes(&c, %s);" % spec[1], [spec[1]]
    if kind == "flags":
        return "    gi_flags(&c, %s, %s);" % (_c(spec[1]), spec[2]), [spec[2]]
    raise TableError("unknown input role %r" % (spec,))


def render_output(spec):
    kind = spec[0]
    if kind in ("o_i64", "o_f64", "o_state", "o_stateword", "o_result"):
        fn = {"o_i64": "go_i64", "o_f64": "go_f64", "o_state": "go_new_state", "o_stateword": "go_state_word",
              "o_result": "go_new_result"}[kind]
        return "        %s(&c, %s, %s);" % (fn, _c(spec[1]), spec[2]), [spec[2]]
    if kind in ("o_words", "o_doubles"):
        fn = "go_words" if kind == "o_words" else "go_doubles"
        return "        %s(&c, %s, %s, %s);" % (fn, _c(spec[1]), spec[2], spec[3]), list(spec[2:4])
    if kind in ("o_text", "o_text_trunc"):
        trunc = 1 if kind == "o_text_trunc" else 0
        return ("        go_text(&c, %s, %s, %s, %s, %d);" % (_c(spec[1]), spec[2], spec[3], spec[4], trunc),
                list(spec[2:5]))
    if kind == "o_bytes":
        return "        go_bytes(&c, %s, %s, %s, %s);" % ((_c(spec[1]),) + tuple(spec[2:5])), list(spec[2:5])
    if kind == "o_dst":
        return "        go_dst(&c, %s, %s, %s, %s, %s);" % ((_c(spec[1]),) + tuple(spec[2:6])), list(spec[2:6])
    if kind == "o_dst_sized":
        return ("        go_dst_sized(&c, %s, %s, %s, %s, %s, %s, %s);" % ((_c(spec[1]),) + tuple(spec[2:8])),
                list(spec[2:8]))
    if kind == "o_dsts":
        return ("        go_dsts(&c, %s, %s, %s, %s, %s, %s);" % ((_c(spec[1]),) + tuple(spec[2:7])), list(spec[2:7]))
    if kind == "o_names":
        return "        glue_member_names(&c, %s, %s);" % (spec[1], spec[2]), list(spec[1:3])
    raise TableError("unknown output role %r" % (spec,))


def render_function(name, params, role):
    """One generated wrapper (WRAPPED: named glue_gen_<name>, the runtime exports the function)."""
    plist = ", ".join("%s %s" % (t, n) if not t.endswith("*") else "%s%s" % (t, n) for t, n in params) or "void"
    args = ", ".join(n for _t, n in params)
    names = {n for _t, n in params}
    export = ("glue_gen_" + name) if name in WRAPPED else name
    lines = ["int64_t %s(%s) {" % (export, plist)]
    if name in UNSERVED:
        lines += ["#ifdef GLUE_RECORDER",
                  "    static int64_t (*real_fn)(%s) = 0;" % plist,
                  "    if (real_fn == 0) real_fn = (int64_t (*)(%s))glue_real(%s);" % (plist, _c(name)),
                  "    return real_fn(%s);" % args,
                  "#else"]
        lines += ["    (void)%s;" % n for n in sorted(names)]
        lines += ["    return glue_unserved(%s);" % _c(name), "#endif", "}", ""]
        return "\n".join(lines)
    cls = role.get("cls", PURE)
    canon = role.get("canon", name)
    used = set()
    lines.append("    glue_call c;")
    lines.append("    glue_begin(&c, %s, %s, %s);" % (_c(name), _c(canon), cls))
    if cls == MEMBER_CLS:
        used.add("op")
    for spec in role.get("ins", []):
        text, exprs = render_input(spec)
        lines.append(text)
        used |= _uses(exprs, names)
    lines.append("    int64_t rc;")
    lines.append("#ifdef GLUE_RECORDER")
    before = role.get("before", [])
    if before:
        lines.append("    if (!glue_probing()) {")
        for b in before:
            lines.append("        " + b)
            used |= _uses([b], names)
        lines.append("    }")
    lines.append("    static int64_t (*real_fn)(%s) = 0;" % plist)
    lines.append("    if (real_fn == 0) real_fn = (int64_t (*)(%s))glue_real(%s);" % (plist, _c(name)))
    lines.append("    rc = real_fn(%s);" % args)
    lines.append("#else")
    lines.append("    rc = glue_lookup(&c);")
    lines.append("#endif")
    outs = role.get("outs", [])
    if outs:
        lines.append("    if (glue_answered(&c, rc)) {")
        for spec in outs:
            text, exprs = render_output(spec)
            lines.append(text)
            used |= _uses(exprs, names)
        lines.append("    }")
    lines.append("    rc = glue_end(&c, rc);")
    after = role.get("after", [])
    if after:
        lines.append("#ifdef GLUE_RECORDER")
        lines.append("    if ((rc == 0 || rc == MOJOLEARN_NOTICED) && !glue_probing()) {")
        for a in after:
            lines.append("        " + a)
            used |= _uses([a], names)
        lines.append("    }")
        lines.append("#endif")
    lines.append("    return rc;")
    lines.append("}")
    lines.append("")
    missing = sorted(names - used)
    if missing:
        raise TableError("%s: the role table states no role for %s" % (name, ", ".join(missing)))
    return "\n".join(lines)


def runtime_definitions(text):
    """The mojolearn_* functions glue_runtime.c defines (comments removed first)."""
    return set(gen_capi_stub.stub_definitions(text))


def check(functions, defined):
    """The table against the header and the runtime: every header function has exactly one place."""
    names = [n for n, _p in functions]
    errors = []
    for n in names:
        places = [n in ROLES, n in SPECIAL, n in UNSERVED]
        if sum(places) != 1:
            errors.append("%s: in %d of ROLES / SPECIAL / UNSERVED (exactly one)" % (n, sum(places)))
        if n in SPECIAL and n not in defined:
            errors.append("%s: SPECIAL, but glue_runtime.c does not define it" % n)
        if n in WRAPPED and n not in defined:
            errors.append("%s: WRAPPED, but glue_runtime.c does not export it" % n)
        if n in WRAPPED and n not in ROLES:
            errors.append("%s: WRAPPED needs its role" % n)
        if n in ROLES and n in defined and n not in WRAPPED:
            errors.append("%s: generated and defined by glue_runtime.c" % n)
    for n in sorted(set(ROLES) | SPECIAL | UNSERVED):
        if n not in names:
            errors.append("%s: in the table, not in the header" % n)
    for n in sorted(defined):
        if n not in names:
            errors.append("%s: glue_runtime.c defines a function the header does not declare" % n)
    return errors


def render(functions):
    out = [
        "/* SPDX-License-Identifier: Apache-2.0",
        " * GENERATED by tools/ops/gen_glue_lib.py from src/capi/mojolearn_core.h and its role table: do not edit.",
        " * The generic exports of the glue recorder (-DGLUE_RECORDER) and stand-in (docs/ADAPTERS_GLUE_TESTS.md). */",
        '#include "glue.h"',
        "",
        "#include <stddef.h>",
        "",
        "int64_t glue_unserved(const char *name);",
        "",
    ]
    for name, plist in functions:
        if name in SPECIAL:
            continue
        out.append(render_function(name, params_of(plist), ROLES.get(name, {})))
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--header", default=HEADER)
    p.add_argument("--runtime", default=RUNTIME)
    p.add_argument("--out")
    p.add_argument("--list", action="store_true")
    a = p.parse_args(argv)
    functions = gen_capi_stub.header_functions(gen_capi_stub.header_text(a.header))
    with open(a.runtime, encoding="utf-8") as f:
        defined = runtime_definitions(f.read())
    errors = check(functions, defined)
    if errors:
        raise SystemExit("gen_glue_lib: the role table and the header differ:\n  " + "\n  ".join(errors))
    if a.list:
        for name, _plist in functions:
            if name in SPECIAL:
                print("special %s" % name)
            elif name in UNSERVED:
                print("unserved %s" % name)
            else:
                role = ROLES[name]
                print("%s %s %s" % (role.get("cls", PURE), name, role.get("canon", name)))
        return 0
    if not a.out:
        p.error("--out is required (or --list)")
    try:
        text = render(functions)
    except TableError as e:
        raise SystemExit("gen_glue_lib: %s" % e)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, a.out)
    print("gen_glue_lib: %d header functions: %d generated (%d wrapped), %d hand-written, %d unserved -> %s"
          % (len(functions), len(functions) - len(SPECIAL), len(WRAPPED), len(SPECIAL), len(UNSERVED), a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())

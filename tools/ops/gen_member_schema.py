#!/usr/bin/env python3
"""THE ESTIMATOR SCHEMA GENERATOR (lane CAPI, 2026-12-05; the reader pass, lane SCHEMA-GEN, 2026-12-06).

core/schema/<family>.json is the single source of truth of a public estimator's hyperparameters (names as the
Python surface spells them, readings, defaults, the refusal texts and order of the Python door, the NEW-word
packing), its methods (member operations, input / output roles) and its fitted attributes (export blocks).
THE GRAMMAR is docs/plans/SCHEMA_READER_SPEC.md section 0 (rule zero, the keys of every level, their values) and
section 1 (one name per capability, C1 .. C37); this file is its implementation. This tool reads every file
(imports nothing of the package, compiles nothing) and writes:

    THE TABLE core reads (core/member_schema.mojo packs named values with it; the structs are
    core/member_schema_types.mojo), as PACKED DATA since lane w55-schema-tables (2026-12-13; the note above
    `packed_outputs`; the format is tools/ops/packed_rows.py's):
    core/member_schema_rows_<unit>.mojo   each unit's estimators as packed rows (tools/ops/capi_units.json says which
                                          unit owns an estimator's family), core/member_schema_rows_front.mojo the rest
    core/member_schema_rows.mojo          the single library's form of `schema_packed_row` (every rows module)
    core/member_schema_decode.mojo        the one decoder (written from core/member_schema_types.mojo's fields)
    core/member_schema_directory.mojo     the count, the names, families and kinds, each family's unit (lane w622: in a
                                          split build compiled by the `index` unit only)
    core/member_schema_index_names.mojo   SCHEMA_INDEX_* (core/member_schema_index.mojo is hand-written since lane w622)
    core/member_schema_dispatch.mojo      the generated `schema_finish` / `schema_hook` dispatch (C16, C18)
    core/member_schema_table.mojo         the count, the SCHEMA_FIT_FLAG_* constants (C19) and the two forwarding
                                          functions the C root and the checks name
    core/member_schema_hash.mojo          SCHEMA_HASH, the hash of the whole schema, and nothing else
    capi/mojolearn_estimators.h       the C section: one #define set per estimator, and its parameters,
                                      methods and attributes as a comment table (included by mojolearn_core.h)
    capi/mojolearn_api.json           THE MANIFEST: the adapter-facing view every language's wrappers are generated
                                      from (tools/ops/gen_adapters.py). No door-internal text and no word number.
    (THE CONFORMANCE CASES (language-neutral), two fixtures (C29), a "skip" for an estimator the C path does not
    serve yet (c_pending, unrouted): `conformance_text`, built in memory by tools/ops/gen_function_schema.py, which
    writes them into capi/tests/conformance.d, the one case file every runner and tool reads. Lane cases-one,
    2026-12-10: capi/tests/conformance.json, their JSON copy, is no file any more.)
    (and CHECKS, also in --check, the schema's own cross references: `made_by_problems`. Until lane old-python-core
    r3 G (2026-12-08) it also compared every estimator's signature, the constants' values and the layout with the
    old Python package (bindings/mojolearn, read with ast); that package is deleted, the schema is the one source,
    and the layout and admit keyword docs it gave live in core/schema/layout/)

    python3 tools/ops/gen_member_schema.py            write them
    python3 tools/ops/gen_member_schema.py --check    rc 1 when a file differs from what the JSON gives
                                                      (tools/ops/merge_checks.sh `schema`), or a JSON is invalid

RULE ZERO (C1): `load()` refuses, naming file, estimator, param / method / attribute and key, every unknown key at
every level, every unknown value of an enumerated key, every unknown {placeholder} (or one used in a text that may
not carry it) and every value of the wrong JSON shape. It COLLECTS every problem of every file before it stops, so
one run lists them all (rc 1, one "RULE ZERO" line each). No key is read that is not in an allow-list below.

The families are independent units, and so are the rows modules (one per library unit), but the whole run reads a
few megabytes of JSON and writes about two of text in seconds on one core, with one text pool every estimator's
builder adds to in table order (the pool's indexes are that order): serial by nature, no host is rented for it.
"""
import argparse
import copy
import hashlib
import importlib.util
import json
import math
import re
import sys
import types
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:  # (audit w622a: tools/ops/member_leaves.py, its sibling)
    sys.path.append(str(Path(__file__).resolve().parent))
import member_leaves as _LEAVES  # noqa: E402  (the one reader of the family and notice leaves)
import abi_files as _ABI_FILES  # noqa: E402  (the one reader of the member interface's files)

REPO = Path(__file__).resolve().parents[2]
#: the Mojo import root (2026-12-09, the move under src/): every input and output of this generator is under it, and
#: its messages and generated comments name them import-root-relative, as before
SRC = REPO / "src"
SCHEMA_DIR = SRC / "core" / "schema"
MOJO_OUT = SRC / "core" / "member_schema_table.mojo"
C_OUT = SRC / "capi" / "mojolearn_estimators.h"
API_OUT = SRC / "capi" / "mojolearn_api.json"
#: audit w513a: the internal estimators' manifest entries (`internal_text`; read by tools/ops/gen_verify_table.py only)
INTERNAL_OUT = SRC / "capi" / "tests" / "internal_estimators.json"
CAPI_ABI = SRC / "capi" / "capi_abi.mojo"
ROUTE_RESOLVE = SRC / "core" / "member_route_resolve.mojo"
ROUTE_RULE = SRC / "core" / "member_route_rule.mojo"
DEVICE_ROUTE = SRC / "core" / "device_route.mojo"
FAMILIES = SRC / "core" / "member_families.mojo"
MEMBER_DTYPES = SRC / "core" / "member_dtypes.mojo"
SCHEMA_TYPES = SRC / "core" / "member_schema_types.mojo"

# ---- THE WORDS (docs/plans/SCHEMA_READER_SPEC.md 2.1; core/member_schema_types.mojo defines them and
# `core_words_agree` checks every one this file writes)

# value kinds, in SCHEMA_VALUE_* order; a param's "kind_texts" lists the first five (the Python kinds), a sixth
# (NUMBERS), seventh (ARRAY) and eighth (DICT) may be given, else they are derived (`kind_texts`)
KIND_WORDS = ["SCHEMA_VALUE_INT", "SCHEMA_VALUE_FLOAT", "SCHEMA_VALUE_BOOL", "SCHEMA_VALUE_TEXT", "SCHEMA_VALUE_NONE",
              "SCHEMA_VALUE_NUMBERS", "SCHEMA_VALUE_ARRAY", "SCHEMA_VALUE_DICT",
              # pass 3 (docs/plans/C_LIBRARY_PASS3_SPEC.md 3.3, ABI 9): MOJOLEARN_VALUE_ESTIMATOR 8 (a state handle of
              # this library) and MOJOLEARN_VALUE_ESTIMATOR_LIST 9 (n handles, -1 'drop', -2 'passthrough')
              "SCHEMA_VALUE_ESTIMATOR", "SCHEMA_VALUE_ESTIMATOR_LIST"]
VALUE_KIND_COUNT = 10
READS = {"ignored": "SCHEMA_IGNORED", "truthy": "SCHEMA_TRUTHY", "number": "SCHEMA_NUMBER", "enum": "SCHEMA_ENUM",
         "mode": "SCHEMA_MODE", "device": "SCHEMA_DEVICE", "refuse_unless_default": "SCHEMA_REFUSE_UNLESS_DEFAULT",
         "max_leaves": "SCHEMA_MAX_LEAVES", "max_features": "SCHEMA_MAX_FEATURES", "numbers": "SCHEMA_NUMBERS",
         "number_list": "SCHEMA_NUMBER_LIST", "int_list": "SCHEMA_INT_LIST", "array": "SCHEMA_ARRAY",
         "dict": "SCHEMA_DICT", "union": "SCHEMA_UNION", "hook": "SCHEMA_HOOK",
         # pass 3 (C_LIBRARY_PASS3_SPEC.md 3.3, grammar C46-C51 in the order of its table)
         "estimator": "SCHEMA_ESTIMATOR", "estimator_list": "SCHEMA_ESTIMATOR_LIST", "param_grid": "SCHEMA_PARAM_GRID",
         "scorer": "SCHEMA_SCORER", "cv": "SCHEMA_CV", "program": "SCHEMA_PROGRAM",
         # lane wire-gen (docs/plans/WIRE_WAVE1_CONTRACT.md G1): C52 a session-relative tensor id (or a list of them,
         # "list": true); nn3's named arrays delivered to a method's named array block at construction
         # ("delivered_by")
         "tensor": "SCHEMA_TENSOR", "named_arrays": "SCHEMA_NAMED_ARRAYS",
         # lane integ2 (nn2b2 W1): Python's `params` (an array or a list of arrays) the adapter KEEPS and hands to the
         # hidden "delivered_by" method after NEW and as the leading INOUT arrays ("held": true) of every step; to the
         # core the same reading as named_arrays (no value: refused by name)
         "held_arrays": "SCHEMA_NAMED_ARRAYS"}
READ_CODES = {"SCHEMA_IGNORED": 0, "SCHEMA_TRUTHY": 1, "SCHEMA_NUMBER": 2, "SCHEMA_ENUM": 3, "SCHEMA_MODE": 4,
              "SCHEMA_DEVICE": 5, "SCHEMA_REFUSE_UNLESS_DEFAULT": 6, "SCHEMA_MAX_LEAVES": 7, "SCHEMA_MAX_FEATURES": 8,
              "SCHEMA_NUMBERS": 9, "SCHEMA_NUMBER_LIST": 10, "SCHEMA_INT_LIST": 11, "SCHEMA_ARRAY": 12,
              "SCHEMA_DICT": 13, "SCHEMA_UNION": 14, "SCHEMA_HOOK": 15,
              "SCHEMA_ESTIMATOR": 16, "SCHEMA_ESTIMATOR_LIST": 17, "SCHEMA_PARAM_GRID": 18, "SCHEMA_SCORER": 19,
              "SCHEMA_CV": 20, "SCHEMA_PROGRAM": 21, "SCHEMA_TENSOR": 22, "SCHEMA_NAMED_ARRAYS": 23}
# pass 3: a value of kind 8 / 9 given to a reading that takes none is refused by the reader in its own words when the
# param's kind_texts give that kind no text (lane R1 core/member_schema.mojo, D2): kind_texts[8] / [9] are emitted
# only when the JSON gives them (9 / 10 texts), so the 160 estimators' tables keep their kind texts
#: each pass-3 reading's own keys (rule zero: allowed on that reading only; spec 3.3's table)
READING_KEYS = {"estimator": {"roles", "needs", "role_text", "need_texts", "default_estimator", "fitted",
                              "prefit_when",
                              # lane wire-gen (C53, docs/plans/SCHEMA_READER_SPEC.md): the family and the class names a
                              # borrowed / kept state must have (SchemaParam.est_family / est_kinds)
                              "family", "kinds"},
                # lane wire-gen (C52): a session-relative tensor id; "list" several, "what" the refusal's word ("none":
                # None allowed is the param's general key, read here as true / false)
                "tensor": {"list", "what"},
                # lane wire-gen (nn3): a dict of arrays given at construction, delivered to "delivered_by"'s named
                # array block (the estimator's "construct_with" names the same method)
                "named_arrays": {"delivered_by"}, "held_arrays": {"delivered_by"},
                "estimator_list": {"roles", "needs", "role_text", "need_texts", "named", "allow",
                                   # lane w600a (2026-12-22): "fitted": "keep" per item: an optimizer's `module` holds
                                   # one or several Sequential states alive (core/member_state_ops.mojo keeps each;
                                   # core/member_schema.mojo packs the handles by {"state_words": k})
                                   "fitted",
                                   # genfix (2026-12-07): C53 per item (an optimizer's ParamGroup states):
                                   # core/member_schema.mojo checks each item's family / class as the estimator's
                                   "family", "kinds"},
                # (W2-GEN, p3-f2a S8 / V3 validation: a function's cv param refuses a specification of another role in
                # the class's words: core/member_schema.mojo reads p.est_roles on a CV param; its handle travels by the
                # param's {"int": k} pack, audit-p3-f8 R1-F8a')
                "param_grid": {"distributions"}, "scorer": {"multi"}, "cv": {"roles", "role_text"}, "program": set(),
                # audit-p3-n-mixbayes R2-B / R1-B (W2-GEN): a hook whose value may be a specification's handle reads
                # it itself (value.nested): its roles are emitted as an estimator's (`reading_lines`); the manifest
                # says "reading": "hook" only for such a hook (`manifest_reading`)
                "hook": {"roles"},
                # lane w1072: a union with an "estimator" form (GradientBoosting*'s init: None, 'zero' or an estimator):
                # what the estimator must be able to do, read by core/member_schema.mojo `_nested_one` for that form as
                # for an estimator param; the manifest says "reading": "union" only for such a union
                "union": {"needs", "need_texts"}}
#: the values of `fitted` (C46) and `allow` (C47)
FITTED = ("clone", "prefit",
          # lane wire-gen (C53): read during the call only / held for the receiver's life (SchemaParam.est_fitted 2 / 3)
          "borrow", "keep")
FITTED_CODES = {"clone": 0, "prefit": 1, "borrow": 2, "keep": 3}
#: C58 (SchemaParam.path: SCHEMA_PATH_NONE 0, _READ 1, _WRITE 2, _DIR 3)
PATH_CODES = {"read": 1, "write": 2, "dir": 3}
LIST_ALLOW = ("drop", "passthrough")
#: the capability names a nested estimator's `needs` may list (lane R1 D3: core/member_schema.mojo `schema_need_mask`)
NEEDS = ("fit", "predict", "predict_proba", "decision_function", "score", "transform", "inverse_transform",
         "partial_fit", "score_samples", "sample_weight", "classifier", "multi_output", "coef_",
         "feature_importances_", "export", "import", "return_std")
STAGE_CODES = {"construct": 0, "fit": 1, "fit_xy": 2, "fit_data": 3, "fit_x": 4, "call": 5,
               # audit-p3-n-geo S-A (W2-GEN; CORE's SCHEMA_STAGE_UNFITTED_CALL): checked at construction, its refusal
               # is the state's call refusal until its first fit replaces it (VariogramModel's unfitted variogram)
               "unfitted_call": 6}
STAGES = {s: "SCHEMA_STAGE_" + s.upper() for s in STAGE_CODES}
# the order in which a fit reaches the stages (C11: FIT -> X shape -> FIT_X -> ... -> FIT_XY -> FIT_DATA; call after)
# (unfitted_call reads the named values only, at construction: its order is construct's)
STAGE_ORDER = {"construct": 0, "fit": 1, "fit_x": 2, "fit_xy": 3, "fit_data": 4, "call": 5, "unfitted_call": 0}
PACKS = {"word": "SCHEMA_PACK_WORD", "word_bits": "SCHEMA_PACK_WORD_BITS", "slot": "SCHEMA_PACK_SLOT",
         "append_slot": "SCHEMA_PACK_APPEND_SLOT", "words": "SCHEMA_PACK_WORDS", "split32": "SCHEMA_PACK_SPLIT32",
         "word_and_bits": "SCHEMA_PACK_WORD_AND_BITS", "count_tail": "SCHEMA_PACK_COUNT_TAIL",
         "matrix_words": "SCHEMA_PACK_MATRIX_WORDS", "aux": "SCHEMA_PACK_AUX", "fit_option": "SCHEMA_PACK_FIT_OPTION",
         "call_option": "SCHEMA_PACK_CALL_OPTION",
         # lane wire-gen (nn3 WIRING 4; WIRE_WAVE1_CONTRACT.md A4 `state_word`): a nested state given to a block's
         # call: words k .. k + 4 = [1 given / 0 None, the state's member word low32, high32, its C handle low32,
         # high32]. NOT a pack code: the table writes `SchemaParam.state_word = k` and the param packs nothing else
         # (`mojo_param`)
         "state_words": None,
         # lane wire-gen2 (lack-b3 W-SRC): a FIT keyword's estimator (C46 "fitted": "borrow", SEQUENCE fit(source=)):
         # the C state handle's int64 bits into option word k (0 for None). NOT a pack code: the table writes
         # `SchemaParam.handle_option = k` (WIRE_WAVE1_CONTRACT.md B5) and the param packs nothing else
         "word_bits_option": None}
PACK_CODES = {"SCHEMA_PACK_NONE": 0, "SCHEMA_PACK_WORD": 1, "SCHEMA_PACK_WORD_BITS": 2, "SCHEMA_PACK_SLOT": 3,
              "SCHEMA_PACK_APPEND_SLOT": 4, "SCHEMA_PACK_WORDS": 5, "SCHEMA_PACK_SPLIT32": 6,
              "SCHEMA_PACK_WORD_AND_BITS": 7, "SCHEMA_PACK_COUNT_TAIL": 8, "SCHEMA_PACK_MATRIX_WORDS": 9,
              "SCHEMA_PACK_AUX": 10, "SCHEMA_PACK_FIT_OPTION": 11, "SCHEMA_PACK_CALL_OPTION": 12}
#: a METHOD keyword's packs beside "option" and the option words each takes from its index (lanes N-SPLIT R2-1, M-GP
#: R2-1 / R2-2, M-XDEC G1; `method_options`, `check_method`): split32 k and k + 1, count_tail k (its count; the values
#: follow the view's option words), matrix_words k .. k + 2 (the array's header); state_words k .. k + 4 (lane wire-gen)
METHOD_PACK_WIDTH = {"option": 1, "split32": 2, "count_tail": 1, "matrix_words": 3, "state_words": 5,
                     "word_bits_option": 1}
METHOD_PACKS = ("split32", "count_tail", "matrix_words", "state_words", "word_bits_option")
# (pass 3: a function param's {"int": k} / {"float": k} / {"word": k} / {"address": k} packs are translated into
# these estimator packs by tools/ops/gen_function_schema.py `estimator_pack`, as lane F0's call body reads them)
COND_CODES = {"SCHEMA_COND_IN": 0, "SCHEMA_COND_NOT_IN": 1, "SCHEMA_COND_CODES": 2, "SCHEMA_COND_NOT_CODES": 3,
              "SCHEMA_COND_TRUTHY": 4, "SCHEMA_COND_FALSY": 5, "SCHEMA_COND_NONE": 6, "SCHEMA_COND_NOT_NONE": 7,
              "SCHEMA_COND_DIFFERS": 8, "SCHEMA_COND_EQUALS": 9, "SCHEMA_COND_NOT_EQUALS": 10,
              "SCHEMA_COND_POSITIVE": 11, "SCHEMA_COND_LT_PARAM": 12, "SCHEMA_COND_LE_PARAM": 13,
              "SCHEMA_COND_GT_PARAM": 14, "SCHEMA_COND_GE_PARAM": 15, "SCHEMA_COND_LT": 16, "SCHEMA_COND_LE": 17,
              "SCHEMA_COND_GT": 18, "SCHEMA_COND_GE": 19, "SCHEMA_COND_BELOW_ROWS": 20, "SCHEMA_COND_ALL": 21,
              "SCHEMA_COND_ANY": 22, "SCHEMA_COND_INPUT_Y": 23}
ACCEPTS = {"none": "SCHEMA_ACCEPT_NONE", "bool": "SCHEMA_ACCEPT_BOOL", "int": "SCHEMA_ACCEPT_INT",
           "float": "SCHEMA_ACCEPT_FLOAT", "number": "SCHEMA_ACCEPT_NUMBER", "text": "SCHEMA_ACCEPT_TEXT",
           "spelling": "SCHEMA_ACCEPT_SPELLING", "array": "SCHEMA_ACCEPT_ARRAY", "dict": "SCHEMA_ACCEPT_DICT",
           # parity-api (2026-12-09): a state handle (SCHEMA_VALUE_ESTIMATOR) a union also takes (minimize's fun: a
           # UserObjective as Python's first positional); its "handle" word receives the handle's int64 bits
           "estimator": "SCHEMA_ACCEPT_ESTIMATOR"}
ACCEPT_CODES = {"SCHEMA_ACCEPT_NONE": 0, "SCHEMA_ACCEPT_BOOL": 1, "SCHEMA_ACCEPT_INT": 2, "SCHEMA_ACCEPT_FLOAT": 3,
                "SCHEMA_ACCEPT_NUMBER": 4, "SCHEMA_ACCEPT_TEXT": 5, "SCHEMA_ACCEPT_SPELLING": 6,
                "SCHEMA_ACCEPT_ARRAY": 7, "SCHEMA_ACCEPT_DICT": 8, "SCHEMA_ACCEPT_ESTIMATOR": 9}
FORM_WORDS = {"value": 0, "code": 1, "count": 2, "fraction": 3,  # a number: 4 (the constant itself)
              # parity-wiring (lane seeds W9): an INT form's exact integer as its int64 BITS in the float64 word (a seed:
              # core/seed_u64.mojo seed_of_word reads it back), never its float64 value, which rounds above 2**53
              "bits": 5,
              # parity-api: an "estimator" form's state handle as its int64 bits (an INT slot of a function request)
              "handle": 6,
              # lane w731a: an "array" form's columns (0 for a vector), beside the count `aux_counts` gives: a vector or
              # a matrix lent by address (solve_ivp's constant jac)
              "cols": 7,
              # audit w742a: an "array" form's shape, its rank in the word named and its extents in the eight int slots
              # after it: an array of any rank lent by address (kstest's second sample)
              "shape": 8}
OPS = {"FIT", "PREDICT", "PREDICT_PROBA", "DECISION", "SCORE", "TRANSFORM", "INVERSE_TRANSFORM", "PARTIAL_FIT",
       "PREDICT_STD", "SCORE_SAMPLES"}
#: the operations whose query-less method has ONE public name in every class: the core names a call of such a method
#: on a class without it in Python's words ("'HostForest' object has no attribute 'predict_proba'") from this name
#: alone (core/member_host_door.mojo `_standard_method_name`, the same three); `check_method` refuses another name
STANDARD_METHOD_NAMES = {"PREDICT_PROBA": "predict_proba", "INVERSE_TRANSFORM": "inverse_transform",
                         "PREDICT_STD": "predict_std"}
#: decision (a) (W1C-CORE's SCHEMA_OP_NAMES): get_feature_names_out, no member call; the core builds the names from
#: an attribute's count ("names": {"attribute", "axis", "prefix"}) into ONE TEXT field "names" of a RESULT
OP_NAMES = 64
METHOD_NAMES_KEYS = {"attribute", "axis", "prefix",
                     # lane wire-gen (docs/plans/WIRE_WAVE1_CONTRACT.md G0: ONE names rule, lack-b's "kind" with the old
                     # package's numbers; lack-a's "rule" folded into it): the rule, the member export block a rule
                     # reads (lack-b2: SELECT's support mask), the NEW word a rule reads (a PREFIXED count from a
                     # parameter, AdditiveChi2Sampler's sample_steps), names answered before any fit (SparseCoder)
                     "kind", "block", "word", "unfitted",
                     # leftovers2 (audit-lack W-A, W-LO5): Python's names never read input_features (KernelPCA,
                     # SkewedChi2Sampler): SchemaMethod.names_ignores_input, read by core/member_names.mojo
                     "ignores_input"}
#: the names rules (SchemaMethod.names_kind), numbered as the old package's kinds (bindings/mojolearn/_feature_names.py,
#: bindings/feature_names_pack.mojo NAMES_*; core/member_names_rules.mojo NAMES_KIND_*): one table for lanes lack-a and
#: lack-b (wire-gen)
NAMES_KINDS = {"one_to_one": 0, "prefixed": 1, "masked": 2, "onehot": 3, "polynomial": 4, "spline": 5, "kbins": 6,
               "keep_indicator": 7, "target": 8, "voting": 9, "trees_embedding": 11, "knn_imputer": 12,
               "additive_chi2": 13,
               # lane wire-gen2 (lack-a2 W11, folded into the one rule): StackingClassifier / Regressor's names
               # (core/member_schema_types.mojo SCHEMA_NAMES_STACKING 10, core/member_names.mojo `_stacking_names`);
               # "keep_indicator" 7 is IterativeImputer's (`_keep_indicator_names`)
               "stacking": 10,
               # lane w28-compose: Pipeline / FeatureUnion / ColumnTransformer, answered by the C entry through
               # core/seam_meta.mojo `seam_meta_names_out` (ensemble/meta_names_run.mojo: each entry's own names)
               "composite": 14}
#: the names kinds that read the member's own blocks and so may name no attribute (lack-a2 W11)
NAMES_KINDS_NO_ATTRIBUTE = ("stacking", "keep_indicator")
INPUT_BITS = {"X": 1, "y": 2, "codes": 4, "sample_weight": 8, "labels": 16, "classes": 32, "exog": 64, "lengths": 128,
              "no_x": 256, "x3": 512, "scalars": 1024,
              "y_optional": 2048,  # lane P3-W1B: "y:...?" (Python's y=None); without it a missing y is refused
              # pass 3 wave 1 (decision (g), W1C-CAPI's MOJOLEARN_INPUT_SPARSE; W1C-CORE's SCHEMA_INPUT_SPARSE): the
              # caller's X is a sparse descriptor (no schema input names it: the manifest's code table carries it)
              "sparse": 4096,
              # audit-p3-m-xcl X3 (W1C-CORE's SCHEMA_INPUT_Y_RAW): "y:batch[...]", y as the caller gave it
              "y_raw": 8192,
              # lane wiring-core (parity-main G17 W1): a method's "X:F32[n,d]" may be a rank-4 array (n, c, h, w; a
              # CNN's images: the method key "x_rank4"), passed as n rows of c * h * w columns in C order (the member
              # reads n x CHW); an adapter's flag only, the core reads X as the matrix it is given
              "x4": 16384,
              # lane old-python-core r2 F1: a y of one axis ("y:F32[n]", "y:labels[n]"; never "y:batch[...]"):
              # core/member_state_ops.mojo ravels an (n, 1) matrix y with scikit-learn's DataConversionWarning
              "y_vector": 32768,
              # lane core-forms (T1): no input of its own: the method's "rows_independent" (each output row a function
              # of its own input row and the fitted state alone), or-ed into mojolearn_estimator_method's *inputs
              "rows_independent": 65536,
              # w12-audit: the fit's y is one series per row ("y:F32[s,o]"): a rank-1 y is ONE series, 1 x n
              # (core/member_state_ops.mojo `member_state_y_series`)
              "y_series": 131072,
              # lane w937a: no input of its own: the method changes its estimator (`method_changes_state`), or-ed into
              # mojolearn_estimator_method's *inputs as "rows_independent" is
              "changes_state": 262144,
              # lane w1439: no input of its own: the method changes its estimator under one setting of it alone (the
              # method's "changes_state_when"), or-ed into mojolearn_estimator_method's *inputs as "changes_state" is
              "changes_state_when": 524288}
#: pass 3 (2.6 "several outputs"): a method's named outputs, each an array whose shape follows from the inputs (a dst:
#: at most two, lane R1 D8: output 0 the call's dst, output 1 the member's call.y), one scalar, or data-sized (the
#: member's export block `block` copied into a RESULT the core owns, D9). The kind words are also the function
#: outputs' (core/function_call.mojo FUNCTION_OUTPUT_*: the order of spec 4.2 "kind")
OUTPUT_KINDS = {"scalar": 0, "array": 1, "data": 2}
#: lane wire-gen (C55, docs/plans/SCHEMA_READER_SPEC.md; WIRE_WAVE1_CONTRACT.md G1): a method output's kind as the
#: table's SchemaMethod.out_kinds word (SCHEMA_OUT_*). "array" / "scalar" / "data" keep their old table lines; the
#: others are an "admit" method's (C59): a tensor id or an int in a dst, two int64 (family, handle) of a new state in a
#: dst, several ids or a data-sized value appended to the caller's RESULT, the object itself, nothing
OUT_KINDS = {"array": 0, "tensor": 1, "tensors": 2, "state": 3, "data": 4, "scalar": 5, "int": 6, "self": 7, "none": 8}
#: the output kinds that need the C55 table lists (out_kinds and the lists beside it)
C55_KINDS = ("tensor", "tensors", "state", "int", "self", "none")
#: the dtypes a C55 "data" output may have (MEMBER_* codes; lm2 "TEXT" a field of NUL-ended values, lm1 / lm2 "U8")
DATA_DTYPES = ("F32", "F64", "I32", "I64", "U8", "TEXT", "F16", "BF16", "U32", "I8",
               # lm3: a field whose dtype the member decides per call (a safetensors read: float32 / int32 / int64 /
               # bf16 bits), -1 in the table: the RESULT field carries its own dtype (as gen_function_schema's "entry")
               "entry")
#: a U8 / TEXT output's form for an adapter (lane wire-gen: lm1 G2, lack-b W4): utf8 a str, json a document, bool a
#: bool array, uint8 the bytes as they are
OUTPUT_TEXT_FORMS = ("utf8", "json", "bool", "uint8")
METHOD_OUTPUT_KEYS = {"name", "kind", "dtype", "shape", "role", "block", "doc",
                      # lane wire-gen (C55): a U8 / TEXT output's text form, a data output's rank ([lo, hi] / "any") or
                      # the input it takes its rank from, the cond under which it exists, a state output's family and
                      # class, the states a new state holds, one field per program output, a note
                      "text", "rank_of", "when", "family", "kind_name", "holds", "per_output", "note",
                      # W2-GEN: a RESULT output whose rank the call decides (audit-p3-n-geo S-B: "rank": "call"); the
                      # 0-based position mark of decision (m) (audit-a3-r SN3: R / Julia convert at the boundary)
                      "rank", "positions",
                      # lane wire-gen2 (nn3b WIRING (2)): a data field left out of the RESULT when its export block is
                      # empty (state_dict's optional tensors; session_info's counters: Python's None)
                      "absent_when_empty",
                      # lane runtime-decisions (was python_capi `_shaped`, python_answer "shaped"): the export block
                      # whose integers are this data field's extents (empty: rank 0); the core lays the field out
                      # (SchemaMethod.shape_output / shape_block), every adapter reads it at that rank
                      "shape_block",
                      # lane runtime-decisions (was python_answer "none_negative", python_capi `_ordered_answer`): an
                      # integer data field the core answers as Python's None when its one element is negative
                      # (SchemaMethod.out_none_negative)
                      "none_negative",
                      # audit runtime-decisions (THE LIST-OF-ARRAYS RESULT FORM, core/member_result.mojo): a data field
                      # the core answers as a list of its parts "<name>.<j>" with "@nesting", sized by an export block
                      # of integers: {"sizes_block": "FAMILY+2", "axis": "cols" | "rows"} (SchemaMethod.list_output /
                      # list_sizes_block / list_by_rows)
                      "list_by",
                      # lane wire-gen2 (nn-cnn W3, nn2a2 one spelling): an admit data output whose RESULT fields the
                      # member NAMES (a state_dict: one field per tensor, '<layer>.weight'); the adapters read every
                      # field the RESULT gives
                      "named",
                      # lane integ2 (lm3c (2)): a state output whose class the member decides per call among these
                      # classes of its "family" (CausalLM.blocks: Mamba1Block / Mamba2Block / TransformerBlock of
                      # NN_BLOCK; the kind is call.out_state_kind); its family may differ from the estimator's
                      # (SchemaMethod.out_state_family). p1c2 W-4: a data output written into the caller's dst block
                      # (A3.2: export_raw's `into`), manifest only. nn2b2 W2: a data output answered as the language's
                      # None when it is absent, manifest only
                      "kinds", "dst", "absent_is_none",
                      # lane parity-wiring round 2 (manifest only; plan.container_of): the output's container
                      # (Session.shape a tuple of ints, Session.learning_rates a list of floats: parity-main G02 W6)
                      "container", "item_types", "container_rows",
                      # lane thin4-core (D1 f; was python_capi `_ordered_answer`): a RESULT data output the core answers
                      # from what it was given, not an export block: {"text": <the class's constant>} or {"param": <a
                      # construction parameter, its value as given>} (SchemaMethod.out_given_at / _param / _text)
                      "given"}
#: (W2-GEN, audit-p3-n-sigspec G2 / audit-p3-f3b SN4: "C64" a complex64 output, MOJOLEARN_DTYPE_C64 11)
OUTPUT_DTYPES = ("F32", "F64", "I32", "I64", "labels", "C64")
#: THE ONE DTYPE TABLE (audit-p3-n-prophet; MOJOLEARN_DTYPE_* == MEMBER_*): the code of each dtype name the generators
#: write when core/member_abi.mojo does not declare its MEMBER_ word yet (W2-CORE adds them; `dtype_code`)
DTYPE_CODES = {"F32": 0, "F64": 1, "I32": 2, "I64": 3, "U8": 4, "TEXT": 5, "text": 5, "F16": 6, "BF16": 7, "U32": 9,
               "I8": 10, "C64": 11, "C128": 12, "ESTIMATOR": 13, "NONE": 14, "DATETIME_NS": 15,
               "I16": 17, "U16": 18}  # (lane w484: a verify lane's int16 / uint16 labels array; MEMBER_I16 / _U16)


def dtype_code(abi, name):
    """The dtype code of `name` (core/member_abi.mojo's MEMBER_<name> when declared, else THE ONE TABLE's)."""
    if abi is not None and name in abi:
        return abi[name]
    return DTYPE_CODES[name]
OUTPUT_FORMS = {"self": 0, "rows": 1, "scalar": 2,
                # lane R1 D9: a method whose outputs are data-sized: kept in a RESULT (SCHEMA_OUTPUT_RESULT)
                "result": 3}
ROLES = {"values": 0, "class_codes": 1, "cluster_labels": 2}
ESTIMATOR_ROLES = {"transformer": 0, "clusterer": 1, "regressor": 2, "classifier": 3, "outlier_detector": 4,
                   "forecaster": 5,
                   # pass 3 (C_LIBRARY_PASS3_SPEC.md 5.1 "SPEC values"; lane R1 D4): a specification with no fit (a GP
                   # kernel, a scorer, a sampler, a schedule), and a splitter of the SPLIT family, made by name and
                   # passed as an ESTIMATOR value
                   "spec": 6, "splitter": 7}
#: the roles with no fit of their own (no generic conformance case: SKIP_KINDS "spec")
NO_FIT_ROLES = ("spec", "splitter")
SCORES = {"member": 0, "accuracy": 1, "r2": 2, "r2_weighted": 3,
          # lack-a W3 (lane wire-gen): the member's own score without sample_weight, the core's weighted accuracy with
          # it (core/member_schema_types.mojo SCHEMA_SCORE_MEMBER_OR_ACCURACY)
          "member_or_accuracy": 4}
# C29 fixtures (lane cfix-shared: positive_y, one_feature, square and series beside shared and counts; their values
# are `fixtures()`; lane AUDIT-CFIX: class_y): the code is the place of the fixture in the F record of
# capi/tests/conformance.d (the C smoke's MOJOLEARN_CONFORMANCE_FIXTURES, capi/tests/conformance_load.h)
FIXTURES = {"shared": 0, "counts": 1, "positive_y": 2, "one_feature": 3, "square": 4, "series": 5, "class_y": 6,
            # W2-GEN (one numbering, in the order the lanes are listed): audit-p3-n-geo S-D (the two-dimensional
            # kriging classes: X holds the x and y coordinates), audit-p3-n-nlme S1 (NONMEM records: ID, TIME; the
            # dose column AMT goes through NonlinearMixedEffects' conformance_fit, decision (u)), audit-p3-n-prophet
            # X4 (a forecaster's series with its time column)
            "two_features": 7, "records": 8, "series_times": 9,
            # audit-p3-n-seqss S3 (decision (u): "HMM symbols"): one column of small non-negative integer symbols
            # (CategoricalHMM's X: the member requires one column, seqmc/seqmc_member.mojo:362)
            "symbols": 10,
            # lane VERIFY-COVER (the core verify's lanes for every served estimator): "intervals" a (start, stop]
            # table (CoxTimeVaryingFitter: start, stop, event, one covariate), "batches" a table whose first column is
            # the batch (ComBat's batch_col 0), "fields" three rows of twelve values (the spherical harmonic
            # transforms: one field of nlat x nlon, or its coefficients, per row)
            "intervals": 11, "batches": 12, "fields": 13,
            # lane wire-gen (lm1 G8, nn3 WIRING 5; the next free codes: WIRE_WAVE1_CONTRACT.md A6's 10 / 11 / 12 are
            # symbols / intervals / batches already): "text" the two documents as U8 bytes and their I64 lengths,
            # "sequence_d8" (B 2, L 6, d_model 8) and "sequence_d32" (B 1, L 5, d_model 32) ramp sequences of rank 3
            "text": 14, "sequence_d8": 15, "sequence_d32": 16}
# C29 skip kinds (lane cfix-shared): the conformance entry's "skip" word and its code (the C smoke's `skip_kind`,
# capi/tests/conformance_load.h)
# (the C smoke and the R replay read the word or the code, never a text). c_pending / unrouted: refused by name at
# NEW; no_refusal: served (every case runs) but no parameter refusal the generic case can state
SKIP_KINDS = {"c_pending": 1, "unrouted": 2, "no_refusal": 3,
              # pass 3 (C_LIBRARY_PASS3_SPEC.md 5.1): a SPEC value (role "spec") has no fit to replay: it is made by
              # name and passed to another estimator as an ESTIMATOR value (that estimator's cases cover it)
              "spec": 4,
              # pass 3 (lanes E1a / E1c, wired by W1C-GEN): a META estimator, made from nested estimators' state
              # handles, which a generic case cannot construct: its lane's smoke covers it (capi/tests/smoke_p3*.h)
              "nested": 5,
              # lane W1C-GEN: a case the generic replay cannot run: no fit method (HostGBDT, made from a saved model's
              # fields), a required constructor value conformance_construct does not give
              # (ExperimentalTwoLevelFeatureFreq's sources) or a required fit keyword (OrderedRMSE's permutation): its
              # lane's smoke covers it
              "own_smoke": 6}
# the most construct values a conformance case passes (capi/tests/capi_smoke.c CONFORMANCE_MAX_NAMED less the case's
# one value)
CONSTRUCT_MAX = 8
CLASSES_LABELS = -1  # core/member_labels_types.mojo MEMBER_CLASSES_LABELS (`core_words_agree` checks it)
ATTR_SOURCES = {"block": 0, "row": 1, "at": 2, "shape": 3, "labels": 5, "column": 6, "stride": 7,  # (4 retired)
                "columns": 8, "block_dim": 9, "constant": 10, "codes_as_labels": 11, "part": 12, "pending": 13,
                "list_from": 14,
                # pass 3 (C_LIBRARY_PASS3_SPEC.md 2.6 "list / tuple / text attributes")
                "list": 15, "text_codes": 16,
                # pass 3 wave 1 (wired by W1C-GEN; one numbering, ~/mojolearn-evidence/briefs-20261206/
                # wiring-contracts.md): the state's NEW words (M-XNB, LogisticRegressionCV Cs_), one element repeated
                # per row of another block (AUDIT-P3-M-XNB, C_), the route's mode as text (M-NB, numeric_mode_)
                "new_words": 17, "repeat": 18, "mode_text": 19,
                # W1C-CORE's (wiring-contracts.md): whether the fit's input was copied by the core's cast (M-NB SN4:
                # input_copied_), and a NEW state handle made from an export block's spec words (decision (d))
                "fit_copied": 20, "state": 21,
                # W2-GEN (audit-p3-n-rand N-1; CORE's SCHEMA_ATTR_NONE): an attribute whose value is always Python's
                # None (the copulas' nine): no block, nothing copied
                "none": 22}
ATTR_SOURCE_NAMES = {"block": "SCHEMA_ATTR_BLOCK", "row": "SCHEMA_ATTR_BLOCK_ROW", "at": "SCHEMA_ATTR_BLOCK_AT",
                     "shape": "SCHEMA_ATTR_SHAPE", "labels": "SCHEMA_ATTR_LABELS",
                     "column": "SCHEMA_ATTR_COLUMN", "stride": "SCHEMA_ATTR_STRIDE", "columns": "SCHEMA_ATTR_COLUMNS",
                     "block_dim": "SCHEMA_ATTR_BLOCK_DIM", "constant": "SCHEMA_ATTR_CONSTANT",
                     "codes_as_labels": "SCHEMA_ATTR_CODES_AS_LABELS", "part": "SCHEMA_ATTR_PART",
                     "pending": "SCHEMA_ATTR_PENDING", "list_from": "SCHEMA_ATTR_LIST_FROM",
                     "list": "SCHEMA_ATTR_LIST", "text_codes": "SCHEMA_ATTR_TEXT_CODES",
                     "new_words": "SCHEMA_ATTR_NEW_WORDS", "repeat": "SCHEMA_ATTR_REPEAT",
                     "mode_text": "SCHEMA_ATTR_MODE_TEXT", "fit_copied": "SCHEMA_ATTR_FIT_COPIED",
                     "state": "SCHEMA_ATTR_STATE", "none": "SCHEMA_ATTR_NONE"}
#: pass 3 (lane R1 D12): a list attribute's keys: {"count": n} a fixed count, or {"count_at": i} the float64 word
#: SCALARS[i]; "step" (item i is block + i * step, default 1); "dtypes" (item i's dtype, default the attribute's)
LIST_KEYS = {"count", "count_at", "step", "dtypes",
             # audit-p3-n-prophet X5 (W2-GEN): "cycle": true, item i's dtype is dtypes[i % len] (a dict's name, value
             # items); "dtypes" may then name "text" (SCHEMA_DTYPE_TEXT 5)
             "cycle",
             # lane integ2 (nn2b2: Adafactor.state): one item per value of a construction param, each a dict of these
             # names (manifest only; `attribute_words` makes it a C reader refusal naming state_dict)
             "count_of", "per_item",
             # parity-nn W-NN8 (lane parity): the (hidden) method whose named RESULT holds the items, "<i>.<field>"
             "method"}
SHAPE_QUERIES = {"features": 0, "outputs": 1, "classes": 2, "rows": 3}
DTYPES = ("F32", "F64", "I32", "I64", "U8", "labels", "text",  # "labels": the fit's own label dtype (-1)
          # lane wire-gen (nn3 WIRING 4): an attribute answering an EXISTING state's C handle (a decode session's
          # state: export block FAMILY holds it; MEMBER_ESTIMATOR 13, no element bytes)
          "ESTIMATOR")
# attribute "as": a float64 word handed to the adapter as an int64 or a bool. "I64" is MEMBER_I64; there is no
# MEMBER_ bool word, so "BOOL" is -2 (CONTRACT DEVIATION recorded in the lane RESULT: 2.2 gives the field only).
# "I32" (lane AUDIT-RSCE): a float32 block whose slots hold int32 WORDS (HighlyVariableGenes' highly_variable_, the
# Prep member's `_hvg_i32_block`), served as the int32 words they are: MEMBER_I32, the same 4 bytes relabelled (no
# copy, no conversion; core/member_schema_run.mojo `_converted`). Only on a dtype "F32" attribute.
AS_DTYPES = {"I64": None, "BOOL": -2, "I32": None,
             # parity-wiring (parity-main G02 W1, G09 W1, G20 W-G20-4): a float32 block's values WIDENED by the core to
             # float64, exactly, once per attribute read (MEMBER_F64; core/member_schema_run.mojo `_converted`): origin/
             # main's float64 feature_importances_, ARIMA llf_, QNRegressor intercept_. The adapters read the dtype
             # the core answers; nothing to compute there.
             "F64": None}
#: (lane W1C-GEN: a dimension may be a count, MultiLabelBinarizer's "X:F32[n,1]", one label count a row)
#: (audit-p3-m-xcl X3, W1C-CORE's SCHEMA_INPUT_Y_RAW: "y:batch[n,c]", a y handed to the member as the caller gave it:
#: no float32 cast, no label encoding; F32 / F64 / I32 / I64 / TEXT)
#: (W2-GEN: "X:given[...]" an X handed to the member in the CALLER's dtype, read by a member answering
#: MEMBER_X_AS_GIVEN: ProphetForecaster's datetime t, Pelt's float64 signal, survival's float64 times; audit-p3-n-prophet
#: X4, THE ONE GENERAL PAIR; and "X:C64[...]" a complex64 X: the inverse SHT plans, audit-p3-n-sigspec G2. Neither sets a
#: SCHEMA_INPUT bit: the member's mask decides the cast.)
INPUT_RE = re.compile(r"^(X|y|sample_weight|classes|exog|lengths):(F32|I32codes|labels|batch|given|C64)\[([a-z0-9,]+)\]"
                      r"(\??)$")
SCALAR_RE = re.compile(r"^(h|steps|start|end):(int|int\|None)$")
OUTPUT_RE = re.compile(r"^(F32|F64|I32|I64|labels|C64)(?:\[([a-z,]+)\])?$")
VALUE_PARTS = {"bool", "int", "float", "str", "None", "array", "dict", "tuple", "list",
               # pass 3 (C_LIBRARY_PASS3_SPEC.md 3.3): a nested estimator, a list of them (named or not)
               "estimator", "estimator_list",
               # genfix (round 3): Python's bytes (one byte string, MOJOLEARN_VALUE_BYTES: lm2b GEN 4), which the
               # "bytes" param rule already names (LanguageModelTrainer.from_checkpoint_bytes' encoded)
               "bytes",
               # lane w992: beside "array", a number that may be complex (interp1d's fill_value): an ARRAY with a row of
               # two for each number, its real and its imaginary part; Python's `_pack` makes it of a complex
               "complex"}
DEVICE_BITS = {"gpu": 1 << 0, "cpu": 1 << 1}       # 1 << DEVICE_* (core/device_route.mojo: GPU 0, CPU 1)
MODE_BITS = {"fast": 1 << 0, "identical": 1 << 1}  # 1 << mode (checks/numerics.mojo: FAST 0, IDENTICAL 1)

# C2: the two Python conversion failures whose str kind text REQUIRES "text_read" (and the door texts that may
# carry text_read without being one of them: the forests' min_weight_fraction_leaf, FILE FIX "parse_text")
TEXT_READ_TEXTS = {"int": "ValueError: invalid literal for int() with base 10: {repr}",
                   "float": "ValueError: could not convert string to float: {repr}"}
TEXT_READ_DOOR_PARAMS = {"min_weight_fraction_leaf",
                         # audit-p3-n-sigspec G1 (W2-GEN): Pelt's pen, the signal door's float(pen) (its own TypeError
                         # words for an unparsable str)
                         "pen"}
# C28: the one numeric_mode and one device wording
MODE_TEXT = "ValueError: numeric_mode must be fast, identical or None"
DEVICE_TEXT = "ValueError: device must be 'gpu', 'cpu' or None, got {repr}"
#: merge of audit deleted-doors-audit (2026-12-09): device params that keep the words of their OLD door instead of
#: C28's, as (kind text, enum text): CausalLM and CausalLM.load take 'auto' beside 'cpu' / 'gpu' and refuse a non-text
#: device with a TypeError (bindings causal door at e8b04101e1^). The table carries a param's own texts as it does for
#: every other type; this list is what keeps C28 a closed rule.
DEVICE_OWN_TEXTS = (("TypeError: CausalLM device requires an ordinary route name",
                     "ValueError: CausalLM: device must be 'auto', 'cpu', 'gpu' or None"),)

# ---- RULE ZERO: the allow-lists (spec 0.2 - 0.9)

FILE_KEYS = {"family", "devices", "modes", "source", "stages", "estimators",
             # lane w937a: {method name: true | false}: whether the file's methods of that name change their estimator
             # (`method_changes_state`; a method's own "changes_state" wins)
             "changes_state",
             # lane w1107: the reference's methods that classes of the file refuse in words (`check_refused_methods`)
             "refused_methods"}
ESTIMATOR_KEYS = {"closed_text",  # lane wiring-core (G12 W1): a closed object's refusal words (lane core12: also in
                  # the core table, answered by mojolearn_estimator_closed_text, the default for a class without them)
                  # lane old-python-core (manifest only): scikit-learn's tags of the class that differ from the
                  # defaults, {"<section>.<tag>": value} (input_tags.allow_nan, requires_fit, ...); the old package's
                  # per-class __sklearn_tags__ (bindings/mojolearn/_mode.py and the classes overriding it)
                  "sklearn_tags",
                  # lane old-python-core r2 F3 (manifest only): tags that depend on a parameter's value, [{"param":
                  # <param>, "op": ">" | "in" | "==", "value": v, "tags": {"<section>.<tag>": value}}] (the old
                  # package's _sklearn_instance_target_tags: TweedieRegressor, GradientBoosting)
                  "sklearn_tags_when",
                  # lane old-python-core r2 F7 (core only, never in the manifest): the class whose check answer IS its
                  # fit (the old package's `_mojolearn_check_fit`, bindings/mojolearn/_check_both.py:862-882):
                  # {"method": <its fit method>, "arguments": <that method's python_positional, the order of
                  # check's fit tuple>, "fields": [<attributes compared>]}; SchemaEstimator.check_fit_method /
                  # _arguments / _fields, read by recipe/check_entry.mojo `_check_fitted` (`check_check_fit`)
                  "check_fit",
                  # lane wiring-rows (G14 W10): an unknown keyword kept, not refused (SchemaEstimator.unknown_kept)
                  "unknown_kept",
                  # lane core9 (nn-gaps2 FOR orchestrator 2): the class's own refusal of an unknown constructor keyword,
                  # "{key}" the keyword (SchemaEstimator.unknown_text; core/member_schema.mojo `_given`)
                  "unknown_text",
                  # (lane legacy-py, 2026-12-10: "python", the old package's defining file, is retired: provenance only)
                  "name", "kind", "role", "doc", "signature", "words", "params", "methods", "attributes",
                  "fixed", "slots", "fixed_slots", "mode_word", "init_from", "added_at_import",
                  "derived_words", "y_by_param", "finish", "fit_flag", "route_words", "c_pending",
                  "devices", "fixture", "note",
                  # spec C42 / C43 (lane AUDIT-READER, after section 2.2)
                  "classes_option", "unlabeled",
                  # lane labels-2d: a classifier whose fit y may be rows x outputs labels (scikit-learn's k-NN
                  # classifiers): the core encodes each output's column (SchemaEstimator.y_outputs)
                  "y_outputs",
                  # spec C29 (lane cfix-shared): the values the generic conformance cases construct with
                  "conformance_construct",
                  # lane SFIX-CORE (audit-p3-n-surv SN-CONF, audit-p3-n-autoarima C): THE ESTIMATOR'S CONFORMANCE
                  # FIT, one mechanism for "the generic fit needs something the fixture alone does not give":
                  # "conformance_fit": {"keywords": {name: value}, "form": "y_column" | "y_pairs" | "epochs"} (both
                  # optional)
                  # and "conformance_before_fit": "<method>" (an X-less, keyword-free PARTIAL_FIT run first)
                  "conformance_fit", "conformance_before_fit",
                  # lane VERIFY-COVER: the core verify's lane of an estimator the generic case cannot run (a
                  # specification, a meta-estimator from nested handles, a fit the fixture alone cannot give), or the
                  # one sentence why it has none (`check_conformance_verify`)
                  "conformance_verify",
                  # lane fixtures-fast (2026-12-08): "cost_allow": "<reason>", why this estimator's verify lane keeps an
                  # iteration count above tools/ops/verify_fixture_cost.py's budget (read by that tool only)
                  "cost_allow",
                  # (spec C45's "digest" key is gone: lane M-DIGEST made the core's one digest rule; its owed deletion,
                  # done by W1C-GEN with the nine schema blocks, the table types are CORE's to delete)
                  # audit-p3-m-gp R2-4: a SPEC value Python spells as an operator ("Kernel.__add__"): no class whose
                  # signature could be read
                  "python_operator",
                  # lane deleted-api-audit: an immutable SPEC record Python compares and hashes by its parameters (the
                  # old LanguageModelConfig.__eq__ / __hash__, bindings/mojolearn/_byte_lm_config.py:90-94 at
                  # e8b04101e1^): true
                  "python_value_object",
                  # W1C-CORE's (M-MANI SN3): the aux array a transformer's member reads lent in call.eval_x
                  # ("eval_x"; SchemaEstimator.aux_eval_x)
                  "aux_slot",
                  # lane w1057 (beside the params' "aliases"): {name: refusal}, the parameter names of other libraries that
                  # mean something else than the class's own, each with the whole words that refuse it (`check_aliases`)
                  "refused_names",
                  # pass 3 (C_LIBRARY_PASS3_SPEC.md 2.5; lane R1 D11): the member reads the C path's aux lending of
                  # its array params packed {"aux": k} (false: such a value is refused at construction, as before)
                  "aux_lent",
                  # lane AUDIT-W1B: the TypeError when fit(X) is called without y, for a fit whose y argument has
                  # another name (`'Y'` for PLSCanonical, `'durations'` for the AFT fitters); it names the estimator
                  # itself (checked: never a defining base class, 2026-12-16); without it the core says
                  # "<Estimator>.fit() missing 1 required positional argument: 'y'"
                  "fit_missing_y",
                  # W2-GEN (manifest only): the public submodules the class is also exported from (audit-a3-python
                  # SN1: checked against the old layout while bindings/ exists); an estimator stated by a module-level
                  # DEF (audit-p3-f8 R2-F8b: make_scorer); a constructor taking the data and fitting
                  # (audit-p3-n-sigspec T1: WaveletPacket(data, ...))
                  "modules", "python_def", "construct_input",
                  # lane w28-compose (manifest only): a named constructor's first parameter Python takes as *args
                  # (lane w640: or a class's first estimator-list parameter: Sequential(*layers)). Lane w664: one
                  # language-neutral fact (was "python_star"): the natural call passes the list's items as the
                  # arguments themselves; every language's template reads it on a class (Julia's layers..., R's ...,
                  # Go's variadic, C++'s initializer list, Rust's slice, MATLAB's varargin, Lean's and Mojo's list)
                  "varargs",
                  # lane w640 (S4; manifest only): len(obj) and obj[i] over this list-valued property's answer
                  # (Sequential.layers: PyTorch's len(model), model[i]); lane w664: language-neutral (was
                  # "python_sequence_of"), each template's length / index idiom over that method's answer
                  "sequence_of",
                  # lane w640 (S7; manifest only): the PyTorch-like tensor class over this class's tensor handles
                  # ({"name", "binary", "unary", "methods", "item", "equal", "properties", "slice", "squeeze", "full"}:
                  # Python operator or method -> this class's method of that one call; ops.Session's Tensor)
                  "python_tensor_class",
                  # lane api-fix (via core10, its FOR orchestrator 2; manifest only): the object make_scorer returns is
                  # called as scorer(est, X, y) (scorer.json)
                  "python_call_function",
                  # audit w1104a (manifest only): {name: "<module>.<function>"}: a function of this library the reference
                  # also has as a static method of the class (scikit-learn's ElasticNet.path = staticmethod(enet_path));
                  # every other language calls the function
                  "python_static_functions",
                  # lane wire-gen (docs/plans/WIRE_WAVE1_CONTRACT.md G1 / G2): C59 the family's typed admission
                  # (SchemaEstimator.admit, documentation), C57 the receivers of a spec (manifest documentation), C56 a
                  # named constructor (SchemaEstimator.constructs), nn3's construction through a method's named array
                  # block (manifest), a class with no fit (misc-a W-PREDICT-ONLY; manifest), Python's results class of
                  # the fitted estimator (misc-b W3, one spelling: G0), C60 the default sparse rule of its X methods
                  "admit", "receivers", "constructs", "construct_with", "predict_only", "result_class", "sparse",
                  # lane wire-gen2 (nn2a W8): the generic conformance case cannot run (a Sequential model needs its
                  # layer methods and compile before a fit): "own_smoke", its lane's smoke part covers it
                  "conformance_skip",
                  # lane wire-gen2 (nn2a2 W5): the model file format tag the class saves / loads (its manifest
                  # model_file / model_format when the formats table does not name it); a named constructor's
                  # method name, given explicitly (it must equal the name's suffix: one spelling)
                  "model_file", "constructor",
                  # genfix (2026-12-07): the Python def's **kwargs refuses every keyword (SCVI.load's `_no_extra`): the
                  # C form takes none beyond the signature (signature_problems checks it against the def; _def_problems)
                  "kwargs_refused",
                  # genfix: the schema names that make a class whose Python __init__ takes internal values
                  # (signature_problems)
                  "made_by",
                  # genfix: Python's __init__(self, **kw) storing every keyword (ModelPlan; signature_problems)
                  "kwargs_init",
                  # lane integ2: COPY_KEYS (`expand_copies`, before the checks) and the defaults over copied params;
                  # p1c2's cross_vendor trainer whose operations run on a GPU column only (manifest)
                  "same_methods_as", "same_params_as", "same_attributes_as", "methods_of", "param_defaults",
                  # lane w655 (task O): the copied params a class does not take (AdamW: Adam's decoupled_weight_decay)
                  "same_params_omit",
                  # lane w732: the class's own params beside the copied ones (NuSVC: SVC's and nu)
                  "same_params_add",
                  "gpu_only_operations",
                  # lane w513 (2026-12-20): "internal": "<why>", a class the core keeps in its table (the core makes
                  # it itself, the verify keeps its lane) that is no public name: the manifest and the C estimators
                  # header leave it out (`public_estimators`), so no language package and no doc carries it
                  "internal",
                  # read by the catalog alone (`check_catalog_words`): other words a user looks for it by, and the version
                  # that first had it. In no table, manifest or hash: an edit of them moves no key
                  "keywords", "since"}
ESTIMATOR_REQUIRED = ("name", "kind", "role", "doc", "signature", "words", "params", "methods", "attributes")
PARAM_KEYS = {
    # lane wiring-core (parity-main G10 W6; manifest only): the words refusing a tuple / list value one of whose items is
    # a bool or no int / float (ripley's window bounds: a bool is packed as a number, so the core cannot tell it)
    "item_text",
    # lane wiring-core (parity-main G18 W6; manifest only): Python takes this method's dict param as **name
    "python_var_kwargs",
    # kept (spec 0.4 "Existing and kept")
    "name", "stage", "type", "default", "kind_texts", "pack", "truncate", "none", "min", "max", "nan_refused",
    "spellings", "refused", "enum_text", "refuse_if", "refuse_text", "requires", "c_refused", "range_after",
    "count_text", "value", "doc", "fast_spellings", "length", "length_text", "finite_float32_text",
    "increasing_float32_text", "float32",
    # new (spec 0.4 table)
    "value_stage", "truncate_at", "text_read", "text_parsed_text", "whole_text", "str_as_sequence", "finite_text",
    "integral_only", "excluded", "nan_text", "subnormal32_text", "float32_finite", "clamp_min", "relaxed_by", "fold",
    "text_of_any", "int_code", "min_code", "truthy_otherwise", "falsy_as", "none_from", "read_when", "unread_text",
    "range_when", "when", "refuse_when", "forms", "hook", "length_rule", "nonnegative_text", "sum_one_text",
    "empty_text", "element_text", "scalar_as_list", "element_min", "dict_keys", "default_python", "default_number",
    # lane old-python-core r2 F9: a number param that takes a size-1 array as its element (core SchemaParam.
    # scalar_from_size1; KernelDensity's bandwidth, numpy's float() of a size-1 array with its DeprecationWarning)
    "scalar_from_size1",
    # lane wiring-rows (parity-main G02 W2): a list element that is no number (core SchemaParam.element_type_text)
    "element_type_text",
    "required", "python_pending", "c_refuse_unless_default", "element_range", "requires_range", "rows_text",
    # genfix (2026-12-07, round 3): a method keyword Python never shows, sent by the adapter at its default (nn2b2's
    # set_state / set_exp_avg / set_exp_avg_sq share one member query told apart by `which` 0 / 1 / 2)
    "python_hidden",
    # genfix (round 4): a keyword the C form ADDS, which Python does not have and an adapter derives from the Python
    # argument it names (a device tensor's `session`: Python's tensor object carries it; Conv2d.forward_tensor(x,
    # session)); the manifest carries it, signature_problems leaves it out of the comparison. "return": the C form's
    # destination of what Python RETURNS (the retired multi-device byte LM trainer class.checkpoint() returns the dict; C writes
    # its JSON to `path`, from which an adapter reads it back)
    "c_added",
    # genfix (round 8, W-LO2): a keyword the C form ADDS with NO Python argument behind it (verify_model's no_sidecar:
    # Python's API has none; only its CLI `verify-model --no-sidecar` sets it); it has a default, the manifest carries
    # it, the signature checks leave it out, and an adapter offers it as a keyword-only argument with that default
    "c_only",
    # genfix (2026-12-07): a method keyword that is the C form of a Python argument the method's array block also
    # carries (Tokenizer.encode_bytes(data): a str through "text", bytes through the array "data"): signature_problems
    # reads the Python argument once; the manifest carries it so an adapter maps the one argument onto either form
    "form_of",
    "fitted_rows_text", "width_text", "note",
    # pass 3 wave 1 (wired by W1C-GEN): an ARRAY given as a vector refused (audit-p3-m-xnb SN2); a constructor param
    # fit checks and partial_fit does not (audit-p3-m-xdec S1)
    "ndim_text", "fit_only",
    # sfix-gbdt (applied by SFIX-CORE): a hook that also VALIDATES its parameter's default (a cross-parameter
    # validator: GBDT's learner)
    "hook_default",
    # W1C-CORE's (audit-p3-m-nbr 5): a call-stage param read only by the named methods (SchemaParam.call_ops)
    "call_methods",
    # W2-GEN: a second stage the param's checks also run at (audit-p3-n-geo S-A); a count_tail list's columns word
    # (audit-p3-n-mixbayes R2-A); the NEW word a DATETIMES value sets (audit-p3-n-prophet X3); the 0-based position
    # mark (decision (m), audit-a3-r SN3; manifest only); a keyword taken through the Python def's **kwargs
    # (audit-p3-f8 R2-F8b); a FUNCTION param that is an output's dst, Python's out= (audit-p3-f3a S-DST-OF; manifest
    # only); an enum's spellings that are a function module's names (audit-p3-f8 R2-F8g)
    "also_stage", "cols_word", "datetime_word", "positions", "kwarg", "dst_of", "spellings_of",
    # lane w560-array-params: a count_tail array's rank word (its extents after its elements), its element type word,
    # and the words refusing a rank above 2 on a row without the rank word (SchemaParam.rank_word / dtype_word /
    # rank_text; core/member_schema.mojo `_array_pack`, `_rank_refused`)
    "rank_word", "dtype_word", "rank_text",
    # (audit w560a) a count_tail row without cols_word whose member reads a MATRIX from the flat tail, its columns
    # known otherwise (SchemaParam.flat_matrix): it takes an n x m array; any other such row refuses one
    "flat_matrix",
    # (w408a) the words refusing a 1-based caller's text form of a positions param (SchemaParam.positions_text); a
    # numeric-keyed dict whose keys alone are positions (SchemaParam.positions_keys)
    "positions_text", "positions_keys",
    # lane w1057: ["num_trees", ...], the other names this CONSTRUCTOR parameter is taken under, as its reference library
    # documents them (`check_aliases`; core/member_param_aliases.mojo resolves them for every language)
    "aliases",
    # W2-GEN (V1 validation, seqmc's 31): a text_read param whose unparsable-str text is the door's own words ("<Class>:
    # <p> must be a number"), per param (TEXT_READ_DOOR_PARAMS is the by-name list of before)
    "text_read_door",
    # lane core12 (last-py N4; manifest only): the default a command gives a required param (`manifest_param`)
    "command_default",
    # spec C39 (afam1-e2 A4)
    "pack_also",
    # pack modifiers, beside "pack" (spec 0.8)
    "low_bits", "none_flag_word", "none_flag_value", "none_flag_bit", "fresh_word",
    # lane wire-gen (WIRE_WAVE1_CONTRACT.md A4, G1): C58 a path text; a method keyword Python takes keyword-only
    # (manifest only; nn1 W7); a BYTES value (lm1: byte strings with NUL, SchemaParam.takes_bytes); a function's text
    # param an adapter json-encodes from a dict / list / bool (misc-b W4; manifest only)
    "path", "keyword_only", "bytes", "json_text",
    # lane w4-core-owed (THE SETTABLE ATTRIBUTE): set_params of only such params sets the attribute of the same name on
    # the live state (SchemaParam.settable; core/member_host_params.mojo `_set_live`)
    "settable",
    # lane adapters-thin (row 6): an "ignored" text param that takes ONE TREE of any value and is lent the value's
    # structure text the core writes from it (digest's `structure`: SchemaParam.tree_structure)
    "tree_structure",
    # lane w8-core: a str param that refuses a list / tuple of str (a TEXTS value; SchemaParam.one_text)
    "one_text",
    # parity-classic W8 (lane parity; a function's param, manifest only): the item of a Python tuple argument
    # (optimize.minimize's args: {"param": "args", "item": 2}), as an array's python_tuple
    "python_tuple",
    # lane wire-gen2 (lack-a2 W10; manifest only): a FIT keyword whose value travels in the call's ARRAY BLOCK (A3.1b:
    # GradientBoosting's eval_set / group_id / pairs / pairs_weight / subgroup_id), never as a keyword value; a tuple
    # value's item count (eval_set's (X, y[, weight]) items under the repeated key)
    "array_block", "tuple_items", "list_one_text",
    # lane wire-gen2 (contract A10.4, LM2 (2) (c)): false = the state's record keeps no copy of this ARRAY value
    # (SchemaParam.keep_value = False); the adapters pass it MOJOLEARN_VALUE_LENT (manifest "lent": true)
    "keep",
    # lane wire-gen2 (nn2a W8, lack-a2 W14 / nn3b (2) are outputs' and attributes' keys: see their key sets)
    # lane integ2: nn2b2 W2 (manifest only: a dict flattened into dotted keys, a list of dicts lifted into states of a
    # class); lm2b GEN 3 (a dict form delivered to a method's named array block: "delivered_by", the one name nn3 and
    # nn2b2 use too). audit w1104a: "python_kwargs" is gone: no Python class took the **kwargs it promised, so
    # Adam(foreach=None) was Python's TypeError; PyTorch's keywords stand in the signature now. "refused_keyword": a
    # keyword the reference does not take either (SGD's dropout, world_size, amsgrad): in no signature and in no
    # language's arguments (manifest_estimators reads the signature), refused by the C interface in the row's words
    "refused_keyword", "python_dict_flatten", "python_dict_lift", "delivered_by",
    # lane w647 (PyTorch alignment, item 1 a / e): an "ignored" param that takes a tensor of the session OR a number
    # (torch.pow's exponent, torch.clamp's bounds): the core tells them apart by the value's kind at admission (an INT
    # the tensor's id, a FLOAT the number); manifest "reading": "tensor_or_number", where an adapter whose tensors
    # are objects sends a plain number as a FLOAT (Python's `_pack_value`)
    "tensor_or_number",
    # lane integ2 (functions only; gen_function_schema checks them): nn2b2 W2 a number also lent as its decimal text,
    # misc-b2 W-DIGEST a C-only param an adapter fills from a public argument
    "lent_text", "adapter_filled",
    # (functions only) true: an optional text param whose value, where the caller gives none, is the calling adapter's own
    # language ("python", "rust": catalog.describe's language)
    "adapter_language",
    # lane wire5-gen (core-state W-CS2, NOT_IN_CORE row 31): a method param whose DICT value is the estimator's
    # settings, applied by set_params in the core before the call (SCVI.set_state's init_params;
    # SchemaMethod.settings_param)
    "settings",
    # lane wire5-gen (leftovers3 W-LO13 / W-LO14; manifest only): the value forms a "delivered_by" param sends at NEW
    # as a DICT naming what follows (then its tensors to the method's named array block); a method param whose dict
    # value travels as a DICT naming every entry, each array entry in the named array block ("dict_of" names it there)
    "delivered_forms", "dict_arrays",
    # lane wire5-gen (leftovers3 W-LO12; a function param, manifest only): a list whose items are all ints is sent as
    # INTEGERS, one with a float item as NUMBERS (learning_curve's train_sizes: [1] one row, [1.0] every row)
    "ints_exact",
    # lane parity-wiring (wave 3; manifest only): a param whose nested Python value (a tuple / list / dict) travels as
    # ONE TREE value of number lists (UserModel / UserObjective program record, parity-large-a W-c; the core's hook
    # reads it, bayes/bayes_schema.mojo); a param whose Python value may be a CALLABLE of this package, sent as its name when its __name__ is one of the param's spellings
    # (SelectKBest(f_classif), make_scorer(accuracy_score): parity-main G10 W4, G14 W2); a param whose Python value may
    # be a class or numpy dtype, sent as the TEXT of its __name__ (contingency_matrix dtype, PhenoGraph partition_type:
    # G01 W2, G03 W3)
    "tree_value", "callable_by_name", "type_as_name",
    # lane parity-wiring (G14 W11): an enum's text that is no spelling packs this int code (the member refuses it in its
    # words, after the checks Python ran first: FineGray / CauseSpecificCox ties after the subjects)
    "unknown_code",
    # lane parity-wiring (round 2; parity-large-a W-d): an "array" param with no pack, kept as the state's named value
    # (INTEGERS / ARRAY / TEXTS: every adapter's value encoder sends a list of ints, numbers or texts as such)
    "named_value",
    # lane wiring-rows (parity-main G06 W-G06-1; manifest only): a param that tells a boolean mask from integer indices
    # (TotalCountNormalizer columns): every adapter sends its language's bool array as INTEGERS | MOJOLEARN_VALUE_BOOLS
    # and an integer array (ints exact) as INTEGERS, never as the float64 ARRAY
    "bools_mask",
    # (2026-12-17; manifest only) what the items of a LIST are: required on every param whose one value type besides
    # None is "list" (LIST_ITEMS; check_list_items), so a typed language types the argument from it
    "items",
    # lane w1373: true on a param none of whose values changes an answer (verbose, n_jobs, the name of a backend there is
    # one of). "ignored" says only that the reader reads nothing, which a hook or a method may do in its place. Read by
    # tools/ops/parameter_coverage.py alone: in no table, manifest or hash
    "same_answer",
    } | {
    # pass 3 (C_LIBRARY_PASS3_SPEC.md 3.3, C46-C51): each allowed on its own reading only (READING_KEYS)
    k for keys in READING_KEYS.values() for k in keys}
#: THE ITEMS OF A LIST (2026-12-17): the "items" word of a param whose one value type besides None is "list", read
#: from the core's reader of that param (never guessed from its name), and what a typed language takes for it:
#:   "number"         numbers (Go []float64, Mojo List[Float64]); a reader of whole numbers (axes, a shape, device or
#:                    layer indices, lengths, token ids) takes each double that is a whole number as that integer,
#:                    exact to 2**53, and refuses a fraction in its words
#:   "text"           texts (Go []string, Mojo List[String]: a TEXTS value; a text holding NUL travels as a TREE leaf)
#:   "integer_lists"  lists of whole numbers (Go [][]int64, Mojo List[List[Int64]]: ONE TREE list of lists of INT
#:                    leaves, exact; decode_batch's id sequences)
#:   "any"            a value of any form (Go Value, Mojo Value): the items are tuples, dicts or another nested form
#: A list of tensor ids ("list": true), of byte strings ("bytes": true) or of tuples ("tuple_items": [item types])
#: states its items by that key and takes no "items".
LIST_ITEMS = ("number", "text", "integer_lists", "any")
# spec 1.99 last rows: allowed ONLY on the params of an estimator with "c_pending" whose "note" names pass 2 (the
# GBDT validator pass, 4.2); their types likewise
GBDT_PENDING_KEYS = {"fit_inputs_required", "split_constraints", "index_list", "numbers_any", "unique_text",
                     "unique_min", "positive_float32", "requires_when"}
GBDT_PENDING_TYPES = {"split_constraints", "index_list", "numbers_any"}
RANGE_KEYS = {"value", "inclusive", "text"}
GATE_KEYS = {"if", "kind_texts", "none_text", "min", "max", "nan_refused", "words", "text", "note"}
REFUSE_WHEN_KEYS = {"if", "text", "before_kind", "note"}  # before_kind: spec C40
PACK_ALSO_KEYS = {"word", "when", "int"}                    # spec C39
RELAXED_KEYS = {"if", "min_inclusive", "floor"}
SEQ_KEYS = {"element", "length", "length_text", "element_text", "then"}
FORM_KEYS = {"accept", "spellings", "enum_text", "min", "max", "nan_refused", "finite_text", "integral_only", "words",
             "text", "fit_flag", "note",
             # lane parity-wiring (parity-large-c W1): an array form's refusal of a value that is not a vector
             "vector_text"}
ELEMENT_RANGE_KEYS = {"min", "max", "nondecreasing", "nan_refused", "text", "text_no_repr"}
REQUIRES_RANGE_KEYS = {"param", "open_min", "open_max", "increasing", "text"}
METHOD_KEYS = {"name", "op", "fit_output", "inputs", "output", "role", "params", "query", "score", "c_pending",
               "output_key", "note",
               # genfix (round 3): the method's own user documentation (Session.load_partitioned, Program.partition,
               # GraphIR.data_bytes), carried into the manifest as the method's doc for every adapter
               "doc",
               # the model's settings may make the rows answer a CSR matrix (sparse_output, sparse_threshold,
               # dense_output): the core presents it as a RESULT of form CSR; a statically typed adapter (Go's Array,
               # C++, Rust and Mojo's `<method>_csr`) needs the word to offer the type. Manifest only
               "csr_answer",
               # genfix (round 4): Python's read-only property of this name is a tuple; the C method answers ONE item by
               # its one index keyword (CausalLM.blocks -> blocks(index)); an adapter builds the tuple from it
               "python_property_item",
               # parity-nn W-NN18 (lane parity): Python's tuple property of the method's items ({"count": <an
               # attribute giving the item count>}: CausalLM.blocks); manifest only
               "python_tuple_property",
               # genfix3 (parity row Sequential "attributes: layers"): Python's read-only PROPERTY of the method's name
               # is this zero-argument method's answer (Sequential.layers); manifest only, true only on a method with no
               # params and no inputs
               "python_property",
               # pass 3 (C_LIBRARY_PASS3_SPEC.md 2.2 LOF: `available_when` (a cond) and the words refusing the method
               # while it does not hold; 2.6: several named outputs, a CSR X)
               "available_when", "available_text", "outputs",
               # lane wiring-rows (G20 edge): available at the fit, kept on that fitted state (SchemaMethod.available_kept)
               "available_kept",
               # lane wiring-rows (G12 W7): the member's per-state RESULT field names (SchemaMethod.rename_block)
               "rename_block",
               # W1C-CORE's: a method reading y whose SECOND output is lent as call.weights (audit-p3-m-xdec S2, PLS
               # transform with y); the names form of get_feature_names_out (decision (a), op "NAMES")
               "second_in_weights", "names",
               # lane W1C-GEN: the Python method's arguments the C form leaves out because Python never reads them
               # (forecast_seq.json predict's X, forecast's X / X_future): the signature check skips them
               "python_unused",
               # lane AUDIT-W1B: a query sized before its call as this other method (query_size_rule)
               "size_as",
               # W2-GEN: an X-less query whose dst is d x d, d its op's OUTPUTS width (audit-new-finance 2:
               # get_precision; SCHEMA_SIZE_SQUARE); manifest only: Python's public name and the keywords it takes by
               # position (audit-p3-n-mixbayes R2-F, audit-a3-python SN3), a nested dict result built from fields
               # "a__b" (R2-J), the Python result object a method returns (STL's DecomposeResult: its attributes)
               "size_square", "python_name", "python_positional", "nested_result", "result_object",
               # lane core-forms (T1): each output row is a function of its own input row and the fitted state alone
               # (SchemaMethod.rows_independent; the manifest's "rows_independent"; a serving batch may join requests)
               "rows_independent",
               # lane w937a: the method changes its estimator though it answers something else (`method_changes_state`)
               "changes_state",
               # lane w1438: it does so only under a setting, {"param": p, "not_in": [values that leave it alone]}
               # (IterativeImputer.transform draws on under sample_posterior); manifest only (`check_changes_state`)
               "changes_state_when",
               # lane core-forms (B3): a ParameterGrid / ParameterSampler candidate answered as its values ("one" /
               # "list"; SchemaMethod.grid_candidates)
               "grid_candidates",
               # (2026-12-15) what the method's answer IS, a property every valid answer has (ANSWER_KINDS):
               # "probabilities" each row sums to one and every element lies in [0, 1]; "probability_parts" every
               # element in [0, 1]. Manifest only: the verify tests and the default-settings cases judge it
               # (tools/ops/conformance_cases.py `_method_expects`)
               "answer_kind",
               # parity-classic W2 (lane parity): Python's second name of an optional input ({"Y": "y"}:
               # _PLS.transform(X, y=None, Y=None), Y the deprecated alias of y; the input's own name wins when both
               # are given, as the old door chose); manifest only: Python takes it `Y=None` at its python_positional
               # place, every other adapter skips it as it skips an unused name (offer.unused_names)
               "python_input_alias",
               # parity-nn W-NN7 (lane parity): one sentence saying why this method of the old Python image is a
               # Python idiom and no operation (SGD.param_device answers the old training image's device array);
               # manifest only: the Python template offers no def for it and writes no LEFT line
               "python_idiom",
               # parity-nn W-NN16 (lane parity): Python's ONE state dict = a JSON text field / param + named arrays
               # ({"text", "arrays"}); manifest only
               "python_state_dict",
               # parity-nn W-NN13 (lane parity): Python keyword arguments that are arrays appended to the block after
               # its variadic list ([{"name", "list"?, "required"?, "flag"?, "count"?}]); manifest only
               "python_block_keywords",
               # decision (m): the method's ONE "output" holds 0-based positions (the trees' apply leaves; an "outputs"
               # entry carries its own mark)
               "positions",
               # lane core-asks (AC-1, adapters4 / genfix4 G4-4): the method's ONE rows "output" is in the MODEL's own
               # dtype (Sequential predict / predict_proba of a float64 or float16 model; the core answers it in
               # mojolearn_member_output_form's dtype). The manifest carries it as the output's "dtype_from_block", the
               # attribute's form for "each read answers its dtype" (one form, not a new one); the typed templates
               # (plan.method_plan "output_dtype_from_block") then return an any-dtype array
               "output_dtype_from_block",
               # (2026-12-15) the method's ONE rows "output" is a member's own answer passed on (a search's
               # best_estimator_, a pipeline's last step, RFE's and TransformedTargetRegressor's estimator, a stack's
               # final estimator, a union's or multi-output's members side by side, a parallel copy's): its RESULT is in
               # that member's dtype, a dst caller gets the declared dtype by the core's one conversion (THE CALLER'S
               # OUTPUT DTYPE). Manifest only: a typed adapter keeps the declared dtype (its dst); the verify states no
               # dtype for its RESULT (tools/ops/conformance_cases.py `method_call_expects`)
               "member_dtype",
               # an input's Python argument name(s) ({"X": ["ID", "TIME"]}, {"y": "durations"}): the signature check reads
               # them as data, the manifest lets an adapter take the keyword (audit-p3-n-surv G-2)
               "input_names",
               # V2 validation: a method Python spells as a MODULE def taking the estimator first (hdbscan's
               # approximate_predict); a method the Python class does not have yet (GARCH.simulate: served in C, the
               # Python pass adds it): the signature check reads the def / skips the method
               "python_function", "python_pending",
               # audit extras-into-core (2026-12-09): the public module python_function is placed in (else the
               # estimator's modules) and the name of its first argument (else "estimator")
               "python_function_module", "python_function_self",
               # lane w647 (PyTorch alignment N6 / item 1 f): the module-level form takes the method's own arguments
               # and its receiver is the first argument's session (torch.nn.functional.relu(input): an ops.Tensor
               # knows its session); one entry, the method's own C call (no second body)
               "python_function_tensor",
               # lane wire-gen (docs/plans/WIRE_WAVE1_CONTRACT.md G1 / G2; the grammar C54 / C59 of
               # docs/plans/SCHEMA_READER_SPEC.md): a method run by a typed core admission (SchemaMethod.admit), its
               # array block, the caller's names for it, the refusal of an unknown name; C60 a sparse X rule (lane
               # sparse); manifest only: the names Python requires that the C form defaults (lack-b W2), no ignored y
               # (lack-b W8), boolean flags selecting another method (lack-a W2), optional inputs Python takes by
               # position (misc-b W3), lm1 G4's input forms, lack-b2's dict / tuple / ragged forms
               "admit", "arrays", "named", "unknown_text", "sparse", "python_required", "python_no_y",
               "python_flags", "none_positional", "x_dtype", "ragged", "dict_keywords", "core_answer",
               "python_dict_keyword", "python_tuple_keyword", "python_result", "python_returns", "python_ragged",
               "python_ragged_output",
               # lane w630 (task L7; manifest only): the method keeps the caller's arrays past the call (a borrowed
               # element of SingleCellData.set): the params whose values key what it keeps; a language that pins
               # arrays on its object (Python) keeps them under those values until the same key is set again or
               # the object is freed (python_template `keeps_arrays`); "keeps_unless" (lane w630a) the bool param
               # whose True value makes the core copy them instead (SingleCellData.set's copy): nothing is kept then
               "keeps_arrays", "keeps_unless",
               # lane parity29 (manifest only): the entry of Python's one dict argument (python_dict_keyword) that holds
               # the constructor's settings, set on the estimator before the state is restored (SCVI.set_state's
               # init_params, which the old door merged into the settings: bindings/scvi_pyapi_door.mojo:346-381)
               "python_dict_settings",
               # lane wire-gen2 (nn-graph W5; manifest only): Python spells this method as the assignment of one
               # property (GCNConv.set_cached is `layer.cached = v`) / of these attributes (MoEBlock.set_weights is
               # `block.router = ...`)
               "python_property_setter", "python_attribute_setters",
               # lane wire-gen2 (nn2a2; manifest only): the keyword Python takes as *args (lane w664: "varargs", the
               # class-level key's name, was "python_star"; on a method only Python's template reads it)
               "varargs",
               # lane api-fix (via core10, its FOR orchestrator 1; manifest only): Python's positional layer arguments
               # (nn_sequential.json: Sequential.append('linear', 16))
               "python_layer_args",
               # lane w640 (S4, PyTorch construction option D): the layer classes a Sequential layer method declares
               # (`declaration_estimators` makes each one a NN_LAYER spec class from the method's own row)
               "declaration",
               # lane w650 (S6): the loss classes Sequential.configure takes (`loss_estimators` makes each one a
               # NN_LAYER spec class from the configure row's list)
               "losses",
               # lane integ2 (nn2b2 W2; manifest only): a method the adapter calls itself, the attributes its JSON
               # output builds, a property `del` resets
               "python_hidden", "python_attributes_from", "python_property_deleter",
               # lane w885 (manifest only): Session's "function", the method behind the library's functions in a session
               # (plan.py "calls_functions": s.fft.rfft(x) where a language's attributes can be names)
               "calls_functions",
               # lane w667 (task O; manifest only): the method's group param (python_dict_lift) whose Python dict
               # carries the method's "holds" arrays as its 'params' (torch's add_param_group({'params': [...]}))
               "python_group_arrays",
               # audit w683a (manifest only): Python attributes built from an OFFERED method's typed rows and names
               # ({attribute: [an I64 (n, 12) io rows output, its TEXT names output]}: ImportedProgram.io_layout's
               # inputs / outputs, which replaced the JSON method io)
               "python_layout_attributes",
               # lane wire5-gen (leftovers3 W-LO13; manifest only): a method the C form ADDS that Python does not
               # offer (load_parameters, load_registry: the second call of a delivered construction): generated as a
               # private method, counted by the parity tool as a C-side addition
               "c_only",
               # 2026-12-07 (lanes dist-optim / dist-train): a PUBLIC method that is new with the C library (the old
               # Python class has none to compare: an optimizer's step_all_reduce / join); offered by every adapter
               "c_new",
               # lane parity-wiring round 2 (manifest only): THE ANSWER Python gives for the call: {"form": "self"}
               # (the estimator: Sobol / Halton reset, fast_forward), {"form": "none"} (load_state_dict), {"form":
               # "scalar_dict"} (the RESULT's fields as Python ints: state_dict), {"form": "shaped", "values": <field>,
               # "shape": <field>} (the values reshaped by the shape field, a Python scalar for an empty shape: the
               # RandomStream draws): parity-main G03 W4 - W6
               "python_answer",
               # lane parity-wiring round 2: a series-major "[s,h]" output presented (h,) by the core when one series
               # of a 1-D y was fitted (SCHEMA_SHAPE_FORM_SERIES_BY_Y; parity-main G11 W5, G15 W5)
               "squeeze_series", "squeeze_single_output",
               # lane runtime-decisions (was wiring-core's manifest-only "python_rank3"): a rows x (s * o) answer the
               # CORE presents at rank 3 (rows, s, o) for every adapter (SCHEMA_SHAPE_FORM_STAGES): {"count": k} or
               # {"param": <construction param counting the stages>}
               "staged_by",
               # lane wiring-core (parity-main G17 W1): X "[n,d]" may be given as a rank-4 array (n, c, h, w), passed as
               # its n x (c * h * w) C-order matrix (MOJOLEARN_INPUT_X4 in the method's input mask)
               "x_rank4",
               # lane wiring-core (parity-main G01 W1): a FIT method that also takes the fit keywords of the nested
               # estimator given as this param (RFE.fit(**fit_params): SchemaMethod.fit_keywords_of); Python's def
               # takes **fit_params, the core reads them by that estimator's fit view. Of a named estimator list
               # (Pipeline's steps) the caller names each keyword after a step, stepname__sample_weight
               # (core/member_fit_keyword.mojo)
               "fit_keywords_of",
               # (lane runtime-decisions: "exog_rows" is gone; the core lays a forecaster's exog out from any rank,
               # core/member_call_forms.mojo member_call_exog, tsa/forecast_member.mojo forecast_exog_rows)
               # lane wiring-core (manifest only, layout): a rank-1 X is ONE row (1, d) and the one answer a Python
               # scalar (G10 W3 copulas); a rank-1 X (or a number) is n x 1 and the answer comes back in X's rank (G11 W1
               # Cholesky.solve, KaplanMeierFitter)
               "x_vector_row", "x_vector_column",
               # lane core8 (capi-root2 NOT DONE; thin7-core g2 #2): X is NOT in the fitted feature space (Cholesky's
               # solve takes right-hand sides B): its column names are never matched to the fit's
               # (SchemaMethod.x_not_features; the C root's `_feature_names_x`)
               "x_not_features",
               # lane core9 (nn-gaps2 FOR orchestrator 2): the method's own refusal of an unknown keyword, "{key}" the
               # keyword (SchemaMethod.unknown_text -> its keyword view's SchemaEstimator.unknown_text)
               "unknown_text",
               # lane wiring-core (G16 W4; manifest only): X of any rank as one column, the answer in X's shape
               "x_any_rank",
               # lane wiring-core (G14 W9; manifest only): a structured y (event, time) as n x 2 rows, event first
               "y_structured",
               # lane adapter-split-key (was wiring-core G16 W5's Python-only "python_split_by"): the (n, sum k_j)
               # answer cut by columns into one (n, k_j) array per output, k_j the values of the fitted integer vector
               # attribute it names (None: one output, the answer whole); every adapter renders it (audit: ONE path)
               "split_by_attribute",
               # lane wiring-core (G08 W7; manifest only): X (..., d) as (prod(leading), d), the answer in X's shape
               "x_lead_rows",
               # lane fix-convc-audit (THE FIELD FORM, core/member_schema_types.mojo METHOD_X_FIELD*): Python's field is
               # X's trailing k axes (2 or 3; a real X of a complex method one more, its (re, im) pairs), its leading
               # axes the rows, given back on the answer; "field_block": the member's export block of ONE field's
               # answer extents (SchemaMethod.field_block, core/member_result.mojo `member_result_field_rows`)
               "x_field_axes", "field_block",
               # lane w10-python (SchemaMethod.keyword_sized): the output's width / dtype follows the call's keywords
               # (ImportedTreeModel.predict's pred_leaf): presented MOJOLEARN_CALL_FORM_KEYWORDS
               "keyword_sized",
               # audit doors-meta H (manifest only): a method whose answer every adapter ITERATES lazily, a window at a
               # time: {"window": <the method answering the splits [start, start + count)>, "total": <the method
               # giving their count>, "chunk": <the splits a window asks>} (LeavePOut.split over split_window)
               "iterated",
               # lane thin2-core (THE PAIRS FORM, core/member_result.mojo `member_result_pairs`): [first, second], a
               # method whose outputs are [first, first_ends, second, second_ends] answered by the core as the LIST of
               # (first, second) pairs ("<j>.0" / "<j>.1", "@nesting"); every "iterated" window method states it
               "pairs",
               # lane thin4-core (D1 f; was python_capi `_shaped`'s key): {"first": <output>, "dict": [outputs]}, the
               # answer as the PAIR (first, {name: value} over the listed outputs, in that order): fields "0" and
               # "1.<name>", "@nesting" the root a TUPLE of 2 (Generator.dropout's (y, key)); SchemaMethod.pair_first /
               # pair_dict, core/member_result.mojo `member_result_pair_dict`
               "answer_pair"}
#: lane parity-wiring round 2: the forms of a method's "python_answer"
PYTHON_ANSWERS = ("self", "none",
                  # lane wiring-core: the RESULT's fields as a dict / SimpleNamespace (G08 W4 config, get_state,
                  # G02 W7 admit methods), an array's elements as a list. (Lane thin4-core D1 c / f: "scalar" (an
                  # output's "rank": 0), "tuple_of_tuples" (the core's list form) and "scalar_dict" (outputs of
                  # "rank": 0 with "dict_of") are gone: the core answers each)
                  "dict_of", "list", "namespace",
                  # the named attribute after the call (G11 W6: a decode session's sync_state returns its state)
                  "attribute",
                  # the call's answer and the named fitted attributes as one tuple while the estimator's setting
                  # "when_setting" is truthy, else the answer alone (umap-learn's UMAP.fit_transform with output_dens:
                  # (embedding, rad_orig_, rad_emb_))
                  "with_attributes",
                  # lane wiring-rows (G12 W8): WaveletPacket's node object(s) (path, node_name, level, data) from the
                  # RESULT's "path" TEXT field(s) and the "values" output (one node: __getitem__; a list: get_level)
                  "node", "nodes",
                  # lane old-python-core r2 F3 (old bindings/mojolearn/lm_corpus.py:271): Python's lazy iterator of
                  # (step, item) over the core's answer for `count` steps from `start` (params named by "start",
                  # "count", "depth"; outputs "index" the steps, "values" the items stacked step by step), made
                  # `depth` steps per core call, an error raised at its own step (TokenBatches.prefetch)
                  "steps",
                  # lane old-python-core r2 F4 (old bindings/mojolearn/importers/_program.py:62): PyTorch tensors in
                  # (the method's variadic array list) and out (ImportedProgram.run_torch); no other key
                  "torch")
ATTRIBUTE_KEYS = {"name", "shape", "dtype", "doc", "block", "shape_query", "labels", "constant", "constant_text",
                  "c_pending", "row", "at", "as", "column", "columns", "stride", "block_dim", "negate", "part",
                  "codes_as_labels", "refuse_unless_zero", "list_from", "note",
                  # pass 3 (2.6): a list of arrays (blocks NAME, NAME+1, ...) and a text attribute's value form
                  "list", "text_codes",
                  # lane AUDIT-RSCE: the attribute exists only when NEW word `at` is one of `in` (HighlyVariableGenes'
                  # dispersions_ / variances_ share a block and exist per flavor, as the Python class sets them)
                  "when_word",
                  # pass 3 wave 1 (wired by W1C-GEN): the state's NEW words (M-XNB SN1), one element once per row of
                  # another block (AUDIT-P3-M-XNB SN3), the route's mode as text (M-NB SN3), a rank chosen by a NEW
                  # word (AUDIT-P3-M-MIX S1)
                  "new_words", "repeat_rows_of", "mode_text", "shape_by_word",
                  # W1C-CORE's: the fit's copy flag (input_copied_, M-NB SN4) and a handle-valued attribute (decision
                  # (d): "state": true beside "block", a NEW state the caller owns)
                  "fit_copied", "state",
                  # W2-GEN: always Python's None (audit-p3-n-rand N-1); a block of NUL-ended UTF-8 values (audit-p3-n-surv
                  # SN-TEXT); a dtype each read answers (audit-p3-n-mixbayes R2-G); a state list of ANOTHER family and
                  # the fitted blocks each item carries (audit-p3-n-surv SN-STATE); Python's composed object of other
                  # attributes (audit-p3-n-seqss SN6; manifest only); the 0-based position mark (decision (m))
                  "none", "text_block", "dtype_from_block", "state_family", "state_fitted", "compose", "positions",
                  # lane GENFIX3 (AUDIT-W2-GEN FOR GENFIX (a)): a meta-estimator's RESULT attribute (cv_results_,
                  # best_estimator_, estimators_, ...), served by mojolearn_estimator_result (ensemble/meta_admit_named.mojo
                  # `meta_admit_result`); mojolearn_estimator_attribute refuses it pointing there
                  "result",
                  # lane wire-gen (WIRE_WAVE1_CONTRACT.md G1 / G2): the estimator itself (misc-b W3, with c_pending);
                  # a zero-argument method in Python (lack-a W5); a U8 attribute's text form (lm1 G2); a U8 list of
                  # byte strings split by an I64 lengths block (lm1 G5, SchemaAttribute.ragged_block)
                  "self", "python_method", "text", "ragged_lengths",
                  # lane wiring-rows (G17 W2; manifest only): a list attribute whose items' shapes another list holds
                  "item_shapes_from",
                  # lane wire-gen2: lack-a3 W15 (an "at" element below zero reads as Python's None:
                  # SchemaAttribute.none_negative), lack-a3 W16 (the import block names of each item of a state list:
                  # SchemaAttribute.state_blocks, GaussianProcessClassifier.estimators_), lack-b2 W9 (the adapters answer
                  # this integer value as their language's None; manifest only). (lane thin7-core: lack-b3 W-DICT's
                  # "dict_keys" / "dict_types_of" are the core's "mapping" container with "item_types_of" now)
                  "none_negative", "state_blocks", "none_sentinel",
                  # lane w520-s1a: a labels_dict whose kept labels hold their own tables, each table's first two
                  # extents the rows and columns of the named attribute (SchemaAttribute.label_table_at)
                  "label_tables_like",
                  # lane integ2 (nn2b2 W2; manifest only, the C reader refuses naming get_params): the construction's
                  # value of that name, the class's constant text
                  "param", "class_value",
                  # lane parity-wiring (wave 3): THE PRESENTED FORMS THE CORE ANSWERS (SchemaAttribute.present_bits,
                  # core/member_present.mojo; every adapter reads mojolearn_estimator_attribute_form): a one-element
                  # read a scalar; the target axis dropped after a fit on a vector y; an unmet {"at", "in"} NEW-word
                  # condition read as None (when_word's None form); an empty read None. A rank-3 attribute's extents
                  # from the state's words ({"lead_word": k} or {"middle_pow2_of": "<scalar attribute>"}).
                  "scalar_when_one", "rank_by_y", "none_unless_word", "none_when_empty", "rank3",
                  # audit deleted-api-audit: the LAST (target) axis dropped after a fit on a vector y ("[n,t]":
                  # KernelRidge dual_coef_)
                  "rank_by_y_last",
                  # lane w708b: a [t,d] of one row is that row, a vector, whatever y's rank (Ridge coef_, raveled by
                  # scikit-learn for a y of shape (n, 1) too); the t axis of an [n,t,a] whose extents its shape_block
                  # gives, dropped after a fit on a vector y (RidgeCV cv_results_)
                  "vector_when_one_row", "rank_by_y_middle",
                  # lane parity-wiring (manifest only; tools/ops/adapter_templates/plan.py `container_of`): THE
                  # CONTAINER a language presents the read in, decided once in the plan: "tuple" | "list" | "dict"
                  # (with "item_types": the Python type of each element, cycled: ["int", "float"] fit_loop_, ["int"]
                  # a kernel_size, ["bool"]; "rows": true one container per row) and the dict's keys ("keys_from": the
                  # attribute whose values key each item: CauseSpecificCoxFitter.fitters_ by causes_)
                  "container", "item_types", "container_rows", "keys_from", "csr_shape", "item_keys",
                  # lane wiring-core (parity-main G07 W2): the param whose given spelling a text read answers when the
                  # two are the same word (effective_metric_ of metric); lane leftovers-b: read by the CORE
                  # (SchemaAttribute.spelling_of), no longer a manifest key
                  "spelling_of",
                  # lane wiring-core (G16 W5; manifest only): a RESULT attribute's [values field, lengths field]
                  # presented as a list of per-item arrays
                  "split_fields",
                  # lane parity-wiring (parity-large-c W5): the export block whose float64 words are the attribute's
                  # FULL shape for this state (SchemaAttribute.shape_block; up to MOJOLEARN_SHAPE_MAX 8 extents, read
                  # with mojolearn_estimator_attribute_shape_n)
                  "shape_block",
                  # lane thin7-core (item 2): a whole-block attribute the caller may assign on a fitted state, the
                  # attribute's own shape (SchemaAttribute.assignable; capi mojolearn_estimator_set_attribute)
                  "assignable",
                  # lane thin7-core (item 1): a "mapping" container's {item key: construction param} (the item's type)
                  "item_types_of"}
#: lane parity-wiring: SchemaAttribute.present_bits by schema key (core/member_schema_types.mojo SCHEMA_PRESENT_*), and
#: SchemaAttribute.rank3_kind by "rank3" key (SCHEMA_RANK3_*)
PRESENT_BITS = {"scalar_when_one": 1, "rank_by_y": 2, "none_unless_word": 4, "none_when_empty": 8,
                "rank_by_y_last": 16, "vector_when_one_row": 32, "rank_by_y_middle": 64}
RANK3_KINDS = {"lead_word": 1, "middle_pow2_of": 2}
#: lane parity-wiring: the containers an attribute / output may be presented in, and their element types
CONTAINERS = ("tuple", "list", "dict",
              # round 2 (parity-main G03 W2): a 3-item list attribute (indptr, indices, data) presented as a CSR record
              # of shape "csr_shape" ([an attribute or "rows", an attribute or "rows"])
              "csr",
              # lane wiring-core (Python presentations; Julia / R and the typed languages keep the read): "records" (a
              # list of dicts over "item_keys" per row, G02 W4 last_shards_) is RETIRED (audit w540-p4a: its one attribute went with the retired parallel query holder and the retired reference-sharded k-NN holder, so the form goes too), "named" a list read's items as a dict
              # over "item_keys" (G12 W6 MCMC.last_state), "ragged" a tuple of tuples cut by the ends attribute
              # "keys_from" (G07 W1 parameter_shapes), "labels_dict" {label: the read} over the labels attribute
              # "keys_from", the first label left out for two labels (G19 W3 LogisticRegressionCV.scores_)
              "named", "ragged", "labels_dict",
              # lane wiring-rows (Python presentation; G12 W5 BayesianGaussianMixture weight_concentration_): a rank-2
              # read as a tuple of its row arrays (the 'dirichlet_process' pair), any other rank the read as it is
              "rows_tuple",
              # lane thin7-core (item 1; was "dict_keys", every adapter's map): a vector read's elements as one mapping
              # over "item_keys", item k's type by "item_types_of" {key: param} (the param's int-ness) or "item_types"
              "mapping")
ITEM_TYPES =("int", "float", "bool", "str")
# (spec C45's "digest" grammar, DIGEST_* and its checker / emitter, was DELETED by lane W1C-GEN, 2026-12-06: lane
# M-DIGEST made the core's ONE digest rule, core/member_digest.mojo, which reads no schema member; recoverable at
# ab450870a9. AGENTS.md "remove what a change made unnecessary".)
COND_TESTS = {"in", "not_in", "codes", "not_codes", "truthy", "none", "differs_from_default", "equals", "not_equals",
              "positive", "lt_param", "le_param", "gt_param", "ge_param", "lt", "le", "gt", "ge", "below_rows"}

# ---- placeholders (spec 0.10)
PLACEHOLDER_RE = re.compile(r"\{([a-z_][a-z0-9_]*(?::[A-Za-z_][A-Za-z0-9_]*)?)\}")
# {int}: str(int(v)) (spec C38, afam1-e2 A3; core/member_schema.mojo `schema_format_at`)
EVERY_TEXT = {"repr", "str", "type", "estimator", "repr_float", "repr_int", "fixed6", "int",
              # audit-p3-n-seqss SN3 (c) (W2-GEN): {method} the calling method's name, filled by the core on a no-fit
              # state's call-stage refusal ("KalmanFilter.{method}: ...")
              "method"}
#: Literal braces, never filled (merge of lanes w550-a3 / w550-a4): scikit-learn's Options(Real, {np.inf}) text writes
#: "a float among {inf}" (sklearn/utils/_param_validation.py Options.__str__, the options' reprs in braces); the core's
#: `schema_format_at` replaces only the placeholders above, so the word stays as written (RANSACRegressor max_trials,
#: max_skips, stop_n_inliers)
LITERAL_TEXT = {"inf"}


class SchemaError(Exception):
    pass


_PROBLEMS = []


def problem(where, text):
    """One rule-zero problem (collected: `load` reports every one, then stops)."""
    _PROBLEMS.append("%s: %s" % (where, text))


def own_multi_device(p):
    """`p` is one of Mojolearn's own multi-device parameters (lane w520-d2): `devices` and its `*_per_shard` words."""
    return isinstance(p, dict) and isinstance(p.get("name"), str) and (
        p["name"] == "devices" or p["name"].endswith("_per_shard"))


#: the parts of a sparse matrix in the order SciPy writes them, csr_matrix((data, indices, indptr), shape)
SPARSE_PARTS = ("data", "indices", "indptr", "shape")


def sparse_answers_in_order(methods):
    """AN ESTIMATOR'S SPARSE ANSWER COMES IN THE ONE ORDER OF EVERY SPARSE ANSWER, data, indices, indptr, shape (lane w907a,
    lane w902's needs; a function's: autograd/function_node.mojo `_parts_in_order`, core/sparse_result.mojo), whatever order
    its row lists them in (the vectorizers' and the neighbor graphs' rows give their blocks: indptr, indices, data). Each
    output keeps its own block and words, so only its place moves. Applied to every row as it is read, so no row can answer
    another order. A graph without values (decision_path) is indices, indptr. A ragged list (radius_neighbors' distances
    beside them) is no sparse matrix and keeps its row's order."""
    for m in methods if isinstance(methods, list) else []:
        outs = m.get("outputs") if isinstance(m, dict) else None
        if not isinstance(outs, list) or not all(isinstance(o, dict) for o in outs):
            continue
        names = {o.get("name") for o in outs}
        if {"indices", "indptr"} <= names <= set(SPARSE_PARTS):
            m["outputs"] = sorted(outs, key=lambda o: SPARSE_PARTS.index(o["name"]))


def own_params_last(params, where):
    """THE TABLE ORDER OF MOJOLEARN'S OWN PARAMETERS (lane w696; AGENTS.md "Parameters are what people expect" and "The
    interface hierarchy": the reference's parameters first, Mojolearn's own after them): `params` with every
    `own_multi_device` parameter moved after all the others (each group in its JSON order). Lane w520-d2 listed devices
    (and the shard words) FIRST in 45 rows, so mojolearn_estimator_param(family, 0) answered devices instead of a
    scikit-learn parameter. Their place is only a table order: they carry no pack word (the state's named values, read
    by core/member_devices.mojo) and every saved state names its values by name (core/archive_member_module.mojo
    `archive_params_text`), so the C parameter index, the Mojo rows' pack walk and the construction's refusal order take
    them last and no stored layout moves. Applied to every row as it is read, so no row can put them first again; a
    pack word on one of them is a problem (its move would reorder the packed words)."""
    # (lane w696a) THE RULE IS BY NAME, SO ITS MISS IS A PROBLEM, NEVER SILENT: an estimator parameter that reads as a
    # multi-device word (a name holding "shard", or ending in "devices") with no pack word and not recognised by
    # `own_multi_device` would keep its JSON place, first again; it is refused here, so the lane that adds it names it
    # `*_per_shard` (or extends `own_multi_device`) in the same change. A packed one (lm_byte's and cross_vendor's own
    # logical_shards, Mojolearn's own estimators whose every parameter is its own) is not moved and not asked.
    # Not moved by this rule, as before it: `device` and `numeric_mode` (Mojolearn's own one-device and mode words, the
    # first table entries of some 200 rows since long before lane w520-d2; many carry pack words, and the slot / append
    # packs are laid out in the walk's order, so moving them would change stored layouts). The order a caller sees is
    # the row's "signature", never this index
    if not isinstance(params, list):
        return params
    for p in params:
        if not isinstance(p, dict) or not isinstance(p.get("name"), str) or own_multi_device(p) or "pack" in p:
            continue
        if "shard" in p["name"] or p["name"].endswith("devices"):
            problem(where, "param %s reads as one of Mojolearn's own multi-device parameters but `own_multi_device` "
                    "does not recognise it: name it *_per_shard (or extend `own_multi_device`), so `own_params_last` "
                    "puts it after the reference's parameters" % p["name"])
    own = [p for p in params if own_multi_device(p)]
    for p in own:
        if "pack" in p:
            problem(where, "param %s is Mojolearn's own multi-device parameter: it takes no pack word (its table place "
                    "is after the reference's parameters, `own_params_last`)" % p.get("name"))
    return [p for p in params if not own_multi_device(p)] + own


def _is_int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _keys(obj, allowed, where):
    """Rule zero at one level: an object whose every key is in `allowed`. A key starting with "_" is the generator's
    own (`_file`, `_conds`, `_request`, `_methods`, ...: written into the loaded dict by `load` / the checks, and
    present when a dict is checked again); an AUTHORED key never starts with "_" (`parse_json` refuses one, the one
    place a schema file is read), so this skip accepts nothing a file wrote. Lane P3-W1-AUDIT: before, each level
    listed some internal keys and not others, and a second check of one dict refused `_conds` / `_request`."""
    if not isinstance(obj, dict):
        problem(where, "is %r, not an object" % (obj,))
        return False
    for k in obj:
        if isinstance(k, str) and k.startswith("_"):
            continue
        if k not in allowed:
            problem(where, "unknown key %r (rule zero; this level takes: %s)" % (k, ", ".join(sorted(allowed))))
    return True


def mojo_str(text):
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


def mojo_float(x):
    """A float64 literal. +-inf and NaN are std.math's (`inf[DType.float64]()`): never Float64.MAX, which a user's
    own MAX would read as (C7)."""
    if isinstance(x, str):
        x = {"inf": math.inf, "-inf": -math.inf, "nan": math.nan}[x]
    r = repr(float(x))
    return {"inf": "inf[DType.float64]()", "-inf": "-inf[DType.float64]()", "nan": "nan[DType.float64]()"}.get(r, r)


def number_of(v):
    """A JSON number, or "inf" / "-inf" / "nan" (NaN and infinities are not JSON: C7 default_number rule)."""
    if isinstance(v, str):
        return {"inf": math.inf, "-inf": -math.inf, "nan": math.nan}[v]
    return float(v)


def _is_number_word(v):
    return _is_num(v) or v in ("inf", "-inf", "nan")


def value_words(v):
    """(SCHEMA_VALUE_* name, number, text) of a JSON default (a list: a NUMBERS default, its elements apart; an
    object: a DICT default)."""
    if isinstance(v, list):
        if not all(_is_num(x) for x in v):
            raise SchemaError("default %r: a list default is a list of numbers" % (v,))
        return "SCHEMA_VALUE_NUMBERS", 0.0, ""
    if isinstance(v, dict):
        return "SCHEMA_VALUE_DICT", 0.0, ""
    if v is None:
        return "SCHEMA_VALUE_NONE", 0.0, ""
    if isinstance(v, bool):
        return "SCHEMA_VALUE_BOOL", 1.0 if v else 0.0, ""
    if isinstance(v, int):
        return "SCHEMA_VALUE_INT", float(v), ""
    if isinstance(v, float):
        return "SCHEMA_VALUE_FLOAT", v, ""
    if isinstance(v, str):
        return "SCHEMA_VALUE_TEXT", 0.0, v
    raise SchemaError("default %r is not a JSON value the schema reads" % (v,))


#: The pass-3 family numbers (docs/plans/C_LIBRARY_PASS3_SPEC.md 7.0 "FAMILY NUMBERS": fixed in the spec because the
#: wave-1 lanes write the schema files of these families before lane W1 writes them into core/member_families.mojo).
#: A schema file may name one of them while core/member_families.mojo does not have it yet; once it does, the two
#: numbers must agree (a SPARE number of core/member_families.mojo is the free slot W1 renames).
PASS3_FAMILIES = {"SURVIVAL": 44, "SURVX": 45, "SEQMC": 46, "STATESPACE": 47, "MIXEDMODELS": 48, "BAYES": 49,
                  "NLME": 50, "GEOSTAT": 51, "COPULA": 52, "RANDSTREAM": 53, "CAUSAL": 54, "CONFORMAL": 55,
                  "EXPLAIN": 56, "SPLIT": 57, "FORECAST_X": 58, "GRAPH": 59, "SIGNAL": 60, "FFT": 61,
                  # W2 (wiring-contracts.md W2-CAPI: NN0 reserved 62-72, so the next free numbers in the order the
                  # brief lists the lanes: new-biomed, new-csp, new-finance)
                  "BIOMED": 73, "SIGNAL_SPATIAL": 74, "COVARIANCE": 75,
                  # lane wire-gen (docs/plans/WIRE_WAVE1_CONTRACT.md A1; C_LIBRARY_NN_SURFACE.md 8): the NN / LM
                  # surface 62-72 (63, 64, 66, 69 reserved: their lanes land in wave 2), P1c's CROSS_VENDOR; CAUSAL
                  # stays 54 (above). (P1b's PARALLEL, 76, is retired: lane w540-p4 merged its four holder classes
                  # into the estimators' devices, NO_DUPLICATES P4.)
                  "NN_SESSION": 62, "NN_SEQUENTIAL": 63, "NN_LAYER": 64, "NN_BLOCK": 65, "NN_OPTIM": 66,
                  "NN_SCHEDULE": 67, "NN_GENERATOR": 68, "NN_SCVI": 69, "LM_TOKENIZER": 70, "LM_BYTE": 71,
                  "LM_CAUSAL": 72, "CROSS_VENDOR": 77}
# (lane w630a: SINGLE_CELL_DATA 80 is no row here: core/member_families.mojo names it until lane w622 merges, its leaf
# core/member_family_single_cell_data.mojo after, and `family_numbers` reads it from there)


def family_numbers():
    """{MEMBER_FAMILY_ suffix: number} of core/member_families.mojo, with the pass-3 numbers of the spec beside them
    (`pass3_families`)."""
    # lane w622-untangle-hubs: the record and its leaves (core/member_family_<name>.mojo; core/member_families.mojo's
    # note A NEW FAMILY IS A LEAF), the record first; audit w622a: through the one reader (tools/ops/member_leaves.py),
    # which refuses a number given two names (COUNT, core/member_family_count.mojo's, is no family)
    try:
        found = _LEAVES.family_numbers(FAMILIES)
    except _LEAVES.LeafError as problem_text:
        raise SchemaError(str(problem_text))
    return pass3_families(found)


_FAMILY_CACHE = {}
#: core/member_abi.mojo's words, set once per run by `load_all` (lane wire-gen: the names rule's block number)
_ABI = {}


def family_of(name):
    """MEMBER_FAMILY_<name>'s number (`family_numbers`, read once per run; raises SchemaError for an unknown name)."""
    if not _FAMILY_CACHE:
        _FAMILY_CACHE.update(family_numbers())
    if name not in _FAMILY_CACHE:
        raise SchemaError("MEMBER_FAMILY_%s is no family of core/member_families.mojo or the pass-3 list" % name)
    return _FAMILY_CACHE[name]


def pass3_families(found):
    """`found` (core's families) with PASS3_FAMILIES added: a pass-3 name core already has must carry the spec's
    number, and a pass-3 number core gives to another name must be a SPARE one (raises SchemaError)."""
    out = dict(found)
    by_number = {n: name for name, n in found.items() if name != "COUNT"}
    for name, number in PASS3_FAMILIES.items():
        if name in found:
            if found[name] != number:
                raise SchemaError("core/member_families.mojo MEMBER_FAMILY_%s = %d; the pass-3 spec (7.0) fixes %d"
                                  % (name, found[name], number))
            continue
        other = by_number.get(number)
        if other is not None and not other.startswith("SPARE"):
            raise SchemaError("core/member_families.mojo gives %d to MEMBER_FAMILY_%s; the pass-3 spec (7.0) fixes it "
                              "for %s" % (number, other, name))
        out[name] = number
    return out


def abi_numbers():
    """MEMBER_OP_* / MEMBER_BLOCK_* / the dtype words of core/member_abi.mojo, by their suffix."""
    # the dtype words live in their leaf core/member_dtypes.mojo (moved unchanged out of member_abi.mojo, 2026-12-14)
    # (lane w1185: and the interface's topic files, core/abi/, through the one reader of them all)
    text = MEMBER_DTYPES.read_text() + "\n" + _ABI_FILES.abi_text(SRC)
    return {m.group(1): int(m.group(2)) for m in re.finditer(r"^comptime MEMBER_(\w+) = (\d+)", text, re.M)}


def routed_families():
    """The family numbers core/member_route_resolve.mojo routes (MEMBER_ROUTE_FAMILIES "Name (n), ...")."""
    found = re.search(r'^comptime MEMBER_ROUTE_FAMILIES = "([^"]*)"', ROUTE_RESOLVE.read_text(), re.M)
    if not found:
        raise SchemaError("%s has no MEMBER_ROUTE_FAMILIES" % ROUTE_RESOLVE.relative_to(SRC))
    return {int(n) for n in re.findall(r"\((\d+)\)", found.group(1))}


# ---- core's words (2.1): every constant this file writes as a number, checked against core


def core_words():
    """{name: value} of every SCHEMA_* number this generator writes (spec 2.1)."""
    out = {}
    for k, name in enumerate(KIND_WORDS):
        out[name] = k
    out["SCHEMA_VALUE_KINDS"] = VALUE_KIND_COUNT
    out.update(READ_CODES)
    for s, code in STAGE_CODES.items():
        out[STAGES[s]] = code
    out.update(PACK_CODES)
    out.update(COND_CODES)
    out.update(ACCEPT_CODES)
    for key, name in ATTR_SOURCE_NAMES.items():
        out[name] = ATTR_SOURCES[key]
    for key, code in SCORES.items():
        out["SCHEMA_SCORE_" + key.upper()] = code
    for key, code in ESTIMATOR_ROLES.items():
        out["SCHEMA_ESTIMATOR_" + key.upper()] = code
    out["SCHEMA_AS_BOOL"] = AS_DTYPES["BOOL"]  # the table writes it as a number (attribute "as": "BOOL")
    out["SCHEMA_OP_NAMES"] = OP_NAMES  # decision (a): the names method's op word (no member call)
    out.update({"SCHEMA_INPUT_X": INPUT_BITS["X"], "SCHEMA_INPUT_Y": INPUT_BITS["y"],
                "SCHEMA_INPUT_Y_CODES": INPUT_BITS["codes"], "SCHEMA_INPUT_WEIGHTS": INPUT_BITS["sample_weight"],
                "SCHEMA_INPUT_Y_LABELS": INPUT_BITS["labels"], "SCHEMA_INPUT_CLASSES": INPUT_BITS["classes"],
                "SCHEMA_INPUT_EXOG": INPUT_BITS["exog"], "SCHEMA_INPUT_LENGTHS": INPUT_BITS["lengths"],
                "SCHEMA_INPUT_NO_X": INPUT_BITS["no_x"], "SCHEMA_INPUT_X3": INPUT_BITS["x3"],
                "SCHEMA_INPUT_SCALARS": INPUT_BITS["scalars"], "SCHEMA_OUTPUT_RESULT": OUTPUT_FORMS["result"],
                "SCHEMA_INPUT_Y_OPTIONAL": INPUT_BITS["y_optional"], "SCHEMA_INPUT_SPARSE": INPUT_BITS["sparse"],
                "SCHEMA_INPUT_Y_RAW": INPUT_BITS["y_raw"], "SCHEMA_INPUT_X4": INPUT_BITS["x4"],
                "SCHEMA_INPUT_Y_VECTOR": INPUT_BITS["y_vector"],
                "SCHEMA_INPUT_ROWS_INDEPENDENT": INPUT_BITS["rows_independent"],
                "SCHEMA_INPUT_Y_SERIES": INPUT_BITS["y_series"],
                "SCHEMA_INPUT_CHANGES_STATE": INPUT_BITS["changes_state"],
                "SCHEMA_INPUT_CHANGES_STATE_WHEN": INPUT_BITS["changes_state_when"],
                "SCHEMA_SIZE_UNKNOWN": SIZE_UNKNOWN,
                "SCHEMA_SIZE_BASE": SIZE_BASE, "SCHEMA_SIZE_SCALAR": SIZE_SCALAR, "SCHEMA_SIZE_SQUARE": SIZE_SQUARE,
                "SCHEMA_HANDLE_DROP": -1, "SCHEMA_HANDLE_PASSTHROUGH": -2, "SCHEMA_DTYPE_TEXT": 5,
                "SCHEMA_OUTPUT_SELF": OUTPUT_FORMS["self"], "SCHEMA_OUTPUT_ROWS": OUTPUT_FORMS["rows"],
                "SCHEMA_OUTPUT_SCALAR": OUTPUT_FORMS["scalar"], "SCHEMA_ROLE_VALUES": ROLES["values"],
                "SCHEMA_ROLE_CLASS_CODES": ROLES["class_codes"], "SCHEMA_ROLE_CLUSTER_LABELS": ROLES["cluster_labels"]})
    return out


def core_words_agree():
    """Every word above is core/member_schema_types.mojo's (the table and the manifest carry them as numbers)."""
    text = SCHEMA_TYPES.read_text()
    core = {m.group(1): int(m.group(2)) for m in re.finditer(r"^comptime (SCHEMA_\w+) = (-?\d+)", text, re.M)}
    for name, value in core_words().items():
        if core.get(name) != value:
            raise SchemaError("core/member_schema_types.mojo %s = %s, the generator writes %d" % (name, core.get(name),
                                                                                                value))
    labels = (SRC / "core" / "member_labels_types.mojo").read_text()
    found = re.search(r"^comptime MEMBER_CLASSES_LABELS = (-?\d+)", labels, re.M)
    if not found or int(found.group(1)) != CLASSES_LABELS:
        raise SchemaError("core/member_labels_types.mojo MEMBER_CLASSES_LABELS is not %d" % CLASSES_LABELS)


# ---- "<path>.mojo <name>" references: finish (C18), hook (C16), fit_flag (C19)


def _ref(text, where, key):
    """(path, name) of a "<repo path>.mojo <name>" value, or None (a problem)."""
    if not isinstance(text, str) or not re.match(r"^[A-Za-z0-9_/]+\.mojo [A-Za-z_][A-Za-z0-9_]*$", text):
        problem(where, "%s %r is \"<repo path>.mojo <name>\"" % (key, text))
        return None
    path, name = text.split(" ")
    return path, name


def function_ref(text, where, key):
    """A finish / hook function: the file exists and defines `def <fn>(` (spec C16: GEN checks it with rg)."""
    ref = _ref(text, where, key)
    if ref is None:
        return None
    path = SRC / ref[0]
    # (W2-GEN: a parametric entry `def covariance_fn_v1[DEVICE: Bool](` too)
    if not path.exists() or not re.search(r"^def %s[\[(]" % re.escape(ref[1]), path.read_text(), re.M):
        problem(where, "%s %r: %s defines no `def %s(` (the READER lane writes it; merge it first)" % (
            key, text, ref[0], ref[1]))
        return None
    return ref


def flag_ref(text, where, key):
    """A fit flag comptime: (NAME, value) read from the named file."""
    ref = _ref(text, where, key)
    if ref is None:
        return None
    path = SRC / ref[0]
    found = re.search(r"^comptime %s(?:: Int)? = (\d+)" % re.escape(ref[1]), path.read_text(), re.M) \
        if path.exists() else None
    if not found:
        problem(where, "%s %r: %s has no `comptime %s = <integer>`" % (key, text, ref[0], ref[1]))
        return None
    return ref[1], int(found.group(1))


def module_of(path):
    return path[:-len(".mojo")].replace("/", ".")


# ---- texts and placeholders (C4)


def check_text(text, where, e, allowed=()):
    """A refusal text: a string whose every {placeholder} is one table 0.10 lets this text carry."""
    if not isinstance(text, str):
        problem(where, "a text is a string, not %r" % (text,))
        return
    names = {p["name"] for p in e.get("params", [])} if isinstance(e.get("params"), list) else set()
    for m in PLACEHOLDER_RE.finditer(text):
        name = m.group(1)
        if name in EVERY_TEXT or name in allowed or name in LITERAL_TEXT:
            continue
        if ":" in name:
            kind, param = name.split(":", 1)
            if kind in ("param_repr", "param_str"):
                if param not in names:
                    problem(where, "{%s}: %s is not a parameter of %s" % (name, param, e.get("name")))
                continue
        problem(where, "placeholder {%s} is unknown or not allowed in this text (spec 0.10)" % name)


def stage_placeholders(*stages):
    """The data placeholders a text checked at these stages may carry (spec 0.10)."""
    out = set()
    for s in stages:
        if s in ("fit_x", "fit_xy", "fit_data"):
            out.add("n_samples")
            out.add("repr_repeated_n")  # repr(v * n_samples) (spec C38, afam1-e2 A8): X's rows are known
        if s == "fit_data":
            out.add("n_features")
        if s == "call":
            out.add("n_samples_fit")
    return out


# ---- conds (C10)

COND_OPS = {"in": "SCHEMA_COND_IN", "not_in": "SCHEMA_COND_NOT_IN", "codes": "SCHEMA_COND_CODES",
            "not_codes": "SCHEMA_COND_NOT_CODES", "differs_from_default": "SCHEMA_COND_DIFFERS",
            "equals": "SCHEMA_COND_EQUALS", "not_equals": "SCHEMA_COND_NOT_EQUALS", "positive": "SCHEMA_COND_POSITIVE",
            "lt_param": "SCHEMA_COND_LT_PARAM", "le_param": "SCHEMA_COND_LE_PARAM", "gt_param": "SCHEMA_COND_GT_PARAM",
            "ge_param": "SCHEMA_COND_GE_PARAM", "lt": "SCHEMA_COND_LT", "le": "SCHEMA_COND_LE",
            "gt": "SCHEMA_COND_GT", "ge": "SCHEMA_COND_GE", "below_rows": "SCHEMA_COND_BELOW_ROWS"}


def _param_index(e, name, owner, where):
    names = [p["name"] for p in e["params"]]
    if name == "@self":
        if owner is None:
            problem(where, "\"@self\" outside a parameter")
            return -1
        return owner
    if name not in names:
        problem(where, "names %r, not a parameter of %s" % (name, e["name"]))
        return -1
    return names.index(name)


def compile_cond(c, e, owner, at_stage, where):
    """Append the cond tree to e["_conds"] bottom-up (children first, spec 2.2) and return the root index (-1 on a
    problem). `owner`: the index of the param it belongs to ("@self"); `at_stage`: where it is evaluated (a cond may
    not read a param of a later stage, nor X's rows before fit_x)."""
    conds = e["_conds"]
    if not isinstance(c, dict):
        problem(where, "a cond is an object, not %r" % (c,))
        return -1
    for key in ("all", "any"):
        if key in c:
            if set(c) != {key} or not isinstance(c[key], list) or not c[key]:
                problem(where, "{\"%s\": [cond, ...]} takes nothing else and one cond at least" % key)
                return -1
            kids = [compile_cond(x, e, owner, at_stage, "%s %s[%d]" % (where, key, k)) for k, x in enumerate(c[key])]
            conds.append({"op": "SCHEMA_COND_" + key.upper(), "param": -1, "other": -1, "texts": [], "numbers": [],
                          "children": kids})
            return len(conds) - 1
    if "input" in c:
        if c != {"input": "y"}:
            problem(where, "{\"input\": \"y\"} is the one input cond")
            return -1
        if STAGE_ORDER[at_stage] < STAGE_ORDER["fit"]:
            problem(where, "{\"input\": \"y\"} is evaluated at a fit stage only")
        conds.append({"op": "SCHEMA_COND_INPUT_Y", "param": -1, "other": -1, "texts": [], "numbers": [],
                      "children": []})
        return len(conds) - 1
    tests = [k for k in c if k != "param"]
    if "param" not in c or len(tests) != 1:
        problem(where, "a cond is {\"param\": P, <one test>}, {\"all\": ...}, {\"any\": ...} or {\"input\": \"y\"}; "
                       "got keys %s" % sorted(c))
        return -1
    test = tests[0]
    if test not in COND_TESTS:
        problem(where, "unknown cond test %r (rule zero; %s)" % (test, ", ".join(sorted(COND_TESTS))))
        return -1
    index = _param_index(e, c["param"], owner, where)
    if index < 0:
        return -1
    ref = e["params"][index]
    if c["param"] != "@self" and ref.get("stage") in STAGE_ORDER and STAGE_ORDER[ref["stage"]] > STAGE_ORDER[at_stage]:
        problem(where, "reads %s (stage %s) at stage %s: Python cannot have read it yet" % (c["param"], ref["stage"],
                                                                                             at_stage))
    v = c[test]
    node = {"op": None, "param": index, "other": -1, "texts": [], "numbers": [], "children": []}
    if test in ("in", "not_in"):
        if not isinstance(v, list) or not v or not all(isinstance(x, str) for x in v):
            problem(where, "%s takes a list of strings" % test)
        node["texts"] = list(v) if isinstance(v, list) else []
        node["op"] = COND_OPS[test]
    elif test in ("codes", "not_codes"):
        if not isinstance(v, list) or not v or not all(_is_num(x) for x in v):
            problem(where, "%s takes a list of numbers" % test)
        node["numbers"] = [float(x) for x in v] if isinstance(v, list) and all(_is_num(x) for x in v) else []
        node["op"] = COND_OPS[test]
    elif test == "truthy":
        if not isinstance(v, bool):
            problem(where, "truthy takes true / false")
        node["op"] = "SCHEMA_COND_TRUTHY" if v is True else "SCHEMA_COND_FALSY"
    elif test == "none":
        if not isinstance(v, bool):
            problem(where, "none takes true / false")
        node["op"] = "SCHEMA_COND_NONE" if v is True else "SCHEMA_COND_NOT_NONE"
    elif test in ("differs_from_default", "positive", "below_rows"):
        if v is not True:
            problem(where, "%s takes true" % test)
        if test == "below_rows" and STAGE_ORDER[at_stage] < STAGE_ORDER["fit_x"]:
            problem(where, "below_rows reads X's rows: evaluated at fit_x or later only (here %s)" % at_stage)
        node["op"] = COND_OPS[test]
    elif test in ("equals", "not_equals", "lt", "le", "gt", "ge"):
        if not _is_number_word(v):
            problem(where, "%s takes a number" % test)
        else:
            node["numbers"] = [number_of(v)]
        node["op"] = COND_OPS[test]
    else:  # lt_param .. ge_param
        node["other"] = _param_index(e, v, owner, where) if isinstance(v, str) else -1
        if not isinstance(v, str):
            problem(where, "%s takes a parameter name" % test)
        node["op"] = COND_OPS[test]
    conds.append(node)
    return len(conds) - 1


# ---- kind texts


def accepts(p, what):
    """Does param p take a value of kind `what` ("array" / "dict" / "numbers") through its reading?"""
    t = p.get("type")
    parts = set(str(p.get("value", "")).split("|"))
    if what == "numbers":
        # a union's array form takes a list (NUMBERS) value too: a list is a vector (CONTRACT DEVIATION, lane RESULT)
        return (t in ("numbers", "number_list", "int_list") or (t == "hook" and bool(parts & {"list", "tuple"}))
                or (t == "union" and any(isinstance(f, dict) and f.get("accept") == "array" for f in p.get("forms", []))))
    if t == what:
        return True
    if t == "union":
        return any(isinstance(f, dict) and f.get("accept") == what for f in p.get("forms", []))
    return t == "hook" and what in parts


FORM_KINDS = {"none": {4}, "bool": {2}, "int": {0}, "float": {1}, "number": {0, 1}, "text": {3}, "spelling": {3},
              "array": {6}, "dict": {7}, "estimator": {8}}


def union_kinds(p):
    """The value kinds (SCHEMA_VALUE_* order) a union's forms take (C15): those kinds are the forms', not the kind
    texts'."""
    out = set()
    if p.get("type") == "union" and isinstance(p.get("forms"), list):
        for f in p["forms"]:
            if isinstance(f, dict):
                out |= FORM_KINDS.get(f.get("accept"), set())
    return out


def kind_texts(p):
    """The eight kind texts of a param (SCHEMA_VALUE_* order): the JSON's (five to eight; mode / device params may
    omit them: C28's), with the missing ones derived."""
    if p.get("type") == "mode" and "kind_texts" not in p:
        texts = [MODE_TEXT, MODE_TEXT, MODE_TEXT, "", ""]
    elif p.get("type") == "device" and "kind_texts" not in p:
        texts = [DEVICE_TEXT, DEVICE_TEXT, DEVICE_TEXT, "", ""]
    elif p.get("type") == "param_grid" and "kind_texts" not in p:
        # C48: every value given by name is refused by the reader in its own words ("pass <p> through
        # mojolearn_estimator_grid", lane R1 D6): no kind text of the table's
        return [""] * VALUE_KIND_COUNT
    elif p.get("type") == "tensor" and "kind_texts" not in p:
        return tensor_kind_texts(p)
    elif p.get("type") in ("named_arrays", "held_arrays") and "kind_texts" not in p:
        # lane wire-gen (nn3): the dict of arrays travels as the constructor's named ARRAY BLOCK (a C caller gives
        # it to the "delivered_by" method), never as a value: the reader refuses a value given by name in its own
        # words ("pass <p> as the array block of <method>"), so no kind text of the table's
        return [""] * VALUE_KIND_COUNT
    else:
        texts = list(p["kind_texts"])
    # A reading that takes any kind (ignored, truthy, refuse_unless_default) accepts an array / dict its "value"
    # names: its own reading decides (refuse_unless_default: the refuse_text, e.g. "noise_variance_init ... is not
    # supported yet"), never a derived TypeError that says the documented kind is not taken (lane AUDIT-GEN).
    # The enum reading takes them too: the C path refuses a dict / array it cannot pack in its own words ("... is
    # not served by the C path yet", core/member_schema.mojo `_enum`), never a TypeError saying a documented kind
    # (RandomForestClassifier class_weight: "str|dict|None") is not taken.
    parts = set(str(p.get("value", "")).split("|"))
    generic = p.get("type") in ("ignored", "truthy", "refuse_unless_default", "enum")
    if len(texts) == 5:
        texts.append(numbers_text(p))
    if len(texts) == 6:
        texts.append("" if accepts(p, "array") or (generic and "array" in parts) else derived_text(p, "an array"))
    if len(texts) == 7:
        texts.append("" if accepts(p, "dict") or (generic and "dict" in parts) else derived_text(p, "a dict"))
    # pass 3 (ABI 9): the two handle kinds have no text unless the JSON gives one (9 / 10 texts): the reader refuses
    # a handle given to a reading that takes none in its own words (lane R1 D2), so nothing is emitted for them
    while len(texts) < VALUE_KIND_COUNT:
        texts.append("")
    return texts


def tensor_kind_texts(p):
    """C52's kind texts of a "tensor" param (docs/plans/SCHEMA_READER_SPEC.md C52; WIRE_WAVE1_CONTRACT.md A4), in
    SCHEMA_VALUE_* order, from its "what" (the door's `_integer` / `_ints` words: bindings/
    autograd_program_pyapi_door.mojo:479-485). One id: an INT is taken ("" ), every other kind refused "TypeError:
    {what} must be an integer" (a float that is whole too: Python's is_integer_input; None taken when "none": true).
    A list ("list": true): a NUMBERS value (MOJOLEARN_VALUE_TENSORS / INTEGERS decoded by the core) is taken, an INT
    too with "scalar_as_list": "all"; a value with no len() is refused with Python's len() TypeError naming its type
    ({type}); None taken when "none": true. The handle kinds (8, 9) keep no text (the reader's own words)."""
    what = p.get("what", p.get("name"))
    kind = "TypeError: %s must be an integer" % what
    if p.get("list"):
        nolen = "TypeError: object of type '{type}' has no len()"
        texts = ["" if p.get("scalar_as_list") == "all" else nolen, nolen, nolen, kind, nolen, "", "", kind]
    else:
        texts = ["", kind, kind, kind, kind, kind, kind, kind]
    if p.get("none") is True:
        texts[4] = ""
    while len(texts) < VALUE_KIND_COUNT:
        texts.append("")
    return texts


def derived_text(p, what):
    return "TypeError: {estimator}: %s takes %s, not %s" % (p["name"], " or ".join(str(p.get("value", "")).split("|")),
                                                           what)


def numbers_text(p):
    """The NUMBERS kind's text of a param whose JSON gives the five Python kinds only: accepted ("") by a reading of
    numbers; else the text the param gives a str value when that text names no type (a tuple fails the same Python
    check: "copy, with_mean and with_std must be bools"), else a plain TypeError naming the value types."""
    if accepts(p, "numbers"):
        return ""
    if p.get("type") in ("ignored", "truthy", "refuse_unless_default", "enum") and \
            set(str(p.get("value", "")).split("|")) & {"tuple", "list"}:
        return ""  # a reading that takes any kind: its own reading decides (as `kind_texts` for array / dict)
    t = p["kind_texts"][3] if "kind_texts" in p else ""
    # int()'s / float()'s failure on an unparsable str names no type but is no tuple's refusal (a tuple given to a
    # text_read param was refused "invalid literal for int() ...": the derived TypeError naming the param instead)
    if t and "str" not in t and t not in TEXT_READ_TEXTS.values():
        return t
    return "TypeError: {estimator}: %s takes %s, not a tuple of numbers; got {repr}" % (
        p["name"], " or ".join(str(p.get("value", "")).split("|")))


# ---- the checks of one estimator (rule zero, then every capability's own rule)


def check_range(r, where, e, allowed):
    if _keys(r, RANGE_KEYS, where):
        if not _is_number_word(r.get("value")) or not isinstance(r.get("inclusive"), bool):
            problem(where, "a range bound is {\"value\": number, \"inclusive\": bool, \"text\"}")
        check_text(r.get("text"), where + " text", e, allowed)


def check_pack_object(pack, where, method, kinds=None):
    """One pack object {kind: index} (spec 0.8). Returns (kind, index) or None. `kinds`: a function param's pack
    kinds (pass 3, C_LIBRARY_PASS3_SPEC.md 4.3: its entry layout's), which replace the estimator's."""
    if not isinstance(pack, dict) or len(pack) != 1:
        problem(where, "pack %r is one {kind: index} object" % (pack,))
        return None
    kind, index = next(iter(pack.items()))
    if kinds is not None:
        if kind not in kinds:
            problem(where, "a function param of this entry layout packs %s, not %r" % (" / ".join(kinds), kind))
            return None
        if not _is_int(index) or index < 0:
            problem(where, "pack %s takes a word index" % kind)
        return kind, index
    if kind == "option":
        if not method:
            problem(where, "pack \"option\" is a method keyword's (a constructor param packs \"fit_option\")")
        if not _is_int(index) or index < 0:
            problem(where, "pack option takes a word index")
        return kind, index
    if kind not in PACKS:
        problem(where, "unknown pack kind %r (rule zero; %s)" % (kind, ", ".join(sorted(PACKS))))
        return None
    if method and kind not in METHOD_PACKS:
        # lanes N-SPLIT R2-1, M-GP R2-1, M-XDEC G1 (one text serving the three): the reader packs these on a method
        # view too (core/member_schema.mojo `_put` SPLIT32, `_array_pack` COUNT_TAIL / MATRIX_WORDS after the view's
        # option words)
        problem(where, "a method keyword packs {\"option\": k}, {\"split32\": k} (option words k and k + 1), "
                       "{\"count_tail\": k} (option word k, the values after the method's option words), "
                       "{\"matrix_words\": k} (an array keyword: option words k .. k + 2, its header) or nothing, "
                       "not %r" % kind)
    if kind == "append_slot":
        if index is not True:
            problem(where, "pack append_slot takes true")
    elif kind == "word_and_bits":
        if not (isinstance(index, list) and len(index) == 2 and all(_is_int(x) and x >= 0 for x in index)):
            problem(where, "pack word_and_bits takes [k, j]")
    elif not _is_int(index) or index < 0:
        problem(where, "pack %s takes a word index" % kind)
    return kind, index


def param_packs(p):
    """[(kind, index)] of a param's pack(s) ("pack" may be a list of split32 packs only)."""
    pack = p.get("pack")
    if pack is None:
        return []
    if isinstance(pack, list):
        return [next(iter(x.items())) for x in pack if isinstance(x, dict) and len(x) == 1]
    if isinstance(pack, dict) and len(pack) == 1:
        return [next(iter(pack.items()))]
    return []


def check_param(e, p, j, where, ctx):
    """Every rule of one parameter. ctx: {"method": the method name or None, "params": its list, "pending": the
    estimator is c_pending (GBDT keys allowed)}."""
    allowed = PARAM_KEYS | (GBDT_PENDING_KEYS if ctx["pending"] else set())
    if not _keys(p, allowed, where):
        return
    if ctx["pending"] and set(p) & GBDT_PENDING_KEYS and "pass 2" not in str(e.get("note", "")):
        problem(where, "the GBDT keys %s are allowed only under an estimator with c_pending whose note names pass 2"
                % sorted(set(p) & GBDT_PENDING_KEYS))
    name = p.get("name")
    names = [q.get("name") for q in ctx["params"]]
    if not isinstance(name, str) or not name:
        problem(where, "no name")
        return
    if (not isinstance(p.get("doc"), str) or not p["doc"]) and not (ctx.get("admit") and "doc" not in p):
        # (lane wire-gen: an admit method's keyword (C59, NN1's ops.Session: 400 tensor ids and flags) may leave its
        # doc to the method's own; the manifest then carries "" and the docs owe it: RESULT doubt)
        problem(where, "a doc line is required")
    if p.get("same_answer", True) is not True:
        problem(where, "same_answer is true or left out")
    value = p.get("value")
    if not isinstance(value, str) or not set(value.split("|")) <= VALUE_PARTS:
        problem(where, "value %r: %s joined by |" % (value, ", ".join(sorted(VALUE_PARTS))))
    t = p.get("type")
    types = set(READS) | (GBDT_PENDING_TYPES if ctx["pending"] else set())
    if t not in types:
        problem(where, "unknown type %r (rule zero; %s)" % (t, ", ".join(sorted(types))))
        return
    stage = p.get("stage")
    if stage not in STAGE_CODES:
        problem(where, "stage %r (%s)" % (stage, " | ".join(STAGE_CODES)))
        return
    value_stage = p.get("value_stage", stage)
    if value_stage not in STAGE_CODES:
        problem(where, "value_stage %r (%s)" % (value_stage, " | ".join(STAGE_CODES)))
        value_stage = stage
    # A value_stage BEFORE the stage is legal (spec 1.99 "kind_stage s (with stage t) -> stage s, value_stage t";
    # afam1-e2 A14 UMAP init: the spelling of a str at construct, a non-str's kind at fit_data). The reader's value
    # phase re-reads the kind silently (core/member_schema.mojo `_param`: kind phase with validate False), so a
    # value whose kind is refused later is neither checked nor refused early (lane AUDIT-GEN).
    kind_place = stage_placeholders(stage)
    value_place = stage_placeholders(stage, value_stage)
    if accepts(p, "array") or "array" in str(value).split("|"):
        kind_place |= {"array_cols", "ndim"}
        value_place |= {"array_cols", "ndim"}
        # lane wiring-core (parity-main G07 W3): a NUMBERS value's count (UMAP init given a flat tuple: "got 1-D shape
        # ({numbers_len},)"); core/member_schema.mojo `schema_format_at`
        kind_place |= {"numbers_len"}
        value_place |= {"numbers_len"}
    if t in ("numbers", "number_list", "int_list"):
        kind_place |= {"element_type"}
    # kind texts (C28: one wording for mode / device)
    if "kind_texts" in p:
        texts = p["kind_texts"]
        if not isinstance(texts, list) or not 5 <= len(texts) <= VALUE_KIND_COUNT:
            problem(where, "kind_texts holds 5 to %d texts (int, float, bool, str, None, tuple, array, dict)"
                    % VALUE_KIND_COUNT)
            return
        for k, text in enumerate(texts):
            check_text(text, "%s kind_texts[%d]" % (where, k), e, kind_place)
    elif t not in ("mode", "device", "param_grid", "tensor", "named_arrays", "held_arrays"):
        # (lane wire-gen: a tensor param's texts are C52's, derived from "what"; a named_arrays param is no value)
        problem(where, "kind_texts is required (5 texts: int, float, bool, str, None)")
        return
    check_wave1_param(e, p, t, where, ctx)
    if t == "mode":
        want = [MODE_TEXT, MODE_TEXT, MODE_TEXT, "", ""]
        if kind_texts(p)[:5] != want or p.get("enum_text", MODE_TEXT) != MODE_TEXT:
            problem(where, "a mode param's kind texts are C28's: int / float / bool %r, str and None \"\", enum_text "
                           "the same" % MODE_TEXT)
    if t == "device":
        want = [DEVICE_TEXT, DEVICE_TEXT, DEVICE_TEXT, "", ""]
        own = any(kind_texts(p)[:5] == [k, k, k, "", ""] and p.get("enum_text") == en for k, en in DEVICE_OWN_TEXTS)
        if not own and (kind_texts(p)[:5] != want or p.get("enum_text", DEVICE_TEXT) != DEVICE_TEXT):
            problem(where, "a device param's kind texts are C28's: int / float / bool %r, str and None \"\", "
                           "enum_text the same" % DEVICE_TEXT)
    # default (C7)
    default = p.get("default")
    if "default_number" in p:
        if p["default_number"] not in ("inf", "-inf", "nan") or default is not None:
            problem(where, "default_number is \"inf\" / \"-inf\" / \"nan\" with \"default\": null")
    if "required" in p and (p["required"] is not True or default is not None):
        problem(where, "required is true with \"default\": null")
    if "command_default" in p and (p.get("required") is not True or isinstance(p["command_default"], bool)
                                   or not isinstance(p["command_default"], (int, float, str))):
        # lane core-audit3 (core12's key, manifest only): the value a COMMAND gives a REQUIRED param, a number or text
        problem(where, "command_default is a number or text, on a required param")
    if "default_python" in p and not isinstance(p["default_python"], str):
        problem(where, "default_python is the Python expression's text")
    try:
        dkind = KIND_WORDS.index(value_words(default)[0])
    except SchemaError as err:
        problem(where, str(err))
        dkind = None
    if dkind is not None and not p.get("required") and "default_number" not in p and t != "param_grid" \
            and kind_texts(p)[dkind] and dkind not in union_kinds(p):
        # (a union's form that takes the default's kind decides it before the kind texts: C15)
        problem(where, "the default's own kind is refused")
    if isinstance(default, list) and t not in ("numbers", "number_list", "int_list", "hook", "union", "ignored"):
        # (lane wire-gen: an ignored param's list default is its final as given, an admit method's devices=[0]; it
        # packs nothing)
        problem(where, "a list default is a numbers / number_list / int_list / ignored param's")
    # packs (spec 0.8)
    pack = p.get("pack")
    packs = []
    if isinstance(pack, list):
        if len(pack) != 2 or not all(isinstance(x, dict) and set(x) == {"split32"} for x in pack):
            problem(where, "\"pack\" is a list only of two split32 packs (the CNN seed, spec 0.8)")
        packs = [check_pack_object(x, where + " pack", ctx["method"], ctx.get("pack_kinds")) for x in pack]
    elif pack is not None:
        packs = [check_pack_object(pack, where + " pack", ctx["method"], ctx.get("pack_kinds"))]
    kinds = [x[0] for x in packs if x]
    if "slot" in kinds and "slots" not in e:
        problem(where, "a slot pack needs the estimator's slots")
    if "call_option" in kinds and stage != "call":
        problem(where, "call_option packs a stage-\"call\" param (C22)")
    if "fit_option" in kinds and ctx["method"]:
        problem(where, "fit_option is a constructor param's (a fit keyword packs option)")
    if "matrix_words" in kinds or "aux" in kinds:
        if not accepts(p, "array"):
            problem(where, "matrix_words / aux pack an array value (type array or a union with an array form)")
    # (W2-GEN: a DICT lent by address with its text keys, p3-f2b S-DICT `aux_keys`: optimize's options)
    if "address" in kinds and not (accepts(p, "array") or accepts(p, "dict")
                                   or t in ("numbers", "number_list", "int_list")):
        # a FUNCTION param lent by address (pass 3, gen_function_schema.py: SCHEMA_PACK_AUX, read by the reader's
        # array and list paths, core/member_schema.mojo; lane RECONCILE)
        problem(where, "address packs an array or a list value (type array, a union with an array form, numbers, "
                       "number_list or int_list)")
    if "count_tail" in kinds and t not in ("number_list", "int_list", "numbers", "union") \
            and not (t in ("estimator", "estimator_list") and p.get("roles") == ["spec"]):
        # (lane M-GP R2-3: a specification's words, a GP kernel given to a kernel parameter, after its count; lane
        # w708b: a list of them, CompoundKernel's kernels: the list's count, then each one's word count and words)
        problem(where, "count_tail packs a list (number_list / int_list), or a specification's words (an estimator "
                       "of roles [\"spec\"])")
    if "words" in kinds and not (t in ("numbers", "union", "hook")
                                 or (t in ("number_list", "int_list") and _is_int(p.get("length")) and p["length"] >= 1)):
        problem(where, "a words pack is a numbers param's (or a fixed-length list's)")
    for key in ("note",):
        if key in p and not isinstance(p[key], str):
            problem(where, "note is text")
    for key in ("low_bits", "none_flag_word", "none_flag_bit", "fresh_word", "cols_word", "datetime_word",
                "rank_word", "dtype_word"):
        if key in p and (not _is_int(p[key]) or p[key] < 0):
            problem(where, "%s takes a nonnegative integer" % key)
    if "cols_word" in p and "count_tail" not in kinds:
        # audit-p3-n-mixbayes R2-A: an array's columns beside its count (SchemaParam.cols_word)
        problem(where, "cols_word goes with a count_tail pack (an array's columns beside its count)")
    for key in ("rank_word", "dtype_word"):
        # lane w560-array-params: an array's rank (its extents after its elements) / element type beside its count
        if key in p and "count_tail" not in kinds:
            problem(where, "%s goes with a count_tail pack (an array's %s beside its count)"
                    % (key, "rank" if key == "rank_word" else "element type"))
    if "rank_text" in p and ("rank_word" in p or not ({"count_tail", "words"} & set(kinds)
                                                      or (t == "int_list" and "option" in kinds))):
        # lane w560-array-params: the words of the default rank rule, on a list row that does not read the rank
        problem(where, "rank_text refuses an array of rank 3 or more on a count_tail / words / int list row without "
                "rank_word (core/member_schema.mojo `_rank_refused`)")
    if "datetime_word" in p and (t != "number_list" or "count_tail" not in kinds):
        # audit-p3-n-prophet X3: a DATETIMES value (MOJOLEARN_VALUE_DATETIMES) sets this NEW word to 1
        problem(where, "datetime_word goes with a number_list packed count_tail (the NEW word a DATETIMES value sets)")
    if "also_stage" in p and (p["also_stage"] not in STAGE_CODES or p["also_stage"] == stage):
        # audit-p3-n-geo S-A: the param's checks also run at this second stage (SchemaParam.also_stage)
        problem(where, "also_stage %r is another stage (%s)" % (p.get("also_stage"), " | ".join(STAGE_CODES)))
    for key in ("positions", "kwarg"):
        if key in p and p[key] is not True:
            problem(where, "%s takes true" % key)
    if "positions_text" in p and (not isinstance(p["positions_text"], str) or not p["positions_text"]
                                  or p.get("positions") is not True):
        # (w408a) a positions param whose text form counts from 0 by its own format: a 1-based caller's text refused
        problem(where, "positions_text is the refusal's words (a text), on a positions param")
    if "flat_matrix" in p and (p["flat_matrix"] is not True or "count_tail" not in kinds or "cols_word" in p
                               or "rank_word" in p):
        # audit w560a: the default 1-D rule's one exception (core/member_schema.mojo `_matrix_refused`)
        problem(where, "flat_matrix takes true, on a count_tail row without cols_word or rank_word whose member reads "
                "an n x m array from the flat tail")
    if "positions_keys" in p and (p["positions_keys"] is not True or p.get("positions")):
        # (w408a) only the keys of a numeric-keyed DICT value are positions (its list form holds none): never both
        problem(where, "positions_keys takes true, on a param not marked positions (its dict keys alone are positions)")
    if "kwarg" in p and ctx["method"]:
        problem(where, "kwarg is a constructor param's (a keyword the Python def takes through **kwargs)")
    if "dst_of" in p and (not isinstance(p["dst_of"], str) or "pack" in p):
        # audit-p3-f3a S-DST-OF: Python's out= of a function (the C caller gives it as the output's dst, never as a
        # value): its output is checked by tools/ops/gen_function_schema.py
        problem(where, "dst_of names a function output (the param packs nothing: the adapters pass it as that dst)")
    if "spellings_of" in p:
        # audit-p3-f8 R2-F8g: checked against the function schemas by `check_estimator_refs`
        so = p["spellings_of"]
        if t != "enum" or not isinstance(so, dict) or not set(so) <= {"functions", "also", "except"} \
                or not isinstance(so.get("functions"), str) \
                or not all(isinstance(so.get(k, []), list) and all(isinstance(x, str) for x in so.get(k, []))
                           for k in ("also", "except")):
            problem(where, "spellings_of is {\"functions\": <module>, \"also\": [names], \"except\": [names]}, on an "
                           "enum")
    if "low_bits" in p and not 1 <= p.get("low_bits", 1) <= 64:
        problem(where, "low_bits is 1 .. 64")
    if ("none_flag_value" in p or "none_flag_bit" in p) and "none_flag_word" not in p:
        problem(where, "none_flag_value / none_flag_bit go with none_flag_word")
    if "none_flag_value" in p and not _is_number_word(p["none_flag_value"]):
        problem(where, "none_flag_value is a number")
    # the reading's own keys
    if t == "numbers":
        if not _is_int(p.get("length")) or p["length"] < 1 or not p.get("length_text"):
            problem(where, "a numbers param needs \"length\" and \"length_text\"")
        if not set(str(value).split("|")) & {"tuple", "list"}:
            problem(where, "a numbers param's value type includes tuple or list")
    if t in ("number_list", "int_list"):
        # (V2 validation, audit-p3-n-prophet R1-6: a TEXT packed as a count_tail list of its bytes: add_seasonality's
        # name, value "str")
        if not set(str(value).split("|")) & {"list", "tuple"} \
                and not ("str" in str(value).split("|") and "count_tail" in kinds):
            problem(where, "a %s param's value type includes list (or tuple, a fixed length), or str with a "
                           "count_tail pack (a text's bytes)" % t)
        if "length" in p and (not _is_int(p["length"]) or p["length"] < -1):
            problem(where, "length is -1 (any) or a count")
    if "length" in p and t not in ("numbers", "number_list", "int_list"):
        problem(where, "length is a numbers / number_list / int_list param's")
    if t == "union" and not p.get("forms"):
        problem(where, "a union param has \"forms\" (C15)")
    if "forms" in p and t != "union":
        problem(where, "forms belong to type union")
    if t == "hook":
        if "hook" not in p:
            problem(where, "a hook param names its \"hook\": \"<path>.mojo <fn>\" (C16)")
    elif "hook" in p:
        problem(where, "\"hook\" belongs to type hook")
    check_reading_keys(e, p, j, where, value_place, ctx)
    if t == "dict" and "dict_keys" in p and p["dict_keys"] not in ("labels", "text"):
        problem(where, "dict_keys is labels / text")
    if "dict_keys" in p and not accepts(p, "dict"):
        problem(where, "dict_keys belongs to a param taking a dict")
    if t == "array" and p.get("named_value") is True:
        # lane parity-wiring (round 2; parity-large-a W-d): THE NAMED-VALUE ARRAY: no pack; the value stays the state's
        # named value (INTEGERS, ARRAY / NUMBERS, or TEXTS), read by the core at its stage as partial_fit's classes= is
        # (core/member_partial_classes.mojo `member_labels_given_order`: MultiLabelBinarizer classes)
        if kinds:
            problem(where, "a named_value array param packs nothing (the core reads the named value)")
    elif t == "array" and not (kinds and set(kinds) <= {"matrix_words", "aux", "address"}):
        # ("address": a function param's array lent by address, SCHEMA_PACK_AUX: lane RECONCILE)
        problem(where, "an array param packs matrix_words or aux (C5), a function's array param address")
    for key in ("truncate", "nan_refused", "float32", "integral_only", "text_of_any", "int_code", "truthy_otherwise",
                "python_pending"):
        if key in p and p[key] is not True and not (key in ("truncate", "nan_refused", "float32") and p[key] is False):
            problem(where, "%s takes true" % key)
    if "none" in p and t != "tensor" and not _is_number_word(p["none"]):
        problem(where, "none is the number None packs (\"nan\" / \"inf\" / \"-inf\" for those)")
    for key in ("min", "max"):
        if key in p:
            check_range(p[key], "%s %s" % (where, key), e, value_place)
    if "spellings" in p:
        if not isinstance(p["spellings"], dict) or not all(_is_num(v) for v in p["spellings"].values()):
            problem(where, "spellings is {text: code}")
    # lane wire6 (fast-kernels2 W1): a fast-only spelling may also OPEN a spelling the identical library refuses
    # (haversine: "refused" keeps the identical library's words, a fast library's fast_spellings loop runs first)
    if "fast_spellings" in p and (t != "enum" or not isinstance(p["fast_spellings"], dict)
                                  or not set(p["fast_spellings"]) <= (set(p.get("spellings", {}))
                                                                      | set(p.get("refused", {})))):
        problem(where, "fast_spellings re-code spellings of an enum, or open a refused spelling in a fast "
                       "library (their meaning in a fast run)")
    for key in ("refused", "c_refused"):
        if key in p:
            if not isinstance(p[key], dict):
                problem(where, "%s is {spelling: text}" % key)
            else:
                for s, text in p[key].items():
                    check_text(text, "%s %s[%r]" % (where, key, s), e, value_place)
    if "refuse_if" in p and p["refuse_if"] not in ("truthy", "not_none", "falsy", "differs_from_default"):
        problem(where, "refuse_if %r (truthy | not_none | falsy | differs_from_default)" % p["refuse_if"])
    if "requires" in p:
        r = p["requires"]
        if _keys(r, {"param", "text"}, where + " requires"):
            if r.get("param") not in names:
                problem(where, "requires an unknown parameter")
            check_text(r.get("text"), where + " requires text", e, value_place)
    if "range_after" in p:
        after = p["range_after"]
        if after not in names or names.index(after) <= j:
            problem(where, "range_after names a LATER param")
        else:
            other = ctx["params"][names.index(after)]
            if other.get("value_stage", other.get("stage")) != value_stage:
                problem(where, "range_after names a param of the same value_stage")
    if "count_text" in p and (t != "max_features" or value_stage != "fit_data" or "{n_features}" not in p["count_text"]):
        problem(where, "count_text is a fit_data max_features text with {n_features}")
    if "count_text" in p:
        check_text(p["count_text"], where + " count_text", e, value_place | {"n_features"})
    if "truncate_at" in p:
        ta = p["truncate_at"]
        if _keys(ta, {"stage", "after"}, where + " truncate_at"):
            if ta.get("stage") not in STAGE_CODES or ta.get("after") not in names:
                problem(where, "truncate_at is {\"stage\": <stage>, \"after\": <param>}")
    # C2 numeric strings
    texts5 = kind_texts(p) if ("kind_texts" in p or t in ("mode", "device")) else [""] * 8
    str_text = texts5[3]
    wanted = next((k for k, text in TEXT_READ_TEXTS.items() if text == str_text), None)
    if wanted and p.get("text_read") != wanted and "str_as_sequence" not in p and t != "hook":
        # (a str_as_sequence param iterates a str: its characters are parsed by its element, C3)
        # (genfix 2026-12-07: a "hook" param is handed its TEXT value as given and parses it itself, refusing with
        # this same str kind text: the reader leaves a hook's str kind text to the hook, randstreams/stream_schema.mojo
        # rs_seed_hook, whose decimal reaches 2**64 where the reader's int() text_read stops at 2**63: Generator(seed))
        problem(where, "its str kind text is Python's %s() failure: \"text_read\": \"%s\" is required (C2)" % (
            wanted, wanted))
    if "text_read" in p:
        if p["text_read"] not in TEXT_READ_TEXTS:
            problem(where, "text_read %r (int | float)" % (p["text_read"],))
        elif not wanted and "text_parsed_text" not in p and name not in TEXT_READ_DOOR_PARAMS \
                and p.get("text_read_door") is not True:
            problem(where, "text_read on a param whose str kind text is not int()'s / float()'s needs "
                           "text_parsed_text (C2)")
    if "fold" in p and p["fold"] not in ("lower", "strip_lower"):
        problem(where, "fold %r (lower | strip_lower)" % (p["fold"],))
    if "falsy_as" in p and p["falsy_as"] not in ("default", "none"):
        problem(where, "falsy_as %r (default | none)" % (p["falsy_as"],))
    if "none_from" in p and (p["none_from"] not in names or p["none_from"] == name):
        problem(where, "none_from names another param")
    if "min_code" in p and _keys(p["min_code"], {"value", "text"}, where + " min_code"):
        if not _is_num(p["min_code"].get("value")):
            problem(where, "min_code.value is a number")
        check_text(p["min_code"].get("text"), where + " min_code text", e, value_place)
    if "excluded" in p and _keys(p["excluded"], {"values", "text"}, where + " excluded"):
        if not isinstance(p["excluded"].get("values"), list) or not all(_is_number_word(v)
                                                                        for v in p["excluded"]["values"]):
            problem(where, "excluded.values is a list of numbers")
        check_text(p["excluded"].get("text"), where + " excluded text", e, value_place)
    if "clamp_min" in p and not _is_num(p["clamp_min"]):
        problem(where, "clamp_min is a number")
    for key in ("text_parsed_text", "whole_text", "finite_text", "nan_text", "subnormal32_text", "float32_finite",
                "length_text", "finite_float32_text", "increasing_float32_text", "enum_text", "refuse_text",
                "nonnegative_text", "sum_one_text", "empty_text", "c_refuse_unless_default"):
        if key in p:
            check_text(p[key], "%s %s" % (where, key), e,
                       kind_place if key in ("text_parsed_text",) else value_place)
    if "element_text" in p:
        check_text(p["element_text"], where + " element_text", e, value_place | {"element_type"})
    if "element_type_text" in p:
        # lane wiring-rows (parity-main G02 W2): read by core/member_schema.mojo `_tree_elements` for a list param only
        if p.get("type") not in ("int_list", "number_list", "numbers"):
            problem(where, "element_type_text goes with an int_list / number_list / numbers param")
        check_text(p["element_type_text"], where + " element_type_text", e, value_place)
    if "unread_text" in p:
        if "read_when" not in p:
            problem(where, "unread_text goes with read_when")
        check_text(p["unread_text"], where + " unread_text", e, kind_place)
    if "rows_text" in p:
        if STAGE_ORDER[value_stage] < STAGE_ORDER["fit_x"]:
            problem(where, "rows_text is checked at fit_x or later (value_stage)")
        check_text(p["rows_text"], where + " rows_text", e, value_place | {"n_samples"})
    if "fitted_rows_text" in p:
        check_text(p["fitted_rows_text"], where + " fitted_rows_text", e, value_place | {"n_samples_fit"})
    if "width_text" in p:
        check_text(p["width_text"], where + " width_text", e, value_place | {"array_cols", "n_features"})
    if "ndim_text" in p:
        # audit-p3-m-xnb SN2: an ARRAY given as a vector (cols 0) where Python admits 2-D only, refused first
        if not accepts(p, "array"):
            problem(where, "ndim_text refuses a vector ARRAY value: an array param's")
        check_text(p["ndim_text"], where + " ndim_text", e, value_place)
    if "rank_text" in p:
        # lane w560-array-params: the default rank rule's words ({ndim} the given array's rank)
        check_text(p["rank_text"], where + " rank_text", e, value_place | {"ndim"})
    if "call_methods" in p:
        # audit-p3-m-nbr 5 (W1C-CORE's SchemaParam.call_ops): a call-stage constructor param read only by these methods
        names_m = [m.get("name") for m in e.get("methods", []) if isinstance(m, dict)]
        cm = p["call_methods"]
        if ctx["method"] or stage != "call" or not isinstance(cm, list) or not cm \
                or not all(x in names_m for x in cm) or len(set(cm)) != len(cm):
            problem(where, "call_methods lists, once each, the estimator's methods that read this stage-\"call\" "
                           "constructor param")
    if "fit_only" in p:
        # audit-p3-m-xdec S1: a constructor param Python's fit checks and its partial_fit never does
        if p["fit_only"] is not True or ctx["method"]:
            problem(where, "fit_only takes true, on a constructor param (fit checks it, partial_fit does not)")
    if "length_rule" in p and p["length_rule"] != "classes":
        problem(where, "length_rule is \"classes\"")
    if "scalar_as_list" in p and p["scalar_as_list"] not in ("all", "float", "int"):
        # ("int": audit-p3-n-rand R2-5 / R1-8, only an int is a one-element list)
        problem(where, "scalar_as_list is all / float / int")
    if "scalar_from_size1" in p and (p["scalar_from_size1"] is not True or p.get("type") != "number"):
        # lane old-python-core r2 F9: true, on a "number" param (its size-1 array is read as the float)
        problem(where, "scalar_from_size1 takes true, on a \"number\" param")
    if "element_min" in p and _keys(p["element_min"], RANGE_KEYS, where + " element_min"):
        check_range(p["element_min"], where + " element_min", e, value_place | {"element_type"})
    if "str_as_sequence" in p:
        s = p["str_as_sequence"]
        if _keys(s, SEQ_KEYS, where + " str_as_sequence"):
            if s.get("element") not in ("int", "float") or s.get("then") not in ("value", "kind_text"):
                problem(where, "str_as_sequence: element int / float, then value / kind_text")
            if "length" in s and not _is_int(s["length"]):
                problem(where, "str_as_sequence.length is a count")
            for key in ("length_text", "element_text"):
                if key in s:
                    check_text(s[key], "%s str_as_sequence.%s" % (where, key), e,
                               kind_place | ({"char_repr"} if key == "element_text" else set()))
    if "element_range" in p:
        r = p["element_range"]
        if _keys(r, ELEMENT_RANGE_KEYS, where + " element_range"):
            for key in ("min", "max"):
                if key in r and not _is_number_word(r[key]):
                    problem(where, "element_range.%s is a number" % key)
            for key in ("text", "text_no_repr"):
                if key in r:
                    check_text(r[key], "%s element_range.%s" % (where, key), e, value_place)
    if "requires_range" in p:
        r = p["requires_range"]
        if _keys(r, REQUIRES_RANGE_KEYS, where + " requires_range"):
            if r.get("param") not in names:
                problem(where, "requires_range names a parameter")
            for key in ("open_min", "open_max"):
                if not _is_number_word(r.get(key)):
                    problem(where, "requires_range.%s is a number (an OPEN bound, spec C44)" % key)
            if "increasing" in r and not isinstance(r["increasing"], bool):
                problem(where, "requires_range.increasing is true / false")
            check_text(r.get("text"), where + " requires_range.text", e, value_place)
    # conds (C10, C39, C44): a method keyword has none (its conds would name the constructor's params and its
    # "@self" another list; the reader evaluates conds over the estimator's params only)
    if ctx["method"]:
        # (audit-p3-n-rand R2-4: a method keyword may take a hook: load_state_dict's state, a copula's random_state)
        for key in ("read_when", "range_when", "relaxed_by", "when", "refuse_when", "pack_also", "requires_range",
                    "prefit_when", "also_stage"):
            if key in p:
                problem(where, "%s is a constructor param's (a method keyword takes no cond or pack_also)" % key)
    for k, entry in enumerate(p.get("pack_also", []) if isinstance(p.get("pack_also"), list) else []):
        w = "%s pack_also[%d]" % (where, k)
        if _keys(entry, PACK_ALSO_KEYS, w):
            if not _is_int(entry.get("word")) or entry["word"] < 0:
                problem(w, "word is a NEW word index (spec C39)")
            if "int" in entry and entry["int"] is not True:
                problem(w, "int takes true")
            if "when" in entry and not ctx["method"]:
                compile_cond(entry["when"], e, j, value_stage, w + " when")
    if "pack_also" in p and not isinstance(p["pack_also"], list):
        problem(where, "pack_also is a list of {\"word\": i, \"when\": cond, \"int\": true} (spec C39)")
    if "read_when" in p and not ctx["method"]:
        compile_cond(p["read_when"], e, j, stage, where + " read_when")
    if "range_when" in p and not ctx["method"]:
        compile_cond(p["range_when"], e, j, value_stage, where + " range_when")
    if "relaxed_by" in p and _keys(p["relaxed_by"], RELAXED_KEYS, where + " relaxed_by") and not ctx["method"]:
        compile_cond(p["relaxed_by"].get("if"), e, j, value_stage, where + " relaxed_by.if")
        if not _is_num(p["relaxed_by"].get("floor", 0)):
            problem(where, "relaxed_by.floor is a number")
    for k, entry in enumerate(p.get("when", [])):
        w = "%s when[%d]" % (where, k)
        if _keys(entry, GATE_KEYS, w) and not ctx["method"]:
            compile_cond(entry.get("if"), e, j, value_stage, w + " if")
            if "kind_texts" in entry:
                if not isinstance(entry["kind_texts"], list) or not 5 <= len(entry["kind_texts"]) <= 8:
                    problem(w, "kind_texts holds 5 to 8 texts")
                else:
                    for kk, text in enumerate(entry["kind_texts"]):
                        check_text(text, "%s kind_texts[%d]" % (w, kk), e, value_place)
            for key in ("min", "max"):
                if key in entry:
                    check_range(entry[key], "%s %s" % (w, key), e, value_place)
            for key in ("none_text", "text"):
                if key in entry:
                    check_text(entry[key], "%s %s" % (w, key), e, value_place)
            if "words" in entry and (not isinstance(entry["words"], dict)
                                     or not all(re.match(r"^\d+$", str(k2)) and _is_number_word(v2)
                                                for k2, v2 in entry["words"].items())):
                problem(w, "words is {\"<word>\": number}")
    if "when" in p and not isinstance(p["when"], list):
        problem(where, "when is a list of {\"if\": cond, <checks>} entries (spec 0.4)")
    for k, entry in enumerate(p.get("refuse_when", [])):
        w = "%s refuse_when[%d]" % (where, k)
        if _keys(entry, REFUSE_WHEN_KEYS, w) and not ctx["method"]:
            compile_cond(entry.get("if"), e, j, stage, w + " if")
            check_text(entry.get("text"), w + " text", e, kind_place)
            if "before_kind" in entry and not isinstance(entry["before_kind"], bool):
                problem(w, "before_kind is true / false (spec C40)")
    if "refuse_when" in p and not isinstance(p["refuse_when"], list):
        problem(where, "refuse_when is a list of {\"if\": cond, \"text\"}")
    # forms (C15)
    for k, f in enumerate(p.get("forms", []) if isinstance(p.get("forms"), list) else []):
        w = "%s forms[%d]" % (where, k)
        if not _keys(f, FORM_KEYS, w):
            continue
        if f.get("accept") not in ACCEPTS:
            problem(w, "accept %r (%s)" % (f.get("accept"), " | ".join(ACCEPTS)))
        if (f.get("accept") == "spelling") != ("spellings" in f):
            problem(w, "spellings go with accept spelling (and it needs them)")
        if "spellings" in f and (not isinstance(f["spellings"], dict)
                                 or not all(_is_num(v) for v in f["spellings"].values())):
            problem(w, "spellings is {text: code}")
        for key in ("min", "max"):
            if key in f:
                check_range(f[key], "%s %s" % (w, key), e, value_place)
        for key in ("enum_text", "finite_text", "text"):
            if key in f:
                check_text(f[key], "%s %s" % (w, key), e, value_place)
        if "vector_text" in f:
            # lane parity-wiring (parity-large-c W1): an "array" form's words for a value that is not a vector
            if f.get("accept") != "array":
                problem(w, "vector_text is an \"accept\": \"array\" form's")
            check_text(f["vector_text"], "%s vector_text" % w, e, set(value_place) | {"ndim"})
        for word, what in (f.get("words") or {}).items():
            if not re.match(r"^\d+$", str(word)) or not (what in FORM_WORDS or _is_number_word(what)):
                problem(w, "words is {\"<word>\": value / code / count / fraction / bits / handle / cols / shape / number}")
            if what == "cols" and f.get("accept") != "array":
                problem(w, "a \"cols\" word is an array form's (its columns, 0 for a vector)")
            if what == "shape" and f.get("accept") != "array":
                problem(w, "a \"shape\" word is an array form's (its rank, its extents in the eight words after it)")
            if what == "code" and f.get("accept") != "spelling":
                problem(w, "a \"code\" word is a spelling form's")
            if what == "bits" and f.get("accept") != "int":
                problem(w, "a \"bits\" word is an int form's (the exact integer's int64 bits)")
            if what == "handle" and f.get("accept") != "estimator":
                problem(w, "a \"handle\" word is an estimator form's (the state handle's int64 bits)")
            if f.get("accept") == "estimator" and what != "handle" and not _is_number_word(what):
                problem(w, "an estimator form writes its handle (\"handle\") and constants only")
        if "fit_flag" in f:
            flag_ref(f["fit_flag"], w, "fit_flag")
        if "integral_only" in f and f["integral_only"] is not True:
            problem(w, "integral_only takes true")
    if "hook" in p:
        function_ref(p["hook"], where, "hook")  # a method keyword's hook too (lane AUDIT-P3-N-RAND R2-4)


def check_wave1_param(e, p, t, where, ctx):
    """Lane wire-gen (docs/plans/WIRE_WAVE1_CONTRACT.md G1 / A4): the wave-1 param keys. C52 "tensor" ("list",
    "what", "none": true / false, "scalar_as_list": "all" with "list"; no pack: the value stays in the finals); nn3
    "named_arrays" (a constructor param, value "dict", delivered to a method of the estimator that declares "arrays";
    the estimator's "construct_with" names that method); C58 "path" on a param taking a str; "keyword_only" on a
    method keyword; "bytes" (a BYTES value, A3.3) on a param taking a list; "json_text" on an ignored param taking
    a dict / list / bool (the adapter json-encodes it into the text the core reads)."""
    if t == "tensor":
        if "list" in p and not isinstance(p["list"], bool):
            problem(where, "list is true / false (C52: several tensor ids)")
        if "what" in p and not (isinstance(p["what"], str) and re.match(r"^[A-Za-z_][\w ]*$", p["what"])):
            problem(where, "what is the word the refusal prints (C52)")
        if "none" in p and not isinstance(p["none"], bool):
            problem(where, "a tensor param's none is true / false (None allowed, C52)")
        if p.get("scalar_as_list") not in (None, "all") or ("scalar_as_list" in p and not p.get("list")):
            problem(where, "a tensor param's scalar_as_list is \"all\", with \"list\": true (C52)")
        if "pack" in p:
            problem(where, "a tensor param packs nothing (C59: its value stays in the finals)")
        if "kind_texts" in p:
            problem(where, "a tensor param's kind texts are C52's, derived from \"what\": give no kind_texts")
    elif "what" in p or "list" in p:
        problem(where, "what / list belong to type tensor (C52)")
    if t == "named_arrays":
        names_m = [m.get("name") for m in e.get("methods", []) if isinstance(m, dict)]
        target = next((m for m in e.get("methods", []) if isinstance(m, dict)
                       and m.get("name") == p.get("delivered_by")), None)
        if ctx["method"] or target is None or "arrays" not in target or "pack" in p \
                or p.get("value") != "dict":
            problem(where, "a named_arrays param is a constructor param (value \"dict\", no pack) whose "
                           "\"delivered_by\" names a method of %s declaring \"arrays\" (%s)" % (e.get("name"), names_m))
        elif e.get("construct_with") != p["delivered_by"]:
            problem(where, "the estimator's construct_with names the delivered_by method %r" % p["delivered_by"])
    if t == "held_arrays":
        # lane integ2 (nn2b2 W1): the arrays the adapter keeps, bound by the hidden "delivered_by" method after NEW
        target = next((m for m in e.get("methods", []) if isinstance(m, dict)
                       and m.get("name") == p.get("delivered_by")), None)
        if ctx["method"] or target is None or "arrays" not in target or "pack" in p:
            problem(where, "a held_arrays param is a constructor param (no pack) whose \"delivered_by\" names a method "
                           "of %s declaring \"arrays\"" % e.get("name"))
    if "path" in p and (p["path"] not in PATH_CODES or "str" not in str(p.get("value", "")).split("|")):
        problem(where, "path is read / write / dir, on a param taking a str (C58)")
    if "keyword_only" in p and (p["keyword_only"] is not True or not ctx["method"]):
        problem(where, "keyword_only takes true, on a method keyword (a constructor's mark is its signature's \"*\")")
    # (lane integ2, lm2b GEN 4: also one byte string, value "bytes": from_checkpoint_bytes' encoded)
    if "bytes" in p and (p["bytes"] is not True
                         or not set(str(p.get("value", "")).split("|")) & {"list", "tuple", "bytes"}):
        problem(where, "bytes takes true, on a param taking a list of byte strings (MOJOLEARN_VALUE_BYTES, A3.3)")
    # (parity-par W-PAR2, lane parity: also on a "hook" param whose value names str: the Worker's address and
    # expected_commits, whose hooks read the JSON text)
    if "json_text" in p and (p["json_text"] is not True or not (
            t == "ignored" or (t == "hook" and "str" in str(p.get("value", "")).split("|")))):
        problem(where, "json_text takes true, on an ignored param or a hook param taking str (the adapter json-encodes "
                       "the value once)")
    # lane w8-core: ONE str, never a list / tuple of str (SchemaParam.one_text: a TEXTS value refused in the param's
    # tuple kind words, as Python's isinstance(value, str) refuses ('fp32_v1',))
    if "one_text" in p and (p["one_text"] is not True or "str" not in str(p.get("value", "")).split("|")
                            or set(str(p.get("value", "")).split("|")) & {"list", "tuple"}):
        problem(where, "one_text takes true, on a param whose value takes str and no list or tuple")
    # lane adapters-thin (row 6): a TREE of any value made its structure text by the core (digest's `structure`)
    if "tree_structure" in p and (p["tree_structure"] is not True or t != "ignored"):
        problem(where, "tree_structure takes true, on an ignored param (a TREE value made its structure text by the core)")
    # lane wire-gen2 (lack-a2 W10): a fit keyword sent in the array block (A3.1b); tuple_items with it only
    if "array_block" in p and (p["array_block"] is not True or p.get("stage") != "fit" or not ctx["method"]):
        problem(where, "array_block takes true, on a fit-stage method keyword (its value travels in the array block)")
    if "tuple_items" in p and isinstance(p["tuple_items"], list):
        # lane integ2 (nn1b W4; one key, two forms): a list of tuples, sent as ONE TREE (load_weights' names: (handle,
        # name[, 'transpose'])); the item types, the last may end "?" (optional)
        items = p["tuple_items"]
        if (p.get("array_block") or not items or not all(isinstance(x, str) and x.rstrip("?") in ("int", "str", "float")
                                                         for x in items)
                or any(x.endswith("?") for x in items[:-1])):
            problem(where, "tuple_items [item types] lists int / str / float, only the last may end \"?\" (a list "
                           "of tuples, sent as one TREE)")
    elif "tuple_items" in p and (not p.get("array_block") or not _is_int(p["tuple_items"]) or p["tuple_items"] < 1):
        problem(where, "tuple_items is the item count of an array_block keyword's tuple value (an int >= 1)")
    # lane integ2 (nn2b2 W2; manifest only): a keyword Python takes through **kwargs; a dict value flattened into
    # dotted keys (state dicts); a list of dicts lifted into states of this class (ParamGroup)
    if "python_hidden" in p and (p["python_hidden"] is not True or not ctx["method"] or p.get("required")
                                 or p.get("default") is None):
        # genfix (round 3): the adapter always sends the default, so it has one and is never required
        problem(where, "python_hidden takes true, on a method keyword with a default the adapter sends (Python shows "
                       "no such argument)")
    if "c_only" in p and (p["c_only"] is not True or "c_added" in p or p.get("required")):
        problem(where, "c_only takes true, on a keyword with a default and no c_added (no Python argument behind it)")
    if "c_added" in p and (not ctx["method"] or not isinstance(p["c_added"], str)
                           or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", p["c_added"])):
        problem(where, "c_added names the Python argument an adapter derives this C-only method keyword from")
    if "refused_keyword" in p and (p["refused_keyword"] is not True or p.get("type") != "refuse_unless_default"
                                   or ctx["method"]):
        problem(where, "refused_keyword takes true, on a class's refuse_unless_default param")
    if "python_dict_flatten" in p and (p["python_dict_flatten"] is not True
                                       or "dict" not in str(p.get("value", "dict")).split("|") and t != "dict"):
        problem(where, "python_dict_flatten takes true, on a param taking a dict")
    if "python_dict_lift" in p and not (isinstance(p["python_dict_lift"], str)
                                        and re.match(r"^[A-Z][A-Za-z0-9_]*$", p["python_dict_lift"])):
        problem(where, "python_dict_lift names the class each dict of the list becomes (\"ParamGroup\")")
    if "delivered_by" in p and t not in ("named_arrays", "held_arrays"):
        # lane integ2 (lm2b GEN 3, ONE name with nn3's and nn2b2's): a dict form delivered to that method's named
        # array block after NEW (the param sent as None)
        target = next((m for m in e.get("methods", []) if isinstance(m, dict)
                       and m.get("name") == p["delivered_by"]), None)
        # genfix3: a C56 NAMED CONSTRUCTOR (LanguageModel constructs Sequential) makes a state of the class it
        # constructs, so the delivering method is that class's (Sequential.load_registry): checked once every file is
        # read (`check_estimator_refs`), never waved through
        deferred = target is None and isinstance(e.get("constructs"), str)
        if ctx["method"] or (target is None and not deferred) or (target is not None and not target.get("named")) \
                or "dict" not in str(p.get("value", "")):
            problem(where, "delivered_by names a method of %s taking a named array block, on a constructor param whose "
                           "value includes dict" % e.get("name"))
    if "keep" in p and (p["keep"] is not False or "array" not in str(p.get("value", "")).split("|")):
        problem(where, "keep takes false, on a param taking an array (the record keeps no copy: passed lent)")
    check_list_items(p, t, where)


def list_items_owned(p, t):
    """True for a list param whose items another key states (LIST_ITEMS): tensor ids ("list"), byte strings
    ("bytes"), tuples ("tuple_items" [item types]), or whose value is no named value at all (an array block's or
    held / named arrays, "array_block"; a value kept as given, "named_value")."""
    return (t in ("tensor", "held_arrays", "named_arrays") or p.get("bytes") is True
            or isinstance(p.get("tuple_items"), list) or p.get("array_block") is True or p.get("named_value") is True)


def check_list_items(p, t, where):
    """(2026-12-17) A LIST STATES ITS ITEMS: a param whose one value type besides None is "list" carries "items" (one
    of LIST_ITEMS), so no typed language types its argument by guess (Go typed every one []float64, Mojo left it out
    of the typed method); a new one without it fails here. "items" anywhere else is refused."""
    parts = set(str(p.get("value", "")).split("|"))
    if parts - {"None"} == {"list"} and not list_items_owned(p, t):
        if p.get("items") not in LIST_ITEMS:
            problem(where, "a list param states its items: \"items\" is one of %s, read from the core's reader of "
                           "the param (got %r)" % (" / ".join(LIST_ITEMS), p.get("items")))
    elif "items" in p:
        problem(where, "items belongs to a param whose one value type besides None is list and whose items no "
                       "other key states (tensor \"list\", \"bytes\", \"tuple_items\")")


#: every pass-3 reading key (READING_KEYS), each refused on another reading
PASS3_PARAM_KEYS = {k for keys in READING_KEYS.values() for k in keys} - {
    # (lane integ2: "delivered_by" is also lm2b's dict form on another reading, checked in check_wave1_param)
    "delivered_by"}
#: the placeholders of a role / need refusal (lane R1 D3): the nested estimator's class name and its role word
NESTED_PLACEHOLDERS = {"nested", "role"}


def check_reading_keys(e, p, j, where, value_place, ctx):
    """The pass-3 readings' own keys (C_LIBRARY_PASS3_SPEC.md 3.3, C46-C51): each key on its reading only, with the
    shape of its value. `roles` and `needs` carry their refusal texts (`role_text`, `need_texts`: "refusals by role /
    need in the Python class's words"; {nested} is the nested estimator's class name, {role} its role word; both texts
    optional: the reader's own words otherwise). A role is a role word (ESTIMATOR_ROLES: the reader keeps codes, lane
    R1 D3, so a role cannot name one class); a need one of NEEDS."""
    t = p.get("type")
    own = READING_KEYS.get(t, set())
    for key in sorted(set(p) & (PASS3_PARAM_KEYS - own)):
        problem(where, "%s belongs to type %s (C46-C51)" % (key, " / ".join(
            r for r, keys in sorted(READING_KEYS.items()) if key in keys)))
    if t not in READING_KEYS:
        return
    parts = set(str(p.get("value", "")).split("|"))
    if t in ("estimator", "estimator_list") and t not in parts:
        problem(where, "a %s param's value types include %s" % (t, t))
    if t == "union" and "needs" in p and not accepts(p, "estimator"):
        problem(where, "a union's needs are its estimator form's (\"accept\": \"estimator\")")
    texts_place = value_place | NESTED_PLACEHOLDERS
    if "roles" in p:
        roles = p["roles"]
        if not isinstance(roles, list) or not roles or not all(r in ESTIMATOR_ROLES for r in roles) \
                or len(set(roles)) != len(roles):
            problem(where, "roles is a nonempty list of role words (%s), each once (lane R1 D3: est_roles codes)"
                    % ", ".join(ESTIMATOR_ROLES))
    if "role_text" in p:
        # optional: without it the reader refuses another role in its own words (lane R1 D3)
        if "roles" not in p:
            problem(where, "role_text goes with roles")
        check_text(p["role_text"], where + " role_text", e, texts_place)
    needs = p.get("needs", [])
    if "needs" in p and (not isinstance(needs, list) or not needs or not all(x in NEEDS for x in needs)
                         or len(set(needs)) != len(needs)):
        problem(where, "needs is a nonempty list of capability names (%s), each once (lane R1 D3)" % ", ".join(NEEDS))
        needs = []
    need_texts = p.get("need_texts", {})
    if "need_texts" in p:
        # optional: without it the reader refuses a missing capability in its own words (lane R1 D3)
        if not isinstance(need_texts, dict) or sorted(need_texts) != sorted(needs if isinstance(needs, list) else []):
            problem(where, "need_texts is {need: text}, one text for each of needs")
        else:
            for need, text in need_texts.items():
                check_text(text, "%s need_texts[%r]" % (where, need), e, texts_place)
    if "default_estimator" in p:
        d = p["default_estimator"]
        if _keys(d, {"name", "params"}, where + " default_estimator"):
            if not isinstance(d.get("name"), str) or not d["name"]:
                problem(where, "default_estimator.name is a schema estimator's name (used for None)")
            if "params" in d and not isinstance(d["params"], dict):
                problem(where, "default_estimator.params is {param: value}")
        if p.get("default") is not None:
            problem(where, "default_estimator is the estimator a None default stands for: \"default\": null")
    if "fitted" in p and p["fitted"] not in FITTED:
        problem(where, "fitted %r (%s)" % (p["fitted"], " | ".join(FITTED)))
    if "family" in p:
        # lane wire-gen (C53): the family a borrowed / kept state must belong to
        try:
            family_of(str(p["family"]))
        except SchemaError as err:
            problem(where, str(err))
    if "kinds" in p and (not isinstance(p["kinds"], list) or not p["kinds"]
                         or not all(isinstance(x, str) and x for x in p["kinds"])):
        problem(where, "kinds lists the class names a borrowed / kept state may have (C53)")
    if "prefit_when" in p:
        if p.get("fitted") == "prefit":
            problem(where, "prefit_when goes with fitted \"clone\" (it says when the value is used prefit)")
        if not ctx["method"]:
            compile_cond(p["prefit_when"], e, j, p.get("stage", "construct"), where + " prefit_when")
    if "named" in p and not isinstance(p["named"], bool):
        problem(where, "named is true / false")
    if "allow" in p:
        allow = p["allow"]
        if not isinstance(allow, list) or not set(allow) <= set(LIST_ALLOW) or len(set(allow)) != len(allow):
            problem(where, "allow lists %s, each once" % " / ".join(LIST_ALLOW))
    for key in ("distributions", "multi"):
        if key in p and not isinstance(p[key], bool):
            problem(where, "%s is true / false" % key)


def check_wave1_refs(estimators):
    """Lane wire-gen (docs/plans/WIRE_WAVE1_CONTRACT.md A4 / B): the wave-1 names that point at other estimators, once
    every file is read. A state output's class ("family" + "kind_name") is a schema estimator of that family: its table
    index is kept on the output (`_state_index`, SchemaMethod.out_state_index); C53's "kinds" are class names of the
    param's "family"; C56's "constructs" names an estimator of the same family and kind; nn3's "construct_with" a
    method of the estimator. Also sets every estimator's `_index` (its table position, `mojo_text`)."""
    by_name = {}
    for i, e in enumerate(estimators):
        e["_index"] = i
        by_name[e.get("name")] = e
    for e in estimators:
        where = "%s %s" % (e.get("_file"), e.get("name"))
        if "constructs" in e:
            target = by_name.get(e["constructs"])
            if target is None or target.get("_family") != e.get("_family") or target.get("kind") != e.get("kind"):
                problem(where, "constructs names a schema estimator of the same family and kind (C56)")
            elif (not e["name"].startswith(e["constructs"] + ".") and e.get("python_def") is None
                  and not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", str(e["name"]))):
                # genfix (2026-12-07): an undotted name is the module-level def OF THAT NAME that makes the class
                # (`def UNet(...)` returns a Sequential: _x_sequence_unet.py:13); the Python template already emits
                # it as "a module-level maker of another class" (python_template.py), and signature_problems reads
                # that def against the signature, so it is checked, not waved through
                problem(where, "a named constructor is \"<Class>.<method>\" (a classmethod), a module def of its own "
                               "name, or a module def (\"python_def\") (C56)")
            elif "constructor" in e and (not e["name"].startswith(e["constructs"] + ".")
                                         or e["constructor"] != e["name"][len(e["constructs"]) + 1:]):
                # (lane wire-gen2: one spelling: an explicit "constructor" is the name's suffix)
                problem(where, "constructor %r is not the name's method %r" % (
                    e["constructor"], e["name"][len(e["constructs"]) + 1:]))
            else:
                e["_constructs_index"] = target["_index"]
                # genfix3: a constructor param's "delivered_by" that names no method of the constructor itself names
                # a method of the constructed class taking a named array block (`check_wave1_param` deferred it)
                own = {m.get("name") for m in e.get("methods", []) if isinstance(m, dict)}
                made = {m.get("name"): m for m in target.get("methods", []) if isinstance(m, dict)}
                for p in e.get("params", []) if isinstance(e.get("params"), list) else []:
                    if (isinstance(p, dict) and "delivered_by" in p
                            and p.get("type") not in ("named_arrays", "held_arrays") and p["delivered_by"] not in own
                            and not (made.get(p["delivered_by"]) or {}).get("named")):
                        problem("%s param %s" % (where, p.get("name")),
                                "delivered_by names a method of %s or of the class it constructs (%s) taking a named "
                                "array block" % (e.get("name"), e["constructs"]))
                    elif isinstance(p, dict) and "delivered_by" in p and p["delivered_by"] not in own:
                        # lane wire6 (genfix3 G3-5): the method's index among the CONSTRUCTED class's methods (the made
                        # state's record is that class's), emitted as SchemaParam.delivered_by (`mojo_param`)
                        p["_delivered_made_index"] = [m.get("name") for m in target.get("methods", [])
                                                      if isinstance(m, dict)].index(p["delivered_by"])
        elif "constructor" in e:
            problem(where, "constructor goes with constructs (C56)")
        if "model_file" in e and not (isinstance(e["model_file"], str) and e["model_file"]):
            problem(where, "model_file is the format tag of the class's model file (nn2a2)")
        if "construct_with" in e and e["construct_with"] not in [m.get("name") for m in e.get("methods", [])
                                                                 if isinstance(m, dict)]:
            problem(where, "construct_with names a method of %s (nn3)" % e.get("name"))
        for m in e.get("methods", []) if isinstance(e.get("methods"), list) else []:
            if not isinstance(m, dict):
                continue
            for o in m.get("outputs", []) if isinstance(m.get("outputs"), list) else []:
                if not isinstance(o, dict) or o.get("kind") != "state":
                    continue
                # lane integ2 (lm3c (2)): the state output's family number when it is not the estimator's own
                fam = next((x.get("_family") for x in estimators if x.get("_family_name") == o.get("family")), None)
                if fam is None:
                    problem("%s method %s" % (where, m.get("name")), "state output %s: family %r is no schema "
                            "family" % (o.get("name"), o.get("family")))
                    continue
                o["_state_family"] = fam if fam != e.get("_family") else -1
                if "kinds" in o:
                    if "kind_name" in o or not isinstance(o["kinds"], list) or not o["kinds"]:
                        problem("%s method %s" % (where, m.get("name")), "state output %s: \"kinds\" (a non-empty "
                                "list, the member decides the kind) or \"kind_name\", not both" % o.get("name"))
                        continue
                    for name in o["kinds"]:
                        target = by_name.get(name)
                        if target is None or target.get("_family_name") != o.get("family"):
                            problem("%s method %s" % (where, m.get("name")), "state output %s: %r is no schema "
                                    "estimator of family %s" % (o.get("name"), name, o.get("family")))
                    continue  # its schema estimator is found by family and the member's kind (out_state_index -1)
                if not isinstance(o.get("kind_name"), str):
                    continue
                target = by_name.get(o["kind_name"])
                if target is None or target.get("_family_name") != o.get("family"):
                    problem("%s method %s" % (where, m.get("name")), "state output %s: %r is no schema estimator of "
                            "family %s" % (o.get("name"), o["kind_name"], o.get("family")))
                    continue
                o["_state_index"] = target["_index"]
            for q in m.get("params", []) if isinstance(m.get("params"), list) else []:
                check_kinds_ref(q, by_name, "%s method %s param %s" % (where, m.get("name"), q.get("name")))
        for q in e.get("params", []) if isinstance(e.get("params"), list) else []:
            check_kinds_ref(q, by_name, "%s param %s" % (where, q.get("name")))


def check_kinds_ref(q, by_name, where):
    """C53: every class of a param's "kinds" is a schema estimator of its "family"."""
    if not isinstance(q, dict) or not isinstance(q.get("kinds"), list):
        return
    for name in q["kinds"]:
        target = by_name.get(name)
        if target is None or ("family" in q and target.get("_family_name") != q["family"]):
            problem(where, "kinds names %r, no schema estimator of family %s" % (name, q.get("family")))


def check_estimator_refs(estimators, functions=()):
    """The schema estimator names the pass-3 readings use, once every file is read: default_estimator names an
    estimator and only its parameters (a role is a role word, checked with the param). `functions`: the function
    schemas (tools/ops/gen_function_schema.py), whose params take the same readings."""
    by_name = {e.get("name"): e for e in estimators}
    check_wave1_refs(estimators)
    owners = [(e, e.get("params", [])) for e in estimators]
    owners += [(f, f.get("params", [])) for f in functions]
    for owner, params in owners:
        for p in params if isinstance(params, list) else []:
            if not isinstance(p, dict):
                continue
            where = "%s %s param %s" % (owner.get("_file"), owner.get("name"), p.get("name"))
            so = p.get("spellings_of")
            if isinstance(so, dict) and isinstance(so.get("functions"), str):
                # audit-p3-f8 R2-F8g (W2-GEN): the spellings are the names of a function module's functions (scorer.json
                # score_func: metrics), plus "also", less "except"; the codes and the table stay the JSON's
                want = {f.get("name") for f in functions if f.get("_module") == so["functions"]}
                want = (want | set(so.get("also") or [])) - set(so.get("except") or [])
                # audit w550-a6a: a name the param knows but refuses in its own words ("refused": metric_at_thresholds'
                # metric_func takes the two-class label metrics and refuses the module's others) is one of its
                # spellings for this check: the module's names stay the ONE name table
                got = set(p.get("spellings") or {}) | set(p.get("refused") or {})
                if got != want:
                    problem(where, "spellings_of %s: the spellings differ by %s (missing) / %s (extra)" % (
                        so["functions"], sorted(want - got), sorted(got - want)))
            d = p.get("default_estimator")
            if not isinstance(d, dict) or not isinstance(d.get("name"), str):
                continue
            target = by_name.get(d["name"])
            if target is None:
                problem(where, "default_estimator names %r, not a schema estimator" % d["name"])
                continue
            names = [q.get("name") for q in target.get("params", [])]
            for name, value in (d.get("params") or {}).items():
                if name not in names:
                    problem(where, "default_estimator.params names %r, not a parameter of %s" % (name, d["name"]))
                if isinstance(value, dict):
                    problem(where, "default_estimator.params %s: a dict value has no table form here" % name)
                    continue
                try:
                    value_words(value)
                except SchemaError as err:
                    problem(where, "default_estimator.params %s: %s" % (name, err))


def check_check_fit(e, where):
    """lane old-python-core r2 F7: "check_fit" is {"method", "arguments", "fields"}: a method of the class (its fit, or
    the call that fits it: NearestNeighborMatch.estimate_att), its python_positional as the arguments (at most 16; each
    an input X / y or a number_list param of the method), and 1 .. 64 distinct attributes of the class."""
    c = e.get("check_fit")
    if not isinstance(c, dict) or set(c) != {"method", "arguments", "fields"}:
        problem(where, "check_fit is {\"method\": <method>, \"arguments\": [<name>], \"fields\": [<attribute>]}")
        return
    m = next((x for x in e["methods"] if isinstance(x, dict) and x.get("name") == c["method"]), None)
    if m is None:
        problem(where, "check_fit.method %r is no method of the class" % (c["method"],))
        return
    if m.get("op") == "FIT" and m.get("fit_output"):
        problem(where, "check_fit.method %r is a fit with a fit_output; name the plain fit" % (c["method"],))
    args = c["arguments"]
    if (not isinstance(args, list) or not 1 <= len(args) <= 16 or len(set(args)) != len(args)
            or args != (m.get("python_positional") or args)):
        problem(where, "check_fit.arguments is the method's python_positional (1 .. 16 distinct names)")
    else:
        keyword_lists = {str(q.get("name")) for q in (m.get("params") or []) if isinstance(q, dict)
                         and q.get("type") == "number_list"}
        for name in args:
            if name not in ("X", "y") and name not in keyword_lists:
                problem(where, "check_fit.arguments %r is neither X, y nor a number_list param of %s" % (name,
                                                                                                       c["method"]))
    fields = c["fields"]
    known = [a.get("name") for a in e["attributes"] if isinstance(a, dict)]
    if not isinstance(fields, list) or not 1 <= len(fields) <= 64 or len(set(fields)) != len(fields):
        problem(where, "check_fit.fields is a list of 1 .. 64 distinct attributes")
        return
    for name in fields:
        if name not in known:
            problem(where, "check_fit.fields %r is no attribute of the class" % (name,))


def check_unknown_text(d, where):
    """lane core9: "unknown_text" (an estimator, a method or a function) is one line naming the keyword as "{key}"
    and no other placeholder, and not beside "unknown_kept" (a kept keyword is never refused)."""
    if "unknown_text" not in d:
        return
    t = d["unknown_text"]
    if arrays_text(d):
        return  # a method's C54 text for an unknown ARRAY name (no "{key}"): `check_arrays` owns it
    if (not isinstance(t, str) or "{key}" not in t or "\n" in t
            or set(PLACEHOLDER_RE.findall(t)) != {"key"}):
        problem(where, "unknown_text is one line naming the keyword as {key} (no other placeholder)")
    if d.get("unknown_kept") is True:
        problem(where, "unknown_text beside unknown_kept: a kept keyword is never refused")


#: (2026-12-16) words that make a method's user text a status note (AGENTS.md "Public docs and docstrings": omit, never
#: caveat): matched case-blind as whole words
METHOD_DOC_STATUS_RE = re.compile(r"\b(todo|fixme|not implemented|not yet implemented|not yet supported|known defect|"
                                  r"for now|work in progress|unverified)\b", re.I)


_STANDARD_METHOD_NAMES = []


def standard_method_names():
    """The method names with a standard text: the keys of METHOD_DOCS in adapter_templates/python_template.py, read
    once from its source (ast, no import: the template's package is the adapters' generator), so the generator and the
    templates share one list."""
    if not _STANDARD_METHOD_NAMES:
        import ast
        path = Path(__file__).resolve().parent / "adapter_templates" / "python_template.py"
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "METHOD_DOCS"
                                                    for t in node.targets):
                _STANDARD_METHOD_NAMES.extend(sorted(ast.literal_eval(node.value)))
        if not _STANDARD_METHOD_NAMES:
            raise SystemExit("gen_member_schema: no METHOD_DOCS in %s" % path)
    return _STANDARD_METHOD_NAMES


def check_value_docs(m, where):
    """(2026-12-16) Every keyword parameter, array and output of a public method has a "doc": the text each
    language prints in the method's help beside the method's own (what it is: type, shape, default, meaning). Plain
    ASCII text on one line, as the method's own text (MATLAB's help and Lean's hover show no other)."""
    for kind, key in (("parameter", "params"), ("array", "arrays"), ("output", "outputs")):
        values = m.get(key)
        for q in values if isinstance(values, list) else ():  # driver-loop: over the method's values (generation)
            if not isinstance(q, dict):
                continue
            doc = q.get("doc")
            if not isinstance(doc, str) or not doc.strip():
                problem(where, "%s %r has no doc: write what it is (its type, shape, default and meaning)"
                        % (kind, q.get("name")))
            elif "\n" in doc or not doc.isascii():
                problem(where, "%s %r: doc is plain ASCII text on one line" % (kind, q.get("name")))


def check_method_doc(doc, where):
    """A method's "doc" (2026-12-16): its user documentation, carried by the manifest to every adapter (Python's
    docstring, Julia's and R's method lines, the doc comments of the typed languages); the core library holds none of
    it. One or more plain sentences on one line: not empty, ends with a full stop, no backslash (a docstring escape in
    Python and Mojo, a macro in R's Rd), no status word."""
    if not isinstance(doc, str) or not doc.strip():
        problem(where, "doc is the method's user text: one or more sentences, not empty")
        return
    if doc != doc.strip() or "\n" in doc or "\\" in doc or not doc.isascii():
        problem(where, "doc is one line of ASCII text with no surrounding spaces and no backslash")
    if not doc.endswith("."):
        problem(where, "doc ends with a full stop")
    found = METHOD_DOC_STATUS_RE.search(doc)
    if found:
        problem(where, "doc holds the status word %r: user text says what the method does, never its state"
                % found.group(0))


def arrays_text(m):
    """True when a method's "unknown_text" is the C54 refusal of an unknown ARRAY name (it goes with "arrays" and
    carries no "{key}"); with "{key}" the same key is lane core9's refusal of an unknown KEYWORD. (The two uses met
    at the core9 merge: nn_blocks.json load_state_dict has the first, nn_scvi.json save the second.)"""
    t = m.get("unknown_text")
    return isinstance(t, str) and "{key}" not in t and "arrays" in m


def unknown_text_line(target, d):
    """The generated line setting `target`.unknown_text, or None."""
    if d.get("unknown_text") and not arrays_text(d):
        return "    %s.unknown_text = String(%s)" % (target, mojo_str(d["unknown_text"]))
    return None


def param_aliases(e):
    """{alias: the parameter it stands for} of one estimator (its params' "aliases", lane w1057)."""
    return {a: p["name"] for p in e.get("params") or [] if isinstance(p, dict) and isinstance(p.get("aliases"), list)
            for a in p["aliases"] if isinstance(a, str)}


def own_names(e, names):
    """`names` as the class's own parameter names, an alias as the parameter it stands for."""
    aliases = param_aliases(e)
    return {aliases.get(n, n) for n in names}


def construct_over(e, base, given):
    """The construct values `given` over `base`: a value of `base` leaves when `given` names its parameter, by any of
    its names (the core refuses one parameter under two names)."""
    named = own_names(e, given)
    out = {k: v for k, v in base.items() if not own_names(e, [k]) & named}
    out.update(given)
    return out


def check_aliases(e, where):
    """The rules of "aliases" and "refused_names" (lane w1057): an alias is one identifier standing for one parameter of
    the constructor, never a parameter's own name, a refused name or an alias of another; a refused name's words are its
    whole refusal and hold the name."""
    word = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    own = {p.get("name") for p in e["params"] if isinstance(p, dict)}
    refused = e.get("refused_names", {})
    if not isinstance(refused, dict) or not all(
            isinstance(k, str) and word.match(k) and isinstance(v, str) and k in v
            and re.match(r"^[A-Z][A-Za-z]*Error: ", v) for k, v in refused.items()):
        problem(where, "refused_names is {<another library's name>: \"<Error>: <the refusal, which holds the name>\"}")
        refused = {}
    for name in sorted(set(refused) & own):
        problem(where, "refused_names holds %r, a parameter of the class" % name)
    if e.get("_family_name") == "ENSEMBLE" and (refused or param_aliases(e)):
        # a meta-estimator is made by its admission (core/member_host_make.mojo `member_host_new_admitted`), which does
        # not go through core/member_param_aliases.mojo: its names would reach the reader unresolved
        problem(where, "a meta-estimator (family ENSEMBLE) takes no aliases and no refused_names: its construction does "
                       "not resolve them")
    seen = set()
    for p in e["params"]:
        if not isinstance(p, dict) or "aliases" not in p:
            continue
        w = "%s param %s" % (where, p.get("name"))
        if not isinstance(p["aliases"], list) or not p["aliases"] or not all(
                isinstance(a, str) and word.match(a) for a in p["aliases"]):
            problem(w, "aliases is a nonempty list of names")
            continue
        for a in p["aliases"]:
            if a in own or a in refused or a in seen:
                problem(w, "the alias %r is already a parameter, a refused name or another alias" % a)
            seen.add(a)
    for m in e["methods"]:
        for q in (m.get("params") if isinstance(m, dict) else None) or []:
            if isinstance(q, dict) and "aliases" in q:
                problem("%s method %s" % (where, m.get("name")), "aliases belong to a constructor's parameter")


def alias_docs(e):
    """The aliases said in each parameter's doc, in one place for every language and the docs site."""
    for p in e.get("params") or []:
        if isinstance(p, dict) and p.get("aliases") and isinstance(p.get("doc"), str) and "Also taken as" not in p["doc"]:
            p["doc"] = "%s Also taken as %s." % (p["doc"].rstrip(), ", ".join("`%s`" % a for a in p["aliases"]))


def check_catalog_words(entry, where):
    """The two keys of an estimator or a function that only the catalog reads (tools/ops/gen_catalog.py): "keywords", a nonempty
    list of lower-case words without spaces, and "since", the version that first had it (X.Y.Z)."""
    words = entry.get("keywords")
    if "keywords" in entry and (not isinstance(words, list) or not words or not all(
            isinstance(w, str) and re.match(r"^[a-z0-9][a-z0-9._+-]*$", w) for w in words)):
        problem(where, "keywords is a nonempty list of lower-case words without spaces")
    if "since" in entry and not re.match(r"^\d+\.\d+\.\d+$", str(entry["since"])):
        problem(where, "since is the version that first had it, like \"0.9.1\"")


def check_estimator(e, file_doc):
    """Every rule of one estimator (a class's own aliases are refused before: `resolve_aliases`)."""
    where = "%s %s" % (e["_file"], e.get("name"))
    if not _keys(e, ESTIMATOR_KEYS, where):
        return
    check_catalog_words(e, where)
    for key in ESTIMATOR_REQUIRED:
        if key not in e:
            problem(where, "no %r" % key)
            return
    e["_conds"] = []
    check_unknown_text(e, where)
    if e["role"] not in ESTIMATOR_ROLES:
        problem(where, "role %r (%s)" % (e["role"], " | ".join(ESTIMATOR_ROLES)))
    if not _is_int(e["kind"]) or not _is_int(e["words"]):
        problem(where, "kind and words are integers")
    if not isinstance(e["params"], list) or not isinstance(e["methods"], list) or not isinstance(e["attributes"], list):
        problem(where, "params, methods and attributes are lists")
        return
    if "check_fit" in e:
        check_check_fit(e, where)  # lane old-python-core r2 F7
    sig = [x for x in e["signature"] if x != "*"]
    # (w470, 2026-12-17: an alias fixes no param any more, so its signature is its parent's whole; the alias-fixed
    # names that left the signature here went with HostStandardScaler / HostMinMaxScaler)
    listed = [str(q.get("name")) for q in e["params"] if not (isinstance(q, dict) and q.get("refused_keyword"))]
    if (e["signature"].count("*") > 1 or sorted(sig) != sorted(listed)
            or len(set(sig)) != len(sig)):
        problem(where, "signature %s names other parameters than params" % e["signature"])
    pending = "c_pending" in e
    if pending:
        check_text(e["c_pending"], where + " c_pending", e)
    if "fit_missing_y" in e:
        # lane AUDIT-W1B: only for a fit that takes y without "?" (the core's missing-y refusal), in Python's form
        fit = next((m for m in e["methods"] if isinstance(m, dict) and m.get("name") == "fit"), None)
        takes_y = fit is not None and any(isinstance(s, str) and s.startswith("y:") and not s.endswith("?")
                                          for s in fit.get("inputs", []))
        if not takes_y or not re.match(r"^TypeError: %s\.fit\(\) missing 1 required positional argument: '\w+'$"
                                       % re.escape(str(e.get("name"))), str(e["fit_missing_y"])) \
                or str(e["fit_missing_y"]).endswith("argument: 'y'"):
            # (2026-12-16) the estimator's own name: a text naming another class (a base class such as _GLMBase, a
            # sibling such as AutoTheta) is refused, the copy that once reached users; and only for an argument not
            # named y (the core's own text says 'y': core/member_host_door.mojo)
            problem(where, "fit_missing_y is \"TypeError: <this estimator>.fit() missing 1 required positional "
                    "argument: '<name>'\" of a fit method taking y without '?', for a y argument not named 'y'")
    for j, p in enumerate(e["params"]):
        check_param(e, p, j, "%s param %s" % (where, p.get("name") if isinstance(p, dict) else j),
                    {"method": None, "params": e["params"], "pending": pending})
    names = [p.get("name") for p in e["params"] if isinstance(p, dict)]
    if "fixed" in e and (not isinstance(e["fixed"], dict) or not all(re.match(r"^\d+$", k) and _is_num(v)
                                                                       for k, v in e["fixed"].items())):
        problem(where, "fixed is {\"<word>\": number}")
    if "slots" in e and _keys(e["slots"], {"head", "count", "count_word"}, where + " slots"):
        if not all(_is_int(e["slots"].get(k)) for k in ("head", "count", "count_word")):
            problem(where, "slots is {\"head\": word, \"count\": n, \"count_word\": word}")
    if "fixed_slots" in e and ("slots" not in e or not isinstance(e["fixed_slots"], dict)
                               or not all(re.match(r"^\d+$", k) and _is_int(v) for k, v in e["fixed_slots"].items())):
        problem(where, "fixed_slots is {\"<slot>\": int} beside \"slots\"")
    if "mode_word" in e:
        mw = e["mode_word"]
        if (not isinstance(mw, dict) or set(mw) != {"word", "identical", "fast"} or not _is_int(mw.get("word"))
                or not 0 <= mw["word"] < e["words"]):
            problem(where, "mode_word is {\"word\": a NEW word below \"words\", \"identical\": its value, \"fast\": "
                           "its value}")
    if "init_from" in e and not isinstance(e["init_from"], str):
        problem(where, "init_from is a Python class name")
    if "python_static_functions" in e:
        static = e["python_static_functions"]
        if not isinstance(static, dict) or not static or not all(
                re.match(r"^[a-z]\w*$", k) and isinstance(v, str) and re.match(r"^[a-z]\w*(\.\w+)+$", v)
                for k, v in static.items()) \
                or {m.get("name") for m in e["methods"] if isinstance(m, dict)} & set(static):
            problem(where, "python_static_functions is {name no method has: \"<module>.<function>\"}")
    if "python_operator" in e and (not isinstance(e["python_operator"], str)
                                   or not re.match(r"^[A-Za-z_]\w*\.__[a-z]+__$", e["python_operator"])
                                   or e.get("role") != "spec"):
        problem(where, "python_operator is \"<Class>.__<op>__\", the operator a SPEC value is spelled with "
                       "(audit-p3-m-gp R2-4)")
    if "python_value_object" in e and (e["python_value_object"] is not True or e.get("role") != "spec"):
        problem(where, "python_value_object takes true, on a SPEC class (lane deleted-api-audit)")
    if "added_at_import" in e:
        added = e["added_at_import"]
        if not isinstance(added, list) or not all(a in names for a in added):
            problem(where, "added_at_import lists parameter names")
        elif e["signature"][len(e["signature"]) - len(added):] != added or "*" not in e["signature"]:
            problem(where, "added_at_import params trail the signature, keyword-only (C8)")
        else:
            for a in added:
                if e["params"][names.index(a)].get("default") is not None:
                    problem(where, "added_at_import param %s defaults to None (C8)" % a)
    for word, rule in (e.get("derived_words") or {}).items():
        w = "%s derived_words[%s]" % (where, word)
        if not re.match(r"^\d+$", word) or not isinstance(rule, dict) or set(rule) != {"any_not_none"} \
                or not isinstance(rule["any_not_none"], list) or not all(x in names for x in rule["any_not_none"]):
            problem(w, "derived_words is {\"<word>\": {\"any_not_none\": [params]}} (C33)")
    for param, forms in (e.get("y_by_param") or {}).items():
        if param not in names or not isinstance(forms, dict) or not all(v in ("labels", "F32") for v in forms.values()):
            problem(where, "y_by_param is {param: {spelling: labels / F32}} (C32)")
    if "y_by_param" in e and (not isinstance(e["y_by_param"], dict) or len(e["y_by_param"]) != 1):
        problem(where, "y_by_param names ONE parameter (SchemaEstimator.y_by_param is one index, spec C41)")
    if "classes_option" in e and (not _is_int(e["classes_option"]) or e["classes_option"] < 0):
        problem(where, "classes_option is a fit option word index (spec C42)")
    if "unlabeled" in e and e["unlabeled"] is not True:
        problem(where, "unlabeled takes true (spec C43)")
    if "y_outputs" in e and (e["y_outputs"] is not True or e.get("role") != "classifier"):
        problem(where, "y_outputs takes true, on a classifier (lane labels-2d: its fit y may be rows x outputs labels)")
    if "aux_lent" in e:
        if e["aux_lent"] is not True:
            problem(where, "aux_lent takes true (pass 3, lane R1 D11)")
        elif not any(k[0] == "aux" for q in e["params"] if isinstance(q, dict) for k in param_packs(q)):
            problem(where, "aux_lent names an estimator with an array param packed {\"aux\": k}")
    elif any(k[0] == "aux" for q in e["params"] if isinstance(q, dict) for k in param_packs(q)):
        # (lane w1087: such a construction could only be refused at run time, whatever array was given)
        problem(where, "an array param packed {\"aux\": k} needs \"aux_lent\": true, which says that the member reads it")
    check_aliases(e, where)
    # (misc-b W3, lane wire-gen: a dotted module, mixedmodels.families, is a namespace under its parent)
    if "modules" in e and (not isinstance(e["modules"], list) or len(set(e["modules"])) != len(e["modules"])
                           or not all(isinstance(x, str) and re.match(r"^[a-z_][a-z0-9_]*(\.[a-z_][a-z0-9_]*)*$", x)
                                      for x in e["modules"])):
        problem(where, "modules lists the public submodules (dotted names allowed) the class is also exported from, "
                       "each once")
    if "python_def" in e and (not isinstance(e["python_def"], str)
                              or not re.match(r"^[a-z_][a-z0-9_]*$", e["python_def"])):
        problem(where, "python_def is the module-level def that makes this estimator (make_scorer)")
    _first = next((q for q in e.get("params", []) if isinstance(q, dict)), {})
    if "varargs" in e and (not isinstance(e["varargs"], str)
                           or not e.get("signature") or e["signature"][0] != e["varargs"]
                           or e["varargs"] not in [q.get("name") for q in e.get("params", []) if isinstance(q, dict)]
                           or (not e.get("constructs")
                               and (_first.get("name") != e["varargs"]
                                    or (_first.get("type") != "estimator_list"
                                        and "estimator_list" not in str(_first.get("value", "")).split("|"))))):
        # lane w28-compose (manifest only): a named constructor (C56) whose first parameter Python takes as *args
        # (make_pipeline(*steps), make_union(*transformers), make_column_transformer(*transformers)); lane w640 (S4):
        # or a class whose first parameter is an estimator list Python takes as *args (Sequential(*layers), PyTorch's
        # nn.Sequential(*modules)). Lane w664: the key is language-neutral (was "python_star"); on a class it is the
        # FIRST entry of params too (every template's varargs form puts the items there) and an estimator list (its
        # type, or its value types naming estimator_list: Sequential's hook)
        problem(where, "varargs names the first parameter of a named constructor (\"constructs\"), or a class's "
                       "first parameter (its first params entry) that is an estimator list, whose items the natural "
                       "call passes as the arguments themselves")
    if "sequence_of" in e and (not isinstance(e["sequence_of"], str) or not any(
            isinstance(m, dict) and m.get("name") == e["sequence_of"] and not m.get("inputs")
            for m in e.get("methods", []))):
        # lane w664 (was "python_sequence_of", unchecked): len(obj) / obj[i] over the answer of this class's method
        # of no input (Sequential.layers), in every language's idiom
        problem(where, "sequence_of names a method of this class that takes no input, whose answer is a list")
    if "python_tensor_class" in e:
        # lane w640 (S7): every method the tensor class calls is a method of this class (one call each)
        t = e["python_tensor_class"]
        own = {m.get("name") for m in e.get("methods", []) if isinstance(m, dict)}
        named = []
        if isinstance(t, dict):
            # (lane w1451: "compare" {lt: less, ..}; "scaled" the product with a constant; "whole" the reduction of every
            # element, which makes a 0-dim constant; "floor" the division whose rounding_mode is 'floor', //)
            named = (list((t.get("binary") or {}).values()) + list((t.get("unary") or {}).values())
                     + list((t.get("compare") or {}).values())
                     + list(t.get("methods") or []) + list((t.get("properties") or {}).values())
                     + [t.get(k) for k in ("item", "eq", "slice", "squeeze", "full", "scaled", "whole", "floor") if t.get(k)])
        if not isinstance(t, dict) or not isinstance(t.get("name"), str) or not t["name"].isidentifier() \
                or any(n not in own for n in named):
            problem(where, "python_tensor_class is {name, binary, unary, methods, item, eq, properties, slice, "
                           "squeeze, full, compare, scaled, whole, floor} naming this class's own methods (missing: %s)"
                    % ", ".join(sorted(str(n) for n in named if n not in own)))
    if "construct_input" in e:
        # (p1c W-7, lane wire-gen: the constructor's data parameter's NAME: WaveletPacket's "data", BatchFeed's
        # "batches"; given to fit as its X or, when fit declares "arrays" (C54), as its array block)
        fit = next((m for m in e["methods"] if isinstance(m, dict) and m.get("name") == "fit"), {})
        if not (isinstance(e["construct_input"], str) and re.match(r"^[a-z_]\w*$", e["construct_input"])) \
                or e["construct_input"] in names \
                or not (fit.get("inputs") or [a.get("name") for a in fit.get("arrays", []) if isinstance(a, dict)]):
            problem(where, "construct_input names the constructor's data parameter (no schema param: fit's X or its "
                           "array block takes it)")
    check_wave1_estimator(e, where)
    if "aux_slot" in e and (e["aux_slot"] != "eval_x" or not e.get("aux_lent")):
        problem(where, "aux_slot is \"eval_x\" (M-MANI SN3: the lent aux array in call.eval_x), beside aux_lent")
    if "finish" in e:
        e["_finish_ref"] = function_ref(e["finish"], where, "finish")
    if "fit_flag" in e:
        e["_fit_flag"] = flag_ref(e["fit_flag"], where, "fit_flag")
    if "route_words" in e and not isinstance(e["route_words"], dict):
        problem(where, "route_words is {\"<word>\": note} (C20)")
    for word in (e.get("route_words") if isinstance(e.get("route_words"), dict) else {}):
        if not re.match(r"^\d+$", word):
            problem(where, "route_words is {\"<word>\": note} (C20): %r is not a word number" % word)
    if "devices" in e and (not isinstance(e["devices"], list) or not set(e["devices"]) <= set(file_doc.get("devices", []))
                           or not e["devices"]):
        problem(where, "devices is a nonempty subset of the file's devices (C35)")
    if "fixture" in e and e["fixture"] not in FIXTURES:
        problem(where, "fixture %r (%s)" % (e["fixture"], " | ".join(FIXTURES)))
    # C29 (lane cfix-shared): a forecaster's fit takes no X and one series ("y:F32[s,o]"): its fixture is "series",
    # and "series" is a forecaster's only
    if (e.get("role") == "forecaster") != (e.get("fixture") in ("series", "series_times")):
        # (audit-p3-n-prophet X4: "series_times", the series with its time column, ProphetForecaster's)
        problem(where, "fixture \"series\" / \"series_times\" is the forecasters' (role forecaster) and theirs only "
                       "(C29)")
    if "conformance_construct" in e:
        check_conformance_construct(e, where)
    if "conformance_fit" in e:
        check_conformance_fit(e, where)
    if "closed_text" in e:
        # lane core-audit3: the words after close are a C-table text now (lane core12: mojolearn_estimator_closed_text),
        # so they are checked as every refusal text is: a string with the class word first, no unknown placeholder
        check_text(e["closed_text"], where + " closed_text", e)
        if not isinstance(e["closed_text"], str) or not re.match(r"[A-Z][A-Za-z]*Error: ", e["closed_text"]):
            problem(where, "closed_text begins with its class word (\"RuntimeError: ...\")")
    if "conformance_before_fit" in e:
        # audit-p3-n-autoarima C: the method a generic fit runs first is an X-less PARTIAL_FIT with no required keyword
        before = next((m for m in e.get("methods", []) if isinstance(m, dict)
                       and m.get("name") == e["conformance_before_fit"]), None)
        if (before is None or before.get("op") != "PARTIAL_FIT" or before.get("inputs") != []
                or any(isinstance(q, dict) and q.get("required") for q in before.get("params", []))):
            problem(where, "conformance_before_fit names an X-less PARTIAL_FIT method with no required keyword")
    # fit options (C21): the constructor's fit_option words and the fit method's own option words differ
    fit_words = {k[1] for q in e["params"] if isinstance(q, dict) for k in param_packs(q) if k[0] == "fit_option"}
    if e.get("classes_option") in fit_words:
        problem(where, "classes_option %s is also a constructor fit_option word (C21, C42)" % e["classes_option"])
    # pass 3 (spec 9.1 D10): a method's keywords are SUMMED with the state's call words: their indexes are disjoint
    call_words = {k[1] for q in e["params"] if isinstance(q, dict) for k in param_packs(q) if k[0] == "call_option"}
    for m in e["methods"]:
        check_method(e, m, where)
        if not isinstance(m, dict):
            continue
        # (every option word a keyword's pack covers: option, split32, count_tail, matrix_words; lane M-GP R2-2)
        own = {w for q in m.get("params", []) for w in method_option_words(q)}
        if m.get("name") == "fit" and fit_words & own:
            problem(where, "option words %s are both a constructor fit_option and a fit keyword's (C21)"
                    % sorted(fit_words & own))
        if m.get("op") not in ("FIT", "PARTIAL_FIT") and call_words & own:
            problem(where, "option words %s are both a constructor call_option and a %s keyword's (D10)"
                    % (sorted(call_words & own), m.get("name")))
    for a in e["attributes"]:
        check_attribute(e, a, where)
    for what, items in (("method", e["methods"]), ("attribute", e["attributes"])):
        seen = [x.get("name") for x in items if isinstance(x, dict)]
        twice = sorted({n for n in seen if seen.count(n) > 1})
        if twice:
            problem(where, "%s names appear twice: %s" % (what, twice))


#: the keys of a result class (functions and estimators alike; WIRE_WAVE1_CONTRACT.md G0, misc-a W-OPT-1)
RESULT_CLASS_KEYS = {"name", "doc", "fields", "parts", "note",
                     # parity-classic W7 (lane parity): on an estimator's result class, the attributes Python's class
                     # does NOT have though its docstring names them (MixedGLMResults: scale, method, reml)
                     "absent"}


def check_result_class(rc, where, estimator_level):
    """ONE result-class form (lane wire-gen G0): {"name": <Class> (required), "doc", "fields", "parts"
    [{"attribute", "class", "doc", "fields"}], "note"}. On an estimator it is Python's results class whose instance is
    the fitted estimator itself (GEEResults: fit returns self): "name" (and "doc", "note") only."""
    if not isinstance(rc, dict) or not _keys(rc, RESULT_CLASS_KEYS, where + " result_class"):
        problem(where, "result_class is {\"name\": <Class>, ...} (one form: functions and estimators)")
        return
    if not (isinstance(rc.get("name"), str) and re.match(r"^[A-Z][A-Za-z0-9_]*$", rc["name"])):
        problem(where, "result_class.name is a Python class name")
    if estimator_level and set(rc) - {"name", "doc", "note", "absent"}:
        problem(where, "an estimator's result_class is the fitted estimator itself: name / doc / absent only")
    if "absent" in rc and not (estimator_level and isinstance(rc["absent"], list) and all(
            isinstance(x, str) and x.isidentifier() for x in rc["absent"])):
        problem(where, "result_class.absent lists the attribute names Python's results class does not have "
                       "(an estimator's result class only)")
    if "fields" in rc and not isinstance(rc["fields"], (list, dict)):
        problem(where, "result_class.fields lists (or maps) the RESULT fields")
    for k, part in enumerate(rc.get("parts", []) if isinstance(rc.get("parts"), list) else []):
        if not isinstance(part, dict) or not set(part) <= {"attribute", "class", "doc", "fields", "note"} \
                or not isinstance(part.get("attribute"), str) or not isinstance(part.get("class"), str):
            problem(where, "result_class.parts[%d] is {\"attribute\", \"class\", \"doc\", \"fields\"}" % k)


def check_wave1_estimator(e, where):
    """Lane wire-gen (docs/plans/WIRE_WAVE1_CONTRACT.md G1 / G2): the wave-1 estimator keys (their cross-estimator
    names are `check_wave1_refs`'s)."""
    if "admit" in e:
        function_ref(e["admit"], where, "admit")
        if not any(isinstance(m, dict) and m.get("admit") == e["admit"] for m in e["methods"]):
            problem(where, "the estimator's admit names the function its admit methods name (C59)")
    if "receivers" in e and (not isinstance(e["receivers"], list)
                             or not all(isinstance(x, str) and re.match(r"^[\w.]+\.\w+$", x) for x in e["receivers"])):
        problem(where, "receivers lists \"<estimator>.<param>\" / \"<estimator>.<method>.<param>\" (C57)")
    if "receivers" in e and e.get("role") != "spec":
        problem(where, "receivers are a spec's (role \"spec\", C57)")
    if "constructs" in e and not isinstance(e["constructs"], str):
        problem(where, "constructs names the estimator this named constructor makes (C56)")
    if "construct_with" in e and not any(isinstance(p, dict) and p.get("type") == "named_arrays"
                                         for p in e["params"]):
        problem(where, "construct_with goes with a named_arrays param (nn3)")
    if "predict_only" in e:
        if e["predict_only"] is not True or any(isinstance(m, dict) and m.get("op") == "FIT" for m in e["methods"]):
            problem(where, "predict_only takes true, on an estimator with no FIT method (misc-a)")
    if "result_class" in e:
        check_result_class(e["result_class"], where, True)
    if "sparse" in e:
        check_sparse_rule(e["sparse"], where)


#: lane w937a: the names whose methods change their estimator in the libraries they come from (PyTorch, scikit-learn): one
#: that neither returns the estimator nor fits it must say in the schema whether it does (`check_changes_state`)
CHANGES_STATE_NAMES = re.compile(
    r"^(fit|fit_transform|fit_predict|partial_fit|load_state\w*|load_weights|load_optimizer_\w+|load_layers|"
    r"load_parameters|load_registry|set|set_\w+|__setitem__|add_\w+|bind_\w+|reset\w*|update\w*|zero_grad|step|step_\w+|"
    r"scheduler_step|train_step\w*|apply_gradient\w*|fold_\w+|shard_gradient\w*|unscale_|close|free|join|leave|"
    r"drain_events|fast_forward)$")


def method_changes_derived(m):
    """Whether the method's own row already says it changes its estimator: a FIT or PARTIAL_FIT, or an answer that is
    the estimator itself (one output or one of several)."""
    return (m.get("op") in ("FIT", "PARTIAL_FIT") or m.get("output") == "self"
            or any(isinstance(o, dict) and o.get("kind") == "self" for o in m.get("outputs") or []))


def method_changes_state(e, m):
    """Lane w937a: whether method `m` changes its estimator, so that what a later call answers depends on it: derived
    (`method_changes_derived`), else its own "changes_state", else its file's (SchemaMethod.changes_state, which
    mojolearn_estimator_method answers as MOJOLEARN_INPUT_CHANGES_STATE). A Session's node of such a method takes the
    state over and answers it (autograd/member_node.mojo). NOT such a method: one that changes an argument (a decoding
    state, the caller's gradients), and a layer's forward and backward, which move what the layer keeps for its next
    backward and nothing a caller names: the Session follows those itself (sequence/rules_layers.mojo
    `member_net_mark`)."""
    if method_changes_derived(m):
        return True
    return m.get("changes_state", (e.get("_changes_state") or {}).get(m.get("name"))) is True


def check_changes_state(e, m, w):
    """The word is true or false, said once, and said for every method whose name says it changes its estimator. Lane w1438:
    a method that changes it under one setting alone says "changes_state_when" in its place, {"param": a parameter of the
    class, "not_in": [the values that leave the estimator as it was]}. The manifest carries it and the verify's generator
    reads it (two tests share no fit under such a setting); the compiled word stays false, because a Session takes over the
    state of every estimator whose method says true, and with one value of the setting nothing is changed."""
    if "changes_state_when" in m:
        when = m["changes_state_when"]
        if (not isinstance(when, dict) or set(when) != {"param", "not_in"} or not isinstance(when["not_in"], list)
                or not when["not_in"] or when["param"] not in {p.get("name") for p in e.get("params") or []}):
            problem(w, "changes_state_when is {\"param\": a parameter of the class, \"not_in\": [values]}")
        elif not all(v is None or isinstance(v, (bool, int, str)) for v in when["not_in"]):
            # lane w1439: the compiled record holds each value as a text the Session compares the state's setting with
            problem(w, "changes_state_when's not_in holds true, false, null, whole numbers or texts")
        if method_changes_state(e, m):
            problem(w, "changes_state_when stands on a method that always changes its estimator")
    if "changes_state" in m and not isinstance(m["changes_state"], bool):
        problem(w, "changes_state is true or false")
    if method_changes_derived(m):
        if "changes_state" in m:
            problem(w, "changes_state is derived: a fit, or a method that answers its estimator, changes it")
    elif ("changes_state" not in m and m.get("name") not in (e.get("_changes_state") or {})
            and CHANGES_STATE_NAMES.match(str(m.get("name")))):
        problem(w, "a method of this name that answers something else than its estimator says whether it changes it: "
                   "\"changes_state\" true or false, on the method or by its name at the top of the file")


def check_file_changes_state(doc, where):
    """A file's "changes_state": {method name: bool}, each a name some method of the file reads it by."""
    given = doc.get("changes_state", {})
    if not isinstance(given, dict) or not all(isinstance(v, bool) for v in given.values()):
        problem(where, "changes_state is {method name: true | false}")
        return {}
    readers = {m.get("name") for e in doc["estimators"] if isinstance(e, dict)
               for m in e.get("methods") or [] if isinstance(m, dict) and "changes_state" not in m
               and not method_changes_derived(m)}
    for name in sorted(set(given) - readers):
        problem(where, "changes_state names %r, which no method of the file reads" % name)
    return given


def check_refused_methods(doc, where):
    """A file's "refused_methods": [{"classes", "names", "why"}] (lane w1107): methods of the reference that classes of
    the file refuse in words, {class: {name: why}}. Each class is one of the file's and has no method of that name, and
    `why` stands in core/refused_methods.mojo, whose words every caller but Python's classes reads."""
    given = doc.get("refused_methods", [])
    if not isinstance(given, list) or not all(
            isinstance(r, dict) and set(r) == {"classes", "names", "why"} and isinstance(r["why"], str) and r["why"]
            and all(isinstance(r[k], list) and r[k] and all(isinstance(n, str) for n in r[k])
                    for k in ("classes", "names")) for r in given):
        problem(where, "refused_methods is [{\"classes\": [...], \"names\": [...], \"why\": \"...\"}]")
        return {}
    served = {e.get("name"): {m.get("name") for m in e.get("methods") or [] if isinstance(m, dict)}
              for e in doc["estimators"] if isinstance(e, dict)}
    words = (SRC / "core" / "refused_methods.mojo").read_text(encoding="utf-8") if given else ""
    out = {}
    for r in given:
        for text in r["names"] + r["classes"] + [r["why"]]:
            if '"%s"' % text not in words:
                problem(where, "refused_methods: core/refused_methods.mojo has not the words %r" % text)
        for name in r["classes"]:
            if name not in served:
                problem(where, "refused_methods names %r, no class of the file" % name)
            for method in r["names"]:
                if method in served.get(name, ()):
                    problem(where, "refused_methods names %s.%s, which the class has" % (name, method))
                out.setdefault(name, {})[method] = r["why"]
    return out


def refused_call(cls, call):
    """Whether a verify call is the judged refusal of a method its class refuses in words (`check_refused_methods`)."""
    return "refusal" in call and call.get("method") in ((cls or {}).get("_refused_methods") or {})


def check_method(e, m, where):
    w = "%s method %s" % (where, m.get("name") if isinstance(m, dict) else m)
    # "fit_inputs_required" (OrderedRMSE's permutation) is a GBDT key: only under a c_pending estimator (spec 1.99)
    if not _keys(m, METHOD_KEYS | ({"fit_inputs_required"} if "c_pending" in e else set()), w):
        return
    check_unknown_text(m, w)  # lane core9
    check_changes_state(e, m, w)
    if "doc" in m:
        check_method_doc(m["doc"], w)
    elif "c_pending" not in m and m.get("python_name", m.get("name")) not in standard_method_names():
        # (2026-12-16) every public method has its own text unless its name has the standard one
        problem(w, "has no doc and %r has no text in adapter_templates/python_template.py METHOD_DOCS: write the "
                "method's \"doc\" (what it does, takes, returns and raises)" % m.get("python_name", m.get("name")))
    if "c_pending" not in m:
        check_value_docs(m, w)
    if "admit" in m and "inputs" not in m:
        # lane wire-gen (C59): an admit method takes no X-shaped input; its data is its array block (C54)
        m["inputs"] = []
    if m.get("op") == "NAMES":
        check_names_method(e, m, w)
        return
    if "names" in m:
        problem(w, "names belongs to an op \"NAMES\" method (get_feature_names_out)")
    check_wave1_method(e, m, w)
    if m.get("op") not in OPS or m.get("fit_output", "PREDICT") not in OPS:
        problem(w, "op %r / fit_output %r: a MEMBER_OP_ suffix (%s) or NAMES" % (m.get("op"), m.get("fit_output"),
                                                                                ", ".join(sorted(OPS))))
    if "score" in m and (m["score"] not in SCORES or m.get("op") != "SCORE"):
        problem(w, "score %r is %s, on an op SCORE method (C25)" % (m["score"], " / ".join(SCORES)))
    if "query" in m and (not _is_int(m["query"]) or m["query"] < 0):
        problem(w, "query is the member's query code (C24)")
    if "query" not in m and m.get("op") in STANDARD_METHOD_NAMES and m.get("name") != STANDARD_METHOD_NAMES[m["op"]]:
        problem(w, "a query-less op %s method is named %s (core/member_host_door.mojo `_standard_method_name` names a "
                "call of it on a class without it so); give another name a query" % (
                    m["op"], STANDARD_METHOD_NAMES[m["op"]]))
    if "c_pending" in m:
        check_text(m["c_pending"], w + " c_pending", e)
    if "output_key" in m and not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", str(m["output_key"])):
        problem(w, "output_key is an identifier")
    if "python_unused" in m and (not isinstance(m["python_unused"], list) or not m["python_unused"]
                                 or not all(isinstance(x, str) and re.match(r"^[A-Za-z_]\w*$", x)
                                            for x in m["python_unused"])):
        problem(w, "python_unused lists the Python argument names the C form leaves out (Python never reads them)")
    # W2-GEN (manifest only): Python's public name and positional keywords (audit-p3-n-mixbayes R2-F, audit-a3-python
    # SN3), the nested dict result (R2-J), the result object (STL's DecomposeResult), the square size rule
    # (audit-new-finance 2)
    if "python_name" in m and (not isinstance(m["python_name"], str)
                               or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", m["python_name"])):
        problem(w, "python_name is the method's Python name (an identifier)")
    own = [q.get("name") for q in m.get("params", []) if isinstance(q, dict)] if isinstance(m.get("params"), list) \
        else []
    # lack-a W1 (lane wire-gen): python_positional may also name the method's INPUTS (Python's order puts a keyword
    # before an input: ARIMA.predict(start, end, exog)) and its python_unused names (Croston.fit(y, X): X never read)
    own += [str(s).split(":")[0] for s in m.get("inputs", []) if isinstance(s, str)]
    own += list(m.get("python_unused", [])) if isinstance(m.get("python_unused"), list) else []
    # (lane parity: an input's Python alias takes a Python position too: _PLS.transform(X, y=None, Y=None, copy=True))
    if "python_idiom" in m and not (isinstance(m["python_idiom"], str) and m["python_idiom"].strip()):
        problem(w, "python_idiom is one sentence: why the method is a Python idiom of the old image, no operation")
    if "python_tuple_property" in m and not (isinstance(m["python_tuple_property"], dict)
                                             and set(m["python_tuple_property"]) == {"count"}
                                             and isinstance(m["python_tuple_property"]["count"], str)):
        problem(w, "python_tuple_property is {\"count\": <the attribute giving the item count>}")
    if "iterated" in m:
        # audit doors-meta H: the window method and the count method are methods of this estimator, the chunk a
        # positive int; the window method takes the method's inputs and the two call keywords start and count
        it = m["iterated"]
        names = [q.get("name") for q in e.get("methods", []) if isinstance(q, dict)]
        if not (isinstance(it, dict) and set(it) == {"window", "total", "chunk"} and it.get("window") in names
                and it.get("total") in names and isinstance(it.get("chunk"), int) and it["chunk"] > 0):
            problem(w, "iterated is {\"window\": <a method>, \"total\": <a method>, \"chunk\": <a positive int>}")
        else:
            wm = [q for q in e["methods"] if isinstance(q, dict) and q.get("name") == it["window"]][0]
            wp = [q.get("name") for q in wm.get("params", []) if isinstance(q, dict)]
            if wp[:2] != ["start", "count"]:
                problem(w, "iterated's window method %r takes start and count first" % it["window"])
            if not wm.get("pairs"):
                # lane thin2-core: a window's splits reach every adapter as (train, test) pairs, cut by the core
                problem(w, "iterated's window method %r states \"pairs\" (the core answers its splits as pairs)"
                        % it["window"])
    if "answer_pair" in m:
        # lane thin4-core (D1 f): {"first": <output>, "dict": [<outputs>]}, every name an output of the method, once
        ap = m["answer_pair"]
        outs_n = [o.get("name") for o in m.get("outputs", []) if isinstance(o, dict)]
        if (not isinstance(ap, dict) or set(ap) != {"first", "dict"} or ap.get("first") not in outs_n
                or not isinstance(ap.get("dict"), list) or not ap["dict"]
                or not all(n in outs_n and n != ap["first"] for n in ap["dict"]) or len(set(ap["dict"])) != len(ap["dict"])):
            problem(w, "answer_pair is {\"first\": <an output>, \"dict\": [<other outputs, once each>]}")
    if "pairs" in m:
        # lane thin2-core (THE PAIRS FORM): [first, second] of outputs [first, first_ends, second, second_ends], int64
        pr = m["pairs"]
        outs = [o.get("name") for o in m.get("outputs") or [] if isinstance(o, dict)]
        if not (isinstance(pr, list) and len(pr) == 2 and all(isinstance(x, str) and x for x in pr)
                and outs == [pr[0], pr[0] + "_ends", pr[1], pr[1] + "_ends"]
                and all(o.get("dtype") == "I64" for o in m["outputs"])):
            problem(w, "pairs is [first, second] of a method whose outputs are [first, first_ends, second, "
                    "second_ends], int64")
    if "python_state_dict" in m:
        sdk = m["python_state_dict"]
        arr_names = [a.get("name") for a in m.get("arrays", []) if isinstance(a, dict)] \
            if isinstance(m.get("arrays"), list) else []
        out_names = [o.get("name") for o in m.get("outputs", []) if isinstance(o, dict)] \
            if isinstance(m.get("outputs"), list) else []
        if not (isinstance(sdk, dict) and set(sdk) == {"text", "arrays"} and isinstance(sdk["text"], str)
                and isinstance(sdk["arrays"], list) and all(isinstance(x, str) for x in sdk["arrays"])
                and (all(x in arr_names for x in sdk["arrays"]) or not arr_names)):
            problem(w, "python_state_dict is {\"text\": <a param or RESULT field>, \"arrays\": [the method's arrays "
                       "or RESULT fields]}")
        del out_names
    if "python_block_keywords" in m:
        bk = m["python_block_keywords"]
        param_names = {q.get("name") for q in m.get("params", []) if isinstance(q, dict)}
        # (genfix round 7, W-NN13's own words: "names not a param UNLESS named by flag / count": Program.fit's
        # targets array keyword and its `targets` flag param share the name; each item may carry its "doc")
        ok = isinstance(bk, list) and bk and all(
            isinstance(i, dict) and set(i) <= {"name", "list", "required", "flag", "count", "doc"}
            and isinstance(i.get("name"), str) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", i["name"])
            and (i["name"] not in param_names or i["name"] in (i.get("flag"), i.get("count")))
            and isinstance(i.get("doc", ""), str)
            and all(i.get(k) is None or i.get(k) in param_names for k in ("flag", "count")) for i in bk)
        arrays_m = m.get("arrays") if isinstance(m.get("arrays"), list) else []
        if not ok or not arrays_m or not (isinstance(arrays_m[-1], dict) and arrays_m[-1].get("variadic")):
            problem(w, "python_block_keywords is [{name, list?, required?, flag?, count?}]: names that are no param, "
                       "flag / count naming a param, on a method whose array block ends with a variadic list")
    # (parity-classic W2: "python_input_alias" {Y: y}, the name of one of the method's OPTIONAL inputs)
    aliases_of = m.get("python_input_alias")
    if "python_input_alias" in m:
        optional_in = [str(s).split(":")[0] for s in m.get("inputs", []) if isinstance(s, str) and str(s).endswith("?")]
        all_in = [str(s).split(":")[0] for s in m.get("inputs", []) if isinstance(s, str)]
        if not isinstance(aliases_of, dict) or not aliases_of or not all(
                isinstance(k, str) and re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k) and v in optional_in
                and k not in all_in for k, v in aliases_of.items()):
            problem(w, "python_input_alias is {<Python's other name>: <one of the method's optional inputs>}")
        else:
            own += list(aliases_of)
    # (lane wire-gen2: lack-b2 W10, nn2a2: a Python argument that is a tuple / dict of the C form's keywords or
    # arrays (python_tuple_keyword's keys, python_dict_keyword), and the method's C54 arrays, are Python positions too)
    if isinstance(m.get("python_tuple_keyword"), dict):
        own += list(m["python_tuple_keyword"])
    if isinstance(m.get("python_dict_keyword"), str):
        own.append(m["python_dict_keyword"])
    own += [a.get("name") for a in m.get("arrays", []) if isinstance(a, dict)] \
        if isinstance(m.get("arrays"), list) else []
    pp = m.get("python_positional")
    if "python_positional" in m and (not isinstance(pp, list) or not pp or not all(x in own for x in pp)
                                     or len(set(pp)) != len(pp)):
        problem(w, "python_positional lists the method's own keyword, input or python_unused names Python takes by "
                   "position, each once")
    if "python_function" in m and (not isinstance(m["python_function"], str)
                                   or not re.match(r"^[a-z_][a-z0-9_]*$", m["python_function"])):
        problem(w, "python_function is the module-level def (taking the estimator first) Python spells this method as")
    for key in ("python_function_module", "python_function_self"):
        if key in m and ("python_function" not in m or not isinstance(m[key], str)
                         or not re.match(r"^[a-z_][a-z0-9_]*(\.[a-z_][a-z0-9_]*)*$", m[key])):
            problem(w, "%s names a module path / argument name, beside a python_function" % key)
    if "python_function_tensor" in m and (m["python_function_tensor"] is not True or "python_function" not in m
                                          or "python_function_self" in m):
        # lane w647: true beside a python_function (and no python_function_self: the receiver is the first argument's
        # session, not an argument of its own)
        problem(w, "python_function_tensor takes true, beside a python_function and without python_function_self")
    if "python_pending" in m and m["python_pending"] is not True:
        problem(w, "python_pending takes true (the Python class has no such method yet)")
    if "input_names" in m:
        names_in = [str(s).split(":")[0] for s in m.get("inputs", []) if isinstance(s, str)]
        ina = m["input_names"]
        ident = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
        if not isinstance(ina, dict) or not ina or not set(ina) <= set(names_in) or not all(
                (isinstance(v, str) and ident.match(v)) or (isinstance(v, list) and v and all(
                    isinstance(x, str) and ident.match(x) for x in v)) for v in ina.values()):
            problem(w, "input_names is {<one of the method's inputs>: Python name or [names]}")
    if "nested_result" in m and m["nested_result"] != "__":
        problem(w, "nested_result is \"__\" (result[a][b] is field \"a__b\")")
    if "result_object" in m:
        ro = m["result_object"]
        attrs = [a.get("name") for a in e.get("attributes", []) if isinstance(a, dict)]
        if (not isinstance(ro, dict) or set(ro) != {"class", "attributes"} or not isinstance(ro.get("class"), str)
                or not isinstance(ro.get("attributes"), list) or not ro["attributes"]
                or not all(x in attrs for x in ro["attributes"])):
            problem(w, "result_object is {\"class\": <Python class>, \"attributes\": [attributes of %s]}" % e.get("name"))
    if "grid_candidates" in m and m["grid_candidates"] not in GRID_CANDIDATES:
        problem(w, "grid_candidates is \"one\" (a candidate's values) or \"list\" (every candidate's)")
    if "answer_kind" in m and (m["answer_kind"] not in ANSWER_KINDS or m.get("op") not in ANSWER_KINDS.get(
            m["answer_kind"], ())):
        problem(w, "answer_kind is %s" % "; ".join("\"%s\" on a %s method" % (k, " / ".join(ops))
                                                  for k, ops in sorted(ANSWER_KINDS.items())))
    if "rows_independent" in m and (m["rows_independent"] is not True or m.get("op") not in (
            "PREDICT", "PREDICT_PROBA", "DECISION", "TRANSFORM", "INVERSE_TRANSFORM", "PREDICT_STD", "SCORE_SAMPLES")):
        # lane core-forms (T1): stated true only, on a per-row call (a fit, a score or a names call has no row answers)
        problem(w, "rows_independent is true, on a PREDICT / PREDICT_PROBA / DECISION / TRANSFORM / INVERSE_TRANSFORM / "
                   "PREDICT_STD / SCORE_SAMPLES method")
    if "positions" in m and (m["positions"] is not True or not isinstance(m.get("output"), str)
                             or not OUTPUT_RE.match(m["output"]) or m["output"].startswith(("F32", "F64"))):
        problem(w, "positions takes true, on a method whose one integer \"output\" holds positions (an \"outputs\" "
                   "entry carries its own)")
    if "output_dtype_from_block" in m and (m["output_dtype_from_block"] is not True
                                           or not isinstance(m.get("output"), str)
                                           or not OUTPUT_RE.match(m["output"])
                                           or not OUTPUT_RE.match(m["output"]).group(2)
                                           or not m["output"].startswith(("F32", "F64"))):
        # lane core-asks (AC-1): a real rows output only (the "outputs" form says "dtype": "entry" itself)
        problem(w, "output_dtype_from_block takes true, on a method whose one floating rows \"output\" is answered in "
                   "the model's own dtype (an \"outputs\" entry says \"dtype\": \"entry\")")
    if "member_dtype" in m and (m["member_dtype"] is not True or not isinstance(m.get("output"), str)
                                or not OUTPUT_RE.match(m["output"]) or not OUTPUT_RE.match(m["output"]).group(2)):
        problem(w, "member_dtype takes true, on a method whose one rows \"output\" is a member's own answer passed on")
    if "size_square" in m and (m["size_square"] is not True or m.get("query") is None):
        problem(w, "size_square takes true, on a query method (its dst is d x d, d its op's OUTPUTS width)")
    if not isinstance(m.get("inputs"), list):
        problem(w, "inputs is a list")
        return
    try:
        method_words(m, None)
    except SchemaError as err:
        problem(w, str(err))
    has_x = any(isinstance(s, str) and s.startswith("X:") for s in m["inputs"])
    # pass 3 (C_LIBRARY_PASS3_SPEC.md 2.6 "X-less calls": NO_X on any method, rows from its keywords): the rule of
    # spec 0.9 stays for the fits only (a fit without X is a forecaster's or a y-only transformer's; lane wire-gen: or
    # a fit whose data is its C54 array block, D2: BatchFeed's batches, a Program's fit; or a C59 admit method)
    if not has_x and "c_pending" not in m and m.get("op") in ("FIT", "PARTIAL_FIT") and "arrays" not in m \
            and "admit" not in m:
        only_y = all(isinstance(s, str) and s.startswith("y:") for s in m["inputs"])
        if not (e.get("role") == "forecaster" or (only_y and e.get("role") == "transformer")) and m["inputs"]:
            problem(w, "a fit without X is a forecaster's or a y-only transformer's (spec 0.9)")
    params = m.get("params", [])
    if not isinstance(params, list):
        problem(w, "params is a list")
        return
    check_method_outputs(e, m, w, params)
    if "available_kept" in m and (m["available_kept"] is not True or "available_when" not in m):
        problem(w, "available_kept is true, beside available_when")
    if "available_text" in m and "available_when" not in m:
        problem(w, "available_text goes with available_when")
    if "available_when" in m:
        # decided once at construction on the finals (pass 3, 2.2: LocalOutlierFactor's novelty; lane R1 D7)
        # (compiled as at the call: Python's available_if reads the attribute when the method is looked up, so any
        # param's final value may decide it)
        start = len(e["_conds"])
        compile_cond(m["available_when"], e, None, "call", w + " available_when")
        # the reader decides it at construction from the named values (C_LIBRARY_PASS3_SPEC.md 9.4): no data exists
        if any(c["op"] in ("SCHEMA_COND_BELOW_ROWS", "SCHEMA_COND_INPUT_Y") for c in e["_conds"][start:]):
            problem(w, "available_when reads the parameters only (below_rows / input read data, which construction "
                       "has not seen)")
    if "available_text" in m:
        # optional: "" -> the reader's "AttributeError: '<Est>' object has no attribute '<method>'" (lane R1 D7)
        check_text(m["available_text"], w + " available_text", e)
    seen = {}
    for j, q in enumerate(params):
        check_param(e, q, j, "%s param %s" % (w, q.get("name") if isinstance(q, dict) else j),
                    {"method": m.get("name"), "params": params, "pending": "c_pending" in e, "admit": "admit" in m})
        # every option word a keyword's packs cover (split32 two, matrix_words its three-word header: lanes M-GP R2-2,
        # AUDIT-P3-M-XDEC G1) is one keyword's (a none_flag_word is not counted: none_flag_bit shares one word)
        words = method_option_words(q)
        for index, kind in sorted(words.items()):
            if index in seen:
                problem(w, "option word %s is packed twice (%s and %s)" % (index, seen[index], kind))
            seen[index] = kind


#: C54's array object keys and values (docs/plans/SCHEMA_READER_SPEC.md; WIRE_WAVE1_CONTRACT.md A4 SchemaArray)
ARRAY_OBJECT_KEYS = {"name", "role", "dtypes", "rank", "optional", "variadic", "same_count_as", "shape", "note", "doc",
                     # lane wire-gen2 (contract A10.1): the array's extents, each a sum of products of integers and
                     # symbols (SchemaArray.shape; the nn3 fill evaluates them over its words)
                     "extents",
                     # lane leftovers-a (rt-classical Q): the reference's words for a wrong rank (SchemaArray.rank_text)
                     "rank_text",
                     # lane integ2 (nn2b2 W1 / W2; manifest only): the construction's held arrays (a held_arrays
                     # param) passed as this array; a nested Python list the adapter flattens
                     "held", "python_nested",
                     # genfix4 (lane mixed-precision2 WIRING 2; manifest only): "held_by": <an estimator param of the
                     # method>: the held arrays of THAT object (GradScaler.step(optimizer, grads): the named optimizer's
                     # params), passed first as "held" passes self's
                     "held_by",
                     # lane w667 (task O; manifest only): "holds": true, the arrays a method ADDS to the held arrays
                     # (an optimizer's add_param_group): a caller's inout variadic list after the method's "held" one,
                     # appended to the adapter's held arrays once the call succeeds (every later "held" block passes
                     # them, in that order)
                     "holds",
                     # lane wire5-gen (leftovers3 W-LO14; manifest only): the dict_arrays param whose array entries
                     # this variadic array carries, each named by its key
                     "dict_of",
                     # genfix (2026-12-07): the method keyword this array is another form of (Tokenizer.encode(text):
                     # bytes through the array "data", a str through the keyword "text"; manifest_array carries it)
                     "form_of",
                     # genfix: an inout array whose non-float32 dtypes the member refuses by name (check_arrays)
                     "member_dtype_check",
                     # (2026-12-16) positions the caller gives in the state's index base (SCVI's gene_list):
                     # SchemaArray.positions, core/member_array_block.mojo `member_array_block_from_base`;
                     # (w408a) such an array that also takes a 0 / 1 mask (SchemaArray.positions_mask)
                     "positions", "positions_mask",
                     # (audit w1090b) the dtypes in which the member reads this input array where it lies on a device
                     # (of a SPARSE array: its parts'), as a function's array says it (gen_function_schema.py
                     # "device_read"): SchemaArray.device_read, the one place a Session and an adapter learn it
                     # (capi/mojolearn_core_capi.mojo `_member_reads_inside`; a merge tree's sparse connectivity)
                     "device_read"}
#: (audit w1090b) the dtypes an estimator's keyword array may be read in on a device: the words a session's tensor holds
ARRAY_DEVICE_READS = ("F32", "I32")
ARRAY_ROLES = {"input": 0, "output": 1, "inout": 2}
#: a C54 array's dtypes as bits of SchemaArray.dtypes (1 << the MOJOLEARN_DTYPE_* code; BOOL is U8's bit; "SPARSE"
#: the bit 1 << 16: a mojolearn_sparse descriptor entry, WIRE_WAVE1_CONTRACT.md A3.1c / A7)
ARRAY_DTYPE_BITS = {"F32": 1 << 0, "F64": 1 << 1, "I32": 1 << 2, "I64": 1 << 3, "U8": 1 << 4, "BOOL": 1 << 4,
                    "F16": 1 << 6, "BF16": 1 << 7, "U32": 1 << 9, "I8": 1 << 10, "SPARSE": 1 << 16,
                    # lane w897: complex arrays of the caller's own in a session's call (Session.function)
                    "C64": 1 << 11, "C128": 1 << 12,
                    # genfix (2026-12-07): TEXT (MOJOLEARN_DTYPE_TEXT 5) for an array of labels the core codes itself: a
                    # recurrent classifier's validation_data y_val (core/member_host_door.mojo `_sequence_yval_codes`,
                    # "any numeric or TEXT dtype", wire-core3 W-SEQ-YVAL; sequence.json)
                    "TEXT": 1 << 5}
#: C60 (lane sparse W.1): a method's / an estimator's "sparse" rule and its codes (core/member_schema_types.mojo
#: SCHEMA_SPARSE_*); "output" "csr" is WIRE_WAVE1_CONTRACT.md A3.6's (a sparse RESULT: SCHEMA_SPARSE_OUTPUT_CSR 2)
SPARSE_KEYS = {"rule", "form", "when", "sorted", "output", "note"}
SPARSE_RULES = {"refuse": 0, "kernel": 1, "kernel_or_densify": 2, "densify": 3, "kernel_or_refuse": 4}
SPARSE_FORMS = {"descriptor": 0, "block": 1, "nb": 2, "coo": 3}
SPARSE_HOOKS = {"decomp_fit": 1, "decomp_query": 2, "nb": 3, "spectral": 4}
SPARSE_OUTPUTS = {"dense": 0, "same": 1, "csr": 2}


def check_sparse_rule(spec, w):
    """C60 (lane sparse W.1): {"rule", "form" (default descriptor), "when" (required exactly for kernel_or_densify /
    kernel_or_refuse, refused otherwise), "sorted" (default false), "output" (default dense)}."""
    if not _keys(spec, SPARSE_KEYS, w + " sparse"):
        return
    rule = spec.get("rule")
    if rule not in SPARSE_RULES:
        problem(w, "sparse rule %r (%s)" % (rule, " | ".join(SPARSE_RULES)))
    if spec.get("form", "descriptor") not in SPARSE_FORMS:
        problem(w, "sparse form %r (%s)" % (spec.get("form"), " | ".join(SPARSE_FORMS)))
    if (rule in ("kernel_or_densify", "kernel_or_refuse")) != ("when" in spec):
        problem(w, "sparse \"when\" is given exactly for kernel_or_densify / kernel_or_refuse")
    if "when" in spec and spec["when"] not in SPARSE_HOOKS:
        problem(w, "sparse when %r (%s)" % (spec["when"], " | ".join(SPARSE_HOOKS)))
    if "sorted" in spec and not isinstance(spec["sorted"], bool):
        problem(w, "sparse sorted is true / false")
    if spec.get("output", "dense") not in SPARSE_OUTPUTS:
        problem(w, "sparse output %r (%s)" % (spec.get("output"), " | ".join(SPARSE_OUTPUTS)))


def sparse_rule_of(e, m):
    """The C60 rule that applies to method m (its own "sparse", else the estimator's for a method with an F32 / F64 X
    input), or None."""
    if "sparse" in m:
        return m["sparse"]
    xs = [s for s in m.get("inputs", []) if isinstance(s, str) and re.match(r"^X:(F32|F64)\[", s)]
    return e.get("sparse") if xs else None


def check_arrays(e, m, w):
    """C54: a method's array block, `"arrays": [{name, role, dtypes, rank, optional, variadic, same_count_as,
    shape}]`, with `"named": true` (the caller names them) and `"unknown_text"` (the refusal of an unknown name)."""
    arrays = m.get("arrays")
    if not isinstance(arrays, list):
        problem(w, "arrays is a list of {name, role, dtypes, rank, optional, variadic, same_count_as, shape} (C54)")
        return
    names = [a.get("name") for a in arrays if isinstance(a, dict)]
    variadic = 0
    for k, a in enumerate(arrays):
        wa = "%s arrays[%d]" % (w, k)
        if not _keys(a, ARRAY_OBJECT_KEYS, wa):
            continue
        if not isinstance(a.get("name"), str) or not re.match(r"^[A-Za-z_][\w.]*$", a["name"]) \
                or names.count(a["name"]) > 1:
            problem(wa, "name is the Python parameter's name, once per method")
        if a.get("role", "input") not in ARRAY_ROLES:
            problem(wa, "role %r (%s)" % (a.get("role"), " | ".join(ARRAY_ROLES)))
        dtypes = a.get("dtypes", ["F32"])
        if not isinstance(dtypes, list) or not dtypes or not all(d in ARRAY_DTYPE_BITS for d in dtypes):
            problem(wa, "dtypes lists %s" % " ".join(sorted(ARRAY_DTYPE_BITS)))
        rank = a.get("rank", [0, 8])
        if not ((_is_int(rank) and 0 <= rank <= 8) or (isinstance(rank, list) and len(rank) == 2
                                                         and all(_is_int(x) for x in rank) and 0 <= rank[0] <= rank[1] <= 8)):
            problem(wa, "rank is an int 0 .. 8 or [min, max]")
        for key in ("optional", "variadic"):
            if key in a and not isinstance(a[key], bool):
                problem(wa, "%s is true / false" % key)
        if "held_by" in a:
            # genfix4 (lane mixed-precision2 WIRING 2): the held arrays of another object, named by an estimator param
            # of this method (torch's scaler.step(optimizer): the optimizer's own params); as narrow as "held": an
            # inout variadic list, the method's first array, never with "held"
            est = [q.get("name") for q in m.get("params", []) if isinstance(q, dict) and q.get("type") == "estimator"]
            if (a["held_by"] not in est or a.get("held") or a.get("role") != "inout" or a.get("variadic") is not True
                    or k != 0):
                problem(wa, "held_by names an \"estimator\" param of the method whose held arrays this first, inout, "
                            "variadic array is (not with \"held\")")
        if "holds" in a and (a["holds"] is not True or a.get("held") or "held_by" in a or a.get("role") != "inout"
                             or a.get("variadic") is not True or k != len(arrays) - 1
                             or not any(isinstance(b, dict) and b.get("held") for b in arrays[:k])):
            # lane w667 (task O): the arrays an optimizer's add_param_group adds to its held ones
            problem(wa, "holds takes true, on the method's last array, an inout variadic list after its \"held\" one "
                        "(the arrays the adapter adds to its held arrays after the call)")
        if a.get("variadic") and not a.get("held") and "held_by" not in a:
            # (genfix 2026-12-07: a "held" list is the adapter's leading block, the arrays it keeps from construction
            # (nn2b2 W1: an optimizer's params), not Python's *args: it is neither counted nor placed last)
            variadic += 1
            if k != len(arrays) - 1:
                problem(wa, "a variadic array list is the method's last (Python's *args)")
        if "member_dtype_check" in a and (a["member_dtype_check"] is not True or a.get("role") != "inout"):
            problem(wa, "member_dtype_check takes true, on an inout array")
        if a.get("role") == "inout" and dtypes != ["F32"] and not a.get("member_dtype_check"):
            # (genfix 2026-12-07: "member_dtype_check": the member refuses every dtype but float32 in the door's words
            # before it writes anything (training/optim_member.mojo `_check_f32`: float16 "MIXED PRECISION IS NOT
            # COVERED"), so the other dtypes are listed only to reach those words; nothing is cast or written back)
            problem(wa, "an inout array is float32 (the core writes it back without a cast); \"member_dtype_check\": "
                        "true when the member refuses the others in the door's words")
        if "form_of" in a and a["form_of"] not in [q.get("name") for q in m.get("params", []) if isinstance(q, dict)]:
            problem(wa, "form_of names the method keyword this array is another form of (genfix)")
        if "same_count_as" in a and a["same_count_as"] not in names:
            problem(wa, "same_count_as names another array of the method")
        if "positions" in a and (a["positions"] is not True or a.get("role", "input") != "input" or a.get("variadic")
                                 or m.get("named") or not set(a.get("dtypes") or []) & {"I32", "I64"}):
            # (2026-12-16) an input array, not a list, that takes int32 / int64 positions (other dtypes it takes, a
            # U8 mask, pass as given; a 1-based caller's float positions are refused in words by the core)
            problem(wa, "positions takes true, on an input array (not variadic) that takes I32 or I64 positions")
        if "positions_mask" in a and (a["positions_mask"] is not True or a.get("positions") is not True
                                      or not set(a.get("dtypes") or []) & {"U8", "BOOL"}):
            # (w408a) the U8 / BOOL form of a positions array is a 0 / 1 mask, passed as given in every base; without
            # this key a 1-based caller's U8 is refused (it would else go unshifted)
            problem(wa, "positions_mask takes true, on a positions array that also takes a U8 / BOOL mask")
        if "device_read" in a:
            # (audit w1090b) an input array, not a list; a dense one in dtypes it takes, a SPARSE one's parts in any
            reads = a["device_read"]
            dense = [d for d in a.get("dtypes", ["F32"]) if d != "SPARSE"]
            if (not isinstance(reads, list) or not reads or len(set(reads)) != len(reads)
                    or not all(d in ARRAY_DEVICE_READS for d in reads) or a.get("role", "input") != "input"
                    or a.get("variadic") or (dense and not set(reads) <= set(dense))):
                problem(wa, "device_read lists %s, once each, on an input array (not variadic) that takes them (a "
                            "SPARSE array: the dtypes of its parts)" % " ".join(ARRAY_DEVICE_READS))
        if "extents" in a and (not isinstance(a["extents"], list) or not all(
                isinstance(x, str) and re.match(r"^[A-Za-z0-9_]+([*+][A-Za-z0-9_]+)*$", x) for x in a["extents"])):
            problem(wa, "extents lists the array's extents, each a sum of products of integers and symbols")
        shape = a.get("shape")
        # genfix (2026-12-07): "rows_of:X" may also name the method's own X INPUT (SCVI.fit(X, batch=, labels=): the
        # codes have X's rows; nn_scvi.json), table shape_of -2 (SchemaArray: the call's X); "like:" stays an array's
        x_input = any(isinstance(s, str) and s.startswith("X:") for s in m.get("inputs", []))
        if shape is not None and not (isinstance(shape, str) and re.match(r"^(rows_of|like):", shape)
                                      and (shape.split(":", 1)[1] in names
                                           or (shape == "rows_of:X" and x_input and "X" not in names))):
            problem(wa, "shape is \"rows_of:<array>\" / \"like:<array>\" (\"rows_of:X\": the method's X input)")
    if variadic > 1:
        problem(w, "at most one variadic array list per method")
    if "named" in m and not isinstance(m["named"], bool):
        problem(w, "named is true / false (the caller names the arrays, C54)")
    if "unknown_text" in m and arrays_text(m):
        check_text(m["unknown_text"], w + " unknown_text", e)


def check_wave1_method(e, m, w):
    """Lane wire-gen (docs/plans/WIRE_WAVE1_CONTRACT.md G1 / G2): the wave-1 method keys. C59 "admit" (the same
    function for every admit method of the estimator, and the estimator's "admit"); C54 "arrays" / "named" /
    "unknown_text"; C60 "sparse"; the manifest-only Python forms."""
    if "admit" in m:
        ref = function_ref(m["admit"], w, "admit")
        if ref is not None and e.get("admit") not in (None, m["admit"]):
            problem(w, "admit %r: every admit method of %s names the estimator's admit %r (C59: one dispatch per "
                       "family)" % (m["admit"], e.get("name"), e.get("admit")))
        for key in ("output", "fit_output", "score", "size_as", "second_in_weights"):
            if key in m:
                problem(w, "an admit method (C59) has no %s: its outputs are C55 \"outputs\"" % key)
        if m.get("inputs"):
            problem(w, "an admit method (C59) takes no X-shaped input: its data is its \"arrays\" block")
    if "arrays" in m:
        check_arrays(e, m, w)
    elif "named" in m or ("unknown_text" in m and "{key}" not in str(m["unknown_text"])):
        problem(w, "named / unknown_text go with arrays (C54)")
    if "sparse" in m:
        check_sparse_rule(m["sparse"], w)
        if not any(isinstance(s, str) and s.startswith("X:") for s in m.get("inputs", [])):
            problem(w, "sparse is the rule of a method taking X (C60)")
    for key in ("python_required", "none_positional"):
        if key in m and (not isinstance(m[key], list) or not m[key]
                         or not all(isinstance(x, str) and re.match(r"^[A-Za-z_]\w*$", x) for x in m[key])):
            problem(w, "%s lists Python argument names" % key)
    ins = {str(s).split(":")[0]: s for s in m.get("inputs", []) if isinstance(s, str)}
    for name in m.get("none_positional", []) if isinstance(m.get("none_positional"), list) else []:
        if name not in ins or not ins[name].endswith("?"):
            problem(w, "none_positional names an OPTIONAL input (\"X:...?\") Python takes by position with no "
                       "default (misc-b W3)")
    for key in ("python_no_y", "dict_keywords"):
        if key in m and m[key] is not True:
            problem(w, "%s takes true" % key)
    if "csr_answer" in m and (m["csr_answer"] is not True or not isinstance(m.get("output"), str)
                              or not OUTPUT_RE.match(m["output"]) or not OUTPUT_RE.match(m["output"]).group(2)
                              or ("X" not in ins and "y" not in ins) or "sparse" in m):
        problem(w, "csr_answer takes true, on a method of X or y whose one rows \"output\" the model's settings may make a "
                   "CSR matrix (a method whose sparse X alone does says \"sparse\")")
    if m.get("op") in ("FIT", "PARTIAL_FIT") and str(ins.get("y", "")).startswith("y:I32codes"):
        # (lane w1087: labels given to such a fit could only be refused at run time)
        problem(w, "a fit's class codes are \"y:labels[...]\": the core encodes the labels a caller gives (y:I32codes is a "
                   "score's or an inverse_transform's)")
    if "python_flags" in m:
        pf = m["python_flags"]
        others = [x.get("name") for x in e.get("methods", []) if isinstance(x, dict)]
        if not isinstance(pf, dict) or not set(pf) <= {"flags", "exclusive", "note"} \
                or not isinstance(pf.get("flags"), list) or not pf["flags"] \
                or not all(isinstance(f, dict) and set(f) <= {"name", "method", "returns"}
                           and isinstance(f.get("name"), str) and f.get("method") in others
                           and isinstance(f.get("returns", []), list) for f in pf["flags"]):
            problem(w, "python_flags is {\"flags\": [{\"name\": <flag keyword>, \"method\": <a method of %s>, "
                       "\"returns\": [output names in Python's order]}], \"exclusive\": <text>} (lack-a W2)" % e.get("name"))
        elif "exclusive" in pf:
            check_text(pf["exclusive"], w + " python_flags.exclusive", e)
    if "x_dtype" in m and (m["x_dtype"] not in ("U8", "I64") or not str(ins.get("X", "")).startswith("X:given")):
        problem(w, "x_dtype is U8 / I64, on a method whose X is \"X:given[...]\" (lm1 G4)")
    if "ragged" in m and (m["ragged"] != {"X": "y"} or "y" not in ins):
        problem(w, "ragged is {\"X\": \"y\"}: X the items back to back, y their lengths (lm1 G4)")
    if "core_answer" in m and not (isinstance(m["core_answer"], str) and re.match(r"^[a-z_]\w*$", m["core_answer"])):
        problem(w, "core_answer is the core function answering the method (documentation)")
    # (genfix round 7: also the dict argument of a NAMED array block, "named": true: python_template.dict_argument
    # names it from this key (MoEBlock.load_state_dict(sd), CausalLM.resume_generation(checkpoint)), else state_dict)
    if "python_dict_keyword" in m and (not isinstance(m["python_dict_keyword"], str)
                                       or not (m.get("dict_keywords") or m.get("named") is True)):
        problem(w, "python_dict_keyword (the Python argument holding the dict) goes with dict_keywords or a named "
                   "array block")
    if "python_dict_settings" in m and (not isinstance(m["python_dict_settings"], str)
                                        or not m.get("dict_keywords") or "python_dict_keyword" not in m):
        problem(w, "python_dict_settings (the dict entry holding the constructor's settings) goes with dict_keywords "
                   "and python_dict_keyword (lane parity29)")
    if "python_tuple_keyword" in m:
        pt = m["python_tuple_keyword"]
        # (lane wire-gen2, nn2a2: a tuple's items may be the method's C54 arrays too: fit(graph=(graph, weight)))
        own = [q.get("name") for q in m.get("params", []) if isinstance(q, dict)] + \
            [a.get("name") for a in m.get("arrays", []) if isinstance(a, dict)]
        if not isinstance(pt, dict) or not all(isinstance(v, list) and v and all(x in own for x in v)
                                               for v in pt.values()):
            problem(w, "python_tuple_keyword is {<Python argument>: [the keywords its tuple items are]}")
    # (2026-12-16, lane w407a: "list" / "lists" / "bytes_list", Python's list of a tokenizer's ids, of a batch's id
    # lists cut by the counts output, of pretokenize's pieces cut at the RESULT's offsets, as 0.9.0 answered them)
    # (lane w600, S1: "module_values" / "module_items", Sequential.parameters / named_parameters: the model's own
    # parameters, which an optimizer binds to (python_capi `_ModuleParameters`), iterated as the fields' values / pairs)
    # (lane w677, S6: "incompatible_keys", Sequential.load_state_dict: PyTorch's NamedTuple (missing_keys,
    # unexpected_keys) of the method's two TEXT outputs, each a list of str)
    if "python_result" in m and m["python_result"] not in ("dict", "iter_values", "iter_items", "flat_dict",
                                                              "names_dict", "names_values", "names_items",
                                                              "list", "lists", "bytes_list", "text_list",
                                                              "module_values", "module_items", "incompatible_keys",
                                                              "bunch"):
        # (lane w707a: "bunch", cost_complexity_pruning_path's answer: scikit-learn's Bunch, a dict of the outputs whose
        # keys are attributes too)
        # (lane wire-gen2, nn2a2: Sequential.parameters / named_parameters: the fields' values / (name, value) pairs)
        # (lane integ2, nn2b2 W2: "flat_dict", the fields' dotted names nested back into Python's dict: a torch
        # optimizer's state_dict, rank-1 fields lists, betas / scalars tuples, a dict's leaves numbered ".k")
        problem(w, "python_result is \"dict\" (the RESULT's fields as Python's dict), \"flat_dict\" (dotted names "
                   "nested), \"iter_values\" or \"iter_items\" (an iterator of the fields' values / (name, value) "
                   "pairs), or \"names_dict\" / \"names_values\" / \"names_items\" (the same three forms in the order "
                   "the RESULT's TEXT names field gives), \"list\" / \"lists\" / \"bytes_list\" (ids, id lists cut by "
                   "the counts output, pieces cut at the offsets field), \"text_list\" (the U8 output cut by the "
                   "lengths output, each piece one UTF-8 text), \"module_values\" / \"module_items\" (a model's own "
                   "parameters, which an optimizer binds to, iterated as the fields' read-only values / pairs) or "
                   "\"incompatible_keys\" (two TEXT outputs as PyTorch's (missing_keys, unexpected_keys) NamedTuple) or "
                   "\"bunch\" (the RESULT's fields as a dict whose keys are attributes too, scikit-learn's Bunch)")
    if m.get("python_result") == "incompatible_keys" and [o.get("dtype") for o in m.get("outputs", [])] != ["TEXT",
                                                                                                          "TEXT"]:
        problem(w, "python_result \"incompatible_keys\" reads two TEXT outputs (missing_keys, unexpected_keys)")
    # lane integ2 (nn2b2 W2; manifest only): a method Python does not offer (the adapter calls it itself: bind_params,
    # an ImportedProgram's io), the attributes built from its JSON output, a property that `del` resets (the setter
    # called with None)
    if "python_hidden" in m and m["python_hidden"] is not True:
        problem(w, "python_hidden takes true (the adapter calls it; Python offers no such method)")
    if "calls_functions" in m and (m["calls_functions"] is not True or "admit" not in m):
        problem(w, "calls_functions takes true, on an admit method (the library's functions in a session)")
    if "python_group_arrays" in m and not (
            any(isinstance(q, dict) and q.get("name") == m["python_group_arrays"] and q.get("python_dict_lift")
                for q in m.get("params") or ())
            and any(isinstance(a, dict) and a.get("holds") for a in m.get("arrays") or ())):
        # lane w667 (task O): Python's add_param_group(param_group): the dict's 'params' are the "holds" arrays
        problem(w, "python_group_arrays names a python_dict_lift param of the method, beside a \"holds\" array (the "
                   "Python dict's 'params' are those arrays)")
    if "python_attributes_from" in m and (not m.get("python_hidden") or not isinstance(m["python_attributes_from"], list)
                                          or not all(isinstance(x, str) for x in m["python_attributes_from"])):
        problem(w, "python_attributes_from lists the Python attributes a hidden method's JSON output builds")
    if "python_layout_attributes" in m:
        # audit w683a: {attribute: [rows output, names output]}: each an output of this offered method, the rows I64
        # data, the names TEXT data
        pla, outs = m["python_layout_attributes"], {o.get("name"): o for o in m.get("outputs") or []}
        if m.get("python_hidden") or not isinstance(pla, dict) or not pla or not all(
                isinstance(a, str) and a.isidentifier() and isinstance(pair, list) and len(pair) == 2
                and (outs.get(pair[0]) or {}).get("dtype") == "I64" and (outs.get(pair[1]) or {}).get("dtype") == "TEXT"
                for a, pair in pla.items()):
            problem(w, "python_layout_attributes maps each Python attribute to [an I64 rows output, a TEXT names "
                       "output] of this offered method")
    if "python_property" in m and (m["python_property"] is not True or m.get("params") or m.get("inputs")
                                   or m.get("arrays") or "admit" in m):
        # genfix3: Python reads it as `obj.<name>` (no call), so the method takes nothing
        problem(w, "python_property takes true, on a method with no params, inputs or arrays (Python's read-only "
                   "property of its name)")
    if "python_property_deleter" in m and (m["python_property_deleter"] is not True
                                           or "python_property_setter" not in m):
        problem(w, "python_property_deleter takes true, beside python_property_setter (del calls it with None)")
    # lane wire-gen2 (nn-graph W5): the method behind a Python property / attribute assignment
    own_params = [q.get("name") for q in m.get("params", []) if isinstance(q, dict) and not q.get("python_hidden")]
    own_arrays = [a.get("name") for a in m.get("arrays", []) if isinstance(a, dict)] \
        if isinstance(m.get("arrays"), list) else []
    # (genfix round 3: a python_hidden keyword is not a Python argument; a named array block (`"named": true`, no
    # listed array: set_state's state.<i> buffers) is the one value assigned)
    one_value = len(own_params) + len(own_arrays) + (1 if m.get("named") and not own_arrays else 0)
    if "python_property_setter" in m and (not isinstance(m["python_property_setter"], str) or one_value != 1):
        problem(w, "python_property_setter names the Python property this one-argument method sets")
    if "python_attribute_setters" in m:
        ps = m["python_attribute_setters"]
        if not isinstance(ps, list) or not ps or not all(isinstance(x, str) and (x in own_params or x in own_arrays)
                                                         for x in ps):
            problem(w, "python_attribute_setters lists the method's arguments Python assigns as attributes")
    if "python_answer" in m:
        pa = m["python_answer"]
        if (not isinstance(pa, dict) or pa.get("form") not in PYTHON_ANSWERS
                or "lengths" in pa or "shape" in pa or "key" in pa
                or ("values" in pa and pa.get("form") not in ("dict_of", "attribute", "node", "nodes", "steps"))
                # lane old-python-core r2 F3: "steps" names its two outputs (index, values) and its three params
                # (start, count, depth); nothing else
                or (pa.get("form") == "steps" and (
                    set(pa) != {"form", "values", "index", "start", "count", "depth"}
                    or not {pa.get("values"), pa.get("index")} <= {o.get("name") for o in m.get("outputs", [])
                                                                   if isinstance(o, dict)}
                    or not {pa.get("start"), pa.get("count"), pa.get("depth")} <= {
                        q.get("name") for q in m.get("params", []) if isinstance(q, dict)}))
                or (pa.get("form") != "steps" and set(pa) & {"index", "start", "count", "depth"})
                or ((pa.get("form") == "with_attributes") != ("attributes" in pa and "when_setting" in pa))
                or (pa.get("form") != "with_attributes" and set(pa) & {"attributes", "when_setting"})
                or (pa.get("form") == "with_attributes" and (
                    set(pa) != {"form", "attributes", "when_setting"}
                    or not isinstance(pa["attributes"], list) or not pa["attributes"]
                    or not set(pa["attributes"]) <= {a.get("name") for a in e.get("attributes", [])
                                                     if isinstance(a, dict)}
                    or pa["when_setting"] not in [p.get("name") for p in e.get("params", []) if isinstance(p, dict)]))
                or (pa.get("form") in ("node", "nodes") and (pa.get("values") not in [
                    o.get("name") for o in m.get("outputs", []) if isinstance(o, dict)] or "path" not in [
                    o.get("name") for o in m.get("outputs", []) if isinstance(o, dict)]))
                or (pa.get("form") == "attribute" and pa.get("values") not in
                    [a.get("name") for a in e.get("attributes", []) + e.get("params", []) if isinstance(a, dict)])
                or ("params_as" in pa and (pa.get("form") != "dict_of" or not isinstance(pa["params_as"], str)))
                or ("when_param" in pa and pa["when_param"] not in
                    [q.get("name") for q in m.get("params", []) if isinstance(q, dict)])
                or ("keyed" in pa and (pa.get("form") != "dict_of" or not isinstance(pa["keyed"], dict)
                                       or set(pa["keyed"]) != {"output", "keys"}))
                # (lane thin4-core D1 f: "order" is gone: the schedules' config() answers kind and device as the
                # core's own outputs ("given"), in the outputs' order)
                # (lane runtime-decisions: python_answer's "none_negative" is gone: the output's own "none_negative",
                # answered as None by the core)
                # (lane thin4-core D1 f: "shaped" with its "shape" and "key" is gone: an output's "shape_block", the
                # X forms and the method's "answer_pair" are the core's)
                or not set(pa) <= {"form", "values", "params_as", "when_param", "keyed",
                                   "index", "start", "count", "depth", "attributes", "when_setting"}):
            problem(w, "python_answer is {\"form\": self | none | dict_of | list | namespace} or {\"form\": \"steps\", "
                       "\"values\": <output>, \"index\": <output>, \"start\": <param>, \"count\": <param>, "
                       "\"depth\": <param>} or {\"form\": \"with_attributes\", \"attributes\": [<fitted attributes>], "
                       "\"when_setting\": <constructor param>}")
    for key in ("x_vector_row", "x_vector_column", "x_any_rank", "x_lead_rows"):
        if key in m and (m[key] is not True or not any(isinstance(s, str) and s.startswith("X:")
                                                         for s in m.get("inputs", []))
                         or sum(1 for f in ("x_vector_row", "x_vector_column", "x_any_rank", "x_lead_rows")
                                if f in m) > 1):
            # (lane thin4-core: one x form per method: SchemaMethod.x_vector holds one)
            problem(w, "%s takes true, on a method taking X (one x form per method)" % key)
    if "x_field_axes" in m and (m["x_field_axes"] not in (2, 3) or isinstance(m["x_field_axes"], bool)
                                or not any(isinstance(s, str) and s.startswith("X:") for s in m.get("inputs", []))
                                or any(f in m for f in ("x_vector_row", "x_vector_column", "x_any_rank",
                                                        "x_lead_rows", "x_rank4"))):
        # lane fix-convc-audit: one x form per method (SchemaMethod.x_vector holds it)
        problem(w, "x_field_axes is 2 or 3, on a method taking X with no other x form")
    if "field_block" in m and (not isinstance(m["field_block"], str) or "x_field_axes" not in m):
        problem(w, "field_block names an export block (\"FAMILY+2\"), on a method with x_field_axes")
    if "x_not_features" in m and (m["x_not_features"] is not True or m.get("op") == "FIT" or not any(
            isinstance(s, str) and s.startswith("X:") for s in m.get("inputs", []))):
        # lane core8: a non-fit method taking X whose X is not in the fitted feature space
        problem(w, "x_not_features takes true, on a method other than a fit that takes X")
    if "fit_keywords_of" in m:
        fk = m["fit_keywords_of"]
        est_params = {p.get("name"): p for p in e.get("params", []) if isinstance(p, dict)}
        named_list = est_params.get(fk, {}).get("type") == "estimator_list" and est_params[fk].get("named") is True
        if (m.get("op") != "FIT" or fk not in est_params or "admit" in m
                or not (est_params[fk].get("type") == "estimator" or named_list)):
            problem(w, "fit_keywords_of names an estimator param of the estimator, or its named estimator list "
                       "(Pipeline's steps: stepname__sample_weight), on a FIT method")
    if "staged_by" in m:
        # lane runtime-decisions (was wiring-core's "python_rank3", parity-main G17 W4 / G19 W4): the rows x (s * o)
        # answer the core presents as (rows, s, o) (SCHEMA_SHAPE_FORM_STAGES), s the named param's value or the count
        st = m["staged_by"]
        names = [p.get("name") for p in e.get("params", []) if isinstance(p, dict)]
        if (not isinstance(st, dict) or len(st) != 1 or not (
                (isinstance(st.get("param"), str) and st["param"] in names)
                or (_is_int(st.get("count")) and 1 <= st["count"] <= 0xFFFF))):
            problem(w, "staged_by is {\"param\": <a param of the estimator>} or {\"count\": <1 .. 65535>}")
    if "split_by_attribute" in m:
        # lane adapter-split-key (ONE path, audit adapter-split-key): the method's (n, sum k_j) rows answer is cut by
        # columns into one (n, k_j) array per output, k_j the values of the fitted integer vector attribute the key
        # names (a block attribute the core answers as int64 1 x t: MultiOutputClassifier's and the k-NN classifiers'
        # n_classes_per_output_). The attribute read as Python's None (MOJOLEARN_DTYPE_NONE: a k-NN classifier fitted on
        # one output) leaves the answer whole. Every adapter applies it mechanically, with one sizing read of the
        # attribute per call (the one read a one-output fit pays) and one copy of its t values: offsets from those
        # counts, views where the language has them, and a refusal in words when the counts do not sum to the answer's
        # columns
        sb = m["split_by_attribute"]
        by_name = {a.get("name"): a for a in e.get("attributes", []) if isinstance(a, dict)}
        a = by_name.get(sb) if isinstance(sb, str) else None
        out_shape = OUTPUT_RE.match(m["output"]) if isinstance(m.get("output"), str) else None
        if (a is None or a.get("result") or a.get("labels") or a.get("dtype") not in ("I64", "I32")
                or not re.match(r"^\[[a-z0-9_]+\]$", a.get("shape") or "")
                or out_shape is None or not out_shape.group(2) or len(out_shape.group(2).split(",")) != 2):
            problem(w, "split_by_attribute names an I64 / I32 vector attribute of the estimator (not a RESULT) whose "
                       "values are the per-output column counts, on a method answering a [n,k] matrix")
    if "python_returns" in m and not isinstance(m["python_returns"], list) and m["python_returns"] != "tuple":
        # (lane wire-gen2, nn2a2: "tuple" = every output in the outputs' order, as a tuple)
        problem(w, "python_returns lists Python's tuple order of the outputs (nested lists for nested tuples), or is "
                   "\"tuple\" (the outputs' order)")
    if "varargs" in m:
        # lane wire-gen2 (nn2a2; manifest only): Python takes this keyword as *args (Sequential.parallel(*branches));
        # lane w664: the key's language-neutral name (was "python_star"), read on a method by Python's template only
        if m["varargs"] not in [q.get("name") for q in m.get("params", []) if isinstance(q, dict)]:
            problem(w, "varargs names the method keyword Python takes as *args")
    for key in ("python_ragged", "python_ragged_output"):
        if key in m and not isinstance(m[key], dict):
            problem(w, "%s is an object naming the ragged layout's arrays" % key)


def check_names_method(e, m, w):
    """Decision (a) (W1C-CORE's names form): {"name": "get_feature_names_out", "op": "NAMES", "inputs": [],
    "names": {"attribute": <an attribute of the estimator>, "axis": 0 | 1, "prefix": "<text>" (optional; "" the
    estimator's name lower-cased)}, "params": [input_features]}: no member call, no output / outputs / query (the
    core answers ONE TEXT field "names" in a RESULT: `<prefix><i>` for i below the attribute's shape[axis], a scalar
    attribute's value itself); its one keyword is input_features (checked against n_features_in_ /
    feature_names_in_, never used: bindings/feature_names_pack.mojo `_prefixed`)."""
    for key in ("output", "outputs", "query", "fit_output", "score", "size_as", "available_when", "second_in_weights"):
        if key in m:
            problem(w, "a NAMES method has no %s (the core builds its one TEXT field \"names\")" % key)
    if m.get("inputs") != []:
        problem(w, "a NAMES method takes no input (\"inputs\": [])")
    spec = m.get("names")
    attributes = [a.get("name") for a in e.get("attributes", []) if isinstance(a, dict)]
    # lane wire-gen2 (lack-a2 W11): a kind that reads the member's own blocks (stacking, keep_indicator) may name no
    # attribute
    no_attr_ok = isinstance(spec, dict) and spec.get("kind") in NAMES_KINDS_NO_ATTRIBUTE and "attribute" not in spec
    if not isinstance(spec, dict) or not _keys(spec, METHOD_NAMES_KEYS, w + " names") \
            or (spec.get("attribute") not in attributes and not no_attr_ok) or spec.get("axis", 0) not in (0, 1, "one") \
            or not isinstance(spec.get("prefix", ""), str):
        problem(w, "names is {\"attribute\": an attribute of %s, \"axis\": 0 | 1, \"prefix\": text (optional)}"
                % e.get("name"))
    elif isinstance(spec, dict):
        # lane wire-gen (G0: ONE names rule): "kind" (lack-b's numbers, lack-a's rules folded in), "block" (an export
        # block the rule reads, lack-b2), "word" (a NEW word the rule reads), "unfitted" (answered before any fit)
        if spec.get("kind", "prefixed") not in NAMES_KINDS:
            problem(w, "names kind %r (%s)" % (spec.get("kind"), " | ".join(NAMES_KINDS)))
        if "block" in spec:
            try:
                _block_number(spec["block"], None)
            except SchemaError as err:
                problem(w, str(err))
        if "word" in spec and (not _is_int(spec["word"]) or not 0 <= spec["word"] < e.get("words", 0)):
            problem(w, "names word is a NEW word below the estimator's words")
        if "unfitted" in spec and spec["unfitted"] is not True:
            problem(w, "names unfitted takes true")
        if "ignores_input" in spec and spec["ignores_input"] is not True:
            problem(w, "names ignores_input takes true")
    if "c_pending" in m:
        check_text(m["c_pending"], w + " c_pending", e)
    params = m.get("params", [])
    if not isinstance(params, list) or [q.get("name") for q in params if isinstance(q, dict)] != ["input_features"]:
        problem(w, "a NAMES method's one keyword is input_features")
        return
    for j, q in enumerate(params):
        check_param(e, q, j, "%s param %s" % (w, q.get("name")), {"method": m.get("name"), "params": params,
                                                               "pending": "c_pending" in e})
        if param_packs(q):
            problem(w, "input_features packs nothing (the core reads its TEXT value by name)")


def check_method_outputs(e, m, w, params):
    """Pass 3 (C_LIBRARY_PASS3_SPEC.md 2.6 "several outputs"): `outputs` replaces `output` on a method that gives
    several values (kneighbors' distances and indices, sample's X and y). Each output: a "name" (an identifier, once),
    a "dtype", a "shape" ("[a,b]", from the inputs) for kind "array" (the default), none for "scalar", optional for
    "data"; "role" as `output`'s roles. Lane R1 (D8, D9): the dst outputs are at most TWO (output 0 the call's dst,
    output 1 the member's call.y), and a method reading y has one; data-sized outputs are a RESULT method's (every
    output "data", each the member's export block "block" read right after the call)."""
    if "admit" in m:
        check_admit_outputs(e, m, w)
        return
    if "outputs" not in m:
        if "output" not in m:
            problem(w, "a method has \"output\" or \"outputs\"")
        return
    if "output" in m:
        problem(w, "\"outputs\" replaces \"output\": give one of them")
    outs = m["outputs"]
    if not isinstance(outs, list) or not outs:
        problem(w, "outputs is a nonempty list of {name, kind, dtype, shape} (pass 3, 2.6)")
        return
    if m.get("op") == "FIT" and "fit_output" not in m:
        problem(w, "a fit's outputs are a fit_output method's (fit itself returns the estimator)")
    kinds = [o.get("kind", "array") for o in outs if isinstance(o, dict)]
    # (lane wire-gen, WIRE_WAVE1_CONTRACT.md A3.5: a "state" output of a non-admit method is read from its export block
    # [kind, member handle] after the call, as a data output is: a RESULT method's)
    if ("data" in kinds or "state" in kinds) and not set(kinds) <= {"data", "state"}:
        problem(w, "a RESULT method's outputs are all \"data\" (lane R1 D9: export blocks read after the call) or "
                   "\"state\" (a new state from an export block, A3.5)")
    if "state" in kinds and "data" not in kinds:
        kinds = ["data" if k == "state" else k for k in kinds]
    if "data" not in kinds and len(outs) > 2:
        problem(w, "at most two dst outputs (lane R1 D8: the call's dst and the member's call.y)")
    reads_y = any(isinstance(s, str) and s.startswith("y:") for s in m.get("inputs", []))
    if "data" not in kinds and len(outs) == 2 and reads_y and not m.get("second_in_weights"):
        problem(w, "a method reading y has one dst output (lane R1 D8: its second output is the call's y), unless "
                   "\"second_in_weights\": true lends it as call.weights (audit-p3-m-xdec S2)")
    # genfix (2026-12-07): also on a FIT with fit_output TRANSFORM (PLS fit_transform's (x_scores, y_scores), lane
    # lack-b2 W4): core/member_host_door.mojo `_fit_second_pair` already reads SchemaMethod.second_in_weights of the
    # fit method whose fit_output the call names and lends its second dst as call.weights under MEMBER_PAIRED
    fit_pair = m.get("op") == "FIT" and m.get("fit_output") == "TRANSFORM"
    if "second_in_weights" in m and (m["second_in_weights"] is not True or not reads_y or len(outs) != 2
                                     or "data" in kinds or (m.get("op") == "FIT" and not fit_pair)):
        problem(w, "second_in_weights takes true, on a non-fit method (or a fit_output TRANSFORM fit) reading y with "
                   "two dst outputs")
    names = []
    for k, o in enumerate(outs):
        wo = "%s outputs[%d]" % (w, k)
        if not _keys(o, METHOD_OUTPUT_KEYS, wo):
            continue
        name = o.get("name")
        kind = o.get("kind", "array")
        # (lane wire-gen: a RESULT field's name is the member's key as Python spells it: a state_dict's "norm.weight",
        # "A_log"; a dst output's stays an identifier)
        pattern = r"^[A-Za-z_][A-Za-z0-9_.]*$" if kind in ("data", "state") else r"^[a-z_][a-z0-9_]*$"
        if not isinstance(name, str) or not re.match(pattern, name) or name in names:
            problem(wo, "name is an identifier (a RESULT field may hold dots and capitals), once per method")
        names.append(name)
        if kind == "state":
            # lane wire-gen (C55 / WIRE_WAVE1_CONTRACT.md A3.5): a new state read from its export block's two int64
            # words [kind, member handle] (nn3, lm1), of "family" and class "kind_name"
            check_state_output(e, m, o, wo, needs_block=True)
            continue
        if kind not in OUTPUT_KINDS:
            problem(wo, "kind %r (%s)" % (kind, " | ".join(OUTPUT_KINDS)))
        if o.get("dtype") not in (OUTPUT_DTYPES + tuple(d for d in DATA_DTYPES if kind == "data")):
            problem(wo, "dtype %r (%s; a data output also %s)" % (o.get("dtype"), " ".join(OUTPUT_DTYPES),
                                                                  " ".join(DATA_DTYPES)))
        if "text" in o and (o["text"] not in OUTPUT_TEXT_FORMS or o.get("dtype") not in ("U8", "TEXT")):
            problem(wo, "text is %s, on a U8 / TEXT output (lm1 G2)" % " / ".join(OUTPUT_TEXT_FORMS))
        for key in ("rank_of", "family", "kind_name", "holds", "per_output"):
            if key in o:
                problem(wo, "%s is an admit method's output key (C55, C59) or a state output's" % key)
        if "when" in o:
            # an ordinary method's output that exists only under a keyword of the call (kneighbors' distances under
            # return_distance): the admit methods' spelling (C55, `check_admit_outputs`), the function form's meaning
            # (a function's "when" on its packed int). The core leaves the output out and marks it absent in the
            # RESULT's "@present" (core/member_host_door.mojo `member_present_mark`); output k's mark is out_when[k]
            wn = o["when"]
            own = [q.get("name") for q in m.get("params", []) if isinstance(q, dict)]
            if not isinstance(wn, dict) or set(wn) != {"param", "truthy"} or not isinstance(wn.get("truthy"), bool) \
                    or wn.get("param") not in own:
                problem(wo, "when is {\"param\": <a keyword of the method>, \"truthy\": true / false}")
            if k >= 63:
                problem(wo, "a \"when\" output is one of the method's first 63 (the core's absent mask)")
        if "absent_when_empty" in o and (o["absent_when_empty"] is not True or kind != "data" or "block" not in o):
            problem(wo, "absent_when_empty takes true, on a data output read from its export block (nn3b)")
        if "none_negative" in o and (o["none_negative"] is not True or kind != "data" or "block" not in o
                                     or o.get("dtype") not in ("I64", "I32")):
            problem(wo, "none_negative takes true, on an I64 / I32 data output read from its export block (lane "
                        "runtime-decisions)")
        if "list_by" in o and (not isinstance(o["list_by"], dict) or set(o["list_by"]) != {"sizes_block", "axis"}
                               or not isinstance(o["list_by"]["sizes_block"], str)
                               or o["list_by"]["axis"] not in ("cols", "rows") or kind != "data" or "block" not in o):
            problem(wo, "list_by is {\"sizes_block\": <an export block of integers>, \"axis\": \"cols\" | \"rows\"}, on "
                        "a data output read from its export block (audit runtime-decisions)")
        if "shape_block" in o and (not isinstance(o["shape_block"], str) or kind != "data" or "block" not in o):
            problem(wo, "shape_block names an export block (\"FAMILY+1\"), on a data output read from its export "
                        "block (lane runtime-decisions)")
        shape = o.get("shape")
        if kind == "scalar" and shape is not None:
            problem(wo, "a scalar output has no shape")
        if kind == "array" and not (isinstance(shape, str) and re.match(r"^\[[a-z0-9_,+*]+\]$", shape)):
            problem(wo, "an array output's shape is \"[a,b]\" (a rule over the inputs' sizes)")
        if kind == "data" and shape is not None and shape != "member" and not (
                isinstance(shape, str) and re.match(r"^\[[a-z0-9_,+*]+\]$", shape)):
            problem(wo, "a data output's shape, when given, is \"[a,b]\" or \"member\" (the member's rank)")
        if shape == "member" and kind != "data":
            # audit-p3-n-mixbayes R2-I: a RESULT field whose rank the member decides (MCMC group_by_chain, summary)
            problem(wo, "shape \"member\" is a data output's (the member's rank, out_ranks -2)")
        if "rank" in o and (o["rank"] not in ("call", 0) or isinstance(o["rank"], bool) or kind != "data"
                            or "block" not in o):
            # audit-p3-n-geo S-B: one word with "shape": "member" (out_ranks -2: the member's export decides the rank);
            # lane runtime-decisions: "rank": 0, a one-element field answered as a scalar (was python_capi
            # `_ordered_answer` / `_answer_form` "scalar" taking element 0 of a one-element array)
            problem(wo, "\"rank\" is \"call\" (the member's export says the rank) or 0 (one element, a scalar), on a "
                        "RESULT data output")
        if "positions" in o and o["positions"] is not True:
            problem(wo, "positions takes true (0-based positions: decision (m))")
        shape = None if shape == "member" else shape
        if isinstance(shape, str) and len(shape.strip("[]").split(",")) > (3 if k == 0 and kind == "array" else 2):
            # lane RECONCILE: a member method's output is a member view or an export block (MemberMatrix: rows x
            # cols); ABI 9's ranks above 2 reach a method with the NN array block (C_LIBRARY_NN_SURFACE.md D2). Lane
            # wire-gen (WIRE_WAVE1_CONTRACT.md A3.2): output 0 may be rank 3 ([n, t, f], written as n x (t * f))
            problem(wo, "a method's output has at most two axes (output 0 three: a member writes a rows x cols view)")
        if k == 1 and kind != "data" and o.get("dtype") == "labels":
            # lane RECONCILE: the SECOND dst output is written by the member in a MEMBER dtype (core/member_host_door.mojo
            # `_second_open` refuses -1 at every call); only the first output may be the fit's labels
            problem(wo, "the second output is written in a dtype (F32 / F64 / I32 / I64), not the fit's labels")
        if o.get("role", "values") not in ROLES:
            problem(wo, "role %r (%s)" % (o.get("role"), " | ".join(ROLES)))
        if "given" in o:
            # lane thin4-core (D1 f): answered by the core from the class's constant or a construction parameter
            gv = o["given"]
            params = [q.get("name") for q in e.get("params", []) if isinstance(q, dict)]
            if (kind != "data" or "block" in o or not isinstance(gv, dict) or len(gv) != 1
                    or not (isinstance(gv.get("text"), str) or gv.get("param") in params)):
                problem(wo, "given is {\"text\": <a constant>} or {\"param\": <a construction parameter>}, on a data "
                            "output with no block (lane thin4-core)")
        elif (kind == "data") != ("block" in o):
            problem(wo, "a data output names its export \"block\" (\"NAME\" / \"NAME+k\"), and only it")
        elif "block" in o:
            try:
                _block_number(o["block"], None)
            except SchemaError as err:
                problem(wo, str(err))
        if "doc" in o and not isinstance(o["doc"], str):
            problem(wo, "doc is text")


def check_state_output(e, m, o, wo, needs_block):
    """C55 "state" (WIRE_WAVE1_CONTRACT.md A3.5): a new state of `family` and class `kind_name` (an estimator of that
    family in the schema: `check_estimator_refs` resolves it once every file is read); an admit method's comes from
    call.out_state (no "block"), another method's from its export block's [kind, member handle] (`needs_block`);
    "holds": "self" and the method's estimator params whose states the new state holds (C53 keep)."""
    if "family" not in o or not (isinstance(o.get("kind_name"), str) or isinstance(o.get("kinds"), list)):
        # (lane integ2, lm3c (2): "kinds", the classes the member chooses among per call, in place of one kind_name)
        problem(wo, "a state output names its \"family\" and its class \"kind_name\" (or \"kinds\") (C55)")
    else:
        try:
            family_of(str(o["family"]))
        except SchemaError as err:
            problem(wo, str(err))
    if needs_block != ("block" in o):
        problem(wo, "a state output of an admit method comes from call.out_state (no block); of another method from "
                    "its export \"block\" [kind, member handle] (A3.5)")
    elif "block" in o:
        try:
            _block_number(o["block"], None)
        except SchemaError as err:
            problem(wo, str(err))
    holds = o.get("holds", [])
    own = [q.get("name") for q in m.get("params", []) if isinstance(q, dict) and q.get("type") == "estimator"]
    if not isinstance(holds, list) or not all(h == "self" or h in own for h in holds) or len(set(holds)) != len(holds):
        problem(wo, "holds lists \"self\" and the method's estimator params whose states the new state holds")
    for key in ("dtype", "shape", "rank", "rank_of", "text", "per_output", "role", "positions"):
        if key in o:
            problem(wo, "a state output has no %s (two int64 words: family, handle)" % key)


def check_admit_outputs(e, m, w):
    """C55 outputs of an admit method (C59): "outputs" a list (empty: Python returns None), each {"name", "kind"} of
    tensor / int (a dst of one int64), state (a dst of two int64, family / kind_name / holds), tensors / data (RESULT
    fields the member appends to call.result_sink: data with "dtype", "rank" int / [lo, hi] / "any", "rank_of" a
    param or array of the method, "text" for U8 / TEXT, "per_output" one field per program output), scalar (the
    call's value), self, none; "when": {"param": <a method keyword>, "truthy": true} (the output exists only then)."""
    outs = m.get("outputs")
    if "output" in m:
        problem(w, "an admit method's outputs are C55 \"outputs\"")
    if not isinstance(outs, list):
        problem(w, "an admit method has \"outputs\": a list (empty when Python returns None)")
        return
    names = []
    own = [q.get("name") for q in m.get("params", []) if isinstance(q, dict)]
    arrays = [a.get("name") for a in m.get("arrays", []) if isinstance(a, dict)]
    for k, o in enumerate(outs):
        wo = "%s outputs[%d]" % (w, k)
        if not _keys(o, METHOD_OUTPUT_KEYS, wo):
            continue
        name = o.get("name")
        # (lane wire-gen2, nn-scvi W7: one name may be given twice when the two outputs exist under opposite "when"
        # of one keyword: SCVI.get_elbo's scalar for return_mean=True, the per-cell field otherwise)
        twin = next((p for p in m["outputs"][:k] if isinstance(p, dict) and p.get("name") == name), None)
        split = (twin is not None and isinstance(twin.get("when"), dict) and isinstance(o.get("when"), dict)
                 and twin["when"].get("param") == o["when"].get("param")
                 and twin["when"].get("truthy") != o["when"].get("truthy") and names.count(name) == 1)
        if not isinstance(name, str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_.]*$", name) or (name in names
                                                                                            and not split):
            problem(wo, "name is the output's name, once per method (twice only under opposite \"when\")")
        names.append(name)
        kind = o.get("kind")
        if kind not in OUT_KINDS or kind == "array":
            problem(wo, "kind %r (%s)" % (kind, " | ".join(k2 for k2 in OUT_KINDS if k2 != "array")))
            continue
        if "block" in o:
            problem(wo, "an admit method's output has no export block (the member writes its dst / RESULT field)")
        if "when" in o:
            wn = o["when"]
            if not isinstance(wn, dict) or set(wn) != {"param", "truthy"} or not isinstance(wn.get("truthy"), bool) \
                    or wn.get("param") not in own:
                problem(wo, "when is {\"param\": <a keyword of the method>, \"truthy\": true / false} (C55)")
        if kind == "state":
            check_state_output(e, m, o, wo, needs_block=False)
            continue
        if kind == "data":
            if o.get("dtype") not in DATA_DTYPES:
                problem(wo, "a data output's dtype is one of %s" % " ".join(DATA_DTYPES))
            rank = o.get("rank", "any")
            if not (rank == "any" or (_is_int(rank) and 0 <= rank <= 8) or (
                    isinstance(rank, list) and len(rank) == 2 and all(_is_int(x) for x in rank)
                    and 0 <= rank[0] <= rank[1] <= 8)):
                problem(wo, "rank is \"any\", an int 0 .. 8 or [min, max]")
            if "rank_of" in o and o["rank_of"] not in own + arrays:
                problem(wo, "rank_of names a keyword or an array of the method")
            if "text" in o and (o["text"] not in OUTPUT_TEXT_FORMS or o.get("dtype") not in ("U8", "TEXT")):
                problem(wo, "text is %s, on a U8 / TEXT output" % " / ".join(OUTPUT_TEXT_FORMS))
            if "per_output" in o and o["per_output"] is not True:
                problem(wo, "per_output takes true (one field per program output)")
            if "named" in o and o["named"] is not True:
                problem(wo, "named takes true (the member names the RESULT fields of this output)")
            continue
        for key in ("dtype", "shape", "rank", "rank_of", "text", "per_output", "family", "kind_name", "holds"):
            if key in o:
                problem(wo, "a %s output has no %s" % (kind, key))


def output_words(m, abi):
    """[(name, dtype, rank, block)] of a method's `outputs` (pass 3, 2.6; lane R1 D8 / D9 SchemaMethod.out_names /
    out_dtypes / out_ranks / out_blocks): dtype the MEMBER dtype (-1 the fit's labels), rank 0 scalar / 1 vector / 2
    matrix (a data output without a shape: 1), block the export block of a RESULT output (-1 a dst output)."""
    out = []
    for o in m.get("outputs", []):
        kind = o.get("kind", "array")
        if kind in C55_KINDS or (kind in ("data", "scalar") and "admit" in m):
            # lane wire-gen (C55, WIRE_WAVE1_CONTRACT.md A4): a tensor id / an int / two state words are int64 (a state
            # of a non-admit method is read from its export block), several ids int64 [n], a scalar float64; a data
            # field's rank is its fixed rank, else -3 (the member decides); self / none carry nothing (dtype -1)
            i64 = 3 if abi is None else dtype_code(abi, "I64")
            if kind in ("tensor", "int"):
                out.append((o["name"], i64, 0, -1))
            elif kind == "state":
                out.append((o["name"], i64, 1, _block_number(o["block"], abi) if "block" in o else -1))
            elif kind == "tensors":
                out.append((o["name"], i64, 1, -1))
            elif kind == "scalar":
                out.append((o["name"], 1 if abi is None else dtype_code(abi, "F64"), 0, -1))
            elif kind == "data":
                rank = o.get("rank", "any")
                fixed = rank if _is_int(rank) else (rank[0] if isinstance(rank, list) and rank[0] == rank[1] else -3)
                code = -1 if o["dtype"] == "entry" else (0 if abi is None else dtype_code(abi, o["dtype"]))
                out.append((o["name"], code, fixed, -1))
            else:
                out.append((o["name"], -1, 0, -1))
            continue
        dtype = -1 if o["dtype"] in ("labels", "entry") or abi is None else dtype_code(abi, o["dtype"])
        shape = o.get("shape")
        if o.get("rank") == "call" or shape == "member":
            # W2-GEN (audit-p3-n-geo S-B, audit-p3-n-mixbayes R2-I; ONE word): -2, the member's export decides the rank
            rank = -2
        elif o.get("rank") == 0 and not isinstance(o.get("rank"), bool):
            rank = 0  # lane runtime-decisions: a one-element field answered as a scalar (member_result_array rank 0)
        else:
            rank = 0 if kind == "scalar" else (len(shape.strip("[]").split(",")) if shape else 1)
        block = _block_number(o["block"], abi) if "block" in o else -1
        out.append((o["name"], dtype, rank, block))
    return out


#: lane w1107: the RESULT attributes of classes that are no meta-estimator, each an estimator that core/attribute_made.mojo
#: makes at the read (its `made_attribute_names` is this list, and the meta-estimators' le_, named_estimators, max_features_)
MADE_ATTRIBUTES = {
    ("RandomForestClassifier", "estimator_"), ("RandomForestRegressor", "estimator_"),
    ("ExtraTreesClassifier", "estimator_"), ("ExtraTreesRegressor", "estimator_"),
    ("RandomTreesEmbedding", "estimator_"), ("IsolationForest", "estimator_"), ("RANSACRegressor", "estimator_"),
    ("SimpleImputer", "indicator_"), ("KNNImputer", "indicator_"), ("Isomap", "nbrs_"), ("Isomap", "kernel_pca_"),
    ("KernelDensity", "tree_"), ("LatentDirichletAllocation", "random_state_"),
    ("GaussianProcessClassifier", "base_estimator_"),
}
#: lane w1106g: the RESULT attributes of the causal learners, the fitted models a learner holds, each answered as a fitted copy
#: by mojolearn_estimator_result's causal branch (core/nested_start.mojo `causal_held_block` is this list)
CAUSAL_HELD_ATTRIBUTES = ("models_", "models_final_", "featurizer_")


def check_attribute(e, a, where):
    w = "%s attribute %s" % (where, a.get("name") if isinstance(a, dict) else a)
    if not _keys(a, ATTRIBUTE_KEYS, w):
        return
    if not a.get("doc"):
        problem(w, "no doc")
    sources = [k for k in ("block", "shape_query", "labels", "constant", "constant_text", "c_pending", "new_words",
                           "mode_text", "fit_copied", "none", "result",
                           # lane integ2 (nn2b2 W2): answered by the adapter from get_params / the class (manifest)
                           "param", "class_value") if k in a]
    if len(sources) != 1:
        problem(w, "exactly one source of block / shape_query / labels / constant / constant_text / c_pending / "
                   "new_words / mode_text / fit_copied / none / result (spec 0.9; the last five pass 3 waves 1-2 and "
                   "ABI 11); got %s" % sources)
    if "result" in a and (a["result"] is not True or (e.get("_family_name") not in (None, "ENSEMBLE", "CONFORMAL")
                                                      and (e.get("name"), a.get("name")) not in MADE_ATTRIBUTES
                                                      and not (e.get("_family_name") == "CAUSAL"
                                                               and a.get("name") in CAUSAL_HELD_ATTRIBUTES))):
        # (2026-12-07, lane leftovers W-LO4: the conformal classes' estimator_ / estimators_ are served by
        # mojolearn_estimator_result too: its conformal branch)
        # (a RESULT attribute is the meta-estimators' only: capi mojolearn_estimator_result serves MEMBER_FAMILY_ENSEMBLE
        # by name through meta_admit_result; a handle-valued attribute of another family is "state": true beside its
        # block)
        problem(w, "result takes true, on a meta-estimator's attribute (family ENSEMBLE: served by "
                   "mojolearn_estimator_result), one of MADE_ATTRIBUTES or a causal learner's CAUSAL_HELD_ATTRIBUTES")
    if "state" in a and "block" not in a:
        problem(w, "state (a NEW state handle made from an export block's spec words) goes with block")
    for key in ("state_family", "state_fitted"):
        # audit-p3-n-surv SN-STATE: a state list of ANOTHER family, each item carrying its fitted blocks
        if key in a and not a.get("state"):
            problem(w, "%s goes with \"state\": true" % key)
    if "state_family" in a and not (isinstance(a["state_family"], str) and re.match(r"^[A-Z][A-Z0-9_]*$",
                                                                                     a["state_family"])):
        problem(w, "state_family is a MEMBER_FAMILY_ suffix (\"SURVIVAL\")")
    elif "state_family" in a:
        try:
            family_of(a["state_family"])
        except SchemaError as err:
            problem(w, str(err))
    if "state_fitted" in a and (not _is_int(a["state_fitted"]) or a["state_fitted"] < 0):
        problem(w, "state_fitted is the count of fitted blocks each item carries after its spec block")
    # lane wire-gen2 (lack-a3 W15 / W16, lack-b3 W-DICT, lack-b2 W9)
    if "none_negative" in a and (a["none_negative"] is not True or "at" not in a):
        problem(w, "none_negative takes true, with \"at\" (a negative element reads as None)")
    if "state_blocks" in a:
        sb = a["state_blocks"]
        if not a.get("state") or not isinstance(sb, list) or not sb:
            problem(w, "state_blocks is a nonempty list of block names, on a \"state\": true attribute")
        else:
            for b in sb:
                try:
                    _block_number(b, None)
                except SchemaError as err:
                    problem(w, str(err))
    if "none_sentinel" in a and (not _is_int(a["none_sentinel"]) or "block" not in a):
        problem(w, "none_sentinel is the integer an adapter answers as None, on a block attribute")
    # lane parity-wiring (wave 3): the core's presented forms and the plan's containers
    for key in ("scalar_when_one", "rank_by_y", "none_when_empty", "container_rows", "rank_by_y_last",
                "vector_when_one_row", "rank_by_y_middle"):
        if key in a and a[key] is not True:
            problem(w, "%s takes true" % key)
    # (lane doors-data D2: or a FILTER axis "[b": ParticleFilter's per-filter rows, one filter presented without it, as
    # the deleted door seqmc_pf_door.mojo packed it)
    if a.get("rank_by_y") and not str(a.get("shape", "")).startswith(("[t", "[s", "[b")):
        problem(w, "rank_by_y drops the target (series, filter) axis: the shape leads with t, s or b (\"[t,d]\" / "
                   "\"[s]\" / \"[b,t]\")")
    if a.get("rank_by_y_last") and not str(a.get("shape", "")).endswith(",t]"):
        problem(w, "rank_by_y_last drops the target axis: the shape ends with t (\"[n,t]\")")
    # (audit w743a: or a list of vectors, whose one item is that vector: DummyClassifier class_prior_)
    if a.get("vector_when_one_row") and not ((str(a.get("shape", "")).startswith("[t,")
                                              and str(a.get("shape", "")).count(",") == 1)
                                             or ("list" in a and "," not in str(a.get("shape", ",")))):
        problem(w, "vector_when_one_row makes the one row of a \"[t,d]\", or the one item of a list of vectors, a "
                   "vector: the shape is t and one more extent, or a list item's one")
    if a.get("rank_by_y_middle") and (a.get("shape") != "[n,t,a]" or "shape_block" not in a):
        problem(w, "rank_by_y_middle drops the target axis of an \"[n,t,a]\" whose shape_block gives its extents")
    if "none_unless_word" in a:
        # (round 2: a list of up to two conditions, OR-ed: StandardScaler mean_)
        conds = a["none_unless_word"] if isinstance(a["none_unless_word"], list) else [a["none_unless_word"]]
        if "when_word" in a or not 1 <= len(conds) <= 2 or not all(
                isinstance(nw, dict) and set(nw) == {"at", "in"} and _is_int(nw.get("at"))
                and isinstance(nw.get("in"), list) and all(_is_int(v) for v in nw["in"]) for nw in conds):
            problem(w, "none_unless_word is {\"at\": NEW word, \"in\": [ints]} or a list of two (OR-ed; when_word's "
                       "None form; not both)")
    if "rank3" in a:
        r3 = a["rank3"]
        names = [x.get("name") for x in e.get("attributes", []) if isinstance(x, dict)]
        if (not isinstance(r3, dict) or len(r3) != 1
                or not (_is_int(r3.get("lead_word")) or r3.get("middle_pow2_of") in names)
                or str(a.get("shape", "")).count(",") != 2):
            problem(w, "rank3 is {\"lead_word\": NEW word} or {\"middle_pow2_of\": <a scalar attribute>}, on a rank-3 "
                       "shape")
    if "container" in a and a["container"] not in CONTAINERS:
        problem(w, "container is one of %s" % " / ".join(CONTAINERS))
    if "item_types" in a and (not isinstance(a["item_types"], list) or not a["item_types"]
                              or not all(t in ITEM_TYPES for t in a["item_types"]) or "container" not in a):
        problem(w, "item_types is a nonempty list of %s, with container" % " / ".join(ITEM_TYPES))
    if "container_rows" in a and "container" not in a:
        problem(w, "container_rows goes with container")
    if a.get("container") == "csr" or "csr_shape" in a:
        names = [x.get("name") for x in e.get("attributes", []) if isinstance(x, dict)]
        cs = a.get("csr_shape")
        if a.get("container") == "csr" and "list" not in a and cs is None:
            # lane w1107: the nonzero entries of a dense float32 block (sparse_coef_), a vector as one row
            # (core/member_container_result.mojo `_dense_csr`)
            if "block" not in a or a.get("dtype") != "F32" or a.get("shape") not in ("[d]", "[t,d]"):
                problem(w, "container csr without a \"list\" is a dense float32 block of shape [d] or [t,d]")
        elif (a.get("container") != "csr" or "list" not in a or not isinstance(cs, list) or len(cs) != 2
                or not all(s == "rows" or s in names for s in cs)):
            problem(w, "container csr goes with a 3-item \"list\" and csr_shape [attribute or \"rows\", twice], or "
                       "with a dense float32 block and neither")
    if "keys_from" in a:
        names = [x.get("name") for x in e.get("attributes", []) if isinstance(x, dict)]
        if a.get("container") not in ("dict", "ragged", "labels_dict") or a["keys_from"] not in names:
            problem(w, "keys_from names another attribute, with container \"dict\" (its keys), \"ragged\" (the "
                       "items' ends) or \"labels_dict\" (the labels)")
    if a.get("container") in ("ragged", "labels_dict") and "keys_from" not in a:
        problem(w, "container %s goes with keys_from" % a["container"])
    # lane wiring-core: "named" (a list read's items as a dict over these names: MCMC.last_state) and "mapping" take
    # "item_keys" ("records", one dict per row, is retired: audit w540-p4a)
    if (a.get("container") in ("named", "mapping")) != ("item_keys" in a) or ("item_keys" in a and (
            not isinstance(a["item_keys"], list) or not a["item_keys"]
            or not all(isinstance(k, str) and k for k in a["item_keys"]))):
        problem(w, "item_keys (a nonempty list of names) goes with container named / mapping")
    elif any("{}" in k for k in a.get("item_keys") or []):
        # lane w734: one key of a list the fit counts may hold "{}": it names every item the other keys do not,
        # numbered from 0 (GraphicalLassoCV.cv_results_ "split{}_test_score"; core/member_container_result.mojo)
        counted = isinstance(a.get("list"), dict) and "count_at" in a["list"]
        if a.get("container") != "named" or not counted or sum("{}" in k for k in a["item_keys"]) != 1:
            problem(w, "one item key may hold {} (the items the others do not name, numbered from 0), in a container "
                       "named over a list with count_at")
    if "item_types_of" in a:
        # lane thin7-core (item 1): {key: construction param} of a mapping's items
        params = [p.get("name") for p in e.get("params", []) if isinstance(p, dict)]
        tof = a["item_types_of"]
        if (a.get("container") != "mapping" or not isinstance(tof, dict)
                or not all(k in (a.get("item_keys") or []) and v in params for k, v in tof.items())):
            problem(w, "item_types_of {item key: construction param} goes with container mapping")
    for key in ("none", "text_block", "dtype_from_block", "positions", "self", "python_method", "assignable"):
        if key in a and a[key] is not True:
            problem(w, "%s takes true" % key)
    if a.get("assignable") and ("block" not in a or any(k in a for k in (
            "row", "at", "column", "stride", "columns", "part", "list_from", "list", "state", "text_block"))):
        # lane thin7-core (item 2): only a whole numeric export block is imported back (the member's IMPORT op)
        problem(w, "assignable goes with a whole numeric block")
    if a.get("self") and "c_pending" not in a:
        # misc-b W3: the C reader refuses it (c_pending's text: the caller holds the state's own handle); an adapter
        # answers the estimator object itself
        problem(w, "self goes with c_pending (the C reader's refusal; an adapter answers the estimator itself)")
    if "text" in a and (a["text"] not in ("json", "utf8") or a.get("dtype") not in ("U8", "text")):
        problem(w, "text is json / utf8, on a U8 attribute (lm1 G2)")
    if "ragged_lengths" in a:
        if "block" not in a or a.get("dtype") != "U8":
            problem(w, "ragged_lengths (the I64 lengths block of a list of byte strings) goes with a U8 block (lm1 G5)")
        else:
            try:
                _block_number(a["ragged_lengths"], None)
            except SchemaError as err:
                problem(w, str(err))
    if a.get("dtype_from_block") and "block" not in a:
        problem(w, "dtype_from_block (each read answers its dtype: F64 / I64 / TEXT) goes with block")
    if "compose" in a:
        # audit-p3-n-seqss SN6: Python's object composed of other attributes and params (monitor_)
        cp = a["compose"]
        attrs = [x.get("name") for x in e.get("attributes", []) if isinstance(x, dict)]
        params = [x.get("name") for x in e.get("params", []) if isinstance(x, dict)]
        if (not isinstance(cp, dict) or not set(cp) <= {"class", "fields", "params"} or "fields" not in cp
                or not isinstance(cp.get("class"), str)
                or not isinstance(cp["fields"], dict) or not all(v in attrs for v in cp["fields"].values())
                or not isinstance(cp.get("params", {}), dict)
                or not all(v in params for v in cp.get("params", {}).values())):
            problem(w, "compose is {\"class\": <Python class>, \"fields\": {name: attribute}, \"params\": {name: param}}")
    if "repeat_rows_of" in a and ("block" not in a or "at" not in a):
        problem(w, "repeat_rows_of goes with block and at (element at of the block, once per row of that block)")
    modifiers = [k for k in ("row", "at", "column", "columns", "stride", "block_dim", "part",
                             "codes_as_labels", "list_from", "list", "text_codes") if k in a]
    if modifiers and "block" not in a:
        problem(w, "%s modify a block attribute" % modifiers)
    if len(modifiers) > 1:
        problem(w, "one of row / at / column / columns / stride / block_dim / part / codes_as_labels / "
                   "list_from / list / text_codes, not %s" % modifiers)
    if "c_pending" in a:
        check_text(a["c_pending"], w + " c_pending", e)
    if "refuse_unless_zero" in a:
        r = a["refuse_unless_zero"]
        if _keys(r, {"at", "text"}, w + " refuse_unless_zero"):
            if not _is_int(r.get("at")):
                problem(w, "refuse_unless_zero.at is a word index")
            check_text(r.get("text"), w + " refuse_unless_zero.text", e, {"value"})
    try:
        attribute_words(a, None)
    except SchemaError as err:
        problem(w, str(err))


def check_file(doc, path, families):
    where = path.name
    if not _keys(doc, FILE_KEYS, where):
        return None
    fam = doc.get("family")
    if fam not in families:
        problem(where, "family %r is not a MEMBER_FAMILY_ of core/member_families.mojo" % (fam,))
        return None
    devices, modes = doc.get("devices"), doc.get("modes")
    if (not isinstance(devices, list) or not devices or any(d not in DEVICE_BITS for d in devices)
            or len(set(devices)) != len(devices)):
        problem(where, "\"devices\" is a nonempty list of %s" % " / ".join(DEVICE_BITS))
    if (not isinstance(modes, list) or not modes or any(m not in MODE_BITS for m in modes)
            or len(set(modes)) != len(modes)):
        problem(where, "\"modes\" is a nonempty list of %s" % " / ".join(MODE_BITS))
    if not isinstance(doc.get("estimators"), list):
        problem(where, "estimators is a list")
        return None
    return fam


# TOMBSTONE: W520_D1_WAVE1_SECOND_PATHS (removed API) deleted 2026-12-20 by lane w520-d1; code recoverable at
# 064887f131: the C9 alias grammar (ALIAS_KEYS, alias_of / public_alias / deprecated_text / fixed_params).
# Restore: ~/mojolearn-evidence/experiments-removed/W520_D1_WAVE1_SECOND_PATHS.patch (docs/TOMBSTONES.md).
def resolve_aliases(estimators):
    """C9 is retired (lane w520-d1, 2026-12-20, plan NO_DUPLICATES T5 / T6; AGENTS.md "No duplicates; what can be a
    parameter is a parameter"): one public name per class, so an estimator row {"alias_of": Parent, ...} (a second
    public name for a class: LanguageModelTrainer beside SmallByteLanguageModelTrainer, the deprecated GPT2Tokenizer)
    is refused here; its last users were deleted with this change. The aliases' keys (ALIAS_KEYS, "public_alias",
    "deprecated_text", "fixed_params"), the manifest's "alias_of" / "public_alias" / "deprecated_text" and every
    template's alias rule went with it (w470, 2026-12-17, had already refused the private and the fixed ones)."""
    out = []
    for e in estimators:
        if "alias_of" in e:
            problem("%s %s" % (e.get("_file"), e.get("name")),
                    "alias_of: a second public name for a class is not written (one name per class, AGENTS.md "
                    "\"No duplicates\"); name the class once, and let a parameter carry any difference")
            continue
        out.append(e)
    return out


def parse_json(path):
    """One schema file, or None with a problem naming the file: invalid JSON (line and column), or a key given twice
    in one object (json.loads would keep the last silently: rule zero refuses it, lane AUDIT-GEN).
    A key starting with "_" is refused too, but for two forms that are data, never a schema key: a flattened state_dict
    key ("_last_lr.0", torch's own name: it holds a "."), and (lane w1031) a key of the "dict" of a CALL's dict value
    {"key", "kind": "dict", "dict": {"_step_count": 7}} (torch's state of a schedule): the value stands in the "values"
    of an object that names what it calls ("method", "function" or "make")."""
    underscored = []  # [(the object, its key)]: refused at the end unless a call's dict value holds the object

    def no_duplicates(pairs):
        out = {}
        for key, value in pairs:
            if key in out:
                problem(path.name, "the key %r appears twice in one object (rule zero)" % key)
            if key.startswith("_") and "." not in key:
                underscored.append((out, key))
            out[key] = value
        if underscored and isinstance(out.get("values"), list) and not {"method", "function", "make"}.isdisjoint(out):
            # (an object is made after the objects inside it, so the call sees its values' keys here)
            data = [v["dict"] for v in out["values"] if isinstance(v, dict) and v.get("kind") == "dict" and "dict" in v]
            underscored[:] = [(held, key) for held, key in underscored if not any(held is d for d in data)]
        return out
    try:
        return json.loads(path.read_text(), object_pairs_hook=no_duplicates)
    except json.JSONDecodeError as err:
        problem(path.name, "is not valid JSON: line %d column %d: %s" % (err.lineno, err.colno, err.msg))
        return None
    finally:
        for _held, key in underscored:
            # keys starting with "_" are the generator's own (`_keys` skips them on every later check)
            problem(path.name, "the key %r starts with '_', which only the generator writes (rule zero)" % key)


# ---- pass 3: THE CONSTANTS (C_LIBRARY_PASS3_SPEC.md 5.5, Q14): core/schema/constants/*.json, manifest data only

CONSTANTS_DIR = SCHEMA_DIR / "constants"
CONSTANT_FILE_KEYS = {"source", "constants"}
CONSTANT_KEYS = {"module", "name", "doc", "value", "form", "omitted", "note", "rows",
                 # lane w1243a: what a language calls the constant whose constants have ONE letter case (Mojo's comptimes, Go's
                 # exported names, MATLAB's files), where another of its module differs from it by letter
                 # case alone (scipy.constants' g and G): a lower-case name; `load_constants` asks for it
                 "one_case"}
#: "value" (the default): the JSON value as Python has it (a tuple a list); "pairs": a dict whose keys JSON cannot
#: hold (None), as a list of [key, value]
CONSTANT_FORMS = ("value", "pairs",
                  # lane wiring-core (parity-main G03 W9): a list value Python holds as a tuple (nested lists tuples too)
                  "tuple")
#: "rows" (lane P3-W1-AUDIT): a dict constant BUILT FROM a table another schema file already holds (the HF families of
#: core/schema/imports/hf_architectures.json): {"file": <path under core/schema>, "list": <its list key>,
#: "key": <the row field that is the dict key>, "fields": [<the row fields of each value, in order>]}. The value is
#: {row[key]: [row[f] for f in fields]} in row order, made at load: ONE source, never a second copy in constants.json
#: ("value" and "rows" are not both given).
CONSTANT_ROWS_KEYS = {"file", "list", "key", "fields"}


def load_constants():
    """Every constant of core/schema/constants/*.json, rule zero applied (problems collected): [{module, name,
    doc, value, form, ...}] in file order, each (module, name) once."""
    out = []
    for path in sorted(CONSTANTS_DIR.glob("*.json")) if CONSTANTS_DIR.exists() else []:
        doc = parse_json(path)
        where = "constants/" + path.name
        if doc is None or not _keys(doc, CONSTANT_FILE_KEYS, where):
            continue
        if not isinstance(doc.get("constants"), list):
            problem(where, "constants is a list")
            continue
        for k, c in enumerate(doc["constants"]):
            w = "%s constant %s" % (where, c.get("name", k) if isinstance(c, dict) else k)
            if check_constant(c, w):
                if "rows" in c:
                    value = constant_rows_value(c["rows"], w)
                    if value is None:
                        continue
                    c = dict(c, value=value)
                out.append(dict(c, _file=path.name))
    seen = set()
    for c in out:
        key = (c["module"], c["name"])
        if key in seen:
            problem("core/schema/constants", "%s.%s is given twice" % key)
        seen.add(key)
    folded = {}
    for c in out:
        key = (c["module"], c.get("one_case", c["name"]).lower())
        if folded.setdefault(key, c["name"]) != c["name"]:
            problem("core/schema/constants", "%s.%s and %s are one name where letter case is not told apart: give one of them "
                    "one_case" % (c["module"], folded[key], c["name"]))
    return out


def check_constant(c, w):
    """Rule zero of one constant; True when it may be used."""
    if not _keys(c, CONSTANT_KEYS, w):
        return False
    ok = True
    if not isinstance(c.get("module"), str) or not re.match(r"^([a-z_][a-z0-9_]*(\.[a-z_][a-z0-9_]*)*)?$",
                                                             c["module"]):
        problem(w, "module is the public module path (\"\" the top level)")
        ok = False
    if not isinstance(c.get("name"), str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", c["name"]):
        problem(w, "name is the public name")
        ok = False
    # (lane legacy-py, 2026-12-10: the "python" key, the old package's defining file or a CORE-FIRST constant's public
    # path (genfix6 W-DG4), is retired: provenance only, the public path is module + name; the value is the schema's)
    if not isinstance(c.get("doc"), str) or not c["doc"]:
        problem(w, "a doc line is required")
    if "value" not in c and "rows" not in c:
        problem(w, "no value")
        ok = False
    if "value" in c and "rows" in c:
        problem(w, "value and rows are two sources of one value: give one")
        ok = False
    if "rows" in c and c.get("form", "value") != "value":
        problem(w, "a \"rows\" constant is a dict: no form")
        ok = False
    if c.get("form", "value") not in CONSTANT_FORMS:
        problem(w, "form %r (%s)" % (c.get("form"), " | ".join(CONSTANT_FORMS)))
        ok = False
    elif c.get("form") == "pairs" and not (isinstance(c.get("value"), list)
                                           and all(isinstance(x, list) and len(x) == 2 for x in c["value"])):
        problem(w, "a \"pairs\" value is a list of [key, value]")
        ok = False
    elif c.get("form") == "tuple" and not isinstance(c.get("value"), (list, dict)):
        problem(w, "a \"tuple\" value is a list (or a dict whose list values are tuples)")
        ok = False
    for key in ("omitted", "note"):
        if key in c and not isinstance(c[key], str):
            problem(w, "%s is text" % key)
    if "one_case" in c and (not isinstance(c["one_case"], str) or not re.match(r"^[a-z][a-z0-9_]*$", c["one_case"])):
        problem(w, "one_case is a lower-case name")
        ok = False
    return ok


def constant_rows_value(rows, w):
    """The value of a "rows" constant (CONSTANT_ROWS_KEYS) from the schema file it names, rule zero applied; None
    (with a problem) when it cannot be made."""
    if not _keys(rows, CONSTANT_ROWS_KEYS, w + " rows"):
        return None
    w = w + " rows"
    fields = rows.get("fields")
    if not all(isinstance(rows.get(k), str) and rows[k] for k in ("file", "list", "key")) \
            or not isinstance(fields, list) or not fields \
            or not all(f is None or (isinstance(f, str) and f) for f in fields) \
            or not any(isinstance(f, str) for f in fields):
        # (lane api-fix via core10, its FOR orchestrator 4: a null field keeps an old row position that answers None,
        # constants.json FAMILIES)
        problem(w, "file, list and key are text; fields a non-empty list of row field names (null: a None item)")
        return None
    path = SCHEMA_DIR / rows["file"]
    if ".." in Path(rows["file"]).parts or not rows["file"].endswith(".json") or not path.exists():
        problem(w, "file %r is not a .json file under core/schema" % rows["file"])
        return None
    doc = parse_json(path)
    if doc is None:
        return None
    table = doc.get(rows["list"]) if isinstance(doc, dict) else None
    if not isinstance(table, list) or not table:
        problem(w, "%s has no non-empty list %r" % (rows["file"], rows["list"]))
        return None
    value = {}
    for i, row in enumerate(table):
        if not isinstance(row, dict) or any(k not in row for k in [rows["key"]] + [f for f in fields if f is not None]):
            problem(w, "%s %s[%d] lacks %s or one of %s" % (rows["file"], rows["list"], i, rows["key"], fields))
            return None
        if row[rows["key"]] in value:
            problem(w, "%s %s: the key %r is given twice" % (rows["file"], rows["list"], row[rows["key"]]))
            return None
        value[row[rows["key"]]] = [None if f is None else row[f] for f in fields]
    return value


# (lane old-python-core r3 G, 2026-12-08: `constant_problems`, the comparison of each constant's value with the old
# package's module (bindings/mojolearn/*.py read with ast: `_python_value`, `_module_values`), is gone with that
# package: the schema's value is the one source.)


def manifest_constants(constants):
    """The manifest's "constants" (C_LIBRARY_PASS3_SPEC.md 5.5): name, module, value, doc (and form).

    lane deleted-api-audit: "also_modules", the other public submodules the old package held the constant in (the
    public layout keyed by its dotted path, as a submodule's function: models.FAMILIES also models.config.FAMILIES,
    models.PATTERNS also models.tokenizer.PATTERNS), when the layout names any; adapters lay the same value out there
    too (Python: the same name in each module)."""
    out = []
    layout = public_layout()
    for c in constants:
        entry = {"module": c["module"], "name": c["name"], "value": c["value"], "doc": c["doc"]}
        if c.get("form", "value") != "value":
            entry["form"] = c["form"]
        if "one_case" in c:
            entry["one_case"] = c["one_case"]
        key = "%s.%s" % (c["module"], c["name"]) if c["module"] else c["name"]
        also = [m for m in layout.get(key, ()) if m != c["module"]]
        if also:
            entry["also_modules"] = also
        out.append(entry)
    return out


_FUNCTION_SCHEMA = []


def function_schema_module():
    """tools/ops/gen_function_schema.py (pass 3: the function schemas), imported once beside this file."""
    if not _FUNCTION_SCHEMA:
        spec = importlib.util.spec_from_file_location("gen_function_schema",
                                                      Path(__file__).resolve().parent / "gen_function_schema.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _FUNCTION_SCHEMA.append(module)
    return _FUNCTION_SCHEMA[0]


def module_view():
    """This module's names as one object (gen_function_schema.py `load_functions(gen, ...)` checks with this module's
    grammar and collects into this module's `_PROBLEMS`), whether it runs as __main__, is imported, or was loaded by
    a test from its file."""
    return types.SimpleNamespace(**globals())


#: lane integ2 (nn2b2 W2 "same_*_as" + "param_defaults", p1c2 W-2 "methods_of"; ONE mechanism): an estimator that
#: takes another estimator's entries of the same file: {key: the entries it copies}
COPY_KEYS = {"same_methods_as": ("methods",), "same_params_as": ("params",), "same_attributes_as": ("attributes",),
             "methods_of": ("methods", "attributes")}


def expand_copies(doc, path):
    """Each estimator of `doc` with a COPY_KEYS key gets the named estimator's (same file) entries where its own are
    absent or empty, deep-copied; "param_defaults" {name: default} then sets those copied params' defaults (AdamW's
    weight_decay 0.01 over Adam's params). Before the file's checks, so the copies are checked as the class's own."""
    ests = [e for e in doc.get("estimators", []) if isinstance(e, dict)] if isinstance(doc, dict) else []
    by_name = {e.get("name"): e for e in ests}
    for _ in range(3):  # small-loop(a chain of copies: Adam copies SGD's methods, AdamW Adam's params)
        for e in ests:
            for key, fields in COPY_KEYS.items():
                if key not in e:
                    continue
                src = by_name.get(e[key])
                if src is None or src is e:
                    problem("%s %s" % (path.name, e.get("name")), "%s names another estimator of this file" % key)
                    continue
                for f in fields:
                    if not e.get(f) and src.get(f):
                        e[f] = copy.deepcopy(src[f])
    for e in ests:
        # lane w655 (task O): "same_params_omit" [names] drops copied params the class does not take (torch's AdamW has
        # no decoupled_weight_decay; Adam has); each name must be one of the copied params
        omit = e.get("same_params_omit")
        if omit is None:
            continue
        names = [p.get("name") for p in e.get("params", []) if isinstance(p, dict)]
        if "same_params_as" not in e or not isinstance(omit, list) or not all(k in names for k in omit):
            problem("%s %s" % (path.name, e.get("name")), "same_params_omit lists params copied by same_params_as")
            continue
        e["params"] = [p for p in e["params"] if not (isinstance(p, dict) and p.get("name") in omit)]
    for e in ests:
        # lane w732: "same_params_add" [param objects] adds the class's own params to the copied ones (NuSVC's nu beside
        # SVC's), after same_params_omit; no name may stand twice
        more = e.get("same_params_add")
        if more is None:
            continue
        names = [p.get("name") for p in e.get("params", []) if isinstance(p, dict)]
        if "same_params_as" not in e or not isinstance(more, list) or not more or not all(
                isinstance(p, dict) and p.get("name") and p["name"] not in names for p in more):
            problem("%s %s" % (path.name, e.get("name")), "same_params_add lists param objects whose names "
                    "same_params_as did not copy")
            continue
        e["params"] = e["params"] + copy.deepcopy(more)
    for e in ests:
        if "param_defaults" not in e:
            continue
        pd = e["param_defaults"]
        names = [p.get("name") for p in e.get("params", []) if isinstance(p, dict)]
        if not isinstance(pd, dict) or not all(k in names for k in pd):
            problem("%s %s" % (path.name, e.get("name")), "param_defaults is {param: default} over its params")
            continue
        for p in e["params"]:
            if isinstance(p, dict) and p.get("name") in pd:
                p["default"] = copy.deepcopy(pd[p["name"]])


#: lane w640 (S4, docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md part 4, option D): THE LAYER DECLARATIONS. A Sequential
#: layer method row's "declaration" list names the PyTorch-style classes that declare that layer for Sequential(*layers)
#: and Sequential.append: [{"class": Name, "size": an explicit input size's name (optional), "size_required": bool,
#: "inplace": bool, "doc": text}]. ONE ROW PER LAYER: each class is made here from the method's own row (its params
#: with the same names, defaults and order, at construction), so the builder method and the class cannot drift; the
#: core admits a declaration through the method's own body (autograd/sequential_admit.mojo `sequential_decl_hook`).
DECLARATION_FILE = "nn_sequential.json"
DECLARATION_FAMILY = "NN_LAYER"
DECLARATION_KEYS = {"class", "size", "size_required", "inplace", "doc", "refused"}
#: audit w1104a: a declaration's "refused" list names PyTorch's arguments the layer has one value for, in PyTorch's order:
#: PyTorch's default is taken and any other value is refused in these words, before the model is made (it was Python's
#: "unexpected keyword argument", also for the default). {name: (default, refuse_if, value types, the words after
#: "<class>: ", doc)}. device and what follows it are keyword-only: a class may hold arguments of its own before them
DECLARATION_REFUSED = {
    "device": (None, "not_none", "str|None", "device= is refused: a layer given to Sequential holds no arrays; the "
               "model's device holds its parameters, Sequential(..., device=)",
               "Must be None: the parameters are where the model is (Sequential's device)."),
    "dtype": (None, "not_none", "str|None", "dtype= is refused: a layer given to Sequential holds no arrays; the "
              "model's parameters are float32, and Sequential.to(dtype=) converts them",
              "Must be None: the parameters have the model's dtype (Sequential.to converts it)."),
    "bias": (True, "falsy", "bool", "bias=False is refused: the learned shift comes with the learned scale; affine=False "
             "leaves out both", "Must be True: affine decides on the scale and the shift together."),
    "padding_mode": ("zeros", "differs_from_default", "str", "padding_mode must be 'zeros' (the other padding modes are "
                     "not supported)", "Must be 'zeros'."),
    "return_indices": (False, "truthy", "bool", "return_indices=True is refused: a layer of a Sequential hands on one "
                       "array, the pooled values", "Must be False: the pooled values only."),
    "elementwise_affine": (True, "falsy", "bool", "elementwise_affine=False is refused: the layer learns its scale",
                           "Must be True: the layer learns its scale."),
    "dim": (-1, "differs_from_default", "int", "dim must be -1, the last axis", "Must be -1: the last axis."),
    "start_dim": (1, "differs_from_default", "int", "start_dim must be 1: every axis of a sample becomes one",
                  "Must be 1: every axis of a sample becomes one."),
    "end_dim": (-1, "differs_from_default", "int", "end_dim must be -1: every axis of a sample becomes one",
                "Must be -1: every axis of a sample becomes one."),
    "beta": (1.0, "differs_from_default", "float", "beta must be 1: the layer is log(1 + exp(x))", "Must be 1."),
    "threshold": (20.0, "differs_from_default", "float", "threshold must be 20: the layer is log(1 + exp(x)) at every x",
                  "Must be 20."),
}
#: the explicit size names and their codes (autograd/sequential_admit.mojo SEQ_DECL_SIZE_*)
DECLARATION_SIZES = {"in_features": 1, "in_channels": 2, "num_features": 3, "input_size": 4, "normalized_shape": 5}
#: the kinds (autograd/sequential_admit.mojo SEQ_DECL_FIRST .. SEQ_DECL_LAST) and the fixed words the hook reads
#: (lane w640b: 1023, the core's SEQ_DECL_LAST, is SEQ_DECL_STANDALONE, the mark of a standalone layer's declaration
#: words, nn.Conv2d given to Sequential: no class takes it)
DECLARATION_KIND_FIRST, DECLARATION_KIND_LAST = 128, 1022
DECLARATION_WORDS = 26  # SEQ_SPEC_WORDS
# (lane w640b: 22 .. 25, was 15 .. 18: a declaration holds a form of up to 18 words, a sequence layer's behind its
# layout prefix; autograd/sequential_admit.mojo SEQ_DECL_W_*)
DECLARATION_W_QUERY, DECLARATION_W_FIRST, DECLARATION_W_LAST, DECLARATION_W_SIZE = 22, 23, 24, 25
DECLARATION_HOOK = "autograd/sequential_admit.mojo sequential_decl_hook"
#: the core's list of the layer methods by query, which a declaration names its method by (checked against the rows)
DECLARATION_NAMES_FILE = SRC / "autograd" / "sequential_admit.mojo"


def _declaration_param(p, stage_doc=None):
    """One declaration parameter from a method parameter: the same name, default, value and doc, read at
    construction; read by the declaration's hook as a value (`ignored`), never packed on its own."""
    q = copy.deepcopy(p)
    q["stage"] = "construct"
    q["type"] = "ignored"
    for k in ("hook", "hook_default"):
        q.pop(k, None)
    if stage_doc:
        q["doc"] = stage_doc
    return q


def declaration_estimators(families):
    """The layer declaration classes (module note above DECLARATION_FILE) from the Sequential method rows, as schema
    estimators of family NN_LAYER, in the rows' order; their problems collected. Kinds are given in that order from
    DECLARATION_KIND_FIRST (one per class: a class keeps its kind while the rows before it keep theirs)."""
    path = SCHEMA_DIR / DECLARATION_FILE
    doc = parse_json(path) if path.exists() else None
    out = []
    if not isinstance(doc, dict) or DECLARATION_FAMILY not in families:
        return out
    seq = next((e for e in doc.get("estimators", []) if isinstance(e, dict) and e.get("name") == "Sequential"), None)
    if seq is None:
        return out
    kind = DECLARATION_KIND_FIRST
    seen = set()
    for m in seq.get("methods", []):
        if not isinstance(m, dict) or "declaration" not in m:
            continue
        where = "%s Sequential.%s declaration" % (DECLARATION_FILE, m.get("name"))
        decls = m["declaration"]
        if not isinstance(decls, list) or not decls or not isinstance(m.get("query"), int):
            problem(where, "declaration is a non-empty list of classes on a layer method with a query")
            continue
        mparams = [p for p in m.get("params", []) if isinstance(p, dict)]
        for d in decls:
            if not isinstance(d, dict) or set(d) - DECLARATION_KEYS or not isinstance(d.get("class"), str) \
                    or not re.match(r"^[A-Z][A-Za-z0-9]*$", d["class"]) or d["class"] in seen:
                problem(where, "each declaration is {class: a new CamelCase name, size, size_required, inplace, doc, "
                               "refused}")
                continue
            seen.add(d["class"])
            size = d.get("size")
            if size is not None and size not in DECLARATION_SIZES:
                problem(where, "size names one of %s" % ", ".join(sorted(DECLARATION_SIZES)))
                continue
            if kind > DECLARATION_KIND_LAST:
                problem(where, "more declarations than the kinds %d .. %d" % (DECLARATION_KIND_FIRST,
                                                                             DECLARATION_KIND_LAST))
                continue
            params = []
            if size is not None:
                params.append({"name": size, "type": "ignored", "required": bool(d.get("size_required")),
                               "default": None, "kind_texts": [""] * 8, "stage": "construct",
                               "value": "int|float|bool|str|None|tuple|list",
                               "doc": "The input size, checked against what the previous layer gives (the layer method "
                                      "and the Lazy class take it from the input)."})
            params += [_declaration_param(p) for p in mparams]
            if d.get("inplace"):
                params.append({"name": "inplace", "type": "ignored", "default": False, "kind_texts": [""] * 8,
                               "stage": "construct", "value": "int|float|bool|str|None|tuple|list",
                               "doc": "Accepted as PyTorch's; the answer is the same either way (the model computes "
                                      "out of place)."})
            if params:
                # the first parameter carries the hook, which reads every final value (the method's in its order)
                params[0]["type"] = "hook"
                params[0]["hook"] = DECLARATION_HOOK
                params[0]["hook_default"] = True
            refused = d.get("refused", [])
            if not isinstance(refused, list) or len(set(refused)) != len(refused) or any(
                    n not in DECLARATION_REFUSED or n in {p["name"] for p in params} for n in refused):
                problem(where, "refused lists arguments of %s the method does not take" % ", ".join(DECLARATION_REFUSED))
                continue
            for n in refused:
                default, refuse_if, value, words, doc_text = DECLARATION_REFUSED[n]
                params.append({"name": n, "type": "refuse_unless_default", "refuse_if": refuse_if, "default": default,
                               "refuse_text": "ValueError: %s: %s" % (d["class"], words), "kind_texts": [""] * 8,
                               "stage": "construct", "value": value, "doc": doc_text})
            signature = [p["name"] for p in params]
            if "device" in refused:
                signature.insert(signature.index("device"), "*")
            out.append({
                "name": d["class"], "kind": kind, "role": "spec",
                "doc": d.get("doc") or ("The %s layer, as PyTorch's nn.%s, for Sequential." % (m["name"], d["class"])),
                "modules": ["nn"],
                "conformance_verify": {"none": "A layer declaration is read only by Sequential (Sequential(*layers) and "
                                               "append); the verify tests identity.judged.nn-* judge each class's "
                                               "answer in a model made from it."},
                "signature": signature, "words": DECLARATION_WORDS,
                "fixed": {"0": kind, str(DECLARATION_W_QUERY): m["query"],
                          str(DECLARATION_W_FIRST): 1 if size is not None else 0,
                          # the trailing parameters the method does not take: inplace, then the refused ones
                          str(DECLARATION_W_LAST): (1 if d.get("inplace") else 0) + len(refused),
                          str(DECLARATION_W_SIZE): DECLARATION_SIZES.get(size, 0)},
                "params": params, "methods": [], "attributes": [],
                "_file": DECLARATION_FILE, "_family": families[DECLARATION_FAMILY],
                "_family_name": DECLARATION_FAMILY, "_devices": list(doc.get("devices", [])),
                "_modes": list(doc.get("modes", [])), "_file_doc": {"devices": doc.get("devices", [])},
                "_declares": m["name"]})
            kind += 1
    declaration_names_problems(seq)
    return out


#: lane w650 (S6, docs/plans/PYTORCH_ALIGNMENT_2026-12-21.md decisions T2 + T4): THE LOSS OBJECTS. The configure row
#: of the Sequential (core/schema/nn_sequential.json) carries a "losses" list: [{"class": PyTorch's class name,
#: "code": the loss code (autograd/sequential_compile_words.mojo SEQ_LOSS_*), "doc": text, "params": [{"name",
#: "default", "value" (optional), "doc"}] in PyTorch's order}]. ONE ROW PER LOSS: each class is made here, as the
#: layer declarations are (`declaration_estimators`): family NN_LAYER, role spec, module nn, kinds LOSS_KIND_FIRST ..
#: in the rows' order, its parameters read at construction by the one hook (autograd/sequential_loss_spec.mojo
#: `sequential_loss_hook`, on the first parameter, which reads every final value), the kind and the code fixed words.
LOSS_KEYS = {"class", "code", "doc", "params"}
LOSS_PARAM_KEYS = {"name", "default", "value", "doc"}
LOSS_KIND_FIRST, LOSS_KIND_LAST = 1024, 1087  # autograd/sequential_loss_spec.mojo SEQ_LOSS_KIND_FIRST / _LAST
LOSS_CODE_LAST = 17  # SEQ_LOSS_MULTI_MARGIN
LOSS_WORDS = 8  # SEQ_LOSS_WORDS
LOSS_HOOK = "autograd/sequential_loss_spec.mojo sequential_loss_hook"
LOSS_VALUE = "int|float|bool|str|None|tuple|list"


def loss_estimators(families):
    """The loss classes (note above LOSS_KEYS) from the configure row's "losses", as schema estimators of family
    NN_LAYER in the rows' order; their problems collected. A class keeps its kind while the rows before it keep
    theirs."""
    path = SCHEMA_DIR / DECLARATION_FILE
    doc = parse_json(path) if path.exists() else None
    out = []
    if not isinstance(doc, dict) or DECLARATION_FAMILY not in families:
        return out
    seq = next((e for e in doc.get("estimators", []) if isinstance(e, dict) and e.get("name") == "Sequential"), None)
    if seq is None:
        return out
    configure = next((m for m in seq.get("methods", []) if isinstance(m, dict) and m.get("name") == "configure"), None)
    if configure is None or "losses" not in configure:
        return out
    where = "%s Sequential.configure losses" % DECLARATION_FILE
    rows = configure["losses"]
    if not isinstance(rows, list) or not rows:
        problem(where, "losses is a non-empty list of loss classes")
        return out
    kind, seen, codes = LOSS_KIND_FIRST, set(), set()
    for d in rows:
        if not isinstance(d, dict) or set(d) - LOSS_KEYS or not isinstance(d.get("class"), str) \
                or not re.match(r"^[A-Z][A-Za-z0-9]*Loss$", d["class"]) or d["class"] in seen:
            problem(where, "each loss is {class: a new CamelCase name ending in Loss, code, doc, params}")
            continue
        seen.add(d["class"])
        code = d.get("code")
        if not isinstance(code, int) or isinstance(code, bool) or not 0 <= code <= LOSS_CODE_LAST or code in codes:
            problem(where, "%s: code is a new loss code 0 .. %d" % (d["class"], LOSS_CODE_LAST))
            continue
        codes.add(code)
        prows = d.get("params")
        if not isinstance(prows, list) or not prows or not all(
                isinstance(p, dict) and not set(p) - LOSS_PARAM_KEYS and isinstance(p.get("name"), str)
                and isinstance(p.get("doc"), str) and "default" in p for p in prows):
            problem(where, "%s: params is a non-empty list of {name, default, value, doc}" % d["class"])
            continue
        if kind > LOSS_KIND_LAST:
            problem(where, "more losses than the kinds %d .. %d" % (LOSS_KIND_FIRST, LOSS_KIND_LAST))
            continue
        params = []
        for p in prows:
            params.append({"name": p["name"], "type": "ignored", "default": copy.deepcopy(p["default"]),
                           "kind_texts": [""] * 8, "stage": "construct", "value": p.get("value", LOSS_VALUE),
                           "doc": p["doc"]})
        # the first parameter carries the hook, which reads every final value (the class's in its order)
        params[0]["type"] = "hook"
        params[0]["hook"] = LOSS_HOOK
        params[0]["hook_default"] = True
        out.append({
            "name": d["class"], "kind": kind, "role": "spec",
            "doc": d.get("doc") or ("The %s, as PyTorch's nn.%s, for Sequential.configure." % (d["class"], d["class"])),
            "modules": ["nn"],
            "conformance_verify": {"none": "A loss object is read only by Sequential.configure; the verify tests "
                                           "identity.judged.loss-* and identity.sequential-configure-objects.* judge "
                                           "each class's value."},
            "signature": [p["name"] for p in params], "words": LOSS_WORDS,
            "fixed": {"0": kind, "1": code},
            "params": params, "methods": [], "attributes": [],
            "_file": DECLARATION_FILE, "_family": families[DECLARATION_FAMILY],
            "_family_name": DECLARATION_FAMILY, "_devices": list(doc.get("devices", [])),
            "_modes": list(doc.get("modes", [])), "_file_doc": {"devices": doc.get("devices", [])}})
        kind += 1
    return out


def declaration_names_problems(seq):
    """The core's SEQ_LAYER_METHOD_NAMES (autograd/sequential_admit.mojo) names every layer method at its query, as the
    Sequential rows number them (a declaration names its method by query; the two must not drift)."""
    if not DECLARATION_NAMES_FILE.exists():
        return
    text = DECLARATION_NAMES_FILE.read_text()
    block = re.search(r"comptime SEQ_LAYER_METHOD_NAMES = \((.*?)\n\)", text, re.S)
    if block is None:
        problem(str(DECLARATION_NAMES_FILE.name), "SEQ_LAYER_METHOD_NAMES is a parenthesized string of names")
        return
    names = " ".join(re.findall(r'"([^"]*)"', block.group(1))).split()
    by_query = {m["query"]: m["name"] for m in seq.get("methods", [])
                if isinstance(m, dict) and isinstance(m.get("query"), int)}
    for q, n in enumerate(names):
        if n == "-" and q not in by_query:
            continue  # (lane w685: a retired query: no row has it, the later queries keep theirs)
        if by_query.get(q) != n:
            problem(str(DECLARATION_NAMES_FILE.name), "SEQ_LAYER_METHOD_NAMES[%d] is %r, the Sequential row of query %d "
                                                      "is %r" % (q, n, q, by_query.get(q)))


#: audit w622a (2026-12-21): THE TABLE ORDER IS APPEND-ONLY. An estimator's table index is in every library unit's
#: generated rows (core/member_schema_rows_<unit>.mojo names each row `_R<index>` and answers by index) and inside rows
#: (C56 `constructs`, a state output's `out_state_index`, `delivered_by`): an estimator INSERTED in its family's file
#: moved the index of every estimator after it, so every unit holding one rebuilt (lane w622's "estimator added: 5"
#: held only for the last file's last estimator). So the table keeps file order for the `base` estimators it had and
#: puts every estimator added since at its END, in the order core/schema/table_order.txt lists them: the indexes of
#: the others never move, and an estimator added rebuilds its own unit, the index unit, the front and evidence
#: (tools/ops/untangle_demo.py "estimator"). The public order (the manifest, mojolearn_estimator_name) is this order.
TABLE_ORDER_NAME = "table_order.txt"  # in SCHEMA_DIR (read at the call: a test's SCHEMA_DIR has none)
TABLE_ORDER_BASE = re.compile(r"^base (\d+)$")


def read_table_order(path=None):
    """(base, [names]) of core/schema/table_order.txt: `base N` (the estimators kept in file order), then one
    estimator name a line, in table order ('#' lines are notes). A missing file: (None, None), file order."""
    path = Path(path) if path is not None else SCHEMA_DIR / TABLE_ORDER_NAME
    if not path.is_file():
        return None, None
    base, names = None, []
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        m = TABLE_ORDER_BASE.match(line)
        if m and base is None and not names:
            base = int(m.group(1))
            continue
        names.append(line)
    return base, names


def table_order(estimators, path=None, generated=()):
    """The estimators in table order (the note above): the ones table_order.txt does not name, in file order (their
    count must be its base), then the ones it names, in its order. A name it lists twice or that no schema has, a base
    that is not the count, are rule-zero problems (the list unchanged then). A schema directory with no such file (a
    test's) keeps file order.
    GENERATED (lane w968, 2026-12-27): the classes made from the Sequential rows (`declaration_estimators`, then
    `loss_estimators`), which no schema file lists. They stood after every estimator, so each estimator appended moved
    all their indexes and rebuilt the layer unit. They are named in the order file like any estimator added (their
    indexes then never move); the ones it does not name come last, in their order, and once it names one it names
    every one (a class left out would be moved by the next estimator appended: a rule-zero problem)."""
    generated = list(generated)
    base, appended = read_table_order(path)
    if appended is None:
        return estimators + generated
    if base is None:
        problem("core/schema/table_order.txt", "no `base <n>` line (the count of the estimators kept in file order)")
        return estimators + generated
    names = [e.get("name") for e in estimators]
    made = {e.get("name"): e for e in generated}
    if len(set(names)) != len(names) or len(made) != len(generated) or set(made) & set(names):
        return estimators + generated  # (an estimator name twice: refused by `load_all` itself, in its words)
    if len(set(appended)) != len(appended):
        problem("core/schema/table_order.txt", "a name is listed twice: %s"
                % sorted({n for n in appended if appended.count(n) > 1}))
        return estimators + generated
    missing = [n for n in appended if n not in names and n not in made]
    if missing:
        problem("core/schema/table_order.txt", "%s: no schema estimator of that name (an estimator listed here that "
                "is removed or renamed: remove or rename its line; the base does not change)" % ", ".join(missing))
        return estimators + generated
    listed = set(appended)
    head = [e for e in estimators if e.get("name") not in listed]
    if len(head) != base:
        problem("core/schema/table_order.txt", "%d estimators are in no line of it and its base is %d: append the "
                "name of every estimator added to the end of this file (added only in its family's file, it moves "
                "the table index of every estimator after it, and every library unit holding one rebuilds); only when "
                "an estimator of the base was removed (the indexes after it move, once) is the base set to %d"
                % (len(head), base, len(head)))
        return estimators + generated
    unnamed = [e for e in generated if e.get("name") not in listed]
    if unnamed and len(unnamed) != len(generated):
        problem("core/schema/table_order.txt", "%s: made from a Sequential row (a layer declaration or a loss class) "
                "and in no line of it, while the other such classes are: append the name to the end of this file (left "
                "out, the next estimator appended moves its table index and the layer unit rebuilds)"
                % ", ".join(e.get("name") for e in unnamed))
        return estimators + generated
    by_name = {e.get("name"): e for e in estimators}
    by_name.update(made)
    return head + [by_name[n] for n in appended] + unnamed


def load():
    """Every file and estimator, every rule-zero problem collected; raises SchemaError listing them all."""
    estimators, _functions, _constants, digest = load_all()
    return estimators, digest


#: genfix (round 5): the last load_all's estimators and function paths (see load_all)
LOADED = {"estimators": [], "function_paths": frozenset(), "verify_lanes": []}


#: the parameters that take None, an integer or a RandomStream (core/seed_stream.mojo `seed_param_name`, the same names)
SEED_PARAMS = ("random_state", "seed", "rng", "random_seed")
#: what each kind of owner's doc says of a RandomStream, after the parameter's own sentence
SEED_DOCS = {
    "splitter": "`None`: fresh randomness, a new split every call. `42`: the same split every call. "
                "`RandomStream(42)`: different splits in a reproducible sequence, the same on every device.",
    "fit": "Also takes a `RandomStream`: each fit draws its next seed from the stream, so repeated fits differ in a "
           "reproducible sequence, and inside a search, a cross-validation function or a meta-estimator every fit "
           "draws its own seed (an integer gives every fit the same seed). IterativeImputer, the conformal classes and "
           "the causal estimators give every fit of their estimator within one of their calls the same seed, as "
           "the per-step and per-fold copies of the libraries they follow each start from a copy of the generator; "
           "a Bagging sets its members' seeds from its own.",
    "made": "Also takes a `RandomStream`: the seed is drawn from the stream when the object is made.",
    "call": "Also takes a `RandomStream`: each call draws its next seed from the stream, so repeated calls differ in a "
            "reproducible sequence.",
}


def seed_param_docs(params, owner):
    """The RandomStream sentence of `owner` (SEED_DOCS) added to the doc of each seed parameter, in one place for every
    class, method and function; a parameter that is refused or read by nothing keeps its own words."""
    for p in params:
        if (isinstance(p, dict) and p.get("name") in SEED_PARAMS and isinstance(p.get("doc"), str) and p["doc"]
                and p.get("type") != "refuse_unless_default" and "unused" not in p["doc"]):
            # the manifest gives it the forms of several kinds, "estimator" among them (`manifest_param`), so every
            # language takes the stream object itself where it takes a value of several kinds (Go Opt[Value], Rust
            # impl Into<Value>, Mojo Value), not by name only
            p["_stream"] = True
            if "RandomStream" not in p["doc"]:
                p["doc"] = p["doc"].rstrip() + " " + SEED_DOCS[owner]


def seed_docs(e):
    """`seed_param_docs` of one estimator: a splitter or sampler (family SPLIT), a class that fits, a class that reads
    its seed when it is made (core/seed_stream.mojo `seed_class_draws`), and its methods' own seed keywords."""
    methods = [m for m in e.get("methods", []) if isinstance(m, dict)]
    drawing = {"CONFORMAL": ("fit", "fit_conformalize"), "EXPLAIN": ("shap_values",), "CAUSAL": ("match",)}
    fits = any(m.get("op") in ("FIT", "PARTIAL_FIT") or m.get("name") in drawing.get(e.get("_family_name"), ())
               for m in methods)
    if e.get("_family_name") == "SPLIT":  # (a splitter; ParameterSampler and the resampling methods draw per call)
        owner = "splitter" if any(m.get("name") == "split" for m in methods) else "call"
    else:
        owner = "fit" if fits else "made"
    seed_param_docs(e.get("params", []), owner)
    for m in methods:
        seed_param_docs(m.get("params", []), "call")


def load_all():
    """`load`, with the function schemas (tools/ops/gen_function_schema.py) and the constants: (estimators,
    functions, constants, schema hash); the hash covers all three (the manifest body)."""
    del _PROBLEMS[:]
    core_words_agree()
    families = family_numbers()
    routed = routed_families()
    abi = abi_numbers()
    _ABI.clear()
    _ABI.update(abi)
    estimators = []
    for path in sorted(SCHEMA_DIR.glob("*.json")):
        if path.name == VERIFY_LANES_FILE:
            # genfix3 (core-verify-commands W-VC2): the core verify's own lanes, no estimator file (`check_verify_lanes`)
            continue
        doc = parse_json(path)
        if doc is None:
            continue
        expand_copies(doc, path)
        fam = check_file(doc, path, families)
        if fam is None:
            continue
        changes = check_file_changes_state(doc, path.name)
        refused_methods = check_refused_methods(doc, path.name)
        for e in doc["estimators"]:
            if not isinstance(e, dict):
                problem(path.name, "an estimator is an object")
                continue
            e["_file"] = path.name
            e["_changes_state"] = changes  # (lane w937a: `method_changes_state`)
            e["_refused_methods"] = refused_methods.get(e.get("name"), {})
            if "alias_of" in e:
                estimators.append(e)
                continue
            e["_family"] = families[fam]
            e["_family_name"] = fam
            # lane w696: MOJOLEARN'S OWN MULTI-DEVICE PARAMETERS LAST, for every row (`own_params_last`)
            e["params"] = own_params_last(e.get("params"), "%s %s" % (path.name, e.get("name")))
            sparse_answers_in_order(e.get("methods"))
            e["_devices"] = list(e.get("devices", doc.get("devices", [])))
            e["_modes"] = list(doc.get("modes", []))
            e["_file_doc"] = {"devices": doc.get("devices", [])}
            estimators.append(e)
    estimators = resolve_aliases(estimators)
    # audit w622a: the table order is append-only (TABLE_ORDER_NAME's note), before any reader takes an index
    # lane w640 (S4): the layer declaration classes made from the Sequential method rows (`declaration_estimators`);
    # lane w650 (S6): the loss classes made from the configure row's "losses" (`loss_estimators`), after the
    # declarations. Lane w968: table_order.txt names them like any estimator added (`table_order` GENERATED), so an
    # estimator appended no longer moves their indexes (it rebuilt the NN_LAYER unit every time); the ones it does
    # not name come after every estimator, declarations first, as before
    estimators = table_order(estimators, generated=declaration_estimators(families) + loss_estimators(families))
    for e in estimators:
        check_estimator(e, e.pop("_file_doc", {"devices": e.get("_devices", [])}))
        e["_routed"] = e.get("_family") in routed
        seed_docs(e)
        alias_docs(e)
    functions = function_schema_module().load_functions(module_view(), estimators, abi)
    # genfix (round 5): THE ONE PLACE the loaded schemas are kept for every reader of this module: gen_function_schema
    # (whichever module instance calls it: its __main__ or the one function_schema_module loads, or a test's) reads
    # the estimators from here for its estimator cases, and made_by_problems the function paths for made_by
    LOADED["estimators"] = estimators
    LOADED["function_paths"] = frozenset(str(f.get("_path")) for f in functions if isinstance(f, dict))
    check_estimator_refs(estimators, functions)
    # lane VERIFY-COVER: the core verify's lanes need every estimator read (genfix2, W-LO6: and the functions, whose
    # state a make may be)
    check_conformance_verify(estimators, functions)
    LOADED["verify_lanes"] = check_verify_lanes(estimators, functions)
    constants = load_constants()
    if not _PROBLEMS:
        for e in estimators:
            e["_methods"] = [method_words(m, abi) for m in e["methods"]]
            # C60 (lane sparse W.1): a method whose sparse rule is not refuse takes the caller's sparse descriptor
            # (SCHEMA_INPUT_SPARSE or-ed into its inputs mask)
            e["_methods"] = [words if words is None or not sparse_rule_of(e, m)
                             or sparse_rule_of(e, m)["rule"] == "refuse"
                             else (words[0], words[1], words[2] | INPUT_BITS["sparse"]) + tuple(words[3:])
                             for m, words in zip(e["methods"], e["_methods"])]
            e["_outputs"] = {m["name"]: output_words(m, abi) for m in e["methods"] if "outputs" in m}
            e["_attributes"] = [attribute_words(a, abi) for a in e["attributes"]]
    names = [e.get("name") for e in estimators]
    if len(set(names)) != len(names):
        problem("core/schema", "an estimator name appears twice: %s" % sorted(n for n in names if names.count(n) > 1))
    if _PROBLEMS:
        raise SchemaError("%d rule-zero problems:\n" % len(_PROBLEMS) + "\n".join("RULE ZERO " + x for x in _PROBLEMS))
    give_class_words(estimators)
    return estimators, functions, constants, schema_hash(manifest_body(estimators, functions, constants))


# ---- methods and attributes as table words


def method_words(m, abi):
    """(op, fit_output, inputs mask, output form, output dtype, role) of a JSON method (raises SchemaError; `abi`
    None: check the forms only)."""
    if m.get("op") == "NAMES":
        # decision (a): no member call; a RESULT of one TEXT field (SCHEMA_DTYPE_TEXT 5)
        return None if abi is None else (OP_NAMES, 0, INPUT_BITS["no_x"], OUTPUT_FORMS["result"], 5, ROLES["values"])
    if "admit" in m:
        # lane wire-gen (C59): no X, no y, no option words: the reader hands the finals, the array block and the dst
        # block to the member (WIRE_WAVE1_CONTRACT.md A3.4); the method's form is "result" (its data / tensors fields
        # go to the call's RESULT), its outputs are the C55 lists (`method_pass3_lines`)
        if abi is None:
            return None
        return abi["OP_" + m["op"]], 0, INPUT_BITS["no_x"], OUTPUT_FORMS["result"], 0, ROLES["values"]
    mask = 0
    has_x = False
    for spec in m["inputs"]:
        if not isinstance(spec, str):
            raise SchemaError("input %r is a string" % (spec,))
        if SCALAR_RE.match(spec):
            mask |= INPUT_BITS["scalars"]
            continue
        found = INPUT_RE.match(spec)
        if not found:
            raise SchemaError("input %r is name:F32[...] / y:I32codes[...] / y:labels[...] (? optional), or a scalar "
                              "h / steps / start / end:int (spec 0.9)" % spec)
        name, dtype, dims = found.group(1), found.group(2), found.group(3).split(",")
        if name == "X":
            # lane M-NBR SHARED NEED 2 (audit-p3-m-nbr 2): an optional X ("X:F32[n,d]?", Python's X=None:
            # radius_neighbors / radius_neighbors_graph) is an X-less call when not given (NO_X beside X)
            has_x = found.group(4) != "?"
            mask |= INPUT_BITS["X"]
            if len(dims) == 3:
                mask |= INPUT_BITS["x3"]
            if m.get("x_rank4"):
                # lane wiring-core (parity-main G17 W1): the method's "X:F32[n,d]" may also be given as a rank-4 array
                # (n, c, h, w), which an adapter passes as its n x (c * h * w) matrix (C order): MOJOLEARN_INPUT_X4
                if len(dims) != 2:
                    raise SchemaError("x_rank4 is on a method whose X is \"X:F32[n,d]\"")
                mask |= INPUT_BITS["x4"]
        elif name == "y":
            mask |= INPUT_BITS["y"]
            if found.group(4) == "?":
                mask |= INPUT_BITS["y_optional"]  # lane P3-W1B: the core refuses a missing y without it
            if len(dims) == 1 and dtype != "batch":
                # lane old-python-core r2 F1: a vector y; a column-vector y is raveled with a DataConversionWarning
                mask |= INPUT_BITS["y_vector"]
            if dims == ["s", "o"] and dtype == "F32":
                # w12-audit: a forecaster's series y; a rank-1 y is ONE series (the core lays it 1 x n)
                mask |= INPUT_BITS["y_series"]
        else:
            mask |= INPUT_BITS[name]
        if dtype == "batch":
            # audit-p3-m-xcl X3: y as the caller gave it (no cast, no encoding): SCHEMA_INPUT_Y_RAW
            if name != "y":
                raise SchemaError("only y is a raw batch (\"y:batch[...]\")")
            mask |= INPUT_BITS["y_raw"]
        if dtype in ("given", "C64") and name != "X":
            # W2-GEN (audit-p3-n-prophet X4, audit-p3-n-sigspec G2): only X is taken as given / complex64
            raise SchemaError("only X is \"X:given[...]\" or \"X:C64[...]\"")
        if dtype in ("I32codes", "labels"):
            if name not in ("y", "classes"):
                raise SchemaError("only y (and classes) hold class codes or labels")
            if name == "y":
                mask |= INPUT_BITS["codes"]
                if dtype == "labels":
                    mask |= INPUT_BITS["labels"]  # numeric labels too: the core encodes them (lane CORE-ADMIT)
    if not has_x:
        mask |= INPUT_BITS["no_x"]
    if "outputs" in m and "output" not in m:
        # pass 3 (2.6): several outputs; the method's own form and dtype are its FIRST output's (the one dst of
        # mojolearn_member_call; the second is the member's call.y, lane R1 D8); a RESULT method (data outputs) has
        # the form SCHEMA_OUTPUT_RESULT (D9)
        first = m["outputs"][0] if isinstance(m["outputs"], list) and m["outputs"] else {}
        kind0 = first.get("kind", "array") if isinstance(first, dict) else "array"
        if kind0 == "state":
            # lane wire-gen (A3.5): a new state from an export block: a RESULT method's, its words int64
            first = dict(first, dtype="I64")
        allowed = OUTPUT_DTYPES + (DATA_DTYPES if kind0 in ("data", "state") else ())
        if not isinstance(first, dict) or first.get("dtype") not in allowed:
            raise SchemaError("outputs[0] has a dtype of %s" % " ".join(allowed))
        form = "scalar" if kind0 == "scalar" else ("result" if kind0 in ("data", "state") else "rows")
        dtype = -1 if first["dtype"] in ("labels", "entry") or abi is None else dtype_code(abi, first["dtype"])
        role = first.get("role", "values")
        if role not in ROLES:
            raise SchemaError("role %r (%s)" % (role, " | ".join(ROLES)))
        if abi is None:
            return None
        fit_output = abi["OP_" + m["fit_output"]] if "fit_output" in m else 0
        return abi["OP_" + m["op"]], fit_output, mask, OUTPUT_FORMS[form], dtype, ROLES[role]
    if m.get("output") == "self":
        form, dtype = "self", -1
    else:
        found = OUTPUT_RE.match(str(m.get("output")))
        if not found:
            raise SchemaError("output %r is self, a dtype or dtype[rows,cols] (labels[n]: the fit's labels)" % (
                m.get("output"),))
        form = "rows" if found.group(2) else "scalar"
        dtype = -1 if found.group(1) == "labels" or abi is None else dtype_code(abi, found.group(1))
    role = m.get("role", "values")
    if role not in ROLES:
        raise SchemaError("role %r (%s)" % (role, " | ".join(ROLES)))
    if abi is None:
        return None
    fit_output = abi["OP_" + m["fit_output"]] if "fit_output" in m else 0
    return abi["OP_" + m["op"]], fit_output, mask, OUTPUT_FORMS[form], dtype, ROLES[role]


def _block_number(text, abi):
    """MEMBER_BLOCK_NAME (+ k) of "NAME" / "NAME+k" (C26)."""
    found = re.match(r"^([A-Z][A-Z0-9_]*)(?:\+(\d+))?$", str(text))
    if not found:
        raise SchemaError("block %r is \"NAME\" or \"NAME+k\" (a MEMBER_BLOCK_ suffix)" % (text,))
    if abi is None:
        return 0
    if "BLOCK_" + found.group(1) not in abi:
        raise SchemaError("block %r is not a MEMBER_BLOCK_" % (text,))
    return abi["BLOCK_" + found.group(1)] + int(found.group(2) or 0)


def attribute_words(a, abi):
    """(source, block, index, rank, dtype, extra) of a JSON attribute; extra: the C26 fields (as_dtype, negate,
    arg0, arg1, text, constant, zero_at). Raises SchemaError; `abi` None: check the forms only."""
    if a.get("param") or "class_value" in a:
        # lane integ2 (nn2b2 W2): an attribute Python answers from the construction (`"param": true`: get_params'
        # value of that name) or from the class (`"class_value"`: a constant text); manifest only (the adapters answer
        # it); the C reader refuses it naming get_params (SCHEMA_ATTR_PENDING)
        if a.get("param") and (a["param"] is not True or "class_value" in a):
            raise SchemaError("param takes true (no class_value beside it)")
        if "class_value" in a and not isinstance(a["class_value"], str):
            raise SchemaError("class_value is the text the class answers")
        extra = {"as_dtype": -1, "negate": False, "arg0": 0, "arg1": 0, "constant": 0.0, "zero_at": -1,
                 "when_at": -1, "when_in": [], "rank_at": -1, "rank_by": [],
                 "text": ("NotImplementedError: mojolearn core C API: %s is %s: the adapter answers it" % (
                     a.get("name"), "the construction's value (get_params)" if a.get("param")
                     else "the class's constant %r" % a.get("class_value")))}
        return ATTR_SOURCES["pending"], 0, 0, 0, -1, extra
    if isinstance(a.get("list"), dict) and "count_of" in a["list"]:
        # lane integ2 (nn2b2: Adafactor.state, one {row_var|variance, col_var} dict per parameter): a list counted by
        # a construction value has no C reader form; manifest only, the C reader refuses it naming state_dict
        spec = a["list"]
        if not isinstance(spec.get("count_of"), str) or not isinstance(spec.get("per_item", []), list):
            raise SchemaError("list {\"count_of\": <param>, \"per_item\": [names]}")
        extra = {"as_dtype": -1, "negate": False, "arg0": 0, "arg1": 0, "constant": 0.0, "zero_at": -1,
                 "when_at": -1, "when_in": [], "rank_at": -1, "rank_by": [],
                 "text": ("NotImplementedError: mojolearn core C API: %s is one item per %s: read it with "
                          "state_dict()" % (a.get("name"), spec["count_of"]))}
        return ATTR_SOURCES["pending"], 0, 0, 1, -1, extra
    dtype_name = a.get("dtype")
    if dtype_name not in DTYPES:
        raise SchemaError("dtype %r (%s)" % (dtype_name, " ".join(DTYPES)))
    shape = a.get("shape", "")
    if not isinstance(shape, str) or not (shape == "scalar" or re.match(r"^\[[a-z0-9_,+*]+\]$", shape)):
        raise SchemaError("shape %r is \"scalar\" or \"[a,b]\"" % (shape,))
    rank = 0 if shape == "scalar" else len(shape.strip("[]").split(","))
    extra = {"as_dtype": -1, "negate": bool(a.get("negate")), "arg0": 0, "arg1": 0, "text": None, "constant": 0.0,
             "zero_at": -1, "when_at": -1, "when_in": [], "rank_at": -1, "rank_by": []}
    if "when_word" in a:
        # lane AUDIT-RSCE: {"at": NEW word index, "in": [its values for which the attribute exists]}; otherwise the
        # reader refuses it as Python's AttributeError (core/member_schema_run.mojo `schema_attribute_read`)
        ww = a["when_word"]
        if (not isinstance(ww, dict) or set(ww) != {"at", "in"} or not _is_int(ww["at"]) or ww["at"] < 0
                or not isinstance(ww["in"], list) or not ww["in"] or not all(_is_int(v) for v in ww["in"])):
            raise SchemaError("when_word is {\"at\": a NEW word index, \"in\": [its whole values]}")
        extra["when_at"] = int(ww["at"])
        extra["when_in"] = [int(v) for v in ww["in"]]
    if isinstance(a.get("none_unless_word"), (dict, list)):
        # lane parity-wiring: when_word's condition, an unmet one read as None (SCHEMA_PRESENT_NONE_UNLESS_WORD,
        # written with the other present bits by estimator_lines); round 2: a second condition OR-ed (when2_*)
        conds = a["none_unless_word"] if isinstance(a["none_unless_word"], list) else [a["none_unless_word"]]
        extra["when_at"] = int(conds[0].get("at", -1))
        extra["when_in"] = [int(v) for v in conds[0].get("in", [])]
        if len(conds) > 1:
            extra["when2_at"] = int(conds[1].get("at", -1))
            extra["when2_in"] = [int(v) for v in conds[1].get("in", [])]

    def dt():
        if abi is None or dtype_name in ("labels", "text"):
            return -1
        return dtype_code(abi, dtype_name)
    if "shape_by_word" in a:
        # audit-p3-m-mix S1: the attribute's rank chosen by a NEW word's value (GaussianMixture covariances_ by
        # covariance_type): {"at": NEW word, "shapes": [shape of value 0, of value 1, ...]}; the static rank stays
        # "shape"'s, which must be one of them (SchemaAttribute.rank_at / rank_by, W1C-CORE; the C entry
        # mojolearn_estimator_attribute_shape answers the state's)
        sb = a["shape_by_word"]
        if (not isinstance(sb, dict) or set(sb) != {"at", "shapes"} or not _is_int(sb["at"]) or sb["at"] < 0
                or not isinstance(sb["shapes"], list) or not sb["shapes"]
                or not all(isinstance(s, str) and (s == "scalar" or re.match(r"^\[[a-z0-9_,+*]+\]$", s))
                           for s in sb["shapes"]) or shape not in sb["shapes"]):
            raise SchemaError("shape_by_word is {\"at\": a NEW word index, \"shapes\": [\"scalar\" / \"[a,b]\" per "
                              "value 0, 1, ...]}, the attribute's \"shape\" one of them")
        extra["rank_at"] = int(sb["at"])
        extra["rank_by"] = [0 if s == "scalar" else len(s.strip("[]").split(",")) for s in sb["shapes"]]
    if "c_pending" in a:
        extra["text"] = a["c_pending"]
        return ATTR_SOURCES["pending"], 0, 0, rank, dt(), extra
    if a.get("result"):
        # lane GENFIX3: a meta-estimator's RESULT attribute; mojolearn_estimator_attribute refuses it (the reader's
        # SCHEMA_ATTR_PENDING text) naming the call that serves it, mojolearn_estimator_result
        extra["text"] = ("NotImplementedError: mojolearn core C API: %s is a RESULT: read it with "
                         "mojolearn_estimator_result(state, '%s')" % (a["name"], a["name"]))
        return ATTR_SOURCES["pending"], 0, 0, rank, dt(), extra
    if "none" in a:
        # audit-p3-n-rand N-1 (W2-GEN; SCHEMA_ATTR_NONE): always Python's None, fitted or not; a scalar, no block
        if a["none"] is not True or rank != 0:
            raise SchemaError("none takes true, on a scalar attribute (Python's None: nothing to read)")
        return ATTR_SOURCES["none"], 0, 0, 0, (5 if dtype_name == "text" else dt()), extra
    if a.get("text_block"):
        # audit-p3-n-surv SN-TEXT (W2-GEN): the member's export block holds UTF-8 values, each NUL-ended (MEMBER_U8);
        # the reader's U8-view branch answers them as the one TEXT form
        if dtype_name != "text" or "text_codes" in a or "block" not in a or rank > 1:
            raise SchemaError("text_block takes true, on a scalar or vector attribute of dtype \"text\" read from a "
                              "block (no text_codes)")
        return ATTR_SOURCES["block"], _block_number(a["block"], abi), 0, rank, 5, extra  # SCHEMA_DTYPE_TEXT
    if "new_words" in a:
        # lane M-XNB SN1: {"from": k, "count_at": i}: NEW words k .. k + words[i] - 1 (SCHEMA_ATTR_NEW_WORDS)
        spec = a["new_words"]
        if (not isinstance(spec, dict) or set(spec) != {"from", "count_at"} or not _is_int(spec["from"])
                or not _is_int(spec["count_at"]) or spec["from"] < 0 or spec["count_at"] < 0 or rank != 1
                or dtype_name != "F64"):
            raise SchemaError("new_words is {\"from\": k, \"count_at\": i}, on a float64 vector attribute")
        extra["arg0"], extra["arg1"] = spec["from"], spec["count_at"]
        return ATTR_SOURCES["new_words"], 0, 0, rank, dt(), extra
    if "mode_text" in a:
        # lane M-NB SN3: the state's route mode as TEXT ('identical' / 'fast'), Python's numeric_mode_
        # (SCHEMA_ATTR_MODE_TEXT)
        if a["mode_text"] is not True or dtype_name != "text" or rank != 0:
            raise SchemaError("mode_text takes true, on a scalar attribute of dtype \"text\"")
        return ATTR_SOURCES["mode_text"], 0, 0, 0, 5, extra  # SCHEMA_DTYPE_TEXT
    if "fit_copied" in a:
        # W1C-CORE (M-NB SN4): whether the fit's input was copied by the core's cast (input_copied_), one U8 byte
        # (SCHEMA_ATTR_FIT_COPIED; refused before a fit)
        if a["fit_copied"] is not True or dtype_name != "U8" or rank != 0:
            raise SchemaError("fit_copied takes true, on a scalar attribute of dtype \"U8\"")
        return ATTR_SOURCES["fit_copied"], 0, 0, 0, dt(), extra
    if "state" in a:
        # W1C-CORE (decision (d)): a NEW state handle made from the export block's spec words (word 0 the member kind),
        # a list of them with "list" (SCHEMA_ATTR_STATE; read through mojolearn_estimator_result, a handle field)
        if a["state"] is not True or dtype_name != "I64" or any(k in a for k in (
                "row", "at", "column", "columns", "stride", "block_dim", "part", "codes_as_labels",
                "list_from", "as", "text_codes")):
            raise SchemaError("state takes true, on an I64 attribute of a whole block (a list of them with \"list\")")
        if "list" in a:
            spec = a["list"]
            if not isinstance(spec, dict) or not set(spec) <= LIST_KEYS or ("count" in spec) == ("count_at" in spec):
                raise SchemaError("list is {\"count\": n} or {\"count_at\": i} (SCALARS[i]), with \"step\"")
            extra["list_count"] = spec.get("count", 0)
            extra["list_count_at"] = spec.get("count_at", 0)
            extra["list_step"] = spec.get("step", 1)
            extra["list_dtypes"] = []
            extra["list_cycle"] = False
        if "state_family" in a:
            # audit-p3-n-surv SN-STATE (W2-GEN; SchemaAttribute.state_family / state_fitted, W2-CORE)
            extra["state_family"] = a["state_family"]
        if "state_family" in a or "state_fitted" in a:
            # (lane wire-gen2, lack-a3 W16: state_fitted is written whenever given, not only under state_family)
            extra["state_fitted"] = int(a.get("state_fitted", 0))
        if "state_blocks" in a:
            # lack-a3 W16: the import block names of each item (SchemaAttribute.state_blocks)
            extra["state_blocks"] = [_block_number(b, abi) for b in a["state_blocks"]]
        return ATTR_SOURCES["state"], _block_number(a.get("block"), abi), 0, rank, dt(), extra
    if "constant" in a or "constant_text" in a:
        if "constant_text" in a:
            if dtype_name != "text" or rank != 0:
                raise SchemaError("constant_text is a scalar of dtype \"text\"")
            extra["text"] = a["constant_text"]
        else:
            if not _is_number_word(a["constant"]):
                raise SchemaError("constant is a number")
            extra["constant"] = number_of(a["constant"])
        return ATTR_SOURCES["constant"], 0, 0, rank, dt(), extra
    if dtype_name == "text":
        # pass 3 (C_LIBRARY_PASS3_SPEC.md 2.6; lane R1 D12 SCHEMA_ATTR_TEXT_CODES): a whole block of codes, value k
        # printed as text_codes[code] (SchemaAttribute.texts), dtype SCHEMA_DTYPE_TEXT
        if "block" not in a or any(k in a for k in ("row", "at", "column", "columns", "stride", "block_dim",
                                                    "part", "codes_as_labels", "list_from", "list", "as")):
            raise SchemaError("dtype \"text\" is a constant_text's, a c_pending attribute's or a whole block's of "
                              "codes (\"text_codes\")")
        names = a.get("text_codes")
        # (audit-p3-n-nlme S2: a code's text may be "": covariance_message_ is '' when the step succeeded; one at least
        # is not)
        if not (isinstance(names, list) and names and all(isinstance(x, str) for x in names) and any(names)):
            raise SchemaError("a text attribute of a block gives text_codes, the text of each code")
        if rank > 1:
            raise SchemaError("a text attribute is a scalar or a vector of texts")
        extra["names"] = list(names)
        return ATTR_SOURCES["text_codes"], _block_number(a["block"], abi), 0, rank, 5, extra  # SCHEMA_DTYPE_TEXT
    if "text_codes" in a:
        raise SchemaError("text_codes belongs to an attribute of dtype \"text\"")
    if a.get("labels") or (dtype_name == "labels" and "codes_as_labels" not in a):
        if not (a.get("labels") is True and dtype_name == "labels" and rank == 1):
            raise SchemaError("the classes of a labelled fit are \"labels\": true, dtype \"labels\", a vector")
        return ATTR_SOURCES["labels"], 0, 0, rank, -1, extra
    if "shape_query" in a:
        if a["shape_query"] not in SHAPE_QUERIES or rank != 0 or dtype_name != "I64":
            raise SchemaError("a shape query is a scalar I64 of features | outputs | classes | rows")
        return ATTR_SOURCES["shape"], 0, SHAPE_QUERIES[a["shape_query"]], rank, dt(), extra
    block = _block_number(a.get("block"), abi)
    if "as" in a:
        if a["as"] not in AS_DTYPES:
            raise SchemaError("as %r (I64 | BOOL | I32 | F64)" % (a["as"],))
        if a["as"] == "I32" and dtype_name != "F32":
            raise SchemaError("as \"I32\" relabels a float32 block's int32 words: dtype \"F32\" only")
        if a["as"] == "F64" and dtype_name not in ("F32", "F64"):
            raise SchemaError("as \"F64\" widens a float block's values to float64: dtype \"F32\" (or a scalar F64)")
        if a["as"] in ("I64", "I32", "F64"):
            extra["as_dtype"] = abi[a["as"]] if abi is not None else 0
        else:
            extra["as_dtype"] = AS_DTYPES[a["as"]]
    if "refuse_unless_zero" in a:
        extra["zero_at"] = a["refuse_unless_zero"].get("at", -1)
        extra["zero_text"] = a["refuse_unless_zero"].get("text", "")
    if "repeat_rows_of" in a:
        # audit-p3-m-xnb SN3: element "at" of the block once per row of block repeat_rows_of (SCHEMA_ATTR_REPEAT;
        # LogisticRegressionCV C_: the chosen C once per row of coef_)
        if not _is_int(a.get("at")) or a["at"] < 0 or rank != 1 or dtype_name != "F64":
            raise SchemaError("repeat_rows_of goes with \"at\" on a float64 vector attribute")
        extra["arg0"], extra["arg1"] = int(a["at"]), _block_number(a["repeat_rows_of"], abi)
        return ATTR_SOURCES["repeat"], block, 0, rank, dt(), extra
    if "row" in a:
        return ATTR_SOURCES["row"], block, int(a["row"]), rank, dt(), extra
    if "at" in a:
        return ATTR_SOURCES["at"], block, int(a["at"]), rank, dt(), extra
    if "column" in a:
        if not _is_int(a["column"]):
            raise SchemaError("column is a column index")
        extra["arg0"] = a["column"]
        return ATTR_SOURCES["column"], block, 0, rank, dt(), extra
    if "columns" in a:
        found = re.match(r"^SCALARS:(\d+)$", str(a["columns"]))
        if not found:
            raise SchemaError("columns is \"SCALARS:k\" (the first SCALARS[k] columns)")
        extra["arg0"] = int(found.group(1))
        return ATTR_SOURCES["columns"], block, 0, rank, dt(), extra
    if "stride" in a:
        if not (isinstance(a["stride"], list) and len(a["stride"]) == 2 and all(_is_int(x) for x in a["stride"])):
            raise SchemaError("stride is [offset, step]")
        extra["arg0"], extra["arg1"] = a["stride"]
        return ATTR_SOURCES["stride"], block, 0, rank, dt(), extra
    if "block_dim" in a:
        if a["block_dim"] not in ("rows", "cols"):
            raise SchemaError("block_dim is rows / cols")
        extra["arg0"] = 0 if a["block_dim"] == "rows" else 1
        return ATTR_SOURCES["block_dim"], block, 0, rank, dt(), extra
    if "part" in a:
        if not (isinstance(a["part"], list) and len(a["part"]) == 2 and all(_is_int(x) for x in a["part"])):
            raise SchemaError("part is [i, n]")
        extra["arg0"], extra["arg1"] = a["part"]
        return ATTR_SOURCES["part"], block, 0, rank, dt(), extra
    if "codes_as_labels" in a:
        if a["codes_as_labels"] is not True:
            raise SchemaError("codes_as_labels takes true")
        return ATTR_SOURCES["codes_as_labels"], block, 0, rank, dt(), extra
    if "list_from" in a:
        # the words of the block from element k to its end, a vector (spec 2.5 "Also", afam1-e2 A6: SCHEMA_ATTR_LIST_FROM)
        if not _is_int(a["list_from"]) or a["list_from"] < 0 or rank != 1:
            raise SchemaError("list_from is an element index, on a vector attribute (\"[k]\")")
        extra["arg0"] = a["list_from"]
        return ATTR_SOURCES["list_from"], block, 0, rank, dt(), extra
    if "list" in a:
        # pass 3 (C_LIBRARY_PASS3_SPEC.md 2.6 "list / tuple attributes": coefs_, category_count_, graph_; lane R1 D12
        # SchemaAttribute list_count / list_count_at / list_step / list_dtypes): item i is the whole block
        # `block + i * step`; the count is fixed ({"count": n}) or the float64 word SCALARS[count_at]; "dtypes" each
        # item's dtype (default the attribute's); "shape" is one item's
        spec = a["list"]
        if not isinstance(spec, dict) or not set(spec) <= LIST_KEYS or ("count" in spec) == ("count_at" in spec):
            raise SchemaError("list is {\"count\": n} or {\"count_at\": i} (SCALARS[i]), with \"step\" and \"dtypes\"")
        if "count" in spec and (not _is_int(spec["count"]) or spec["count"] < 1):
            raise SchemaError("list.count is a positive count")
        if "count_at" in spec and (not _is_int(spec["count_at"]) or spec["count_at"] < 0):
            raise SchemaError("list.count_at is an element of SCALARS")
        if "step" in spec and (not _is_int(spec["step"]) or spec["step"] < 1):
            raise SchemaError("list.step is a positive block step")
        dtypes = spec.get("dtypes", [])
        if not isinstance(dtypes, list) or not all(d in DTYPES[:5] or d == "text" for d in dtypes):
            raise SchemaError("list.dtypes lists each item's dtype (%s text)" % " ".join(DTYPES[:5]))
        if spec.get("cycle") is not None and (spec["cycle"] is not True or not dtypes):
            # audit-p3-n-prophet X5: a dict's items (name, value, ...): item i's dtype is dtypes[i % len]
            raise SchemaError("list.cycle is true and repeats list.dtypes (a dict's items: name, value)")
        extra["list_count"] = spec.get("count", 0)
        extra["list_count_at"] = spec.get("count_at", 0)
        extra["list_step"] = spec.get("step", 1)
        # ("text": SCHEMA_DTYPE_TEXT 5, a member-held TEXT item: audit-p3-n-prophet X5)
        extra["list_dtypes"] = [(5 if d == "text" else abi[d]) if abi is not None else 0 for d in dtypes]
        extra["list_cycle"] = spec.get("cycle") is True
        return ATTR_SOURCES["list"], block, 0, rank, dt(), extra
    return ATTR_SOURCES["block"], block, 0, rank, dt(), extra


def schema_hash(body):
    """THE SCHEMA HASH: the first 60 bits of the SHA-256 of the canonical JSON (keys sorted, no spaces, UTF-8) of
    the manifest's ADAPTER-VISIBLE body (`manifest_body`), never of the JSON files as written: it changes when and
    only when data an adapter is generated from changes. A positive int64 the library (SCHEMA_HASH), the header
    (MOJOLEARN_SCHEMA_HASH) and the manifest carry, so an adapter generated from other data refuses at load."""
    canonical = json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return int(hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:15], 16)


#: WHAT A SAVED STATE'S MEANING DEPENDS ON (audit w1113a), of a class's description: the class, how its named values become
#: the member's words, and the model file its fit is written to. Its parameters and its stored attributes are read whole but
#: for the keys below. Its methods, documentation, devices, modes, tags and test keys are not here: a state saved before
#: one of those changed means what it meant
STATE_KEYS = ("name", "_family_name", "kind", "role", "words", "fixed", "slots", "fixed_slots", "mode_word", "derived_words",
              "y_by_param", "classes_option", "unlabeled", "y_outputs", "aux_lent", "aux_slot", "unknown_kept", "constructs",
              "model_file")
#: the keys of a parameter or an attribute that say nothing of a kept value: documentation, how a caller writes it
UNSAVED_KEYS = {"doc", "note", "aliases", "default_python", "items", "ints_exact", "keyword_only", "command_default",
                "python_hidden", "python_pending", "python_var_kwargs", "python_tuple", "python_method", "python_dict_flatten"}
#: the keys (with every "*_text" and "*_texts") whose text is what a refusal says, or the place of a function: that there is
#: one counts (a value accepted before may be refused now), its wording and its place do not
SAID_KEYS = {"text", "refused", "hook"}


def state_meaning(value, said=False):
    """VALUE of a parameter's description without what a saved value does not depend on (UNSAVED_KEYS, the generator's own
    "_" keys), a text of SAID_KEYS as whether there is one."""
    if isinstance(value, dict):
        return {k: state_meaning(v, said or k in SAID_KEYS or k.endswith(("_text", "_texts")))
                for k, v in value.items() if k not in UNSAVED_KEYS and not k.startswith("_")}
    if isinstance(value, (list, tuple)):
        return [state_meaning(v, said) for v in value]
    return bool(value) if said and isinstance(value, str) else value


def class_meaning(e):
    """What a saved state of estimator `e` depends on in its description (STATE_KEYS, its parameters and its attributes by
    name, so their order says nothing)."""
    return {"class": {k: e[k] for k in STATE_KEYS if k in e},
            "finish": "finish" in e, "route_words": sorted(e.get("route_words") or {}),
            "params": {p["name"]: state_meaning(p) for p in e["params"]},
            "attributes": {a["name"]: {k: v for k, v in a.items() if k not in UNSAVED_KEYS and not k.startswith("_")}
                           for a in e["attributes"]}}


def give_class_words(estimators):
    """THE WORD OF ONE CLASS (`_schema_word`, core/member_schema_types.mojo SchemaEstimator.schema_word): `schema_hash` of
    what a saved state of the class means (`class_meaning`). It changes with a parameter, its default or its kinds, and with
    a stored attribute's form; an edit of the documentation, of a refusal's wording, of a method or of a verify test leaves
    it, so the states users saved before still load. It holds nothing of another class, so one family's edit writes no
    other family's rows: a saved state carries the words of every class it holds, the one its None stands for
    ("default_estimator") included (core/member_meta_archive.mojo `_hold_named`), never the library's."""
    for e in estimators:
        e["_schema_word"] = schema_hash(class_meaning(e))


def mask_of(names, bits):
    out = 0
    for n in names:
        out |= bits[n]
    return out


# ---- THE TABLE (core/member_schema_table.mojo)

HEAD = '''# SPDX-License-Identifier: Apache-2.0
# GENERATED by tools/ops/gen_member_schema.py from core/schema/*.json; do not edit (edit the JSON and rerun).
"""The estimator schema table (core/member_schema_types.mojo; read by core/member_schema.mojo). Also the generated
dispatch of the estimator finish functions (`schema_finish`, C18) and parameter hooks (`schema_hook`, C16): pure
functions of their arguments, no state (a second image compiling this file in holds no state of them)."""
from std.math import inf, nan
from core.member_schema_types import (
    SchemaValue, SchemaParam, SchemaEstimator, SchemaMethod, SchemaAttribute, SchemaCond, SchemaForm, SchemaGate,
    SchemaArray, schema_kind_texts,
%s
)
'''


def head_imports():
    names = sorted(set(core_words()) - {"SCHEMA_VALUE_KINDS"})
    lines = []
    line = "   "
    for n in names:
        if len(line) + len(n) + 2 > 116:
            lines.append(line)
            line = "   "
        line += " " + n + ","
    lines.append(line)
    return "\n".join(lines)


def c_name(name):
    return re.sub(r"[^A-Z0-9]", "", name.upper())


def _what(text):
    return re.sub(r"[^A-Z0-9]", "_", text.upper())


def const_name(e, p, what):
    """SCHEMA_TEXT_<ESTIMATOR>_<PARAM>_<WHAT>; a method keyword's PARAM is <METHOD>_<PARAM> (`_method`). Lane W1C-GEN:
    a param whose name differs from a sibling's only in case (functions/tsa.json kpss_test's d and D) is marked
    _CAP_ for its upper-case letters, so the two never share a constant. Lane schema-compact: no constant of this
    name is emitted any more; it is the logical key of a text in `Texts` (its pool entry and the proof that the pool
    gives the text back), and nothing outside the generator names it."""
    name = p["name"]
    siblings = [q.get("name") for q in (target_params(e, p) if "_method" in p else e.get("params", []))
                if isinstance(q, dict)]
    if name != name.lower() and any(s != name and isinstance(s, str) and s.upper() == name.upper() for s in siblings):
        name = "".join(("CAP_" + c) if c.isupper() else c for c in name)
    name = (p["_method"] + "_" + name) if "_method" in p else name
    return "SCHEMA_TEXT_%s_%s_%s" % (c_name(e["name"]), _what(name), what)


#: the two slots a pooled kind text may hold (core/member_schema_types.mojo SCHEMA_PARAM_SLOT / SCHEMA_OWNER_SLOT)
PARAM_SLOT = "{@P}"
OWNER_SLOT = "{@E}"
SLOT_MARK = "{@"


def _slot_words(text, word, slot):
    """`text` with every whole-word `word` (no letter, digit, _, { or } beside it) written as `slot`."""
    if not word:
        return text
    return re.sub(r"(?<![A-Za-z0-9_{])%s(?![A-Za-z0-9_}])" % re.escape(word), slot, text)


def slot_template(text, param, owner):
    """The pooled form of a kind text: the param's name, then its owner's name, as slots (`slot_fill` inverts it)."""
    return _slot_words(_slot_words(text, param, PARAM_SLOT), owner, OWNER_SLOT)


def slot_fill(template, param, owner):
    """What core/member_schema_types.mojo `_schema_kind_text` makes of a pool entry: the owner slot, then the param
    slot, replaced (String.replace: every occurrence, left to right) when the entry holds one."""
    if PARAM_SLOT in template or OWNER_SLOT in template:
        return template.replace(OWNER_SLOT, owner).replace(PARAM_SLOT, param)
    return template


class Texts:
    """THE TEXT POOL of a table (lane schema-compact, 2026-12-10): every distinct text (or kind-text template) once,
    as `comptime <prefix><n>: StaticString`, in first-use order. `items` keeps every logical name the table used to
    declare a constant for (SCHEMA_TEXT_<ESTIMATOR>_<PARAM>_<WHAT>, `const_name`) with its text: the generator
    proves from it that the pool gives back each one byte for byte (`prove`), and a name given two texts is still
    refused. Nothing outside the table names a pool entry."""

    def __init__(self, prefix="_T"):
        self.prefix = prefix
        self.items = {}   # logical name -> the text users see
        self.uses = {}    # logical name -> (pool index, param word, owner word); words None: no slot fill
        self.pool = {}    # pooled text -> its index

    def _pooled(self, name, text, entry, param, owner):
        if not isinstance(text, str):
            raise SchemaError("text %s is not a string: %r" % (name, text))
        if SLOT_MARK in text:
            raise SchemaError("text %s holds %r, the pool's slot mark: %r" % (name, SLOT_MARK, text))
        old = self.items.get(name)
        if old is not None and old != text:
            raise SchemaError("text constant %s is given two texts: %r and %r" % (name, old, text))
        self.items[name] = text
        index = self.pool.setdefault(entry, len(self.pool))
        self.uses[name] = (index, param, owner)
        return "%s%d" % (self.prefix, index)

    def add(self, name, text):
        """The expression of a text a field holds as written (no slot): `String(<pool entry>)`."""
        return "String(%s)" % self._pooled(name, text, text, None, None)

    def kind(self, name, text, param, owner):
        """The pool entry of a kind text, the param's and its owner's names as slots (`schema_kind_texts` fills
        them from p.name and e.name, which the table builds from these same words)."""
        # audit schema-compact: a slot word holding a brace, the mark, a quote or a backslash is refused outright (a
        # brace could join a neighbour into a slot mark; a quote or backslash is escaped in the literal), not only
        # when the proof below happens to catch it
        for word in (param, owner):
            if not isinstance(word, str) or not word or any(c in word for c in '{}@"\\'):
                raise SchemaError("text %s: the slot word %r is not a plain name" % (name, word))
        return self._pooled(name, text, slot_template(text, param, owner), param, owner)

    def expr(self, name):
        """The table's expression for logical text `name` as `add` wrote it (the tests' reading)."""
        return "String(%s%d)" % (self.prefix, self.uses[name][0])

    def entries(self):
        """The pool in index order."""
        return sorted(self.pool, key=self.pool.get)

    def prove(self):
        """Every logical text, recomputed from the pool the way the core reads it, is the text users see: else the
        generation fails (the conformance cases compare refusals byte for byte)."""
        entries = self.entries()
        for name, (index, param, owner) in self.uses.items():
            made = entries[index] if param is None else slot_fill(entries[index], param, owner)
            if made != self.items[name]:
                raise SchemaError("the text pool gives %s as %r, not %r" % (name, made, self.items[name]))

    def lines(self):
        """The pool's comptime lines (after `prove`)."""
        self.prove()
        return ["comptime %s%d: StaticString = %s" % (self.prefix, k, mojo_str(text))
                for k, text in enumerate(self.entries())]


def emit_range(lines, v, field, r, texts, const):
    lines.append("    %s.has_%s = True" % (v, field))
    lines.append("    %s.%s = %s" % (v, field, mojo_float(r["value"])))
    lines.append("    %s.%s_inclusive = %s" % (v, field, "True" if r["inclusive"] else "False"))
    lines.append("    %s.%s_text = %s" % (v, field, texts.add(const, r["text"])))


def emit_cond_table(lines, e):
    """e.conds in their compiled order (children first)."""
    for k, c in enumerate(e["_conds"]):
        lines.append("    var c%d = SchemaCond(%s, %d)" % (k, c["op"], c["param"]))
        if c["other"] >= 0:
            lines.append("    c%d.other = %d" % (k, c["other"]))
        for t in c["texts"]:
            lines.append("    c%d.texts.append(%s)" % (k, mojo_str(t)))
        for x in c["numbers"]:
            lines.append("    c%d.numbers.append(%s)" % (k, mojo_float(x)))
        for child in c["children"]:
            lines.append("    c%d.children.append(%d)" % (k, child))
        lines.append("    e.conds.append(c%d^)" % k)


def cond_of(e, node, owner, stage):
    """The index of a cond compiled during emission (the same compile as the check: `compile_cond`)."""
    return compile_cond(node, e, owner, stage, "%s (emission)" % e["name"])


def mojo_param(lines, p, v, e, j, texts, target, hooks):
    """One param's table lines (every field of spec 2.2 its JSON sets; the reader's defaults hold for the rest)."""
    t = p["type"]
    reads = READS.get(t, "SCHEMA_IGNORED")  # a GBDT pending type: the C path refuses the estimator first
    # lane schema-compact: the stages come with the constructor (SchemaParam(name, reads, stage, value_stage)).
    # `value_stage` stays a local: the range_when, gate and when conds below compile at it (audit schema-compact:
    # the lane dropped the local with its old line and the generator raised NameError on the first gated param)
    value_stage = p.get("value_stage", p["stage"])
    lines.append("    var %s = SchemaParam(%s, %s, %s, %s)" % (v, mojo_str(p["name"]), reads, STAGES[p["stage"]],
                                                          STAGES[value_stage]))
    default = p.get("default")
    if "default_number" in p:
        lines.append("    %s.default_value = SchemaValue(SCHEMA_VALUE_FLOAT, %s, String(\"\"))" % (
            v, mojo_float(p["default_number"])))
    elif isinstance(default, list):
        if default:
            lines.append("    var %s_default: List[Float64] = [%s]" % (v, ", ".join(mojo_float(float(x))
                                                                                    for x in default)))
        else:
            lines.append("    var %s_default = List[Float64]()" % v)
        lines.append("    %s.default_value = SchemaValue(%s_default^)" % (v, v))
    else:
        kind, number, text = value_words(default)
        lines.append("    %s.default_value = SchemaValue(%s, %s, String(%s))" % (v, kind, mojo_float(number),
                                                                               mojo_str(text)))
    # lane schema-compact: the kind texts as ONE row call (core/member_schema_types.mojo `schema_kind_texts`), each a
    # pool entry whose param / owner names are slots the core fills from p.name and e.name (`Texts.kind`); "" none
    row = list(kind_texts(p))
    if len(row) > VALUE_KIND_COUNT or any(not isinstance(x, str) for x in row):
        raise SchemaError("%s: %d kind texts (at most %d strings)" % (p["name"], len(row), VALUE_KIND_COUNT))
    row += [""] * (VALUE_KIND_COUNT - len(row))
    if any(row):
        owner = e.get("_mojo_name", e["name"])  # the name the table's SchemaEstimator(...) is built with
        lines.append("    schema_kind_texts(%s, e.name, %s)" % (v, ", ".join(
            texts.kind(const_name(e, p, "KIND%d" % k), text, p["name"], owner) if text else '""'
            for k, text in enumerate(row))))
    # packs (spec 0.8)
    packs = param_packs(p)
    for n, (kind, index) in enumerate(packs):
        if n == 1:  # the second split32 target (the CNN layout seed)
            lines.append("    %s.packs2.append(%d)" % (v, index))
            continue
        if kind == "state_words":
            # lane wire-gen (nn3 WIRING 4, WIRE_WAVE1_CONTRACT.md A4 SchemaParam.state_word): the reader packs the
            # nested state's five words from its handle; no pack code
            lines.append("    %s.state_word = %d" % (v, index))
            continue
        if kind == "word_bits_option":
            # lane wire-gen2 (lack-b3 W-SRC; SchemaParam.handle_option, contract B5): the reader writes the given
            # state's C handle bits into option word `index` (0 for None); no pack code
            if p.get("type") != "estimator":
                raise SchemaError("%s: pack word_bits_option is an estimator param's (lack-b3 W-SRC)" % p["name"])
            lines.append("    %s.handle_option = %d" % (v, index))
            continue
        lines.append("    %s.pack = %s" % (v, PACKS["word" if kind == "option" else kind]))
        if kind == "word_and_bits":
            lines.append("    %s.index = %d" % (v, index[0]))
            lines.append("    %s.index2 = %d" % (v, index[1]))
        elif kind != "append_slot":
            lines.append("    %s.index = %d" % (v, index))
    for key, field in (("low_bits", "low_bits"), ("none_flag_word", "none_flag_word"),
                       ("none_flag_bit", "none_flag_bit"), ("fresh_word", "fresh_word"),
                       # W2-GEN: audit-p3-n-mixbayes R2-A (SchemaParam.cols_word), audit-p3-n-prophet X3
                       # (SchemaParam.datetime_word)
                       ("cols_word", "cols_word"), ("datetime_word", "datetime_word"),
                       # lane w560-array-params (SchemaParam.rank_word / dtype_word)
                       ("rank_word", "rank_word"), ("dtype_word", "dtype_word")):
        if key in p:
            lines.append("    %s.%s = %d" % (v, field, p[key]))
    if "none_flag_value" in p:
        lines.append("    %s.none_flag_value = %s" % (v, mojo_float(p["none_flag_value"])))
    if p.get("keep") is False:
        lines.append("    %s.keep_value = False" % v)  # lane wire-gen2 (A10.4): the record keeps no copy
    # lane wire5-gen (core-params W1, NOT_IN_CORE rows 11 / 12): the core writes a structured value's JSON text
    # (SchemaParam.json_text) and lifts a list of dicts into states of a class (SchemaParam.dict_lift)
    if p.get("json_text"):
        lines.append("    %s.json_text = True" % v)
    if p.get("tree_structure"):
        lines.append("    %s.tree_structure = True" % v)  # lane adapters-thin (row 6): digest's TREE, made its text
    # lane adapters-thin (rows 25, 26): MOJOLEARN_VALUE_UNTYPED's rule reads the value type's int / float words (1 an int
    # and no float, 2 both, 0 no int). The core derives them from kind_texts (INT / FLOAT taken: "" text); written
    # here only where the stated value type says otherwise, so R's and MATLAB's rule is the manifest's, verbatim
    want = untyped_rule_of(p)
    if want != untyped_rule_implied(p):
        lines.append("    %s.untyped_rule = %d" % (v, want))
    parts = untyped_parts_of(p)
    if parts:
        # lane core-forms (B5): the container words an UNTYPED numeric array or text is read by (SchemaParam
        # .untyped_parts; core/member_untyped.mojo `_untyped_container`), the manifest's value type as R and MATLAB read it
        lines.append("    %s.untyped_parts = %d" % (v, parts))
    if p.get("positions"):
        lines.append("    %s.positions = True" % v)  # lane wiring-core: get_param answers it in the state's base
    if p.get("positions_text"):
        # (w408a) the words refusing a 1-based caller's TEXT value of this positions param (SchemaParam.positions_text)
        lines.append("    %s.positions_text = String(%s)" % (v, mojo_str(p["positions_text"])))
    if p.get("positions_keys"):
        # (w408a) a numeric-keyed dict's keys are positions (SchemaParam.positions_keys)
        lines.append("    %s.positions_keys = True" % v)
    if p.get("flat_matrix"):
        # (audit w560a) the member reads an n x m array from this count_tail row's flat tail (SchemaParam.flat_matrix)
        lines.append("    %s.flat_matrix = True" % v)
    if str(p.get("value", "")).split("|")[0].strip().startswith("tuple"):
        # lane thin7-core (item 1 (h)): a numbers value of this param is a tuple where a language tells the two apart
        lines.append("    %s.numbers_tuple = True" % v)
    if p.get("python_dict_lift"):
        lines.append("    %s.dict_lift = String(%s)" % (v, mojo_str(p["python_dict_lift"])))
    if t in ("numbers", "number_list", "int_list"):
        lines.append("    %s.length = %d" % (v, p.get("length", -1)))
        if "length_text" in p:
            lines.append("    %s.length_text = %s" % (v, texts.add(const_name(e, p, "LENGTH"), p["length_text"])))
    elif "length_text" in p:
        lines.append("    %s.length_text = %s" % (v, texts.add(const_name(e, p, "LENGTH"), p["length_text"])))
    if "finite_float32_text" in p:
        lines.append("    %s.finite32_text = %s" % (v, texts.add(const_name(e, p, "FINITE32"), p["finite_float32_text"])))
    if "increasing_float32_text" in p:
        lines.append("    %s.increasing32_text = %s" % (v, texts.add(const_name(e, p, "INCREASING32"),
                                                                  p["increasing_float32_text"])))
    if p.get("float32"):
        lines.append("    %s.round32 = True" % v)
    for key, field in (("truncate", "truncate"), ("nan_refused", "nan_refused"), ("integral_only", "integral_only"),
                       ("text_of_any", "text_of_any"), ("int_code", "int_code"),
                       ("truthy_otherwise", "truthy_otherwise"), ("required", "required"),
                       ("python_pending", "python_pending"),
                       ("fit_only", "fit_only"),  # audit-p3-m-xdec S1 (SchemaParam.fit_only, W1C-CORE)
                       # lane leftovers-a (rt-classical X): a function param before "*" in its signature, set by
                       # gen_function_schema.py `params_lines` (a missing one is a missing POSITIONAL argument)
                       ("_positional", "positional"),
                       # lane w10-glcm: a method keyword after "*" (a missing one is a missing KEYWORD-ONLY argument)
                       ("keyword_only", "keyword_only"),
                       ("hook_default", "hook_default")):  # sfix-gbdt (SchemaParam.hook_default)
        if p.get(key):
            lines.append("    %s.%s = True" % (v, field))
    # (w470, 2026-12-17: the `alias_fixed` line went with the last alias that fixed a param, HostStandardScaler)
    if _is_int(p.get("unknown_code")):
        # lane parity-wiring (parity-main G14 W11): THE DEFERRED ENUM: a text that is no spelling packs this code and
        # the member refuses it in its own words at its own stage (SchemaParam.has_unknown_code / unknown_code)
        lines.append("    %s.has_unknown_code = True" % v)
        lines.append("    %s.unknown_code = %s" % (v, mojo_float(p["unknown_code"])))
    if "none" in p and t != "tensor":
        # (a tensor param's "none": true is its None kind text "": `kind_texts`, lane wire-gen)
        lines.append("    %s.none_number = %s" % (v, mojo_float(p["none"])))
    for key, field in (("min", "low"), ("max", "high")):
        if key in p:
            emit_range(lines, v, field, p[key], texts, const_name(e, p, field.upper()))
    for text, code in p.get("spellings", {}).items():
        lines.append("    %s.spellings.append(%s)" % (v, mojo_str(text)))
        lines.append("    %s.codes.append(%s)" % (v, mojo_float(code)))
    for text, code in p.get("fast_spellings", {}).items():
        lines.append("    %s.fast_spellings.append(%s)" % (v, mojo_str(text)))
        lines.append("    %s.fast_codes.append(%s)" % (v, mojo_float(code)))
    for text, refusal in p.get("refused", {}).items():
        lines.append("    %s.refused.append(%s)" % (v, mojo_str(text)))
        lines.append("    %s.refused_texts.append(%s)" % (v, texts.add(const_name(e, p, "REFUSED_" + _what(text)),
                                                                     refusal)))
    if t in ("mode", "device") and "enum_text" not in p:
        lines.append("    %s.enum_text = %s" % (v, texts.add(const_name(e, p, "ENUM"),
                                                            MODE_TEXT if t == "mode" else DEVICE_TEXT)))
    if "enum_text" in p:
        lines.append("    %s.enum_text = %s" % (v, texts.add(const_name(e, p, "ENUM"), p["enum_text"])))
    refuse_if = p.get("refuse_if")
    if refuse_if == "truthy":
        lines.append("    %s.refuse_truthy = True" % v)
    elif refuse_if == "falsy":
        lines.append("    %s.refuse_falsy = True" % v)
    elif refuse_if == "differs_from_default":
        lines.append("    %s.refuse_differs = True" % v)
    if "refuse_text" in p:
        lines.append("    %s.refuse_text = %s" % (v, texts.add(const_name(e, p, "REFUSE"), p["refuse_text"])))
    if "requires" in p:
        lines.append("    %s.requires = %s" % (v, mojo_str(p["requires"]["param"])))
        lines.append("    %s.requires_text = %s" % (v, texts.add(const_name(e, p, "REQUIRES"), p["requires"]["text"])))
    if "count_text" in p:
        lines.append("    %s.count_text = %s" % (v, texts.add(const_name(e, p, "COUNT"), p["count_text"])))
    names = [q["name"] for q in target_params(e, p)]
    if "range_after" in p:
        lines.append("    %s.range_after = %d" % (v, names.index(p["range_after"])))
    # (stage and value_stage: the constructor line above, lane schema-compact)
    if "also_stage" in p:
        # audit-p3-n-geo S-A (SchemaParam.also_stage, W2-CORE)
        lines.append("    %s.also_stage = %s" % (v, STAGES[p["also_stage"]]))
    if "truncate_at" in p:
        lines.append("    %s.truncate_stage = %s" % (v, STAGES[p["truncate_at"]["stage"]]))
        lines.append("    %s.truncate_after = %d" % (v, names.index(p["truncate_at"]["after"])))
    for text in p.get("c_refused", {}):
        lines.append("    %s.c_refused.append(%s)" % (v, mojo_str(text)))
        lines.append("    %s.c_refused_texts.append(%s)" % (v, texts.add(const_name(e, p, "C_REFUSED_" + _what(text)),
                                                                       p["c_refused"][text])))
    # C2, C3: text readings
    if "text_read" in p:
        lines.append("    %s.text_read = %d" % (v, {"int": 1, "float": 2}[p["text_read"]]))
    for key, field, what in (("text_parsed_text", "text_parsed_text", "PARSED"), ("whole_text", "whole_text", "WHOLE"),
                             ("finite_text", "finite_text", "FINITE"), ("nan_text", "nan_text", "NAN"),
                             ("float32_finite", "float32_finite_text", "F32FINITE"),
                             ("subnormal32_text", "subnormal32_text", "SUBNORMAL"),
                             ("unread_text", "unread_text", "UNREAD"), ("nonnegative_text", "nonnegative_text", "NONNEG"),
                             ("sum_one_text", "sum_one_text", "SUMONE"), ("empty_text", "empty_text", "EMPTY"),
                             ("element_text", "element_text", "ELEMENT"),
                             # lane wiring-rows (parity-main G02 W2)
                             ("element_type_text", "element_type_text", "ELEMENTTYPE"),
                             ("c_refuse_unless_default", "c_refuse_default_text", "CREFUSE"),
                             ("rows_text", "rows_text", "ROWS"), ("fitted_rows_text", "fitted_rows_text", "FITTEDROWS"),
                             ("width_text", "width_text", "WIDTH"), ("ndim_text", "ndim_text", "NDIM"),
                             # lane w560-array-params (SchemaParam.rank_text)
                             ("rank_text", "rank_text", "RANK")):
        if key in p:
            lines.append("    %s.%s = %s" % (v, field, texts.add(const_name(e, p, what), p[key])))
    if "str_as_sequence" in p:
        s = p["str_as_sequence"]
        lines.append("    %s.seq_element = %d" % (v, {"int": 1, "float": 2}[s["element"]]))
        lines.append("    %s.seq_length = %d" % (v, s.get("length", -1)))
        if "length_text" in s:
            lines.append("    %s.seq_length_text = %s" % (v, texts.add(const_name(e, p, "SEQLEN"), s["length_text"])))
        if "element_text" in s:
            lines.append("    %s.seq_element_text = %s" % (v, texts.add(const_name(e, p, "SEQELEM"),
                                                                       s["element_text"])))
        lines.append("    %s.seq_then = %d" % (v, {"value": 0, "kind_text": 1}[s["then"]]))
    # C14 number readings
    if "excluded" in p:
        for x in p["excluded"]["values"]:
            lines.append("    %s.excluded.append(%s)" % (v, mojo_float(x)))
        lines.append("    %s.excluded_text = %s" % (v, texts.add(const_name(e, p, "EXCLUDED"), p["excluded"]["text"])))
    if "clamp_min" in p:
        lines.append("    %s.has_clamp = True" % v)
        lines.append("    %s.clamp_min = %s" % (v, mojo_float(p["clamp_min"])))
    if "relaxed_by" in p:
        r = p["relaxed_by"]
        lines.append("    %s.relax_cond = %d" % (v, cond_of(e, r["if"], j, p.get("value_stage", p["stage"]))))
        lines.append("    %s.relax_floor = %s" % (v, mojo_float(r.get("floor", 0.0))))
        if r.get("min_inclusive"):
            lines.append("    %s.relax_inclusive = True" % v)
    # C12, C13
    if "fold" in p:
        lines.append("    %s.fold = %d" % (v, {"lower": 1, "strip_lower": 2}[p["fold"]]))
    elif t == "mode":
        lines.append("    %s.fold = 2" % v)  # C28: the MODE reading always folds strip_lower
    if "min_code" in p:
        lines.append("    %s.has_min_code = True" % v)
        lines.append("    %s.min_code = %s" % (v, mojo_float(p["min_code"]["value"])))
        lines.append("    %s.min_code_text = %s" % (v, texts.add(const_name(e, p, "MINCODE"), p["min_code"]["text"])))
    if "falsy_as" in p:
        lines.append("    %s.falsy_as = %d" % (v, {"default": 1, "none": 2}[p["falsy_as"]]))
    if "none_from" in p:
        lines.append("    %s.none_from = %d" % (v, names.index(p["none_from"])))
    # C10 conds
    if "read_when" in p:
        lines.append("    %s.read_when = %d" % (v, cond_of(e, p["read_when"], j, p["stage"])))
    if "range_when" in p:
        lines.append("    %s.range_when = %d" % (v, cond_of(e, p["range_when"], j, value_stage)))
    for k, entry in enumerate(p.get("when", [])):
        g = "%s_g%d" % (v, k)
        lines.append("    var %s = SchemaGate(%d)" % (g, cond_of(e, entry["if"], j, value_stage)))
        gate_texts = list(entry.get("kind_texts", []))
        if "none_text" in entry:
            gate_texts += [""] * (5 - len(gate_texts))
            gate_texts[4] = entry["none_text"]
        for kk, text in enumerate(gate_texts):
            if text:
                lines.append("    %s.check.kind_texts[%d] = %s" % (g, kk, texts.add(const_name(
                    e, p, "GATE%dKIND%d" % (k, kk)), text)))
        for key, field in (("min", "low"), ("max", "high")):
            if key in entry:
                emit_range(lines, g + ".check", field, entry[key], texts, const_name(e, p, "GATE%d%s" % (
                    k, field.upper())))
        if entry.get("nan_refused"):
            lines.append("    %s.check.nan_refused = True" % g)
        for word, value in sorted((entry.get("words") or {}).items(), key=lambda kv: int(kv[0])):
            lines.append("    %s.words_index.append(%d)" % (g, int(word)))
            lines.append("    %s.words_value.append(%s)" % (g, mojo_float(value)))
        if "text" in entry:
            lines.append("    %s.text = %s" % (g, texts.add(const_name(e, p, "GATE%d" % k), entry["text"])))
        lines.append("    %s.gates.append(%s^)" % (v, g))
    for k, entry in enumerate(p.get("refuse_when", [])):
        lines.append("    %s.refuse_conds.append(%d)" % (v, cond_of(e, entry["if"], j, p["stage"])))
        lines.append("    %s.refuse_cond_texts.append(%s)" % (v, texts.add(const_name(e, p, "REFUSE%d" % k),
                                                                         entry["text"])))
        # C40: one entry per refuse_conds entry, aligned (the reader reads refuse_first[k] beside refuse_conds[k])
        lines.append("    %s.refuse_first.append(%s)" % (v, "True" if entry.get("before_kind") else "False"))
    # C39 pack_also: one entry in each of the three lists per JSON entry
    for entry in p.get("pack_also", []):
        cond = cond_of(e, entry["when"], j, value_stage) if "when" in entry else -1
        lines.append("    %s.also_word.append(%d)" % (v, entry["word"]))
        lines.append("    %s.also_cond.append(%d)" % (v, cond))
        lines.append("    %s.also_int.append(%s)" % (v, "True" if entry.get("int") else "False"))
    # C15 forms
    for k, f in enumerate(p.get("forms", [])):
        fv = "%s_f%d" % (v, k)
        lines.append("    var %s = SchemaForm(%s)" % (fv, ACCEPTS[f["accept"]]))
        for text, code in f.get("spellings", {}).items():
            lines.append("    %s.spellings.append(%s)" % (fv, mojo_str(text)))
            lines.append("    %s.codes.append(%s)" % (fv, mojo_float(code)))
        if "enum_text" in f:
            lines.append("    %s.enum_text = %s" % (fv, texts.add(const_name(e, p, "FORM%dENUM" % k), f["enum_text"])))
        checks = [key for key in ("min", "max", "nan_refused", "finite_text", "integral_only") if key in f]
        if checks:
            lines.append("    %s.has_check = True" % fv)
        for key, field in (("min", "low"), ("max", "high")):
            if key in f:
                emit_range(lines, fv + ".check", field, f[key], texts, const_name(e, p, "FORM%d%s" % (
                    k, field.upper())))
        if f.get("nan_refused"):
            lines.append("    %s.check.nan_refused = True" % fv)
        if f.get("integral_only"):
            lines.append("    %s.check.integral_only = True" % fv)
        if "finite_text" in f:
            lines.append("    %s.check.finite_text = %s" % (fv, texts.add(const_name(e, p, "FORM%dFINITE" % k),
                                                                         f["finite_text"])))
        for word, what in sorted((f.get("words") or {}).items(), key=lambda kv: int(kv[0])):
            lines.append("    %s.word_index.append(%d)" % (fv, int(word)))
            if what in FORM_WORDS:
                lines.append("    %s.word_what.append(%d)" % (fv, FORM_WORDS[what]))
                lines.append("    %s.word_const.append(0.0)" % fv)
            else:
                lines.append("    %s.word_what.append(4)" % fv)
                lines.append("    %s.word_const.append(%s)" % (fv, mojo_float(what)))
        if "text" in f:
            lines.append("    %s.text = %s" % (fv, texts.add(const_name(e, p, "FORM%d" % k), f["text"])))
        if "vector_text" in f:
            # lane parity-wiring (parity-large-c W1; SchemaForm.vector_text): an array form's refusal of a matrix
            lines.append("    %s.vector_text = %s" % (fv, texts.add(const_name(e, p, "FORM%dVECTOR" % k),
                                                              f["vector_text"])))
        if "fit_flag" in f:
            lines.append("    %s.fit_flag = SCHEMA_FIT_FLAG_%s" % (fv, f["fit_flag"].split(" ")[1]))
        lines.append("    %s.forms.append(%s^)" % (v, fv))
    if "hook" in p:
        lines.append("    %s.hook = %d" % (v, hooks.index(p["hook"]) + 1))
    for name in p.get("call_methods", []):
        # audit-p3-m-nbr 5 (W1C-CORE's SchemaParam.call_ops): (op, query or -1) pairs of the methods reading it
        words = e["_methods"][[m["name"] for m in e["methods"]].index(name)]
        query = next(m.get("query", -1) for m in e["methods"] if m["name"] == name)
        lines.append("    %s.call_ops.append(%d)" % (v, words[0]))
        lines.append("    %s.call_ops.append(%d)" % (v, query))
    reading_lines(lines, p, v, e, j, texts)
    # lane wire-gen (WIRE_WAVE1_CONTRACT.md A4): C52 a tensor id list, C58 a path, a BYTES value (A3.3), nn3's
    # named arrays delivered to a method
    if t == "tensor":
        if p.get("list"):
            lines.append("    %s.tensor_list = True" % v)
        if p.get("scalar_as_list") == "all":
            lines.append("    %s.tensor_scalar_list = True" % v)
    if "path" in p:
        lines.append("    %s.path = %d" % (v, PATH_CODES[p["path"]]))
    if p.get("bytes"):
        lines.append("    %s.takes_bytes = True" % v)
    if p.get("one_text"):
        lines.append("    %s.one_text = True" % v)  # lane w8-core: a TEXTS value refused (one str only)
    if p.get("settable"):
        # lane w4-core-owed: THE SETTABLE ATTRIBUTE (the param's attribute of the same name, set on the live state)
        if not any(a.get("name") == p["name"] for a in e.get("attributes", [])) and not e.get("constructs"):
            problem("%s.%s" % (e["name"], p["name"]), "settable needs an attribute of the same name")
        lines.append("    %s.settable = True" % v)
    if t in ("named_arrays", "held_arrays"):
        lines.append("    %s.delivered_by = %d" % (v, [m["name"] for m in e["methods"]].index(p["delivered_by"])))
    elif "delivered_by" in p:
        # lane wire6 (genfix3 G3-5): a dict param delivered by a method (LanguageModel.parameters -> the constructed
        # Sequential's load_registry; LanguageModelTrainer.parameters -> its own load_parameters) is a step of
        # the one-call construction too (core/member_construct_steps.mojo): its method's index, among the estimator's
        # own methods, else the constructed class's (`_delivered_made_index`, set by the C56 check)
        own_names = [m["name"] for m in e["methods"]]
        if p["delivered_by"] in own_names:
            lines.append("    %s.delivered_by = %d" % (v, own_names.index(p["delivered_by"])))
        elif "_delivered_made_index" in p:
            lines.append("    %s.delivered_by = %d" % (v, p["_delivered_made_index"]))
    # C6 lists
    if "length_rule" in p:
        lines.append("    %s.length_rule = 1" % v)
    if "element_min" in p:
        r = p["element_min"]
        lines.append("    %s.has_element_min = True" % v)
        lines.append("    %s.element_min = %s" % (v, mojo_float(r["value"])))
        lines.append("    %s.element_min_inclusive = %s" % (v, "True" if r["inclusive"] else "False"))
        lines.append("    %s.element_min_text = %s" % (v, texts.add(const_name(e, p, "ELEMMIN"), r["text"])))
    if "scalar_as_list" in p:
        lines.append("    %s.scalar_as_list = %d" % (v, {"all": 1, "float": 2, "int": 3}[p["scalar_as_list"]]))
    if p.get("scalar_from_size1"):
        lines.append("    %s.scalar_from_size1 = True" % v)  # lane old-python-core r2 F9
    if p.get("dict_keys") == "text":
        lines.append("    %s.dict_text_keys = True" % v)
    # C34
    if "element_range" in p:
        r = p["element_range"]
        lines.append("    %s.has_elem_range = True" % v)
        lines.append("    %s.elem_low = %s" % (v, mojo_float(r.get("min", "-inf"))))
        lines.append("    %s.elem_high = %s" % (v, mojo_float(r.get("max", "inf"))))
        if r.get("nondecreasing"):
            lines.append("    %s.elem_nondecreasing = True" % v)
        if r.get("nan_refused"):
            lines.append("    %s.nan_refused = True" % v)
        if "text" in r:
            lines.append("    %s.elem_text = %s" % (v, texts.add(const_name(e, p, "ELEMRANGE"), r["text"])))
        if "text_no_repr" in r:
            lines.append("    %s.elem_text_no_repr = %s" % (v, texts.add(const_name(e, p, "ELEMRANGENOREPR"),
                                                                        r["text_no_repr"])))
    if "requires_range" in p:
        # C44: the reader's own fields (core/member_schema.mojo `_requires_range`, value phase, while this param is
        # truthy), NO refuse_when entry (a refuse_when on "@self truthy" refused every value: lane AUDIT-READER #9)
        r = p["requires_range"]
        lines.append("    %s.req_param = %d" % (v, names.index(r["param"])))
        lines.append("    %s.req_low = %s" % (v, mojo_float(r["open_min"])))
        lines.append("    %s.req_high = %s" % (v, mojo_float(r["open_max"])))
        if r.get("increasing"):
            lines.append("    %s.req_increasing = True" % v)
        lines.append("    %s.req_text = %s" % (v, texts.add(const_name(e, p, "REQRANGE"), r["text"])))
    if isinstance(p.get("item_text"), str):
        # lane core10 (core-audit mechanism 5): a tuple / list value one of whose items is a bool or no number, refused
        # by the core in these words (core/member_schema.mojo `_kind_phase`; was python_capi `_numbers_items`)
        lines.append("    %s.item_text = %s" % (v, texts.add(const_name(e, p, "ITEMTEXT"), p["item_text"])))
    if p.get("undefined_any"):
        # lane core10 (core-audit mechanism 5): the param a function's "undefined_returns" names takes ANY value; one
        # that is no number (a str, None, a bool, a list) is read as its default, NaN (was python_capi `_number_or`)
        lines.append("    %s.undefined_any = True" % v)
    if p.get("array_block") and isinstance(p.get("list_one_text"), str) and _is_int(p.get("tuple_items")):
        # lane core10 (core-audit mechanism 6): a list of more than one tuple under this fit keyword refused by the
        # core (capi `_array_one_refusal`; was python_capi `_fit_keyword_arrays`' count)
        lines.append("    %s.tuple_items = %d" % (v, p["tuple_items"]))
        lines.append("    %s.list_one_text = %s" % (v, texts.add(const_name(e, p, "LISTONE"), p["list_one_text"])))
    lines.append("    %s.append(%s^)" % (target, v))


def reading_lines(lines, p, v, e, j, texts):
    """The table fields of the pass-3 readings (C_LIBRARY_PASS3_SPEC.md 3.3, C46-C51) with lane R1's names (D3,
    core/member_schema_types.mojo SchemaParam): est_roles (SCHEMA_ESTIMATOR_* codes) / est_role_text, est_needs /
    est_need_texts (aligned; "" the reader's words), est_default_name / est_default_keys / est_default_values,
    est_prefit / est_prefit_when (a cond index), est_named, est_allow_drop, est_allow_passthrough,
    grid_distributions, scorer_multi."""
    t = p["type"]
    if t not in READING_KEYS:
        return
    for role in p.get("roles", []):
        lines.append("    %s.est_roles.append(SCHEMA_ESTIMATOR_%s)" % (v, role.upper()))
    if "role_text" in p:
        lines.append("    %s.est_role_text = %s" % (v, texts.add(const_name(e, p, "ROLE"), p["role_text"])))
    for need in p.get("needs", []):
        lines.append("    %s.est_needs.append(%s)" % (v, mojo_str(need)))
        text = (p.get("need_texts") or {}).get(need, "")
        lines.append("    %s.est_need_texts.append(%s)" % (v, texts.add(const_name(e, p, "NEED_" + _what(need)), text)
                                                           if text else 'String("")'))
    d = p.get("default_estimator")
    if d is not None:
        lines.append("    %s.est_default_name = %s" % (v, mojo_str(d["name"])))
        for name, value in (d.get("params") or {}).items():
            lines.append("    %s.est_default_keys.append(%s)" % (v, mojo_str(name)))
            if isinstance(value, list):
                lines.append("    var %s_d%s: List[Float64] = [%s]" % (v, _what(name).lower(), ", ".join(
                    mojo_float(float(x)) for x in value)))
                lines.append("    %s.est_default_values.append(SchemaValue(%s_d%s^))" % (v, v, _what(name).lower()))
            else:
                kind, number, text = value_words(value)
                lines.append("    %s.est_default_values.append(SchemaValue(%s, %s, String(%s)))" % (
                    v, kind, mojo_float(number), mojo_str(text)))
    if p.get("fitted") == "prefit":
        lines.append("    %s.est_prefit = True" % v)
    if p.get("fitted", "clone") != "clone":
        # lane wire-gen (C53, WIRE_WAVE1_CONTRACT.md A4): SCHEMA_FITTED_PREFIT 1 (beside est_prefit) / _BORROW 2 /
        # _KEEP 3; the family and the classes a borrowed / kept state must have
        lines.append("    %s.est_fitted = %d" % (v, FITTED_CODES[p["fitted"]]))
    if "family" in p:
        lines.append("    %s.est_family = %d" % (v, family_of(p["family"])))
    for name in p.get("kinds", []):
        lines.append("    %s.est_kinds.append(%s)" % (v, mojo_str(name)))
    if "prefit_when" in p:
        lines.append("    %s.est_prefit_when = %d" % (v, cond_of(e, p["prefit_when"], j, p["stage"])))
    if p.get("named"):
        lines.append("    %s.est_named = True" % v)
    for word in p.get("allow", []):
        lines.append("    %s.est_allow_%s = True" % (v, word))
    if p.get("distributions"):
        lines.append("    %s.grid_distributions = True" % v)
    if p.get("multi"):
        lines.append("    %s.scorer_multi = True" % v)


def target_params(e, p):
    """The param list p belongs to (the estimator's, or its method's keywords)."""
    if "_method" in p:
        return next(m for m in e["methods"] if m["name"] == p["_method"]).get("params", [])
    return e["params"]


def method_params(m):
    """A method's keyword params, each marked with its method (`const_name`)."""
    return [dict(q, _method=m["name"]) for q in m.get("params", [])]


def method_options(m):
    """The option word count of a method's keyword params: past the highest word any of its packs takes
    (METHOD_PACK_WIDTH: option 1, split32 2, count_tail 1, matrix_words 3) or a none_flag_word names (lanes M-GP R2-2,
    M-XDEC G1); 0 none."""
    params = m.get("params", [])
    words = [k[1] + METHOD_PACK_WIDTH[k[0]] for q in params for k in param_packs(q)
             if k[0] in METHOD_PACK_WIDTH and _is_int(k[1])]
    words += [q["none_flag_word"] + 1 for q in params if _is_int(q.get("none_flag_word"))]
    # audit-p3-n-mixbayes R2-A: an array keyword's columns word
    words += [q["cols_word"] + 1 for q in params if _is_int(q.get("cols_word"))]
    # lane w560-array-params: an array keyword's rank and element type words
    words += [q[key] + 1 for q in params for key in ("rank_word", "dtype_word") if _is_int(q.get(key))]
    if any(k[0] == "count_tail" for q in params for k in param_packs(q)):
        # audit-p3-n-autoarima B (ii): a method with a tail: the view's sink holds EVERY fixed word before any tail is
        # appended (its union forms' words too), so a tail never lands on a later fixed word; a method without one
        # keeps its old count (a member may check it)
        words += [int(word) + 1 for q in params for f in (q.get("forms") or []) if isinstance(f, dict)
                  for word in (f.get("words") or {}) if re.match(r"^\d+$", str(word))]
    return max(words or [0])


def method_option_words(q):
    """{option word: pack kind} of one method keyword's packs (every word each covers, METHOD_PACK_WIDTH)."""
    out = {}
    for kind, index in (param_packs(q) if isinstance(q, dict) else []):
        if kind in METHOD_PACK_WIDTH and _is_int(index):
            for w in range(index, index + METHOD_PACK_WIDTH[kind]):
                out[w] = kind
    return out


def finish_refs(estimators):
    """The distinct finish functions, sorted: code k + 1 is the k-th (spec 2.3)."""
    return sorted({e["finish"] for e in estimators if "finish" in e})


def hook_refs(estimators):
    return sorted({p["hook"] for e in estimators for p in e["params"] + [q for m in e["methods"]
                                                                          for q in m.get("params", [])]
                   if "hook" in p})


def fit_flag_refs(estimators):
    out = {}
    for e in estimators:
        refs = [e["fit_flag"]] if "fit_flag" in e else []
        refs += [f["fit_flag"] for p in e["params"] for f in p.get("forms", []) if "fit_flag" in f]
        for ref in refs:
            name, value = flag_ref(ref, e["name"], "fit_flag")
            out[name] = value
    return out


def estimator_lines(i, e, texts, hooks, finishes):
    out = ["", "", "def _estimator_%d() -> SchemaEstimator:" % i,
           '    """%s (core/schema/%s; MEMBER_FAMILY_%s, kind %d)."""' % (e["name"], e["_file"], e["_family_name"],
                                                                       e["kind"])]
    out.append("    var e = SchemaEstimator(%s, %d, %d, %d)" % (mojo_str(e["name"]), e["_family"], e["kind"],
                                                               e["words"]))
    said = class_signature_text(e)  # lane w897: a Session's call of the class
    if said:
        out.append("    e.signature = %s" % mojo_str(said))
    out.append("    e.role = SCHEMA_ESTIMATOR_%s" % e["role"].upper())
    out.append("    e.devices = %d" % mask_of(e["_devices"], DEVICE_BITS))
    out.append("    e.modes = %d" % mask_of(e["_modes"], MODE_BITS))
    if not e["_routed"]:
        out.append("    e.routed = False")
    if "c_pending" in e:
        out.append("    e.c_pending = %s" % texts.add("SCHEMA_TEXT_%s_CPENDING" % c_name(e["name"]), e["c_pending"]))
    if "closed_text" in e:
        # lane core12 (last-g1 (a)): the class's words after close, answered by mojolearn_estimator_closed_text (a class
        # without them takes the core's one default, core/member_schema_types.mojo `schema_closed_text`)
        out.append("    e.closed_text = %s" % texts.add("SCHEMA_TEXT_%s_CLOSED" % c_name(e["name"]), e["closed_text"]))
    if "finish" in e:
        out.append("    e.finish = %d" % (finishes.index(e["finish"]) + 1))
    if "fit_flag" in e:
        out.append("    e.fit_flags = SCHEMA_FIT_FLAG_%s" % e["fit_flag"].split(" ")[1])
    if e.get("fixture", "shared") != "shared":
        out.append("    e.fixture = %d" % FIXTURES[e["fixture"]])
    if "mode_word" in e:
        out.append("    e.mode_word = %d" % e["mode_word"]["word"])
        out.append("    e.mode_identical = %s" % mojo_float(e["mode_word"]["identical"]))
        out.append("    e.mode_fast = %s" % mojo_float(e["mode_word"]["fast"]))
    for word, value in sorted(e.get("fixed", {}).items(), key=lambda kv: int(kv[0])):
        out.append("    e.fixed_index.append(%d)" % int(word))
        out.append("    e.fixed_value.append(%s)" % mojo_float(value))
    if "slots" in e:
        out.append("    e.slot_head = %d" % e["slots"]["head"])
        out.append("    e.slot_count = %d" % e["slots"]["count"])
        out.append("    e.count_word = %d" % e["slots"]["count_word"])
        for slot, value in sorted(e.get("fixed_slots", {}).items(), key=lambda kv: int(kv[0])):
            out.append("    e.fixed_slot_index.append(%d)" % int(slot))
            out.append("    e.fixed_slot_value.append(%d)" % value)
    for word in sorted((e.get("route_words") or {}), key=int):
        out.append("    e.route_words.append(%d)" % int(word))
    fit_options = max([k[1] + 1 for q in e["params"] for k in param_packs(q) if k[0] == "fit_option"] or [0])
    call_options = max([k[1] + 1 for q in e["params"] for k in param_packs(q) if k[0] == "call_option"] or [0])
    if fit_options:
        out.append("    e.fit_options = %d" % fit_options)
    if call_options:
        out.append("    e.call_options = %d" % call_options)
    # C41: y chosen by ONE param's final spelling (its "labels" spellings listed; any other takes float32 targets)
    for param, forms in sorted((e.get("y_by_param") or {}).items()):
        out.append("    e.y_by_param = %d" % [q["name"] for q in e["params"]].index(param))
        for spelling, form in forms.items():
            if form == "labels":
                out.append("    e.y_labels_spellings.append(%s)" % mojo_str(spelling))
    if "classes_option" in e:
        out.append("    e.classes_option = %d" % e["classes_option"])  # C42
    if e.get("unlabeled"):
        out.append("    e.unlabeled = True")  # C43
    if e.get("y_outputs"):
        out.append("    e.y_outputs = True")  # lane labels-2d: y may be rows x outputs labels
    if e.get("aux_lent"):
        out.append("    e.aux_lent = True")   # pass 3 (lane R1 D11)
    if e.get("aux_slot") == "eval_x":
        out.append("    e.aux_eval_x = True")  # M-MANI SN3 (W1C-CORE's SchemaEstimator.aux_eval_x)
    if (e.get("sklearn_tags") or {}).get("requires_fit") is False:
        # lane w15-audit (item 1): scikit-learn's requires_fit False (the manifest's tag, now read by the core too): a
        # call carrying nothing is never refused as not fitted (core/member_host_door.mojo `member_host_unfitted_first`)
        out.append("    e.requires_fit = False")
    # lane wire-gen (WIRE_WAVE1_CONTRACT.md A4): C59's admission function (documentation; the core dispatches by
    # family) and C56's constructed estimator (its table index)
    if "admit" in e:
        out.append("    e.admit = String(%s)" % mojo_str(e["admit"]))
    if "constructs" in e:
        out.append("    e.constructs = %d" % e["_constructs_index"])
    if "construct_input" in e:
        # lane wire5-gen (core-state W-CS3, NOT_IN_CORE row 28): the constructor takes the data and fits in the SAME
        # C call (mojolearn_estimator_new_with_block): the index of the fit method it runs (SchemaEstimator.construct_fit)
        fits = [k for k, m in enumerate(e["methods"]) if m.get("op") == "FIT"]
        if fits:
            out.append("    e.construct_fit = %d" % fits[0])
    if not any(p.get("keep") is False for p in e["params"]):
        # lane wire5-gen (leftovers3 W-LO18): no param drops its value, so the core skips _made_record's scan
        out.append("    e.drops_values = False")
    if not tree_params_of(e["params"] + [q for m in e["methods"] for q in (m.get("params") or [])]):
        # lane wire5-gen (WIRE_MOVE_CONTRACT.md A4, the CARE flag): no param the core JSON-encodes, lifts into groups or
        # reads as a grid, so a construction / set_params of this estimator skips that pass
        out.append("    e.tree_params = False")
    if e.get("unknown_kept") is True:
        # lane wiring-rows (parity-main G14 W10): an unknown keyword kept in the named values (make_scorer's **kwargs)
        out.append("    e.unknown_kept = True")
    if unknown_text_line("e", e):
        # lane core9 (nn-gaps2 FOR orchestrator 2): the class's own unknown-keyword refusal
        out.append(unknown_text_line("e", e))
    for j, p in enumerate(e["params"]):
        # lane w1057: the parameters' other names (SchemaEstimator.alias_names / alias_params), then the names refused
        for name in p.get("aliases") or ():
            out.append("    e.alias_names.append(String(%s))" % mojo_str(name))
            out.append("    e.alias_params.append(%d)" % j)
    for name, text in (e.get("refused_names") or {}).items():
        out.append("    e.refused_names.append(String(%s))" % mojo_str(name))
        out.append("    e.refused_texts.append(%s)" % texts.add(
            "SCHEMA_TEXT_%s_REFUSED_NAME_%s" % (c_name(e["name"]), c_name(name)), text))
    if "_schema_word" in e:  # (`give_class_words`: every estimator the generator loads)
        out.append("    e.schema_word = %d" % e["_schema_word"])
    if "check_fit" in e:
        # lane old-python-core r2 F7: check's fitted-state form (the old package's `_mojolearn_check_fit`): the method
        # index, its positional argument names and the compared attributes' indexes (emission order: e["methods"],
        # e["attributes"]); recipe/check_entry.mojo `_check_fitted` reads them
        c = e["check_fit"]
        out.append("    e.check_fit_method = %d" % [m.get("name") for m in e["methods"]].index(c["method"]))
        for name in c["arguments"]:
            out.append("    e.check_fit_arguments.append(String(%s))" % mojo_str(name))
        names = [a.get("name") for a in e["attributes"]]
        for name in c["fields"]:
            out.append("    e.check_fit_fields.append(%d)" % names.index(name))
    # the params, their conds compiled again into e["_conds"] in emission order (the check compiled them once
    # for its problems; the table's indexes are this compile's)
    e["_conds"] = []
    body = []
    for j, p in enumerate(e["params"]):
        body.append("    # %s" % p["name"])
        mojo_param(body, p, "p%d" % j, e, j, texts, "e.params", hooks)
    for word, rule in sorted((e.get("derived_words") or {}).items(), key=lambda kv: int(kv[0])):
        root = cond_of(e, {"any": [{"param": q, "none": False} for q in rule["any_not_none"]]}, None, "fit_data")
        body.append("    e.derived_index.append(%d)" % int(word))
        body.append("    e.derived_cond.append(%d)" % root)
    for k, (m, words) in enumerate(zip(e["methods"], e["_methods"])):
        body.append("    var m%d = SchemaMethod(%s, %d, %d, %d, %d, %d, %d)" % ((k, mojo_str(m["name"])) + words))
        said = member_signature_text(m)
        if said:
            body.append("    m%d.signature = %s" % (k, mojo_str(said)))
        if "query" in m:
            body.append("    m%d.query = %d" % (k, m["query"]))
        if m.get("score", "member") != "member":
            body.append("    m%d.score = SCHEMA_SCORE_%s" % (k, m["score"].upper()))
        if "c_pending" in m:
            body.append("    m%d.c_pending = %s" % (k, texts.add("SCHEMA_TEXT_%s_METHOD_%s_CPENDING" % (
                c_name(e["name"]), _what(m["name"])), m["c_pending"])))
        if m.get("params"):
            body.append("    m%d.options = %d" % (k, method_options(m)))
            listed = set(m.get("python_positional") or ())
            for j, q in enumerate(method_params(m)):
                body.append("    # %s.%s" % (m["name"], q["name"]))
                if (q.get("required") and q["name"] not in listed and m.get("op") == "FIT"
                        and "admit" not in m):
                    # lane w10-python (SchemaParam.keyword_only): a required fit keyword Python's signature puts after
                    # "*" (manifest_method's rule: a method param not in python_positional), missing in its words. An
                    # admit method's mark is its own "keyword_only" key (manifest_admit_method), emitted by mojo_param;
                    # the key is not repeated on a non-admit fit (gbdt.json OrderedRMSE.fit's permutation: derived).
                    # FIT methods only: the other ops' required keywords keep the positional words their member states
                    # and C smokes state (ARIMA.forecast steps; GARCH.simulate nobs, which python_positional lists)
                    q = dict(q, keyword_only=True)
                mojo_param(body, q, "m%d_p%d" % (k, j), e, j, texts, "m%d.params" % k, hooks)
        body += method_pass3_lines(e, m, k, texts)
        body.append("    e.methods.append(m%d^)" % k)
    for k, (a, words) in enumerate(zip(e["attributes"], e["_attributes"])):
        source, block, index, rank, dtype, extra = words
        body.append("    var a%d = SchemaAttribute(%s, %d, %d, %d, %d, %d)" % (k, mojo_str(a["name"]), source, block,
                                                                              index, rank, dtype))
        if extra["as_dtype"] != -1:
            body.append("    a%d.as_dtype = %d" % (k, extra["as_dtype"]))
        if extra["negate"]:
            body.append("    a%d.negate = True" % k)
        if extra["arg0"]:
            body.append("    a%d.arg0 = %d" % (k, extra["arg0"]))
        if extra["arg1"]:
            body.append("    a%d.arg1 = %d" % (k, extra["arg1"]))
        if extra["constant"]:
            body.append("    a%d.constant = %s" % (k, mojo_float(extra["constant"])))
        what = "PENDING" if source == ATTR_SOURCES["pending"] else "CONSTANT"
        if extra["text"] is not None:
            body.append("    a%d.text = %s" % (k, texts.add("SCHEMA_TEXT_%s_ATTR_%s_%s" % (
                c_name(e["name"]), _what(a["name"]), what), extra["text"])))
        if extra["when_at"] != -1:
            body.append("    a%d.when_at = %d" % (k, extra["when_at"]))
            for v in extra["when_in"]:
                body.append("    a%d.when_in.append(%d)" % (k, v))
        if extra.get("when2_at", -1) != -1:
            # lane parity-wiring round 2: the second condition, OR-ed (SchemaAttribute.when2_at / when2_in)
            body.append("    a%d.when2_at = %d" % (k, extra["when2_at"]))
            for v in extra["when2_in"]:
                body.append("    a%d.when2_in.append(%d)" % (k, v))
        if extra.get("rank_at", -1) != -1:
            # audit-p3-m-mix S1 (SchemaAttribute.rank_at / rank_by, W1C-CORE): the rank by a NEW word's value
            body.append("    a%d.rank_at = %d" % (k, extra["rank_at"]))
            for r in extra["rank_by"]:
                body.append("    a%d.rank_by.append(%d)" % (k, r))
        if extra["zero_at"] != -1:
            body.append("    a%d.zero_at = %d" % (k, extra["zero_at"]))
            body.append("    a%d.text = %s" % (k, texts.add("SCHEMA_TEXT_%s_ATTR_%s_ZERO" % (
                c_name(e["name"]), _what(a["name"])), extra["zero_text"])))
        # pass 3 (lane R1 D12): a text attribute's code texts; a list attribute's count, step and item dtypes
        for name in extra.get("names", []):
            body.append("    a%d.texts.append(%s)" % (k, mojo_str(name)))
        if source == ATTR_SOURCES["list"] or (source == ATTR_SOURCES["state"] and "list_count" in extra):
            body.append("    a%d.list_count = %d" % (k, extra["list_count"]))
            body.append("    a%d.list_count_at = %d" % (k, extra["list_count_at"]))
            body.append("    a%d.list_step = %d" % (k, extra["list_step"]))
            for d in extra["list_dtypes"]:
                body.append("    a%d.list_dtypes.append(%d)" % (k, d))
            if extra.get("list_cycle"):
                body.append("    a%d.list_cycle = True" % k)  # audit-p3-n-prophet X5 (SchemaAttribute.list_cycle)
        if "state_family" in extra:
            # audit-p3-n-surv SN-STATE (SchemaAttribute.state_family / state_fitted, W2-CORE)
            body.append("    a%d.state_family = %d" % (k, family_of(extra["state_family"])))
        if "state_fitted" in extra:
            body.append("    a%d.state_fitted = %d" % (k, extra["state_fitted"]))
        for b in extra.get("state_blocks", []):
            body.append("    a%d.state_blocks.append(%d)" % (k, b))  # lack-a3 W16
        if a.get("none_negative"):
            body.append("    a%d.none_negative = True" % k)  # lack-a3 W15 (SchemaAttribute.none_negative)
        if "none_sentinel" in a:
            # lane wire5-gen (core-labels-out W7, NOT_IN_CORE row 9): the integer the core answers as None
            # (SchemaAttribute.has_none_sentinel / none_sentinel; core/member_present.mojo, MOJOLEARN_PRESENT_OPTIONAL)
            body.append("    a%d.has_none_sentinel = True" % k)
            body.append("    a%d.none_sentinel = %d" % (k, a["none_sentinel"]))
        if a.get("dtype_from_block"):
            body.append("    a%d.dtype_from_block = True" % k)  # audit-p3-n-mixbayes R2-G (SchemaAttribute)
        if "ragged_lengths" in a:
            # lm1 G5 (lane wire-gen, WIRE_WAVE1_CONTRACT.md B: SchemaAttribute.ragged_block): the I64 lengths block
            # splitting this U8 block into byte strings
            body.append("    a%d.ragged_block = %d" % (k, _block_number(a["ragged_lengths"], _ABI)))
        # lane parity-wiring (wave 3): the presented forms the core answers (SchemaAttribute.present_bits, the
        # SCHEMA_PRESENT_* bits of core/member_schema_types.mojo) and a rank-3 attribute's extents (rank3_at / _kind)
        if "spelling_of" in a:
            # lane leftovers-b (parity-main G07 W2; SchemaAttribute.spelling_of): the core answers the named parameter
            # as given when it is the code's word up to case (was the Python adapter's `_SpellingOf`)
            body.append("    a%d.spelling_of = %s" % (k, mojo_str(a["spelling_of"])))
        if isinstance(a.get("split_fields"), list) and len(a["split_fields"]) == 2:
            # lane thin4-core (D1 d; was python_capi `_SplitFields`): a RESULT attribute's values field cut by its
            # lengths field into the list of per-item arrays (SchemaAttribute.split_values / split_lengths)
            body.append("    a%d.split_values = %s" % (k, mojo_str(a["split_fields"][0])))
            body.append("    a%d.split_lengths = %s" % (k, mojo_str(a["split_fields"][1])))
        if "shape_block" in a:
            # parity-large-c W5 (SchemaAttribute.shape_block): the state's full shape of the attribute
            body.append("    a%d.shape_block = %d" % (k, _block_number(a["shape_block"], _ABI)))
        bits = sum(bit for key, bit in PRESENT_BITS.items() if a.get(key))
        if bits:
            body.append("    a%d.present_bits = %d" % (k, bits))
        if a.get("positions"):
            # lane wiring-core (no adapter shifts an index): the core adds the state's index base to this read
            body.append("    a%d.positions = True" % k)
        if a.get("assignable"):
            # lane thin7-core (item 2): the caller may assign it on a fitted state (mojolearn_estimator_set_attribute)
            body.append("    a%d.assignable = True" % k)
        if isinstance(a.get("item_shapes_from"), str):
            # lane thin7-core (item 1; was the manifest-only key of lane wiring-rows G17 W2): each list item in the shape
            # the named list attribute holds, laid out by the core (SchemaAttribute.item_shapes_at)
            names = [x["name"] for x in e["attributes"]]
            if a["item_shapes_from"] not in names:
                raise SchemaError("%s.%s: item_shapes_from names %r, no attribute of the estimator"
                                  % (e["name"], a["name"], a["item_shapes_from"]))
            body.append("    a%d.item_shapes_at = %d" % (k, names.index(a["item_shapes_from"])))
        r3 = a.get("rank3") if isinstance(a.get("rank3"), dict) else {}
        if "lead_word" in r3:
            body.append("    a%d.rank3_kind = %d" % (k, RANK3_KINDS["lead_word"]))
            body.append("    a%d.rank3_at = %d" % (k, int(r3["lead_word"])))
        elif "middle_pow2_of" in r3:
            body.append("    a%d.rank3_kind = %d" % (k, RANK3_KINDS["middle_pow2_of"]))
            body.append("    a%d.rank3_at = %d" % (k, [x["name"] for x in e["attributes"]].index(r3["middle_pow2_of"])))
        body += container_lines(e, a, k)  # lane adapters-thin (rows 3-5): the core's container of the read
        body += answer_lines(e, a, k)  # lane core-forms (B1): the answer mojolearn_estimator_present writes
        body.append("    e.attributes.append(a%d^)" % k)
    emit_cond_table(out, e)
    out += body
    out.append("    return e^")
    return out


#: lane adapters-thin (rows 3-5): the containers the CORE writes nested (core/member_schema_types.mojo
#: SCHEMA_CONTAINER_*; tools/ops/adapter_templates/plan.py CORE_CONTAINERS), and the item type codes (SCHEMA_ITEM_*)
CONTAINER_CODES = {"tuple": 1, "list": 2, "csr": 3,
                   # lane thin4-core (D1 e; was python_capi `_contain_more` / `_Contained`): SCHEMA_CONTAINER_RECORDS ..
                   # _ROWS_TUPLE
                   # 4 (SCHEMA_CONTAINER_RECORDS, "records") is retired, not reused (audit w540-p4a)
                   "named": 5, "ragged": 6, "rows_tuple": 7,
                   "mapping": 8,  # lane thin7-core (item 1): SCHEMA_CONTAINER_MAPPING
                   # lane core-asks (item 3; was python_capi `_contain_more` / `_Contained`): SCHEMA_CONTAINER_LABELS_DICT,
                   # {label: the read} over the "keys_from" labels, written with THE KEY SEGMENTS (a float, negative or
                   # text label is a key segment, so the RESULT carries every label value)
                   "labels_dict": 9}
ITEM_TYPE_CODES = {"int": 0, "float": 1, "bool": 2, "str": 3}


def container_lines(e, a, k):
    """An attribute's container fields (lane adapters-thin; core/member_container_result.mojo): the container code, the
    item types, the rows form and its width, a CSR's shape sources. A state attribute keeps its RESULT of states (its
    "dict" keyed by another attribute is the adapter's map); a Python-only container is the Python template's."""
    code = CONTAINER_CODES.get(a.get("container"))
    if code is None or a.get("state"):
        return []
    out = ["    a%d.container = %d" % (k, code)]
    for t in a.get("item_types") or []:
        if t not in ITEM_TYPE_CODES:
            raise SchemaError("%s.%s: item_types names %r (one of %s)" % (e["name"], a["name"], t,
                                                                          ", ".join(sorted(ITEM_TYPE_CODES))))
        out.append("    a%d.item_types.append(%d)" % (k, ITEM_TYPE_CODES[t]))
    if a.get("container_rows"):
        out.append("    a%d.container_rows = True" % k)
    if isinstance(a.get("width"), int) and a["width"] > 0:
        out.append("    a%d.container_width = %d" % (k, a["width"]))
    names = [x["name"] for x in e["attributes"]]
    for key in a.get("item_keys") or []:
        out.append("    a%d.item_keys.append(String(%s))" % (k, mojo_str(key)))  # lane thin4-core (records / named)
        if a.get("container") == "mapping":
            # lane thin7-core (item 1): item k's type follows this construction parameter ("" none)
            param = (a.get("item_types_of") or {}).get(key, "")
            out.append("    a%d.item_types_of.append(String(%s))" % (k, mojo_str(param)))
    if a.get("container") in ("ragged", "labels_dict"):
        # (lane core-asks, item 3: a labels_dict's keys_from is its labels attribute, read by the core)
        if a.get("keys_from") not in names:
            raise SchemaError("%s.%s: a %s container's keys_from names an attribute of the estimator"
                              % (e["name"], a["name"], a["container"]))
        out.append("    a%d.keys_from_at = %d" % (k, names.index(a["keys_from"])))  # lane thin4-core: its ends
    if "label_tables_like" in a:
        # lane w520-s1a: a labels_dict whose kept labels hold their own tables (LogisticRegressionCV.coefs_paths_),
        # each table's first two extents the rows and columns of the named attribute (core SchemaAttribute
        # .label_table_at, core/member_container_result.mojo `_labels_tables`)
        if a.get("container") != "labels_dict" or a["label_tables_like"] not in names:
            raise SchemaError("%s.%s: label_tables_like goes with a labels_dict container and names an attribute of "
                              "the estimator" % (e["name"], a["name"]))
        out.append("    a%d.label_table_at = %d" % (k, names.index(a["label_tables_like"])))
    shape = a.get("csr_shape") or []
    for field, src in zip(("csr_rows_at", "csr_cols_at"), shape):
        if src != "rows":
            if src not in names:
                raise SchemaError("%s.%s: csr_shape names %r, no attribute of the estimator" % (e["name"], a["name"],
                                                                                              src))
            out.append("    a%d.%s = %d" % (k, field, names.index(src)))
    return out


#: lane core-forms (B3): SchemaMethod.grid_candidates by the method's "grid_candidates" key (capi
#: _GRID_CANDIDATES_ONE / _LIST)
GRID_CANDIDATES = {"one": 1, "list": 2}
#: (2026-12-15) a method's "answer_kind" and the ops that may declare it: "probabilities" (each row of the one rows
#: answer sums to one, every element in [0, 1]); "probability_parts" (every element in [0, 1], the row made of parts
#: that each sum to one: one per output of a multi-output fit, one per label of a multilabel one, or whatever the
#: estimator it delegates to answers), on a PREDICT_PROBA method (predict_log_proba shares the op and answers
#: logarithms: it declares none)
ANSWER_KINDS = {"probabilities": ("PREDICT_PROBA",), "probability_parts": ("PREDICT_PROBA",)}
#: lane core-forms (B1): SchemaAttribute.text_form by the attribute's "text" key (core/member_schema_types.mojo
#: SCHEMA_TEXT_FORM_*)
TEXT_FORMS = {"utf8": 1, "json": 2, "bool": 3, "uint8": 4}


def answer_lines(e, a, k):
    """An attribute's ANSWER fields (lane core-forms, B1; core/member_schema_types.mojo SchemaAttribute.compose_* /
    text_form / keyed_from_at / answer_param / class_value): the facts every adapter read from the manifest to
    assemble the answer, now in the core table so mojolearn_estimator_present writes it. Nothing for a plain read."""
    out = []
    names = [x["name"] for x in e["attributes"]]
    cp = a.get("compose")
    if isinstance(cp, dict):
        # Python's composed object: its fields (attribute reads) then its params (construction values), in the
        # manifest's order, as every adapter's compose read them
        for field, attr in (cp.get("fields") or {}).items():
            out.append("    a%d.compose_names.append(String(%s))" % (k, mojo_str(field)))
            out.append("    a%d.compose_sources.append(String(%s))" % (k, mojo_str(attr)))
            out.append("    a%d.compose_params.append(False)" % k)
        for field, param in (cp.get("params") or {}).items():
            out.append("    a%d.compose_names.append(String(%s))" % (k, mojo_str(field)))
            out.append("    a%d.compose_sources.append(String(%s))" % (k, mojo_str(param)))
            out.append("    a%d.compose_params.append(True)" % k)
        if isinstance(cp.get("class"), str):
            out.append("    a%d.compose_class = String(%s)" % (k, mojo_str(cp["class"])))
    if a.get("text") in TEXT_FORMS:
        out.append("    a%d.text_form = %d" % (k, TEXT_FORMS[a["text"]]))
    if a.get("container") == "dict" and a.get("state") and isinstance(a.get("keys_from"), str):
        if a["keys_from"] not in names:
            raise SchemaError("%s.%s: keys_from names %r, no attribute of the estimator" % (e["name"], a["name"],
                                                                                          a["keys_from"]))
        out.append("    a%d.keyed_from_at = %d" % (k, names.index(a["keys_from"])))
    if a.get("param"):
        out.append("    a%d.answer_param = True" % k)
    if "class_value" in a:
        out.append("    a%d.class_value = String(%s)" % (k, mojo_str(str(a["class_value"]))))
        out.append("    a%d.has_class_value = True" % k)
    return out


def method_pass3_lines(e, m, k, texts):
    """A method's pass-3 table fields (C_LIBRARY_PASS3_SPEC.md 2.2, 2.6) with lane R1's names (D7-D9,
    core/member_schema_types.mojo SchemaMethod): available_when (a cond index into e.conds) and available_text; the
    named outputs as four aligned lists out_names, out_dtypes, out_ranks, out_blocks. The outputs' dtypes and blocks
    are the abi's (`e["_outputs"]`, set by `load`)."""
    out = []
    if "available_when" in m:
        out.append("    m%d.available_when = %d" % (k, cond_of(e, m["available_when"], None, "call")))
        if m.get("available_text"):
            out.append("    m%d.available_text = %s" % (k, texts.add("SCHEMA_TEXT_%s_METHOD_%s_UNAVAILABLE" % (
                c_name(e["name"]), _what(m["name"])), m["available_text"])))
        if m.get("available_kept") is True:
            # lane wiring-rows (G20 edge): available at the fit, kept on that fitted state after set_params
            out.append("    m%d.available_kept = True" % k)
    if isinstance(m.get("rename_block"), str):
        # lane wiring-rows (G12 W7): the member's (old, new) RESULT field names of this state (SchemaMethod.rename_block)
        out.append("    m%d.rename_block = %d" % (k, _block_number(m["rename_block"], _ABI)))
    outputs = (e.get("_outputs") or {}).get(m["name"])
    if outputs is None and "outputs" in m:
        outputs = output_words(m, None)
    for name, dtype, rank, block in outputs or []:
        out.append("    m%d.out_names.append(%s)" % (k, mojo_str(name)))
        out.append("    m%d.out_dtypes.append(%d)" % (k, dtype))
        out.append("    m%d.out_ranks.append(%d)" % (k, rank))
        out.append("    m%d.out_blocks.append(%d)" % (k, block))
    # lane runtime-decisions (an output's "shape_block"; was python_capi `_shaped`): the one output the core lays out
    # at the extents of that export block (SchemaMethod.shape_output / shape_block)
    shaped = [(j, o) for j, o in enumerate(m.get("outputs") or []) if isinstance(o, dict) and o.get("shape_block")]
    if len(shaped) > 1:
        raise SchemaError("%s.%s: one output per method takes shape_block" % (e["name"], m["name"]))
    for j, o in shaped:
        out.append("    m%d.shape_output = %d" % (k, j))
        out.append("    m%d.shape_block = %d" % (k, _block_number(o["shape_block"], _ABI)))
    # audit runtime-decisions (an output's "list_by"): the one output the core answers as a list of its parts
    listed = [(j, o) for j, o in enumerate(m.get("outputs") or []) if isinstance(o, dict) and o.get("list_by")]
    if len(listed) > 1:
        raise SchemaError("%s.%s: one output per method takes list_by" % (e["name"], m["name"]))
    for j, o in listed:
        out.append("    m%d.list_output = %d" % (k, j))
        out.append("    m%d.list_sizes_block = %d" % (k, _block_number(o["list_by"]["sizes_block"], _ABI)))
        if o["list_by"]["axis"] == "rows":
            out.append("    m%d.list_by_rows = True" % k)
    # lane adapters-thin (row 1, MOJOLEARN_CALL_FORM_LIST): the counts attribute a several-output fit is cut by (the core
    # answers the list form; no adapter reads it), and (row 10) a nested_result method's name separator
    if isinstance(m.get("split_by_attribute"), str):
        names = [a.get("name") for a in e.get("attributes") or [] if isinstance(a, dict)]
        if m["split_by_attribute"] in names:
            out.append("    m%d.list_attribute = %d" % (k, names.index(m["split_by_attribute"])))
    if isinstance(m.get("nested_result"), str) and m["nested_result"]:
        out.append("    m%d.nested_separator = String(%s)" % (k, json.dumps(m["nested_result"])))
    if m.get("pairs"):
        # lane thin2-core (THE PAIRS FORM): the core answers the splits as the list of (first, second) pairs
        out.append("    m%d.fold_pairs = True" % k)
    ro = m.get("python_ragged_output")
    if isinstance(ro, dict) and ro.get("values") and ro.get("counts"):
        # lane thin4-core (D1 g; was python_capi `_Estimator._ragged_out`): the values output cut by the per-row counts
        # output into the list of their tuples (core/member_result.mojo `member_result_cut_by`, leaf tuples)
        out.append("    m%d.cut_values = String(%s)" % (k, mojo_str(ro["values"])))
        out.append("    m%d.cut_counts = String(%s)" % (k, mojo_str(ro["counts"])))
    if isinstance(m.get("answer_pair"), dict):
        # lane thin4-core (D1 f; was python_capi `_shaped`'s key): the answer as (first, {name: value})
        out.append("    m%d.pair_first = String(%s)" % (k, mojo_str(m["answer_pair"]["first"])))
        for name in m["answer_pair"]["dict"]:
            out.append("    m%d.pair_dict.append(String(%s))" % (k, mojo_str(name)))
    # lane thin5-core (D3; was python_capi `_contain` / `.one` over a METHOD output: Session.shape a tuple of ints,
    # Session.learning_rates a list of floats): the one output the core answers as its tuple / list of typed items
    # (core/member_container_result.mojo `member_result_container`; SchemaMethod.container_output / _form / _types / _rows)
    contained = [(j, o) for j, o in enumerate(m.get("outputs") or [])
                 if isinstance(o, dict) and o.get("container") in ("tuple", "list")]
    if len(contained) > 1:
        raise SchemaError("%s.%s: one output per method takes a container" % (e["name"], m["name"]))
    if contained and (m.get("answer_pair") or m.get("python_ragged_output") or m.get("pairs") or listed or shaped
                      or m.get("nested_result")):
        raise SchemaError("%s.%s: a container output goes with no other answer form (one nesting per RESULT)"
                          % (e["name"], m["name"]))
    for j, o in contained:
        out.append("    m%d.container_output = %d" % (k, j))
        out.append("    m%d.container_form = %d" % (k, CONTAINER_CODES[o["container"]]))
        for t in o.get("item_types") or []:
            if t not in ITEM_TYPE_CODES:
                raise SchemaError("%s.%s: item_types names %r (one of %s)" % (e["name"], m["name"], t,
                                                                              ", ".join(sorted(ITEM_TYPE_CODES))))
            out.append("    m%d.container_types.append(%d)" % (k, ITEM_TYPE_CODES[t]))
        if o.get("container_rows"):
            out.append("    m%d.container_rows = True" % k)
    # lane thin2-core (row 32): the U8 outputs the core answers in their "text" form (SchemaMethod.out_text_string /
    # out_text_bool: one TEXT value for "utf8" / "json", BOOL for "bool"; "uint8" and a TEXT output as stored)
    # (lane thin3-core, thin3-g3 NEEDS 2: a TEXT output marked "utf8" / "json" too: its several values joined by the core
    # into ONE TEXT value, was Lean's ml_text_form join)
    texted = [(j, o.get("text")) for j, o in enumerate(m.get("outputs") or [])
              if isinstance(o, dict) and ((o.get("dtype") == "U8" and o.get("text") in ("utf8", "json", "bool"))
                                          or (o.get("dtype") == "TEXT" and o.get("text") in ("utf8", "json")))]
    string_bits = sum(1 << j for j, t in texted if t in ("utf8", "json"))
    bool_bits = sum(1 << j for j, t in texted if t == "bool")
    if string_bits:
        out.append("    m%d.out_text_string = %d" % (k, string_bits))
    if bool_bits:
        out.append("    m%d.out_text_bool = %d" % (k, bool_bits))
    # lane thin2-core (row 23): the rank-1 X the core admits for this method (SchemaMethod.x_vector: 1 one row, 2 one
    # column), was Python's `_row_of` / `_column_of` and R's / MATLAB's rank rules
    if m.get("x_not_features"):
        # lane core8: X's column names are not matched to the fit's (the C root's `_feature_names_x`)
        out.append("    m%d.x_not_features = True" % k)
    if unknown_text_line("m%d" % k, m):
        out.append(unknown_text_line("m%d" % k, m))  # lane core9: the method's own unknown-keyword refusal
    if m.get("x_vector_row"):
        out.append("    m%d.x_vector = 1" % k)
    elif m.get("x_vector_column"):
        out.append("    m%d.x_vector = 2" % k)
    elif m.get("x_lead_rows"):
        # lane thin4-core (D1 a; was python_capi `_lead_rows` / `_in_shape`): an X of any rank as its rows, the answer
        # in X's shape (METHOD_X_LEAD_ROWS)
        out.append("    m%d.x_vector = 3" % k)
    elif m.get("x_any_rank"):
        # lane thin4-core (D1 a; was python_capi `_flat_column` / `_in_shape`): X's values as one column, the answer in
        # X's shape (METHOD_X_ANY_RANK)
        out.append("    m%d.x_vector = 4" % k)
    elif m.get("x_rank4"):
        # lane thin7-core (item 1 X4; was python_capi `_x_in`'s reshape): the images (n, c, h, w) as n rows of c * h * w,
        # laid out by the core (METHOD_X_IMAGES)
        out.append("    m%d.x_vector = 5" % k)
    elif m.get("x_field_axes") in (2, 3):
        # lane fix-convc-audit (THE FIELD FORM): METHOD_X_FIELD2 6 / FIELD3 7, or FIELD2_COMPLEX 8 / FIELD3_COMPLEX 9 for
        # a method whose X is complex ("X:C64[..]" / "X:C128[..]": a real X given for it carries its (re, im) axis)
        complex_x = any(isinstance(s, str) and re.match(r"^X:C(64|128)\[", s) for s in m.get("inputs", []))
        out.append("    m%d.x_vector = %d" % (k, (6 if m["x_field_axes"] == 2 else 7) + (2 if complex_x else 0)))
    elif m.get("x_dtype") in ("U8", "I64") and not m.get("ragged"):
        # lane core12 (last-g3 FOR core 3; was lean.c's rich-call xform 1 / 2 and lean_template X_FORMS U8 / I64): a
        # bytes / ids X ("X:given[1,n]") given as a rank-1 array is its ONE ROW (1 x n), laid out by the core
        # (METHOD_X_VECTOR_ROW), so no adapter lays it out or chooses a form by the method's dtype
        out.append("    m%d.x_vector = 1" % k)
    if m.get("keyword_sized") is True:
        # lane w10-python: presented as a keyword-sized form (core/member_host_door.mojo present word, bit 60)
        out.append("    m%d.keyword_sized = True" % k)
    if m.get("field_block"):
        # lane fix-convc-audit (THE FIELD FORM): the member's block of one field's answer extents
        out.append("    m%d.field_block = %d" % (k, _block_number(m["field_block"], _ABI)))
    # lane thin3-core (row 31, THE RAGGED X): a "ragged" {"X": "y"} method of "x_dtype" U8 / I64 takes X as an ARRAY
    # LIST (the array block's entries named "X", one per item, each its own length); the core joins them once into X
    # (1 x total) and makes y their lengths (SchemaMethod.ragged_x: the item dtype's MEMBER_* code, 0 none)
    if m.get("ragged") == {"X": "y"} and m.get("x_dtype") in ("U8", "I64"):
        out.append("    m%d.ragged_x = %d" % (k, 4 if m["x_dtype"] == "U8" else 3))  # MEMBER_U8 4, MEMBER_I64 3
    elif m.get("x_dtype") == "I64":
        # lane core10 (item 4): int64 ids as a whole X (a tokenizer's decode), cast once by the core from float64 /
        # float32 / int32 whole values (core/member_call_forms.mojo `member_call_ids_x`)
        out.append("    m%d.x_ids = True" % k)
    elif m.get("python_ragged") == {"y": {"counts": "X", "values": "y"}}:
        # lane core8 (capi-root2 NOT DONE, MultiLabelBinarizer): the samples' label sets as an ARRAY LIST of y entries,
        # joined by the core into y with X their counts (core/member_call_forms.mojo RAGGED_LABEL_SETS = 1 << 20)
        out.append("    m%d.ragged_x = %d" % (k, 1 << 20))
    if m.get("x_dtype") or m.get("admit"):  # (the schema's admit method: its manifest entry's "call": "admit")
        # lane core12 (last-g2 FOR core 3): no TABLE X here (the adapter plan's `x_table` rule, plan.py), refused by the
        # core in words (capi `_x_table_refuse`); was each adapter's own test
        out.append("    m%d.x_table = False" % k)
    for o in m.get("outputs") or []:
        if isinstance(o, dict) and o.get("per_output"):
            # lane core12 (last-py N1): the PER-OUTPUT output's fields ("output<k>", one per program output) answered
            # by the core as the LIST "<name>" of "<name>.<k>" (core/member_result.mojo `member_result_per_output_list`)
            out.append("    m%d.per_output = String(%s)" % (k, mojo_str(o["name"])))
            break
    # lane thin4-core (D1 f; was python_capi `_ordered_answer`): the outputs the core answers from what it was given
    # (the class's constant text, or a construction parameter's value), at their place among the outputs
    for j, o in enumerate(m.get("outputs") or []):
        if isinstance(o, dict) and isinstance(o.get("given"), dict):
            out.append("    m%d.out_given_at.append(%d)" % (k, j))
            out.append("    m%d.out_given_param.append(String(%s))" % (k, mojo_str(o["given"].get("param", ""))))
            out.append("    m%d.out_given_text.append(String(%s))" % (k, mojo_str(o["given"].get("text", ""))))
    # lane runtime-decisions (an output's "none_negative"): the integer fields the core answers as None when negative
    none_neg = sum(1 << j for j, o in enumerate(m.get("outputs") or []) if isinstance(o, dict)
                   and o.get("none_negative"))
    if none_neg:
        out.append("    m%d.out_none_negative = %d" % (k, none_neg))
    # audit runtime-decisions (was python_capi `_columns`): X taken column by column ("input_names": {"X": [names]});
    # the core stacks the keywords "X.0" .. "X.<k-1>" and names the columns in its refusal (SchemaMethod.x_columns)
    x_names = (m.get("input_names") or {}).get("X")
    if isinstance(x_names, list) and len(x_names) > 1:
        for name in x_names:
            out.append("    m%d.x_columns.append(String(%s))" % (k, mojo_str(name)))
    # lane wire-gen2 (nn3b WIRING (2)): the data fields the reader leaves out of the RESULT when their export block is
    # empty, as a bit mask over the outputs (SchemaMethod.out_absent_when_empty, 0 none: WIRE_WAVE1_CONTRACT.md B5)
    absent = sum(1 << j for j, o in enumerate(m.get("outputs") or []) if isinstance(o, dict)
                 and o.get("absent_when_empty"))
    if absent:
        out.append("    m%d.out_absent_when_empty = %d" % (k, absent))
    # lane wiring-core (no adapter shifts an index): the outputs of 0-based positions, a bit mask (bit 0: the method's
    # one "output" marked "positions"); the core adds the state's index base where it writes them
    pos = sum(1 << j for j, o in enumerate(m.get("outputs") or []) if isinstance(o, dict) and o.get("positions"))
    if m.get("positions"):
        pos |= 1
    if pos:
        out.append("    m%d.out_positions = %d" % (k, pos))
    # lane wire5-gen (core-labels-out W7, NOT_IN_CORE rows 5 / 7): the rows output's presented form, read by
    # core/member_present.mojo (SchemaMethod.shape_form: 1 "[n]", 2 "[n,k]", 3 "[n,t]", 4 X's rank-3 shape; UNSET 0
    # writes nothing) and each named output's role (SchemaMethod.out_roles, aligned with "outputs"; a one-output
    # method's role is m.role)
    form = output_shape_form(m)
    if form:
        out.append("    m%d.shape_form = %d" % (k, form))
    st = m.get("staged_by")
    if isinstance(st, dict):
        # lane runtime-decisions (SCHEMA_SHAPE_FORM_STAGES 6; SchemaMethod.stages_count / stages_param): the stage
        # count of the rank-3 answer, fixed or the construction param's value
        if "count" in st:
            out.append("    m%d.stages_count = %d" % (k, int(st["count"])))
        else:
            out.append("    m%d.stages_param = %d" % (k, [p["name"] for p in e["params"]].index(st["param"])))
    for o in m.get("outputs") or []:
        if isinstance(o, dict):
            out.append("    m%d.out_roles.append(%d)" % (k, {"class_codes": 1, "cluster_labels": 2}.get(o.get("role"), 0)))
    # lane wire5-gen (core-state W-CS2, NOT_IN_CORE row 31): the param whose DICT value is the estimator's settings,
    # applied by set_params before the call (SchemaMethod.settings_param; -1 none: nothing written)
    for j, q in enumerate(m.get("params") or []):
        if q.get("settings"):
            out.append("    m%d.settings_param = %d" % (k, j))
    if "fit_keywords_of" in m:
        # lane wiring-core (parity-main G01 W1): the ESTIMATOR param whose fit keywords this fit forwards (RFE.fit(**
        # fit_params); SchemaMethod.fit_keywords_of; -1 none: nothing written)
        names = [p["name"] for p in e["params"]]
        out.append("    m%d.fit_keywords_of = %d" % (k, names.index(m["fit_keywords_of"])))
    out += core_params_method_lines(e, m, k)
    out += wave1_method_lines(e, m, k, texts)
    if m.get("query") is not None:
        rule, size_op = query_size_rule(e, m)
        out.append("    m%d.size_rule = %d" % (k, rule))
        if size_op >= 0:
            out.append("    m%d.size_op = %d" % (k, size_op))  # lane AUDIT-W1B: the op whose OUTPUTS sizes it
    elif "size_as" in m:
        raise SchemaError("%s.%s: size_as is for a query method" % (e["name"], m["name"]))
    if m.get("op") == "NAMES":
        # decision (a) (W1C-CORE's SchemaMethod names_attribute / names_axis / names_prefix)
        spec = m["names"]
        if "attribute" in spec:  # (lack-a2 W11: stacking / keep_indicator may read no attribute)
            out.append("    m%d.names_attribute = %d" % (
                k, [a["name"] for a in e["attributes"]].index(spec["attribute"])))
        if spec.get("axis", 0):
            # (W1C-CORE: -2 is "one", one name, Python's NAMES_AXIS_ONE)
            out.append("    m%d.names_axis = %d" % (k, -2 if spec["axis"] == "one" else spec["axis"]))
        if spec.get("prefix"):
            out.append("    m%d.names_prefix = String(%s)" % (k, mojo_str(spec["prefix"])))
    if m.get("second_in_weights"):
        # audit-p3-m-xdec S2 (W1C-CORE's SchemaMethod.second_in_weights): output 1 lent as call.weights
        out.append("    m%d.second_in_weights = True" % k)
    # (2026-12-16: SchemaMethod.defined_in and the schema's "defined_in" key deleted: an inherited method's refusals
    # name the estimator the caller made, not its defining class)
    if e.get("fit_missing_y") and fit_takes_y(m):
        # lane AUDIT-W1B: Python's TypeError for an inherited fit (the estimator's "fit_missing_y"); audit-p3-m-xcl X5:
        # every FIT-op method taking y, its own name in the text (".fit()" -> ".fit_transform()")
        text = e["fit_missing_y"].replace(".fit()", ".%s()" % m["name"], 1)
        name = "FIT" if m["name"] == "fit" else _what(m["name"])
        out.append("    m%d.missing_y = %s" % (k, texts.add("SCHEMA_TEXT_%s_%s_MISSING_Y" % (c_name(e["name"]), name),
                                                            text)))
    if isinstance(m.get("result_object"), dict):
        # lane core-forms (B2): Python's result object, read by the core after the call into its RESULT
        # (SchemaMethod.result_object_class / _attributes); was each adapter's attribute reads after the call
        ro = m["result_object"]
        out.append("    m%d.result_object_class = String(%s)" % (k, mojo_str(ro.get("class", ""))))
        for attr in ro.get("attributes") or []:
            out.append("    m%d.result_object_attributes.append(String(%s))" % (k, mojo_str(attr)))
    if m.get("grid_candidates") in GRID_CANDIDATES:
        # lane core-forms (B3): a grid candidate answered as its values (SchemaMethod.grid_candidates)
        out.append("    m%d.grid_candidates = %d" % (k, GRID_CANDIDATES[m["grid_candidates"]]))
    if m.get("rows_independent") is True:
        # lane core-forms (T1): each output row depends on its own input row and the fitted state alone
        # (SchemaMethod.rows_independent; capi MOJOLEARN_METHOD_ROWS_INDEPENDENT)
        out.append("    m%d.rows_independent = True" % k)
    if method_changes_state(e, m):
        # lane w937a (SchemaMethod.changes_state; capi MOJOLEARN_INPUT_CHANGES_STATE)
        out.append("    m%d.changes_state = True" % k)
    if "changes_state_when" in m:
        # lane w1439 (SchemaMethod.changes_when_param / _not_in; capi MOJOLEARN_INPUT_CHANGES_STATE_WHEN): the setting and
        # the values of it that leave the estimator as it was, each as the text a Session compares the state's own
        # setting with (`changes_when_text`)
        when = m["changes_state_when"]
        out.append("    m%d.changes_when_param = String(%s)" % (k, mojo_str(when["param"])))
        for value in when["not_in"]:
            out.append("    m%d.changes_when_not_in.append(String(%s))" % (k, mojo_str(changes_when_text(value))))
    return out


def changes_when_text(value):
    """A value of "changes_state_when"'s "not_in" as the text the core compares with (autograd/member_node.mojo
    `_setting_text`): false / true, null, a whole number's digits, a text as it is."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def untyped_rule_of(p):
    """lane adapters-thin (MOJOLEARN_VALUE_UNTYPED): the int / float words of a param's stated value type, as R and
    MATLAB read them (model.R `.ml_values`, mojolearn_mex.c `ml_value_of`): 1 an int and no float, 2 both, 0 no
    int."""
    parts = set(str(p.get("value", "")).split("|"))
    if "int" not in parts:
        return 0
    return 2 if "float" in parts else 1


#: lane core-forms (B5): core/member_schema_types.mojo SCHEMA_UNTYPED_* by the value type's word
UNTYPED_PARTS = {"array": 1, "list": 2, "tuple": 4, "integers": 8, "bools_mask": 16, "texts": 32, "str": 64,
                 # lane core-asks (item 2; was python_capi `_pack`'s reads of these words): SCHEMA_UNTYPED_BYTES,
                 # _FUNCTION_NAME ("callable_by_name": true), _TYPE_NAME ("type_as_name": true), _DICT
                 "bytes": 128, "callable_by_name": 256, "type_as_name": 512, "dict": 1024}


def untyped_parts_of(p):
    """The container words of a param's stated value type (its "value" split on "|"), as R's `.ml_values` and MATLAB's
    `ml_value_of` read them; a "bools_mask" param also takes "integers" and "bools_mask" (the words both templates add:
    r_template.py `estimator_data`, matlab_template.py `value_type`). Lane core-asks (item 2): a param marked
    "callable_by_name" / "type_as_name" takes a function's / a type's name (the words python_template.py
    `special_types` added for Python's `_pack`). Functions' params too (gen_function_schema.py calls `mojo_param`)."""
    words = set(str(p.get("value", "")).split("|"))
    if p.get("bools_mask"):
        words |= {"integers", "bools_mask"}
    for mark in ("callable_by_name", "type_as_name"):
        if p.get(mark) is True:
            words.add(mark)
    return sum(bit for word, bit in UNTYPED_PARTS.items() if word in words)


def untyped_rule_implied(p):
    """The rule the core derives without a written word: INT / FLOAT taken (their kind_texts "", entries 0 and 1)."""
    try:
        kt = kind_texts(p)  # the texts the table is written with (a type's derived texts included)
    except KeyError:
        return 0
    if not isinstance(kt, list) or len(kt) < 2:
        return 0
    ints, floats = kt[0] == "", kt[1] == ""
    if not ints:
        return 0
    return 2 if floats else 1


def tree_params_of(params):
    """lane wire5-gen (WIRE_MOVE_CONTRACT.md A4 SchemaEstimator.tree_params): whether any of these params is one the
    core reads through the TREE pass (a "json_text" value, a "python_dict_lift" list of dicts, a param_grid)."""
    return any(isinstance(p, dict) and (p.get("json_text") or p.get("python_dict_lift") or p.get("type") == "param_grid"
                                        or p.get("tree_structure"))  # lane adapters-thin: digest's TREE too
               for p in params)


def output_shape_form(m):
    """lane wire5-gen (core-labels-out W7): the presented form code of a method's one rows output, from the schema's
    "output" ("F32[n,t]") and its X input ("X:F32[n,t,f]"): 4 when the output has X's rank-3 shape (the Python
    template's `rank3_output`), else 1 "[n]", 3 "[n,t]", 2 any other second axis (the template's `output_shape`); 0 no
    shape, more axes, a DECISION method's "[n,c]" (one column a vector, scikit-learn's binary form), or no rows output
    (nothing written: the core's UNSET rule, "a matrix unless one column"). 6 for a method with "staged_by" (lane
    runtime-decisions: SCHEMA_SHAPE_FORM_STAGES, the rows x (s * o) answer at rank 3)."""
    if m.get("squeeze_single_output"):
        return 0  # A plain prediction is a vector for one output, a matrix for multiple outputs.
    if isinstance(m.get("staged_by"), dict):
        return 6
    found = OUTPUT_RE.match(str(m.get("output"))) if isinstance(m.get("output"), str) else None
    if found is None or not found.group(2):
        return 0
    dims = [d.strip() for d in found.group(2).split(",")]
    for s in m.get("inputs") or []:
        x = INPUT_RE.match(s) if isinstance(s, str) else None
        if x is not None and x.group(1) == "X" and len(dims) == 3 and x.group(3).split(",") == dims:
            return 4
    if len(dims) == 1:
        return 1
    if len(dims) == 2:
        if m.get("squeeze_series"):
            # lane parity-wiring round 2: series-major "[s,h]" SCHEMA_SHAPE_FORM_SERIES_BY_Y ((h,) for one series of a
            # 1-D y); time-major "[t,s]" the BY_Y rule on its one series column
            return 5 if dims[0] == "s" else 3
        if dims[1] != "t" and m.get("op") == "DECISION":
            # (2026-12-15) a decision_function's one column is one score per row: scikit-learn answers (n,) for a
            # binary fit (SVC, NearestCentroid, a search or pipeline forwarding one) and (n, c) otherwise, the UNSET
            # rule ("a matrix unless one column"). MATRIX kept it (n, 1) in the dst form and, since the RESULT path
            # took the MATRIX rank too, in a RESULT (identity.svc-linear and 10 other verify tests)
            return 0
        return 3 if dims[1] == "t" else 2
    return 0


def core_params_method_lines(e, m, k):
    """lane wire5-gen (core-params W1, NOT_IN_CORE rows 26 / 27): a method's flag dispatch ("python_flags": each flag
    keyword, the index in e.methods of the method it selects (-1 none served), the exclusive refusal text), Python's
    second name of an input ("python_input_alias", whose target must be "y") and the block keywords whose flag / count
    the core derives ("python_block_keywords"): SchemaMethod.flag_names / flag_methods / flag_exclusive /
    alias_names / alias_targets / block_items / block_flags / block_counts (core/member_call_forms.mojo). Written only
    for a method with the key."""
    out = []
    names = [q["name"] for q in e["methods"]]
    pf = m.get("python_flags")
    if isinstance(pf, dict):
        for f in pf.get("flags") or []:
            out.append("    m%d.flag_names.append(%s)" % (k, mojo_str(f["name"])))
            out.append("    m%d.flag_methods.append(%d)" % (k, names.index(f["method"]) if f.get("method") in names
                                                            else -1))
        if pf.get("exclusive"):
            out.append("    m%d.flag_exclusive = String(%s)" % (k, mojo_str(pf["exclusive"])))
    for alias, target in sorted((m.get("python_input_alias") or {}).items()):
        if target != "y":
            raise SchemaError("%s.%s: python_input_alias %r names %r: the core's alias reads y only (core-params W1)"
                              % (e["name"], m["name"], alias, target))
        out.append("    m%d.alias_names.append(%s)" % (k, mojo_str(alias)))
        out.append("    m%d.alias_targets.append(%s)" % (k, mojo_str(target)))
    for b in m.get("python_block_keywords") or []:
        out.append("    m%d.block_items.append(%s)" % (k, mojo_str(b["name"])))
        out.append("    m%d.block_flags.append(%s)" % (k, mojo_str(b.get("flag") or "")))
        out.append("    m%d.block_counts.append(%s)" % (k, mojo_str(b.get("count") or "")))
    return out


def wave1_method_lines(e, m, k, texts):
    """Lane wire-gen (docs/plans/WIRE_WAVE1_CONTRACT.md A4 / B): a method's wave-1 table lines, written only when the
    method uses the form (every existing table keeps its lines): C59 `admit`; C54 `arrays` (SchemaArray), `arrays_named`,
    `arrays_unknown_text`; C55 `out_kinds` / `out_state_index` / `out_holds` / `out_hold_params` / `out_when`, aligned
    with out_names, for a method with an output of a C55 kind (or an admit method); C60 `sparse_*`; the names rule's
    `names_kind` / `names_block` / `names_word` / `names_unfitted` (`method_pass3_lines` writes the rest of NAMES)."""
    out = []
    if "admit" in m:
        out.append("    m%d.admit = True" % k)
    arrays = m.get("arrays", [])
    names = [a["name"] for a in arrays]
    for a in arrays:
        rank = a.get("rank", [0, 8])
        lo, hi = (rank, rank) if _is_int(rank) else (rank[0], rank[1])
        mask = 0
        for d in a.get("dtypes", ["F32"]):
            mask |= ARRAY_DTYPE_BITS[d]
        out.append("    m%d.arrays.append(SchemaArray(%s, %d, %d, %d, %d, %s, %s))" % (
            k, mojo_str(a["name"]), ARRAY_ROLES[a.get("role", "input")], mask, lo, hi,
            "True" if a.get("optional") else "False", "True" if a.get("variadic") else "False"))
        j = names.index(a["name"])
        if "same_count_as" in a:
            out.append("    m%d.arrays[%d].same_count_as = %d" % (k, j, names.index(a["same_count_as"])))
        for x in a.get("extents") or []:
            # lane wire-gen2 (contract A10.1): SchemaArray.shape, one extent text each
            out.append("    m%d.arrays[%d].shape.append(String(%s))" % (k, j, mojo_str(x)))
        if a.get("rank_text"):
            # lane leftovers-a (rt-classical Q): the reference's words for a wrong rank (SchemaArray.rank_text)
            out.append("    m%d.arrays[%d].rank_text = String(%s)" % (k, j, mojo_str(a["rank_text"])))
        if a.get("positions"):
            # (2026-12-16) positions a 1-based caller gives (SchemaArray.positions)
            out.append("    m%d.arrays[%d].positions = True" % (k, j))
        if a.get("positions_mask"):
            # (w408a) its U8 / BOOL form is a mask (SchemaArray.positions_mask)
            out.append("    m%d.arrays[%d].positions_mask = True" % (k, j))
        if a.get("device_read"):
            # (audit w1090b) the dtypes it is read in on a device (SchemaArray.device_read, bits of ARRAY_DTYPE_BITS)
            out.append("    m%d.arrays[%d].device_read = %d" % (k, j, sum(ARRAY_DTYPE_BITS[d] for d in a["device_read"])))
        if a.get("shape"):
            rule, other = a["shape"].split(":", 1)
            out.append("    m%d.arrays[%d].shape_rule = %d" % (k, j, {"rows_of": 1, "like": 2}[rule]))
            # (genfix: -2 is the call's X input, "rows_of:X" on a method whose X is an input, not an array)
            out.append("    m%d.arrays[%d].shape_of = %d" % (k, j, names.index(other) if other in names else -2))
    if m.get("named"):
        out.append("    m%d.arrays_named = True" % k)
    if arrays_text(m):
        out.append("    m%d.arrays_unknown_text = %s" % (k, texts.add("SCHEMA_TEXT_%s_METHOD_%s_UNKNOWN_ARRAY" % (
            c_name(e["name"]), _what(m["name"])), m["unknown_text"])))
    outs = m.get("outputs") or []
    if "admit" in m or any(o.get("kind") in C55_KINDS for o in outs):
        params = [q["name"] for q in m.get("params", [])]
        for o in outs:
            kind = o.get("kind", "array")
            code = OUT_KINDS["array"] if kind in ("array",) or (kind in ("data", "scalar") and "admit" not in m) \
                else OUT_KINDS[kind]
            out.append("    m%d.out_kinds.append(%d)" % (k, code))
            out.append("    m%d.out_state_index.append(%d)" % (k, o.get("_state_index", -1) if kind == "state" else -1))
            # lane integ2 (lm3c (2)): a state output of another family (SchemaMethod.out_state_family; -1 its own)
            out.append("    m%d.out_state_family.append(%d)" % (k, o.get("_state_family", -1) if kind == "state"
                                                                 else -1))
            holds = o.get("holds", [])
            out.append("    m%d.out_holds.append(%d)" % (k, 1 if "self" in holds else 0))
            out.append("    m%d.out_hold_params.append(%s)" % (k, mojo_str(",".join(h for h in holds if h != "self"))))
            # (the index of the method keyword whose truthy final value makes the output exist; -1 always written:
            # C55's "when" names a method keyword, which no estimator cond can name; WIRE_WAVE1_CONTRACT.md B)
            # (lane wire-gen2, nn-scvi W7: a FALSY "when" is written -2 - index: the output exists when that keyword's
            # final is falsy; contract B5)
            # (2026-12-15: an "absent_is_none" output's "when", an optimizer step's total_norm under max_norm, states
            # for the expectations when the member answers it; the member's own missing field is the absence, read as
            # None, so the core writes -1 and marks nothing: no "@present" field per training step)
            if "when" in o and not o.get("absent_is_none"):
                at = params.index(o["when"]["param"])
                out.append("    m%d.out_when.append(%d)" % (k, at if o["when"].get("truthy", True) else -2 - at))
            else:
                out.append("    m%d.out_when.append(-1)" % k)
    elif any(isinstance(o, dict) and "when" in o for o in outs):
        # an ORDINARY method's output that exists only under a keyword of the call (kneighbors' distances under
        # return_distance): the same `out_when` words, one per output (the core reads them on the call's keyword finals,
        # core/member_schema.mojo `schema_output_active`, leaves the output out and marks it absent in "@present")
        params = [q["name"] for q in m.get("params", [])]
        for o in outs:
            if "when" in o:
                at = params.index(o["when"]["param"])
                out.append("    m%d.out_when.append(%d)" % (k, at if o["when"].get("truthy", True) else -2 - at))
            else:
                out.append("    m%d.out_when.append(-1)" % k)
    sparse = sparse_rule_of(e, m)
    if any(isinstance(s, str) and s.startswith("X:") for s in m.get("inputs", [])):
        # C60 (lane sparse W.1): EVERY method with an X input writes its rule, 0 (refuse, scikit-learn's refusal in
        # the estimator's words) when no "sparse" applies (the core's one admission decides: core/member_host_sparse.mojo)
        out.append("    m%d.sparse_rule = %d" % (k, SPARSE_RULES[sparse["rule"]] if sparse else 0))
        if sparse:
            if sparse.get("form", "descriptor") != "descriptor":
                out.append("    m%d.sparse_form = %d" % (k, SPARSE_FORMS[sparse["form"]]))
            if "when" in sparse:
                out.append("    m%d.sparse_hook = %d" % (k, SPARSE_HOOKS[sparse["when"]]))
            if sparse.get("sorted"):
                out.append("    m%d.sparse_sorted = True" % k)
            if sparse.get("output", "dense") != "dense":
                out.append("    m%d.sparse_output = %d" % (k, SPARSE_OUTPUTS[sparse["output"]]))
    if m.get("op") == "NAMES":
        spec = m["names"]
        if spec.get("kind", "prefixed") != "prefixed":
            out.append("    m%d.names_kind = %d" % (k, NAMES_KINDS[spec["kind"]]))
        if "block" in spec:
            out.append("    m%d.names_block = %d" % (k, _block_number(spec["block"], _ABI)))
        if "word" in spec:
            out.append("    m%d.names_word = %d" % (k, spec["word"]))
        if spec.get("unfitted"):
            out.append("    m%d.names_unfitted = True" % k)
        # leftovers2 (audit-lack W-A, W-LO5): Python's names never read input_features (KernelPCA, SkewedChi2Sampler)
        if spec.get("ignores_input"):
            out.append("    m%d.names_ignores_input = True" % k)
    return out


def fit_takes_y(m):
    """Is `m` a FIT-op method (fit, fit_transform, fit_predict, a forecaster's forecast) whose y is required (no
    "?")? Its missing y is refused with the estimator's "fit_missing_y" words (audit-p3-m-xcl X5)."""
    return m.get("op") == "FIT" and any(isinstance(s, str) and s.startswith("y:") and not s.endswith("?")
                                        for s in m.get("inputs", []))


SIZE_UNKNOWN, SIZE_BASE, SIZE_SCALAR = -1, 0, 1  # core/member_schema_types.mojo SCHEMA_SIZE_* (lane P3-W1B)
SIZE_SQUARE = 2  # audit-new-finance 2 (W2-GEN; core/member_schema_types.mojo SCHEMA_SIZE_SQUARE)
SHAPE_RE = re.compile(r"\[([^\]]*)\]")


def query_size_rule(e, m):
    """How a QUERY method's output is sized before its call (mojolearn_member_outputs with the query's flags; lane
    P3-W1B): (rule, op). SIZE_SCALAR for an output with no shape (a score query's float64); SIZE_BASE with `op` the
    MEMBER_OP_* word of the method its "size_as" names (a method without a query whose output has the same shape:
    predict_log_proba as predict_proba; the member's OUTPUTS of that op then answers it); else SIZE_UNKNOWN (a size the
    inputs do not give: kneighbors' k, sample's s; the C library refuses to size it in words). Several outputs or a
    RESULT: SIZE_UNKNOWN.
    lane AUDIT-W1B: "size_as" is DATA, not an inference from the shape text: a shape's letters are not one size per
    estimator (KNeighborsClassifier's kneighbors "[n,k]" is n_neighbors wide, its predict_proba "[n,k]" n_classes), and
    the same-op inference it replaces sized none of the eight predict_log_proba queries of op PREDICT (NB, LDA, QDA:
    their base was predict). The named method's shape must equal the query's (a typo check, not the rule)."""
    output = m.get("output")
    if m.get("size_square") is True:
        # audit-new-finance 2 (W2-GEN; SCHEMA_SIZE_SQUARE): d x d, d the OUTPUTS width of the method's own op
        if "size_as" in m:
            raise SchemaError("%s.%s: size_square and size_as are two rules" % (e["name"], m["name"]))
        return SIZE_SQUARE, -1
    if not isinstance(output, str) or "outputs" in m:
        if "size_as" in m:
            raise SchemaError("%s.%s: size_as is for a query of one output" % (e["name"], m["name"]))
        return SIZE_UNKNOWN, -1
    shape = SHAPE_RE.search(output)
    if shape is None:
        if "size_as" in m:
            raise SchemaError("%s.%s: size_as on a scalar output" % (e["name"], m["name"]))
        return SIZE_SCALAR, -1
    if "size_as" not in m:
        return SIZE_UNKNOWN, -1
    for b, words in zip(e.get("methods", []), e.get("_methods", [])):
        if b is m or b.get("name") != m["size_as"]:
            continue
        base = SHAPE_RE.search(b.get("output") or "") if isinstance(b.get("output"), str) else None
        if (b.get("query") is not None or base is None
                or base.group(1).replace(" ", "") != shape.group(1).replace(" ", "")):
            raise SchemaError("%s.%s: size_as %r names a method without a query whose output has the shape [%s]"
                              % (e["name"], m["name"], m["size_as"], shape.group(1)))
        return SIZE_BASE, words[0]
    raise SchemaError("%s.%s: size_as %r is not a method of %s" % (e["name"], m["name"], m["size_as"], e["name"]))


def dispatch_lines(finishes, hooks):
    out = ["", "", "def schema_finish(code: Int, kind: Int, mut words: List[Float64]) raises:",
           '    """The estimator finish `code` (SchemaEstimator.finish; 0 none) over the raw words its params laid out',
           '    (C18): the member\'s NEW words, the function may resize them."""',
           "    if code == 0:", "        return"]
    for k, ref in enumerate(finishes):
        out += ["    if code == %d:" % (k + 1), "        %s(kind, words)" % ref.split(" ")[1], "        return"]
    out.append('    raise Error("mojolearn core: no schema finish " + String(code))')
    # lane split-build round 2 (2026-12-08): the hooks' dispatch and their imports are core/member_schema_hooks.mojo
    # (HOOKS_OUT, `hooks_text`), so a split build can stage a form of it that asks a hook's family unit; this table
    # forwards, inlined (the same code as before)
    out += ["", "", "@always_inline",
            "def schema_hook(code: Int, e: SchemaEstimator, at: Int, finals: List[SchemaValue],",
            "                mut words: List[Float64], validate: Bool) raises:",
            '    """The param hook `code` (SchemaParam.hook; 0 none) of param `at` (C16); validate False: pack only',
            '    (core/member_schema_hooks.mojo `schema_hooks_dispatch`)."""',
            "    schema_hooks_dispatch(code, e, at, finals, words, validate)"]
    return out


#: The hooks' dispatch module (lane split-build round 2): written beside the table.
HOOKS_OUT = SRC / "core" / "member_schema_hooks.mojo"
#: The schema's hash alone (sub-lane split-verify W6, round 3): the core verify reads it without importing the table
#: (whose hooks and finishes reach family code). AUDIT changed-only (2026-12-10, D1): it no longer carries the package
#: version (PACKAGE_VERSION_OUT below).
HASH_OUT = SRC / "core" / "member_schema_hash.mojo"
#: THE PACKAGE VERSION'S ONE LITERAL (audit changed-only, 2026-12-10, D1). A module of one comptime word, imported by
#: the C root (capi/mojolearn_core_capi.mojo) ONLY: the front of a split build compiles it, no family unit does, and
#: every other reader asks at run time (core/package_version_read.mojo `package_version()`: the process slot the C
#: handshake publishes, else the front's own mojolearn_core_version). So a release's version bump moves the front's
#: bytes and nothing of a unit; tools/ops/capi_split.py keys the front without this module (KEY_VERSION_MODULE, with the
#: proof that the C root is its only importer) and tools/ops/check_versions.py checks it against capi/VERSION.txt.
PACKAGE_VERSION_OUT = SRC / "core" / "package_version.mojo"


def hash_text(digest):
    """core/member_schema_hash.mojo: SCHEMA_HASH, the one place it is written in the library's sources: this one line and
    nothing else, no import (tools/ops/capi_split.py KEY_SCHEMA_MODULE proves it before a verify key leaves it out)."""
    return "\n".join([
        "# SPDX-License-Identifier: Apache-2.0",
        "# GENERATED by tools/ops/gen_member_schema.py from core/schema/*.json; do not edit.",
        '"""The hash of the whole library\'s schema, in this module alone, for the C root (mojolearn_core_schema_hash) and',
        "the verify's own modules. It moves with every edit of every family's schema, so nothing else imports it: a saved",
        "state carries the words of its own classes (core/saved_class_words.mojo), and a reader of the library's word asks at",
        'run time (core/package_version_read.mojo)."""',
        "",
        "comptime SCHEMA_HASH = %d" % digest,
    ]) + "\n"


def package_version_text():
    """core/package_version.mojo: PACKAGE_VERSION, capi/VERSION.txt's one line; imported by the C root only."""
    return "\n".join([
        "# SPDX-License-Identifier: Apache-2.0",
        "# GENERATED by tools/ops/gen_member_schema.py from capi/VERSION.txt; do not edit.",
        '"""The package version, the one literal of it in the C library (audit changed-only, 2026-12-10, D1). Imported by',
        'capi/mojolearn_core_capi.mojo ONLY (the front of a split build): every other reader calls',
        'core/package_version_read.mojo `package_version()` at run time, so no family unit compiles the version and a',
        'release moves no unit\'s bytes (tools/ops/capi_split.py KEY_VERSION_MODULE checks the importers)."""',
        "",
        "# The package version (capi/VERSION.txt).",
        "comptime PACKAGE_VERSION: StaticString = %s" % mojo_str(package_version()),
    ]) + "\n"


def hooks_text(estimators):
    """core/member_schema_hooks.mojo: every param hook's import and `schema_hooks_dispatch` (the body the table's
    `schema_hook` had). tools/ops/capi_split.py reads this file's `from M import ...` lines and `if code == N:` cases
    to send the hooks of a family unit through that unit in a split build: keep both forms one per line."""
    hooks = hook_refs(estimators)
    out = ["# SPDX-License-Identifier: Apache-2.0",
           "# GENERATED by tools/ops/gen_member_schema.py from core/schema/*.json; do not edit (edit the JSON and rerun).",
           '"""The estimator schema\'s param hooks (C16): `schema_hooks_dispatch`, called by',
           'core/member_schema_dispatch.mojo `schema_hook`. Pure functions of their arguments, no state."""',
           "from core.member_schema_types import SchemaEstimator, SchemaValue"]
    imports = {}
    for ref in hooks:
        path, fn = ref.split(" ")
        imports.setdefault(module_of(path), []).append(fn)
    for module in sorted(imports):
        out.append("from %s import %s" % (module, ", ".join(sorted(set(imports[module])))))
    out += ["", "", "def schema_hooks_dispatch(code: Int, e: SchemaEstimator, at: Int, finals: List[SchemaValue],",
            "                          mut words: List[Float64], validate: Bool) raises:",
            '    """The param hook `code` (SchemaParam.hook; 0 none) of param `at` (C16); validate False: pack only."""',
            "    if code == 0:", "        return"]
    for k, ref in enumerate(hooks):
        out += ["    if code == %d:" % (k + 1), "        %s(e, at, finals, words, validate)" % ref.split(" ")[1],
                "        return"]
    out.append('    raise Error("mojolearn core: no schema hook " + String(code))')
    return "\n".join(out) + "\n"


# THE ONE PLACE OF THE VERSION (lane old-python-release, 2026-12-08): capi/VERSION.txt, one line; it replaces the old
# package's bindings/mojolearn/_version.py (tools/release_capi.py freeze-version writes it; every adapter's version
# comes from the manifest this writes)
# A BUILD THAT IS NO RELEASE SAYS SO: between two releases the line is the next release's version and ".dev0" (0.9.2.dev0),
# so an installed package of a development tree is never taken for a published one (0.9.1 has 559 functions; a tree
# after it that also said 0.9.1 had 4,574); which tree it is, the schema hash beside it says (the manifest's "schema_hash",
# mojolearn_core_schema_hash, the catalog's installed.json). freeze-version writes the release's own over it; after a
# release the line becomes the next one's .dev0
VERSION_FILE = SRC / "capi" / "VERSION.txt"
_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+((a|b|rc|\.dev)\d+)?$")


def package_version():
    """The package version: capi/VERSION.txt, one line (read, never imported; one place)."""
    text = VERSION_FILE.read_text().strip() if VERSION_FILE.exists() else ""
    if not _VERSION_RE.match(text):
        raise SchemaError("capi/VERSION.txt must hold one version line like 0.9.1 or 0.9.2.dev0, not %r" % text[:40])
    return text


def statements_text(estimators, digest):
    """THE STATEMENT FORM of the whole table as one Mojo module text: what core/member_schema_table.mojo was until
    lane w55-schema-tables (2026-12-13: 108,763 lines compiled into 22 library units). No file holds it any more. It
    stays the generator's INTERMEDIATE FORM: `estimator_lines` writes each estimator as statements over the structs of
    core/member_schema_types.mojo, `packed_outputs` below packs exactly those statements, and the tool tests read
    this text (the text pool's independent proof, and the proof that the packed rows unpack to these statements)."""
    finishes = finish_refs(estimators)
    hooks = hook_refs(estimators)
    flags = fit_flag_refs(estimators)
    texts = Texts()
    bodies = []
    for i, e in enumerate(estimators):
        bodies += estimator_lines(i, e, texts, hooks, finishes)
    out = [HEAD % head_imports()]
    imports = {}
    for ref in finishes:  # the hooks' imports are core/member_schema_hooks.mojo's (lane split-build round 2)
        path, fn = ref.split(" ")
        imports.setdefault(module_of(path), []).append(fn)
    for module in sorted(imports):
        out.append("from %s import %s" % (module, ", ".join(sorted(set(imports[module])))))
    out.append("from core.member_schema_hooks import schema_hooks_dispatch")
    out.append("")
    out.append("comptime SCHEMA_ESTIMATOR_COUNT = %d" % len(estimators))
    out.append("# The schema hash (tools/ops/gen_member_schema.py `schema_hash`; capi mojolearn_core_schema_hash).")
    out.append("comptime SCHEMA_HASH = %d" % digest)
    # lane P3-F9 SHARED NEED 8 wrote the package version here; AUDIT changed-only (2026-12-10, D1): no more. The table is
    # in every split unit's closure, so the literal made every unit's key and bytes move with each release and no unit
    # was ever reused across one. The literal is core/package_version.mojo (PACKAGE_VERSION_OUT), imported by the C
    # root only; every other reader calls core/package_version_read.mojo `package_version()` at run time.
    out.append("# The fit flags an estimator or a union form ORs into a staged fit's call.flags (C19), read from the")
    out.append("# files the JSON names.")
    for name in sorted(flags):
        out.append("comptime SCHEMA_FIT_FLAG_%s = %d" % (name, flags[name]))
    out.append("# The table index of each estimator (a door names its estimator by it: no name search).")
    for i, e in enumerate(estimators):
        out.append("comptime SCHEMA_INDEX_%s = %d" % (c_name(e["name"]), i))
    out.append("# THE TEXT POOL (lane schema-compact): every distinct refusal text once; a kind text's {@P} / {@E}")
    out.append("# are its param's and estimator's names (core/member_schema_types.mojo `schema_kind_texts`).")
    out.append("# Proved to give every text byte for byte (tools/ops/gen_member_schema.py `Texts.prove`).")
    out += texts.lines()
    out += ["", ""]
    out.append("def schema_estimator_name(index: Int) -> String:")
    for i, e in enumerate(estimators):
        out.append("    if index == %d:" % i)
        out.append("        return String(%s)" % mojo_str(e["name"]))
    out.append('    return String("")')
    out += ["", ""]
    out.append("def schema_estimator(index: Int) raises -> SchemaEstimator:")
    for i, e in enumerate(estimators):
        out.append("    if index == %d:" % i)
        out.append("        return _estimator_%d()" % i)
    out.append('    raise Error("mojolearn core: no estimator " + String(index) + " in the schema table")')
    out += dispatch_lines(finishes, hooks)
    out += bodies
    return "\n".join(out) + "\n"


# ---- THE PACKED TABLE (lane w55-schema-tables, 2026-12-13)
#
# WHAT IS WRITTEN. The table was CODE: one builder function per estimator (`statements_text`), 108,763 lines compiled
# into 22 of the split library's 25 units. It is DATA now (tools/ops/packed_rows.py, the reader
# src/core/packed_rows.mojo), split by the unit that owns each estimator's family:
#
#   core/member_schema_rows_<unit>.mojo  one per unit of tools/ops/capi_units.json that has families: the packed rows
#                                        (one string constant each) of the estimators of those families, their pool
#                                        (the shared texts), and `schema_rows_<unit>(index)`
#   core/member_schema_rows_front.mojo   the same for the estimators whose family no unit holds
#   core/member_schema_rows.mojo         THE SINGLE LIBRARY'S FORM of `schema_packed_row(index, family)`: it imports
#                                        every rows module. In a split build capi/split/front/core/member_schema_rows
#                                        .mojo (hand-written) is staged over it and asks the owning unit
#                                        (core/member_schema_seam.mojo): one generator, both forms
#   core/member_schema_decode.mojo       THE ONE DECODER: a packed row -> the SchemaEstimator the statements built,
#                                        written from the same `Layout` that packs the rows (they cannot drift) and
#                                        from the struct fields of core/member_schema_types.mojo as declared (a new
#                                        field is packed and decoded with no edit here)
#   core/member_schema_directory.mojo    the count, each estimator's name, family and kind (one directory constant,
#                                        read in constant time: a scan of the table decodes nothing) and each family's
#                                        owning unit: its bytes move only when the LIST of estimators (or the unit
#                                        map's families) moves, never with an estimator's contents; in a split build
#                                        only the `index` unit compiles it (lane w622, `directory_text`)
#   core/member_schema_index_names.mojo  SCHEMA_INDEX_* (`index_names_text`); core/member_schema_index.mojo, the
#                                        readers and `schema_estimator_at(index)`, is hand-written since lane w622
#   core/member_schema_dispatch.mojo     `schema_finish` / `schema_hook` (C16, C18), out of the table: only the
#                                        reader (core/member_schema.mojo) reaches the finishes and hooks now
#   core/member_schema_table.mojo        what the C root and the checks still name: the count, SCHEMA_FIT_FLAG_*,
#                                        `schema_estimator_name`, `schema_estimator` (forwarding to the index).
#                                        Compiled into the front only.
#
# WHAT A CHANGE REBUILDS. An edit of one estimator's JSON changes its unit's rows module, (when a saved state's
# meaning depends on it) the class's own word there (`give_class_words`), and (when it is visible to an adapter)
# SCHEMA_HASH in core/member_schema_hash.mojo; the schema's own modules (reader, cache, index, decoder, table) do not
# import the hash. A new struct field changes the decoder and every row's stamp.

UNITS_JSON = REPO / "tools" / "ops" / "capi_units.json"
# (INDEX_OUT, core/member_schema_index.mojo, is no output since lane w622-untangle-hubs: DIRECTORY_OUT and
# INDEX_NAMES_OUT below are, and the index module is hand-written)
DECODE_OUT = SRC / "core" / "member_schema_decode.mojo"
DISPATCH_OUT = SRC / "core" / "member_schema_dispatch.mojo"
ROWS_OUT = SRC / "core" / "member_schema_rows.mojo"
#: the rows modules: core/member_schema_rows_<owner>.mojo (a file of this prefix the generator no longer writes is
#: stale: removed by a run, a difference for --check)
ROWS_PREFIX = "member_schema_rows_"
#: the owner of the estimators whose family no unit holds
FRONT_OWNER = "front"
#: a group's pool in bytes, under tools/ops/packed_rows.py LITERAL_LIMIT with room for the literal's escapes: a rows
#: module whose pool would pass it is written as several groups (`pack_owner`)
POOL_LIMIT = 120000
#: the constructor each packed struct's record starts with (tools/ops/packed_rows.py `Layout` ctors: s text, i int,
#: b flag), in the order of its `__init__` in core/member_schema_types.mojo, which is the order `estimator_lines`
#: writes its arguments in
SCHEMA_CTORS = {"SchemaEstimator": "siii", "SchemaParam": "siii", "SchemaMethod": "siiiiii",
                "SchemaAttribute": "siiiii", "SchemaCond": "ii", "SchemaForm": "i", "SchemaGate": "i",
                "SchemaArray": "siiiibb"}
GENERATED_LINE = ("# GENERATED by tools/ops/gen_member_schema.py from core/schema/*.json; do not edit (edit the JSON "
                  "and rerun).")

_PACKED_ROWS = []


def packed_rows_module():
    """tools/ops/packed_rows.py, the one module object of it whatever imported this file (a test may have imported it
    by name already: the same object, so its PackedError is the one raised here)."""
    if not _PACKED_ROWS:
        module = sys.modules.get("packed_rows")
        if module is None:
            spec = importlib.util.spec_from_file_location("packed_rows",
                                                          Path(__file__).resolve().parent / "packed_rows.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules["packed_rows"] = module
            spec.loader.exec_module(module)
        _PACKED_ROWS.append(module)
    return _PACKED_ROWS[0]


def schema_layout():
    """The packed layout of the schema's structs (tools/ops/packed_rows.py `Layout`), read from
    core/member_schema_types.mojo as declared. SchemaValue is written by hand (`pack_value`: its two constructors);
    a SchemaCheck (SchemaForm.check, SchemaGate.check) is flattened into its holder; the kind texts are written by
    index (a check's) or as one pooled row (a param's `schema_kind_texts` call: the special field "@kind_texts")."""
    pr = packed_rows_module()
    return pr.Layout(pr.parse_structs(SCHEMA_TYPES.read_text()), SCHEMA_CTORS, custom=("SchemaValue",),
                     indexed={("SchemaCheck", "kind_texts"), ("SchemaParam", "kind_texts")},
                     specials={"SchemaParam": ["@kind_texts"]}, owner_from={"SchemaEstimator": "name"})


def unpack_name(struct_name):
    """The decoder function of a packed struct (core/member_schema_decode.mojo): SchemaParam -> schema_unpack_param."""
    return "schema_unpack_" + struct_name[len("Schema"):].lower()


def pack_value(packer, arguments):
    """A SchemaValue's record from its constructor's arguments as `mojo_param` writes them: `(kind, number,
    String(text))` -> form 0, kind, number, text; `(<a List[Float64] variable>^)` -> form 1, the numbers counted
    (`VALUE_DECODER` reads both)."""
    pr = packed_rows_module()
    if len(arguments) == 1 and arguments[0].endswith("^"):
        numbers = packer.floats.get(arguments[0][:-1])
        if numbers is None:
            raise pr.PackedError("SchemaValue(%s): no List[Float64] of that name" % arguments[0])
        return pr.cell_int(1) + pr.cells_floats(numbers), ("SchemaValue", "numbers", list(numbers))
    if len(arguments) == 3:
        kind, number, text = packer.int_of(arguments[0]), packer.float_of(arguments[1]), packer.text_of(arguments[2])
        return (pr.cell_int(0) + pr.cell_int(kind) + pr.cell_float(number) + packer.pool.text(text),
                ("SchemaValue", kind, number, text))
    raise pr.PackedError("SchemaValue(%s): not one of the two constructors the table writes" % ", ".join(arguments))


def read_value(reader):
    """The Python mirror of `VALUE_DECODER` (the tool tests' reading of a packed SchemaValue)."""
    form = reader.next_int()
    if form == 1:
        return ("SchemaValue", "numbers", reader.next_floats())
    if form != 0:
        raise packed_rows_module().PackedError("a SchemaValue of form %d" % form)
    kind = reader.next_int()
    number = reader.next_float()
    return ("SchemaValue", kind, number, reader.next_text())


def pack_kind_texts(packer, arguments):
    """`schema_kind_texts(<param>, <owner>.name, t0 .. t9)` -> the param's "@kind_texts" field: ONE pool entry per
    distinct row (a mask of the kinds that have a text, then those texts, each a pool entry itself), named by the
    param. The decoder fills the {@P} / {@E} slots as `schema_kind_texts` did (`KIND_TEXT_LINES`)."""
    pr = packed_rows_module()
    if len(arguments) != 2 + VALUE_KIND_COUNT:
        raise pr.PackedError("schema_kind_texts takes the param, the owner's name and %d texts" % VALUE_KIND_COUNT)
    mask, cells = 0, []
    for k, argument in enumerate(arguments[2:]):
        if argument == '""':
            continue
        mask |= 1 << k
        cells.append(packer.pool.text(packer.text_of(argument)))
    packer.add_special(arguments[0], "@kind_texts", packer.pool.ref(pr.cell_int(mask) + "".join(cells)))


def read_kind_texts(reader):
    """The Python mirror of `KIND_TEXT_LINES`: {kind: pool entry} of a packed kind-text row."""
    entry = reader.next_pooled()
    mask = entry.next_int()
    return {k: entry.next_text() for k in range(VALUE_KIND_COUNT) if (mask >> k) & 1}


#: the name prefix of the decoder's shared field readers (tools/ops/packed_rows.py `Layout.setter_lines`; lane
#: w59-specialization): a scalar field's branch is one call of its type's reader, so the read is compiled once per
#: module, not once per field (the decoder runs once per estimator per binary: nothing repeated pays the call)
DECODE_SETTERS = "_schema_set"

#: the decoder's branch of SchemaParam's "@kind_texts" (`Layout.decoder_lines` special_lines)
KIND_TEXT_LINES = ["var entry = r.next_pooled()",
                   "var mask = entry.next_int()",
                   "for k in range(SCHEMA_VALUE_KINDS):  # small-loop(the value kinds: ten)",
                   "    if ((mask >> k) & 1) != 0:",
                   "        schema_kind_text_fill(v, {owner}, k, entry.next_text())"]

#: the decoder of a SchemaValue (`pack_value` writes what it reads)
VALUE_DECODER = [
    "", "",
    "def schema_unpack_value(mut r: PackedReader, owner: String) raises -> SchemaValue:",
    '    """One packed SchemaValue (tools/ops/gen_member_schema.py `pack_value`): form 1 a NUMBERS value (its',
    '    elements counted), form 0 a kind, its number and its text (the constructors the statement form called)."""',
    "    var form = r.next_int()",
    "    if form == 1:",
    "        return SchemaValue(r.next_floats())",
    "    if form != 0:",
    '        raise Error("mojolearn core: packed rows: a SchemaValue of form " + String(form))',
    "    var kind = r.next_int()",
    "    var number = r.next_float()",
    "    return SchemaValue(kind, number, r.next_text())",
]


def builder_statements(lines):
    """The statements of one builder (`estimator_lines`): its `def`, docstring, comments, blank lines and `return`
    dropped (what `StatementPacker.feed` reads)."""
    out = []
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#") or s.startswith("def ") or s.startswith('"""') or s.startswith("return "):
            continue
        out.append(line)
    return out


def text_resolver(texts):
    """name -> text for the statements' named texts: a pool entry `_T<n>` of `texts` (a kind text: its template, the
    slots unfilled), or a logical name the pool was given (the tool tests' NamedTexts). Call it after every builder
    was written: the pool is complete then."""
    entries = texts.entries()

    def named(name):
        tail = name[len(texts.prefix):]
        if name.startswith(texts.prefix) and tail.isdigit() and int(tail) < len(entries):
            return entries[int(tail)]
        if name in texts.items:
            return texts.items[name]
        raise SchemaError("%s names no text of the table's pool" % name)

    return named


def schema_words(flags):
    """{name: int} of every named integer a statement may hold: core's SCHEMA_* words and the fit flags."""
    words = dict(core_words())
    for name, value in flags.items():
        words["SCHEMA_FIT_FLAG_" + name] = value
    return words


def pack_estimator(layout, words, named, pool, statements, stamp=None):
    """One estimator's packed row from its builder's statements: the layout's stamp, then its SchemaEstimator
    record (the builder's `e`). `pool`: its group's."""
    pr = packed_rows_module()
    packer = pr.StatementPacker(layout, words, named, pool, custom={"SchemaValue": pack_value},
                                calls={"schema_kind_texts": pack_kind_texts})
    for line in statements:
        packer.feed(line)
    return pr.cell_int(layout.stamp() if stamp is None else stamp) + packer.record("e")


def unpack_estimator(layout, row, pool_text):
    """The Python mirror of core/member_schema_decode.mojo `schema_decode_estimator`: (stamp, the record's tree as
    tools/ops/packed_rows.py `Layout.unpack` gives it). The tool tests compare it with the statements."""
    pr = packed_rows_module()
    reader = pr.Reader(row, pool_text)
    stamp = reader.next_int()
    tree = layout.unpack(reader, "SchemaEstimator", {"SchemaValue": read_value},
                         {("SchemaParam", "@kind_texts"): read_kind_texts})
    if reader.at != len(reader.data):
        raise pr.PackedError("a packed estimator row has %d bytes after its record" % (len(reader.data) - reader.at))
    return stamp, tree


def schema_owners(estimators, units=None):
    """[(owner, [table indexes])]: FRONT_OWNER first, then every unit of tools/ops/capi_units.json that has families,
    in the map's order; an estimator belongs to the unit holding its family, else to the front. A unit with families
    and no estimator still has its (empty) rows module: every such unit's root answers the same seam."""
    if units is None:
        units = json.loads(UNITS_JSON.read_text())["units"]
    unit_of = {}
    order = [FRONT_OWNER]
    for u in units:
        if not u.get("families"):
            continue
        if not re.match(r"^[a-z][a-z0-9]*$", str(u.get("unit"))) or u["unit"] == FRONT_OWNER:
            raise SchemaError("tools/ops/capi_units.json: unit %r cannot name a rows module" % (u.get("unit"),))
        order.append(u["unit"])
        for family in u["families"]:
            if int(family) in unit_of:
                raise SchemaError("tools/ops/capi_units.json: family %s is in units %s and %s"
                                  % (family, unit_of[int(family)], u["unit"]))
            unit_of[int(family)] = u["unit"]
    members = {name: [] for name in order}
    for i, e in enumerate(estimators):
        members[unit_of.get(e["_family"], FRONT_OWNER)].append(i)
    return [(name, members[name]) for name in order]


def pack_owner(layout, words, named, estimators, bodies, indexes, limit=POOL_LIMIT):
    """One rows module's content: (pools, [(table index, row, its pool's number)]). The estimators are packed in
    table order into one group; when a group's pool passes `limit` bytes with an estimator, that estimator opens the
    next group (`Pool.rollback`), so no pool literal passes what the tree is known to compile."""
    pr = packed_rows_module()
    stamp = layout.stamp()
    pools, rows = [], []
    pool = pr.Pool()
    held = 0
    for i in indexes:
        try:
            mark = pool.mark()
            row = pack_estimator(layout, words, named, pool, bodies[i], stamp)
            if held and pool.size > limit:
                pool.rollback(mark)
                pools.append(pool.packed())
                pool, held = pr.Pool(), 0
                row = pack_estimator(layout, words, named, pool, bodies[i], stamp)
        except pr.PackedError as problem_text:
            raise SchemaError("%s: %s" % (estimators[i]["name"], problem_text))
        rows.append((i, row, len(pools)))
        held += 1
    pools.append(pool.packed())
    return pools, rows


def rows_path(owner):
    return SRC / "core" / ("%s%s.mojo" % (ROWS_PREFIX, owner))


def _literal(text, what):
    pr = packed_rows_module()
    try:
        return pr.mojo_literal(text)
    except pr.PackedError as problem_text:
        raise SchemaError("%s: %s" % (what, problem_text))


def rows_text(owner, pools, rows, estimators):
    """core/member_schema_rows_<owner>.mojo: the owner's pools and rows as string constants and
    `schema_rows_<owner>(index)`."""
    what = ("the estimators whose family no unit of tools/ops/capi_units.json holds" if owner == FRONT_OWNER
            else "the estimators of the families tools/ops/capi_units.json gives the `%s` unit" % owner)
    out = ["# SPDX-License-Identifier: Apache-2.0", GENERATED_LINE,
           '"""THE ESTIMATOR SCHEMA ROWS, PACKED (lane w55-schema-tables), of %s.' % what,
           "One string constant per estimator (`_R<table index>`: the packed SchemaEstimator, core/packed_rows.mojo's",
           "format, written by tools/ops/packed_rows.py from the statements of `estimator_lines`) and one per pool",
           "(`_P<n>`: the texts its rows share). core/member_schema_decode.mojo reads a row into the SchemaEstimator the",
           "statements built, once per estimator per binary (core/member_schema_cache.mojo). Constants and one pure",
           'function: no state (a second binary compiling this file in holds none). Imports no family."""']
    if rows:
        out.append("from core.packed_rows import PackedText, packed_text")
        out.append("")
        used = sorted({g for _i, _row, g in rows})
        for g in used:
            out.append("comptime _P%d: StaticString = %s" % (g, _literal(pools[g], "%s rows, pool %d" % (owner, g))))
        for i, row, _g in rows:
            out.append("# %s" % estimators[i]["name"])
            out.append("comptime _R%d: StaticString = %s" % (i, _literal(row, estimators[i]["name"])))
    else:
        out.append("from core.packed_rows import PackedText")
    out += ["", "", "def schema_rows_%s(index: Int) raises -> PackedText:" % owner,
            '    """Estimator `index`\'s packed row and its pool; an estimator of another rows module is refused in',
            '    words. Called once per estimator per binary."""']
    for i, _row, g in rows:
        out += ["    if index == %d:" % i, "        return packed_text(_R%d, _P%d)" % (i, g)]
    out.append('    raise Error("RuntimeError: mojolearn core: estimator " + String(index) + " has no schema row in the %s '
               'rows (an internal error: the tables of this build disagree; please report it)")'
               % owner)
    return "\n".join(out) + "\n"


def rows_index_text(owners, count):
    """core/member_schema_rows.mojo, the single library's form: `schema_packed_row(index, family)` over every rows
    module, by one byte per estimator naming its module."""
    if len(owners) > 70:
        raise SchemaError("%d rows modules: the owner byte holds 70" % len(owners))
    place = {}
    for g, (_owner, indexes) in enumerate(owners):
        for i in indexes:
            place[i] = g
    letters = "".join(chr(48 + place[i]) for i in range(count))
    out = ["# SPDX-License-Identifier: Apache-2.0", GENERATED_LINE,
           '"""THE ESTIMATOR SCHEMA ROWS, THE SINGLE LIBRARY\'S FORM (lane w55-schema-tables): `schema_packed_row`, the',
           "packed row of an estimator from the rows module that holds it (core/member_schema_rows_<owner>.mojo: one per",
           "unit of tools/ops/capi_units.json that has families, and the front's). The single library, the in-place",
           "checks and every wheel unit compile this form: every rows module is in it. In a split build",
           "capi/split/front/core/member_schema_rows.mojo is staged over this file: the same name, answered by the unit",
           "that owns the estimator's family (core/member_schema_seam.mojo), so a binary of a split build compiles the",
           'rows of no family but its own. Constants and one pure function: no state. Imports no family."""',
           "from core.packed_rows import PackedText"]
    for owner, _indexes in owners:
        out.append("from core.%s%s import schema_rows_%s" % (ROWS_PREFIX, owner, owner))
    out += ["",
            "#: per estimator, the rows module that holds its row: the byte \"0\" + the module's place in the imports above",
            "comptime _OWNERS: StaticString = %s" % _literal(letters, "the owners' directory"),
            "", "",
            "def _owner_at(owners: StaticString, index: Int) -> Int:",
            "    var p = owners.unsafe_ptr()",
            "    return Int(p[unsafe_offset=index]) - 48",
            "", "",
            "def schema_packed_row(index: Int, family: Int) raises -> PackedText:",
            '    """Estimator `index`\'s packed row and its pool. `family` (its member family) is the split form\'s',
            '    argument: it names the unit there; this form reads the owners\' directory. Once per estimator per binary',
            '    (core/member_schema_cache.mojo keeps what the decoder builds)."""',
            "    if index < 0 or index >= %d:" % count,
            '        raise Error("mojolearn core: no estimator " + String(index) + " in the schema table")',
            "    var owner = _owner_at(_OWNERS, index)"]
    for g, (owner, _indexes) in enumerate(owners):
        out += ["    if owner == %d:" % g, "        return schema_rows_%s(index)" % owner]
    out.append('    raise Error("mojolearn core: estimator " + String(index) + " has no rows module")')
    return "\n".join(out) + "\n"


def family_owner_bytes(estimators, units=None):
    """The owners' bytes of the directory (core/member_schema_directory_read.mojo `unit_of_family`): one byte per
    member family number from 0 to the highest one any unit of tools/ops/capi_units.json or any estimator names, "0" +
    the index of the unit that holds the family (its place in the map's "units", the index tools/ops/capi_split.py
    writes as SPLIT_UNIT_<U>), "." when no unit holds it. The split build's question "which unit holds family F" is
    this byte, read by every image from the one directory, so no unit compiles the family map for it."""
    if units is None:
        units = json.loads(UNITS_JSON.read_text())["units"]
    # only a unit that holds a member family is written as a byte ("0" + its index, a printable character up to
    # index 70); units after the last such one (function-only, stack and launch units) may be as many as the map's
    # slots allow (lane w956's nine launch units took the map to 71, 2026-12-27)
    holders = [i for i, u in enumerate(units) if u.get("families")]
    if holders and max(holders) > 70:
        raise SchemaError("tools/ops/capi_units.json: unit %s holds a member family at index %d: the owners' byte "
                          "holds 70; put the units that hold families first" % (units[max(holders)]["unit"], max(holders)))
    unit_of = {}
    for i, u in enumerate(units):
        for family in u.get("families") or []:
            # (audit w622a: the FIRST unit naming a family holds it, as core/split_unit_map_families.mojo's if-chain,
            # tools/ops/capi_split.py `_family_fns`, answers in the unit order)
            unit_of.setdefault(int(family), i)
    top = max([f for f in unit_of] + [e["_family"] for e in estimators if _is_int(e.get("_family"))] + [0])
    if top > 999:
        raise SchemaError("member family %d does not fit the directory's three digits" % top)
    return "".join(chr(48 + unit_of[f]) if f in unit_of else "." for f in range(top + 1))


#: lane w622-untangle-hubs (2026-12-21): THE LIST OF ESTIMATORS IS COMPILED INTO ONE PLACE. The generated index
#: (core/member_schema_index.mojo: the count, the directory, every SCHEMA_INDEX_*) was in 19 of the split library's 29
#: libraries; one estimator added, removed or renamed anywhere rebuilt all 19. Now:
#:   core/member_schema_directory.mojo    GENERATED: the count, the directory, the names and the families' owners as
#:                                        constants and `schema_directory_here()`, their words. Compiled by the single
#:                                        library and the programs that compile the core in (through
#:                                        core/member_schema_directory_source.mojo) and, in a split build, by the
#:                                        `index` unit ONLY (capi/split/unit_index.mojo answers its words)
#:   core/member_schema_index_names.mojo  GENERATED: SCHEMA_INDEX_<ESTIMATOR>, the table index of each estimator of
#:                                        INDEX_NAMES (audit w622a: only those), for the few sources that name an
#:                                        estimator by its index at compile time (ensemble/meta_admit_causal.mojo: a
#:                                        compile-time constant stays one)
#:   core/member_schema_index.mojo        HAND-WRITTEN now: the readers (`schema_directory`, `schema_name_at`, ...,
#:                                        `schema_estimator_at`) over core/member_schema_directory_read.mojo's one body
DIRECTORY_OUT = SRC / "core" / "member_schema_directory.mojo"
INDEX_NAMES_OUT = SRC / "core" / "member_schema_index_names.mojo"


#: audit w622a: the estimators whose table index a door names at COMPILE TIME (ensemble/meta_admit_causal.mojo: a
#: compile-time constant stays one). Only these are written into core/member_schema_index_names.mojo, so the file (and
#: the meta unit that imports it) does not move when an estimator is added: with the append-only table order
#: (`table_order`) their indexes never move. A door that needs another adds its class name here
#: (tools/tests/test_untangle_demo.py refuses a SCHEMA_INDEX_* used in src/ that is not written).
INDEX_NAMES = ("LinearRegression", "LogisticRegression", "Ridge")


def index_names_text(estimators):
    """core/member_schema_index_names.mojo: SCHEMA_INDEX_<ESTIMATOR> for each estimator of INDEX_NAMES (constants
    only); a name of INDEX_NAMES that no schema has is refused."""
    at = {e["name"]: i for i, e in enumerate(estimators)}
    missing = [n for n in INDEX_NAMES if n not in at]
    if missing:
        raise SchemaError("INDEX_NAMES names no schema estimator: %s" % ", ".join(missing))
    out = ["# SPDX-License-Identifier: Apache-2.0", GENERATED_LINE,
           '"""THE TABLE INDEX OF THE ESTIMATORS A DOOR NAMES AT COMPILE TIME (lane w622-untangle-hubs moved them out',
           "of core/member_schema_index.mojo; audit w622a: only tools/ops/gen_member_schema.py INDEX_NAMES): a door that",
           "names its estimator by index reads a constant, no name search. The table order is append-only, so these",
           "bytes do not move when an estimator is added; import it only where an index is needed at compile time",
           '(ensemble/meta_admit_causal.mojo). Constants only: no state, no import."""', ""]
    out += ["comptime SCHEMA_INDEX_%s = %d" % (c_name(n), at[n]) for n in INDEX_NAMES]
    return "\n".join(out) + "\n"


def directory_text(estimators, units=None):
    """core/member_schema_directory.mojo: the count, the names, families and kinds as one fixed-width directory (16
    digits an estimator: its name's byte offset in the names text, 6; its byte count, 3; its family, 3; its kind, 4),
    the families' owners (`family_owner_bytes`) and `schema_directory_here`."""
    owners = family_owner_bytes(estimators, units)
    directory, names, offset = [], [], 0
    for e in estimators:
        raw = e["name"].encode("utf-8")
        family, kind = e.get("_family"), e.get("kind")
        if (not _is_int(family) or not 0 <= family <= 999 or not _is_int(kind) or not 0 <= kind <= 9999
                or not 0 < len(raw) <= 999 or offset > 999999):
            raise SchemaError("%s: its name (%d bytes at %d), family (%r) or kind (%r) does not fit the index's "
                              "directory" % (e["name"], len(raw), offset, family, kind))
        directory.append("%06d%03d%03d%04d" % (offset, len(raw), family, kind))
        names.append(e["name"])
        offset += len(raw)
    out = ["# SPDX-License-Identifier: Apache-2.0", GENERATED_LINE,
           '"""THE ESTIMATOR SCHEMA\'S DIRECTORY, ITS CONSTANTS (lane w622-untangle-hubs; was the generated part of',
           "core/member_schema_index.mojo, lane w55-schema-tables): how many estimators the table holds, each one's",
           "name, member family and kind as ONE fixed-width directory (16 digits an estimator: its name's byte offset in",
           "`_NAMES`, its byte count, its family, its kind), and per member family the unit that holds its rows (`_OWNERS`:",
           "\"0\" + the unit's index of tools/ops/capi_units.json, \".\" for none). Read through",
           "core/member_schema_directory_read.mojo `SchemaDirectory`, the one body; `schema_directory_here` gives its words.",
           "",
           "WHO COMPILES IT. The single library and every program that compiles the core in (through",
           "core/member_schema_directory_source.mojo), and in a SPLIT build the `index` unit alone",
           "(capi/split/unit_index.mojo answers these words once per column; the split form of",
           "core/member_schema_directory_source.mojo asks it), so the LIST of estimators moving (one added, removed,",
           "renamed or moved to another family or unit) rebuilds that small unit and no family unit. Constants and one",
           'pure function: no state (a second binary compiling this file in holds none). Imports no family."""',
           "from core.member_schema_directory_read import SchemaDirectory",
           "",
           "comptime SCHEMA_DIRECTORY_COUNT = %d" % len(estimators),
           "comptime _DIRECTORY: StaticString = %s" % _literal("".join(directory), "the directory"),
           "comptime _NAMES: StaticString = %s" % _literal("".join(names), "the directory's names"),
           "comptime _OWNERS: StaticString = %s" % _literal(owners, "the families' owners"),
           "", "",
           "@always_inline",
           "def schema_directory_here() -> SchemaDirectory:",
           '    """The directory of the constants this binary compiles (comptime addresses: no lookup, no lock)."""',
           "    return SchemaDirectory(SCHEMA_DIRECTORY_COUNT, Int(_DIRECTORY.unsafe_ptr()), Int(_NAMES.unsafe_ptr()),",
           "        Int(_OWNERS.unsafe_ptr()), _OWNERS.byte_length())"]
    return "\n".join(out) + "\n"


def decode_text(layout):
    """core/member_schema_decode.mojo: the decoder of every packed struct of `layout`, its stamp, and
    `schema_decode_estimator`."""
    try:
        decoders = layout.decoder_lines(unpack_name, {("SchemaParam", "@kind_texts"): KIND_TEXT_LINES},
                                        setters=DECODE_SETTERS)
    except packed_rows_module().PackedError as problem_text:
        raise SchemaError("the schema decoder: %s" % problem_text)
    out = ["# SPDX-License-Identifier: Apache-2.0",
           "# GENERATED by tools/ops/gen_member_schema.py from the structs of core/member_schema_types.mojo; do not edit",
           "# (edit the struct and rerun: a field is packed and decoded as declared).",
           '"""THE ESTIMATOR SCHEMA\'S DECODER (lane w55-schema-tables): a packed row (core/packed_rows.mojo; the rows are',
           "core/member_schema_rows_<owner>.mojo) read into the SchemaEstimator the generator's statements built. One",
           "function per packed struct: its constructor's cells, then (field id, value) pairs to the record's end mark;",
           "the field ids are the struct's fields in declaration order (tools/ops/packed_rows.py `Layout`, the same object",
           "that packed the rows). SCHEMA_DECODE_STAMP is the layout's hash: every row starts with it, and a row of",
           "another layout (a unit of a split library built from other sources) is refused in words before a field is",
           "read. Other packed tables that hold these structs (a function's params) read them with the same functions.",
           "",
           "COST. Called once per estimator per binary (core/member_schema_cache.mojo keeps the result): a few thousand",
           "cells, each one bounds-checked read and one compare chain to its field. No state: a second binary compiling",
           "this file in holds none. Imports no family.",
           "",
           "SIZE (lane w59-specialization, 2026-12-13). A scalar field's branch calls the reader of its type",
           "(`%s_text(r, v.name)`: the functions below, `@no_inline`, each the one statement the" % DECODE_SETTERS,
           "branch held: `dst = r.next_text()`, `dst.append(r.next_text())`). The reads were compiled into every",
           "branch: 305 KB of code in each of the 17 library units that hold rows (schema_unpack_param alone 191 KB),",
           "for a function that runs once per estimator. The cells read, their order and the fields written are the",
           'same."""',
           "from core.packed_rows import PackedReader, PackedText",
           "from core.member_schema_types import (",
           "    SchemaArray, SchemaAttribute, SchemaCond, SchemaEstimator, SchemaForm, SchemaGate, SchemaMethod, SchemaParam,",
           "    SchemaValue, SCHEMA_VALUE_KINDS, schema_kind_text_fill,",
           ")",
           "",
           "#: the layout's stamp (tools/ops/packed_rows.py `Layout.stamp`): first in every row",
           "comptime SCHEMA_DECODE_STAMP = %d" % layout.stamp()]
    out += layout.setter_lines(DECODE_SETTERS)
    out += VALUE_DECODER
    out += decoders
    out += ["", "",
            "def schema_decode_estimator_at(mut r: PackedReader) raises -> SchemaEstimator:",
            '    """The SchemaEstimator written at the reader\'s place as tools/ops/gen_member_schema.py `pack_estimator`',
            '    writes one: the layout\'s stamp (checked), then the record. For a packed table that holds an estimator',
            '    inside a row of its own (a function\'s params); the reader is left after the record."""',
            "    var stamp = r.next_int()",
            "    if stamp != SCHEMA_DECODE_STAMP:",
            '        raise Error("RuntimeError: mojolearn core: an estimator\'s schema row was written for another reader (row "',
            '            + String(stamp) + ", reader " + String(SCHEMA_DECODE_STAMP)',
            '            + "): install the library\'s units built together")',
            '    var e = %s(r, String(""))' % unpack_name("SchemaEstimator"),
            "    return e^",
            "", "",
            "def schema_decode_estimator(text: PackedText) raises -> SchemaEstimator:",
            '    """The SchemaEstimator of a packed row and its pool (module note)."""',
            "    var r = PackedReader(text)",
            "    var e = schema_decode_estimator_at(r)",
            "    return e^"]
    return "\n".join(out) + "\n"


def dispatch_text(finishes, hooks):
    """core/member_schema_dispatch.mojo: `schema_finish` and `schema_hook` (`dispatch_lines`), with the finishes'
    imports; the hooks' are core/member_schema_hooks.mojo's."""
    out = ["# SPDX-License-Identifier: Apache-2.0", GENERATED_LINE,
           '"""The estimator schema\'s generated dispatch (lane w55-schema-tables moved it out of',
           "core/member_schema_table.mojo, which every importer of a table constant compiled): the estimator finish",
           "functions (`schema_finish`, C18) and the parameter hooks (`schema_hook`, C16). Imported by the reader",
           "(core/member_schema.mojo) only. Pure functions of their arguments, no state (a second image compiling this",
           'file in holds no state of them)."""',
           "from core.member_schema_types import SchemaEstimator, SchemaValue"]
    imports = {}
    for ref in finishes:
        path, fn = ref.split(" ")
        imports.setdefault(module_of(path), []).append(fn)
    for module in sorted(imports):
        out.append("from %s import %s" % (module, ", ".join(sorted(set(imports[module])))))
    out.append("from core.member_schema_hooks import schema_hooks_dispatch")
    out += dispatch_lines(finishes, hooks)
    return "\n".join(out) + "\n"


def mojo_text(estimators):
    """core/member_schema_table.mojo: the names the C root and the checks use (the count, the fit flags,
    `schema_estimator_name`, `schema_estimator`); never the schema hash (HASH_OUT alone holds it). The table itself is
    the rows modules (`packed_outputs`); each estimator's SCHEMA_INDEX_* is the index module's."""
    flags = fit_flag_refs(estimators)
    out = ["# SPDX-License-Identifier: Apache-2.0", GENERATED_LINE,
           '"""The estimator schema table\'s public words (core/member_schema_types.mojo; read by core/member_schema.mojo).',
           "Lane w55-schema-tables (2026-12-13): the table itself is PACKED DATA now, one rows module per library unit",
           "(core/member_schema_rows_<owner>.mojo, read by core/member_schema_decode.mojo through",
           "core/member_schema_index.mojo); this module keeps the names its importers use and forwards the two functions.",
           "The finish and hook dispatch is core/member_schema_dispatch.mojo. An importer that needs the count, a name or",
           "an estimator only imports core/member_schema_index.mojo (no hash: its bytes do not move with an estimator's",
           'contents); one that needs the hash only, core/member_schema_hash.mojo. Constants and forwards: no state."""',
           "from core.member_schema_types import SchemaEstimator",
           "from core.member_schema_index import schema_estimator_at",
           "# lane w622-untangle-hubs: this module is the front's alone (the C enumeration's names), so it reads the",
           "# directory's constants directly, as it read the generated index's: no lookup per name asked",
           "from core.member_schema_directory import schema_directory_here",
           "",
           "comptime SCHEMA_ESTIMATOR_COUNT = %d" % len(estimators),
           "# The fit flags an estimator or a union form ORs into a staged fit's call.flags (C19), read from the",
           "# files the JSON names (the rows carry their values)."]
    for name in sorted(flags):
        out.append("comptime SCHEMA_FIT_FLAG_%s = %d" % (name, flags[name]))
    # lane w513a: THE PUBLIC ENUMERATION (capi mojolearn_estimator_count / _name). The table keeps every estimator,
    # the ones the schema marks "internal" included (the core makes them itself: `_IterableCV` from explicit folds);
    # the C enumeration names only the public ones, the same set as the manifest and MOJOLEARN_ESTIMATOR_COUNT
    # (`public_estimators`). Four digits per public estimator: its table index. Read once per enumeration call.
    public = set(id(e) for e in public_estimators(estimators))
    public_index = [i for i, e in enumerate(estimators) if id(e) in public]
    if len(estimators) > 9999:
        raise SchemaError("the public enumeration's index has four digits: %d estimators do not fit" % len(estimators))
    out += ["# The public estimators (mojolearn_estimator_count / _name; the manifest's and MOJOLEARN_ESTIMATOR_COUNT's",
            "# set): every estimator but the ones the schema marks internal, each one's table index in four digits.",
            "comptime SCHEMA_PUBLIC_ESTIMATOR_COUNT = %d" % len(public_index),
            "comptime _PUBLIC_INDEX: StaticString = %s" % _literal("".join("%04d" % i for i in public_index),
                                                                  "the public enumeration's index")]
    # (SCHEMA_INDEX_<ESTIMATOR> is core/member_schema_index.mojo's: a door that names its estimator by index compiles
    # the index, whose bytes move with the LIST of estimators, not this module and its hash)
    out += ["", "",
            "def schema_public_index(k: Int) -> Int:",
            '    """The table index of public estimator `k` (0 .. SCHEMA_PUBLIC_ESTIMATOR_COUNT - 1); -1 outside."""',
            "    if k < 0 or k >= SCHEMA_PUBLIC_ESTIMATOR_COUNT:",
            "        return -1",
            "    var p = _PUBLIC_INDEX.unsafe_ptr()",
            "    var value = 0",
            "    for j in range(4):  # small-loop(four digits)",
            "        value = value * 10 + (Int(p[unsafe_offset=k * 4 + j]) - 48)",
            "    return value",
            "", "",
            "@always_inline",
            "def schema_estimator_name(index: Int) -> String:",
            '    """The public class name of estimator `index` ("" outside the table)."""',
            "    return schema_directory_here().name_at(index)",
            "", "",
            "@always_inline",
            "def schema_estimator(index: Int) raises -> SchemaEstimator:",
            '    """Estimator `index`, built from its packed row (core/member_schema_index.mojo `schema_estimator_at`)."""',
            "    return schema_estimator_at(index)"]
    return "\n".join(out) + "\n"


def packed_outputs(estimators):
    """{path: text} of every module of the packed table (the note above)."""
    finishes = finish_refs(estimators)
    hooks = hook_refs(estimators)
    texts = Texts()
    bodies = [builder_statements(estimator_lines(i, e, texts, hooks, finishes)) for i, e in enumerate(estimators)]
    texts.prove()
    try:
        layout = schema_layout()
    except packed_rows_module().PackedError as problem_text:
        raise SchemaError("the schema's packed layout: %s" % problem_text)
    words = schema_words(fit_flag_refs(estimators))
    named = text_resolver(texts)
    owners = schema_owners(estimators)
    outputs = {}
    for owner, indexes in owners:
        pools, rows = pack_owner(layout, words, named, estimators, bodies, indexes)
        outputs[rows_path(owner)] = rows_text(owner, pools, rows, estimators)
    outputs[ROWS_OUT] = rows_index_text(owners, len(estimators))
    outputs[DIRECTORY_OUT] = directory_text(estimators)
    outputs[INDEX_NAMES_OUT] = index_names_text(estimators)
    outputs[DECODE_OUT] = decode_text(layout)
    outputs[DISPATCH_OUT] = dispatch_text(finishes, hooks)
    outputs[MOJO_OUT] = mojo_text(estimators)
    return outputs


def stale_rows(outputs):
    """The rows modules in the tree this run does not write (a unit removed from the map or renamed)."""
    return sorted(p for p in (SRC / "core").glob(ROWS_PREFIX + "*.mojo") if p not in outputs)


# ---- THE C SECTION (capi/mojolearn_estimators.h)


NOTICES = SRC / "core" / "member_notices.mojo"
#: the categories, apart from the renderer of the codes (core/member_notice_text.mojo) since lane w755
NOTICE_CATEGORY = SRC / "core" / "member_notice_category.mojo"


def notice_lines():
    """The fit notices' C constants (lane RECONCILE; the DECISIONS audit's NEED): MOJOLEARN_NOTICE_<CODE> from
    core/member_notices.mojo (and MOJOLEARN_NOTICE_WORDS, the words of one notice in MOJOLEARN_BLOCK_NOTICES) and
    MOJOLEARN_NOTICE_CATEGORY_<NAME> from core/member_notice_category.mojo, read from the core's own lines so the header
    cannot drift; mojolearn_estimator_notice (W1) renders a state's notices as these categories and texts."""
    out = ["/* the fit notices of a state (core/member_notices.mojo): the codes of MOJOLEARN_BLOCK_NOTICES' triples",
           " * [code, a, b]; mojolearn_estimator_notice gives each warning's category and text (core/member_notice_text",
           " * .mojo, the Python door's words) */"]
    found = 0
    codes = {}
    for path, category in [(NOTICES, False)] + [(p, False) for p in notice_leaves()] + [(NOTICE_CATEGORY, True)]:
        text = path.read_text() if path.exists() else ""
        for m in re.finditer(r"^comptime MEMBER_(NOTICE_\w+) = (\d+)", text, re.M):
            if m.group(1).startswith("NOTICE_CATEGORY_") != category:
                continue
            if not category and m.group(1) != "NOTICE_WORDS":
                if int(m.group(2)) in codes:
                    raise SchemaError("notice code %s is MEMBER_%s and MEMBER_%s: a code is never reused"
                                      % (m.group(2), codes[int(m.group(2))], m.group(1)))
                codes[int(m.group(2))] = m.group(1)
            out.append("#define MOJOLEARN_%s %s" % (m.group(1), m.group(2)))
            found += 1
    if not found:
        raise SchemaError("core/member_notices.mojo declares no MEMBER_NOTICE_* code")
    return out + [""]


#: lane w622-untangle-hubs (2026-12-21): A NEW NOTICE CODE IS A LEAF. core/member_notices.mojo (the mechanism and
#: codes 1 .. 31) was in 15 of 29 libraries: one code appended there rebuilt all 15. A code added since is its own
#: module core/member_notice_code_<name>.mojo (one `comptime MEMBER_NOTICE_<NAME> = <n>`, the next free number),
#: imported by its producer and by core/member_notice_text.mojo (its words) only; the header's MOJOLEARN_NOTICE_<NAME>
#: is read from the leaves too (`notice_lines`), and two modules giving one number are refused.


def notice_leaves():
    """The notice-code leaves (core/member_notice_code_*.mojo), in name order (tools/ops/member_leaves.py)."""
    return _LEAVES.notice_leaf_paths(SRC / "core")


def notice_category_words():
    """{Python warning class: category code} of the core's notice categories, read from
    core/member_notice_category.mojo's own lines (the MEMBER_NOTICE_CATEGORY_<NAME> codes and
    `member_notice_category_name`'s `if category == MEMBER_NOTICE_CATEGORY_<NAME>: return String("<Class>")` pairs), so
    the manifest's "notice_categories" cannot drift from the core: the words an adapter prints or raises a warning as
    (the Lean and MATLAB C files' words header, plan.c_words_header), never a table of the adapter's own."""
    text = NOTICE_CATEGORY.read_text() if NOTICE_CATEGORY.exists() else ""
    codes = {m.group(1): int(m.group(2)) for m in re.finditer(r"^comptime MEMBER_(NOTICE_CATEGORY_\w+) = (\d+)", text,
                                                              re.M)}
    words = {}
    for m in re.finditer(r"if category == MEMBER_(NOTICE_CATEGORY_\w+):\s*\n\s*return String\(\"(\w+)\"\)", text):
        if m.group(1) not in codes:
            raise SchemaError("core/member_notice_category.mojo names %s, which it does not declare" % m.group(1))
        words[m.group(2)] = codes[m.group(1)]
    if not words or len(set(words.values())) != len(words):
        raise SchemaError("core/member_notice_category.mojo `member_notice_category_name` names no category, or two "
                          "classes of one code")
    return words


#: lane w1212: the stable identifiers of the refusals, the class words and the marks they are read from
ERROR_IDENTIFIERS = SRC / "core" / "error_identifiers.mojo"


def error_identifier_rows(path=None, src=None):
    """{identifier: {"number", "fields", "see", "meaning", "kinds"}} of core/error_identifiers.mojo, in its rows' order: the
    manifest's "error_identifiers" ("kinds": the class words that alone say it, so an adapter's own refusals carry the
    same identifier). Refused: a name or a number twice, a class word or a mark of an identifier that is no row, and a
    mark whose words the file its row names no longer holds (a helper reworded without its row)."""
    path, src = path or ERROR_IDENTIFIERS, src or SRC
    text = path.read_text()
    rows, numbers = {}, set()
    for m in re.finditer(r'^\s+"([A-Z_]+)\|(\d+)\|([a-z ]*)\|([^|"]+)\|([^|"]+)",$', text, re.M):
        name, number = m.group(1), int(m.group(2))
        if name in rows or number in numbers:
            raise SchemaError("core/error_identifiers.mojo gives %s or the number %d twice" % (name, number))
        numbers.add(number)
        rows[name] = {"number": number, "fields": m.group(3).split(), "see": "" if m.group(4) == "-" else m.group(4),
                      "meaning": m.group(5), "kinds": []}
    if "INTERNAL" not in rows:
        raise SchemaError("core/error_identifiers.mojo `error_rows` has no INTERNAL row")
    block = re.search(r"^comptime ERROR_KINDS = \((.*?)^\)", text, re.M | re.S)
    for kind, name in re.findall(r"(\w+)=([A-Z_]+)", block.group(1) if block else ""):
        if name not in rows:
            raise SchemaError("core/error_identifiers.mojo ERROR_KINDS: %s is no identifier" % name)
        rows[name]["kinds"].append(kind)
    marks = re.findall(r'^\s+"([A-Z_]+)\|(-|[A-Z]\w*)\|(-|cpu|gpu)\|(-|[\w/.]+)\|([^|"]+)",$', text, re.M)
    if not marks or not any(r["kinds"] for r in rows.values()):
        raise SchemaError("core/error_identifiers.mojo: no marks or no class words were read")
    notices = re.findall(r'^\s+"([A-Z_]+)\|([\w/]+\.mojo)\|([^|"]+)",$', text, re.M)
    written = len(re.findall(r'^\s+"[A-Z_]+\|', text, re.M))
    if written != len(rows) + len(marks) + len(notices):
        raise SchemaError("core/error_identifiers.mojo: %d rows are written and %d read: a row is not in its table's form"
                          % (written, len(rows) + len(marks) + len(notices)))
    texts = {"-": None}
    for name, where, words in [(m[0], m[3], m[4]) for m in marks] + notices:
        if name not in rows:
            raise SchemaError("core/error_identifiers.mojo `error_marks`: %s is no identifier" % name)
        if where not in texts:
            texts[where] = (src / where).read_text()
        if texts[where] is not None and words not in texts[where]:
            raise SchemaError("core/error_identifiers.mojo `error_marks`: %s no longer says %r; give the row the words "
                              "it says now" % (where, words))
    return rows


def error_lines():
    """The header's MOJOLEARN_ERROR_<NAME>: each identifier as the text the refusal's RESULT carries in "error"."""
    out = ["/* what a refusal is (mojolearn_core_last_error_result's \"error\"; core/error_identifiers.mojo) */"]
    for name, row in error_identifier_rows().items():
        out.append('#define MOJOLEARN_ERROR_%s "%s" /* %d: %s */' % (name, name, row["number"], row["meaning"]))
    return out + [""]


def c_text(estimators, digest):
    # lane w513: the public estimators only (`public_estimators`): a class the schema marks internal is in the core's
    # table, never in the public header
    estimators = public_estimators(estimators)
    out = ["/* SPDX-License-Identifier: Apache-2.0",
           " * GENERATED by tools/ops/gen_member_schema.py from the JSON files of core/schema/; do not edit.",
           " * One #define set per estimator: its name (for mojolearn_estimator_new_named), member family and kind,",
           " * and its parameter count; then its parameters (in the order the Python door checks them, with their",
           " * defaults), methods (member operations) and fitted attributes (export blocks) as comments. An estimator",
           " * the C path does not serve yet (its family unrouted, or c_pending) says so in its comment: the library",
           " * refuses it by name at mojolearn_estimator_new_named. */",
           "#ifndef MOJOLEARN_ESTIMATORS_H", "#define MOJOLEARN_ESTIMATORS_H", "",
           "#define MOJOLEARN_ESTIMATOR_COUNT %d" % len(estimators),
           "/* the schema hash (mojolearn_core_schema_hash() of a library built from the same schema) */",
           "#define MOJOLEARN_SCHEMA_HASH %dLL" % digest, ""]
    out += notice_lines()
    out += error_lines()
    for e in estimators:
        n = c_name(e["name"])
        out.append('#define MOJOLEARN_EST_%s "%s"' % (n, e["name"]))
        out.append("#define MOJOLEARN_EST_%s_FAMILY MOJOLEARN_FAMILY_%s" % (n, e["_family_name"]))
        out.append("#define MOJOLEARN_EST_%s_KIND %d" % (n, e["kind"]))
        out.append("#define MOJOLEARN_EST_%s_PARAMS %d" % (n, len(e["params"])))
        out.append("#define MOJOLEARN_EST_%s_DEVICES %d" % (n, mask_of(e["_devices"], DEVICE_BITS)))
        out.append("#define MOJOLEARN_EST_%s_MODES %d" % (n, mask_of(e["_modes"], MODE_BITS)))
        out.append("/* %s parameters:" % e["name"])
        if not e["_routed"]:
            out.append(" *   (not served by the C path yet: its member family has no route row)")
        if "c_pending" in e:
            out.append(" *   (not served by the C path yet: %s)" % e["c_pending"].replace("*/", "* /"))
        for p in e["params"]:
            out.append(" *   %-26s %-22s %-9s default %s" % (p["name"], p["type"], p["stage"],
                                                             json.dumps(p.get("default_number", p.get("default")))))
        out.append(" * %s methods:" % e["name"])
        for m in e["methods"]:
            fo = (" fit_output " + m["fit_output"]) if "fit_output" in m else ""
            kw = "".join(", *, %s=%s" % (q["name"], json.dumps(q.get("default"))) for q in m.get("params", []))
            q = (" query %d" % m["query"]) if "query" in m else ""
            pend = " (not served yet)" if "c_pending" in m else ""
            if m["op"] == "NAMES":
                # decision (a): the core's names form, no member op (mojolearn_member_call_named answers a RESULT)
                out.append(" *   %-18s names of %s axis %s (%s) -> RESULT text \"names\"%s" % (
                    m["name"], m["names"].get("attribute", m["names"].get("kind")), m["names"].get("axis", 0),
                    kw.lstrip(", "), pend))
                continue
            # (lane wire-gen: a C55 output shows its kind; an admit method its array block and "admit")
            shown = m["output"] if "output" in m else "(%s)" % ", ".join(
                "%s %s%s" % (o["name"], o.get("dtype", o.get("kind")), o.get("shape") or "") for o in m["outputs"])
            ins = list(m["inputs"]) + ["%s[]" % a["name"] for a in m.get("arrays", [])]
            adm = " admit" if "admit" in m else ""
            out.append(" *   %-18s MOJOLEARN_OP_%s%s%s%s (%s%s) -> %s%s" % (m["name"], m["op"], q, fo, adm,
                                                                         ", ".join(ins), kw, shown, pend))
        out.append(" * %s attributes:" % e["name"])
        for a in e["attributes"]:
            src = (("MOJOLEARN_BLOCK_" + a["block"]) if "block" in a else
                   ("the fit's numeric labels (core/member_labels.mojo)" if a.get("labels") else
                    ("mojolearn_member_shape " + a["shape_query"]) if "shape_query" in a else
                    ("not served yet" if "c_pending" in a else
                     ("mojolearn_estimator_result" if a.get("result") else
                      ("get_params (the adapter)" if a.get("param") else
                       ("the class (the adapter)" if "class_value" in a else "a constant"))))))
            out.append(" *   %-22s %s %s %s" % (a["name"], src, a.get("shape", "scalar"), a.get("dtype", "text")))
        out.append(" */")
        out.append("")
    out.append("#endif /* MOJOLEARN_ESTIMATORS_H */")
    return "\n".join(out) + "\n"


# ---- THE MANIFEST (capi/mojolearn_api.json)


def abi_version():
    m = re.search(r"^comptime CAPI_ABI_VERSION = (\d+)", CAPI_ABI.read_text(), re.M)
    if not m:
        raise SchemaError("capi/capi_abi.mojo has no CAPI_ABI_VERSION")
    return int(m.group(1))


def choices(p):
    if p["type"] == "enum":
        return list(p.get("spellings", {}))
    if p["type"] == "mode":
        return ["fast", "identical"]
    if p["type"] == "device":
        return ["gpu", "cpu"]
    if p["type"] == "max_features":
        return ["sqrt", "log2"]
    if p["type"] == "union":
        found = [s for f in p["forms"] if f["accept"] == "spelling" for s in f["spellings"]]
        return found or None
    return None


def manifest_input(spec):
    found = SCALAR_RE.match(spec)
    if found:
        return {"name": found.group(1), "dtype": "int", "shape": None, "optional": found.group(2) == "int|None",
                "class_codes": False, "labels": False, "scalar": True}
    found = INPUT_RE.match(spec)
    out = {"name": found.group(1),
           "dtype": "I32" if found.group(2) in ("I32codes", "labels") else found.group(2),
           "shape": "[%s]" % found.group(3), "optional": found.group(4) == "?",
           "class_codes": found.group(2) in ("I32codes", "labels"),
           "labels": found.group(2) == "labels"}
    if found.group(2) == "batch":
        # audit-p3-m-xcl X3: an adapter may pass the caller's y as given (F32 / F64 / I32 / I64 / TEXT), classes 0;
        # "dtype" stays F32 (the form every template already passes: targets, classes 0), "raw" says any is taken
        out["dtype"] = "F32"
        out["raw"] = True
    return out


def manifest_param(p, keyword_only):
    entry = {"name": p["name"], "value": p["value"], "default": p.get("default"), "keyword_only": keyword_only,
             "stage": p["stage"], "doc": p.get("doc", "")}
    if p.get("_stream") and "estimator" not in str(p["value"]).split("|"):
        # a seed parameter (`seed_param_docs`): None, an int or a RandomStream, so the adapters' forms are those of a
        # value of several kinds with an estimator among them (the core marks the stream: core/seed_stream.mojo). The
        # schema's own value words, which the core's tables read, are not changed
        entry["value"] = str(p["value"]) + "|estimator"
    # W2-GEN (manifest only): 0-based positions (decision (m): R / Julia convert), a **kwargs keyword (R2-F8b), Python's
    # out= of a function (S-DST-OF: the adapters pass the caller's array as that output's dst)
    for key in ("positions", "kwarg"):
        if p.get(key):
            entry[key] = True
    if p.get("aliases"):
        entry["aliases"] = list(p["aliases"])  # lane w1057: the other names the core takes it under
    if "dst_of" in p:
        entry["dst_of"] = p["dst_of"]
    if p["type"] == "numbers" or (p["type"] in ("number_list", "int_list") and "length" in p):
        entry["length"] = p.get("length", -1)
    if p.get("required"):
        entry["required"] = True
    if p.get("python_pending"):
        entry["python_pending"] = True
    if p.get("python_hidden"):
        entry["python_hidden"] = True  # genfix round 3: the adapter sends the default; Python shows no such argument
    for key in ("callable_by_name", "type_as_name", "tree_value", "named_value", "bools_mask"):
        if p.get(key) is True:
            entry[key] = True  # lane parity-wiring: a function / a class given, sent as the text of its name
    if isinstance(p.get("item_text"), str):
        entry["item_text"] = p["item_text"]  # lane wiring-core (G10 W6): a tuple item that is no number, refused
    if p.get("python_var_kwargs") is True:
        entry["python_var_kwargs"] = True  # lane wiring-core (G18 W6): Python's **name for this dict param
    if "c_added" in p:
        entry["c_added"] = p["c_added"]  # genfix round 4: C-only keyword, derived by the adapter from that argument
    if p.get("c_only"):
        entry["c_only"] = True  # genfix round 8 (W-LO2): C-only keyword with no Python argument; offered with its default
    if "form_of" in p:
        entry["form_of"] = p["form_of"]  # genfix: the Python argument (an array of the method) this keyword is a form of
    if "default_number" in p:
        entry["default_number"] = p["default_number"]
    if "command_default" in p:
        # lane core12 (last-py N4): the default a COMMAND gives this required param (the cross-vendor coordinator
        # command's port 7777), from the schema, so no command template writes the number; the class still requires it
        entry["command_default"] = p["command_default"]
    if "default_python" in p:
        # parity-nn W-NN6 (lane parity): the default as Python writes it where it is another spelling of the C
        # default (Adafactor eps (None, 1e-3), Tokenizer bos_ids ()): a Python literal the Python template shows
        entry["default_python"] = p["default_python"]
    c = choices(p)
    if c is not None:
        entry["choices"] = c
    entry.update(manifest_reading(p))
    # lane wire-gen (docs/plans/WIRE_WAVE1_CONTRACT.md G2): C52 a tensor id (an adapter maps its language's tensor
    # object to the id; a list to a TENSORS value), nn3's named arrays (the constructor's dict travels as the
    # "delivered_by" method's named array block), C58 a path, a method keyword Python takes keyword-only, a BYTES value,
    # a text an adapter json-encodes
    if p["type"] == "tensor":
        entry["reading"] = "tensor"
        entry["list"] = bool(p.get("list"))
        entry["none"] = p.get("none") is True
    elif p.get("tensor_or_number"):
        # lane w647: a tensor id or a number, told apart by the value's kind in the core (PARAM_KEYS)
        if p["type"] != "ignored":
            problem("param %s" % p["name"],
                    "tensor_or_number is a key of an 'ignored' param (the core reads the kind at admission)")
        entry["reading"] = "tensor_or_number"
    elif p["type"] in ("named_arrays", "held_arrays"):
        entry["reading"] = p["type"]
        entry["delivered_by"] = p["delivered_by"]
    elif "delivered_by" in p:
        # lane integ2 (lm2b GEN 3): the dict form of this value goes to that method's named array block after NEW
        entry["delivered_by"] = p["delivered_by"]
    if p.get("python_dict_flatten"):
        entry["python_dict_flatten"] = True  # lane integ2 (nn2b2 W2; manifest only)
    if "python_dict_lift" in p:
        entry["python_dict_lift"] = p["python_dict_lift"]
    if "path" in p:
        entry["path"] = p["path"]
    if p.get("keyword_only"):
        entry["keyword_only"] = True
    if p.get("bytes"):
        entry["bytes"] = True
    if p.get("json_text"):
        entry["json_text"] = True
    if p.get("tree_structure"):
        entry["tree_structure"] = True  # lane adapters-thin (row 6): the adapter sends ONE TREE (plan.tree_filled)
    # lane wire-gen2 (lack-a2 W10): the adapters route this keyword's value into the array block (a tuple's items, or
    # a list of tuples' items, under the repeated key), never as a keyword value
    if p.get("array_block"):
        entry["array_block"] = True
        if "tuple_items" in p:
            entry["tuple_items"] = p["tuple_items"]
        if isinstance(p.get("list_one_text"), str):
            # parity-classic W4 (lane parity): a LIST of tuples holds exactly one (GradientBoosting's
            # eval_set=[(X, y)]); another length is refused in these words before any call (the list is the
            # language's container, which the core never sees)
            entry["list_one_text"] = p["list_one_text"]
    elif isinstance(p.get("tuple_items"), list):
        # (2026-12-17) a list of tuples (Session.load_weights' names), sent as ONE TREE: the item types reach the
        # adapters (plan.py `tuple_texts`), which type the argument by them
        entry["tuple_items"] = list(p["tuple_items"])
    if "items" in p:
        entry["items"] = p["items"]  # (2026-12-17) a list's items (LIST_ITEMS): the typed languages' argument type
    if p.get("keep") is False:
        entry["lent"] = True  # lane wire-gen2 (A10.4): the adapters pass the array MOJOLEARN_VALUE_LENT
    # lane wire5-gen (leftovers3 W-LO13 / W-LO14 / W-LO15; core-state W-CS2): the delivered value forms, a dict param
    # whose array entries travel in the named block, the input a C-only method keyword is filled from (y_ndim: y's
    # rank), the settings DICT the core applies before the call (adapters lay the value out only)
    if "delivered_forms" in p:
        entry["delivered_forms"] = list(p["delivered_forms"])
    if p.get("dict_arrays"):
        entry["dict_arrays"] = True
    if "adapter_filled" in p:
        entry["adapter_filled"] = p["adapter_filled"]
    if p.get("adapter_language"):
        entry["adapter_language"] = True
    if p.get("settings"):
        entry["settings"] = True
    return entry


def manifest_reading(p):
    """The manifest fields of a pass-3 reading (C_LIBRARY_PASS3_SPEC.md 3.3: "the manifest gains the value kinds and
    per-param roles / needs"): "reading" (estimator, estimator_list, param_grid, scorer, cv, program) and the keys an
    adapter generates from (roles, needs, fitted, default_estimator, named, allow, distributions, multi); no text."""
    t = p["type"]
    if t not in READING_KEYS or (t == "hook" and "roles" not in p) or (t == "union" and "needs" not in p):
        # (a hook is a reading here only when it takes a specification's handle: "roles", audit-p3-n-mixbayes R2-B; a
        # union only when its estimator form says what the estimator must do: "needs")
        return {}
    out = {"reading": t}
    for key in ("roles", "needs", "named", "allow", "distributions", "multi"):
        if key in p:
            out[key] = p[key]
    if t == "estimator":
        out["fitted"] = p.get("fitted", "clone")
        if "prefit_when" in p:
            out["prefit_when"] = True  # the cond itself is the core's (the reader evaluates it)
        # lane wire-gen (C53): the family / classes a borrowed or kept state must have
        for key in ("family", "kinds"):
            if key in p:
                out[key] = p[key]
    if "default_estimator" in p:
        out["default_estimator"] = {"name": p["default_estimator"]["name"],
                                    "params": dict(p["default_estimator"].get("params") or {})}
    return out


def positional_order(m, inputs):
    """The method's POSITIONAL arguments in Python's order (lane P3-W1B; the C++ audit found KMeans.fit(X,
    sample_weight) generated with sample_weight second, where Python's is fit(X, y=None, sample_weight=None),
    bindings/mojolearn/cluster.py:256). Rule zero, scikit-learn's method convention over the schema's inputs: X first;
    then y: a fit (fit, fit_predict, fit_transform), partial_fit or score always has y second, and when the schema
    lists no y it is Python's ignored y=None (named here; an adapter passes nothing for it); then partial_fit's
    `classes`; then every other input in the schema's order. A method without X keeps the schema's order. Generated
    wrappers take their positional arguments in this order. A QUERY of the SCORE operation is not `score` and takes
    no ignored y (lane AUDIT-W1B: GaussianMixture.bic(X) and aic(X), bindings/mojolearn/mixture.py:317,332, were given
    (X, y)); checked against every served method's Python signature in bindings/mojolearn/*.py (lane AUDIT-W1B)."""
    names = [i["name"] for i in inputs]
    if "X" not in names:
        return names
    head = ["X"]
    # (lack-b W8, lane wire-gen: "python_no_y" inserts no ignored y: HMM.fit(X, lengths), Pelt.fit(signal), ALS.fit;
    # a real y input stays)
    if (m["op"] in ("FIT", "PARTIAL_FIT") or (m["op"] == "SCORE" and m.get("query") is None)
            or "y" in names) and not (m.get("python_no_y") and "y" not in names):
        head.append("y")
    if "classes" in names:
        head.append("classes")
    return head + [n for n in names if n not in head]


def member_signature_text(m):
    """THE ARGUMENTS METHOD `m` TAKES BY POSITION, in its reference's order (lane w897; SchemaMethod.signature, read by
    autograd/function_bind.mojo `fn_member_signature`, whose module note is the grammar): the manifest's "positional", the
    order every adapter's own method has, "," between them:
      @X                 an array: an input of the method, or an array of its block
      n                  an array or a value, as it is given
      -y                 one the reference takes and does not use
      X=raw_documents=X  the core's name, then the names a caller may give it by ("input_names", "python_input_alias")
    A variadic array list (*arrays) ends it: it is given by name.
    Lane w907: a method whose boolean flags select another method (predict's return_std, "python_flags") has a second part
    after "|", the flags in the order the reference takes them, each flag=method=output=output.. (the outputs in the
    reference's order), and, after one more "|", the refusal of two flags set. autograd/session_member.mojo
    `_member_signature_read` reads the parts after the first."""
    row = manifest_method(m)
    arrays = {a["name"]: a for a in m.get("arrays") or [] if isinstance(a, dict)}
    inputs = {i["name"]: i for i in row["inputs"]}
    params = {q["name"] for q in m.get("params") or []}
    alias = m.get("python_input_alias") or {}
    flags = m.get("python_flags") or {}
    flagged = {f["name"] for f in flags.get("flags") or []}
    out = []
    for name in row["positional"]:
        if arrays.get(name, {}).get("variadic") or name in flagged:
            break
        core = alias.get(name, name)
        if core not in inputs and core not in arrays and core not in params:
            out.append("-" + name)
            continue
        given = (m.get("input_names") or {}).get(core)
        names = [given, core] if isinstance(given, str) and given != core else []
        if name != core:
            names = [name]
        array = core in arrays or (core in inputs and not inputs[core].get("scalar"))
        out.append(("@" if array else "") + "=".join([core] + names))
    text = ",".join(out)
    if flagged:
        text += "|" + ",".join("=".join([f["name"], f["method"]] + list(f.get("returns") or []))
                               for f in flags["flags"])
        if flags.get("exclusive"):
            text += "|" + flags["exclusive"]
    return text


def class_signature_text(e):
    """THE SETTINGS CLASS `e` TAKES BY POSITION, in its reference's order (lane w897; SchemaEstimator.signature): the names
    of "signature" up to its "*", "," between them. Lane w907: a class one of whose settings has no default, a named
    constructor and one that takes *args have three more parts, "|" between them: how many of the settings have no default
    (what Python counts in "takes from 1 to 2 positional arguments"), the setting every positional argument is an item of
    (make_pipeline(*steps); empty: none), and the class a named constructor makes (empty: its own)."""
    settings = e["signature"][:e["signature"].index("*")] if "*" in e["signature"] else e["signature"]
    required = {q["name"] for q in e["params"] if q.get("required")}
    count = sum(1 for name in settings if name in required)
    star = e.get("varargs") if isinstance(e.get("varargs"), str) else ""
    makes = e.get("constructs") if isinstance(e.get("constructs"), str) else ""
    text = ",".join(settings)
    if count or star or makes:
        text += "|%d|%s|%s" % (count, star, makes)
    return text


def manifest_method(m):
    inputs = [manifest_input(spec) for spec in m["inputs"]]
    if "admit" in m:
        return manifest_admit_method(m, inputs)
    if m["op"] == "NAMES":
        # decision (a): a RESULT of one TEXT field "names" (the feature names, one per column)
        output = {"form": "result", "dtype": "text", "shape": None}
    elif "outputs" in m and "output" not in m:
        # pass 3 (2.6): the first output is the method's `output` (an adapter reading only "output" keeps working);
        # "outputs" lists every one
        first = m["outputs"][0]
        kind = first.get("kind", "array")
        output = {"form": {"scalar": "scalar", "data": "result", "state": "result"}.get(kind, "rows"),
                  "dtype": first.get("dtype", "I64"),
                  "shape": first.get("shape")}
        if (m["op"] == "SCORE" and len(m["outputs"]) == 1 and kind == "data" and first.get("rank") == 0
                and first.get("dtype") in ("I64", "I32")):
            # lane core-audit3 (core12 last-g3 6): a SCORE whose one answer is a rank-0 integer field (a grid's
            # __len__) is ONE number in every language: the scalar form every template reads as a count, with the
            # exact int64 RESULT field named for a language that reads it by name (call_named)
            output = {"form": "scalar", "dtype": first["dtype"], "shape": None, "field": first["name"]}
    elif m["output"] == "self":
        output = {"form": "self", "dtype": None, "shape": None}
    else:
        found = OUTPUT_RE.match(m["output"])
        output = {"form": "rows" if found.group(2) else "scalar", "dtype": found.group(1),
                  "shape": ("[%s]" % found.group(2)) if found.group(2) else None}
    output["role"] = m.get("role", "values")
    if m.get("positions"):
        output["positions"] = True  # decision (m): 0-based positions (R / Julia convert)
    if m.get("output_dtype_from_block"):
        output["dtype_from_block"] = True  # lane core-asks (AC-1, adapters4 G4-4): the output is in the model's dtype
    # audit-p3-n-mixbayes R2-F / audit-a3-python SN3 (W2-GEN): the keywords Python takes by position follow the inputs
    # in "positional" and are not keyword-only
    by_position = list(m.get("python_positional") or [])
    if m["op"] == "NAMES" and not by_position:
        # lane parity: scikit-learn's get_feature_names_out(input_features=None) takes its one keyword by position too
        # (KernelPCA, PolynomialCountSketch, AdditiveChi2Sampler, SkewedChi2Sampler, KNNImputer defined it so in
        # bindings/mojolearn: the generated def made it keyword-only); every NAMES method's one keyword is
        # input_features (checked above), so every class takes it as scikit-learn does
        by_position = ["input_features"]
    # lack-a W1 (lane wire-gen): python_positional may name inputs and python_unused names; the positional order is
    # the inputs' order less those, then python_positional's (Python's own order: ARIMA.predict(start, end, exog),
    # IPWEstimator.fit(X, treatment, y): causal D3)
    # A python_positional that names an INPUT is the WHOLE positional order (an input it leaves out is keyword-only in
    # Python: DRLearner.fit(Y, T, *, X=None, ...)); one naming keywords only follows the inputs (the old rule)
    # (lane parity, 2026-12-07: only an INPUT named makes it the whole order. A python_unused name is no input: the
    # forecasters' fit(y, X=None) lists python_positional ["X"] (X unused), and counting X as an input dropped y from
    # the positional order, so the generated fit took no y at all (AutoTheta ... CrostonSBA, ten rows "method
    # arguments: fit(y); forecast(y)"); now the inputs come first, then python_positional: fit(y, X=None),
    # forecast(y, h, X=None, X_future=None, level=None, fitted=False), Python's own order)
    # (parity-classic W2: an input's Python alias counts as an input name: PLS transform's whole order X, y, Y, copy)
    names_input = any(n in [i["name"] for i in inputs] or n in (m.get("python_input_alias") or {})
                      for n in by_position)
    head = [] if names_input else [n for n in positional_order(m, inputs) if n not in by_position]
    positional = head + by_position
    # lane parity-nn2 (W-NN23): a ragged method's lengths input (manifest "ragged" {"X": "y"}) is laid out from X's
    # items by every adapter, never a Python argument: a python_positional naming X leaves it out, so it goes back
    # right after its X (Python's template drops ragged.values() from its order and sends y from `_ragged`)
    for x_in, y_in in (m.get("ragged") or {}).items():
        if x_in in positional and y_in not in positional:
            positional.insert(positional.index(x_in) + 1, y_in)
    out = {"name": m["name"], "op": m["op"], "fit_output": m.get("fit_output"), "inputs": inputs, "output": output,
           "positional": positional}
    for key in ("python_name", "nested_result", "python_function", "python_function_module", "python_function_self",
                "python_function_tensor",
                "c_only"):  # (c_only: lane wire5-gen, W-LO13; the python_function_* pair: audit extras-into-core)
        if key in m:
            out[key] = m[key]
    if "python_unused" in m:
        out["unused"] = list(m["python_unused"])  # Python's template: name=None, passed nowhere; others skip it
    # lane wire-gen (WIRE_WAVE1_CONTRACT.md G2): manifest-only Python forms and lm1 G4's input forms, as given
    for key in ("python_required", "none_positional", "python_flags", "x_dtype", "ragged", "python_dict_keyword",
                "python_tuple_keyword", "python_result", "python_returns", "python_ragged", "python_ragged_output",
                "python_property_setter", "python_attribute_setters", "varargs", "doc", "python_property_item",
                "python_tuple_property", "python_property",
                # lane api-fix (via core10): Python's positional layer arguments, passed through (manifest only)
                "python_layer_args",
                # lane parity-wiring round 2: Python's answer form of the call
                "python_answer",
                # lane w630 (task L7): the params keying the arrays the method keeps past the call (SingleCellData.set)
                # and (lane w630a) the bool param that, True, makes the core copy them (nothing kept)
                "keeps_arrays", "keeps_unless",
                # lane wiring-core: a fit's forwarded keywords (**fit_params). (lane runtime-decisions: "python_rank3"
                # left the manifest: the core presents a staged answer at rank 3, schema "staged_by")
                "fit_keywords_of", "x_vector_row", "x_vector_column", "x_any_rank",
                "y_structured", "split_by_attribute", "x_lead_rows",
                # (2026-12-15) a single-output fit's answer squeezed to (n,), a fit of several outputs' (n, outputs):
                # the verify's reading of the answer's rank (tools/ops/gen_verify_table.py `_calls_expects`)
                "squeeze_single_output",
                # (2026-12-15) a member's own answer passed on, in its dtype (the method key above)
                "member_dtype",
                # (2026-12-15) the field form: the answer is X's leading axes plus one field's extents, not the
                # declared rows x cols (tools/ops/conformance_cases.py `method_call_expects`)
                "x_field_axes",
                # audit doors-meta H: an answer every adapter iterates a window at a time
                "iterated",
                # lane thin2-core: the window's answer is the list of (first, second) pairs (THE PAIRS FORM)
                "pairs",
                # lane w14-core item 6 (csmoke_b.p3nn2b_generator: Generator.dropout read its outputs by name, "no field
                # 'values'"): the core answers (first, {name: value}) nested (member_result_pair_dict); the adapters
                # read the nesting (python_template.py `slot_lines` flat=True), which needs the word in the manifest
                "answer_pair",
                "csr_answer"):
        if key in m:
            out[key] = copy.deepcopy(m[key])
    for key in ("python_no_y", "dict_keywords"):
        if m.get(key):
            out[key] = True
    if "arrays" in m:
        out["arrays"] = [manifest_array(a) for a in m["arrays"]]
        if m.get("named"):
            out["arrays_named"] = True
    if "input_names" in m:
        out["input_names"] = dict(m["input_names"])  # an input's Python keyword name(s) (audit-p3-n-surv G-2)
    if "python_input_alias" in m:
        out["python_input_alias"] = dict(m["python_input_alias"])  # parity-classic W2: Python's second name of an input
    if "python_idiom" in m:
        out["python_idiom"] = m["python_idiom"]  # parity-nn W-NN7: an idiom of the old image, no operation
    if "python_block_keywords" in m:
        out["python_block_keywords"] = copy.deepcopy(m["python_block_keywords"])  # parity-nn W-NN13
    if "python_state_dict" in m:
        out["python_state_dict"] = copy.deepcopy(m["python_state_dict"])  # parity-nn W-NN16
    if by_position:
        out["python_positional"] = by_position
    if "result_object" in m:
        # W2-GEN: the Python result object the method returns (STL fit's DecomposeResult): its attributes' reads
        out["result_object"] = {"class": m["result_object"]["class"],
                                "attributes": list(m["result_object"]["attributes"])}
    # lane core-forms (T1): every method states its row independence (false unless the schema says true), so a
    # serving front-end joins a batch's requests into one call only where the answer cannot change
    out["rows_independent"] = m.get("rows_independent") is True
    if m.get("grid_candidates"):
        # lane core-forms (B3): the call's RESULT is the candidate(s) as VALUES (one: FIELDS by parameter name; list: a
        # LIST of them), not the dict / choices / order outputs the method lists
        out["grid_candidates"] = m["grid_candidates"]
    if "query" in m:
        out["query"] = m["query"]
    if "answer_kind" in m:
        out["answer_kind"] = m["answer_kind"]  # (2026-12-15) the property every answer has (ANSWER_KINDS)
    if m.get("score", "member") != "member":
        out["score"] = m["score"]
    if "c_pending" in m:
        out["c_pending"] = m["c_pending"]
    if "output_key" in m:
        out["output_key"] = m["output_key"]
    if m.get("params"):
        # a method's KEYWORD parameters: keyword-only, in their order (C24: any method; fit_predict and
        # fit_transform take the fit method's too, they pass theirs to fit); W2-GEN: but python_positional's
        out["params"] = [manifest_param(q, q["name"] not in by_position) for q in m["params"]]
    if "outputs" in m:
        out["outputs"] = [manifest_output(o) for o in m["outputs"]]
    if m["op"] == "NAMES":
        out["outputs"] = [{"name": "names", "kind": "data", "dtype": "text", "shape": None, "role": "values"}]
    if m.get("second_in_weights"):
        out["second_in_weights"] = True  # the second output exists only when y is given (audit-p3-m-xdec S2)
    if "available_when" in m:
        out["conditional"] = True  # pass 3 (2.2): served while a cond on the finals holds (the core evaluates it)
    if protocol_of(m) is not None:
        # audit-p3-n-split R2-4: a Python protocol method (ParameterGrid's __len__ / __iter__ / __getitem__): each
        # template maps it to its language's idiom (Python the dunder, C++ size / items / at, Go Len / Items / At,
        # Rust len / items / get, Julia Base.length / iterate / getindex, R length / as.list / [[, Mojo __len__ ...)
        out["protocol"] = protocol_of(m)
    return out


def manifest_output(o):
    """A method output's manifest entry (pass 3, 2.6; lane wire-gen C55: the kinds tensor / tensors / state / int /
    self / none beside array / scalar / data; a state's "family" / "kind_name" / "holds"; a U8 / TEXT field's "text";
    a data field's "rank" ([lo, hi] / "any" / int / "call"), "rank_of", "per_output"; "when")."""
    kind = o.get("kind", "array")
    item = {"name": o["name"], "kind": kind,
            "dtype": o.get("dtype", {"tensor": "I64", "int": "I64", "tensors": "I64", "state": "I64",
                                     "scalar": "F64"}.get(kind)),
            "shape": o.get("shape"), "role": o.get("role", "values")}
    if kind not in ("tensor", "tensors", "state") and int_range(o["name"], item["dtype"]):
        # the output's intended integer range (core/schema/int_ranges/int_ranges.json; a handle is no integer value)
        item["int_range"] = int_range(o["name"], item["dtype"])
    if o.get("positions"):
        item["positions"] = True  # decision (m): 0-based positions (R / Julia convert)
    if o.get("rank") == "call" or o.get("shape") == "member":
        item["rank"] = "call"  # the RESULT field's rank is the call's (mojolearn_result_shape)
    elif "rank" in o:
        item["rank"] = copy.deepcopy(o["rank"])
    for key in ("text", "rank_of", "family", "kind_name", "holds", "when",
                # lane integ2: lm3c (2) the classes a state output may be; p1c2 W-4 a data output in the caller's dst
                # block; nn2b2 W2 a data output absent is the language's None
                "kinds", "dst", "absent_is_none",
                # lane parity-wiring round 2: the container the output is presented in (plan.container_of)
                "container", "item_types", "container_rows"):
        if key in o:
            item[key] = copy.deepcopy(o[key])
    if o.get("per_output"):
        item["per_output"] = True
    if o.get("absent_when_empty"):
        item["absent_when_empty"] = True  # nn3b (2): the field may be missing from the RESULT (Python leaves it out)
    if o.get("named"):
        item["named"] = True  # nn-cnn W3: the member names the fields (read every field the RESULT gives)
    if o.get("doc"):
        # (2026-12-16) the output's user text: every language prints it in the method's help, beside the method's
        # own "doc" and its parameters' (manifest only; the core holds none of it)
        item["doc"] = o["doc"]
    mark = _conformance_cases().nonfinite_mark(o.get("doc"))
    if mark is not None:
        # the output's own doc states it may hold NaN or an infinity (an IVF search's distances "padded with inf"):
        # no generated expectation judges it finite (tools/ops/conformance_cases.py `_output_expect`), as a function
        # output's (gen_function_schema.py `manifest_output`, its "constant_feature" condition included; a method's
        # call is judged as not showing its X: never finite then); manifest only
        item["nonfinite"] = mark
    if o.get("none_negative") or (isinstance(o.get("given"), dict) and "param" in o["given"]):
        # the output may be answered as None: a "none_negative" one (the member's -1 is None, a schedule's
        # total_steps) or a construction value answered as given (a schedule's device, "None when not given"): no
        # generated expectation states its dtype (tools/ops/conformance_cases.py `_output_expect`); manifest only
        item["may_be_none"] = True
    return item


def _conformance_cases():
    """tools/ops/conformance_cases.py, loaded beside this file (once; gen_function_schema.py `conformance_cases`)."""
    found = sys.modules.get("conformance_cases")
    if found is None:
        spec = importlib.util.spec_from_file_location("conformance_cases",
                                                      Path(__file__).resolve().parent / "conformance_cases.py")
        found = importlib.util.module_from_spec(spec)
        sys.modules["conformance_cases"] = found
        spec.loader.exec_module(found)
    return found


def manifest_array(a):
    """A C54 array's manifest entry: name, role, dtypes, rank [lo, hi], optional, variadic, same_count_as, shape."""
    rank = a.get("rank", [0, 8])
    out = {"name": a["name"], "role": a.get("role", "input"), "dtypes": list(a.get("dtypes", ["F32"])),
           "rank": [rank, rank] if _is_int(rank) else list(rank),
           "optional": bool(a.get("optional")), "variadic": bool(a.get("variadic"))}
    # (genfix: form_of, the keyword this array is a form of; lane wire5-gen, leftovers3 W-LO14: dict_of, the
    # dict_arrays param whose array entries this variadic array carries)
    # ((2026-12-16) "doc": the array's user text, printed with the method's parameters in every language)
    for key in ("same_count_as", "shape", "form_of", "dict_of", "doc"):
        if key in a:
            out[key] = a[key]
    if "extents" in a:
        out["extents"] = list(a["extents"])  # lane wire-gen2 (A10.1)
    if "held_by" in a:
        out["held_by"] = a["held_by"]  # genfix4 (mixed-precision2 WIRING 2): that param's object's held arrays
    for key in ("held", "python_nested", "holds"):
        if a.get(key):
            # lane integ2 (nn2b2 W1 / W2): the arrays the adapter keeps from the construction (its held_arrays param)
            # passed here first; a nested Python list (microbatch-major) flattened by the adapter; lane w667: "holds",
            # the arrays the adapter adds to its held ones after the call (add_param_group)
            out[key] = True
    if a.get("positions"):
        out["positions"] = True  # (2026-12-16) positions the caller gives (SCVI's gene_list): R's page says from 1
    if a.get("positions_mask"):
        out["positions_mask"] = True  # (w408a) or a 0 / 1 mask
    if a.get("device_read"):
        out["device_read"] = list(a["device_read"])  # (audit w1090b) read where it lies on a device, in these dtypes
    return out


def manifest_admit_method(m, inputs):
    """C59 (lane wire-gen, WIRE_WAVE1_CONTRACT.md G2 / A3.4): an admit method's manifest entry: "call": "admit", its
    keyword params in Python's order (positional first, keyword_only after), its array block, its C55 outputs."""
    out = {"name": m["name"], "op": m["op"], "fit_output": None, "inputs": inputs, "call": "admit",
           "output": {"form": "result", "dtype": None, "shape": None, "role": "values"},
           # (Python's positional order: the named arrays (tensor(x)), the params that are not keyword-only, then the
           # variadic array list (run(program, *arrays)))
           "positional": [a["name"] for a in m.get("arrays", []) if not a.get("variadic")]
           + [q["name"] for q in m.get("params", []) if not q.get("keyword_only")]
           + [a["name"] for a in m.get("arrays", []) if a.get("variadic")],
           "query": m.get("query"),
           "params": [manifest_param(q, bool(q.get("keyword_only"))) for q in m.get("params", [])],
           "outputs": [manifest_output(o) for o in m.get("outputs", [])]}
    for key in ("python_name", "c_pending", "doc", "python_property_item",
                # lane wire-gen2 (nn-graph W5, lack-b2 W6): an admit method's Python forms, as manifest_method's
                "python_property_setter", "python_attribute_setters", "python_result", "python_returns",
                "python_required", "none_positional",
                # lane integ2 (nn2b2 W2): the adapter's own call, the attributes it builds, a property `del`
                "python_hidden", "python_attributes_from", "python_property_deleter",
                "calls_functions",  # lane w885
                # lane w667: the group param whose Python dict carries the "holds" arrays (add_param_group)
                "python_group_arrays",
                # audit w683a: the attributes Python builds from this method's typed io rows and names
                "python_layout_attributes",
                # genfix (2026-12-07): an admit method's keyword Python takes as *args (Session.custom / einsum)
                "varargs", "python_positional", "python_dict_keyword", "dict_keywords", "python_dict_settings",
                # lane parity (parity-nn W-NN7; parity-classic W2): an idiom of the old image, an input's alias
                "python_idiom", "python_input_alias", "python_block_keywords", "python_state_dict",
                "python_tuple_property",
                # lane wiring-core: an admit method's Python answer form (dict_of / list / namespace / scalar)
                "python_answer",
                # lane wire5-gen (leftovers3 W-LO13): a method the C form adds (a private method in Python)
                "c_only",
                # lane w10-python: an admit method's module-level Python form, as manifest_method carries it
                # (Sequential.predict_labels as adapters.medimage.predict_labels(model, X, dtype=): the admit entry
                # dropped the three keys, so the Python template never generated the function)
                "python_function", "python_function_module", "python_function_self", "python_function_tensor"):
        if key in m:
            out[key] = copy.deepcopy(m[key])
    if "arrays" in m:
        out["arrays"] = [manifest_array(a) for a in m["arrays"]]
        if m.get("named"):
            out["arrays_named"] = True
    if protocol_of(m) is not None:
        out["protocol"] = protocol_of(m)
    return out


#: the Python protocol method names a schema may serve, and the manifest's "protocol" word for each
PROTOCOLS = {"__len__": "len", "__iter__": "iter", "__getitem__": "getitem",
             # audit-p3-n-sigspec T2 (W2-GEN): the SHT plans' __call__ (Python __call__, R $call(), Julia functor, C++
             # operator(), Rust / Go call / Call)
             "__call__": "call",
             # genfix (2026-12-07): `key in obj` (HFConfig / SafetensorsFile / Checkpoint "contains")
             "__contains__": "contains",
             # audit doors-data D: `obj[key] = value` (WaveletPacket's node edit; its two positional keywords): every
             # template maps it (adapter_templates/*: Python __setitem__, Julia Base.setindex!, the others a named
             # set_item / SetItem / setItem / setitem method)
             "__setitem__": "setitem"}


def protocol_of(m):
    """The manifest's protocol word of method m: by its schema name (ParameterGrid's "__len__"), or, genfix
    (2026-12-07), by its "python_name" when the C name is a plain word (HFConfig's "getitem" is Python's __getitem__,
    "contains" its __contains__): an adapter maps its language's idiom onto it either way."""
    return PROTOCOLS.get(m.get("name")) or PROTOCOLS.get(m.get("python_name"))


ARCHIVE_ENTRY = SRC / "core" / "archive_member_entry.mojo"
ARCHIVE_MODULE = SRC / "core" / "archive_member_module.mojo"  # the module classes' file
_TAG_RE = re.compile(r'"(mojolearn[-.][A-Za-z0-9_.-]+)"')


def model_formats():
    """{class name: (model_file, model_format)} of core/archive_member_entry.mojo (W2-GEN; audit-a3-rust SN6,
    audit-a3-python SN5): a class whose `_save_members` branch returns a save body is served (mojolearn_model_save);
    its tag is `archive_class_format`'s (W2-CORE's, the tag the writer names) when that function exists, else the
    first tag of the `_load_of` block naming the class. Read once per run (no import, no compile); {} when the file
    is absent."""
    if not ARCHIVE_ENTRY.exists():
        return {}
    text = ARCHIVE_ENTRY.read_text()
    # lane split-seams-b moved the save and load branches, unchanged, into one module per family unit
    # (<family>/archive_unit_<unit>.mojo: archive_save_unit_<unit> / archive_load_unit_<unit>); the entry keeps the
    # dispatch. The served classes and their tags are read from those bodies, in file order.
    unit_texts = [q.read_text() for q in sorted(SRC.glob("*/archive_unit_*.mojo"))]

    def body(fn):
        found = re.search(r"^def %s\(.*?(?=^def |\Z)" % fn, text, re.M | re.S)
        own = found.group(0) if found else ""
        unit_fn = {"_save_members": "archive_save_unit_", "_load_of": "archive_load_unit_"}.get(fn)
        if unit_fn:
            for unit_text in unit_texts:
                for part in re.finditer(r"^def %s\w+\(.*?(?=^def |\Z)" % unit_fn, unit_text, re.M | re.S):
                    own += "\n" + part.group(0)
        return own
    served = set()
    names = []
    for line in body("_save_members").splitlines():
        if re.match(r"^\s+if ", line):
            names = re.findall(r'name == "(\w+)"', line)
        elif re.match(r"^\s+or ", line) or re.match(r"^\s+name == ", line):
            names += re.findall(r'name == "(\w+)"', line)
        elif re.match(r"^\s+return archive_save_", line):
            served.update(names)
            names = []
        elif re.match(r"^\s+raise ", line):
            names = []
    tags = {}
    block_tag = None
    for line in body("_load_of").splitlines():
        if re.match(r"^    if tag", line):
            found = _TAG_RE.search(line)
            block_tag = found.group(1) if found else None
        if block_tag:
            for name in re.findall(r'saved [!=]= "(\w+)"', line) + re.findall(r'String\("(\w+)"\)', line):
                tags.setdefault(name, block_tag)
    names = []
    for line in body("archive_class_format").splitlines():
        if re.match(r"^\s+(el)?if ", line):
            names = re.findall(r'name == "(\w+)"', line)
        elif re.match(r"^\s+or ", line):
            names += re.findall(r'name == "(\w+)"', line)
        elif re.match(r"^\s+return ", line):
            found = _TAG_RE.search(line)
            for name in names:
                tags[name] = found.group(1) if found else None
            names = []
    out = {}
    for name in served | set(tags):
        out[name] = (name in served, tags.get(name) if name in served else None)
    return out


#: the format of every fitted estimator with none of its own (core/member_meta_archive.mojo META_ARCHIVE_FORMAT)
META_FORMAT = "mojolearn-meta-1"
MODULE_FORMAT = "mojolearn-module-1"
#: the families whose classes are saved by the walk whatever their methods' ops (core/member_meta_archive.mojo
#: `meta_walk_class`: the meta-estimators, and `_fit_in_member`'s)
WALK_FAMILIES = ("ENSEMBLE", "CONFORMAL", "EXPLAIN", "TEXT_FEATURES")


def module_file_names():
    """The class names of core/archive_member_module.mojo `archive_module_class` (its own chain and the
    `_linext_class` it calls); the classes delivered by load_state_dict have no fit and are not read. Empty when the
    file is absent. Read once per run."""
    if not ARCHIVE_MODULE.exists():
        return set()
    text = ARCHIVE_MODULE.read_text()
    names = set()
    for fn in ("archive_module_class", "_linext_class"):
        found = re.search(r"^def %s\(.*?(?=^def |\Z)" % fn, text, re.M | re.S)
        names |= set(re.findall(r'name == "(\w+)"', found.group(0) if found else ""))
    return names


def walk_file_class(e):
    """core/member_meta_archive.mojo `meta_walk_class` for schema estimator `e` with no format of its own (a rule, no
    list of names: lane w723): a class of WALK_FAMILIES, or one with a FIT that is no specification. A named constructor
    makes another class and has no file entry."""
    if e.get("constructs"):
        return False
    return e["_family_name"] in WALK_FAMILIES or (
        e["role"] != "spec" and any(m.get("op") == "FIT" for m in e["methods"]))


def model_file_of(e, formats, modules):
    """(model_file, model_format) of schema estimator `e`: its own format (`formats`: `model_formats`), the module file
    of a fitted class (`modules`: `module_file_names`; a layer, which has no fit, keeps its state_dict), the format its
    schema names ("model_file": Sequential's MLCKPT01, lane wire-gen2), else the walk (`walk_file_class`)."""
    if formats.get(e["name"], (False, None))[0]:
        return formats[e["name"]]
    if isinstance(e.get("model_file"), str):
        return True, e["model_file"]
    if e["name"] in formats:
        return False, None  # its own format through its own save (SCVI.save, LanguageModelTrainer.save)
    if e["name"] in modules:
        fits = any(m.get("op") == "FIT" for m in e["methods"])
        return (True, MODULE_FORMAT) if fits else (False, None)
    return (True, META_FORMAT) if walk_file_class(e) else (False, None)


def estimator_modules(e, layout):
    """The public submodules estimator `e` is also importable from (manifest "modules"; audit-a3-python SN1): the
    schema's "modules" when given, else the public layout's (`public_layout`); [] when neither knows one (top level
    only)."""
    if "modules" in e:
        return list(e["modules"])
    return list(layout.get(e["name"], ()))


#: lane old-python-core r3 G (2026-12-08): the public layout and the admit keywords' docs that the generator read from
#: the old Python package (bindings/mojolearn, with ast: `old_layout`, `docstring_param_doc`) until that package was
#: deleted, moved into the schema once (by a one-shot script, deleted after its run by lane legacy-py); read once a run
LAYOUT_DIR = SCHEMA_DIR / "layout"
PUBLIC_MODULES_FILE = LAYOUT_DIR / "public_modules.json"
ADMIT_DOCS_FILE = LAYOUT_DIR / "admit_param_docs.json"
_LAYOUT_TABLES = {}


def _layout_table(path, key):
    """{name: value} of core/schema/layout/<file> `key`, read once a run (rule zero: "source" and `key` only, the
    value an object); {} without the file."""
    if path not in _LAYOUT_TABLES:
        doc = json.loads(path.read_text()) if path.exists() else {"source": "", key: {}}
        if not isinstance(doc, dict) or set(doc) != {"source", key} or not isinstance(doc[key], dict):
            raise SchemaError("%s: {\"source\": <text>, \"%s\": {...}}" % (path.relative_to(SRC), key))
        _LAYOUT_TABLES[path] = doc[key]
    return _LAYOUT_TABLES[path]


def public_layout():
    """{public name: [the public submodules it is also importable from]}: core/schema/layout/public_modules.json (an
    estimator's own schema "modules" wins: `estimator_modules`; a top-level function: `functions_manifest`)."""
    table = _layout_table(PUBLIC_MODULES_FILE, "modules")
    for name, modules in table.items():
        if not isinstance(modules, list) or not modules or not all(isinstance(m, str) and m for m in modules):
            raise SchemaError("%s: %s takes a nonempty list of submodule names" % (
                PUBLIC_MODULES_FILE.relative_to(SRC), name))
    return table


def record_lines_json(doc):
    """The layout of every generated JSON document under src/ (lane json-compact, 2026-12-10): compact (no indent,
    "," and ":" separators, ensure_ascii off), but ONE TOP-LEVEL RECORD PER LINE so a git diff still names the record
    that changed: the top-level object holds one key per line; a nonempty list value holds one element per line (one
    estimator, one function, one case, one lane) and a nonempty object value one entry per line (one fixture, one
    lane's reference); everything deeper is compact on its record's line. Every reader parses the document as JSON
    (json.loads, the templates, gen_verify_table, the docs tools), so the layout changes bytes, not content; the
    `--check` modes still compare the bytes of this text. A pure function of `doc` (its key order is kept)."""
    def one(v):
        return json.dumps(v, ensure_ascii=False, separators=(",", ":"))

    def rows(items):
        return [text + ("," if k + 1 < len(items) else "") for k, text in enumerate(items)]

    def entry(key, value):
        # audit json-compact: the one-entry object's text without its braces, so a key is converted exactly as
        # json.dumps converts it in a whole object (an int, float, bool or None key becomes its quoted string; was
        # one(key), which wrote an int key unquoted: not JSON)
        return one({key: value})[1:-1]

    lines = ["{"]
    keys = list(doc.items())
    for k, (key, value) in enumerate(keys):  # driver-loop: over the document's top-level keys (a generator)
        tail = "," if k + 1 < len(keys) else ""
        head = entry(key, None)[:-len("null")]
        # a tuple is a JSON array to json.dumps too (audit json-compact: was list only, so a tuple value fell to one line)
        if isinstance(value, (list, tuple)) and value:
            lines += [head + "["] + rows([one(x) for x in value]) + ["]" + tail]
        elif isinstance(value, dict) and value:
            lines += [head + "{"] + rows([entry(sk, sv) for sk, sv in value.items()]) + ["}" + tail]
        else:
            lines.append(head + one(value) + tail)
    lines.append("}")
    return "\n".join(lines) + "\n"


def manifest_text(estimators, digest, functions=(), constants=()):
    out = {"generated": "tools/ops/gen_member_schema.py from core/schema/*.json; do not edit",
           "abi_version": abi_version(), "schema_hash": digest,
           # audit-a3-python SN2 (W2-GEN): the package version the adapters publish (outside the hashed body)
           "package_version": package_version()}
    out.update(manifest_body(estimators, functions, constants))
    return record_lines_json(out)  # lane json-compact: compact, one record per line (was indent=2)


def internal_text(estimators, digest):
    """INTERNAL_OUT (audit w513a): the manifest entries of the estimators the schema marks internal, in the manifest's
    form. The manifest leaves them out (`public_estimators`), but the core still makes them and the verify keeps their
    lanes: tools/ops/gen_verify_table.py reads this file so such a lane keeps its class (its family, so its unit and
    its reference; its methods, so its expectations), never a language package, a header or a doc. Its schema_hash is
    the manifest's (the generator refuses a pair of different schemas)."""
    out = {"generated": "tools/ops/gen_member_schema.py from core/schema/*.json; do not edit",
           "schema_hash": digest,
           "estimators": manifest_estimators(estimators, internal=True)["estimators"]}
    return record_lines_json(out)


def manifest_body(estimators, functions=(), constants=()):
    """The manifest's adapter-visible body (everything but "generated", "abi_version" and "schema_hash"): what the
    schema hash is computed from. Pass 3 (C_LIBRARY_PASS3_SPEC.md 4.5, 5.5): "functions" (the function schemas,
    tools/ops/gen_function_schema.py `manifest_functions`) and "constants" after "estimators"."""
    out = manifest_estimators(estimators)
    out["functions"] = list(functions_manifest(functions))
    out["constants"] = manifest_constants(constants)
    out.update(manifest_verify())
    out["core_words"] = manifest_core_words()
    out["framework_adapters"] = manifest_framework_adapters()
    out["int32_names"] = sorted(int32_names())
    return out


#: core/schema/int_ranges/int_ranges.json: the intended range of every integer attribute, output and parameter by name
#: (Andrew, 2026-12-14: "Put the intended attribute type and range in the schema"); not under the schema glob
INT_RANGES_FILE = SCHEMA_DIR / "int_ranges" / "int_ranges.json"
_INT32_NAMES = []


def int32_names():
    """The names whose definition bounds them to 32 bits (every other integer is 64-bit exact), read once; a malformed
    file stops the generator."""
    if not _INT32_NAMES:
        doc = json.loads(INT_RANGES_FILE.read_text())
        names = doc.get("int32")
        # ("r_int32", R's positions, is read by tools/ops/adapter_templates/r_template.py alone: never the manifest's)
        r_names = doc.get("r_int32", [])
        if (set(doc) - {"about", "int32", "r_int32"} or not isinstance(names, list) or not names
                or not all(isinstance(n, str) and n for n in names) or len(set(names)) != len(names)
                or not isinstance(r_names, list) or not all(isinstance(n, str) and n for n in r_names)
                or len(set(r_names)) != len(r_names) or set(r_names) & set(names)):
            raise SystemExit("%s: {about, int32: [distinct names], r_int32: [distinct names not in int32]}"
                             % INT_RANGES_FILE)
        _INT32_NAMES.extend(names)
    return set(_INT32_NAMES)


def int_range(name, dtype):
    """An integer attribute's or output's range ("int32" / "int64") by its name, or None for another dtype. A stored
    int32 or narrower integer is int32 by its storage."""
    if dtype in ("I32", "I16", "I8", "U16"):
        return "int32"
    if dtype in ("I64", "U32", "U64"):
        return "int32" if name in int32_names() else "int64"
    return None


def manifest_framework_adapters():
    """lane wire5-gen (core-formats W4, NOT_IN_CORE rows 37 / 38): the framework front-ends' tables
    (core/schema/adapters/*.json: AnnData's Scanpy / Squidpy rows, MuData's joint inputs), verbatim by their
    "adapter" name; the templates generate the front-ends from them (no defaults, renames or choices in any
    adapter). Absent directory: {} (the schema glob is not recursive, so nothing else reads these files)."""
    out = {}
    adapters_dir = SCHEMA_DIR / "adapters"
    for path in sorted(adapters_dir.glob("*.json")) if adapters_dir.exists() else []:
        doc = json.loads(path.read_text())
        if not isinstance(doc, dict) or not isinstance(doc.get("adapter"), str):
            raise SchemaError("%s: a framework adapter table names its \"adapter\"" % path.relative_to(SRC))
        out[doc["adapter"]] = doc
    if "mudata" in out and "anndata" in out:
        # lane extras-into-core (2026-12-09): the MuData front-end's docstrings, assembled here from the AnnData rows'
        # docs and mudata.json's doc_rule (the old mudata.py `_doc`), so no adapter assembles text
        out["mudata"] = dict(out["mudata"], docs=mudata_docs(out["anndata"], out["mudata"]))
    return out


def mudata_docs(anndata, mudata):
    """{row name: the MuData function's docstring} for every exposed AnnData row (lane "main"): mudata.json's doc_rule
    "assembly" (the old mojolearn.adapters.mudata `_doc`): the row's doc (inspect.cleandoc) split at its first line,
    the joint or matrix "where" text after it, and its first 'adata : AnnData' replaced by 'mdata : MuData' and the
    `mod` parameter's text (its joint words empty for a row that reads a modality's matrix)."""
    import inspect
    rule = mudata.get("doc_rule") or {}
    joint_sources = set(mudata.get("joint_sources") or [])
    docs = {}
    for row in anndata.get("functions", []):
        if row.get("lane") != "main":
            continue
        joint = row.get("source") in joint_sources
        head, _, rest = inspect.cleandoc(row.get("doc", "")).partition("\n")
        where = rule["where_joint"] if joint else rule["where_matrix"]
        parameter = rule["mod_parameter"].format(joint=rule["joint"] if joint else "",
                                                 joint_text=rule["joint_text"] if joint else "")
        docs[row["name"]] = head + "\n\n" + where + "\n" + rest.replace("adata : AnnData", "mdata : MuData\n" + parameter,
                                                                        1)
    return docs


#: lane wire5-gen (ABI 14, docs/plans/WIRE_MOVE_CONTRACT.md "wire5-gen half"): the header words every adapter runtime
#: lays its values out with after the move lanes (core-labels-out, core-admission, core-params, core-state), with the
#: value each lane's RESULT stated; the manifest takes the HEADER's value when capi/mojolearn_core.h defines the word
#: (`manifest_core_words`), so no runtime hand-types one and tools/ops/check_capi_header.py compares the header with
#: the core
CORE_WORDS = {
    # core-labels-out W1 / W2 / W3 / W4
    "CLASSES_GIVEN": -2, "LAYOUT_Y_MATRIX": 4096, "CALL_FORM_DST": 0, "CALL_FORM_RESULT": 1,
    # audit of lane fix-round2b: a dst without keywords, a RESULT with them (capi/mojolearn_core.h)
    "CALL_FORM_KEYWORDS": 3,
    "PRESENT_ARRAY": 0, "PRESENT_SCALAR": 1, "PRESENT_TEXTS": 2, "PRESENT_BOOL": 3, "PRESENT_LIST": 4,
    "PRESENT_NONE": 5, "PRESENT_STATE": 6, "PRESENT_STATES": 7, "PRESENT_OPTIONAL": 8,
    "RESULT_FORM_VALUE": 0, "RESULT_FORM_FIELDS": 1, "RESULT_FORM_STATE": 2, "RESULT_FORM_STATES": 3,
    "RESULT_FORM_NAMED_STATES": 4,
    # core-admission W-ADM1 / W-ADM3 / W-ADM9
    "LAYOUT_STRIDED": 2048, "STRIDED_WORDS": 22, "STRIDED_SWAP": 1, "DTYPE_F16": 6, "DTYPE_BOOL": 16,
    # lane adapters-cost round 2: a strided date-time counted from Rata Die day 0 (Julia's DateTime)
    "STRIDED_EPOCH_RATA_DIE": 2,
    # lane old-python-core r3 NA: int32 elements with R's NA (INT32_MIN), read as NaN by the core (R's integer / logical)
    "STRIDED_INT_NA": 4,
    "DTYPE_I16": 17, "DTYPE_U16": 18, "DTYPE_U64": 19, "DTYPE_DATETIME": 20, "SPARSE_DENSIFY": 4,
    # lane w8-core: duration ticks of a unit, and a RESULT directory's words per field (word 14: the time unit word)
    "DTYPE_TIMEDELTA": 23, "RESULT_FIELD_WORDS": 15,
    "VALUE_STRIDED": 64,
    # core-params W9
    "VALUE_TREE": 16, "TREE_LIST": 20, "TREE_TUPLE": 21, "TREE_DICT": 22, "TREE_ARRAY": 23,
    # core-state rows 13 / 30 (the "@nesting_forms" words of a state_dict RESULT)
    "NESTING_LIST": 1, "NESTING_TUPLE": 2,
    # leftovers3 W-LO9: a None inside NUMBERS / a DICT number (a hex define: the header regex reads decimals only)
    "NONE_NAN_BITS": 0x7FF800004E4F4E45,
    # wire6 / adapters3 W6-2: the per-call notice flag and the "a notice was raised" return code
    "CALL_NOTICES": 2305843009213693952, "NOTICED": 3,
    # lane fix-py: a state's mask bit: its class has no set_params (capi/mojolearn_core.h MOJOLEARN_STATE_NO_SET_PARAMS)
    "STATE_NO_SET_PARAMS": 576460752303423488,
    # lane old-python-core r2 F8: THE TABLE X (core/admission_table.mojo TABLE_*): the x_dtype flag, the piece kinds,
    # the fixed-width text flags and the cell tags every adapter lays a text / categorical X out with
    "X_TABLE": 8192, "TABLE_WORDS": 6, "COLUMN_WORDS": 12, "COLUMN_NUMBERS": 1, "COLUMN_CELLS": 2,
    "COLUMN_FIXED_TEXT": 3, "COLUMN_ARROW": 4, "COLUMN_CODES": 5, "FIXED_UCS4": 1, "FIXED_SWAPPED": 2,
    "CELL_NONE": 0, "CELL_INTEGER": 1, "CELL_REAL": 2, "CELL_TEXT": 3, "CELL_NA": 4, "CELL_WIDE": 5,
    "CELL_OVERFLOW": 6, "CELL_BAD_TEXT": 7, "CELL_OTHER": 8,
    # lane forms-c: a CODES piece's one-based codes (R's factor, Julia's refs); A DEVICE ARRAY THE CALLER OWNS (the
    # array block flag and the descriptor's word count: the Torch and MAX adapters' device tensors)
    "COLUMN_ONE_BASED": 1, "LAYOUT_DEVICE": 16384, "DEVICE_ARRAY_WORDS": 22,
    # lane w14-core item 1: a fit's TEXT y given as objects (the y word flag), and the TEXT form word of a label answer
    # (a RESULT field's word 14, a PRESENT_TEXTS attribute form's word 3): a fixed-width text array
    "TEXT_OBJECTS": 32768, "TEXT_FIXED": 1,
    # lane w14-core item 3: a U8 RESULT field's word 14: one byte string (a BYTES value's item, a ragged attribute's)
    "FIELD_BYTES": 2,
    # lane w711 (ABI 17): the two forms of a TEXT_COLUMN the core lays out itself (numbers[i]): the values' byte
    # lengths, and a language's fixed-width text cells (a mojolearn_column of COLUMN_FIXED_TEXT)
    "TEXT_COLUMN_LENGTHS": 1, "TEXT_COLUMN_FIXED": 2}
_DEFINE_RE = re.compile(r"^#define MOJOLEARN_([A-Z0-9_]+)\s+(-?\d+)\b", re.M)


def manifest_core_words():
    """{word: value} of CORE_WORDS, each the header's own value where capi/mojolearn_core.h defines it (else the move
    lane's stated value, until the wiring lands): the words every adapter template writes into its runtime's constants
    (Python `_generated_constants.CORE_WORDS`, ...)."""
    header = SRC / "capi" / "mojolearn_core.h"
    found = dict((k, int(v)) for k, v in _DEFINE_RE.findall(header.read_text())) if header.exists() else {}
    return {k: found.get(k, v) for k, v in CORE_WORDS.items()}


def manifest_verify():
    """ABI 12 (lane CORE-VERIFY): THE CORE VERIFY's words, from which every adapter template writes its `verify()` (one
    call: mojolearn_verify_run over every lane, the report RESULT read field by field into the language's table; no
    adapter compares or hashes anything). The codes equal capi/mojolearn_core.h MOJOLEARN_VERIFY_* and
    core/verify_types.mojo VERIFY_* (tools/ops/check_capi_header.py checks both ways); "verify_report" and
    "verify_coverage" name the RESULT fields in order, each with its kind ("text" or "int64")."""
    return {"verify_all": -1,
            # the optional argument every adapter's verify takes: one verify test by its name (mojolearn_verify_find
            # answers its lane; an unknown name is refused there), absent: every test (verify_all)
            "verify_test": "test",
            # (2026-12-14: tamper_answer, the answer tamper: each lane's first expectation moved, no input)
            "verify_flags": {"tamper": 1, "tamper_answer": 4},
            "verify_kinds": {"estimator": 0, "function": 1},
            # lane core-verify-commands (W-VC3): UNSTABLE, two runs of a selected lane's repeats gave two digests
            "verify_outcomes": {"matched": 0, "differs": 1, "owed": 2, "refused": 3, "not_on_column": 4,
                                "unstable": 5},
            # 2026-12-14: THE ANSWER of a lane (core/verify_types.mojo VERIFY_ANSWER_*), beside its outcome: the same
            # fit's outputs against the expectations its case states
            "verify_answers": {"none": 0, "correct": 1, "wrong": 2, "unjudged": 3},
            "verify_report": [["lane", "text"], ["kind", "int64"], ["outcome", "int64"], ["digest", "text"],
                              ["expected", "text"], ["text", "text"], ["answer", "int64"], ["answer_text", "text"]],
            # lane verify-cover2 (2026-12-10): "covered" (how many lanes EXECUTE the name, read from the lanes' own
            # sources; 0 only for a name tools/ops/verify_coverage_exempt.tsv lists) and "covered_by" (those lanes'
            # names), core/core_verify.mojo `verify_coverage_report`
            "verify_coverage": [["name", "text"], ["kind", "int64"], ["lane", "int64"], ["fixture", "int64"],
                                ["digest", "int64"], ["reference", "int64"], ["why", "text"], ["covered", "int64"],
                                ["covered_by", "text"]]}


def functions_manifest(functions):
    """The function schemas' manifest entries (tools/ops/gen_function_schema.py builds each: `_manifest`).

    lane parity: a TOP-LEVEL function the old package also lays out in a public submodule (importers' import_model,
    training's clip_grad_norm_ / cross_entropy; cross_val_score lives only in model_selection since lane w520-s5)
    carries "also_modules": those
    submodules, from the public layout (`public_layout`, as an estimator's "modules"), less any where the manifest has a
    function of that dotted path (parallel_model_selection.cross_val_score is another object). Adapters lay the
    function out there too (Python: the same def under each module)."""
    out = [f["_manifest"] for f in functions]
    layout = public_layout()
    paths = {f["path"] for f in out}
    for k, f in enumerate(out):
        if "." in f["name"]:
            continue
        # lane deleted-api-audit: a SUBMODULE's function the old package also held in another submodule
        # (models.plan_for, also models.config.plan_for: bindings/mojolearn/models/config.py __all__ at e8b04101e1^) is
        # keyed by its dotted path in the layout; a top-level one by its name, as before
        key = f["path"] if f["module"] else f["name"]
        also = [m for m in layout.get(key, ()) if m != f["module"] and "%s.%s" % (m, f["name"]) not in paths]
        if also:
            out[k] = dict(f, also_modules=also)
    return out


def admit_param_doc(e, m, name):
    """Lane wire-gen2: the doc of an admit method's keyword that the schema leaves empty:
    core/schema/layout/admit_param_docs.json "<Estimator>.<the method's Python name>" (moved there from the old
    package's method docstrings, lane old-python-core r3 G), else ""."""
    docs = _layout_table(ADMIT_DOCS_FILE, "docs")
    held = docs.get("%s.%s" % (e.get("name"), m.get("python_name", m.get("name"))), {})
    if not isinstance(held, dict) or not all(isinstance(v, str) for v in held.values()):
        raise SchemaError("%s: each entry is {<keyword>: <doc text>}" % ADMIT_DOCS_FILE.relative_to(SRC))
    return held.get(name, "")


def public_estimators(estimators):
    """The estimators that are public names (lane w513): every one but those the schema marks "internal" (a nonempty
    reason; ESTIMATOR_KEYS note). The core's own tables keep the internal ones; the manifest and the C estimators header
    (and so every language package and the docs) are written from this list."""
    out = []
    for e in estimators:
        internal = e.get("internal")
        if internal is not None and (not isinstance(internal, str) or not internal):
            raise SchemaError("%s: internal is the one sentence why the class is no public name" % e.get("name"))
        if internal is None:
            out.append(e)
    return out


def internal_estimators(estimators):
    """The estimators the schema marks "internal" (audit w513a): the complement of `public_estimators`, checked by it."""
    public = set(id(e) for e in public_estimators(estimators))
    return [e for e in estimators if id(e) not in public]


def manifest_estimators(estimators, internal=False):
    """The manifest body up to and with "estimators" (the public estimators only: `public_estimators`). With
    `internal`, the same body over the internal estimators only (`internal_estimators`; INTERNAL_OUT, read by
    tools/ops/gen_verify_table.py alone)."""
    estimators = internal_estimators(estimators) if internal else public_estimators(estimators)
    out = {"value_kinds": {"int": 0, "float": 1, "bool": 2, "str": 3, "None": 4, "tuple": 5, "list": 5, "array": 6,
                           "dict": 7, "estimator": 8, "estimator_list": 9,
                           # pass 3 wave 1 (decision (c), W1C-CAPI's MOJOLEARN_VALUE_INTEGERS / _TEXTS): exact int64
                           # arrays and text arrays as named values (wire kinds; the core decodes them)
                           "integers": 11, "texts": 12,
                           # W2 (W2-CAPI's MOJOLEARN_VALUE_DATETIMES / _CALLABLE): datetime64[ns] values; a callable
                           # (refused by the core in the parameter's words, never by an adapter)
                           "datetimes": 13, "callable": 14,
                           # ABI 13 (WIRE_WAVE1_CONTRACT.md A3.3): C52's tensor-id list (integers[i] the count,
                           # handles[i] the ids) and a list of byte strings that may hold NUL (lm1)
                           "tensors": 10, "bytes": 15,
                           # ABI 14 (core-params W9, lane wire5-gen): a nested value of the caller's language laid out
                           # pre-order as nodes (a grid, param groups, a JSON-text value, a state dict's non-array rest)
                           # (thin-core audit 2026-12-09: "fold_pairs" 17 deleted; explicit folds are a "tree", which
                           # the core reads as folds)
                           "tree": 16,
                           # lane fix-py (MOJOLEARN_VALUE_OBJECT): an object that is no value the core reads, refused
                           # by the core at the parameter's stage (never by an adapter); 17 stays retired
                           "object": 18,
                           # ABI 16 (lane w663, task L2; MOJOLEARN_VALUE_TEXT_COLUMN): a list of texts as ONE offsets +
                           # bytes block (Arrow's utf8 / large_utf8 layout), the form every adapter sends a list of str
                           "text_column": 19},
           # W2 decision (q) (W2-CAPI's MOJOLEARN_VALUE_LENT): a FLAG or-ed into an ARRAY / INTEGERS / DATETIMES kind:
           # the elements are lent for the state's life (the adapter keeps them alive). ABI 14 (core-admission
           # W-ADM3, lane wire5-gen): "strided", the value's tuples[i] is a mojolearn_strided descriptor
           # "base1" (lane wiring-core): or-ed into a TREE of explicit folds (or a positions value), its rows count from
           # 1 (the core takes 1 off)
           "value_flags": {"lent": 256, "strided": 64, "base1": 512, "bools": 128,  # "bools" (lane wiring-rows): a boolean mask
                           "untyped": 1024},  # lane adapters-thin: R's / MATLAB's untyped double (MOJOLEARN_VALUE_UNTYPED)
           # C_LIBRARY_PASS3_SPEC.md 3.3: an ESTIMATOR_LIST's handle words for 'drop' and 'passthrough'
           "estimator_list_words": {"drop": -1, "passthrough": -2},
           "stages": dict(STAGE_CODES),
           "inputs": {"X": INPUT_BITS["X"], "y": INPUT_BITS["y"], "y_codes": INPUT_BITS["codes"],
                      "sample_weight": INPUT_BITS["sample_weight"], "y_labels": INPUT_BITS["labels"],
                      "classes": INPUT_BITS["classes"], "exog": INPUT_BITS["exog"], "lengths": INPUT_BITS["lengths"],
                      "no_x": INPUT_BITS["no_x"], "x3": INPUT_BITS["x3"], "scalars": INPUT_BITS["scalars"],
                      "y_optional": INPUT_BITS["y_optional"], "sparse": INPUT_BITS["sparse"],
                      "y_raw": INPUT_BITS["y_raw"], "x4": INPUT_BITS["x4"], "y_vector": INPUT_BITS["y_vector"],
                      # lane core-forms (T1): MOJOLEARN_INPUT_ROWS_INDEPENDENT
                      "rows_independent": INPUT_BITS["rows_independent"],
                      # w12-audit: MOJOLEARN_INPUT_Y_SERIES
                      "y_series": INPUT_BITS["y_series"],
                      # lane w937a: MOJOLEARN_INPUT_CHANGES_STATE
                      "changes_state": INPUT_BITS["changes_state"],
                      # lane w1439: MOJOLEARN_INPUT_CHANGES_STATE_WHEN
                      "changes_state_when": INPUT_BITS["changes_state_when"]},
           "outputs": OUTPUT_FORMS, "roles": ROLES, "scores": SCORES,
           "classes_labels": CLASSES_LABELS,
           "device_codes": {"gpu": 0, "cpu": 1, "default": 2},
           "mode_codes": {"fast": 0, "identical": 1, "default": -1},
           # the words of mojolearn_core_column / mojolearn_member_used's vendor codes (MOJOLEARN_VENDOR_*), which
           # every adapter answers as text: read from here, never a table of the adapter's own
           "vendor_codes": {"cpu": 0, "metal": 1, "cuda": 2, "hip": 3},
           # a warning's Python class by its category code (mojolearn_estimator_notice / mojolearn_result_notice):
           # read from the core's own lines (notice_category_words), never a table of the adapter's own
           "notice_categories": notice_category_words(),
           # what a refusal is, for a program: the identifiers a refusal's RESULT carries in "error", read from the core's
           # own table (`error_identifier_rows`)
           "error_identifiers": error_identifier_rows(),
           # every operation code (MOJOLEARN_OP_*), and the operations that change no state of the model they are
           # called on (a call with a query word is read per call): the adapters' staleness rule for a kept form,
           # read from here, never a list of the adapter's own
           "op_codes": {"capabilities": 0, "new": 1, "free": 2, "fit": 3, "predict": 4, "predict_proba": 5,
                        "decision": 6, "score": 7, "outputs": 8, "transform": 9, "inverse_transform": 10,
                        "partial_fit": 11, "predict_std": 12, "score_samples": 13, "export": 14, "import": 15,
                        "names": 64},
           "ops_keep_state": ["predict", "predict_proba", "decision", "score", "transform", "inverse_transform",
                              "predict_std", "score_samples", "names"],
           "estimators": []}
    layout = public_layout()
    formats, modules = model_formats(), module_file_names()
    # lane deleted-api-audit: the SPEC classes a family spells with a Python operator (gp_kernels.json's Sum
    # "Kernel.__add__", Product "Kernel.__mul__"): {family: {"__add__": "Sum", ...}}, given below to every SPEC class
    # of that family as "python_operators" (the old package's Kernel.__add__ / __mul__ at e8b04101e1^)
    operators = {}
    for e in estimators:
        if isinstance(e.get("python_operator"), str):
            operators.setdefault(e["_family_name"], {})[e["python_operator"].split(".", 1)[1]] = e["name"]
    for e in estimators:
        by_name = {p["name"]: p for p in e["params"]}
        params = []
        keyword_only = False
        for name in e["signature"]:
            if name == "*":
                keyword_only = True
                continue
            params.append(manifest_param(by_name[name], keyword_only))
        entry = {"name": e["name"], "family": e["_family_name"], "kind": e["kind"], "role": e["role"], "doc": e["doc"],
                 "devices": list(e["_devices"]), "modes": list(e["_modes"]),
                 "routed": e["_routed"], "c_pending": e.get("c_pending"),
                 "params": params, "methods": [manifest_method(m) for m in e["methods"]],
                 "attributes": []}
        # lane r8-cpp-rust: each method's MOJOLEARN_INPUT_* mask AS THE CORE ANSWERS IT (mojolearn_estimator_method's
        # inputs word), the very word the table is written from (`method_words`, the sparse bit or-ed in at `load`):
        # THE ONE SOURCE an adapter's method descriptor reads. cpp_template rebuilt the mask from the inputs by a
        # second rule that missed MOJOLEARN_INPUT_Y_VECTOR (32768) and MOJOLEARN_INPUT_SPARSE (4096): round 8, 395 of
        # the C++ "generated words are not the core's" lines.
        # audit core-forms (T1): mojolearn_estimator_method ors MOJOLEARN_INPUT_ROWS_INDEPENDENT into the word it answers
        # for a method the schema states row independent (SchemaMethod.rows_independent; the table's own word keeps no
        # such bit: the core tests input roles by equality), so the manifest's word carries it too and the C++
        # registry's comparison with the core's answer still holds
        for mm, m, words in zip(entry["methods"], e["methods"], e.get("_methods") or ()):
            if words is not None:
                mm["inputs_word"] = (words[2]
                                     | (INPUT_BITS["rows_independent"] if m.get("rows_independent") is True else 0)
                                     | (INPUT_BITS["changes_state"] if method_changes_state(e, m) else 0)
                                     | (INPUT_BITS["changes_state_when"] if "changes_state_when" in m else 0))
            if "changes_state_when" in m:
                mm["changes_state_when"] = m["changes_state_when"]  # lane w1438 (`check_changes_state`)
        # lane wire-gen2: an admit method's keyword with no doc of its own takes the one core/schema/layout/
        # admit_param_docs.json holds (moved from the OLD package's docstring of that method: lane old-python-core r3 G)
        for mm, m in zip(entry["methods"], e["methods"]):
            if mm.get("call") == "admit":
                for q in mm.get("params") or []:
                    if not q.get("doc"):
                        q["doc"] = admit_param_doc(e, m, q["name"])
        # lane wire-gen2: a method's sparse rule (its own, else the estimator's for an F32 / F64
        # X method): {"rule", "output"} the templates read (a sparse X taken; "same" / "csr" answered sparse). It was
        # in the table only, so no template saw it
        for mm, m in zip(entry["methods"], e["methods"]):
            rule = sparse_rule_of(e, m)
            if rule and rule.get("rule") != "refuse":
                mm["sparse"] = {"rule": rule["rule"], "output": rule.get("output", "dense")}
        if e.get("fixture", "shared") != "shared":
            entry["fixture"] = e["fixture"]
        if "y_by_param" in e:
            entry["y_by_param"] = e["y_by_param"]
        if param_aliases(e) or e.get("unknown_kept") is True:
            # the constructor takes other names too (the core maps them: a parameter's aliases; lane wiring-rows, G14
            # W10: the core keeps them, make_scorer's **kwargs)
            entry["kwargs"] = True
        if "closed_text" in e:
            entry["closed_text"] = e["closed_text"]  # lane wiring-core (G12 W1): the class's words after close()
        if "sklearn_tags" in e:
            tags = e["sklearn_tags"]
            if not isinstance(tags, dict) or not all(
                    isinstance(k, str) and k.count(".") <= 1 and isinstance(v, (bool, list, str)) for k, v in tags.items()):
                raise SchemaError("%s: sklearn_tags is {\"<section>.<tag>\" or \"<tag>\": a bool, a str or a list}"
                                  % e.get("name"))
            entry["sklearn_tags"] = dict(tags)  # lane old-python-core: read by the Python runtime's __sklearn_tags__
        if "sklearn_tags_when" in e:
            # lane old-python-core r2 F3: each condition names one of the class's params, an operator, a value (a list
            # for "in", a number for ">") and the tags it sets, in sklearn_tags' form
            conds = e["sklearn_tags_when"]
            names = {p.get("name") for p in e.get("params", []) if isinstance(p, dict)}
            if not isinstance(conds, list) or not conds or not all(
                    isinstance(c, dict) and set(c) == {"param", "op", "value", "tags"} and c["param"] in names
                    and c["op"] in (">", "in", "==")
                    and (c["op"] != "in" or isinstance(c["value"], list))
                    and (c["op"] != ">" or (isinstance(c["value"], (int, float)) and not isinstance(c["value"], bool)))
                    and isinstance(c["tags"], dict) and c["tags"] and all(
                        isinstance(k, str) and k.count(".") <= 1 and isinstance(v, (bool, list, str))
                        for k, v in c["tags"].items())
                    for c in conds):
                raise SchemaError("%s: sklearn_tags_when is [{\"param\": <param>, \"op\": \">\" | \"in\" | \"==\", "
                                  "\"value\": v, \"tags\": {\"<section>.<tag>\": a bool, a str or a list}}]"
                                  % e.get("name"))
            entry["sklearn_tags_when"] = [dict(c) for c in conds]
        # W2-GEN: the public submodules (audit-a3-python SN1), the model file the core writes for this class
        # (audit-a3-rust SN6, audit-a3-python SN5: mojolearn_model_save serves it; its tag or null), the module-level
        # def that makes it (R2-F8b), a constructor taking the data (sigspec T1)
        entry["modules"] = estimator_modules(e, layout)
        if e["role"] == "spec" and operators.get(e["_family_name"]):
            entry["python_operators"] = dict(sorted(operators[e["_family_name"]].items()))
        if e.get("python_value_object") is True:
            # lane deleted-api-audit: Python compares and hashes it by its parameters, one value:
            # "python_value_object" names the class (an alias row naming a parent is refused since w520-d1)
            entry["python_value_object"] = e["name"]
        entry["model_file"], entry["model_format"] = model_file_of(e, formats, modules)
        # (parity-nn W-NN11, lane parity: "made_by", the methods that make this class (no caller constructor),
        # manifest-visible for the parity tool's comparison)
        for key in ("python_def", "construct_input", "made_by", "python_call_function", "python_static_functions",
                    # lane w664: the language-neutral varargs fact (was "python_star") and len() / [i] over a list
                    # property (lane w640, S4: Sequential.layers; was "python_sequence_of"); (S7) the PyTorch-like
                    # tensor class over a session's handles
                    "varargs", "sequence_of", "python_tensor_class"):
            if key in e:
                entry[key] = e[key]
        if e.get("_refused_methods"):
            entry["refused_methods"] = dict(e["_refused_methods"])  # lane w1107: {method of the reference: why not here}
        if e.get("_declares"):
            # lane w640 (S4): the Sequential layer method a layer declaration class declares (`declaration_estimators`);
            # a language whose constructors are snake-case names them from it (R: nn_linear, nn_lazy_conv2d, as the
            # torch package for R does), so a class and the builder method of the same layer do not meet
            entry["declares"] = e["_declares"]
        # lane wire-gen (WIRE_WAVE1_CONTRACT.md G2): C56 a named constructor ("<Class>.<method>": the class's static
        # constructor), nn3's construction through a method's named array block, a class with no fit, Python's
        # results class of the fitted estimator, C57's receivers (documentation), C59 a family of typed admissions
        if "constructs" in e:
            entry["constructs"] = e["constructs"]
            if e["name"].startswith(e["constructs"] + "."):
                entry["constructor"] = e["name"][len(e["constructs"]) + 1:]
        for key in ("construct_with", "receivers"):
            if key in e:
                entry[key] = copy.deepcopy(e[key])
        if e.get("predict_only"):
            entry["predict_only"] = True
        if "result_class" in e:
            entry["result_class"] = {k: v for k, v in e["result_class"].items() if k != "note"}
        if "admit" in e:
            entry["admit"] = True
        for a, w in zip(e["attributes"], e["_attributes"]):
            attr = {"name": a["name"], "shape": a.get("shape", "scalar"), "rank": w[3], "dtype": a.get("dtype"),
                    "doc": a["doc"]}
            if int_range(a["name"], a.get("dtype")):
                # the attribute's intended integer range (core/schema/int_ranges/int_ranges.json): every adapter
                # returns that type, the same on every dataset
                attr["int_range"] = int_range(a["name"], a.get("dtype"))
            if a.get("param"):
                attr["param"] = True  # lane integ2 (nn2b2 W2): the adapter answers get_params()[name]
            if "class_value" in a:
                attr["class_value"] = a["class_value"]  # lane integ2 (nn2b2 W2): the class's constant text
            if isinstance(a.get("list"), dict) and "count_of" in a["list"]:
                # lane integ2 (nn2b2): one dict per value of that param (Adafactor.state), the adapter builds it from
                # state_dict(); the C reader refuses it
                attr["list_of"] = {"count_of": a["list"]["count_of"], "per_item": list(a["list"].get("per_item", []))}
                if a["list"].get("method"):
                    # parity-nn W-NN8 (lane parity): the (hidden) method whose named RESULT holds the items
                    # ("<i>.<field>"): Adafactor.state through state_items
                    if a["list"]["method"] not in {m["name"] for m in e.get("methods", [])}:
                        raise SystemExit("%s.%s: list.method %r names no method of the class" % (
                            e["name"], a["name"], a["list"]["method"]))
                    attr["list_of"]["method"] = a["list"]["method"]
            if "as" in a:
                # the dtype the core SERVES it as (C26: a float64 word given as an int64 / a bool): an adapter that
                # read "dtype" alone took int64 bytes for float64 ones (lane AUDIT-GEN)
                attr["as"] = a["as"]
            if "c_pending" in a and "compose" not in a and not a.get("self"):
                # (misc-b W3: an attribute an adapter builds itself, Python's composed object (seqmc's monitor_) or the
                # estimator itself (UnobservedComponents' model), is offered: its C reader keeps the refusal text)
                attr["c_pending"] = a["c_pending"]
            if "list" in a:
                attr["list"] = True  # pass 3 (2.6): a list of arrays, item by item (mojolearn_estimator_attribute_item)
            if a.get("state"):
                # decision (d): a NEW state handle (or a list of them), read through mojolearn_estimator_result's
                # field <name> (int64 handles the caller frees) and "family"
                attr["state"] = True
            if "shape_by_word" in a:
                # audit-p3-m-mix S1: the rank is the state's (mojolearn_estimator_attribute_shape answers it per read;
                # mojolearn_estimator_attribute_info gives -2); "shapes" lists each possible shape
                attr["shape_by_state"] = True
                attr["shapes"] = list(a["shape_by_word"]["shapes"])
            # W2-GEN (manifest only): always None (N-1), 0-based positions (decision (m)), Python's composed object
            # (seqss SN6), a dtype each read answers (mixbayes R2-G), the family of a state list's items (surv SN-STATE)
            # lane GENFIX3: a meta-estimator's RESULT attribute, read through mojolearn_estimator_result (the Python
            # template's _ResultAttribute; AUDIT-W2-GEN FOR GENFIX (a))
            for key in ("none", "positions", "dtype_from_block", "result",
                        # lane wire-gen (G2): the estimator itself (misc-b W3), a zero-argument method in Python
                        # (lack-a W5), a list of byte strings split by its lengths block (lm1 G5)
                        "self", "python_method"):
                if a.get(key):
                    attr[key] = True
            if "ragged_lengths" in a:
                attr["ragged_lengths"] = True
            if "when_word" in a:
                # (2026-12-15) the attribute exists only for some settings (lane AUDIT-RSCE's flavors): manifest only,
                # so a verify test judges no fitted attribute whose presence a setting decides
                attr["when_word"] = True
            if any(a.get(key) for key in ("none_when_empty", "none_unless_word", "none_negative")):
                # lane w698c: the read may be the language's None (MOJOLEARN_DTYPE_NONE, the core's decision per read): a
                # typed adapter gives such a scalar its optional type (adapter_templates/plan.py `optional_number`), and
                # no adapter reads such an array through the dense read, which has no None
                attr["nullable"] = True
            if a.get("vector_when_one_row") or ("shape_block" in a and "t" in str(a.get("shape")).strip("[]").split(",")):
                # lane w708b: the fit's target count (and its settings) decide the attribute's rank: manifest only, so a
                # verify test judges no static shape of it (its own expect_attributes do)
                attr["shape_by_targets"] = True
            if "refuse_unless_zero" in a:
                attr["refuse_unless_zero"] = True  # (2026-12-15) refused unless a word is 0: its presence is the state's
            # (lane thin7-core: "item_shapes_from" is the core's now, SchemaAttribute.item_shapes_at: no manifest word)
            if "text" in a:
                attr["text"] = a["text"]  # lm1 G2: a U8 attribute a template decodes ("json")
            if "compose" in a:
                attr["compose"] = {"class": a["compose"]["class"], "fields": dict(a["compose"]["fields"]),
                                   "params": dict(a["compose"].get("params") or {})}
            if "state_family" in a:
                attr["state_family"] = a["state_family"]
            # lane wire-gen2: lack-b2 W9 (this integer read is the language's None), lack-a3 W15 (a negative value is
            # None). (lane thin7-core: lack-b3 W-DICT's dict is the core's "mapping" container: no manifest word)
            if "none_sentinel" in a:
                attr["none_sentinel"] = a["none_sentinel"]
            if a.get("none_negative"):
                attr["none_negative"] = True
            # lane parity-wiring (wave 3): the container a language presents the read in (plan.py `container_of`);
            # the core's presented forms (present bits, rank3) need no manifest word: the form is the core's answer
            for key in ("container", "item_types", "container_rows", "keys_from", "csr_shape", "item_keys",
                        "split_fields"):  # (lane leftovers-b: "spelling_of" is the core's now, not in the manifest)
                if key in a:
                    attr[key] = a[key] if not isinstance(a[key], list) else list(a[key])
            if a["name"] == "coef_" and any(m.get("name") == "sparsify" for m in e.get("methods", [])):
                # audit w1107a: `sparsify` makes it a CSR matrix (core/member_container_result.mojo
                # `attribute_sparse_now`): plan.py "sparse_form", read by every language's template
                attr["sparse_form"] = True
            entry["attributes"].append(attr)
        out["estimators"].append(entry)
    return out


# ---- THE CONFORMANCE CASES (built in memory; every runner and tool reads them as capi/tests/conformance.d)

KIND_NAMES = ["int", "float", "bool", "str", "None"]
CASE_VALUES = [7, 0.5, True, "bogus", None]  # one value per kind; displays Python and Mojo print alike
TYPE_NAMES = ["int", "float", "bool", "str", "NoneType"]

#: lane core9 (2026-12-09): THE DEFAULT EXCEPTION CLASS, mirrored. The C library records a refusal text that does not
#: start with one of these class words and ": " with "ValueError: " in front (src/capi/capi_error.mojo
#: CAPI_CLASS_WORDS / `capi_error_classed`: the old package raised ValueError for a text naming no class). An expected
#: refusal text of a case is compared with what the library records, so it passes through `classed` here (one rule,
#: the same list; tools/tests/test_gen_member_schema_classed.py keeps the two lists equal).
CLASS_WORDS = frozenset((
    "ArithmeticError AssertionError AttributeError BlockingIOError BrokenPipeError BufferError BytesWarning "
    "ChildProcessError ConnectionAbortedError ConnectionError ConnectionRefusedError ConnectionResetError "
    "CrossVendorMismatch DeprecationWarning EOFError EncodingWarning EnvironmentError Exception ExceptionGroup "
    "FileExistsError FileNotFoundError FitError FloatingPointError FutureWarning GradcheckError HostIForestKernelError "
    "IOError ImportError ImportWarning IndentationError IndexError InterruptedError IsADirectoryError KeyError "
    "LinAlgError LookupError MemoryError ModuleNotFoundError NameError NotADirectoryError NotFittedError "
    "NotImplementedError OSError OdrError OverflowError PendingDeprecationWarning PermissionError ProcessLookupError "
    "PythonFinalizationError RecursionError ReferenceError ResourceWarning RuntimeError RuntimeWarning "
    "StopAsyncIteration StopIteration SyntaxError SyntaxWarning SystemError TabError TimeoutError TypeError "
    "UNURANError UnboundLocalError UnicodeDecodeError UnicodeEncodeError UnicodeError UnicodeTranslateError UnicodeWarning "
    "UnsupportedModel UserWarning ValueError Warning ZeroDivisionError "
    "FortranFormattingError MatReadError MatWriteError ParseArffError "
    "ArpackNoConvergence ClusterError NegativeCycleError NoConvergence QhullError").split())
_CLASS_WORD_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]{0,63}): ")


def classed(text):
    """`text` as the C library records it: unchanged when empty, not a str, or starting with a CLASS_WORDS word and
    ": "; else "ValueError: " + text."""
    if not isinstance(text, str) or not text:
        return text
    found = _CLASS_WORD_RE.match(text)
    if found and found.group(1) in CLASS_WORDS:
        return text
    return "ValueError: " + text


def display(kind, value):
    """(repr, str) as core/member_schema.mojo `schema_repr` / `schema_str` print them."""
    if kind == 3:
        return "'" + value + "'", value
    if kind == 2:
        return "True" if value else "False", "True" if value else "False"
    if kind == 4:
        return "None", "None"
    return repr(value), repr(value)


#: the stages a generic refusal case may use, in the order they are tried: the construct / fit ones first (every case
#: they gave before is unchanged), then the later fit stages (lanes cfix-d, cfix-e: an estimator whose every parameter
#: is checked at fit_x / fit_xy / fit_data, Isomap, MDS, AgglomerativeClustering, PolynomialCountSketch, had no case).
#: The C smoke and the R replay refuse any stage but construct at the fit, which reaches the later stages only after
#: the fixture's X (and y) are admitted; the call stage is not used (its refusal is raised by the next call).
REFUSAL_STAGE_PASSES = (("construct", "fit"), ("fit_x", "fit_xy", "fit_data"))


def refusal_case(e):
    """The first parameter (in the door's check order) of stage construct / fit, else of stage fit_x / fit_xy /
    fit_data (REFUSAL_STAGE_PASSES), with a refused kind whose text the case can fill (the four basic placeholders
    only), its first refused kind in the order str, None, bool, float, int: (param, kind, value, stage, text). A param
    read only under a cond, a union, a hook or a numeric string reading of a value that parses is not used (C29: a
    "bogus" str of a text_read param still fails to parse); nor a conformance_construct param (its construct value is
    the case's; lane cfix-shared)."""
    construct = set(e.get("conformance_construct") or {})
    for stages in REFUSAL_STAGE_PASSES:
        for p in e["params"]:
            if p["stage"] not in stages or p["type"] == "hook" or "read_when" in p \
                    or p.get("python_pending") or "refuse_when" in p or "str_as_sequence" in p or p["name"] in construct:
                continue
            texts = kind_texts(p)
            # a union's form that accepts a kind decides it (its own enum_text / text): only the kinds no form takes
            # fall to the kind texts (C15)
            taken = union_kinds(p)
            for k in (3, 4, 2, 1, 0):
                if k in taken:
                    continue
                text = texts[k]
                names = set(PLACEHOLDER_RE.findall(text))
                if not text or not names <= {"repr", "str", "type", "estimator"}:
                    continue
                shown, plain = display(k, CASE_VALUES[k])
                text = (text.replace("{repr}", shown).replace("{str}", plain).replace("{type}", TYPE_NAMES[k])
                        .replace("{estimator}", e["name"]))
                return {"param": p["name"], "kind": KIND_NAMES[k], "value": CASE_VALUES[k], "stage": p["stage"],
                        "text": classed(text)}
    raise SchemaError("%s: no parameter refuses any kind: give the estimator a conformance refusal" % e["name"])


def fixtures():
    """THE FIXTURES (C29), in FIXTURES order. "shared": 12 rows x 3 features in two groups
    (core/tests/core_member_smoke.mojo kmeans_case), float targets (the row number) and class codes (the group).
    "counts": 12 rows x 3 small counts, class 1 = class 0 + 3 (the count-data estimators: MultinomialNB,
    ComplementNB, CategoricalNB, QDA). Lane cfix-shared: "positive_y": the shared X with y + 1 (every target > 0:
    GammaRegressor's loss); "one_feature": the shared X's first column (IsotonicRegression: X of one feature);
    "square": a 3 x 3 symmetric positive definite matrix (Cholesky's A; KernelCenterer's kernel K, which must be
    square, lane w694; its 3 rows carry codes 0, 0, 1 and y the same
    codes as floats, PAGA's group of each node, numbered from 0; no other square estimator reads y); "series": the
    shared X (a forecaster's fit reads none) with y one POSITIVE, non-degenerate series of 12 observations, mean-reverting around 10.5 (not a line through 0: ARIMA(1,0,0) by maximum likelihood, the
    multiplicative Theta decomposition and ETS fit it; every value a multiple of 0.25, exact in float32).
    Lane AUDIT-CFIX: "class_y": the shared X with y the row's group as a float (0.0 x 6, 1.0 x 6), for an estimator
    whose fit reads a FLOAT y as class labels (SelectKBest's default f_classif, C41): on the shared y (the row
    number) every row is its own class, each class's variance is 0 and its degrees of freedom n - k are 0, so every
    F score is NaN and the selection ties; with two classes of six rows the F scores are finite."""
    rows, cols, group = 12, 3, 6
    shared = [float(g * 10) + float(((i + j) % 3) - 1) * 0.25 for g in range(2) for i in range(group)
              for j in range(cols)]
    base = [[0, 0, 1], [1, 0, 0], [0, 1, 0], [2, 1, 1], [1, 2, 0], [0, 1, 2]]
    counts = [float(v + 3 * g) for g in range(2) for row in base for v in row]
    common = {"rows": rows, "cols": cols, "y": [float(r) for r in range(rows)],
              "y_codes": [r // group for r in range(rows)], "classes": 2}
    series = [10.0, 11.25, 10.5, 9.75, 11.0, 11.5, 10.25, 9.5, 10.75, 11.25, 10.0, 10.75]
    # capi/tests/smoke_fam2e.h's SPD A with 0.5 for its 0.4 (lane w620b: every value exact in float32, so every
    # language's float32 of a fixture value is the same bits, the cross-language test's rule; still symmetric and
    # strictly diagonally dominant with a positive diagonal, so positive definite: det 44.75; a valid weighted graph)
    square = [4.0, 2.0, 0.5, 2.0, 5.0, 1.0, 0.5, 1.0, 3.0]
    return {"shared": dict(common, x=shared),
            "counts": dict(common, x=counts),
            "positive_y": dict(common, x=shared, y=[float(r) + 1.0 for r in range(rows)]),
            "one_feature": dict(common, cols=1, x=[shared[i * cols] for i in range(rows)]),
            # lane sfix-geo: y is the codes as floats, group labels numbered from 0 (PAGA's fit reads its float y as
            # each node's group, never re-coded: 1, 2, 3 made 4 groups on 3 nodes and its fit was refused, "group
            # labels must be numbered from 0", neighbors/graph_fit_run.mojo `paga_run`); no other square estimator
            # reads y
            "square": {"rows": 3, "cols": 3, "x": square, "y": [0.0, 0.0, 1.0], "y_codes": [0, 0, 1], "classes": 2},
            "series": dict(common, x=shared, y=series),
            "class_y": dict(common, x=shared, y=[float(r // group) for r in range(rows)]),
            # W2-GEN: audit-p3-n-geo S-D: the shared X's first two columns with the shared y (the two-dimensional
            # kriging classes' C refit: X holds the x and y coordinates)
            "two_features": dict(common, cols=2, x=[shared[i * cols + j] for i in range(rows) for j in range(2)]),
            # audit-p3-n-nlme S1: NONMEM records (ID, TIME) of five subjects at times 0, 1, 2, 4, 8; DV a
            # one-compartment decline (a dose record's DV is not read); the dose column AMT is NonlinearMixedEffects'
            # conformance_fit keyword (decision (u): one mechanism for what a fit needs beside the fixture)
            "records": {"rows": 25, "cols": 2,
                        "x": [v for s in range(5) for t in (0.0, 1.0, 2.0, 4.0, 8.0) for v in (float(s + 1), t)],
                        "y": [0.0 if t == 0.0 else round(5.0 * (0.9 + 0.05 * s) * 2.718281828459045 ** (-0.1 * t), 4)
                              for s in range(5) for t in (0.0, 1.0, 2.0, 4.0, 8.0)],
                        "y_codes": [0] * 25, "classes": 2},
            # audit-p3-n-prophet X4: the series with its time column (0, 1, ..., days as float64 numbers)
            "series_times": dict(common, cols=1, x=[float(r) for r in range(rows)], y=series),
            # audit-p3-n-seqss S3: symbols 0, 1, 2 in two regimes (the first group mostly 0 / 1, the second 1 / 2), so a
            # two-state CategoricalHMM sees two emission patterns
            "symbols": dict(common, cols=1, x=[0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 2.0, 1.0, 2.0, 2.0, 1.0, 2.0]),
            # lane VERIFY-COVER: twelve subjects, one (start, stop] interval each: start 0, stop the row number + 1, the
            # event on three rows of four, one covariate in steps of 0.5 that does not separate the events (a finite
            # Cox fit); columns start, stop, event, covariate (CoxTimeVaryingFitter's conformance_fit names them)
            "intervals": dict(common, cols=4, x=[v for r in range(rows) for v in (
                0.0, float(r + 1), 0.0 if r % 4 == 3 else 1.0, float((r * 5) % 7) * 0.5 - 1.5)]),
            # lane VERIFY-COVER: the batch (rows in threes: 0, 0, 0, 1, 1, 1, ...) then the shared X, its last column
            # shifted by half the batch (ComBat removes the shift; batch_col 0)
            "batches": dict(common, cols=4, x=[v for r in range(rows) for v in (
                float((r // 3) % 2), shared[r * cols], shared[r * cols + 1],
                shared[r * cols + 2] + 0.5 * float((r // 3) % 2))]),
            # lane VERIFY-COVER: the shared X's 36 values as three rows of twelve (a field of nlat 3 x nlon 4 a row, or
            # twelve float32 (re, im) words of coefficients); y and the codes of three rows
            "fields": {"rows": 3, "cols": 12, "x": list(shared), "y": [0.0, 1.0, 2.0], "y_codes": [0, 0, 1],
                       "classes": 2},
            # lane wire-core3 (contract B7 / A6, codes 14-16 of FIXTURES: gen_verify_table.py refused the table while
            # FIXTURES named them and no data existed): "text" the 44 UTF-8 bytes of the two documents as values (one
            # row) and their lengths as y (the core hands x as MEMBER_U8 1 x 44 and y as MEMBER_I64 2 x 1);
            # "sequence_d8" / "sequence_d32" B x L rows of d_model columns of nn3's ramp (multiples of 1/256, exact in
            # float32), which the core hands as B x L*d with L steps (core/core_verify.mojo `_fixture_forms`)
            "text": {"rows": 1, "cols": 44,
                     "x": [float(b) for b in ("the cat sat on the mat" + "the dog sat on the log").encode("utf-8")],
                     "y": [22.0, 22.0], "y_codes": [0, 1], "classes": 2},
            "sequence_d8": {"rows": 12, "cols": 8, "x": [float((k * 37) % 17 - 8) / 256.0 for k in range(12 * 8)],
                            "y": [float(r) for r in range(12)], "y_codes": [r // 6 for r in range(12)], "classes": 2},
            "sequence_d32": {"rows": 5, "cols": 32, "x": [float((k * 37) % 17 - 8) / 256.0 for k in range(5 * 32)],
                             "y": [float(r) for r in range(5)], "y_codes": [0, 0, 0, 1, 1], "classes": 2}}


CONSTRUCT_KINDS = ("int", "float", "bool", "str", "None", "numbers", "integers", "array")


def _construct_kind(p, value):
    """The C value kind of a conformance_construct value for param `p` (CONSTRUCT_KINDS: a JSON list of numbers is a
    NUMBERS tuple for a tuple / list param, an ARRAY vector for an array one; a list of equal-length lists of numbers
    an ARRAY matrix), or None when the param's value types do not take it."""
    parts = set(str(p.get("value", "")).split("|"))
    if value is None:
        return "None" if "None" in parts else None
    if (isinstance(value, dict) and set(value) == {"bytes"} and p.get("bytes") is True
            and isinstance(value["bytes"], list)
            and all(isinstance(x, str) and re.match(r"^([0-9a-f]{2})*$", x) for x in value["bytes"])):
        # lane integ2 (lm1b W-V1): a BYTES value {"bytes": [hex texts]} (byte strings with NUL) on a "bytes" param
        return "bytes"
    if (isinstance(value, dict) and set(value) == {"integers"} and isinstance(value["integers"], list)
            and value["integers"] and all(isinstance(x, int) and not isinstance(x, bool) for x in value["integers"])):
        # lane fix-neural (smoke 2afcec3334): an INTEGERS tuple {"integers": [ints]} (C MOJOLEARN_VALUE_INTEGERS: the
        # exact int64 elements), told apart from a float NUMBERS tuple as Python tells (3, 1) from (3.0, 1.0):
        # Sequential's input_shape and UNet3d's size refuse a float tuple (autograd/sequential_admit.mojo `_items`);
        # the verify table builds it (gen_verify_table.py construct_value_lines); the C smoke cases have no form for it
        return "integers" if parts & {"tuple", "list"} else None
    if isinstance(value, bool):
        return "bool" if "bool" in parts else None
    if isinstance(value, int):
        return "int" if "int" in parts else ("float" if "float" in parts else None)
    if isinstance(value, float):
        return "float" if "float" in parts else None
    if isinstance(value, str):
        return "str" if "str" in parts else None
    if isinstance(value, list) and not value:
        # merge of lane fault-arms (2026-12-09): an EMPTY list (TrainedBpeVocabulary merges=[] of a byte-level
        # vocabulary: no merges made) is an empty NUMBERS tuple for a tuple / list param, an empty ARRAY for an array
        # one; the verify table writes it as List[Float64]() (tools/ops/gen_verify_table.py construct_value_lines)
        if parts & {"tuple", "list"}:
            return "numbers"
        return "array" if "array" in parts else None
    if isinstance(value, list) and value and all(_is_num(v) for v in value):
        if parts & {"tuple", "list"}:
            return "numbers"
        return "array" if "array" in parts else None
    if (isinstance(value, list) and value and all(isinstance(r, list) and r and all(_is_num(v) for v in r)
                                                  for r in value) and len({len(r) for r in value}) == 1):
        return "array" if "array" in parts else None
    # genfix (round 3): a list of texts is a TEXTS value (BatchSource inputs=('steps', 'lengths')), a dict of text
    # keys to numbers / texts / None a DICT value (keys, numbers with NaN for a None or a text, texts per key); the
    # verify table builds both
    # (tools/ops/gen_verify_table.py construct_value_lines); the C smoke cases have no form for them
    if (isinstance(value, dict) and set(value) == {"numeric_dict"} and isinstance(value["numeric_dict"], list)
            and value["numeric_dict"]
            and all(isinstance(kv, list) and len(kv) == 2 and all(_is_num(x) and not isinstance(x, bool) for x in kv)
                    for kv in value["numeric_dict"])):
        # lane nested-meta (2026-12-09): a DICT of NUMERIC keys {"numeric_dict": [[key, value], ...]} (a
        # class_weight {0: 5.0, 1: 1.0}; a JSON object's keys are texts, which name no class code): the C
        # MOJOLEARN_VALUE_DICT form with numeric keys (numbers = the keys then the values), built by the verify table
        # (tools/ops/gen_verify_table.py construct_value_lines); verify lanes only
        return "numeric_dict" if "dict" in parts else None
    if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
        return "texts" if parts & {"tuple", "list"} else None
    if (isinstance(value, dict) and value and all(isinstance(k, str) for k in value)
            and all(v is None or isinstance(v, str) or (_is_num(v) and not isinstance(v, bool)) for v in value.values())):
        return "dict" if "dict" in parts else None
    # lane w1088: a dict that holds lists of numbers too (a longrope rope_scaling) is a TREE value, as every adapter sends
    # it; the verify table builds it (tools/ops/gen_verify_table.py `tree_value_nodes`); no form in the C smoke cases
    if (isinstance(value, dict) and value and all(isinstance(k, str) for k in value)
            and all(v is None or isinstance(v, str) or _is_num(v)
                    or (isinstance(v, list) and v and all(_is_num(x) and not isinstance(x, bool) for x in v))
                    for v in value.values())):
        return "tree" if "dict" in parts else None
    # lane trees-multi2: a list of dicts of numbers (a multi-output tree classifier's class_weight, one dict per
    # output) is a TREE value; the verify table builds it (tools/ops/gen_verify_table.py construct_value_lines "tree");
    # the C smoke cases have no form for it
    if (isinstance(value, list) and value and all(isinstance(d, dict) and d for d in value)
            and all(_is_num(v) and not isinstance(v, bool) for d in value for v in d.values())):
        return "tree" if "list" in parts else None
    # lane w509b (2026-12-20): a list of entries, each a nonempty list of texts, ints and lists of ints, is a TREE value
    # too: ColumnTransformer's transformers [[name, 'passthrough' | 'drop', [column, ...]], ...] as a caller's language
    # holds them (core/meta_make_names.mojo `meta_columns_value` reads that TREE); the verify table builds it
    # (tools/ops/gen_verify_table.py construct_value_lines "tree", `tree_value_nodes`); the C smoke cases have no form
    if isinstance(value, list) and value and all(isinstance(r, list) and r and all(_tree_entry_item(x) for x in r)
                                                 for r in value):
        return "tree" if "list" in parts else None
    return None


def _tree_entry_item(x):
    """One item of a TREE entry (`_construct_kind`): a text, an int, or a list of ints (never a bool). An empty list is one:
    a ColumnTransformer entry that selects no column."""
    if isinstance(x, bool):
        return False
    if isinstance(x, (str, int)):
        return True
    return isinstance(x, list) and all(isinstance(j, int) and not isinstance(j, bool) for j in x)


def check_conformance_construct(e, where):
    """C29 (lane cfix-shared): `conformance_construct` is {param: value}: each a constructor parameter of the
    estimator (not its device or numeric_mode: the column cases give those), its value one the parameter's value
    types take (`_construct_kind`), at most CONSTRUCT_MAX of them."""
    cc = e["conformance_construct"]
    w = where + " conformance_construct"
    if not isinstance(cc, dict) or not cc:
        problem(w, "is a nonempty {param: value} (C29)")
        return
    if len(cc) > CONSTRUCT_MAX:
        problem(w, "gives %d values; at most %d" % (len(cc), CONSTRUCT_MAX))
    by_name = {p.get("name"): p for p in e["params"] if isinstance(p, dict)}
    for name, value in cc.items():
        p = by_name.get(name)
        if p is None:
            problem(w, "names %r, not a parameter of %s" % (name, e.get("name")))
            continue
        if p.get("type") in ("device", "mode"):
            problem(w, "names the %s parameter %r: the column cases give it (C28, C29)" % (p["type"], name))
            continue
        if _construct_kind(p, value) is None:
            problem(w, "%s = %r is not one of its value types %r" % (name, value, p.get("value")))
        elif _construct_kind(p, value) in ("texts", "dict", "integers", "tree", "numeric_dict"):  # numeric_dict: nested-meta AUDIT C
            # (genfix round 3: the C smoke's case arrays (conformance_reader.h cr_construct_values) carry no TEXTS /
            # DICT value: give it in
            # conformance_verify's "construct", which the verify table builds)
            problem(w, "%s: a %s value has no C smoke case form; give it in conformance_verify" % (
                name, _construct_kind(p, value)))


#: lane SFIX-CORE: the fit forms an estimator may name in conformance_fit "form" (audit-p3-n-surv SN-CONF): "y_column"
#: no X, y the fixture's float y as rows x 1 (one value per subject: KaplanMeierFitter); "y_pairs" X and y rows x 2
#: float32 (the fixture's code, its y) (RandomSurvivalForest's (event, time)); lane SFIX-BIO: "epochs" the fixture's X
#: of rank 3 as n epochs of one channel x cols times (SPoC: a covariance per epoch needs two or more samples).
#: Every other form is read from the fit method's inputs (`fit_cases`).
CONFORMANCE_FIT_FORMS = ("y_column", "y_pairs", "epochs")


def _fit_method(e):
    return next((m for m in e.get("methods", []) if isinstance(m, dict) and m.get("name") == "fit"), None)


def check_conformance_fit(e, where):
    """THE ESTIMATOR'S CONFORMANCE FIT (lane SFIX-CORE; audit-p3-n-surv SN-CONF): `conformance_fit` is {"keywords":
    {name: value}, "form": word}, both optional, at least one given. Each keyword is a param of the estimator's fit
    method, its value one the param's value types take (`_construct_kind`: a number, a bool, a text, a list of
    numbers for a list / tuple / array keyword), at most CONSTRUCT_MAX of them; "form" one of CONFORMANCE_FIT_FORMS.
    Every generic case's fit (the refusal case at its fit stage, the unknown keyword, the labels / targets fits, the
    digest's fixture fit) passes these keywords, so an estimator whose fit REQUIRES a keyword (OrderedRMSE's
    permutation) is replayed, never skipped."""
    cf = e["conformance_fit"]
    w = where + " conformance_fit"
    if not isinstance(cf, dict) or not cf or not set(cf) <= {"keywords", "form"}:
        problem(w, "is {\"keywords\": {name: value}, \"form\": %s}, at least one of them" % " | ".join(
            CONFORMANCE_FIT_FORMS))
        return
    if "form" in cf and cf["form"] not in CONFORMANCE_FIT_FORMS:
        problem(w, "form %r is not one of %s" % (cf["form"], " | ".join(CONFORMANCE_FIT_FORMS)))
    if cf.get("form") == "epochs":
        fit_x = [s for s in ((_fit_method(e) or {}).get("inputs") or []) if isinstance(s, str) and s.startswith("X:")]
        if not fit_x or fit_x[0].split("[", 1)[-1].count(",") != 2:
            problem(w, "form 'epochs' reads X of rank 3; %s.fit takes no rank-3 X" % e.get("name"))
    keywords = cf.get("keywords", {})
    if not isinstance(keywords, dict) or ("keywords" in cf and not keywords):
        problem(w, "keywords is a nonempty {name: value}")
        return
    if len(keywords) > CONSTRUCT_MAX:
        problem(w, "gives %d keywords; at most %d" % (len(keywords), CONSTRUCT_MAX))
    fit = _fit_method(e)
    if fit is None and keywords:
        problem(w, "gives fit keywords, but %s has no fit method" % e.get("name"))
        return
    by_name = {q.get("name"): q for q in (fit or {}).get("params", []) if isinstance(q, dict)}
    for name, value in keywords.items():
        q = by_name.get(name)
        if q is None:
            problem(w, "names %r, not a keyword of %s.fit" % (name, e.get("name")))
            continue
        if _construct_kind(q, value) is None:
            problem(w, "%s = %r is not one of its value types %r" % (name, value, q.get("value")))
        elif _construct_kind(q, value) in ("texts", "dict", "integers", "tree", "numeric_dict"):  # numeric_dict: nested-meta AUDIT C
            # audit fix-neural (2026-12-09): the C smoke's fit keyword arrays (cr_construct_values)
            # carry no TEXTS / DICT / INTEGERS value either: refused here as conformance_construct refuses them, not a
            # KeyError in the C writer
            problem(w, "%s: a %s value has no C smoke case form; give it in conformance_verify" % (
                name, _construct_kind(q, value)))


def fit_keyword_values(e):
    """The estimator's conformance_fit keywords as the cases pass them (lane SFIX-CORE), in the JSON's order, in
    `construct_values`' form: [{"param", "kind", "value"} (+ "cols" for an ARRAY)]."""
    fit = _fit_method(e)
    by_name = {q["name"]: q for q in (fit or {}).get("params", [])}
    out = []
    for name, value in ((e.get("conformance_fit") or {}).get("keywords") or {}).items():
        kind = _construct_kind(by_name[name], value)
        item = {"param": name, "kind": kind, "value": value}
        if kind == "array":
            item["cols"] = len(value[0]) if isinstance(value[0], list) else 0
        out.append(item)
    return out


def construct_values(e):
    """The estimator's conformance_construct values as the cases pass them, in the JSON's order: [{"param", "kind"
    (CONSTRUCT_KINDS), "value"} (+ "cols" for an ARRAY: 0 a vector)]. (w470: an alias fixes no parameter, so none is
    left out.)"""
    by_name = {p["name"]: p for p in e["params"]}
    out = []
    for name, value in (e.get("conformance_construct") or {}).items():
        kind = _construct_kind(by_name[name], value)
        item = {"param": name, "kind": kind, "value": value}
        if kind == "array":
            item["cols"] = len(value[0]) if isinstance(value[0], list) else 0
        out.append(item)
    return out


def fixture():
    """The shared fixture (the conformance file's "fixture", as before C29)."""
    return fixtures()["shared"]


def nested_param(p):
    """A param the generic case cannot give: a nested FITTED estimator (type estimator_list, or estimator whose roles
    are not exactly ["spec"]: a GP kernel spec has a default and GPR keeps its case), or any required estimator."""
    if not isinstance(p, dict) or p.get("type") not in ("estimator", "estimator_list"):
        return False
    return p["type"] == "estimator_list" or p.get("roles") != ["spec"] or bool(p.get("required"))


def skip_reason(e):
    """Why the C path does not serve the estimator yet (C29: conformance skips it), or None."""
    if "c_pending" in e:
        return "c_pending"
    if not e["_routed"]:
        return "unrouted"
    if "conformance_skip" in e:
        # lane wire-gen2 (nn2a W8): stated by the schema (only "own_smoke": a lane smoke part covers the class)
        if e["conformance_skip"] != "own_smoke":
            raise SchemaError("%s: conformance_skip is \"own_smoke\"" % e.get("name"))
        return "own_smoke"
    given = set(e.get("conformance_construct") or {})
    missing = any(p.get("required") and p.get("name") not in given for p in e.get("params", []))
    if e.get("role") in NO_FIT_ROLES:
        # pass 3 (5.1): no fit to replay; made by name (with its conformance_construct values: LeavePOut's p),
        # passed as an ESTIMATOR value. Lane SFIX-CORE: a SPEC whose required value the generic case cannot give (a
        # kernel operand: Sum / Product's k1, k2; a dict: ParameterSampler's param_distributions) is its lane's own
        # smoke's (p3gp, p3split); the generic construction refused it in Python's TypeError words
        return "own_smoke" if missing else "spec"
    if any(nested_param(p) for p in e.get("params", [])):
        # pass 3 (lanes E1a SHARED NEED 2 / E1c SHARED NEED 3, one text serving both): a META made from nested
        # state handles (its smoke_p3*.h covers it)
        return "nested"
    fit = _fit_method(e)
    keywords = set(((e.get("conformance_fit") or {}).get("keywords") or {}))
    if (fit is None or missing
            or any(q.get("required") and q.get("name") not in keywords for q in fit.get("params", []))):
        # lane W1C-GEN: no fit to replay (HostGBDT, fitted at NEW from a saved model's fields), or a required value
        # neither conformance_construct nor conformance_fit gives (lane SFIX-CORE: ExperimentalTwoLevelFeatureFreq's
        # sources and OrderedRMSE.fit's permutation are given now, so both are replayed)
        return "own_smoke"
    return None


#: the skip kinds whose case is the whole skip (no refusal, keyword, digest or column case is generated): the two the
#: library refuses by name at NEW, a SPEC value (pass 3) that has no fit, a META made from nested handles, a case the
#: generic replay cannot run
WHOLE_SKIPS = ("c_pending", "unrouted", "spec", "nested", "own_smoke")


def admit_cases(e):
    """The ABI 6 cases of an estimator (lane CORE-ADMIT), replayed by every adapter:
    "unknown_keyword": a fit given the keyword `bogus` is refused with Python's words;
    "labels": true when its fit's y may be numeric labels; "targets": 2 when its fit's y has a target axis."""
    fit = next(m for m in e["methods"] if m["name"] == "fit")
    y = next((spec for spec in fit["inputs"] if spec.startswith("y:")), "")
    # the labelled case predicts the labels back and reads classes_: an estimator whose fit takes labels but that has
    # no predict (HighlyVariableGenes' batch labels, spec C32) has no such case (lane cfix-f GENERATOR NEEDS 1)
    predicts = any(m["name"] == "predict" and not m.get("c_pending") for m in e["methods"])
    # an inherited fit is named by the estimator, as the core's keyword view names it (core/member_schema_cache.mojo
    # `schema_method_view`, 2026-12-16: once its defining class, "_Croston.fit() got an unexpected keyword argument")
    owner = e["name"]
    # lane core9: a fit with its own unknown-keyword words ("unknown_text") refuses in them
    unknown = (fit["unknown_text"].replace("{key}", "bogus") if fit.get("unknown_text") and not arrays_text(fit)
               else "TypeError: %s.fit() got an unexpected keyword argument 'bogus'" % owner)
    return {"unknown_keyword": unknown,
            "labels": y.startswith("y:labels") and predicts, "targets": 2 if ",t]" in y else 0}


def core_text(path, name):
    """A one-line `comptime NAME: StaticString = "..."` refusal text of a core file (one source)."""
    found = re.search(r'^comptime %s: StaticString = "((?:[^"\\]|\\.)*)"$' % name, path.read_text(), re.M)
    if not found:
        raise SchemaError("%s has no one-line comptime %s: StaticString" % (path.relative_to(SRC), name))
    return found.group(1).replace('\\"', '"').replace("\\\\", "\\")


def column_cases(e):
    """The ABI 7 cases of an estimator (lane CAPI-DEVICES): "digest", "device" and "mode" (see the R template).
    "digest": True, the core's rule (lane M-DIGEST: every served estimator answers mojolearn_member_digest and
    mojolearn_member_training_digest with the core's one digest; spec C45's per-schema members are gone)."""
    out = {"digest": True}  # every served estimator has the core's one digest (lane M-DIGEST)
    device = next((p for p in e["params"] if p["type"] == "device"), None)
    if device is not None:
        out["device"] = {"param": device["name"], "stage": device["stage"],
                         "on_cpu": {"value": "gpu", "text": core_text(DEVICE_ROUTE, "DEVICE_GPU_ABSENT_TEXT")},
                         # lane dev-cpu (2026-12-09): device='cpu' on a GPU library is SERVED (its C entries forward
                         # to the CPU column's library beside it, core/column_forward.mojo): no refusal text; a runner
                         # constructs with it and expects success when libmojolearn_core is installed beside
                         "on_gpu": {"value": "cpu", "served": True, "text": ""}}
    mode = next((p for p in e["params"] if p["type"] == "mode"), None)
    if mode is not None:
        out["mode"] = {"param": mode["name"], "stage": mode["stage"],
                       # lane dev-cpu-audit (2026-12-09): numeric_mode='identical' on a fast library is SERVED (its C
                       # entries forward to this column's identical library beside it, core/column_forward.mojo): no
                       # refusal text; a runner constructs with it and expects success when that library is beside
                       "on_fast": {"value": "identical", "served": True, "text": ""}}
    return out


def conformance_entry(e):
    """One estimator's conformance cases. "skip" is a KIND word (SKIP_KINDS, lane cfix-shared; a replay reads the
    word or its code, never a text): c_pending / unrouted (the library refuses the estimator by name at NEW: that
    refusal is the whole case), or no_refusal (served: every case runs but the parameter refusal; "skip_note" says
    why). "construct": the conformance_construct values every construct of the cases passes (C29)."""
    skip = skip_reason(e)
    entry = {"name": e["name"], "fixture": e.get("fixture", "shared")}
    # lane VERIFY-COVER: the core verify's own lane of an estimator the generic case cannot run (`conformance_verify`,
    # resolved by `check_conformance_verify`), or the one sentence why it has none; read by tools/ops/gen_verify_table.py
    # only (every replay of the generic case reads `skip`, unchanged)
    if "_verify" in e:
        entry["verify"] = e["_verify"]
    if "_verify_none" in e:
        entry["verify_none"] = e["_verify_none"]
    if skip:
        entry["skip"] = skip
        if skip == "spec":
            # lane SFIX-CORE: a SPEC case is its construction by name: with its construct values (LeavePOut's p,
            # PredefinedSplit's test_fold); before, every SPEC was made with none and one with a required value was
            # refused in Python's TypeError words
            entry["construct"] = construct_values(e)
        return entry
    entry["construct"] = construct_values(e)
    # lane SFIX-CORE: the conformance fit (`check_conformance_fit`): every fit of the generic cases passes these
    # keywords, after the X-less PARTIAL_FIT method a fit needs first (conformance_before_fit)
    fit_keywords = fit_keyword_values(e)
    if fit_keywords:
        entry["fit_keywords"] = fit_keywords
    if "conformance_before_fit" in e:
        entry["before_fit"] = "PARTIAL_FIT"
        # lane core11 (thin9-g3 FOR cases / orchestrator 1): the stage's method by name (AutoARIMA: "search"), so a
        # language that calls methods by name runs it (the C smoke keeps running the op)
        entry["before_fit_method"] = e["conformance_before_fit"]
    try:
        refusal = refusal_case(e)
    except SchemaError:
        # No parameter of the estimator refuses a kind the generic case can state at any fit stage (every parameter
        # takes every kind, or reads under a condition): the refusal case has nothing to assert; the estimator is
        # served, so every other case runs (lanes cfix-d, cfix-e: it was skipped whole, and expected refused by name)
        refusal = None
        entry["skip"] = "no_refusal"
        entry["skip_note"] = ("no parameter refusal the generic conformance case can state; the family's own smoke "
                              "case covers its parameters")
    entry["construct_defaults"] = True
    if refusal is not None:
        entry["refusal"] = refusal
    entry.update(admit_cases(e))
    entry.update(column_cases(e))
    entry.update(fit_cases(e))
    # lane wire-gen2 (nn-scvi W8): a transformer whose every TRANSFORM-op method has a query (SCVI's
    # get_latent_representation ...) answers no plain X transform: a replay asks none (the member would refuse it)
    transforms = [m for m in e["methods"] if m.get("op") == "TRANSFORM" and "c_pending" not in m]
    if transforms and all(m.get("query") is not None for m in transforms):
        entry["plain_transform"] = False
    return entry


#: how a generic case hands its fixture to the fit (lane W1C-GEN, from audit-p3-m-prep SN8): "xy" the fixture's X and
#: y (every estimator before); "y_only" no X, y the fixture's codes (a label-only transformer: LabelEncoder,
#: LabelBinarizer: its fit inputs name no X); "label_counts" X one column of ONES, each row's label count, and y the
#: fixture's codes, one label a row (a ragged label input: MultiLabelBinarizer's "X:F32[n,1]" beside "y:labels[m]")
FIT_FORMS = {"xy": 0, "y_only": 1, "label_counts": 2,
             # lane SFIX-CORE (audit-p3-n-surv SN-CONF), named by an estimator's conformance_fit "form" only:
             # "y_column" no X, y the fixture's float y rows x 1; "y_pairs" the fixture's X, y rows x 2 float32
             # (each row's class code, its float y)
             "y_column": 3, "y_pairs": 4,
             # lane SFIX-BIO: "epochs" the fixture's X of rank 3 read as n epochs of ONE channel x cols time samples
             # (MOJOLEARN_X_STEPS(1); the generic X3 form is n x cols x 1). An epochs x channels x times estimator
             # whose fit takes a covariance of each epoch (SPoC: MNE's n / (n - 1) of an epoch's samples) needs
             # two or more samples an epoch; with one, MNE's fit divides by zero
             "epochs": 5}


def fit_cases(e):
    """The generic fit's form and column rule of a served estimator (lane W1C-GEN, the conformance rules lanes
    asked for): "fit_form" (FIT_FORMS, read from the fit method's inputs); "gpu_only": True when the estimator's
    devices exclude the CPU (IVFIndex: constructed on a CPU library, its fit refused there in Python's ImportError
    words, audit-p3-m-nbr 3), so a CPU column's replay expects the fit refused and runs nothing after it."""
    fit = next(m for m in e["methods"] if m["name"] == "fit")
    return {"fit_form": fit_form_of(e, fit), "gpu_only": "cpu" not in e["_devices"]}


def fit_form_of(e, fit):
    """The generic fit's form (FIT_FORMS word) of estimator `e` whose FIT method is `fit` (lane VERIFY-COVER: one
    reading for the generic case's fit and the core verify's lanes, ParticleFilter's `filter` among them)."""
    inputs = [manifest_input(s) for s in fit["inputs"]]
    by = {i["name"]: i for i in inputs}
    form = "xy"
    if "X" not in by and "y" in by and by["y"]["class_codes"]:
        form = "y_only"
    elif ("X" in by and "y" in by and by["X"]["shape"] == "[n,1]"
          and by["y"]["shape"].strip("[]").split(",")[0] != "n"):
        form = "label_counts"
    # lane SFIX-CORE: an estimator's conformance_fit "form" names a form its inputs alone do not say
    return (e.get("conformance_fit") or {}).get("form", form)


# ---- THE CORE VERIFY'S LANES OF THE ESTIMATORS THE GENERIC CASE CANNOT RUN (lane VERIFY-COVER, 2026-12-07)
#
# `conformance_verify` of an estimator (rule zero below) describes the core verify's lane for an estimator whose generic
# conformance case is a whole skip (a specification, a meta-estimator made from nested handles, a fit the fixture alone
# cannot give), so that every served estimator has a lane (core/core_verify.mojo; tools/ops/gen_verify_table.py reads
# the resolved form from capi/tests/conformance.d' E records' "verify"):
#
#   "make":      [{"estimator": Name (default: this one), "construct": {param: value} (default: its
#                conformance_construct), "refs": {param: REF}}]: states made first, in order (a nested estimator, a
#                specification); a REF names earlier makes: k (one handle), [k, ...] (an unnamed list) or
#                {"names": [...], "makes": [k, ...]} (a list of (name, estimator) pairs)
#   "estimator": the estimator the lane makes, fits and digests (default: this one; another: the estimator that reads
#                this specification, given it through "refs")
#   "construct": its values, over its own conformance_construct; "refs": its references to the makes
#   "grid":      [{"key", "values": [...], "dict": 0}]: a search's param_grid entries (mojolearn_estimator_grid)
#   "fixture":   a FIXTURES word (default: the lane estimator's)
#   "fit":       false: no fit (default: true when the lane estimator has a FIT method); "fit_keywords": {name: value}
#                (default: its conformance_fit keywords)
#   "call":      {"method", "keywords": {name: value}, "input": "none" | "x" | "xy"}: the lane digests this one call's
#                outputs instead of the fitted state (a no-fit lane must give one)
#   "none":      instead of all of the above: the one sentence why the core verify has no lane for it
VERIFY_KEYS = {"make", "estimator", "construct", "refs", "grid", "fixture", "fit", "fit_keywords", "call", "none", "note",
               # lane fixtures-fast: why the lane keeps an iteration count above the cost tool's budget (tool only)
               "cost_allow",
               # lane wire-gen (nn3 WIRING 5, nn1 W9; WIRE_WAVE1_CONTRACT.md A6 / G4): the lane's own state's C54
               # arrays filled by a rule, a param given the state output of a call on a make, the multi-call form
               "arrays", "refs_call", "calls",
               # lane wire-gen2: p1b2 W-VERIFY (a lane that runs on a GPU column only: IVFIndex's fit builds on a GPU),
               # nn2a W8 (the "calls" run BEFORE the fit: Sequential's layer methods and compile build the model the
               # fit trains; the digest is then the fitted state's)
               "gpu_only", "calls_first",
               # lane integ2 (nn1b W3): the core verify's light batch-shard fixture as the lane's path
               "shards",
               # genfix2 (leftovers2 W-LO6): the construct values are estimator X's own conformance_verify "construct"
               # (TrainedBpeVocabulary's 258 token bytes), so a lane need not repeat a large construct
               "construct_of",
               # lane wire5-gen (leftovers3 W-LO10): the loopback lane's peer ({estimator, method, construct, refs}:
               # core VerifyLane.peer / peer_method, core/core_verify.mojo `_run_with_peer`), the RESULT fields left
               # out of the digest (VerifyLane.skip_fields), the lane's own files written into its directory
               # ([{name, text}]: VerifyLane.file_names / file_texts; a tamper changes them)
               "peer", "skip_fields", "files",
               # lane verify-in-core (2026-12-08): the old Python verify's `model` part in the core: after the lane's
               # fit, the fitted state's model file is saved and loaded and the loaded state must answer the same
               # member digest (core VerifyLane.roundtrip, core/core_verify.mojo `_roundtrip_check`)
               "roundtrip",
               # lane verify-in-core: false opts a lane out of the batch part (core `_batch_check`); the words a
               # lane's run must be refused in (core `_refusal_digest`)
               "batch", "expect_refusal",
               # lane verify-in-core: the fit's sample weights (core VerifyLane.fit_weights)
               "sample_weight", "fit_partial",
               # lane verify-in-core round 2 (sub-lane P): more partial fits after the fit (VerifyLane.partial_fits),
               # set_params on the made state ({param: value}; VerifyLane.set_keys / set_values) before the fit or,
               # with set_params_after_fit, between two fits, and an expect_refusal that is the CPU column's only
               # ("refusal_column": "cpu"; VerifyLane.refusal_cpu_only). A fit keyword whose value is an array is the
               # fit's keyword array (VerifyLane.fit_block; `_fit_array_keywords`).
               "partial_fits", "set_params", "set_params_after_fit", "refusal_column",
               # lane core-asks (genfix6's open W-DG7 row distributed.sequential_source): {"batch_size": k}: the lane's
               # fit takes no X or y but `source`, a BatchSource the core verify makes on the lane fixture's ROWS written
               # as one-step records (core VerifyLane.source_batch, core/core_verify.mojo `_fixture_fit_source`,
               # core/verify_batch_shards.mojo `batch_source_rows_write`); the fit method must take a `source` param
               "fit_source",
               # lane verify-forms (2026-12-08; coverage round 4's "not covered"): {"method": a served FIT method
               # (fit_transform), "arrays": [case arrays {key: X | y, dtype, rows, cols | shape, data}], "dst": {"dtype",
               # "shape": [rows] | [rows, cols]} or "result" (no dst, the core sizes it; lane w484a) (given exactly when
               # the method has a fit_output)}: the lane's own state
               # fitted through that method on its own arrays (raw labels, a 2-D indicator, targets) instead of its
               # fixture, the fit output (else the fitted state) digested (core VerifyLane.fit_arrays / fit_dst_shape /
               # fit_dst_dtype, core/core_verify.mojo `_own_fit_digest`)
               "fit_output",
               # lane fault-arms (2026-12-09): the names whose get_params value (or "*": the parameter names) joins the
               # lane's digest (core VerifyLane.param_reads, core/verify_run.mojo `_params_digest`)
               "params",
               # lane doors-device (P1): true runs the whole lane inside a caller-held resident scope opened on its
               # thread with floor 0 (core VerifyLane.resident, core/resident_scope.mojo): its fit and call read their
               # inputs from the scope's device copies; paired by same_as with the lane's scope-less twin
               "resident"}
VERIFY_MAKE_KEYS = {"estimator", "construct", "refs",
                    # lane wire-gen (G4): a make's arrays filled by a rule, a make that is the state output of a call on
                    # an earlier make, a make fitted on the lane's fixture before it is handed on (p1b V1, p1a W3)
                    "arrays", "call_make", "fit",
                    # genfix2 (leftovers2 W-LO6): "construct_of" as the lane's; "function": the make is the STATE a
                    # FUNCTION answers (its public path; core VerifyMake.on_function, core/core_verify.mojo
                    # `_function_state`: lm_corpus.prepare's TokenizedCorpus), its "construct" the function's values and
                    # its "refs" its estimator values; "state": the schema class of that state (the class whose methods
                    # the lane's calls on the make run; the function's output says only "a handle")
                    "construct_of", "function", "state",
                    # lane coverage (2026-12-08, parity-large-a G07): a fitted make's own case arrays (the function
                    # lanes' make form: core VerifyMake.fit_arrays, core/core_verify.mojo `_makes` / `_make_fit_arrays`),
                    # for a fit the lane fixture cannot give (fingerprint rows: uint8)
                    "fit_arrays",
                    # audit w1073a: a nested search's param_grid entries, as the lane's "grid", and the explicit folds of
                    # a nested cv [[training rows, test rows], ...] through mojolearn_estimator_folds (core VerifyMake)
                    "grid", "folds"}
VERIFY_GRID_KEYS = {"key", "values", "dict"}
VERIFY_CALL_KEYS = {"method", "keywords", "input",
                    # lane wire-gen (nn3): after the call, the state given to this param is the lane's digest
                    "then_digest"}
#: audit w530-t17a: a lane's (or rider's) "call" whose method is "attribute:<name>" reads that fitted attribute through
#: mojolearn_estimator_attribute and digests it (core/verify_run.mojo VERIFY_ATTRIBUTE_CALL, the same word)
VERIFY_ATTRIBUTE_CALL = "attribute:"
#: lane w1076: a call among a test's calls whose method is "get_params:<name>" reads get_params()[name], a parameter that is a
#: number, of the state as it stands there (core/verify_run.mojo VERIFY_PARAM_CALL, the same word)
VERIFY_PARAM_CALL = "get_params:"
#: lane w1350: the one value of a make call, {"key": "*params", "ref": "lane" | "make:<k>"}, that constructs the class from that
#: state's get_params() (core/verify_run.mojo VERIFY_PARAMS_OF, the same word)
VERIFY_PARAMS_OF = "*params"
#: nn3's fill rules of a method's C54 arrays (core/verify_types.mojo VERIFY_FILL_*; G4)
VERIFY_FILLS = ("nn3_ramp",)
#: the keys of one call of the multi-call form (nn1 W9, G4)
VERIFY_CALLS_KEYS = {"on", "method", "values", "arrays", "as", "digest", "keywords", "note",
                     # audit deleted-doors-audit: the call's array keys travel as the caller's names
                     # (tools/ops/gen_verify_table.py calls_lines; core VerifyCall.named_arrays)
                     "named_arrays",
                     # genfix3 (core-verify-commands W-VC2): true on the ONE call whose first float32 word the tamper
                     # moves (core VerifyCall.tamper; core/core_verify.mojo `_calls_digest`)
                     "tamper",
                     # lane parity-wiring (lane coverage W2): the call's extra products kept by name
                     # (tools/ops/gen_verify_table.py `calls_lines` keep_picks)
                     "also",
                     # lane verify-in-core round 2 (sub-lane P): true keeps the call's INOUT arrays as RESULT fields
                     # (core VerifyCall.keep_inout: zero_grad's buffer); lane w1415: in a function call every array as the
                     # call left it, a field of its key (ndimage's output=). Also new in this round, in the existing keys: a
                     # value {"key", "refs": ["make:<k>", ...]} (a LIST of made states: Sequential.parallel's branches)
                     # and an array {"key", "ref": "$name", "field": a RESULT field | "*"} (an earlier call's output
                     # array: core VerifyCall.array_ref_calls / array_ref_fields)
                     "inout",
                     # lane verify-in-core round 3 (sub-lane P3): instead of "method", "function": a public function's
                     # path (core VerifyCall.function: lowbit.pack between a block's calls), or "make": a schema class
                     # constructed AFTER the calls before it, its "keywords" / "values" its construction's (core
                     # VerifyCall.make: a make naming an earlier call's product: a saved Program's path, a load-training
                     # state, a ParamGroup over tensors the lane's calls made). Also new: several calls may say
                     # "digest": true (their digests chained in call order), a "*" ref array whose key ends with "."
                     # prefixes the field names, an "also" pick "field:<name>#<i>" (the field's i-th integer word) and a
                     # CSR case array {"key", "dtype": F32 | F64, "csr": {"rows", "cols", "data", "indices", "indptr"},
                     # "index": I32 | I64}
                     "function", "make",
                     # lane fault-arms (2026-12-09), in the existing "values": {"key", "ref": "lane"} the lane's OWN
                     # state as an estimator value (core VERIFY_REF_LANE: a BatchSource lane's source to a make's
                     # Program.fit / save_training / Session.load_training), and {"key", "json_dict": "$name", "field",
                     # "remap": {member: "$name"}} a DICT from an earlier call's JSON object (core
                     # VerifyCall.json_dict_keys: Session.optimizer_state's answer, its buffer ids remapped to tensors
                     # of another session, to Session.load_optimizer_state)
                     # a make call's "fit": the FIT method of its class run on the lane's fixture right after the
                     # construction (core VerifyCall.make_fit: an MCMC's run over a UserModel the calls saved)
                     "fit",
                     # lane onnx-ext (2026-12-11): instead of "method", "load": a "{verify_dir}" file an earlier call
                     # wrote, loaded by the C library's model load as schema class "class" (core VerifyCall.load_path /
                     # load_as, core/verify_run.mojo `_load_call`); its "as" names the loaded state for later calls
                     "load", "class",
                     # lane w703e (2026-12-22): "refusal": "<words>": this call must be refused in words holding the
                     # text and the lane goes on (core VerifyCall.refusal, core/verify_run.mojo `_lane_call`): what a
                     # refusal leaves of a state, read by the calls after it. No "as", "also", "digest", "tamper" or
                     # "inout" beside it; a lane that ENDS in its refusal says "expect_refusal" instead. Either may state the
                     # refusal by what it IS (lane w1212): words that begin "@error: " are the whole identity line the C
                     # interface answers, "@error: NOT_FITTED @operation: Ridge.predict", its fields in the order
                     # error, operation, argument, supported, one with nothing to say left out (core/verify_error.mojo)
                     "refusal",
                     # lane w1031 (2026-12-29): "expect": this method or function call's OWN stated outputs, each by name
                     # (`lane_expect_oracles`), judged on its RESULT fields whether or not the lane digests it, and
                     # beside a state it makes (core VerifyLane.expect_calls; tools/ops/gen_verify_table.py
                     # `own_call_lines`): Session.load_control's kind, limit, optimizer and seed beside its programs. The
                     # lane's own "expect" stays the first digested call's that makes no state
                     "expect"}
# (lane wire5-gen, leftovers3 W-LO10: genfix2's "before_make" call key is GONE: core VerifyCall.before_make and
# `_calls_before` were removed by leftovers3; the one mechanism is the lane's own "files", which a tamper changes)


#: lane verify-in-core round 2 (sub-lane P): the rules of a GENERATED case array {"key", "dtype": F32 | F64, "shape",
#: "gen": rule, "k"?} (tools/ops/gen_verify_table.py `generated_values` writes its values once, integer arithmetic
#: only, so its bytes are the same on every machine): wide and boundary fixtures larger than a literal may be
#:   hash      a pseudo-random grid in [-1, 1) (multiples of 1/512)      ramp      lane NN3's ramp
#:   spectrum  a symmetric n x n matrix Q diag(1..n) Q (Q a Householder reflection): a separated spectrum
#:   repeated  as spectrum with eigenvalues in blocks of four equal ones  coupled   rows x cols, columns in coupled pairs
#:   twins     columns in EQUAL pairs (a singular covariance)
#:   breaker   hash with the last column a copy of the first, except row 0 (0 but 0.5 in the last column): only the
#:             subsets holding row 0 have full rank (the MinCovDet wide C-step lane; audit w483a)
#:   ties      values from four levels      dupes  rows repeated in pairs      negative  every value below -1
#:   denormal  float32 subnormal values     mod    integers i % k (labels, group ids), "k" given
#:   superdiag k on the first superdiagonal (j == i + 1), 0 elsewhere: k N for the nilpotent shift N, whose exponential
#:             is known by hand (exp(k N)[i, i + d] = k^d / d!), "k" given (lane w649: linalg.expm's wide route)
#:   flat      hash with the last column 0: a singular covariance of one null direction (lane w942)
#:   loading   2 m x m: a near-diagonal matrix of separated entries over an eighth of hash, then its negative: factor
#:             loadings near a simple structure, whose rotation settles in a few steps (lane w942)
#:   impulse   k - 1 at every k-th value, -1 between, "k" given: a season of k that sums to 0 (lane w1088a)
#:   constant  k everywhere, "k" given: the diagonal of a multiple of the identity (lane w1092c)
VERIFY_GEN_RULES = ("hash", "ramp", "spectrum", "repeated", "coupled", "twins", "breaker", "ties", "dupes", "negative",
                    "denormal", "mod", "superdiag", "flat", "loading", "impulse", "constant")


def _case_array_ok(a, keys=None, text=True, parts=False):
    """A case array of a lane (the data form {key, dtype, rows, cols | shape, data}), or (lane verify-in-core round 2)
    its GENERATED form {key, dtype, shape, gen: VERIFY_GEN_RULES word, k} or its RAW-WORD form {key, dtype: F32 | F64,
    shape, bits: [unsigned words]} (NaN and infinity payloads), or a fixture column {key, from: x | y | codes, shape?}.
    `keys`: the keys it may have (None: any); `text`: whether a TEXT array is allowed. `parts` (lane w484a): whether a
    CSR array may ask the parts form ("parts": true, core VERIFY_ARRAY_CSR_PARTS: a fit-output lane's declared keyword array)."""
    if not isinstance(a, dict) or (keys is not None and a.get("key") not in keys):
        return False
    if "from" in a:
        return a["from"] in ("x", "y", "codes") and set(a) <= {"key", "from", "shape"}
    if "csr" in a:
        # lane verify-in-core round 3 (sub-lane P3): a SPARSE CSR array (core VERIFY_ARRAY_CSR): rows + 1 ascending row
        # pointers from 0 to nnz, nnz values and nnz column indices below cols
        s = a["csr"]
        if set(a) - ({"key", "dtype", "csr", "index", "parts"} if parts else {"key", "dtype", "csr", "index"}) \
                or a.get("parts", True) is not True or a.get("dtype") not in ("F32", "F64") \
                or a.get("index", "I64") not in ("I32", "I64") or not isinstance(s, dict) \
                or set(s) != {"rows", "cols", "data", "indices", "indptr"}:
            return False
        rows, cols, data, idx, ptr = s["rows"], s["cols"], s["data"], s["indices"], s["indptr"]
        return (_is_int(rows) and _is_int(cols) and rows > 0 and cols > 0 and isinstance(data, list)
                and isinstance(idx, list) and isinstance(ptr, list) and len(ptr) == rows + 1 and ptr[0] == 0
                and all(_is_int(p) for p in ptr) and all(ptr[i] <= ptr[i + 1] for i in range(rows))
                and ptr[-1] == len(data) == len(idx) and all(_is_int(j) and 0 <= j < cols for j in idx)
                and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in data))
    if a.get("dtype") not in DTYPE_CODES or (not text and a.get("dtype") in ("TEXT", "text")):
        return False
    if "gen" in a:
        return (a["gen"] in VERIFY_GEN_RULES and isinstance(a.get("shape"), list) and 1 <= len(a["shape"]) <= 8
                and all(_is_int(e) and e > 0 for e in a["shape"]) and set(a) <= {"key", "dtype", "shape", "gen", "k"}
                and (a["gen"] not in ("mod", "superdiag", "impulse", "constant") or (_is_int(a.get("k")) and a["k"] > 0)))
    if "bits" in a:
        return (a.get("dtype") in ("F32", "F64") and isinstance(a.get("shape"), list) and isinstance(a["bits"], list)
                and all(_is_int(w) and w >= 0 for w in a["bits"]) and set(a) <= {"key", "dtype", "shape", "bits"})
    return isinstance(a.get("data"), list) and ("shape" in a or "rows" in a)


def call_array_refusal(a):
    """Why one array of a lane's call ("calls" / "after") is of no form the verify table writes, in words, or None. The
    one check of this generator's `_verify_calls` (a problem naming the test) and tools/ops/gen_verify_table.py
    `calls_lines` (a TableError). The forms: an array filled by the ramp ({"key" or "name", "shape", "fill": "ramp"}); the
    light array {"name", "dtype", "shape", "values"}, exactly those; and, under "key", an earlier call's field ("ref",
    "field"), "absent", a fixture column ("from"), "csr", or a "dtype" with "data" and its "shape" or "rows", or with
    "gen" or "bits" and its "shape". The numbers of "values" and "data" are the same: a BF16 array's are its raw 16-bit
    words (16256 is 1.0), every other dtype's its elements."""
    if not isinstance(a, dict):
        return "a call's array is an object"
    if a.get("fill") == "ramp":
        return None
    if "key" not in a:
        if set(a) == {"name", "dtype", "shape", "values"} and isinstance(a["shape"], list) \
                and isinstance(a["values"], list):
            return None
        return ("array %r: an array given by \"name\" is {\"name\", \"dtype\", \"shape\", \"values\"} (or \"fill\": "
                "\"ramp\" over its \"shape\"); one with \"data\" says \"key\"" % (a.get("name"),))
    if "ref" in a:
        return None if isinstance(a.get("field"), str) else (
            "array %r: a ref array names the \"field\" of the earlier call" % (a["key"],))
    if "absent" in a or "from" in a or "csr" in a:
        return None  # (their own checks say what these hold)
    if "dtype" in a and ((isinstance(a.get("data"), list) and ("shape" in a or "rows" in a))
                         or (("gen" in a or "bits" in a) and isinstance(a.get("shape"), list))):
        return None
    return ("array %r: an array given by \"key\" is {\"key\", \"dtype\", \"shape\" or \"rows\" / \"cols\", \"data\"} (or "
            "\"gen\" / \"bits\" with its \"shape\")" % (a["key"],))


#: lane verify-in-core round 2 (sub-lane P): the safetensors weight rules of a lane's generated checkpoint file
#: (tools/ops/gen_verify_table.py `safetensors_bytes`): "p3lm3" capi/tests/smoke_p3lm3.h's integer-arithmetic weights
#: (a rank-1 tensor 1.0, element k of tensor t ((k * 7 + t * 3) % 13 - 6) / 16), "ramp" lane NN3's ramp, "zero" every
#: weight +0.0 (lane w692, 2026-12-23: the judged causal-LM tests, whose answers need no forward worked by hand)
VERIFY_SAFETENSORS_RULES = ("p3lm3", "ramp", "zero")
#: the ONNX value types an "onnx" file's initializers and graph inputs may name (onnx.proto3 TensorProto.DataType)
VERIFY_ONNX_TYPES = {"F32": 1, "I64": 7, "I32": 6, "U8": 2, "BOOL": 9, "F64": 11}


#: lane w526 (2026-12-21): THE MODEL CATALOG, whose entries' "package" objects pin the model files the package ships in
#: its models directory (python_capi/mojolearn_capi/models/: MNIST-12, MobileNet V3 Small, BERT-Tiny); written by hand
#: and by tools/ops/prepare_verify_models.py, embedded in the core by tools/ops/embed_model_catalog.py
MODEL_CATALOG = SRC / "transformer" / "model_catalog.json"
#: where the packaged model files sit in the repository (the Python package's models directory; every other package
#: carries the same files: tools/ops/capi_wheel.py PACKAGE_DATA, tools/ops/native_archive.py)
PACKAGED_MODELS_DIR = REPO / "python_capi" / "mojolearn_capi" / "models"


def catalog_package(name):
    """lane w526: the "package" object {"file", "sha256", ...} of catalog model `name` (MODEL_CATALOG), or None when
    the catalog has no such model or it ships no file. The one reader of the pins for the verify table: the verify
    file form "catalog" (`_verify_file_ok`, tools/ops/gen_verify_table.py `files_lines`); the pins are written by
    tools/ops/prepare_verify_models.py."""
    try:
        doc = json.loads(MODEL_CATALOG.read_text())
    except (OSError, ValueError):
        return None
    for m in doc.get("models", []):
        if isinstance(m, dict) and m.get("name") == name and isinstance(m.get("package"), dict):
            return m["package"]
    return None


def _verify_file_ok(f):
    """One file of a lane's "files" (core VerifyLane.file_names / file_texts / file_binary / file_tamper): its name in
    the lane's directory (one sub-directory level: a checkpoint directory a loader reads whole; or, lane w1211, two, a file
    of the first one listed before it: core/verify_run.mojo `_lane_files` makes one directory a file) and ONE form: "text";
    or, binary, "hex" (its bytes), "source" (a repository file, embedded by gen_verify_table.py, at most 256 KiB),
    "safetensors" {"tensors": [[name, [extents]], ...], "rule": VERIFY_SAFETENSORS_RULES word} (a tensor with a third
    item, its values row by row, holds those; the rule makes the others) or "onnx" {"inputs":
    [[name, type, [dims]]], "outputs": [[name, type, [dims]]], "initializers": [[name, type, [dims], "ramp" | [values]]],
    "nodes": [[op, [inputs], [outputs], {attr: int | float | [ints] | text}]], "opset": int}; "tamper_at" the byte a
    file's tamper moves (default: the first data byte of a generated file, none for hex / source; a text file with
    it, a digit that keeps the file parsing; -1: this file takes no tamper, the lane's marked call does).
    Lane w526: or "catalog", a catalog model's name: a model file the PACKAGE ships (core VerifyLane.package_files /
    package_sha256), never embedded and never written to the lane's directory: its "name" is the catalog entry's
    package file, which the lane's values name "{models_dir}/<name>", and the entry pins its SHA-256 (64 hex digits;
    tools/ops/prepare_verify_models.py writes the pin and the file). No "tamper_at": the lane's marked call takes it."""
    if not isinstance(f, dict) or not isinstance(f.get("name"), str):
        return False
    if not re.match(r"^[A-Za-z0-9_.-]+(/[A-Za-z0-9_.-]+){0,2}$", f["name"]) or ".." in f["name"]:
        return False
    if "catalog" in f:
        pkg = catalog_package(f["catalog"]) if isinstance(f["catalog"], str) else None
        return (set(f) == {"name", "catalog"} and pkg is not None and pkg.get("file") == f["name"]
                and isinstance(pkg.get("sha256"), str) and re.match(r"^[0-9a-f]{64}$", pkg["sha256"]) is not None)
    forms = [k for k in ("text", "hex", "source", "safetensors", "onnx") if k in f]
    if len(forms) != 1 or set(f) - {"name", forms[0], "tamper_at"}:
        return False
    if "tamper_at" in f and (not _is_int(f["tamper_at"]) or f["tamper_at"] < -1):
        return False
    v = f[forms[0]]
    if forms[0] == "text":
        return isinstance(v, str)
    if forms[0] == "hex":
        return isinstance(v, str) and len(v) % 2 == 0 and re.match(r"^[0-9a-f]*$", v) is not None
    if forms[0] == "source":
        # import-root-relative, or a repository-relative file outside src/ (python_capi/..., 2026-12-09)
        p = (SRC / v if (SRC / v).exists() else REPO / v) if isinstance(v, str) else None
        return p is not None and ".." not in v and p.is_file() and p.stat().st_size <= 256 * 1024
    if forms[0] == "safetensors":
        ts = v.get("tensors") if isinstance(v, dict) else None
        return (isinstance(ts, list) and ts and set(v) <= {"tensors", "rule"} and v.get("rule") in VERIFY_SAFETENSORS_RULES
                and all(isinstance(x, list) and len(x) in (2, 3) and isinstance(x[0], str) and isinstance(x[1], list)
                        and all(_is_int(e) and e > 0 for e in x[1])
                        and (len(x) == 2 or (isinstance(x[2], list) and len(x[2]) == math.prod(x[1])
                                             and all(_is_num(e) for e in x[2]))) for x in ts))
    g = v if isinstance(v, dict) else {}

    def typed(rows, n):
        return isinstance(rows, list) and all(
            isinstance(x, list) and len(x) == n and isinstance(x[0], str) and x[1] in VERIFY_ONNX_TYPES
            and isinstance(x[2], list) and all(_is_int(e) or isinstance(e, str) for e in x[2]) for x in rows)
    return (set(g) <= {"inputs", "outputs", "initializers", "nodes", "opset"} and typed(g.get("inputs"), 3)
            and typed(g.get("outputs"), 3) and typed(g.get("initializers", []), 4) and _is_int(g.get("opset", 17))
            and isinstance(g.get("nodes"), list) and g["nodes"] and all(
                isinstance(n, list) and len(n) in (3, 4) and isinstance(n[0], str) and isinstance(n[1], list)
                and isinstance(n[2], list) and (len(n) == 3 or isinstance(n[3], dict)) for n in g["nodes"]))


def _fit_output_keys_ok(fm, arrays):
    """Whether each key of a "fit_output" lane's arrays stands once, or, for a keyword of the fit whose value is a tuple of
    arrays (conformance_cases.py `tuple_keywords`), once an item, at most `tuple_items` times (lane w927a;
    core/verify_run.mojo `_named_block` hands the items on in their order under the one name, as every adapter does)."""
    most = _conformance_cases().tuple_keywords(fm)
    keys = [a["key"] for a in arrays]
    return all(keys.count(k) <= most.get(k, 1) for k in set(keys))


def _fit_array_keywords(fm, source, where):
    """lane verify-in-core round 2 (sub-lane P): the fit keywords of `source` whose value is an ARRAY (a case array
    without its key, or a list of them: a tuple keyword such as eval_set=(X_eval, y_eval, eval_group_id)), split off as
    [{key, ...case array}] in order (core VerifyLane.fit_block): each names a fit param the C fit takes as a keyword
    array ("array_block": GradientBoosting's eval_set, group_id, pairs, pairs_weight), an array the fit method
    declares (C54: Sequential.fit's lengths, graph) or, for a fit that forwards its keywords ("fit_keywords_of"), one the
    caller names after a step (Pipeline.fit's stepname__sample_weight: the core finds the step and refuses any other name);
    the other keywords are returned for `_verify_values`."""
    if not isinstance(source, dict):
        return source, []
    named = {p.get("name") for p in fm.get("params", []) if isinstance(p, dict) and p.get("array_block")}
    declared = {a.get("name") for a in fm.get("arrays", []) if isinstance(a, dict) and not a.get("variadic")}
    plain, arrays = {}, []
    for name, value in source.items():
        items = value if isinstance(value, list) and value and all(isinstance(v, dict) for v in value) else [value]
        if not all(isinstance(v, dict) and ("dtype" in v or "from" in v) for v in items):
            plain[name] = value
            continue
        if name not in named and name not in declared and not ("fit_keywords_of" in fm and "__" in name):
            problem(where, "%s is given an array, but %s takes no keyword array %s (an array_block param or a declared "
                           "array of the fit)" % (name, fm.get("name"), name))
            continue
        for v in items:
            a = dict(v, key=name)
            if not _case_array_ok(a, text=False):
                problem(where, "%s's array is a numeric case array {dtype, shape | rows, cols, data} (or gen / bits / "
                               "from)" % name)
                continue
            if "from" not in a and len(a.get("shape") or [a.get("rows")] + ([a["cols"]] if a.get("cols") else [])) > 2:
                problem(where, "%s's array is a vector or a matrix" % name)
                continue
            arrays.append(a)
    return plain, arrays


def _verify_fill(t, fill, where):
    """nn3's fill {"method": a method of `t` declaring C54 "arrays", "fill": "nn3_ramp", "words": {symbol: int}} (the
    method is called right after NEW with its arrays filled by the rule, over the shapes the words give)."""
    methods = {m.get("name"): m for m in t.get("methods", []) if isinstance(m, dict)}
    if not isinstance(fill, dict) or set(fill) - {"method", "fill", "words"} or fill.get("fill") not in VERIFY_FILLS \
            or "arrays" not in methods.get(fill.get("method"), {}) \
            or not isinstance(fill.get("words", {}), dict) \
            or not all(isinstance(k, str) and _is_int(v) for k, v in fill.get("words", {}).items()):
        problem(where, "arrays is {\"method\": a method of %s declaring arrays, \"fill\": %s, \"words\": {name: int}}"
                % (t.get("name"), " | ".join(VERIFY_FILLS)))
        return None
    # lane wire-gen2 (contract A10.1; B: "the schema verify entries list the derived words"): the core evaluates each
    # array's extents over these words, so they name every symbol the method's extents use
    used = set()
    for a in methods[fill["method"]].get("arrays") or []:
        for x in a.get("extents") or [] if isinstance(a, dict) else []:
            used |= set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", str(x)))
    missing = sorted(used - set(fill.get("words", {})))
    if missing:
        problem(where, "the fill's words name no %s (every symbol of %s.%s's array extents)" % (
            ", ".join(missing), t.get("name"), fill["method"]))
    return copy.deepcopy(fill)


def _verify_call_make(by_name, cm, n_made, where):
    """{"on": an earlier make, "method": its method answering a state output, "keywords": {name: value}} (nn3)."""
    if not isinstance(cm, dict) or set(cm) - {"on", "method", "keywords"} or not _is_int(cm.get("on")) \
            or not 0 <= cm["on"] < max(n_made, 1) or not isinstance(cm.get("keywords", {}), dict):
        problem(where, "call_make is {\"on\": an earlier make, \"method\", \"keywords\": {name: value}}")
        return None
    return copy.deepcopy(cm)


def _verify_calls(t, calls, n_made, where, first=False, make_classes=None, by_class=None, fpaths=None, fschemas=None,
                  members=()):
    """nn1 W9's multi-call form: [{"on": -1 (the lane's state) or a make, "method": a served method of the state's
    class, "values": [function-case values, or {"key", "ref": an earlier call's "as" or "make:<k>"}], "arrays": [case
    arrays or {"key", "from": "x" | "y" | "codes"}], "as": "$name", "digest": true}], exactly one call digested;
    `first` (nn2a W8 "calls_first"): the calls build the state before its fit, none is digested.
    genfix2 (leftovers2 W-LO6): `make_classes[k]` is make k's schema class when known (an estimator make, a function
    make's "state"): a call on make k must name a served method of it, and a "$name" call's maker is read in the
    class its own call ran on (lane wire5-gen, leftovers3 W-LO10: a "$name" call runs on the class its maker's state
    output names, "kind_name", so a later "$name" call's maker is read in THAT class).
    lane onnx-ext (2026-12-11): `fschemas` {function path: its schema}: a "$name" a FUNCTION call made (its "as") is a
    state when that function's schema has a state output; a later call "on" it runs the class the output's
    "kind_name" names (importers.onnx.read's GraphIR, import_model's ImportedProgram). Its state exists only after
    that call, so it can read a file an earlier call wrote, which a "make" (run before every call) cannot."""
    if not isinstance(calls, list) or not calls:
        problem(where, "calls is a nonempty list of {on, method, values, arrays, as, digest}")
        return None
    make_classes = make_classes or []

    def served(cls):
        return {m.get("name") for m in cls.get("methods", []) if isinstance(m, dict) and not m.get("c_pending")}

    methods = served(t)
    if isinstance(t.get("constructs"), str) and by_class and by_class.get(t["constructs"]) is not None:
        # a maker (UNet "constructs": "Sequential") runs its calls on the class it makes: that class's served methods
        methods = methods | served(by_class[t["constructs"]])
    seen, digests, tampers = set(), 0, 0
    as_index = {}
    also_names = set()  # lane parity-wiring: the "$name"s an "also" picks (coverage W2)
    ran_on = []  # the class each call ran on (None: not known here)
    made_by_call = {}  # lane verify-in-core round 3: a make call's "$name" -> the class it constructs
    for k, c in enumerate(calls):
        w = "%s calls[%d]" % (where, k)
        if not isinstance(c, dict) or not _keys(c, VERIFY_CALLS_KEYS, w):
            return None
        if "load" in c or "class" in c:
            # lane onnx-ext (2026-12-11): THE LOAD CALL {"load": "{verify_dir}/<file>", "class": a schema class, "as":
            # "$name"}: the class is the state later calls "on" "$name" run on (as a make call's), checked here
            lc = (by_class or {}).get(c.get("class"))
            # audit w1012a: "load": "lane" saves the lane's own fitted state first (tools/ops/gen_verify_table.py `calls_lines`)
            if set(c) - {"load", "class", "as", "note"} or not isinstance(c.get("load"), str) \
                    or not (c["load"].startswith("{verify_dir}/") or c["load"] == "lane") \
                    or not isinstance(c.get("as"), str):
                problem(w, "a load call is {\"load\": \"{verify_dir}/<file>\" or \"lane\", \"class\": a schema class, \"as\": "
                           "\"$name\"} (no method, values, arrays or digest: later calls run on \"$name\")")
            elif lc is None or "c_pending" in lc or "params" not in lc:
                problem(w, "class %r is no schema class the C path makes" % (c.get("class"),))
            else:
                made_by_call[c["as"]] = lc
            ran_on.append(None)
        elif "function" in c or "make" in c:
            # lane verify-in-core round 3 (sub-lane P3): a FUNCTION call or a MAKE call (VERIFY_CALLS_KEYS note): no
            # method, no "on"; a function call's path must be served, a make's class the schema's and its keyword
            # names its parameters
            if "method" in c or "on" in c or ("make" in c and ("function" in c or c.get("inout"))):
                problem(w, "a call is ONE of \"method\", \"function\" or \"make\"; a function or make call takes no "
                           "\"on\", and a make call no \"inout\"")
            elif "function" in c and (fpaths is None or c["function"] not in fpaths):
                problem(w, "function %r is no public function path the C library serves" % (c["function"],))
            elif "make" in c:
                mc = (by_class or {}).get(c["make"])
                if mc is None or "c_pending" in mc or "params" not in mc:
                    problem(w, "make %r is no schema class the C path makes" % (c["make"],))
                else:
                    if "arrays" in c:
                        problem(w, "a make call takes keywords / values, not arrays")
                    known = {p.get("name") for p in mc.get("params", []) if isinstance(p, dict)} | set(param_aliases(mc))
                    handed = c.get("values", [])
                    if isinstance(handed, list) and len(handed) == 1 and isinstance(handed[0], dict) \
                            and set(handed[0]) == {"key", "ref"} and not c.get("keywords"):
                        known |= {VERIFY_PARAMS_OF}  # (the only value, naming a state)
                    for name in list(c.get("keywords") or {}) + [v.get("key") for v in c.get("values", [])
                                                                 if isinstance(v, dict)]:
                        if name not in known:
                            problem(w, "make %s takes no parameter %r" % (c["make"], name))
                    if isinstance(c.get("as"), str):
                        # lane verify-cover2: a named constructor's make (HostForest.from_file, Sequential.load) makes
                        # the class it constructs: later calls on it run that class's served methods
                        built = mc.get("constructs")
                        made_by_call[c["as"]] = (by_class or {}).get(built, mc) if isinstance(built, str) else mc
                    if "fit" in c and not any(
                            isinstance(m, dict) and m.get("name") == c["fit"] and m.get("op") == "FIT"
                            and "fit_output" not in m and not m.get("c_pending") for m in mc.get("methods", [])):
                        problem(w, "fit %r is no served FIT method of %s" % (c["fit"], c["make"]))
            if "fit" in c and "make" not in c:
                problem(w, "fit goes with a make call (the made state's FIT method)")
            ran_on.append(None)
        else:
            if "fit" in c:
                problem(w, "fit goes with a make call (the made state's FIT method)")
            on = c.get("on", -1)
            cls = t if on == -1 else (make_classes[on] if _is_int(on) and 0 <= on < len(make_classes) else None)
            if c.get("method") == "set_params":
                # audit w707a: set_params between a lane's calls (core/verify_run.mojo `_run_lane_call`): "keywords"
                # {param: value} of the class it runs on, nothing else
                # (lane w848) or, on the lane's state, the name of an estimator its construction lists (a voting's member
                # "b" set to "drop"): scikit-learn's set_params, as a member case's (conformance_cases.py member_names)
                known = {p.get("name") for p in (cls or {}).get("params", []) if isinstance(p, dict)}
                known |= set(members) if on == -1 else set()
                # audit w1073a: "values" gives a param an earlier make, {"key": param, "ref": "make:<k>"}
                kw = c.get("keywords", {})
                handed = c.get("values", [])
                refs_ok = isinstance(handed, list) and all(
                    isinstance(v, dict) and set(v) == {"key", "ref"} and v["key"] in known
                    and re.fullmatch(r"make:\d+", str(v["ref"])) for v in handed)
                if set(c) - {"on", "method", "keywords", "values", "note"} or cls is None or not isinstance(kw, dict) \
                        or not (kw or handed) or not set(kw) <= known or not refs_ok:
                    problem(w, "a set_params call is {\"method\": \"set_params\", \"keywords\": {param: value}} on the "
                               "lane's state or a make, or \"values\" [{\"key\": param, \"ref\": \"make:<k>\"}] (no "
                               "arrays, as or digest); on the lane's state a param may be the name of an estimator its "
                               "refs list")
                ran_on.append(cls)
            elif isinstance(c.get("method"), str) and c["method"].startswith(VERIFY_ATTRIBUTE_CALL):
                # lane w1035: a fitted attribute read among the calls (core/verify_run.mojo `_run_lane_call`): the state as
                # it stands there, on the lane's state, a make or a state a make call made; an attribute of numbers, for
                # no other form has one field
                of = made_by_call.get(on) if isinstance(on, str) else cls
                if of is not None and isinstance(of.get("constructs"), str):
                    of = (by_class or {}).get(of["constructs"], of)
                plain = {a.get("name") for a in (of or {}).get("attributes", []) if isinstance(a, dict)
                         and a.get("dtype") != "text" and not any(a.get(x) for x in ("state", "container", "list"))}
                if set(c) - {"on", "method", "as", "digest", "expect", "note"} \
                        or c["method"][len(VERIFY_ATTRIBUTE_CALL):] not in plain or first:
                    problem(w, "%r reads an attribute of numbers of the class it runs on (the lane's state, a make or a "
                               "state a make call made): no values, arrays, keywords or refusal" % c["method"])
                ran_on.append(of)
            elif isinstance(c.get("method"), str) and c["method"].startswith(VERIFY_PARAM_CALL):
                # lane w1076: a parameter read among the calls, as the attribute above: the run refuses one that is no number
                of = made_by_call.get(on) if isinstance(on, str) else cls
                if of is not None and isinstance(of.get("constructs"), str):
                    of = (by_class or {}).get(of["constructs"], of)
                named = {p.get("name") for p in (of or {}).get("params", []) if isinstance(p, dict)}
                if set(c) - {"on", "method", "as", "digest", "expect", "note"} \
                        or c["method"][len(VERIFY_PARAM_CALL):] not in named or first:
                    problem(w, "%r reads a parameter of the class it runs on (the lane's state, a make or a state a make "
                               "call made): no values, arrays, keywords or refusal" % c["method"])
                ran_on.append(of)
            elif isinstance(on, str) and on in made_by_call:
                # lane verify-in-core round 3: a call on the state a MAKE call made runs that class's method
                mc = made_by_call[on]
                if c.get("method") not in served(mc) and not refused_call(mc, c):
                    problem(w, "method %r is no served method of %s (the state %r made)" % (
                        c.get("method"), mc.get("name"), on))
                ran_on.append(mc)
            else:
                _verify_call_target(c, k, w, t, on, cls, methods, served, make_classes, as_index, also_names, calls,
                                    ran_on, by_class, n_made, fschemas)
        if isinstance(c.get("as"), str):
            as_index[c["as"]] = k
        for v in c.get("values", []) if isinstance(c.get("values", []), list) else [None]:
            if not isinstance(v, dict) or "key" not in v:
                problem(w, "values are function-case values {key, kind, ...} or {key, ref} or {key, refs}")
            elif "saved" in v:
                # lane verify-cover2 (2026-12-10): {"key", "saved": "lane" | "make:<k>"}: a scratch file's path, the
                # file written first with that state saved by the C library's save body (core VerifyCall.saved_values;
                # tools/ops/gen_verify_table.py `calls_lines`): a named constructor that loads a saved model file
                if set(v) != {"key", "saved"} or not (v["saved"] == "lane" or (
                        re.match(r"^make:\d+$", str(v["saved"])) and int(str(v["saved"])[5:]) < n_made)):
                    problem(w, "a saved value is {\"key\", \"saved\": \"lane\" (the lane's own state) or \"make:<k>\"}")
            elif "json_dict" in v:
                # lane fault-arms (2026-12-09): {"key", "json_dict": an earlier call's "as", "field": its RESULT's TEXT
                # field holding a JSON object, "remap": {member: an earlier call's "as"}} (core VerifyCall.json_dict_keys)
                rm = v.get("remap", {})
                if set(v) - {"key", "json_dict", "field", "remap"} or v["json_dict"] not in seen \
                        or not isinstance(v.get("field"), str) or not v["field"] or not isinstance(rm, dict) \
                        or not all(isinstance(m, str) and m and t in seen for m, t in rm.items()):
                    problem(w, "a json_dict value is {\"key\", \"json_dict\": an earlier call's \"as\", \"field\": its "
                               "TEXT field, \"remap\": {member: an earlier call's \"as\"}}")
            elif "text_of" in v:
                # lane w1031 (2026-12-29): {"key", "text_of": an earlier call's "as", "field": its RESULT's TEXT field}: that
                # text as this value (core VerifyCall.text_keys)
                if set(v) != {"key", "text_of", "field"} or v["text_of"] not in seen or v["text_of"] in also_names \
                        or not isinstance(v["field"], str) or not v["field"]:
                    problem(w, "a text_of value is {\"key\", \"text_of\": an earlier call's \"as\", \"field\": its TEXT "
                               "field}")
            elif "ref" in v and not (v["ref"] in seen or re.match(r"^make:\d+$", str(v["ref"]))
                                     # lane fault-arms: "lane", the lane's own state (core VERIFY_REF_LANE)
                                     or v["ref"] == "lane"):
                problem(w, "ref %r names no earlier call's \"as\" nor a make" % (v["ref"],))
            elif "refs" in v and (set(v) != {"key", "refs"} or not isinstance(v["refs"], list) or not v["refs"]
                                  or not all(re.match(r"^make:(\d+)$", str(r)) and int(str(r)[5:]) < n_made
                                             for r in v["refs"])):
                # lane verify-in-core round 2 (sub-lane P): a list of made states (an ESTIMATOR_LIST value)
                problem(w, "refs is a nonempty list of \"make:<k>\" (made states, as one list value)")
        for a in c.get("arrays", []) if isinstance(c.get("arrays", []), list) else []:
            if isinstance(a, dict) and "ref" in a:
                # lane verify-in-core round 2 (sub-lane P): an earlier call's RESULT field as this array
                if set(a) != {"key", "ref", "field"} or a["ref"] not in seen or a["ref"] in also_names \
                        or not isinstance(a["field"], str) or not a["field"]:
                    problem(w, "a ref array is {\"key\", \"ref\": an earlier call's \"as\", \"field\": its RESULT "
                               "field, \"*\" (every field, in order) or \"#0\" (its first field, under this key)}")
            elif isinstance(a, dict) and "csr" in a and not _case_array_ok(a):
                problem(w, "a CSR array is {\"key\", \"dtype\": F32 | F64, \"csr\": {\"rows\", \"cols\", \"data\", "
                           "\"indices\", \"indptr\"}, \"index\": I32 | I64}")
            else:
                refused = call_array_refusal(a)
                if refused is not None:
                    problem(w, refused)
        if "refusal" in c and (not isinstance(c["refusal"], str) or not c["refusal"]
                               or not {"as", "also", "digest", "tamper", "inout", "load"}.isdisjoint(c)):
            problem(w, "refusal is the words a refused call's refusal holds (no \"as\", \"also\", \"digest\", "
                       "\"tamper\", \"inout\" or \"load\" beside it)")
        if "expect" in c:
            stated = lane_expect_oracles(c["expect"])
            if first or stated is None or not all("name" in o for o in stated) or "refusal" in c \
                    or not ("method" in c or "function" in c):
                problem(w, "a call's expect states outputs of this method or function call, each by name: [{\"name\", "
                           "\"values\", \"atol\" | \"text\" | \"contains\" | \"shape\" | \"absent\": true}] (not on a "
                           "refused, make or load call, nor with calls_first)")
        if "inout" in c and c["inout"] is not True:
            problem(w, "inout takes true (the call's INOUT arrays are kept as RESULT fields)")
        if "as" in c:
            if not (isinstance(c["as"], str) and c["as"].startswith("$")):
                problem(w, "as is \"$name\"")
            seen.add(c["as"])
        if "also" in c:
            # lane parity-wiring (lane coverage's W2 ask): {"$name": "made:<k>" | "field:<name>"}, the products
            # gen_verify_table.py keeps beside the call (a state for a later "on", a value for a later "ref")
            al = c["also"]
            if not isinstance(al, dict) or not all(
                    isinstance(nm, str) and nm.startswith("$") and isinstance(pk, str)
                    and re.match(r"^(made:\d+|field:.+|json:[^:]+:[^:]+)$", pk) for nm, pk in al.items()):
                # wave3 audit: "json:<field>:<key>" (core/verify_run.mojo `_keep_picks`; gen_verify_table.py checks it
                # the same way): the lane had added it to the table generator only, so this check refused the six
                # optimizer lanes
                problem(w, "also is {\"$name\": \"made:<k>\" | \"field:<name>\" | \"field:<name>#<i>\" | "
                           "\"json:<field>:<key>\"}")
            else:
                for nm in al:
                    seen.add(nm)
                    also_names.add(nm)
        if c.get("digest"):
            digests += 1
        if "tamper" in c:
            # genfix3 (W-VC2): true only, on one call of the lane
            if c["tamper"] is not True:
                problem(w, "tamper takes true (this call's first float32 word, else its first numeric word of any "
                           "dtype, is the one the tamper moves)")
            tampers += 1
    if tampers > 1:
        problem(where, "two calls say \"tamper\": true; the tamper moves one call's word")
    if first and digests:
        problem(where, "calls run before the fit (calls_first) digest nothing: the fitted state is digested")
    elif not first and digests < 1:
        # lane verify-in-core round 3: one or more (several: their digests chained in call order, core `_calls_digest`)
        problem(where, "at least one call of calls has \"digest\": true")
    # (lane w1031: a call's own expect as the oracles the table writes; a malformed one is a problem above)
    return [dict(copy.deepcopy(c), expect=lane_expect_oracles(c["expect"]) or []) if "expect" in c else copy.deepcopy(c)
            for c in calls]


def _verify_call_target(c, k, w, t, on, cls, methods, served, make_classes, as_index, also_names, calls, ran_on,
                        by_class, n_made, fschemas=None):
    """One METHOD call's target and method check of `_verify_calls` (the body it had before lane verify-in-core round 3
    moved it here unchanged, so a function or make call can skip it); appends the class the call ran on to `ran_on`.
    `fschemas` (lane onnx-ext): {function path: schema}, for an "on" naming the state a FUNCTION call made."""
    if True:
        if on == -1 and c.get("method") not in methods and not refused_call(t, c):
            problem(w, "method %r is no served method of %s" % (c.get("method"), t.get("name")))
        elif cls is not None and on != -1 and c.get("method") not in served(cls) and not refused_call(cls, c):
            problem(w, "method %r is no served method of %s (make %d)" % (c.get("method"), cls.get("name"), on))
        if isinstance(c.get("on"), str):
            # lane integ2 (nn1b W2): "on": "$name", the STATE an earlier call (its "as") made (a captured Program's
            # run): that call's method has a state output; the method is the state class's (core VerifyCall.on_call)
            made_by = as_index.get(c["on"])
            owner = (ran_on[made_by] or t) if made_by is not None else t
            owner_methods = list(owner.get("methods", []))
            if isinstance(owner.get("constructs"), str) and by_class and by_class.get(owner["constructs"]) is not None:
                # smoke-rest audit: a named constructor (CausalLM.load "constructs" CausalLM) runs its calls on the
                # class it makes (`methods` above), so the maker of "$name" is looked up there too (stream_text)
                owner_methods += [m for m in by_class[owner["constructs"]].get("methods", [])
                                  if isinstance(m, dict) and m.get("name") not in
                                  {x.get("name") for x in owner_methods if isinstance(x, dict)}]
            by_method = {m.get("name"): m for m in owner_methods if isinstance(m, dict)}
            maker = by_method.get(calls[made_by].get("method")) if made_by is not None else None
            if made_by is not None and isinstance(calls[made_by].get("function"), str):
                # lane onnx-ext (2026-12-11): the state a FUNCTION call made (core/verify_run.mojo `_call_function`
                # mints a state output as a made state, kept in `outs` for VerifyCall.on_call and freed with the
                # lane's other made states): the maker is that function's schema, its state output names the class
                maker = (fschemas or {}).get(calls[made_by]["function"])
            state_out = next((o for o in (maker.get("outputs") or []) if isinstance(o, dict)
                              and o.get("kind") == "state"), None) if maker is not None else None
            # lane w823 (lane w818's base.clone; core/verify_run.mojo `_call_function` keeps it, this check did not know
            # it): a FUNCTION's output that is one state of a class the call decides, the data output whose
            # "state_family" names the output of its family (FunctionOutput.families_of)
            decided = next((o for o in (maker.get("outputs") or []) if isinstance(o, dict)
                            and isinstance(o.get("state_family"), str)), None) if (
                maker is not None and state_out is None and made_by is not None
                and isinstance(calls[made_by].get("function"), str)) else None
            if made_by is None and c["on"] in also_names:
                # lane parity-wiring (coverage W2 ask): an "also" product of an earlier call (a made state or a RESULT
                # field picked by gen_verify_table.py's keep_picks): its maker is no method output, nothing to check
                pass
            elif decided is not None:
                # the class is the lane's own where the function was given the lane's state (clone's estimator: the
                # same class), and the method is checked against it; any other class is the call's to say at run time
                values = calls[made_by].get("values")
                cls = t if any(isinstance(v, dict) and v.get("ref") == "lane"
                               for v in (values if isinstance(values, list) else [])) else None
                if cls is not None and c.get("method") not in served(cls):
                    problem(w, "method %r is no served method of %s (the state %r made)" % (
                        c.get("method"), cls.get("name"), c["on"]))
            elif state_out is None:
                problem(w, "on %r names no earlier call (its \"as\") whose method makes a state" % c["on"])
            else:
                # lane wire5-gen (leftovers3 W-LO10): the call runs on the class the maker's state output names
                # (Program.distribute -> DistributedProgram), and its method is checked against THAT class
                cls = by_class.get(state_out.get("kind_name")) if by_class else None
                if cls is not None and c.get("method") not in served(cls):
                    problem(w, "method %r is no served method of %s (the state %r made)" % (
                        c.get("method"), cls.get("name"), c["on"]))
        elif not _is_int(c.get("on", -1)) or not -1 <= c.get("on", -1) < n_made:
            problem(w, "on is -1 (the lane's state), a make index or \"$name\" (an earlier call's state)")
        ran_on.append(cls)


#: what a lane's call reads of its fixture (core/verify_types.mojo VERIFY_INPUT_*)
VERIFY_CALL_INPUTS = {"none": 0, "x": 1, "xy": 2}


def _verify_values(target, values, where, params):
    """{name: value} given to `target` (a construction's params, or a method's) in `construct_values`' form, each
    value of a kind its param takes (`_construct_kind`)."""
    out = []
    if not isinstance(values, dict):
        problem(where, "is {name: value}")
        return out
    by_name = {p.get("name"): p for p in params if isinstance(p, dict)}
    by_name.update({a: p for p in params if isinstance(p, dict) for a in p.get("aliases") or ()})  # (given as it is)
    for name, value in values.items():
        p = by_name.get(name)
        if p is None:
            problem(where, "names %r, not a parameter of %s" % (name, target))
            continue
        if isinstance(value, dict) and set(value) == {"zeros"}:
            # lane fault-arms (2026-12-09; fork D's leftover, the Mamba2State / Mamba3State own-state lanes): a ZERO
            # vector {"zeros": n} of a numbers / array param, built at run time by the verify table
            # (tools/ops/gen_verify_table.py construct_value_lines: List[Float64](length=n, fill=0.0)), so a state of
            # 90k zero words sits in the table as one count, not as literal bytes (AGENTS.md "Verification has light
            # fixtures"). Verify lanes only: the C smoke's conformance cases never see it.
            n = value["zeros"]
            kind = _construct_kind(p, [0.0])
            if not isinstance(n, int) or isinstance(n, bool) or n <= 0 or kind not in ("numbers", "array"):
                problem(where, "%s = {\"zeros\": n} takes a count n > 0 on a numbers or array param" % name)
                continue
            item = {"param": name, "kind": kind, "value": {"zeros": n}}
            if kind == "array":
                item["cols"] = 0
            out.append(item)
            continue
        # lane w560-array-params, as its audit made it ONE form: a verify keyword's array is the plain nested list it
        # always was (a vector, a matrix) and, of rank 3 .. 8, the same plain nested list, then a SHAPED float64 value
        # (tools/ops/gen_verify_table.py `shaped_value`: the strided descriptor an adapter passes); only an element
        # type other than float64 wraps it, {"array": nested, "dtype": "I32" | ...} (dtype required, never "F64": the
        # plain list is that form). Either goes to a param that takes an array
        shaped = None
        if isinstance(value, dict) and isinstance(value.get("array"), list):
            if set(value) != {"array", "dtype"} or value["dtype"] not in VERIFY_SHAPED_DTYPES \
                    or value["dtype"] == "F64":
                problem(where, "%s = {\"array\": nested lists, \"dtype\": %s}: an array of another element type than "
                        "float64 (a float64 array is its plain nested list)"
                        % (name, " | ".join(d for d in VERIFY_SHAPED_DTYPES if d != "F64")))
                continue
            shaped = dict(value)
        elif isinstance(value, list) and value and isinstance(value[0], list) and value[0] \
                and isinstance(value[0][0], list):
            shaped = {"array": value}  # rank 3 or more (checked below)
        if shaped is not None:
            rank = _verify_rank(shaped["array"])
            if _construct_kind(p, [0.0]) not in ("array", "numbers") or not 1 <= rank <= 8:
                problem(where, "%s = an array of rank %d: a rectangular nested list of numbers of rank 1 .. 8 on a "
                        "param that takes an array" % (name, rank))
                continue
            out.append({"param": name, "kind": "shaped", "value": shaped})
            continue
        kind = _construct_kind(p, value)
        if kind is None:
            problem(where, "%s = %r is not one of its value types %r" % (name, value, p.get("value")))
            continue
        item = {"param": name, "kind": kind, "value": value}
        if kind == "array":
            item["cols"] = len(value[0]) if isinstance(value[0], list) else 0
        out.append(item)
    return out


#: the element types of a shaped verify keyword (lane w560-array-params; tools/ops/gen_verify_table.py
#: SHAPED_INT_DTYPES + SHAPED_FLOAT_DTYPES)
VERIFY_SHAPED_DTYPES = ("I8", "U8", "I16", "U16", "I32", "U32", "I64", "BOOL", "F32", "F64")


def _verify_rank(v):
    """The rank of a rectangular nested list of numbers, -1 for anything else (lane w560-array-params)."""
    if isinstance(v, bool):
        return -1
    if isinstance(v, (int, float)):
        return 0
    if not isinstance(v, list):
        return -1
    if not v:
        return 1
    ranks = {_verify_rank(x) for x in v}
    if len(ranks) != 1 or -1 in ranks or (isinstance(v[0], list) and len({len(x) for x in v}) != 1):
        return -1
    return ranks.pop() + 1


def _takes_estimator(p):
    """A parameter that takes a state handle (an estimator, a list of them, or a hook / cv / scorer whose value types
    name estimator or estimator_list), or a seed parameter (a RandomStream's handle)."""
    # (lane w701a: estimator_list too: Sequential(*layers)'s `layers` is a hook of value "estimator_list|None", which
    # `_verify_refs` below already reads as a list of handles, but this test refused it first)
    return (p.get("type") in ("estimator", "estimator_list")
            or not {"estimator", "estimator_list"}.isdisjoint(str(p.get("value", "")).split("|"))
            or p.get("name") in SEED_PARAMS)


def _verify_refs(target, refs, n_made, where):
    """The REFs of one construction (module note above): [{"param", "list", "makes", "names"}]."""
    out = []
    if not isinstance(refs, dict):
        problem(where, "is {param: REF}")
        return out
    by_name = {p.get("name"): p for p in target.get("params", []) if isinstance(p, dict)}
    by_name.update({a: by_name[n] for a, n in param_aliases(target).items()})
    for name, ref in refs.items():
        p = by_name.get(name)
        if p is None or not _takes_estimator(p):
            problem(where, "%r is not a parameter of %s that takes an estimator" % (name, target.get("name")))
            continue
        names = []
        if _is_int(ref):
            makes, is_list = [ref], False
        elif isinstance(ref, list):
            makes, is_list = ref, True
        elif isinstance(ref, dict) and set(ref) == {"names", "makes"} and isinstance(ref["makes"], list):
            makes, names, is_list = ref["makes"], ref["names"], True
        else:
            problem(where, "%s is k, [k, ...] or {\"names\": [...], \"makes\": [k, ...]}" % name)
            continue
        if not makes or not all(_is_int(k) and 0 <= k < n_made for k in makes):
            problem(where, "%s names makes %r; this construction may name makes 0 .. %d" % (name, makes, n_made - 1))
            continue
        if not isinstance(names, list) or (names and (len(names) != len(makes)
                                                      or not all(isinstance(s, str) and s for s in names))):
            # (audit w509a: a names that is no list, None or a text, was read by list(names) below and crashed)
            problem(where, "%s's names are one nonempty text per make" % name)
            continue
        # lane w640b (w640's doubt): a hook whose value types name estimator_list (Sequential(*layers)'s `layers`,
        # value "estimator_list|None") takes a list of handles as an estimator_list param does
        kinds = str(p.get("value", "")).split("|")
        takes_list = p.get("type") == "estimator_list" or "estimator_list" in kinds
        # (follow-up w1073b) a hook of value "estimator|estimator_list" (a TLearner's `models`) takes either: one for every
        # arm, or one an arm
        takes_either = takes_list and p.get("type") != "estimator_list" and "estimator" in kinds
        if is_list != takes_list and not takes_either:
            problem(where, "%s takes %s" % (name, "a list of handles" if takes_list else "one handle"))
            continue
        out.append({"param": name, "list": is_list, "makes": list(makes), "names": list(names)})
    return out


def _verify_grid(given, t, name, where):
    """The param_grid entries of a lane or (audit w1073a) of a make, checked: [{"dict", "key", "values"}]."""
    grid = []
    for k, g in enumerate(given):
        w = "%s grid %d" % (where, k)
        if not _keys(g, VERIFY_GRID_KEYS, w):
            continue
        if (not isinstance(g.get("key"), str) or not g["key"] or not isinstance(g.get("values"), list)
                or not g["values"] or not _is_int(g.get("dict", 0)) or g.get("dict", 0) < 0):
            problem(w, "is {\"key\": text, \"values\": [one or more values], \"dict\": its dict's index}")
            continue
        kinds = [_verify_grid_kind(v) for v in g["values"]]
        if None in kinds:
            problem(w, "a candidate is a bool, int, float, text or None")
            continue
        grid.append({"dict": g.get("dict", 0), "key": g["key"],
                     "values": [{"param": g["key"], "kind": kd, "value": v} for kd, v in zip(kinds, g["values"])]})
    if grid and not any(isinstance(p, dict) and p.get("type") == "param_grid" for p in t["params"]):
        problem(where, "grid is given, but %s takes no param_grid" % name)
    return grid


def _verify_folds(given, where):
    """The explicit folds of a make's cv (audit w1073a), checked: [[training rows, test rows], ...]."""
    if not isinstance(given, list) or not given or not all(
            isinstance(fold, list) and len(fold) == 2
            and all(isinstance(side, list) and side and all(_is_int(r) for r in side) for side in fold)
            for fold in given):
        problem(where, "is [[training rows, test rows], ...], each a nonempty list of whole numbers")
        return []
    return copy.deepcopy(given)


def _verify_grid_kind(v):
    if isinstance(v, bool):
        return "bool"
    if _is_int(v):
        return "int"
    if isinstance(v, float):
        return "float"
    if isinstance(v, str):
        return "str"
    if v is None:
        return "None"
    return None


#: in a text value of a loopback test, the port its listening side bound (core/verify_types.mojo VERIFY_PORT_MARK)
VERIFY_PORT_MARK = "{verify_port}"
#: the longest a listening peer may wait for a connection or an answer (its own default is an hour): what bounds a verify
#: run when the product fails to answer it
LISTENING_PEER_SECONDS = 60


def _listening_peer_ok(pr, cv):
    """Lane w1031: whether peer `pr` may listen beside the calls of verify form `cv` (core/verify_run.mojo
    `_calls_beside_listener`): a one-worker, one-shard Coordinator on a port the system chooses, whose two timeouts are
    stated and at most LISTENING_PEER_SECONDS, and calls that name that port in a join and then leave the group (a
    served leave has read the Coordinator's "done", so the peer has ended when the calls have). Lane w1035: or make a
    Worker of that port and then run it: a Worker's run returns at that "done". Audit w1035a: before that make, one other
    trainer's shard_gradient and apply_gradient, a Worker's two device calls: the runner makes the calls before it once
    before the Coordinator waits, so its timeouts bound the group and not a GPU's first compile of those kernels."""
    given = pr.get("construct") if isinstance(pr.get("construct"), dict) else {}
    calls = [c for c in cv.get("calls") or [] if isinstance(c, dict)] if isinstance(cv.get("calls"), list) else []
    joins = [k for k, c in enumerate(calls) if any(
        isinstance(v, dict) and v.get("kind") == "str" and VERIFY_PORT_MARK in str(v.get("text"))
        for v in (c.get("values") if isinstance(c.get("values"), list) else []))]
    last = calls[joins[-1]] if joins else {}
    ends = {("leave", None)} if last.get("make") != "Worker" else {("run", last.get("as", ""))}
    if last.get("make") == "Worker":
        of_worker = {v.get("ref") for v in last["values"] if isinstance(v, dict)}
        warm = [{c.get("on") for c in calls[:joins[0]] if c.get("method") == m and _is_int(c.get("on")) and "refusal" not in c
                 and "make:%d" % c["on"] not in of_worker} for m in ("shard_gradient", "apply_gradient")]
        if calls[joins[0]].get("make") != "Worker" or not warm[0] & warm[1]:
            return False
    return (pr["listens"] is True and pr.get("estimator") == "Coordinator" and pr.get("method") == "run"
            and "calls_first" not in cv
            and (given.get("port"), given.get("workers"), given.get("logical_shards"), given.get("host"))
            == (0, 1, 1, "127.0.0.1")
            and all(_is_num(given.get(t)) and 0 < given[t] <= LISTENING_PEER_SECONDS for t in ("timeout", "accept_timeout"))
            and bool(joins) and any("refusal" not in c and ((c.get("method"), None) in ends
                                                            or (c.get("method"), c.get("on")) in ends)
                                    for c in calls[joins[-1] + 1:]))


def _fit_method_of(e):
    """The FIT method a lane fits through: the one named fit, else the first FIT method that is no fit_transform /
    fit_predict (ParticleFilter's filter); None when there is none."""
    fits = [m for m in e.get("methods", []) if isinstance(m, dict) and m.get("op") == "FIT" and "fit_output" not in m
            and not m.get("c_pending")]
    named = [m for m in fits if m.get("name") == "fit"]
    return (named or fits or [None])[0]


def _construct_of(by_name, name, w):
    """genfix2 (leftovers2 W-LO6): estimator `name`'s own conformance_verify "construct" ({param: value}), the values a
    make or a lane copies by "construct_of" instead of repeating them; None (a problem) when it has none."""
    t = by_name.get(name)
    cv = (t or {}).get("conformance_verify")
    if not isinstance(name, str) or not isinstance(cv, dict) or not isinstance(cv.get("construct"), dict):
        problem(w, "construct_of names an estimator whose conformance_verify has a \"construct\" ({param: value})")
        return None
    return dict(cv["construct"])


def check_conformance_verify(estimators, functions=(), classes=None):
    """Rule zero of every `conformance_verify` (module note above), resolved into `e["_verify"]` (or the one sentence
    into `e["_verify_none"]`) for `conformance_entry`. Once per load, after every estimator is read (and the function
    schemas: genfix2, a make that is a function's state, W-LO6). genfix3: `classes`, the schema's estimators when
    `estimators` are core/schema/verify_lanes.json's lanes (`check_verify_lanes`: a lane is no class)."""
    by_name = {e.get("name"): e for e in (estimators if classes is None else classes)}
    by_path = {str(f.get("_path")): f for f in functions if isinstance(f, dict)}
    for e in estimators:
        cv = e.get("conformance_verify")
        if cv is None:
            continue
        where = "%s %s conformance_verify" % (e.get("_file", "core/schema"), e.get("name"))
        if not _keys(cv, VERIFY_KEYS, where):
            continue
        if "none" in cv:
            text = cv["none"]
            if (set(cv) - {"none", "note"} or not isinstance(text, str) or not text.strip() or "\n" in text
                    or not text.endswith(".")):
                problem(where, "none is the one sentence (ending with a period) why the core verify has no lane for "
                               "it, and nothing else")
                continue
            e["_verify_none"] = text
            continue

        def target_of(name, w):
            t = by_name.get(name)
            if t is None or "params" not in t:
                problem(w, "estimator %r is not one of the schema's" % (name,))
                return None
            if "c_pending" in t:
                problem(w, "estimator %r is c_pending: the C path does not make it" % (name,))
                return None
            return t

        makes = []
        make_classes = []  # genfix2 (W-LO6): each make's schema class when known (its calls' methods are checked)

        def class_of(t):
            # a C56 named constructor makes a state of the class it constructs
            return by_name.get(t["constructs"], t) if isinstance(t.get("constructs"), str) else t

        for k, mk in enumerate(cv.get("make", [])):
            w = "%s make %d" % (where, k)
            if not _keys(mk, VERIFY_MAKE_KEYS, w):
                continue
            if "function" in mk:
                # genfix2 (leftovers2 W-LO6): the STATE function `function` answers (core VerifyMake.on_function)
                f = by_path.get(str(mk["function"]))
                if f is None or set(mk) - {"function", "state", "construct", "refs"} \
                        or not isinstance(mk.get("construct", {}), dict):
                    problem(w, "a function make is {\"function\": a function's public path, \"state\": the schema class "
                               "of the state it answers, \"construct\": {param: value}, \"refs\": {param: REF}}")
                    continue
                st = by_name.get(mk.get("state"))
                if st is None or "c_pending" in st or not any(
                        isinstance(o, dict) and (o.get("kind") == "state" or (o.get("result") and o.get("dtype") == "I64"))
                        for o in f.get("outputs", [])):
                    problem(w, "state %r: a schema class the C path serves, made by %s's state output (a state, or a "
                               "result object's int64 handle)" % (mk.get("state"), mk["function"]))
                    continue
                makes.append({"estimator": "", "function": f["_path"], "state": st["name"],
                              "construct": _verify_values(f["_path"], mk.get("construct", {}), w + " construct",
                                                          f.get("params", [])),
                              "refs": _verify_refs(f, mk.get("refs", {}), k, w + " refs")})
                make_classes.append(st)
                continue
            name = mk.get("estimator", e["name"])
            t = target_of(name, w)
            if t is None:
                continue
            if "call_make" in mk:
                # lane wire-gen (nn3): the state output of a call on an earlier make, not a construction by name
                cm = _verify_call_make(by_name, mk["call_make"], k, w + " call_make")
                if cm is not None:
                    makes.append({"estimator": name, "construct": [], "refs": [], "call_make": cm})
                    make_classes.append(None)
                continue
            if "state" in mk:
                problem(w, "state goes with a function make")
            if "construct_of" in mk:
                # genfix2 (W-LO6): another estimator's own verify construct, copied
                if "construct" in mk:
                    problem(w, "construct_of replaces construct")
                construct = _construct_of(by_name, mk["construct_of"], w) or {}
            else:
                construct = mk["construct"] if "construct" in mk else (t.get("conformance_construct") or {})
            if isinstance(mk.get("refs"), dict) and any(r in construct for r in mk["refs"]):
                # lane fix-verify: a make's param given by reference is never also its construct value (as the lane's)
                construct = {p: v for p, v in construct.items() if p not in mk["refs"]}
            item = {"estimator": name, "construct": _verify_values(name, construct, w + " construct", t["params"]),
                    "refs": _verify_refs(t, mk.get("refs", {}), k, w + " refs")}
            if "arrays" in mk:
                item["arrays"] = _verify_fill(t, mk["arrays"], w + " arrays")
            if "grid" in mk:
                item["grid"] = _verify_grid(mk["grid"], t, name, w)
            if "folds" in mk:
                item["folds"] = _verify_folds(mk["folds"], w + " folds")
                if not any(isinstance(p, dict) and p.get("name") == "cv" for p in t["params"]):
                    problem(w, "folds is given, but %s takes no cv" % name)
            if "fit" in mk:
                # (p1b V1, p1a W3: a make fitted on the lane's fixture before it is handed on)
                if mk["fit"] is not True or _fit_method_of(t) is None:
                    problem(w, "fit takes true, on a make whose estimator has a FIT method")
                item["fit"] = True
            if "fit_arrays" in mk:
                # lane coverage (2026-12-08): the make is fitted on these case arrays ("X", "y": the data form
                # {key, dtype, rows, cols, data, shape}) instead of the lane's fixture
                fa = mk["fit_arrays"]
                if item.get("fit") is not True or not isinstance(fa, list) or not fa or not all(
                        _case_array_ok(a, keys=("X", "y")) and "from" not in a for a in fa):
                    problem(w, "fit_arrays is a nonempty list of case arrays {key: X | y, dtype, rows, cols, data} of "
                               "a make with \"fit\": true")
                else:
                    item["fit_arrays"] = copy.deepcopy(fa)
            makes.append(item)
            make_classes.append(class_of(t))
        name = cv.get("estimator", e["name"])
        t = target_of(name, where)
        if t is None:
            continue
        construct = dict(t.get("conformance_construct") or {})
        if "construct_of" in cv:
            # genfix2 (W-LO6): another estimator's own verify construct, then this lane's "construct" over it
            construct.update(_construct_of(by_name, cv["construct_of"], where) or {})
        if not isinstance(cv.get("construct", {}), dict):
            problem(where + " construct", "is {param: value}")
        else:
            construct = construct_over(t, construct, cv.get("construct", {}))
        if isinstance(cv.get("refs"), dict):
            # lane fix-verify (round 1: identity.doors.lassocv-splitter / logisticcv-splitter refused "LassoCV.__init__()
            # got multiple values for keyword argument 'cv'"): a param the lane hands BY REFERENCE (a make: the
            # splitter) is that make, never also the conformance_construct value of the same name (fixtures-fast's
            # cv 3), which the lane's construct would otherwise pass beside the reference
            for ref_param in cv["refs"]:
                construct.pop(ref_param, None)
        grid = _verify_grid(cv.get("grid", []), t, name, where)
        fm = _fit_method_of(t)
        fit = cv.get("fit", fm is not None)
        if not isinstance(fit, bool) or (fit and fm is None):
            problem(where, "fit is true only for an estimator with a FIT method (%s has %s)" % (
                name, fm["name"] if fm else "none"))
            continue
        if not fit and "fit_keywords" in cv:
            problem(where, "fit_keywords without a fit")
        fit_keywords = []
        fit_block = []
        if fit:
            source = cv["fit_keywords"] if "fit_keywords" in cv else (
                (t.get("conformance_fit") or {}).get("keywords") or {})
            # lane verify-in-core round 2 (sub-lane P): a keyword whose value is an array is the fit's keyword array
            # (core VerifyLane.fit_block), the rest are values
            source, fit_block = _fit_array_keywords(fm, source, where + " fit_keywords")
            fit_keywords = _verify_values("%s.%s" % (name, fm["name"]), source, where + " fit_keywords",
                                          fm.get("params", []))
        call = None
        if "call" in cv:
            c = cv["call"]
            w = where + " call"
            keys_ok = _keys(c, VERIFY_CALL_KEYS, w)
            attribute_call = (isinstance(c, dict) and isinstance(c.get("method"), str)
                              and c["method"].startswith(VERIFY_ATTRIBUTE_CALL))
            if attribute_call and keys_ok:
                # audit w530-t17a: "attribute:<name>", the fitted attribute <name> read through
                # mojolearn_estimator_attribute and digested as one RESULT field (core/verify_run.mojo
                # `_attribute_digest`): a rider that judges an attribute made at its first read from the fitted state,
                # which digest_ does not hash (core/member_digest.mojo `_run_names`), on the owner's one fit. It reads
                # no input and takes no keyword
                attr = c["method"][len(VERIFY_ATTRIBUTE_CALL):]
                declared = {a.get("name") for a in t.get("attributes", []) if isinstance(a, dict)}
                if attr not in declared or c.get("keywords") or c.get("input", "none") != "none" or "then_digest" in c:
                    problem(w, "%r reads an attribute %s declares, with no input, keywords or then_digest"
                               % (c["method"], name))
                else:
                    call = {"method": c["method"], "input": "none", "keywords": []}
            elif keys_ok and not attribute_call:
                # lane wire-gen2 (p1b2 x C56): a named constructor ("constructs") makes a state of its class, so its
                # lane calls the class's method (the retired distributed IVF holder.from_index -> the retired distributed IVF holder.search)
                owner = by_name.get(t["constructs"], t) if isinstance(t.get("constructs"), str) else t
                m = next((m for m in t.get("methods", []) + owner.get("methods", [])
                          if isinstance(m, dict) and m.get("name") == c.get("method")), None)
                if m is None or m.get("op") == "FIT" or m.get("c_pending"):
                    problem(w, "method %r is no served method of %s that is not a fit" % (c.get("method"), name))
                else:
                    reads_x = any(isinstance(s, str) and s.startswith("X:") for s in m.get("inputs", []))
                    # lane doors-meta P5: an OPTIONAL X ("X:F32[n,d]?", Python's X=None) may be left out ("none")
                    optional_x = any(isinstance(s, str) and s.startswith("X:") and s.endswith("?")
                                     for s in m.get("inputs", []))
                    word = c.get("input", "x" if reads_x else "none")
                    if word not in VERIFY_CALL_INPUTS:
                        problem(w, "input %r (%s)" % (word, " | ".join(VERIFY_CALL_INPUTS)))
                    elif (word != "none") != reads_x and not (word == "none" and optional_x):
                        problem(w, "input %r, but %s.%s %s X" % (word, name, m["name"],
                                                                 "reads" if reads_x else "reads no"))
                    else:
                        call = {"method": m["name"], "input": word,
                                "keywords": _verify_values("%s.%s" % (name, m["name"]), c.get("keywords", {}),
                                                           w + " keywords", m.get("params", []))}
                        if "then_digest" in c:
                            # lane wire-gen (nn3): the state given to this param is digested after the call
                            given = set(c.get("keywords", {})) | set(cv.get("refs", {})) | set(cv.get("refs_call", {}))
                            if c["then_digest"] not in given:
                                problem(w, "then_digest names a param the lane gives a made state (refs / refs_call)")
                            call["then_digest"] = c["then_digest"]
        calls = None
        if "calls" in cv:
            calls = _verify_calls(t, cv["calls"], len(makes), where + " calls", first=cv.get("calls_first") is True,
                                  make_classes=make_classes, by_class=by_name, fpaths=set(by_path), fschemas=by_path,
                                  members=[s for r in (cv["refs"].values() if isinstance(cv.get("refs"), dict) else [])
                                           if isinstance(r, dict) and isinstance(r.get("names"), list)
                                           for s in r["names"] if isinstance(s, str)])
            if "call" in cv:
                problem(where, "calls replaces call (nn1 W9: the digested call is the one with \"digest\")")
        if not fit and call is None and calls is None:
            problem(where, "a lane with no fit digests one call: give \"call\" (or \"calls\")")
            continue
        extra = {}
        if "arrays" in cv:
            fill = _verify_fill(t, cv["arrays"], where + " arrays")
            if fill is not None:
                extra["arrays"] = fill
        if "refs_call" in cv:
            rc = cv["refs_call"]
            if not isinstance(rc, dict) or not all(isinstance(v, dict) and set(v) == {"call_make"} for v in rc.values()):
                problem(where, "refs_call is {param: {\"call_make\": {on, method, keywords}}} (nn3)")
            else:
                extra["refs_call"] = {p: {"call_make": _verify_call_make(by_name, v["call_make"], len(makes),
                                                                         "%s refs_call %s" % (where, p))}
                                      for p, v in rc.items()}
        if calls is not None:
            extra["calls"] = calls
        if "peer" in cv:
            # lane wire5-gen (leftovers3 W-LO10): the loopback lane's peer, checked like a make (its estimator's
            # params, refs to makes 0 .. n-1) with a served method of its estimator
            pr = cv["peer"]
            w = where + " peer"
            pt = target_of(pr.get("estimator"), w) if isinstance(pr, dict) else None
            if not isinstance(pr, dict) or set(pr) - {"estimator", "method", "construct", "refs", "note", "listens"} \
                    or pt is None:
                problem(w, "peer is {\"estimator\", \"method\": a served method of it, \"construct\": {param: value}, "
                           "\"refs\": {param: make k}, \"listens\": true (the peer accepts the lane's own calls)}")
            elif "listens" in pr and not _listening_peer_ok(pr, cv):
                problem(w, "a peer that \"listens\": true is the Coordinator of the lane's own \"calls\" (no calls_first): "
                           "method run, construct {port: 0, workers: 1, logical_shards: 1 (the fold of more takes the "
                           "device lock the joined call holds), host: \"127.0.0.1\", timeout and accept_timeout: at most "
                           "%d seconds each, steps, ...}, a call's text value holds \"%s\", the port it bound, and a "
                           "\"leave\" that is served follows the last such call (or, when that call makes a Worker, "
                           "the Worker's \"run\", and before it, on one make that is not its trainer, a "
                           "\"shard_gradient\" and an \"apply_gradient\", which compile its kernels before the peer waits)"
                           % (LISTENING_PEER_SECONDS, VERIFY_PORT_MARK))
            elif pr.get("method") not in {m.get("name") for m in pt.get("methods", []) if isinstance(m, dict)
                                          and not m.get("c_pending")}:
                problem(w, "method %r is no served method of %s" % (pr.get("method"), pt.get("name")))
            else:
                extra["peer"] = {"estimator": pt["name"], "method": pr["method"],
                                 "construct": _verify_values(pt["name"], pr.get("construct", {}), w + " construct",
                                                             pt["params"]),
                                 "refs": _verify_refs(pt, pr.get("refs", {}), len(makes), w + " refs")}
                if "listens" in pr:
                    extra["peer"]["listens"] = True
        if "skip_fields" in cv:
            if not isinstance(cv["skip_fields"], list) or not all(isinstance(s, str) and s for s in cv["skip_fields"]):
                problem(where, "skip_fields lists the RESULT field names left out of the digest")
            else:
                extra["skip_fields"] = list(cv["skip_fields"])
        if "files" in cv:
            files = cv["files"]
            if not isinstance(files, list) or not all(_verify_file_ok(f) for f in files):
                problem(where, "files is [{\"name\": a file name in the lane's directory (one sub-directory level "
                               "allowed), and one of \"text\": its text, \"hex\": its bytes, \"source\": a repository "
                               "file whose bytes it holds, \"safetensors\": {tensors, rule} or \"onnx\": {graph}; "
                               "\"tamper_at\": the byte the tamper moves (binary forms)}], or {\"name\": a catalog "
                               "entry's package file, \"catalog\": that model's name} for a model file the package "
                               "ships, whose SHA-256 the entry pins (run tools/ops/prepare_verify_models.py when the "
                               "pin is missing)")
            else:
                extra["files"] = [dict(f) for f in files]
        if "gpu_only" in cv and cv["gpu_only"] is not True:
            problem(where, "gpu_only takes true (the lane runs on a GPU column only)")
        if "params" in cv:
            # lane fault-arms (2026-12-09): the old get_params lanes' read part (core VerifyLane.param_reads,
            # core/verify_run.mojo `_params_digest`): get_params()[name] of the lane's state for each name, "*" its
            # parameter names, joined to the digest
            ps = cv["params"]
            known = {p.get("name") for p in t.get("params", []) if isinstance(p, dict)}
            if not isinstance(ps, list) or not ps or not all(isinstance(p, str) and (p == "*" or p in known)
                                                            for p in ps):
                problem(where, "params is a nonempty list of %s's parameter names (or \"*\": every name)" % t["name"])
            else:
                extra["params"] = list(ps)
        if "roundtrip" in cv:
            # lane verify-in-core: the old verify's `model` part (VerifyLane.roundtrip, core/core_verify.mojo
            # `_roundtrip_check`): the fitted state saved and loaded answers the same member digest
            if cv["roundtrip"] is not True:
                problem(where, "roundtrip takes true (the fitted state's model file is saved, loaded and digested)")
            else:
                extra["roundtrip"] = True
        if "batch" in cv:
            # lane verify-in-core: a lane whose call is not row-wise by definition opts out of the batch part
            if cv["batch"] is not False:
                problem(where, "batch takes false (the lane's call is not row-wise; every other X call is split)")
            else:
                extra["batch"] = False
        if "expect_refusal" in cv:
            # lane verify-in-core: the old verify's refusal checks (VerifyLane.expect_refusal, core `_refusal_digest`)
            if not isinstance(cv["expect_refusal"], str) or not cv["expect_refusal"].strip() \
                    or "\n" in cv["expect_refusal"]:
                problem(where, "expect_refusal is the words (one line) the lane's run must be refused in")
            else:
                extra["expect_refusal"] = cv["expect_refusal"]
        if "fit_partial" in cv:
            # lane verify-in-core round 2: the lane's fit is one partial_fit on its fixture (VerifyLane.fit_partial)
            if cv["fit_partial"] is not True:
                problem(where, "fit_partial takes true (the lane's fit is one partial_fit on its fixture)")
            else:
                extra["fit_partial"] = True
        if "sample_weight" in cv:
            # lane verify-in-core: the fit's sample weights, one per fixture row (VerifyLane.fit_weights)
            sw = cv["sample_weight"]
            if not isinstance(sw, list) or not sw or not all(isinstance(w, (int, float)) and not isinstance(w, bool)
                                                             for w in sw):
                problem(where, "sample_weight is a list of numbers, one per fixture row")
            else:
                extra["sample_weight"] = [float(w) for w in sw]
        if fit_block:
            # lane verify-in-core round 2 (sub-lane P): the fit's keyword arrays (core VerifyLane.fit_block)
            if "fit_source" in cv or "fit_output" in cv or "partial_fits" in cv:
                problem(where, "a fit keyword array goes with the lane's fixture fit (no fit_source, fit_output or "
                               "partial_fits)")
            else:
                extra["fit_block"] = fit_block
        if "partial_fits" in cv:
            # lane verify-in-core round 2: k more partial_fit calls on the fixture after the lane's fit
            pf = cv["partial_fits"]
            has_partial = any(isinstance(m, dict) and m.get("name") == "partial_fit" and not m.get("c_pending")
                              for m in t.get("methods", []))
            if not _is_int(pf) or not 1 <= pf <= 8 or not fit or not has_partial or "fit_source" in cv \
                    or "fit_output" in cv:
                problem(where, "partial_fits is 1 .. 8 more partial fits after the lane's fixture fit, on an estimator "
                               "that serves partial_fit (no fit_source, no fit_output)")
            else:
                extra["partial_fits"] = pf
        if "set_params" in cv:
            # lane verify-in-core round 2 (the old get/set_params lanes): set_params on the made state (core
            # VerifyLane.set_keys / set_values, core/core_verify.mojo `_set_params`); an expect_refusal lane may name an
            # unknown parameter (its value's kind read from the JSON value)
            sp = cv["set_params"]
            if not isinstance(sp, dict) or not sp or "fit_output" in cv or "fit_source" in cv:
                problem(where, "set_params is {param: value} (not with fit_output or fit_source)")
            else:
                known = {p.get("name") for p in t["params"] if isinstance(p, dict)} | set(param_aliases(t))
                if "expect_refusal" in cv:
                    values = _verify_values(name, {k: v for k, v in sp.items() if k in known},
                                            where + " set_params", t["params"])
                    for k, v in sp.items():
                        if k in known:
                            continue
                        kind = ("bool" if isinstance(v, bool) else "int" if _is_int(v) else "float"
                                if isinstance(v, float) else "str" if isinstance(v, str) else None)
                        if kind is None:
                            problem(where, "set_params %s's value is a bool, int, float or text" % k)
                        else:
                            values.append({"param": k, "kind": kind, "value": v})
                else:
                    values = _verify_values(name, sp, where + " set_params", t["params"])
                extra["set_params"] = values
        if "set_params_after_fit" in cv:
            # (lane w773: the fit may be one of the test's own calls, `"fit": false` with a "fit" call: the runner
            # sets the parameters after that call)
            calls_fit = any(isinstance(c, dict) and c.get("method") == "fit" for c in cv.get("calls") or [])
            if cv["set_params_after_fit"] is not True or "set_params" not in cv or not (fit or calls_fit):
                problem(where, "set_params_after_fit takes true, with set_params and a fit (fit, set_params, fit again)")
            else:
                extra["set_params_after_fit"] = True
        if "refusal_column" in cv:
            if cv["refusal_column"] != "cpu" or "expect_refusal" not in cv:
                problem(where, "refusal_column takes \"cpu\", with expect_refusal (a GPU column serves the call)")
            else:
                extra["refusal_column"] = "cpu"
        if "shards" in cv:
            # lane integ2 (nn1b W3): the core verify writes its light batch-shard fixture (core/verify_batch_shards.mojo)
            # and gives its directory as the construction's path (VerifyLane.shards)
            if cv["shards"] is not True:
                problem(where, "shards takes true (the core verify's batch-shard fixture is the lane's path)")
            else:
                extra["shards"] = True
        if "resident" in cv:
            # lane doors-device (P1): the lane runs inside a caller-held resident scope (VerifyLane.resident)
            if cv["resident"] is not True:
                problem(where, "resident takes true (the lane runs inside a resident scope of its thread)")
            else:
                extra["resident"] = True
        if "fit_source" in cv:
            # lane core-asks: the fit reads a BatchSource of the fixture's rows (VerifyLane.source_batch)
            fs = cv["fit_source"]
            batch = fs.get("batch_size") if isinstance(fs, dict) else None
            takes_source = fit and any(isinstance(p, dict) and p.get("name") == "source" and p.get("type") == "estimator"
                                       for p in fm.get("params", []))
            if (not isinstance(fs, dict) or set(fs) != {"batch_size"} or not isinstance(batch, int)
                    or isinstance(batch, bool) or batch < 1):
                problem(where, "fit_source is {\"batch_size\": a positive integer}")
            elif not takes_source:
                problem(where, "fit_source needs a fit whose method takes an estimator param `source` (%s.%s takes "
                               "none)" % (name, fm["name"] if fm else "fit"))
            elif any(k == "source" for k in (cv.get("fit_keywords") or {})):
                problem(where, "fit_source gives the fit's source: fit_keywords names no `source`")
            else:
                extra["fit_source"] = batch
        if "fit_output" in cv:
            # lane verify-forms (2026-12-08): the lane's own state fitted through a FIT method (fit_transform) on its
            # own case arrays, its fit output digested (core VerifyLane.fit_arrays, `_own_fit_digest`); the form of a
            # make's "fit_arrays" for the arrays, a dst stated by the lane (a label transformer's width is known only
            # after its fit, so no sizing ask can give it)
            fo = cv["fit_output"]
            fo_m = next((m for m in t.get("methods", []) if isinstance(m, dict) and isinstance(fo, dict)
                         and m.get("name") == fo.get("method")), None)
            fo_arrays = fo.get("arrays") if isinstance(fo, dict) else None
            fo_dst = fo.get("dst") if isinstance(fo, dict) else None
            if (not isinstance(fo, dict) or set(fo) - {"method", "arrays", "dst"} or fo_m is None
                    or fo_m.get("op") != "FIT" or fo_m.get("c_pending")):
                problem(where, "fit_output is {\"method\": a served FIT method of %s, \"arrays\": [case arrays], "
                               "\"dst\": {\"dtype\", \"shape\"}}" % name)
            elif not isinstance(fo_arrays, list) or not fo_arrays or not all(
                    # lane verify-in-core round 2: a generated or raw-word array too (`_case_array_ok`); round 3 (sub-lane
                    # P3): a CSR array, and an array the fit method DECLARES (C54: UMAP.fit's graph; core
                    # `_declared_block`); audit w726a: of a fit that declares none, its "array_block" keyword arrays
                    # (HistGradientBoosting's X_val, y_val, sample_weight_val; core `_named_block`)
                    _case_array_ok(a, keys=("X", "y") + (tuple(
                        d.get("name") for d in fo_m.get("arrays", []) if isinstance(d, dict) and d.get("name")) or tuple(
                        p.get("name") for p in fo_m.get("params", []) if isinstance(p, dict) and p.get("array_block")
                        and not (isinstance(a, dict) and "csr" in a))),
                                   text=False, parts=isinstance(a, dict) and a.get("key") not in ("X", "y"))
                    and "from" not in a for a in fo_arrays) or not _fit_output_keys_ok(fo_m, fo_arrays):
                problem(where, "fit_output arrays is a nonempty list of numeric case arrays {key: X | y | an array "
                               "the method declares, or its keyword array when it declares none (once each; a tuple "
                               "keyword's items, eval_set's, one behind the other under its name), dtype, rows, cols | "
                               "shape, data | csr}")
            elif ("fit_output" in fo_m) != (fo_dst is not None) or (fo_dst is not None and fo_dst != "result" and not (
                    # lane w484a: "result" asks the fit output with NO dst, as a caller holding no buffer does (the core
                    # sizes and keeps it: capi `_fit_output_result`); core VerifyLane.fit_dst_dtype stays -1
                    isinstance(fo_dst, dict) and set(fo_dst) == {"dtype", "shape"} and fo_dst["dtype"] in DTYPE_CODES
                    and fo_dst["dtype"] not in ("TEXT", "text") and isinstance(fo_dst["shape"], list)
                    and 1 <= len(fo_dst["shape"]) <= 2 and all(_is_int(x) and x > 0 for x in fo_dst["shape"]))):
                problem(where, "fit_output dst is {\"dtype\", \"shape\": [rows] | [rows, cols]} or \"result\" (no dst: "
                               "the core sizes it), given exactly when %s.%s has a fit_output" % (name, fo_m["name"]))
            elif not fit or call is not None or calls is not None or "fit_source" in cv or "shards" in cv:
                problem(where, "fit_output is a fit of its own: no call, calls, fit_source or shards, and fit true")
            else:
                extra["fit_output"] = {"method": fo_m["name"], "arrays": copy.deepcopy(fo_arrays),
                                       "dst": dict(fo_dst) if isinstance(fo_dst, dict) else fo_dst}
        if "calls_first" in cv:
            # nn2a W8: the calls build the state before its fit (no call is digested: the fitted state is)
            if cv["calls_first"] is not True or calls is None or not fit:
                problem(where, "calls_first takes true, with \"calls\" and a fit (the calls run before the fit)")
            else:
                extra["calls_first"] = True
        fixture = cv.get("fixture", t.get("fixture", "shared") if name != e["name"] else e.get("fixture", "shared"))
        if fixture not in FIXTURES:
            problem(where, "fixture %r (%s)" % (fixture, " | ".join(FIXTURES)))
            continue
        e["_verify"] = {
            "estimator": name, "fixture": fixture, "fit_method": fm["name"] if fit else "",
            "fit_form": fit_form_of(t, fm) if fit else "xy", "before_fit": bool(fit and "conformance_before_fit" in t),
            "gpu_only": cv.get("gpu_only") is True or "cpu" not in t.get("_devices", ["cpu"]),
            "construct": _verify_values(name, construct, where + " construct", t["params"]),
            "refs": _verify_refs(t, cv.get("refs", {}), len(makes), where + " refs"),
            "makes": makes, "grid": grid, "fit_keywords": fit_keywords, "call": call}
        e["_verify"].update(extra)
        if "fit_output" in extra:
            # lane verify-forms: the lane's fit is that method (fit_transform); its fixture is not read
            e["_verify"]["fit_method"] = extra["fit_output"]["method"]


#: genfix3 (lane core-verify-commands W-VC2, 2026-12-07): core/schema/verify_lanes.json, THE CORE VERIFY'S OWN LANES
#: (the old single-family verify commands' cases: graph., distributed., partitioned.). Not an estimator file: load_all
#: skips it in the estimator walk and `check_verify_lanes` reads it. Top level {"source", "lanes"}; each lane is a
#: `conformance_verify` form (VERIFY_KEYS but "none": a lane of this file runs) whose "estimator" builds it, plus
#:   "lane"     its name (the verify lane's name, reference key "estimator:<lane>"; no schema class of that name)
#:   "same_as"  another lane of this file whose digest this lane's must equal in the same run (core VerifyLane.same_as)
#:   "expect"   {"values": [numbers], "atol": number >= 0}, or a list of them: the analytic oracle of the digested
#:              call's first numeric field (core VerifyLane's leading expectations: expect_values / expect_tolerances,
#:              one entry per oracle); a lane with one states every value of its estimator's conformance_construct.
#:              An oracle with "name" judges that output's values, whole, instead (a CSR result's "data"), or with
#:              "text" in place of "values" a TEXT output's exact text (`lane_expect_oracles`)
#:   "profile", "old_case": which old command and case it stands for (core/verify_profiles.mojo runs a profile by the
#:              lane name's prefix; read by no generator)
VERIFY_LANES_FILE = "verify_lanes.json"
VERIFY_LANE_KEYS = (VERIFY_KEYS - {"none"}) | {"lane", "same_as", "expect", "profile", "old_case",
                                              # where an estimator-form lane's expect comes from, as a function
                                              # lane states it (tools/ops/gen_verify_table.py reads it for the
                                              # expectations listing): two lanes were refused for stating it
                                              "expect_source",
                                              # lane w520-v1 (2026-12-20): the CPU route rerun (B2) and the riders
                                              # (B3): `_rider_lanes`, `_cpu_rerun`
                                              "cpu_rerun", "digests",
                                              # lane w526 (2026-12-21): true when `verify --quick` runs the lane
                                              # besides the first lane of each family (MNIST-12, the models' one)
                                              "quick",
                                              # audit w530-t16a: a fit-only lane's fitted attributes' values, worked
                                              # by hand on its fixture (`_expect_attributes`)
                                              "expect_attributes"}


#: audit w530-t16a: the keys of one "expect_attributes" entry: the attribute's name ("of"), its values (row-major), the
#: tolerance (0: the same float64 bits), its dtype (F32 / F64 / I32 / I64) and its shape (extents; -1 any); a TEXT
#: attribute's entry is {"of", "contains": [phrases]} instead (lane w732)
EXPECT_ATTRIBUTE_KEYS = {"of", "values", "tolerance", "dtype", "shape", "note"}
#: audit w749a: the name under which an "expect_attributes" entry states the fitted state's notices (the name a
#: function's RESULT gives its own notices field: core/result_array.mojo RESULT_NOTICES)
EXPECT_NOTICES = "notices"


def _expect_attributes(x, w, by_class):
    """audit w530-t16a: a verify lane's "expect_attributes": [{"of": attribute, "values": [numbers], "tolerance":
    number >= 0, "dtype": "F32" | "F64" | "I32" | "I64", "shape": [extents]}], the answers of its fitted attributes
    worked by hand on its fixture, judged in the run by core/verify_run.mojo `_attributes_judge` (the attribute read
    through mojolearn_estimator_attribute) beside the digest. Only a FIT-ONLY lane (no "call", no "calls": its digest is
    the fitted state, whose attributes the run reads after it), of an attribute its estimator's schema declares, and,
    as an "expect" lane, stating its whole construction. The cleaned list, or None with the problem recorded.
    Lane w699c (2026-12-22): calls that BUILD the state before its fit ("calls_first": AutoARIMA's search) and makes
    the construction names by reference (ParticleFilter's model) leave the digest the fitted state's, so such a lane
    states attributes too (core/verify_run.mojo `_fixture_fit_digest`: one path judges the attributes after the fit).
    Audit w748a (2026-12-23), AN ATTRIBUTE AFTER A METHOD CALL: a MULTI-CALL lane ("calls", each call with its own
    arrays) states attributes too; they are read from the lane's own state after its LAST call (core/verify_run.mojo
    `_calls_digest`), beside whatever its calls' outputs are judged by. That is how a test reads an attribute a
    method call sets (KDTree.execution_ after a query: where the query ran and by which route). Only the one-call
    form ("call") stays refused: its digest is the call's output and its state is the fixture's shared fit."""
    ex = x.get("expect_attributes")
    if x.get("call"):
        problem(w, "expect_attributes judges a lane's own state: a fit-only lane's after its fit, a multi-call lane's "
                   "(\"calls\") after its last call; the one-call form (\"call\") reads none")
        return None
    e = by_class.get(x.get("estimator")) or {}
    declared = {a.get("name") for a in e.get("attributes") or [] if isinstance(a, dict)}
    # lane w695b, AN ITEM OF A CONTAINER ATTRIBUTE: "of" may be "<attribute>.<item>" for an attribute the schema
    # declares as a container or a list (its "container" / "list"): the item's field of the attribute's PRESENTED
    # RESULT (named by its key for a "named" container, "tree_.value"; by its part for a "csr" one,
    # "connectivities_.indptr" / ".indices" / ".data"; by its index otherwise, "classes_.0"), judged as any
    # attribute's values (core/verify_run.mojo `_attributes_judge`). A general rule of every container
    # attribute; an item name is not checked here (the run refuses one the attribute does not present, in words)
    containers = {a.get("name") for a in e.get("attributes") or []
                  # (lane w1373: and a meta-estimator's RESULT attribute, "cv_results_.mean_train_score")
                  if isinstance(a, dict) and (a.get("container") or a.get("list") or a.get("result"))}
    if any(isinstance(m, dict) and m.get("name") == "sparsify" for m in e.get("methods") or []):
        # lane w1107: coef_ after `sparsify` is presented as a CSR record ("coef_.data", ...), before it and after
        # `densify` as one field of its own name ("coef_.coef_")
        containers.add("coef_")
    for o in ex if isinstance(ex, list) else []:
        of = o.get("of") if isinstance(o, dict) else None
        if isinstance(of, str) and "." in of:
            attribute, _, item = of.partition(".")
            if attribute in containers and item:
                declared.add(of)
    if not isinstance(ex, list) or not ex:
        problem(w, "expect_attributes is a nonempty list of {of, values, tolerance, dtype, shape} or {of, contains}")
        return None
    texts = {a.get("name") for a in e.get("attributes") or [] if isinstance(a, dict) and a.get("dtype") == "text"}
    out = []
    for o in ex:
        # audit w749a: an entry may be one column's ("column": "cpu" | "gpu": only that library judges it,
        # core/verify_types.mojo VERIFY_EXPECT_ON_CPU / _ON_GPU), and "notices" names the state's fit notices (the
        # warnings mojolearn_estimator_notice answers, read as one TEXT field: core/verify_run.mojo
        # `_attributes_judge`), which an entry states by a phrase ("contains") or as absent ("absent": true). It is
        # how a test reads that a GPU library says a part ran on the CPU (core/host_ran.mojo) and the CPU library
        # says nothing.
        if isinstance(o, dict) and o.get("column", "cpu") not in ("cpu", "gpu"):
            problem(w, "expect_attributes entry %r: column is \"cpu\" or \"gpu\"" % (o,))
            return None
        if isinstance(o, dict) and o.get("absent") is True:
            # (lane w876: or a declared attribute this fit does not have, scikit-learn's coef_path_ of
            # Lars(fit_path=False): its read is refused as an AttributeError; never an item of a container)
            if (set(o) - {"of", "absent", "note", "column"}
                    or (o.get("of") != EXPECT_NOTICES and (o.get("of") not in declared or "." in o["of"]))):
                problem(w, "expect_attributes entry %r is {of: \"notices\" or an attribute %s declares, absent: true, "
                           "column}" % (o, x.get("estimator")))
                return None
            out.append({k: o[k] for k in ("of", "absent", "column") if k in o})
            continue
        if isinstance(o, dict) and "contains" in o:
            # lane w732: the phrases a TEXT attribute holds (a boosting model's model_)
            phrases = o["contains"]
            if (set(o) - {"of", "contains", "note", "column"}
                    or (o.get("of") not in texts and o.get("of") != EXPECT_NOTICES) or not isinstance(phrases, list)
                    or not phrases or not all(isinstance(t, str) and t for t in phrases)):
                problem(w, "expect_attributes entry %r is {of: a text attribute %s declares or \"notices\", "
                           "contains: [phrases], column}" % (o, x.get("estimator")))
                return None
            out.append(dict({"of": o["of"], "contains": list(phrases)},
                            **({"column": o["column"]} if "column" in o else {})))
            continue
        values = o.get("values") if isinstance(o, dict) else None
        tol = o.get("tolerance", 0.0) if isinstance(o, dict) else None
        if (not isinstance(o, dict) or set(o) - EXPECT_ATTRIBUTE_KEYS - {"column"} or o.get("of") not in declared
                or not isinstance(values, list) or not values
                # audit w1012a: "inf" / "-inf" beside the numbers, compared as the same float64 bits (a missing distance's)
                # audit w1116a: "nan" too, beside numbers under a tolerance (a fixed estimate's NaN row and column in a
                # covariance): core/verify_run.mojo `_same_value` passes a stated NaN only against a NaN answer whatever
                # the tolerance is, as a function test's "nan" (lane w601a); an infinity still needs tolerance 0
                or not all((isinstance(v, (int, float)) and not isinstance(v, bool)) or v in ("inf", "-inf", "nan")
                           for v in values)
                or not isinstance(tol, (int, float)) or isinstance(tol, bool) or tol < 0
                or (tol > 0 and any(isinstance(v, str) and v != "nan" for v in values))
                or o.get("dtype", "F64") not in ("F32", "F64", "I32", "I64")
                or not isinstance(o.get("shape", []), list)
                or not all(isinstance(s, int) and not isinstance(s, bool) for s in o.get("shape", []))):
            problem(w, "expect_attributes entry %r is {of: an attribute %s declares, values: [numbers], tolerance: a "
                       "number >= 0, dtype: F32 | F64 | I32 | I64, shape: [ints]}" % (o, x.get("estimator")))
            return None
        entry = {"of": o["of"], "values": [v if isinstance(v, str) else float(v) for v in values],
                 "tolerance": float(tol)}
        if "dtype" in o:
            entry["dtype"] = o["dtype"]
        if "shape" in o:
            entry["shape"] = [int(s) for s in o["shape"]]
        if "column" in o:
            entry["column"] = o["column"]  # audit w749a
        out.append(entry)
    cc = e.get("conformance_construct") or {}
    given = x.get("construct") if isinstance(x.get("construct"), dict) else {}
    by_ref = x.get("refs") if isinstance(x.get("refs"), dict) else {}
    stated = own_names(e, list(given) + list(by_ref))
    unstated = sorted(k for k in cc if k not in stated)
    if unstated and "construct_of" not in x:
        problem(w, "an expect_attributes lane states its whole construction; %s's conformance_construct would add %s: "
                   "give each in construct (null for the default)" % (x.get("estimator"), ", ".join(unstated)))
        return None
    return out


#: lane verify-in-core (2026-12-08; Andrew: "MOVE EVERYTHING TO CORE AND RUN INSIDE CORE ... DO NOT USE OLD PYTHON ONLY
#: CODE"): core/schema/verify_lanes.d/*.json, fragments of this file (same top level {"source", "lanes"}), one per family
#: of the old Python verify's lanes (tools/identity_lanes/*.py, bindings/mojolearn/_verify_api_*.py) moved into the core
#: verify; a lane name is unique across the file and every fragment. Besides the estimator lanes above, a fragment (or
#: the file) holds FUNCTION lanes: {"lane": its own name (reference key "function:<lane>"), "function": the public
#: function's path, "values": [case values], "arrays": [case arrays] (the forms of a function's conformance case in
#: capi/tests/conformance.d' X records), "note", "old_case", "profile", "cost_allow"}: one public function verified
#: under as many lanes as the old verify had cases (core VerifyLane.function_path). A lane that needs an estimator
#: state gives "verify" instead of values and arrays: the multi-call form of a function's conformance.verify as
#: capi/tests/conformance.d' X records hold it ({"makes": [{"estimator", "construct", "fit", "fit_arrays"}],
#: "calls", "values" (a {"key", "ref"} names a make or a call's output), "arrays", "digest", "skip_fields"}).
VERIFY_LANES_DIR = "verify_lanes.d"
VERIFY_FUNCTION_LANE_KEYS = {"lane", "function", "values", "arrays", "verify", "note", "old_case", "profile",
                             "cost_allow", "expect_refusal",
                             # lane verify-in-core round 2 (sub-lane P): the key of the FLOAT / INT / TEXT value the
                             # tamper moves when the lane gives no numeric array (core VerifyLane.tamper_value)
                             "tamper_value",
                             # doors-device-audit (B): a function lane equal to another lane of the run, and a
                             # function lane run inside a caller-held resident scope (core VerifyLane.same_as /
                             # .resident)
                             "same_as", "resident",
                             # 2026-12-15: the lane's EXPECTED ANSWER, the word an estimator lane of this file has
                             # ("expect"), in the form a function's outputs take: a conformance case's `expect` list
                             # ({"name": an output, "values" ("nan" / "inf" / "-inf" as text), "tolerance", "dtype",
                             # "shape", "text", "contains"}), judged in the lane's one call by the same statements a
                             # case-sourced function lane carries (tools/ops/gen_verify_table.py `expectation_lines`;
                             # core/verify_run.mojo `_answer_check`). The estimator form's leading oracle cannot state
                             # a NaN (`_leading_check`: a NaN never passes) nor name an output. "expect_source": where
                             # the values come from (a definition worked by hand, never this library's output), read
                             # by the expectations listing (`expectation_origin`)
                             "expect", "expect_source",
                             # lane w520-v1 (B3/B5): the riders of a function lane (`_rider_lanes`)
                             "digests",
                             # lane w682c (THE WRITE-BACK): the arrays the call writes in place that the lane reads back
                             # after it, by key (core VerifyLane.written_arrays: each buffer whole, judged by "expect"
                             # under its key and digested; a refused call must leave it as given). An array of the lane
                             # may carry "strides": its element stride per axis, any sign (VerifyLane.strided_keys)
                             "written"}

#: lane w520-v1 (B3, 2026-12-20): THE RIDERS. A lane may carry "digests": a list of OTHER digested calls of its one fit,
#: each recorded and judged under its own name ("lane") and reference. An estimator lane's item: {"lane", "call" (one
#: method call on the fitted state, the "call" form), optional "note", "old_case", "expect" (its own oracle), "batch"};
#: a function lane's item: {"lane", "digest": "make:<k>" (that make's member digest after the owner's run), "note",
#: "old_case"}. `_rider_lanes` writes each item as a whole lane of its own: the owner's source with the item's words in
#: place of the owner's call, digest, name and description, marked as the owner's rider ("fit_of": the index's
#: VERIFY_LANE_OWNERS), so a rider selected alone still runs whole and the coverage reads it as before;
#: tools/ops/gen_verify_table.py `check_riders` proves one fit, and the core verify runs a rider's call on its owner's
#: fitted state. The ORDER of an owner's items is the order its riders' calls run on the one fit.
#: lane w520-d2a: an item of a MULTI-CALL owner gives "digest_call" (the index of the owner's call it digests) in place
#: of "call" (`_rider_lanes`)
RIDER_ESTIMATOR_ITEM_KEYS = {"lane", "call", "digest_call", "note", "old_case", "expect", "batch"}
RIDER_FUNCTION_ITEM_KEYS = {"lane", "digest", "note", "old_case"}
#: the owner's words a rider never inherits: its riders, its name and description, its own call and digest checks
RIDER_DROPPED_WORDS = ("digests", "lane", "note", "old_case", "expect", "expect_source", "same_as", "call", "batch",
                       "cpu_rerun")


#: lane w710 (Andrew, 2026-12-22: "defaults should be deterministic ... even seeds for most functions should be
#: deterministic"): THE DEFAULT TWICE. An estimator or function lane with "default_twice": true (its seed None or left
#: out) is written as three lanes: itself; "<lane>.again", the same call at once again; and "<lane>.later", the same
#: call after every other lane of its kind has run. Both twins are held to the first by same_as (core
#: VerifyLane.same_as), so a default that reads entropy, a clock, an address or what ran before it fails one of them.
#: One form for every seeded family (core/schema/verify_lanes.d/default_twice.json), never a copy per estimator.
#: The words a twin does not repeat: the first lane's description and the answer it is judged by.
DEFAULT_TWICE_DROPPED_WORDS = ("note", "old_case", "expect", "expect_source", "expect_attributes", "quick")
#: a lane carrying one of these is no default-twice lane: it is a twin already, has riders, or gives no digest
DEFAULT_TWICE_REFUSED_WORDS = ("same_as", "digests", "expect_refusal", "cpu_rerun")


def _default_twice_lanes(listed):
    """`listed` ([(path, k, lane)]) with each "default_twice" lane's two twins written as whole lanes (the note above):
    ".again" right after it, ".later" after every listed lane. A malformed one is a problem and gets no twin."""
    out, later = [], []
    for path, k, x in listed:
        if not isinstance(x, dict) or "default_twice" not in x:
            out.append((path, k, x))
            continue
        base = {key: value for key, value in x.items() if key != "default_twice"}
        out.append((path, k, base))
        refused = [word for word in DEFAULT_TWICE_REFUSED_WORDS if word in x]
        if x["default_twice"] is not True or not isinstance(x.get("lane"), str) or refused:
            problem("%s %s" % (path.name, x.get("lane")), "default_twice takes true, on a named lane that gives no %s"
                    % " / ".join(DEFAULT_TWICE_REFUSED_WORDS))
            continue
        twin = {key: value for key, value in base.items() if key not in DEFAULT_TWICE_DROPPED_WORDS}
        for suffix, when, into in ((".again", "at once again", out), (".later", "after the other lanes", later)):
            into.append((path, k, dict(twin, lane=x["lane"] + suffix, same_as=x["lane"],
                                       note="the unseeded call of %s %s: the same digest" % (x["lane"], when))))
    return out + later


def _rider_lanes(listed):
    """`listed` ([(path, k, lane)]) with each owner's "digests" items written as whole lanes right after it (module
    note THE RIDERS), and {rider name: owner name}. A malformed item is a problem and is left out."""
    out, owner_of = [], {}
    for path, k, x in listed:
        if not isinstance(x, dict) or "digests" not in x:
            out.append((path, k, x))
            continue
        w = "%s %s" % (path.name, x.get("lane"))
        items = x["digests"]
        base = {key: value for key, value in x.items() if key != "digests"}
        out.append((path, k, base))
        if not isinstance(items, list) or not items:
            problem(w, "digests is a nonempty list of the lane's other digested calls")
            continue
        function = "function" in x
        allowed = RIDER_FUNCTION_ITEM_KEYS if function else RIDER_ESTIMATOR_ITEM_KEYS
        for item in items:
            if not isinstance(item, dict) or not _keys(item, allowed, w + " digests") or not isinstance(
                    item.get("lane"), str):
                continue
            rider = {key: value for key, value in base.items() if key not in RIDER_DROPPED_WORDS}
            if function:
                digest = item.get("digest")
                if not isinstance(digest, str) or not re.fullmatch(r"make:\d+", digest) or not isinstance(
                        x.get("verify"), dict) or not x["verify"].get("makes"):
                    problem(w, "a function lane's digests item names one make (\"digest\": \"make:<k>\") of a lane "
                               "whose verify makes states")
                    continue
                rider["verify"] = dict(x["verify"], digest=digest)
                rider.update({key: value for key, value in item.items() if key != "digest"})
            elif "calls" in x:
                # lane w520-d2a: a MULTI-CALL owner (its sized or generated arrays live in its calls). Its rider is the
                # owner's run with ONE OTHER CALL digested ("digest_call": k): the rider lane is the owner's calls with
                # only call k marked "digest", so selected alone it runs the same calls on the same arrays and digests
                # call k, and the core verify takes call k's digest from the owner's one run (core/verify_run.mojo
                # `_calls_digest`). A digested fit of the lane's own state is that fitted state's digest, as the fit-only
                # lane digested it before
                calls = x["calls"]
                dk = item.get("digest_call")
                if ("call" in item or not isinstance(dk, int) or isinstance(dk, bool) or not 0 <= dk < len(calls)
                        or not isinstance(calls[dk], dict)):
                    problem(w, "a multi-call lane's digests item names one of its calls (\"digest_call\": the index of "
                               "a call of the lane), and no \"call\" of its own")
                    continue
                if calls[dk].get("digest") or "fit_output" in x or "expect_refusal" in x or "peer" in x:
                    problem(w, "digests item %s digests the lane's own digested call, or the lane has a fit output, a "
                               "refusal or a peer of its own" % item["lane"])
                    continue
                # (lane w1031: nor a call's own "expect": the owner judges it, once)
                rider["calls"] = [{key: value for key, value in c.items() if key not in ("digest", "expect")}
                                  if isinstance(c, dict) else c for c in calls]
                rider["calls"][dk] = dict(rider["calls"][dk], digest=True)
                rider.update({key: value for key, value in item.items() if key != "digest_call"})
            else:
                if not isinstance(item.get("call"), dict) or "digest_call" in item:
                    problem(w, "an estimator lane's digests item gives its one call (\"call\"; \"digest_call\" only "
                               "on a lane with calls)")
                    continue
                if "fit_output" in x or "expect_refusal" in x:
                    problem(w, "a lane with riders digests one call of its plain fit (no calls, fit_output or "
                               "refusal of its own)")
                    continue
                if isinstance(x.get("call"), dict) and x["call"].get("method") == item["call"].get("method") and \
                        x["call"] == item["call"]:
                    problem(w, "digests item %s repeats the lane's own call (a duplicate)" % item["lane"])
                    continue
                rider.update(item)
            owner_of[item["lane"]] = x.get("lane")
            out.append((path, k, rider))
    return out, owner_of


def _cpu_rerun(x, w):
    """Lane w520-v1 (B2): a lane's "cpu_rerun" (true, or {"threaded": false, "call": k}) as the generator's form
    {"values": [device='cpu' first, then threaded=False when asked], "call": the MAKE call k whose values take them,
    -1 the lane's own construction} (core VerifyLane.cpu_rerun_keys), or None after a problem."""
    cr = {} if x["cpu_rerun"] is True else x["cpu_rerun"]
    calls = x.get("calls") or []
    if (not isinstance(cr, dict) or set(cr) - {"threaded", "call"} or ("threaded" in cr and cr["threaded"] is not False)
            or ("call" in cr and not (isinstance(cr["call"], int) and not isinstance(cr["call"], bool)
                                      and 0 <= cr["call"] < len(calls) and isinstance(calls[cr["call"]], dict)
                                      and "make" in calls[cr["call"]]))):
        problem(w, "cpu_rerun is true or {\"threaded\": false, \"call\": the index of a MAKE call of the lane}")
        return None
    values = [{"key": "device", "kind": "str", "text": "cpu"}]
    if "threaded" in cr:
        values.append({"key": "threaded", "kind": "bool", "integer": 0})
    return {"values": values, "call": int(cr.get("call", -1))}


#: the non-finite answers an estimator lane's expect may state, as words (JSON has no NaN or infinity): the table
#: writes each as its IEEE word (gen_verify_table.mojo_f64) and core/verify_run.mojo `_leading_check` passes a NaN
#: expectation only against a NaN answer, an infinity only against itself (lane w601a: torch's NaN mean over no kept
#: target, identity.session-torch.ce-all-ignored)
EXPECT_NONFINITE_WORDS = ("nan", "inf", "-inf")
#: lane w930a: the columns a named oracle may be stated for (tools/ops/gen_verify_table.py EXPECT_COLUMN_BITS)
EXPECT_COLUMN_WORDS = ("cpu", "gpu", "metal", "not_metal")


def lane_expect_oracles(ex):
    """An estimator lane's "expect" ({"values": [...], "atol": a number >= 0}, or a nonempty list of them) as the
    list of oracles the table writes, each value a float or one of EXPECT_NONFINITE_WORDS kept as its word; None when
    it is malformed. Audit w692a (2026-12-23): an oracle may name a RESULT field of the digested call ("name": a
    nonempty field name, not a form field '@...'); it then states that field WHOLE (its every element, row-major), the
    field a conformal estimator's predict_interval answers after its y_pred (tools/ops/gen_verify_table.py
    `oracle_lines`); without a name it is the leading form (the call's first numeric field, its leading values).
    Lane w695b: a named oracle of a TEXT field states its exact text in place of values ({"name", "text": a string},
    core VERIFY_EXPECT_TEXT: HFConfig.get's JSON text, which no numeric read reaches). Lane w719: a named oracle may
    state its field's extents alone ({"name", "shape": [extents]}, core VERIFY_EXPECT_SHAPE): what the definition
    fixes of an answer whose values are drawn (the rows a ShuffleSplit tests: how many, never which). A named oracle of
    a TEXT field of several values states them with a newline after each ({"name", "contains": a string}, core
    VERIFY_EXPECT_CONTAINS, which reads the field's NULs as newlines: a predict of text labels); "text" reads the first
    value only. Lane w930a: any named oracle may be one column's ("column": a word of EXPECT_COLUMN_WORDS): the other
    columns' libraries pass over it (core/verify_run.mojo `_entry_here`)."""
    oracles = ex if isinstance(ex, list) else [ex]
    if not oracles:
        return None
    out = []
    for o in oracles:
        if isinstance(o, dict) and "column" in o:
            one = lane_expect_oracles({key: value for key, value in o.items() if key != "column"})
            if one is None or "name" not in o or o["column"] not in EXPECT_COLUMN_WORDS:
                return None
            out.append(dict(one[0], column=o["column"]))
            continue
        import verify_files  # (tools/ops: a sibling, read here only)
        if verify_files.is_file_or_digest(o):
            # lane w1035: a file the test wrote, an output that is its SHA-256, a digest of stated bytes
            held = verify_files.read_file_or_digest(o)
            if held is None:
                return None
            out.append(held)
            continue
        if isinstance(o, dict) and "relation" in o:
            # lane w1035: a relation the answer must hold where its values are drawn (tools/ops/verify_relations.py)
            import verify_relations  # (tools/ops: a sibling, read here only)
            held = verify_relations.read_relation(o)
            if held is None or o.get("name", "").startswith("@"):
                return None
            out.append(held)
            continue
        if not isinstance(o, dict) or set(o) - {"values", "atol", "name", "text", "shape", "contains", "absent"}:
            return None
        if "name" in o and not (isinstance(o["name"], str) and o["name"] and not o["name"].startswith("@")):
            return None
        if "absent" in o:
            # lane w749b: a named RESULT field the digested call must NOT answer ({"name", "absent": true}, core
            # VERIFY_EXPECT_ABSENT, the form a function lane's entries already take: tools/ops/gen_verify_table.py
            # `expectation_lines`): a function's `notices` absent, so a lane states that a call reported no CPU work
            if set(o) != {"name", "absent"} or o["absent"] is not True:
                return None
            out.append({"name": o["name"], "absent": True})
            continue
        if "text" in o:
            if set(o) != {"name", "text"} or not isinstance(o["text"], str):
                return None
            out.append({"name": o["name"], "text": o["text"]})
            continue
        if "contains" in o:
            if set(o) != {"name", "contains"} or not isinstance(o["contains"], str) or not o["contains"]:
                return None
            out.append({"name": o["name"], "contains": o["contains"]})
            continue
        if "shape" in o:
            if (set(o) != {"name", "shape"} or not isinstance(o["shape"], list)
                    or not all(isinstance(s, int) and not isinstance(s, bool) and s >= 0 for s in o["shape"])):
                return None
            out.append({"name": o["name"], "shape": list(o["shape"])})
            continue
        values = o.get("values")
        atol = o.get("atol", 0.0)
        if not isinstance(values, list) or not values:
            return None
        for v in values:
            number = isinstance(v, (int, float)) and not isinstance(v, bool)
            if not number and v not in EXPECT_NONFINITE_WORDS:
                return None
        if not isinstance(atol, (int, float)) or isinstance(atol, bool) or atol < 0:
            return None
        oracle = {"values": [v if isinstance(v, str) else float(v) for v in values], "atol": float(atol)}
        if "name" in o:
            oracle["name"] = o["name"]
        out.append(oracle)
    return out


def _stated_note(x):
    """Lane w1035: where the values an estimator verify test states come from: its "expect_source" and every note of it
    (the words check_verify_test_words.py reads its derivation in), for a test that states an answer (its "expect", its
    "expect_attributes" or a call's "expect"), else "". The record carries it as "note", as a function test's carries
    "expect_source": tools/ops/gen_verify_table.py `lane_expectations` and tools/ops/verify_method_coverage.py read it.
    Nothing of it reaches a table the library is built from."""
    import check_verify_test_words as words  # (tools/ops: a sibling, read here only)
    calls = x.get("calls") if isinstance(x.get("calls"), list) else []
    if not (x.get("expect") or x.get("expect_attributes") or any(isinstance(c, dict) and c.get("expect") for c in calls)):
        return ""
    source = x.get("expect_source")
    return " ".join(([source] if isinstance(source, str) and source else []) + list(words._notes(x)))


def check_verify_lanes(estimators, functions=()):
    """Rule zero of core/schema/verify_lanes.json (VERIFY_LANES_FILE note): [{"name": lane, "verify": the resolved
    conformance_verify form with "same_as", "expect" ([{"values", "atol"}], one per oracle)}] in the file's order, for
    `conformance_text` ("verify_lanes", capi/tests/conformance.d' V records, which tools/ops/gen_verify_table.py
    emits as estimator lanes after the schema's)."""
    # lane verify-in-core (2026-12-08): the file and every fragment of core/schema/verify_lanes.d/ (one per family of
    # the old Python verify's lanes, so lanes are added without touching one shared file), in that order
    paths = [SCHEMA_DIR / VERIFY_LANES_FILE] if (SCHEMA_DIR / VERIFY_LANES_FILE).exists() else []
    paths += sorted((SCHEMA_DIR / VERIFY_LANES_DIR).glob("*.json"))
    listed = []
    for path in paths:
        doc = parse_json(path)
        if doc is None:
            continue
        if not _keys(doc, {"source", "lanes"}, path.name):
            continue
        if not isinstance(doc.get("lanes"), list):
            problem(path.name, "lanes is a list of lanes")
            continue
        listed += [(path, k, x) for k, x in enumerate(doc["lanes"])]
    listed = _default_twice_lanes(listed)  # lane w710: each "default_twice" lane's two twins
    listed, owner_of = _rider_lanes(listed)  # lane w520-v1 (B3): each owner's "digests" items as lanes of their own
    classes = {e.get("name") for e in estimators}
    by_class = {e.get("name"): e for e in estimators if isinstance(e, dict)}  # an expect lane's conformance_construct
    names = [x.get("lane") for _p, _k, x in listed if isinstance(x, dict)]
    fpaths = {str(f.get("_path")) for f in functions if isinstance(f, dict)}
    pseudo, extras, function_lanes = [], [], []
    for path, k, x in listed:
        w = "%s lanes[%d]" % (path.name, k)
        if isinstance(x, dict) and "function" in x:
            # lane verify-in-core: a FUNCTION lane (VERIFY_FUNCTION_LANE_KEYS note)
            if not _keys(x, VERIFY_FUNCTION_LANE_KEYS, w):
                continue
            name = x.get("lane")
            if not isinstance(name, str) or not name or "\n" in name or name in fpaths or names.count(name) != 1:
                problem(w, "lane %r is a name of its own (one line, no function path, once in the files)" % (name,))
                continue
            if x["function"] not in fpaths:
                problem("%s %s" % (path.name, name), "function %r is no public function path" % (x["function"],))
                continue
            if not isinstance(x.get("values", []), list) or not isinstance(x.get("arrays", []), list):
                problem("%s %s" % (path.name, name), "values and arrays are lists of case values and case arrays")
                continue
            if "verify" in x and (not isinstance(x["verify"], dict) or x.get("values") or x.get("arrays")):
                problem("%s %s" % (path.name, name), "verify is one object (the function conformance.verify form: "
                        "makes, calls, values, arrays, digest), given instead of values and arrays")
                continue
            tv = x.get("tamper_value")
            if tv is not None:
                # lane verify-in-core round 2: the value the tamper moves names a float / int / str value of the lane
                # (audit extras-into-core, 2026-12-09: or a texts value, whose first digit moves in its item: core
                # verify_run.mojo `_bump_value`)
                vals = list(x.get("values", [])) + list((x.get("verify") or {}).get("values", []))
                if not any(isinstance(v, dict) and v.get("key") == tv and v.get("kind") in ("float", "int", "str",
                                                                                             "texts")
                           for v in vals):
                    problem("%s %s" % (path.name, name), "tamper_value %r names no float, int, str or texts value of "
                            "the lane" % (tv,))
                    continue
            if "same_as" in x and (x["same_as"] == name or x["same_as"] not in names):
                problem("%s %s" % (path.name, name), "same_as %r names no other lane of the files" % (x["same_as"],))
                continue
            if "resident" in x and x["resident"] is not True:
                problem("%s %s" % (path.name, name), "resident takes true (the lane runs inside a resident scope of "
                        "its thread)")
                continue
            expect = x.get("expect")
            if expect is not None and (not isinstance(expect, list) or not expect or not all(
                    isinstance(e, dict) and isinstance(e.get("name"), str) and e["name"] for e in expect)
                    or not isinstance(x.get("expect_source"), str) or not x["expect_source"]
                    or x.get("expect_refusal")):
                problem("%s %s" % (path.name, name), "expect is a list of a conformance case's expectations "
                        "({\"name\": an output, \"values\", \"tolerance\", ...}) with its expect_source (where the "
                        "values come from), on a lane that expects no refusal")
                continue
            # audit w684a (2026-12-23): an AFTER call of the verify form may state its own expect list (judged on that
            # call's RESULT fields: tools/ops/gen_verify_table.py `function_verify_lines`); the lane's expect_source
            # then says where those values come from
            after_expects = [c.get("expect") for c in ((x.get("verify") or {}).get("after") or [])
                             if isinstance(c, dict) and "expect" in c]
            if any(not isinstance(e, list) or not e or not all(isinstance(i, dict) and isinstance(i.get("name"), str)
                                                                 and i["name"] for i in e) for e in after_expects):
                problem("%s %s" % (path.name, name), "an after call's expect is a list of a conformance case's "
                        "expectations ({\"name\": an output of the call, \"values\", \"tolerance\", ...})")
                continue
            if after_expects and (not isinstance(x.get("expect_source"), str) or not x["expect_source"]
                                  or x.get("expect_refusal")):
                problem("%s %s" % (path.name, name), "an after call's expect needs the lane's expect_source (where "
                        "the values come from), on a lane that expects no refusal")
                continue
            if expect is None and not after_expects and "expect_source" in x:
                problem("%s %s" % (path.name, name), "expect_source states where an expect list comes from: "
                        "give the expect list")
                continue
            # lane w682c: "written" names arrays of the lane; an array's "strides" one integer per axis of its shape
            # (rows / cols: [rows] or [rows, cols])
            lane_arrays = [a for a in x.get("arrays", []) if isinstance(a, dict)]
            written = x.get("written")
            if written is not None and (not isinstance(written, list) or not written or not all(
                    isinstance(k, str) and any(a.get("key") == k for a in lane_arrays) for k in written)):
                problem("%s %s" % (path.name, name), "written lists keys of the lane's arrays (the arrays the call "
                        "writes in place, read back after it)")
                continue
            bad_strides = [a.get("key") for a in lane_arrays if "strides" in a and not (
                isinstance(a["strides"], list) and all(isinstance(s, int) and not isinstance(s, bool)
                                                       for s in a["strides"])
                and len(a["strides"]) == len(a.get("shape") or ([a.get("rows")] + ([a["cols"]] if a.get("cols")
                                                                                     else []))))]
            if bad_strides:
                problem("%s %s" % (path.name, name), "array %s's strides are one integer element stride per axis of "
                        "its shape" % bad_strides[0])
                continue
            # lane w695b: a make's "construct_of" (another estimator's own verify construct) is resolved here as a
            # function's conformance.verify form resolves it (tools/ops/gen_function_schema.py `check_verify_form`) and
            # an estimator lane's make does (`_construct_of`): the table reads "construct" only, so a lane's make kept
            # as given was made with no values (identity.judged.tokenizer-for: TrainedBpeVocabulary() refused "missing
            # 1 required positional argument: 'tokens'")
            fn_verify = dict(x.get("verify") or {})
            fn_makes, resolved = fn_verify.get("makes"), True
            if isinstance(fn_makes, list) and any(isinstance(m, dict) and "construct_of" in m for m in fn_makes):
                fn_verify["makes"] = []
                for m in fn_makes:
                    if isinstance(m, dict) and "construct_of" in m:
                        wm = "%s %s" % (path.name, name)
                        if "construct" in m:
                            problem(wm, "construct_of replaces construct")
                            resolved = False
                            break
                        construct = _construct_of(by_class, m["construct_of"], wm)
                        if construct is None:
                            resolved = False
                            break
                        m = dict({k: v for k, v in m.items() if k != "construct_of"}, construct=construct)
                    fn_verify["makes"].append(m)
            if not resolved:
                continue
            # lane w833: a make's "refs" ({param: REF}, an estimator lane's make form) to the makes before it, so a function
            # lane hands over a meta-estimator; resolved as an estimator lane's (`_verify_refs`)
            if isinstance(fn_verify.get("makes"), list) and any(
                    isinstance(m, dict) and "refs" in m for m in fn_verify["makes"]):
                held = []
                for k, m in enumerate(fn_verify["makes"]):
                    if isinstance(m, dict) and "refs" in m:
                        m = dict(m, refs=_verify_refs(by_class.get(m.get("estimator")) or {}, m["refs"], k,
                                                      "%s %s make %d refs" % (path.name, name, k)))
                    held.append(m)
                fn_verify["makes"] = held
            function_lanes.append({"name": name, "function": x["function"], "values": list(x.get("values", [])),
                                   "arrays": list(x.get("arrays", [])), "verify": fn_verify,
                                   "expect_refusal": str(x.get("expect_refusal") or "")})
            if written is not None:
                function_lanes[-1]["written"] = [str(k) for k in written]
            if expect is not None:
                function_lanes[-1]["expect"] = [dict(e) for e in expect]
            if expect is not None or after_expects:
                function_lanes[-1]["expect_source"] = x["expect_source"]
            if tv is not None:
                function_lanes[-1]["tamper_value"] = str(tv)
            if "same_as" in x:
                function_lanes[-1]["same_as"] = str(x["same_as"])  # doors-device-audit (B)
            if x.get("resident") is True:
                function_lanes[-1]["resident"] = True  # doors-device-audit (B)
            if name in owner_of:
                function_lanes[-1]["fit_of"] = owner_of[name]  # lane w520-v1 (B3/B5): a rider of its owner
                if function_lanes[-1]["verify"].get("digest") is None:
                    problem("%s %s" % (path.name, name), "a function rider digests one make")
            continue
        if not isinstance(x, dict) or not _keys(x, VERIFY_LANE_KEYS, w):
            continue
        name = x.get("lane")
        if not isinstance(name, str) or not name or "\n" in name or name in classes or names.count(name) != 1:
            problem(w, "lane %r is a name of its own (one line, no schema class, once in the files)" % (name,))
            continue
        w = "%s %s" % (path.name, name)
        if not isinstance(x.get("estimator"), str):
            problem(w, "estimator names the schema class that builds the lane")
            continue
        extra = {}
        if "same_as" in x:
            # lane w520-v1 (B1.10, 2026-12-20): or a schema estimator, whose OWN lane (its conformance case) is the one
            # named: the explicit-specification lane is held to GEE's own lane instead of a twin of it written here
            # (tools/ops/gen_verify_table.py `table_text` then checks the name is a lane of the whole table)
            if x["same_as"] == name or (x["same_as"] not in names and x["same_as"] not in classes):
                problem(w, "same_as %r names no other lane of the files and no schema estimator's own lane" % (
                    x["same_as"],))
                continue
            extra["same_as"] = x["same_as"]
        if name in owner_of:
            extra["fit_of"] = owner_of[name]  # lane w520-v1 (B3): a rider of its owner (`_rider_lanes`)
        if "quick" in x:
            # lane w526: `verify --quick` runs this lane too (tools/ops/gen_verify_table.py VERIFY_LANE_QUICK)
            if x["quick"] is not True:
                problem(w, "quick takes true (verify --quick runs the lane besides the first lane of each family)")
                continue
            extra["quick"] = True
        if "cpu_rerun" in x:
            rerun = _cpu_rerun(x, w)  # lane w520-v1 (B2): the CPU route rerun, in place of a device='cpu' twin
            if rerun is None:
                continue
            extra["cpu_rerun"] = rerun
        if any(isinstance(c, dict) and "expect" in c for c in x.get("calls") or []) and "construct_of" not in x:
            # lane w1031: a lane whose calls state their own outputs states its whole construction, as an expect lane does
            cc = (by_class.get(x["estimator"]) or {}).get("conformance_construct") or {}
            given = own_names(by_class.get(x["estimator"]) or {}, [
                k for part in (x.get("construct"), x.get("refs")) if isinstance(part, dict) for k in part])
            unstated = sorted(k for k in cc if k not in given)
            if unstated:
                problem(w, "a lane whose calls state an expect states its whole construction; %s's conformance_construct "
                           "would add %s: give each in construct (null for the default)" % (x["estimator"],
                                                                                         ", ".join(unstated)))
                continue
        if "expect" in x:
            ex = x["expect"]
            # (2026-12-15) one oracle or a list of them, each its own leading expectation with its own tolerance
            # (identity.fn-statespace-uc.predict: steps 0 and 1 within 1e-5, all 23 values within 1e-4)
            oracles = lane_expect_oracles(ex)
            if oracles is None:
                problem(w, "expect is {\"values\": [one or more numbers, or \"nan\" / \"inf\" / \"-inf\"], \"atol\": a "
                           "number >= 0, \"name\": optional, a RESULT field of the digested call stated whole}, or "
                           "{\"name\", \"text\": a TEXT field's exact text}, or {\"name\", \"contains\": a TEXT field's "
                           "values, a newline after each}, or a \"relation\" of tools/ops/verify_relations.py, or a file's "
                           "or a digest's statement of tools/ops/verify_files.py, a named one "
                           "with an optional \"column\" (cpu, gpu, metal or not_metal), or a nonempty list of them")
                continue
            # (2026-12-15) an oracle is a value from outside the library for the call the row states, so the row
            # states its whole construction: a value of the estimator's conformance_construct the row leaves out is
            # filled in by `check_conformance_verify` and would build another model than the one the oracle is of
            # (identity.fn-statespace-uc.predict was UnobservedComponents with seasonal 2 beside its 'local level',
            # and answered that model's step 1, 0.0, against statsmodels' -0.25). Write the value, or null for the
            # default
            cc = (by_class.get(x["estimator"]) or {}).get("conformance_construct") or {}
            given = x.get("construct") if isinstance(x.get("construct"), dict) else {}
            by_ref = x.get("refs") if isinstance(x.get("refs"), dict) else {}
            stated = own_names(by_class.get(x["estimator"]) or {}, list(given) + list(by_ref))
            unstated = sorted(k for k in cc if k not in stated)
            if unstated and "construct_of" not in x:
                problem(w, "an expect lane states its whole construction; %s's conformance_construct would add %s: "
                           "give each in construct (null for the default)" % (x["estimator"], ", ".join(unstated)))
                continue
            extra["expect"] = oracles
        if "expect_attributes" in x:
            # audit w530-t16a: a fit-only lane's fitted attributes' values, worked by hand (`_expect_attributes`)
            judged = _expect_attributes(x, w, by_class)
            if judged is None:
                continue
            extra["expect_attributes"] = judged
        note = _stated_note(x)
        if note:
            extra["note"] = note
        cv = {key: value for key, value in x.items() if key in VERIFY_KEYS}
        pseudo.append({"name": name, "_file": path.name, "conformance_verify": cv})
        extras.append(extra)
    check_conformance_verify(pseudo, functions, classes=estimators)
    out = []
    for e, extra in zip(pseudo, extras):
        if "_verify" not in e:
            continue  # its problem is recorded
        if "expect" in extra and not (e["_verify"].get("calls") or e["_verify"].get("call")):
            problem("%s %s" % (path.name, e["name"]), "expect checks a digested call's output: give \"calls\"")
            continue
        v = dict(e["_verify"])
        v.update(extra)
        out.append({"name": e["name"], "verify": v})
    # lane verify-in-core: the function lanes after the estimator lanes (gen_verify_table writes them after every
    # function lane of the conformance cases)
    out += function_lanes
    return out


def conformance_text(estimators, digest, verify_lanes=None):
    fx = fixtures()
    out = {"generated": "tools/ops/gen_member_schema.py from core/schema/*.json; do not edit",
           "schema_hash": digest, "fixture": fx["shared"], "fixtures": fx,
           "estimators": [conformance_entry(e) for e in estimators],
           # genfix3 (W-VC2): core/schema/verify_lanes.json's lanes (`check_verify_lanes`), read by gen_verify_table only
           "verify_lanes": list(LOADED["verify_lanes"] if verify_lanes is None else verify_lanes),
           # lane adapter-split-key: the per-output cut (a method's "split_by_attribute"), one case per estimator that
           # fits several label outputs together (counts: the key's attribute's values); every language's generated
           # conformance test replays it through its generated method and checks the parts' count and shapes
           "split_outputs": split_cases(estimators, fx["shared"])}
    return record_lines_json(out)  # lane json-compact: compact, one record per line (was indent=2)


#: lane adapter-split-key: the second label output of a split case (the first is the shared fixture's y_codes): three
#: classes, so the parts differ in width (2 and 3) and a cut at the wrong offset shows
SPLIT_SECOND_OUTPUT = (0, 0, 1, 1, 2, 2, 0, 0, 1, 1, 2, 2)


def split_cases(estimators, shared):
    """The split cases (lane adapter-split-key): for each estimator fitting a rows x outputs label y together
    ("y_outputs") with a method cut by "split_by_attribute": {"estimator", "method", "attribute" (the key's attribute),
    "rows", "cols", "x" (the shared fixture's, row-major), "outputs" 2, "y" (rows x 2 row-major float64 labels: y_codes,
    then SPLIT_SECOND_OUTPUT), "counts" [2, 3]}; each language also fits the first column alone and expects the whole
    (rows, 2) answer.
    lane fault-arms (2026-12-09; lane adapter-split-key's owed item): a META made from one nested estimator handle
    (its generic case a whole skip, "nested") has a case too when SPLIT_NESTED_BASE names its base: the case carries
    "nested": {"param": the estimator param, "estimator": the base class, made with its defaults}, and every language's
    replay makes the base first, then the META with that handle (MultiOutputClassifier(estimator=KNeighborsClassifier()))
    and frees the base after the construction (the META clones it); "whole": false, since such a META fits only a 2-D
    label matrix (no one-output answer to compare). Cases without "nested" have "whole": true."""
    out = []
    codes = list(shared["y_codes"])
    second = list(SPLIT_SECOND_OUTPUT)
    if len(second) != shared["rows"] or len(codes) != shared["rows"]:
        raise SchemaError("split_cases: SPLIT_SECOND_OUTPUT has %d rows, the shared fixture %d"
                          % (len(second), shared["rows"]))
    y = []
    for a, b in zip(codes, second):
        y += [float(a), float(b)]
    by_name = {x.get("name"): x for x in estimators}
    for e in estimators:
        nested = SPLIT_NESTED_BASE.get(e["name"])
        why = skip_reason(e)
        if nested is not None:
            base = by_name.get(nested[1])
            if why != "nested" or base is None or skip_reason(base) or not any(
                    nested_param(p) and p.get("name") == nested[0] for p in e.get("params", [])):
                raise SchemaError("split_cases: SPLIT_NESTED_BASE %s: %s is no nested param of a META whose base %s "
                                  "is served" % (e["name"], nested[0], nested[1]))
        elif not e.get("y_outputs") or why:
            continue
        for m in e["methods"]:
            sb = m.get("split_by_attribute")
            if isinstance(sb, str) and "c_pending" not in m:
                case = {"estimator": e["name"], "method": m["name"], "attribute": sb, "rows": shared["rows"],
                        "cols": shared["cols"], "x": list(shared["x"]), "outputs": 2, "y": y,
                        "counts": [len(set(codes)), len(set(second))], "whole": nested is None}
                if nested is not None:
                    case["nested"] = {"param": nested[0], "estimator": nested[1]}
                out.append(case)
    return out


#: lane fault-arms (2026-12-09): the META estimators whose split case is made from a nested base (`split_cases`):
#: {class: (its estimator param, the base class, made with its defaults)}. KNeighborsClassifier is the base because its
#: own split case already runs on the same fixture in every language (its per-output counts are the META's).
SPLIT_NESTED_BASE = {"MultiOutputClassifier": ("estimator", "KNeighborsClassifier")}


# (lane thin2-core, 2026-12-09: the C copy of these cases, capi/tests/conformance.h, and its writers
# conformance_c_text / fixture_c_lines / construct_c_lines / c_string / c_double / CONSTRUCT_KIND_CODES are deleted:
# the C smoke reads capi/tests/conformance.d at startup (capi/tests/conformance_load.h, the same field rules), as
# every other language's runner does. The last commit with them: c647e7a0cd.)


# ---- MADE_BY CANNOT DANGLE (genfix 2026-12-07)
# (lane old-python-core r3 G, 2026-12-08: the comparison of every estimator's signature, defaults, method keywords,
# aliases and names rules with the old package's Python classes (bindings/mojolearn/*.py read with ast, lane
# ADAPTER-GEN item 6; C7, C8, C9) is gone with that package: the schema is the one source; its provenance "python"
# key is retired too, lane legacy-py 2026-12-10)


def made_by_problems(estimators, function_paths=None):
    """genfix (2026-12-07): "made_by": [...] states a class whose Python __init__ took the door's internal values (a
    Program is Program(session, info), made only by Session.capture / load_program / load_training): its C signature is
    [] with no params, and each name must resolve to what makes it in the schema: "<Estimator>.<method>" with a state
    output of this class (C55 kind_name), or a named constructor "<Estimator>" that constructs it, or a function path
    of the function schemas. One text per difference."""
    problems = []
    by_name = {x.get("name"): x for x in estimators}
    if function_paths is None:
        function_paths = LOADED["function_paths"]  # (genfix round 5: the loaded function schemas' paths)
    for e in estimators:
        if "made_by" in e:
            mb = e["made_by"]
            if not isinstance(mb, list) or not mb or e.get("signature") != [] or e.get("params"):
                problems.append("%s: made_by lists what makes a class whose C signature is [] with no params" % e["name"])
            for maker in mb if isinstance(mb, list) else []:
                owner, _, method = str(maker).partition(".")
                target = by_name.get(maker)
                makes = target is not None and target.get("constructs") == e["name"]
                if not makes and method and owner in by_name:
                    makes = any(isinstance(m, dict) and m.get("name") == method and any(
                        isinstance(o, dict) and o.get("kind") == "state" and o.get("kind_name") == e["name"]
                        for o in m.get("outputs") or []) for m in by_name[owner].get("methods", []))
                if not makes and maker not in function_paths:
                    problems.append("%s: made_by %r makes no %s (no method with its state output, named constructor "
                                    "or function)" % (e["name"], maker, e["name"]))
        # (genfix, kept from the signature comparison: a keyword with "form_of" is the C form of an array of the method)
        for m in e.get("methods", []):
            arrays = [a.get("name") for a in m.get("arrays", []) if isinstance(a, dict)] if isinstance(m, dict) else []
            for q in m.get("params", []) if isinstance(m, dict) else []:
                if isinstance(q, dict) and "form_of" in q and q["form_of"] not in arrays:
                    problems.append("%s.%s(%s): form_of names no array of the method" % (e["name"], m["name"],
                                                                                         q["name"]))
    return problems


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    try:
        estimators, functions, constants, digest = load_all()
        # lane w55-schema-tables: the table is the packed modules of `packed_outputs` (the rows per unit, their single
        # form, the decoder, the index, the dispatch and the table's public words)
        outputs = dict(packed_outputs(estimators))
        outputs.update({HOOKS_OUT: hooks_text(estimators),
                        HASH_OUT: hash_text(digest), PACKAGE_VERSION_OUT: package_version_text(),
                        C_OUT: c_text(estimators, digest),
                        API_OUT: manifest_text(estimators, digest, functions, constants),
                        INTERNAL_OUT: internal_text(estimators, digest)})
        # (lane cases-one, 2026-12-10: capi/tests/conformance.json is no output; gen_function_schema.py builds the
        # member conformance document in memory with `conformance_text` and writes capi/tests/conformance.d)
    except (SchemaError, ValueError, KeyError, StopIteration) as e:
        print("gen_member_schema: %s" % e)
        return 1
    # (lane old-python-core r3 G: the SIGNATURE, CONSTANT and MODULES comparisons with the old Python package are gone
    # with it; what stays is the schema's own cross references)
    drift = made_by_problems(estimators, frozenset(str(f.get("_path")) for f in functions if isinstance(f, dict)))
    for problem_text in drift:
        print("REFERENCE %s" % problem_text)
    differ = 0
    for path, text in outputs.items():
        old = path.read_text() if path.exists() else None
        if args.check:
            if old != text:
                print("SCHEMA %s differs from core/schema/*.json: run python3 tools/ops/gen_member_schema.py"
                      % path.relative_to(SRC))
                differ += 1
        elif old != text:
            path.write_text(text)
            print("gen_member_schema: wrote %s" % path.relative_to(SRC))
    for path in stale_rows(outputs):
        # a rows module of a unit the map no longer has (or renamed): nothing imports it once this run's files are in
        if args.check:
            print("SCHEMA %s is a rows module no unit of tools/ops/capi_units.json has: run python3 "
                  "tools/ops/gen_member_schema.py" % path.relative_to(SRC))
            differ += 1
        else:
            path.unlink()
            print("gen_member_schema: removed %s" % path.relative_to(SRC))
    print("gen_member_schema: %d estimators, %d functions, %d constants, %d files differ, %d reference problems"
          % (len(estimators), len(functions), len(constants), differ, len(drift)))
    return 1 if differ or drift else 0


if __name__ == "__main__":
    sys.exit(main())

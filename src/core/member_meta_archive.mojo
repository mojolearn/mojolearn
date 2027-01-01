# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
"""THE META-ESTIMATOR MODEL FILE (lane META-SAVE, 2026-12-06): every meta-estimator the C library makes by name
(Voting*, Stacking*, OneVsRestClassifier, CalibratedClassifierCV, MultiOutput*, Bagging*, AdaBoost*, GridSearchCV,
RandomizedSearchCV, RFE) SAVED TO BYTES and LOADED BACK through the C library's model file entries
(mojolearn_model_save / _load / _format, mojolearn_estimator_model_format), so that every language can persist a fitted
meta-estimator and the Python adapter can pickle one.

Also the model file of every other fitted estimator with no format of its own (`meta_walk_class`, a rule; lanes w696b,
w723): the same walk over the state itself, which its state blob already was.

THE DEFECT IT ENDS (sfix-restore-RESULT.md doubt 1): a META state's export walk hands out HANDLES of its nested states,
which mean nothing in another process; the bytes form refused them.

THE FOUR ENTRY BODIES (the C entries call these; each hands anything that is not a META state or a META file to the
existing core/archive_member_entry.mojo body unchanged, so every other class pays one family compare or one 16-byte
compare):
  meta_model_save_into(plan, record, state, buf, cap)   mojolearn_model_save's two-call protocol (built once, kept on
                                                          the record between the sizing call and the copy, as
                                                          `archive_model_save_into` keeps a plain file)
  meta_model_load(bytes, length, device)                 mojolearn_model_load: a META file, or any other format
  meta_model_format(bytes, length)                       the format tag, without loading
  meta_class_format(name)                                mojolearn_estimator_model_format (and GEN's manifest)

THE FORMAT "mojolearn-meta-1". Every number is an int64 word, little-endian (a float64 by its bits); a TEXT or RAW is an
int64 byte count, the bytes, then zero bytes up to the next multiple of 8; every item starts at a multiple of 8 from the
file's first byte. I64S / F64S / TEXTS are an int64 count, then that many words / TEXTs.

  FILE     the 16 ASCII bytes "mojolearn-meta-1" | int64 version 7 (no other is read) | int64 the file's byte length
           | NAMED (depth 0) | CLASSES | int64 the byte CLASSES starts at (the file's last word)
  CLASSES  (version 7) int64 n | n x (TEXT class, int64 its schema word: core/saved_class_words.mojo), the top state's
           class first: the classes whose settings or states the file holds, and the class a None of theirs stands for.
           A load compares each with its own before anything is made. n 0: bytes a state blob holds (its head names
           them), or that this library reads back itself
  NAMED    a state made by name, its settings and (the top) its fit:
           TEXT class | int64 fitted (1 the top, 0 a nested estimator's settings, META_MARK_HELD a state no fit made:
           THE STATES NO FIT MADE below) | int64 n | n x (TEXT key, VALUE)
           | int64 g | g x (int64 grid dict, TEXT key, int64 count, count x VALUE)    the search's param grid
           | I64S fold train | I64S train ends | I64S fold test | I64S test ends          folds given after construction
           | (fitted only) I64S fitted shape | int64 L | L x LABELS | (version 3) int64 the dtype of the fit's numeric
           labels (-1: none, text labels or no labels) | (version 4) int64 the fit's y was a matrix (1, 0) | TEXTS the
           fit's feature names (feature_names_in_; none given: 0) | int64 their convention
           (core/admission_feature_names.mojo FEATURE_NAMES_*) | (version 5) int64 the fit's input was copied (1, 0)
           | MEMBER (depth + 1)
  VALUE    int64 kind | int64 number bits | int64 integer | int64 cols | TEXT text | F64S numbers | TEXTS keys
           (the integer of an estimator value is 0: its state is the CHILD below)
           | I64S exact | TEXTS texts | (version 4) I64S extents | int64 element dtype (-1 unsaid; SchemaValue.shape /
           .elem_dtype) | int64 h | h x (int64 marker: -1 'drop', -2 'passthrough', 0 none,
           1 a CHILD NAMED follows: the nested estimator's own settings, recursively; 2 a CHILD FOREIGN follows: the
           nested estimator's state blob, written by the library that made it; (version 6) 3 an int64 place follows: ONE
           OBJECT NAMED TWICE below; 4 a CHILD NAMED with the nested estimator's settings and fit follows, then a CHILD
           NAMED of its class and the settings a set_params gave it that WAIT for its next fit (lane w784))
  LABELS   int64 dtype (MEMBER_F64 / _I64 words, or MEMBER_LABELS_TEXT, | MEMBER_TEXT_OBJECTS when the fit's labels
           were objects: lane w15-audit) | I64S words | RAW text (TEXT classes: the count NUL-ended values in class order)
  MEMBER   a fitted member state, its walk (the nested states of a META member recursively):
           TEXT class (the public class of its family and kind; "" a kind no class names) | int64 family | int64 kind
           | int64 classes (MEMBER_IMPORT_DONE's) | I64S class counts | F64S NEW words (the existing packed form: the
           words the state was made with and every call carries; of a META its kind word alone: the others name a plan
           store entry of the saving process) | int64 present (0: no state, nothing follows)
           | int64 B | B x BLOCK
  BLOCK    int64 name (the block to import it under; -2, first and only when the class counts are more than the bytes
           before it: one zero byte a class, read by no member) | int64 form | form 0: int64 rows, int64 cols, int64 dtype, RAW
           bytes (rows x cols elements, row-major) | form 1 (META_BLOCK_NESTED of a META only): int64 n | n x (int64
           mark: 1 a CHILD MEMBER follows; 2 a CHILD FOREIGN follows: the nested state's model file, written by the
           library that made it)
  CHILD    int64 byte length | that many bytes (a multiple of 8)
  FOREIGN  (version 2, lane meta-rest) int64 library word (core/member_state_table.mojo MEMBER_STATE_LIBRARY of the
           library that wrote it) | int64 family | int64 kind | RAW that library's bytes (a state blob in a VALUE, a
           "mojolearn-meta-1" model file in a MEMBER's nested states)

THE ORDER (fixed, documented): a NAMED's values in the record's order, each ESTIMATOR / ESTIMATOR_LIST value's handles
in their order; a MEMBER's blocks in its EXPORT-by-index order (core/ensemble_member.mojo `_walk_blocks` for a META:
nested states first, then its own words, then its scalars), which is its IMPORT order; a META's nested states in
member order (a stack's final last; a unit kind's units; a search's refitted best; an RFE's final estimator).

ONE BODY: the save is `_save_named` / `_save_member`, the load `_load_named` / `_load_member`, recursive over the member
ops (EXPORT by index, IMPORT, NEW) and the record (class, settings); no saver per META class. A META member answers
the two ops the walk needs that the ABI has no word for: its nested states with their plans (`meta_state_view`) and
the plan a nested state of a saved family and kind is made on (`meta_state_nested_plan`), then the saved words
(`meta_state_nested_words`).

THE LOAD (nothing is recomputed: every fitted word comes from the file):
  1. each nested estimator's settings (a CHILD NAMED) is made by name first, by THE construction every C state takes
     (core/member_host_params.mojo `member_host_named_state`), minted, and its handle put into its parent's value
     (with what the handle is, `member_host_nested`, as the C library resolves a caller's handle);
  2. the parent is made by name from those values (a META's admission clones them, as at its first construction),
     then the children are the parent's own, live until it is freed (`_own_named`);
  3. the top META state IMPORTs its walk: each nested state is made with NEW on the plan the META holds for it
     (`meta_state_nested_plan`: the family and kind the file names must be the ones the META was admitted with) and
     the saved NEW words, its own walk imported (the last block with MEMBER_IMPORT_DONE, its classes and counts),
     recursively; then the META's blocks in order, META_BLOCK_NESTED taking the new states' handles;
  4. the record keeps the saved fitted shape and labels (classes_ as the fit kept them), so the loaded state predicts,
     scores and labels as the saved one did: THE SAME BITS (the nested states hold the saved fitted words, the META
     the saved weights, pairs, draws, tables; no fit, no draw, no admission of a fit runs).

HOSTILE OR TRUNCATED BYTES are refused in words BEFORE a read past the buffer: the file's length word must equal the
bytes given; every count and length is checked against what remains (a count never sizes a list larger than the
bytes left could hold); a CHILD's length must fit in what remains of its parent; nesting deeper than
META_ARCHIVE_DEPTH_CAP is refused; a class name that is not an estimator this library describes and serves is refused
in words (a member's class must also be the family and kind the file names, and the META must hold that family and
kind there); a block's bytes must be its rows x cols elements of its dtype; a node ends with its last item, no byte after
it. A refused load frees everything it made.

THE NESTED ESTIMATORS' SETTINGS AT SAVE: a nested handle that is still live gives its current settings (what Python's
pickle of the meta-estimator holds: the estimator object as it is now); a freed one is read from the copy the META kept
at construction (`MemberSchemaRecord.nested_index / _keys / _values`, the first unused entry of its class); a freed
nested META whose own nested handles are freed too cannot be read (its record is gone) and is refused in words, as is
a freed splitter or scorer specification (`cv`, `scoring`): keep those handles alive until the save (a LOADED state owns
its own: `_load_owns`).

THE FOREIGN CHILD (lane meta-rest, wave 6; AGENTS.md part 4 "No release without CPU and GPU working"; the design of lane
meta-cross's "FOR orchestrator 2"): a meta-estimator of THIS library may hold a nested meta-estimator made by the other
Mojolearn library of the process (a GPU Pipeline holding a Pipeline made with device='cpu': ensemble/meta_admit.mojo
`_meta_nested_foreign`; its plan store entry keeps the pair (u, H), H that library's unfitted copy). Its bytes are
written and read BY THAT LIBRARY, through the forwarded C entries (core/column_forward.mojo `column_forward_bytes` /
`column_forward_load`), never by this library's code reading that library's state:
  in a VALUE (the settings: clone, pickle, model file): a live nested handle of a library this one forwards to is
     saved as its own state blob (its current settings); a freed one whose construction copy is a foreign nested META
     (the plan's pair at that position, core/seam_meta_foreign.mojo) as a state blob of that copy's settings (its own
     nested estimators' copies from H's record), tagged with H's library (the settings format is one body in every
     library, so this library writes it and that library reads it). The load makes it back in that
     library (forwarded mojolearn_state_load) and hands the handle to the outer's construction, which clones it there
     as at its first construction; the handle is freed there after (`_free_handles`).
  in a MEMBER's nested states (the fit): a nested state whose plan names the plan store entry of a pair's H is saved
     by that library as its own model file: a state table entry is minted for the nested state under that library's
     word with H's settings record (fitted), that library's mojolearn_model_save writes it, and the entry is released
     (the nested state is not freed: the outer still holds it). The load has that library load the file (forwarded
     mojolearn_model_load), takes the fitted nested state out of the state it made (a fresh unfitted state of the same
     plan is put in its place) and frees that state there; the outer's IMPORT takes the nested state.
A FOREIGN node whose library word is THIS library's (a file a GPU library saved, loaded in the CPU library it named) is
read here directly; a library this one neither is nor forwards to is refused in words naming it (install it beside
this library).

THE ITERATIVEIMPUTER (lane iterimp-save, 2026-12-10; was refused here "not saved to bytes yet"): its C owner
(x_prep/meta_iterimp_owner.mojo, section THE SAVE) answers EXPORT by index and IMPORT like any META member: its own
blocks (the initial imputer's statistics and fill, the kept / empty / indicator columns, the bounds, the built-in
ridge's packed step words, the steps' features, neighbours and classes, then a head with the counts, the generator word
and the posterior step as they are now) and, with a supplied estimator, META_BLOCK_NESTED: the step states, saved as
CHILD MEMBERs through their own walk (`_iterimp_view`: the owner's steps, `seam_meta_iterimp_steps`, each on the
supplied estimator's plan with its class count) and loaded on the plan the loaded imputer holds
(`_iterimp_step_plan`: `seam_meta_iterimp_nested_plan`, the family and kind checked, the saved NEW words and class
count). The supplied estimator's settings are the NAMED value as for every META (a foreign one by its library: THE
FOREIGN CHILD); its step states are this library's, except over a meta-estimator another library made (lane w35-core:
the imputer's own plan store entry holds that library's clone, pair (0, H), and the owner makes each step on that
library's member): those are written by that library as FOREIGN nodes (`MetaForeignNested`) and loaded through it on
the imputer's step plan (`_load_foreign_nested`). The loaded imputer transforms with the same bits as the saved one.

THE STATES NO FIT MADE (lane w776; `_saves_whole`): a neural block and its weights, a decode state, a decode session, an
optimizer, a Sequential whose parameters were stepped or loaded, a causal language model, a byte language model trainer, a
cross-vendor BatchFeed / Worker. Their state blob held their settings alone, so the weights, the caches, the moments and
the batches were gone after the load and nothing said so. They are saved by the same NAMED node with its fit, the MEMBER's
blocks being the parts the member hands of itself (core/saved_parts.mojo; a Sequential: its model
file, the one block its IMPORT takes, or, lane w800, before anything made its parameters, its layers and configuration, two
blocks of its own: core/sequential_blocks.mojo SEQ_BLOCK_DECLARED), and an estimator value of theirs (a session's block and state, a decode state's
owner, a Worker's feed and trainer, an optimizer's module) is a fitted NAMED too, since the holder uses that very state. A
state a method answered (`allocate_state`, `decode_session`, `CausalLM.load`) has no settings: the values that name the
states it holds are put into its record when it is minted (core/member_state_ops.mojo `_output_values`), and where the
class cannot be made by name without more, the load makes it empty (MEMBER_NEW_BLANK, `_blank`) and the parts fill it.
What a load gives back is a state of its own: the same bits, no caller's array, no open connection.
A layer's weights, a stream's, a point sequence's or a generator's position, a schedule's place and a BatchSource's epoch
are saved so too, and a Program or an ImportedProgram with its parameters and the estimators it calls (lane w1098a: the
loaded one runs in a session of its own). A graph, a Session in use and a SingleCellData with elements have files of their
own: their members refuse the save in words that name them (it wrote their settings, and the load gave back an empty one).

ONE OBJECT NAMED TWICE (lane w776): two estimators given one kernel, a composite whose members share a scaler. A state a
file has written already is not written again: the value holds _MARK_SHARED and its place among the file's nested
estimators, counted as each one ends, and the load gives both holders the one state it made (core/member_state_table.mojo
`member_state_mark_shared`: each holds it, the last one's release frees it). A parameter set through one holder is read
through the other, as on the saved states (core/member_state_ops.mojo `member_state_shared_written`). Only what a caller
saves is written so: a clone copies each nested estimator by itself, as scikit-learn's does. Two estimators in two files
share nothing.

The newest values a state blob holds after its inner bytes go on counting where those ended, so a state both name is one
object too (lane w784; a kernel or a stream of an estimator whose set_params waits for the next fit).

A RandomStream GIVEN AS A SEED (core/seed_stream.mojo): a state blob holds the stream too, at its position, as the one
nested state of the integer value, so the loaded estimator's next fit draws what the saved one's would; estimators that
share the stream still do. A model file (mojolearn_model_save) holds it too: a "mojolearn-meta-1" file in the value, a
class's own file as its member `seed_streams` (lane w784; `_seed_streams`).

A NESTED STATE ON A GPU COLUMN (audit r8-core): saved as its plain save is. The walk's EXPORT carries no device flag,
so every member answers host words (core/member_abi.mojo WHERE THE WORDS LIVE; a device-only block comes down once
inside the member, decomposition/xdecomp_member.mojo `_export_mani`; its device answer needs XDECOMP_MANI_EXPORT_DEVICE,
which no save passes). The old "NOT SERVED: blocks on the device" refusal could never fire; a device view is now refused
as the member's defect (`_save_view`).

NOT SERVED (refused in words): a param grid value that is an estimator.

COPIES (Care): the save copies each exported block ONCE, straight into the growing file (as the plain save's ZIP
framing copies each member once), plus the kept file into the caller's buffer at the copy call (the two-call protocol);
nothing is staged per child. The load reads every block in place from the caller's bytes (borrowed for the call) and
the member's IMPORT copies it once (a block at an address that is not 8-aligned, possible only when the caller's buffer
is not, is copied once more to an aligned buffer first).

SECOND BINARY: compiled into the C library only (it reads the C state table); no state of its own. Cost: once per save
or load, a handful of metadata calls per nested state plus one copy of each block; nothing per call, fit or row of any
other operation. Serial by nature: the walk is one recursive pass over a tree of a few states; each block's copy is one
memcpy.
"""
from std.memory import bitcast, unsafe_memcpy
from core.nan_canon import nan_canon_words  # 2026-12-17: a saved float block's NaN words, the one word
from core.native_archive_write import archive_crc32, archive_zlib  # lane w776: the state blob's checksum
from std.os import getenv  # audit verify-parts K6: MOJOLEARN_VERIFY_TRACE on `_save_template`'s refusal path
from core.abi.abi_core import (
    MemberPlan, MemberCall, MemberMatrix, member_call, member_call_of, MEMBER_OP_EXPORT, MEMBER_OP_IMPORT,
    MEMBER_OP_NEW, MEMBER_OP_FREE, MEMBER_OP_FIT, MEMBER_BLOCK_BY_INDEX, MEMBER_IMPORT_DONE, MEMBER_HOME_HOST,
)
from core.member_dtypes import member_dtype_bytes, MEMBER_F64, MEMBER_I64
from core.abi.abi_series import MEMBER_SERIES_MAJOR
# the label dtype word (version 3)
from core.member_dtypes import MEMBER_F32, MEMBER_I32
from core.abi.abi_core import member_keeps_label_dtype
# lane w696c: `_labels_of_state`
from core.abi.abi_core import MEMBER_BLOCK_SCALARS
from core.abi.abi_given import MEMBER_LABEL_TRANSFORMER
from core.abi.abi_core import MEMBER_BLOCK_FAMILY
from core.abi.abi_core import MEMBER_CAN_CLASSIFIER  # lane w723: `_codes_count`
from core.member_dtypes import MEMBER_U8
from core.member_host_surface import member_host_shape
from core.admission_feature_names import FEATURE_NAMES_EXACT, FEATURE_NAMES_BY_NAME  # version 4's names (a leaf module)
from core.member_families import (
    MEMBER_FAMILY_ENSEMBLE, MEMBER_FAMILY_FORECAST,
    MEMBER_FAMILY_TEXT_FEATURES, MEMBER_FAMILY_NEIGHBORS,
)
from core.member_held_block import MEMBER_BLOCK_HELD
from core.meta_fitted_copy_late import _held_family  # lane w755a: which families' states hold other states (a leaf)
from core.member_host_make import MemberNamed, member_host_nested, member_host_named_refusal
from core.member_host_params import member_host_named_state, member_host_spec_nested_fit
from core.member_schema import schema_find
from core.member_schema_cache import schema_estimator_ref
# lane w55-schema-tables (2026-12-13): the count and each estimator's name, family and kind from the index (`_class_of`
# decodes nothing)
# (lane w622-untangle-hubs: from the directory, core/member_schema_directory_source.mojo: no list compiled here)
from core.member_schema_directory_source import schema_directory
from core.member_schema_directory_read import SchemaDirectory
from core.member_schema_state import MemberSchemaRecord
from core.member_schema_types import (
    SchemaValue, SchemaNested, SCHEMA_VALUE_ESTIMATOR, SCHEMA_VALUE_ESTIMATOR_LIST, SCHEMA_HANDLE_DROP,
    SCHEMA_HANDLE_PASSTHROUGH, SCHEMA_ESTIMATOR_SPEC,
)
from core.member_labels import MemberLabels, MEMBER_LABELS_TEXT, member_labels_text_restore
from core.member_labels_types import MEMBER_TEXT_OBJECTS  # lane w15-audit (item 2): the TEXT classes' form in LABELS
from core.member_lent import lent_len, lent_f64_ptr  # a LENT value's elements, saved where they are (lane care-members)
from core.member_lent import lent_is_f32  # lane parity-wiring (PW-4): a float32 view
from core.member_lent import lent_family_reads  # a nested state's words never name memory (`_words_own_memory`)
from core.member_state_table import (
    MemberStatePtr, member_state_find, member_state_mint, member_state_release, MEMBER_STATE_LIBRARY,
)
from core.member_state_table import member_state_find_held  # lane w50-core: `meta_fitted_meta_clone`'s grid_from
from core.member_state_drop import member_state_unmade
# lane w60a-live-state: the nested states a load keeps for the state it makes (`_construct`)
from core.member_state_table import member_state_mark_owned
# lane w776 (ONE OBJECT NAMED TWICE; A RandomStream GIVEN AS A SEED)
from core.member_state_table import (
    member_state_mark_shared, member_state_hold_more, member_state_streams_seen,
    member_state_streams_note,
)
from core.seed_stream import seed_marked, seed_is_stream, seed_handles, seed_param_name
from core.member_host_params import member_host_lend_specs
# (2026-12-27) `_has_handle`, `_free_handles`, `_named_handles`, `meta_children_orphaned`, `meta_children_free` and
# `meta_children_adopt` are core/meta_children.mojo's (moved unchanged: the state table's mint reads them, and compiled
# this whole file for them); the five read here are imported back.
from core.meta_children import (
    _has_handle, _free_handles, _named_handles, meta_children_orphaned, meta_children_adopt,
)
from core.meta_words import (
    meta_rfe_renews, meta_carrier_renews, meta_iterimp_renews, meta_search_renews, meta_admit_search_serves,
)
from core.seam_meta import (
    seam_meta_state_view, seam_meta_state_nested_plan, seam_meta_state_nested_words, seam_meta_holders_open,
    seam_meta_search_load_best,
)
from core.meta_words import META_BLOCK_SEARCH, meta_admit_handle  # `_search_best`
from core.abi.abi_core import MEMBER_OP_CAPABILITIES
# lane w1072: a class that fits an estimator of its own inside its fit (a boosting's init, RANSACRegressor's estimator)
from core.member_families import MEMBER_FAMILY_CAUSAL, MEMBER_FAMILY_GBDT, MEMBER_FAMILY_LINEAR_EXT
from core.member_handle_words import member_handle_word, member_handle_words_loaded, member_handle_words_saved
from core.nested_start import nested_start_of
from core.meta_words import MetaStateView, META_BLOCK_NESTED, META_ITERIMP, META_MULTI_CLASSIFIER, META_FROZEN
from core.archive_member_entry import (
    archive_model_save_seeded, archive_model_load, archive_model_format, archive_class_format,
)
# lane onnx-port: a class's own load of an ONNX model builds that class (the forests' three classes, Ridge)
from core.archive_member_entry import archive_model_load_class
# lane core-state (rows 15, 19, 21): the state blob, the clone of every state made by name, the class-checked load
from core.archive_member_entry import archive_model_save
from core.host_door_make_api import member_host_clone
from core.member_host_params import member_host_class
# lane w64-r-setparams: a state blob's newest named values given to the loaded state (`_saved_values_apply`)
from core.member_host_params import member_host_set_params
from core.member_host_params import member_host_pending_drop  # audit w80a-state: `_saved_values_apply`
from core.member_schema import _same_value
# lane w776 (THE STATES NO FIT MADE)
from core.member_schema import _bound_by_name
from core.saved_parts import (
    MEMBER_BLOCK_SAVED, MEMBER_SAVED_ASK, MEMBER_SAVED_RELEASE, MEMBER_NEW_BLANK, saved_take_texts,
)
from core.saved_parts import member_saves_parts as _saves_parts
from core.saved_parts import member_saves_whole as _saves_whole
from core.member_notice_category import MEMBER_NOTICE_CATEGORY_USER
from core.state_copy_words import state_load_refusal  # `_load_fit`: a damaged file's refusal, in the user's words
from core.member_families import (
    MEMBER_FAMILY_LM_CAUSAL, MEMBER_FAMILY_CROSS_VENDOR, MEMBER_FAMILY_NN_SEQUENTIAL, MEMBER_FAMILY_NN_LAYER,
    MEMBER_FAMILY_NN_GENERATOR, MEMBER_FAMILY_NN_SESSION, MEMBER_FAMILY_RANDSTREAM,
)
from core.sequential_blocks import SEQ_BLOCK_CHECKPOINT, SEQ_BLOCK_DECLARED
from core.archive_member_entry import archive_sequential_bytes
from core.member_host_make import member_host_adopt, member_host_new_named
from core.member_route_resolve import member_route
from core.member_route_rule import MEMBER_ROUTE_MODE_DEFAULT
from core.member_schema_types import SchemaEstimator, SCHEMA_VALUE_NONE, SCHEMA_VALUE_INT, SCHEMA_VALUE_FLOAT
from core.saved_class_words import saved_class_word, saved_class_changed  # the state blob's words, a class each
from core.member_schema_types import SCHEMA_VALUE_TEXT
from core.member_schema_types import SCHEMA_NAMED_ARRAYS  # lane w80-state-tail: `_blocks_param`
from core.archive_member_common import (
    ARCHIVE_DEVICE_GPU, ARCHIVE_DEVICE_CPU, ARCHIVE_DEVICE_DEFAULT, archive_value_text, archive_named_value,
)
from core.archive_member_common import archive_schema_has  # lane w90a-forward: a class that takes no device
from core.archive_member_common import archive_value_whole, archive_shape_whole
from core.member_param_tree import SCHEMA_VALUE_TREE, tree_check
from core.member_schema_types import SCHEMA_PACK_COUNT_TAIL, SCHEMA_PACK_MATRIX_WORDS
# lane meta-rest (THE FOREIGN CHILD): the other library's bytes of a foreign nested META, and the pairs that name it
from core.column_forward import (
    column_forward_owned, column_forward_bytes, column_forward_load, column_forward_free,
    column_forward_library_words, COLUMN_FORWARD_MODEL_SAVE_ENTRY, COLUMN_FORWARD_MODEL_LOAD_ENTRY,
    COLUMN_FORWARD_STATE_SAVE_ENTRY, COLUMN_FORWARD_STATE_LOAD_ENTRY, COLUMN_FORWARD_ABI_VERSION,
)
from core.seam_meta_foreign import seam_meta_plan_foreign
from core.member_route_rule import member_route_column_name
# lane iterimp-save (module note THE ITERATIVEIMPUTER): its step states through its owner's two reads
from core.seam_verify import seam_meta_iterimp_steps, seam_meta_iterimp_nested_plan

#: The format tag, also the file's first 16 bytes.
comptime META_ARCHIVE_FORMAT = "mojolearn-meta-1"
#: (lane core-state) THE STATE BLOB's tag (its first 16 bytes) and version: `meta_state_bytes` / `meta_state_load`
comptime STATE_BLOB_FORMAT = "mojolearn-state1"
comptime STATE_BLOB_VERSION = 4
#: (lane w776, version 3) where the checksummed bytes start (after the tag, the version, the length and the checksum),
#: and the fewest bytes a blob holds
comptime STATE_BLOB_SUM_FROM = 40
comptime STATE_BLOB_LEAST = 96
#: (lane w64-r-setparams) the state blob's newest-values mark after its inner bytes (`meta_state_bytes`): none; the
#: record's own named values (a fitted state saved in its class's own model file); a waiting replacement's values
comptime STATE_VALUES_NONE = 0
comptime STATE_VALUES_OWN = 1
comptime STATE_VALUES_WAITING = 2
#: Version 2 (lane meta-rest): a nested state of META_BLOCK_NESTED carries a mark (CHILD or FOREIGN) and a VALUE's
#: marker 2 is a FOREIGN node (module note THE FOREIGN CHILD).
#: Version 3: a fitted NAMED carries, after its LABELS, the dtype of the fit's numeric labels: a VotingClassifier (a
#: held classifier, a best_estimator_) fitted on int32 labels answered classes_ and predict in int64 after a load.
#: Version 4 (lane w696c): a fitted NAMED carries, after that word, the rank of the fit's y (a predict of a fit on an
#: n x 1 matrix y answers n x 1) and its feature names with their convention: only a state
#: blob's envelope held them, so `feature_names_in_` of a model saved with mojolearn_model_save was gone after the load
#: and a table's columns were no longer checked by name. A VALUE carries an array parameter's own extents and element
#: type (`SchemaValue.shape`, `.elem_dtype`), so a loaded state's next fit reads the array the saved one was given.
#: Version 5: a fitted NAMED carries, after those, whether the fit's input was copied (`input_copied_`,
#: `fortran_copied_`), which a loaded state answered False. Version 6 (lane w776): a nested estimator's marker may be
#: _MARK_SHARED, and an integer value may hold the RandomStream it was drawn from. Version 7 (audit w1113a): the file ends
#: with the classes it holds, each with its schema word (CLASSES), so a file whose class has another default, parameter or
#: stored attribute here is refused by the class's name; it holds the values its caller gave alone, and the others were
#: read from the new class in silence. This library reads the version it writes and no other.
comptime META_ARCHIVE_VERSION = 7
#: `_Writer.held_for`: what keeps the classes of the bytes being written: nothing (a clone's, which this library reads back
#: itself), a state blob's head, the file's own CLASSES section
comptime _HELD_FOR_NONE = 0
comptime _HELD_FOR_BLOB = 1
comptime _HELD_FOR_FILE = 2
#: The deepest nesting a file may hold (a NAMED's nested settings and a MEMBER's nested states each count one level
#: per CHILD; a Pipeline-free three-deep meta-estimator needs five).
comptime META_ARCHIVE_DEPTH_CAP = 10
#: The most FOREIGN nodes inside one another (`_foreign_inside`: no library writes more than two).
comptime META_FOREIGN_DEPTH_CAP = 4
comptime _MARK_DROP = -1
comptime _MARK_PASSTHROUGH = -2
comptime _MARK_NONE = 0
comptime _MARK_CHILD = 1
#: (lane meta-rest, version 2) a FOREIGN node follows: bytes the library that made the nested estimator wrote
comptime _MARK_FOREIGN = 2
#: (lane w776, version 6) an int64 follows: the place, among the nested estimators that ended before this one, of the
#: state this value names too (module note ONE OBJECT NAMED TWICE)
comptime _MARK_SHARED = 3
#: (lane w784, version 6) two CHILD NAMEDs follow: a nested estimator held with its fit, then the settings that wait for its
#: next fit (`_save_waiting`, `_load_waiting`)
comptime _MARK_WAITING = 4
#: (lane misc-b2) the top NAMED's fitted mark of a SETTINGS HAND-OVER (`meta_settings_save`: check(fit_both=True)
#: rebuilds the estimator in the other column's library from its settings and fits it there): the class and settings
#: only, made by name unfitted on load, for every class (a fitted mark is 1, a nested estimator's settings 0)
comptime META_MARK_SETTINGS = 2
#: (lane w776) the fitted mark of a NAMED whose member's state is more than its settings and was made by no fit
#: (`_saves_whole`): the rest of the node is a fitted one's, and the loaded record says unfitted as the saved one did
comptime META_MARK_HELD = 3
comptime _FORM_RAW = 0
comptime _FORM_CHILDREN = 1
#: (leftovers2) block MEMBER_BLOCK_HELD of a held family: int64 n | n x (int64 mark: 0 none, 1 a CHILD NAMED follows,
#: the held C state's class, settings and, when it holds one, its fit, as the file's top NAMED)
comptime _FORM_NAMED = 2
comptime _BytePtr = MutPointer[UInt8, MutUntrackedOrigin]
#: the k-NN member's `n_classes_per_output_` block (cluster/neighbors_member.mojo NEIGHBORS_BLOCK_CLASSES_PER_OUTPUT), named
#: here as the member's ABI word
comptime _NEIGHBORS_CLASSES_PER_OUTPUT = MEMBER_BLOCK_FAMILY + 24
#: the block of zero bytes, one a class, of a member whose class counts are more than the bytes written before it
#: (`_save_member`); the load skips it. No member's block has a negative name
comptime _BLOCK_CLASS_ROOM = -2
#: a MultiOutputClassifier's block of the same words (ensemble/ensemble_member.mojo META_BLOCK_OUT_CLASSES)
comptime _MULTI_CLASSES_PER_OUTPUT = MEMBER_BLOCK_FAMILY + 20
#: autograd/session_words.mojo: from this kind of the NN_SESSION family on (an ImportedProgram, a GraphIR, a Program, ..) a
#: class is answered by another call and has no construction by name (`_named_or_free`)
comptime _SESSION_KINDS_ANSWERED = 2


# ------------------------------------------------------------------ the four entry bodies


def meta_class_format(name: String) raises -> String:
    """The model file format tag class `name` saves (mojolearn_estimator_model_format): "mojolearn-meta-1" for a class
    this file saves (`meta_walk_class`), else core/archive_member_entry.mojo's answer. Once per ask."""
    if meta_walk_class(schema_find(name)):
        return String(META_ARCHIVE_FORMAT)
    return archive_class_format(name)


def meta_walk_class(index: Int) raises -> Bool:
    """Whether the MODEL FILE of schema estimator `index` is this file's walk (`meta_archive_save`), as its hand-over and
    state blob are: every estimator that is fitted and has no format of its own (`archive_class_format`). RULE, not a
    list of names (lane w723: the list left out over 100 classes, RidgeCV, LogisticRegressionCV, RadiusNeighborsRegressor,
    GaussianNB, LinearSVC, NMF among them, whose save was refused "has no attribute 'save'"): a meta-estimator, a class
    whose fit lives in its member (`_fit_in_member`), or a class with a FIT that is no specification. A named constructor
    is the class it makes. tools/ops/gen_member_schema.py `walk_file_class` is the same rule for the manifest. Once per
    save or ask: one name chain and one pass over the class's methods."""
    if index < 0:
        return False
    var at = index
    if schema_estimator_ref(index)[].constructs >= 0:
        at = schema_estimator_ref(index)[].constructs
    ref e = schema_estimator_ref(at)[]
    if archive_class_format(e.name).byte_length() > 0:
        return False
    if e.family == MEMBER_FAMILY_ENSEMBLE or _fit_in_member(e.family):
        return True
    return e.role != SCHEMA_ESTIMATOR_SPEC and _fits(at)


def _walk_file(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> Bool:
    """Whether the MODEL FILE of a state is this file's walk: a state made by name of a `meta_walk_class`, or (lane
    w1072) a boosting that starts from an estimator, whose class's own file holds trees alone. Once per save."""
    if not record.named():
        return False
    return (plan.family == MEMBER_FAMILY_ENSEMBLE or meta_walk_class(record.index)
            or nested_start_of(plan, state) != 0)


def meta_model_format(bytes: Int, length: Int) raises -> String:
    """The format tag of model file bytes, without loading: "mojolearn-meta-1" for a META file (its first 16 bytes),
    else core/archive_member_entry.mojo `archive_model_format`. Once per ask."""
    if _tagged(bytes, length):
        return String(META_ARCHIVE_FORMAT)
    return archive_model_format(bytes, length)


def meta_model_save_into(plan: MemberPlan, mut record: MemberSchemaRecord, state: Int, buf: Int, cap: Int) raises -> Int:
    """THE TWO-CALL PROTOCOL OF mojolearn_model_save, BUILDING THE FILE ONCE (`meta_model_file_bytes`: every state's, a
    META's and a class's own; lane w784: core/archive_member_entry.mojo had a second copy of this body for the latter).
    Returns the file's length.

      buf == 0   the bytes are built and KEPT on the state's record (`record.save_bytes`), the length answered
      buf != 0   the kept bytes (if any) are taken off the record and copied into buf, else built now; the record
                 keeps nothing after a copy. A buffer shorter than the file is refused in words, nothing written, and
                 the bytes stay kept for the retry

    WHY THE RECORD, AND WHY IT IS SAFE (capi/mojolearn_core.h THREADS): save names a state, and one state is used from
    one thread at a time, so the kept bytes are read and written under the same contract as every other record field.
    STALENESS: a fit, an import and set_params drop the kept bytes; freeing the state frees them. The bytes live from the
    sizing call to the copy (one file's size)."""
    _drop_state_blob(record)  # lane core-state: the record's save_bytes is shared with mojolearn_state_save
    var bytes = List[UInt8]()
    swap(bytes, record.save_bytes)  # the record keeps nothing unless put back below
    if buf == 0 or len(bytes) == 0:
        bytes = meta_model_file_bytes(plan, record, state)
    var n = len(bytes)
    if buf == 0:
        swap(bytes, record.save_bytes)  # kept for the copy call
        return n
    if cap < n:
        swap(bytes, record.save_bytes)  # kept for the retry with a buffer of the length answered
        raise Error("ValueError: mojolearn core C API: mojolearn_model_save: the model file needs " + String(n)
            + " bytes, buf holds " + String(cap))
    if n > 0:
        unsafe_memcpy(dest=_BytePtr(unsafe_from_address=buf), src=bytes.unsafe_ptr(), count=n)
    _ = bytes
    return n


def meta_model_file_bytes(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> List[UInt8]:
    """The model file's bytes of a fitted state, built now and kept nowhere (a META state made by name and a
    `meta_walk_class`: `meta_archive_save`; any other: core/archive_member_entry.mojo `archive_model_save_seeded`), for
    `meta_model_save_into` and a reader that wants the bytes themselves (core/model_sha256.mojo, audit deleted-api-audit
    P2). Either form holds a RandomStream given as a seed, at its position (lane w784: it held the last fit's integer
    alone, so the loaded estimator's next fits were all the last one again). The record's kept save bytes are neither read
    nor dropped. Once per ask.
    A FIT ITS CLASS'S OWN FORMAT HAS NO PLACE FOR (a GaussianMixture of tied, diagonal or spherical covariances or of an
    option its format does not hold, an AgglomerativeClustering of any linkage and metric, a clustering without
    prediction data) is saved as this file's walk, which holds every word of any member: scikit-learn's pickled model
    holds such a fit too. The class's own format is asked first, so every fit it holds keeps it."""
    if not _walk_file(plan, record, state):
        try:
            return archive_model_save_seeded(plan, record, state, _seed_streams(record))
        except error:
            if not archive_walk_serves(String(error), record):
                raise error^
    return meta_archive_save(plan, record, state, True, True)


def meta_model_load(bytes: Int, length: Int, device: Int, foreign: Int = 0) raises -> MemberNamed:
    """mojolearn_model_load's body: a META file (its first 16 bytes) is loaded here (`meta_archive_load`), any other
    format by core/archive_member_entry.mojo `archive_model_load`. The caller mints the state's handle. `foreign`: the FOREIGN
    nodes the bytes are inside of (`_foreign_inside`)."""
    var places = List[Int]()
    return _model_load(bytes, length, device, foreign, places)


def _model_load(bytes: Int, length: Int, device: Int, foreign: Int, mut places: List[Int]) raises -> MemberNamed:
    """`meta_model_load`, with the states a META file's nested estimators became, in the order they ended (`_Reader.ended`),
    answered in `places` for a state blob's last section (`meta_state_load`); left empty for any other format."""
    if _tagged(bytes, length):
        return _archive_load(bytes, length, device, foreign, places)
    var seeds = List[Int]()
    var made = archive_model_load(bytes, length, device, seeds)
    if len(seeds) > 0:
        _seed_streams_restored(made, seeds)
    return made^


def _seed_streams(record: MemberSchemaRecord) raises -> List[Int]:
    """A RandomStream GIVEN AS A SEED (module note) for a class's own model file (lane w784): the seed parameters of
    `record` that name a stream, as the words of a "mojolearn-meta-1" settings file of this class that holds them alone
    (each file item is a whole number of words); empty for an estimator given none, which pays one load and compare while
    no stream was ever given, else one kind compare per value. Once per save."""
    var words = List[Int]()
    if not member_state_streams_seen():
        return words^
    var seeds = MemberSchemaRecord()
    for k in range(len(record.values)):  # small-loop(the state's named values)
        if seed_marked(record.values[k]):
            seeds.keys.append(record.keys[k].copy())
            seeds.values.append(record.values[k].copy())
    if len(seeds.keys) == 0:
        return words^
    seeds.index = record.index
    seeds.name = record.name.copy()
    var bytes = meta_settings_save(MemberPlan(), seeds, 0, True)
    for at in range(0, len(bytes), 8):  # small-loop(one stream's few words)
        var bits = UInt64(0)
        for b in range(8):  # small-loop(the 8 bytes of one word, little-endian)
            bits |= bytes[at + b].cast[DType.uint64]() << UInt64(8 * b)
        words.append(Int(bitcast[DType.int64](bits)))
    return words^


def _seed_streams_restored(mut made: MemberNamed, words: List[Int]) raises:
    """`_seed_streams`' words given back to the loaded state: each seed parameter names a stream of its own again, at the
    saved position, so the next fit draws what the saved estimator's would (the file's integer was the last fit's). Read
    with the checks of every "mojolearn-meta-1" file; a key that is no seed parameter of the class is refused. A refusal
    frees `made`. Once per load of such a file."""
    try:
        var w = _Writer()
        for k in range(len(words)):  # small-loop(one stream's few words)
            w.word(words[k])
        var r = _file_reader(Int(w.bytes.unsafe_ptr()), len(w.bytes))
        var s = _read_settings(r, 0)
        _ = len(w.bytes)  # read in place by the reader above: alive past it (AGENTS.md part 6)
        try:
            r.done("the seed streams")
            for k in range(len(s.keys)):  # small-loop(the seed parameters: one)
                if not (s.settings and seed_marked(s.values[k]) and seed_param_name(s.keys[k])
                        and archive_schema_has(made.record.index, s.keys[k])):
                    raise Error("ValueError: mojolearn: the model bytes are malformed: '" + s.keys[k] + "' of the "
                        + made.record.name + " holds no RandomStream")
        except error:
            _free_handles(s.children)
            raise error^
        _streams_named(made.record, s)
        _own_named(s.children, _named_handles(made.record), List[Int]())
    except error:
        _free_made(made)
        raise error^


def meta_handover_save_into(plan: MemberPlan, mut record: MemberSchemaRecord, state: Int, buf: Int,
                            cap: Int) raises -> Int:
    """THE STATE HAND-OVER of the check driver (lane lack-a2, 2026-12-07; core/check_entry.mojo moves a fitted state
    into the other column's library with these bytes and that library's mojolearn_model_load): the class's own model
    file where the core writes one (a META's "mojolearn-meta-1", a plain class's format: `meta_model_save_into`),
    else THIS FILE'S FORMAT over the state itself ("mojolearn-meta-1": its class and settings, fitted shape, labels and
    its EXPORT-by-index walk, `meta_archive_save`), which `meta_archive_load` makes back by name and IMPORTs. So every
    class made by name whose member answers EXPORT by index and IMPORT has a hand-over, also a configuration whose own
    model file refuses it (a DBSCAN fitted without prediction data) and a class with no fit (a copula).
    The same two-call protocol and record field as `meta_model_save_into` (the bytes built once at the sizing call,
    kept for the copy). Cost: one compare chain by class name per call (twice per check), nothing in any loop."""
    # lane nf-rest (2026-12-12): the bytes are `meta_handover_bytes`'s (one choice for the hand-over, the state blob and
    # the thread checks' digest; was a second copy of the choice here, through `meta_model_save_into`)
    _drop_state_blob(record)  # lane core-state: the record's save_bytes is shared with mojolearn_state_save
    var bytes = List[UInt8]()
    swap(bytes, record.save_bytes)  # the record keeps nothing unless put back below
    if buf == 0 or len(bytes) == 0:
        bytes = meta_handover_bytes(plan, record, state)
    var n = len(bytes)
    if buf == 0:
        swap(bytes, record.save_bytes)  # kept for the copy call
        return n
    if cap < n:
        swap(bytes, record.save_bytes)  # kept for the retry with a buffer of the length answered
        raise Error("ValueError: mojolearn core C API: the state hand-over needs " + String(n) + " bytes, buf holds "
            + String(cap))
    if n > 0:
        unsafe_memcpy(dest=_BytePtr(unsafe_from_address=buf), src=bytes.unsafe_ptr(), count=n)
    _ = bytes
    return n


# ------------------------------------------------------------------ lane core-state (2026-12-07): the state blob, the
# class-checked load and the clone of every state made by name (docs/plans/NOT_IN_CORE_2026-12-07.md rows 15, 19, 21)


def meta_state_bytes(plan: MemberPlan, record: MemberSchemaRecord, state: Int, abi: Int,
                     whole: Bool = False) raises -> List[UInt8]:
    """THE STATE BLOB of any state made by name (row 15: what every adapter's pickle, copy, deepcopy and saved-state
    format held in its own words: Python's dict, Julia's SavedState, Go's Save, Rust's "MOJOLEARN-RS-STATE-1", C++'s, R's
    and MATLAB's save_state; now ONE core
    format every adapter passes as bytes). Format "mojolearn-state1" (STATE_BLOB_FORMAT, module note of this section):

      16 ASCII bytes "mojolearn-state1" | int64 version 4 | int64 the blob's byte length | (version 3, lane w776) int64
      the CRC-32 of every byte after this word (`state_blob_checksum`) | int64 C API version
      | (version 4, lane w1113) int64 the class's own schema word (core/saved_class_words.mojo; versions 1 to 3 held the
      whole library's) | TEXT class (mojolearn_estimator_class's) | int64 n | n x (TEXT class, int64 its schema word), the
      other classes whose settings or states the bytes below hold, each once
      | int64 fitted (1, 0) | int64 device word
      (ARCHIVE_DEVICE_*: the state's own `device` setting) | the fit's record words: int64 y was a matrix, int64 y's
      dtype, TEXTS feature names, int64 their convention, int64 the input was copied | RAW inner bytes

    THE INNER BYTES, by what the state is (the existing core forms, no new walk):
      fitted (or a held family: its fit lives in the member)  the state hand-over (`meta_handover_save_into`'s choice):
          the class's own model file where the core writes one (`archive_model_save`), else "mojolearn-meta-1" over
          the state (a META's recursive archive, any other class's settings, fitted shape, labels and EXPORT-by-index
          walk: `meta_archive_save`)
      a class with no fit (a copula, a GP kernel specification, a schedule)   `meta_archive_save`'s settings form
      unfitted                                                                the settings hand-over (`meta_settings_save`)
    so a blob loads (`meta_state_load`) as the same class, fitted or not, with its settings, grid and folds, its
    labels (TEXT or numeric) and its fitted shape, predicting what the saved state predicts (THE SAME BITS: every
    fitted word comes from the blob). `abi` is the C library's CAPI_ABI_VERSION (the C entry passes it: core does not
    import capi). `whole` (lane w776): a caller's own save, which also holds each RandomStream given as a seed and writes
    an object two values name once; without it (a state remade in another library, whose streams stay the caller's) each
    value stands alone. Once per pickle; the inner bytes copied once into the blob (Care: once per save, no loop)."""
    if not record.named():
        raise Error("ValueError: mojolearn core C API: a state blob reads the schema: the state was made by "
            + "mojolearn_member_new, not by name (make it with mojolearn_estimator_new_named)")
    var fitted = record.fitted or _fit_in_member(plan.family)
    var inner = List[UInt8]()
    # (lane w784: its `ended`, the nested estimators the inner bytes hold, for the tail below, and `classes` for the head)
    var places = _Writer()
    places.held_for = _HELD_FOR_BLOB
    if not fitted and _member_holds(plan, state):
        inner = _archive_bytes(plan, record, state, whole, whole, places)  # lane w776: THE STATES NO FIT MADE (module note)
        fitted = True
    elif fitted:
        inner = _handover_bytes(plan, record, state, whole, places)
    elif _answered_bare(record):
        # lane w1098a: its blob held no setting, was written without a word, and no load could make the class from it
        raise Error("TypeError: cannot save the state of a " + record.name + " that another call answered: it holds what that "
            + "call made and no settings to be made from again. Write it with its own save where the class has one, or make "
            + "it by its constructor")
    elif plan.family != MEMBER_FAMILY_ENSEMBLE and not _fits(record.index):
        # a class with no fit: its settings are its whole state
        inner = _archive_bytes(plan, record, state, whole, whole, places)
        fitted = True
    else:
        inner = _settings_bytes(plan, record, state, whole, places)
    # lane w64-r-setparams (R adapter, box job cpc1-0006, conv_c.py99_{random_forest,extra_trees}_{classifier,regressor}
    # _refused_settings_keep_the_fit: the last fit "was not refused"): THE NEWEST NAMED VALUES the inner bytes do not
    # give back, after them: int64 mark (STATE_VALUES_NONE; STATE_VALUES_OWN: the record's named values, written for a
    # fitted state whose inner bytes are the class's own model file, which holds its parameters in the file's own form,
    # numeric_mode as the mode the state RAN in, so set_params(numeric_mode='typo') of a fitted forest, carried and
    # checked at the next fit as scikit-learn checks it, came back 'identical'; STATE_VALUES_WAITING: the values of a
    # replacement waiting for the next fit, `record.pending`, which no inner form holds) | NAMED (settings mark: its
    # class and named values, nested estimators as CHILD NAMEDs; a held family's waiting NAMED has no settings mark,
    # its nested estimators fitted NAMEDs: lane w80-state-tail). R copies a model by save / load before each
    # set_params (R values are not shared), so its next set_params and its refit (the core's clone) read what the load
    # gave back. `meta_state_load` sends the values that differ to the loaded state's set_params. CARE: once per save, a
    # few words per named value; a state blob whose inner bytes are "mojolearn-meta-1" and nothing waits: one word
    var values_mark = STATE_VALUES_NONE
    if record.pending != 0:
        values_mark = STATE_VALUES_WAITING
    elif fitted and not _tagged(Int(inner.unsafe_ptr()), len(inner)):
        values_mark = STATE_VALUES_OWN
    # the NAMED is written apart, before the head, which names the classes it holds too (every item is 8-aligned from its
    # writer's first byte, and the blob's length is a multiple of 8 where its bytes go, so they append unchanged): values
    # the settings form cannot write (a nested estimator freed with no copy kept) leave the mark NONE and no such section
    var tail = _Writer()
    tail.held_for = _HELD_FOR_BLOB
    swap(tail.classes, places.classes)  # (the head names the classes of both)
    tail.shares = whole
    tail.streams = whole
    # lane w784: the tail goes on counting where the inner bytes ended, so a kernel or a stream that both the live and the
    # waiting values name is written once and loads as one state (it loaded as two: a draw moved one of them alone)
    swap(tail.ended, places.ended)
    swap(tail.ended_fit, places.ended_fit)
    try:
        if values_mark == STATE_VALUES_WAITING:
            var waiting = member_state_find(record.pending)
            # lane w80-state-tail (FOLLOWUPS w64a-setparams doubt 1): a HELD family's waiting values are written as its
            # model file writes its live ones (`meta_archive_save`: no settings mark, so each nested estimator its value
            # names is a fitted NAMED, `_save_held`, which the load makes fitted, `_load_held`): a prefit estimator of a
            # waiting conformal class or explainer came back unfitted (the settings mark writes settings only). Every
            # other family keeps the settings mark: its nested values are settings in its model file too (a META's
            # construction clones them; no META parameter is prefit). Today no held state waits (a conformal set_params
            # whose carry is refused raises, core/member_host_params.mojo `_set_plain`; an explainer has no FIT, so no
            # fitted shape to carry): the tail now matches the file whichever path makes one. One compare per save
            _save_named(tail, waiting[].record, waiting[].plan, waiting[].state, False, 0,
                        not _held_family(waiting[].plan.family))
        elif values_mark == STATE_VALUES_OWN:
            _save_named(tail, record, plan, state, False, 0, True)
            # lane w66-py99 (box job cpc1-0010): after the OWN NAMED, int64 n | n TEXT: the keys a set_params changed
            # and carried since the fit (`MemberSchemaRecord.set_keys`; n 0 for a state none changed), sent on load
            # whether the model file gave the key back or not
            tail.texts(record.set_keys)
    except:
        values_mark = STATE_VALUES_NONE
    var w = _Writer()
    var total_at = _open_file(w, String(STATE_BLOB_FORMAT), STATE_BLOB_VERSION)
    w.word(0)  # version 3: the checksum's word (at STATE_BLOB_SUM_FROM - 8), filled in at the end
    w.word(abi)
    w.word(saved_class_word(record.index))
    w.text(member_host_class(record))
    # version 4 (lane w1113): the other classes the bytes hold, each with its own word, so a load asks of them what it asks
    # of the state's own class and of no class the state has nothing of. One name and one word a class, once per save
    var others = 0
    for k in range(len(tail.classes)):  # small-loop(the classes inside one state: a handful)
        others += 1 if tail.classes[k] != record.index else 0
    w.word(others)
    for k in range(len(tail.classes)):  # small-loop(the classes inside one state: a handful)
        if tail.classes[k] != record.index:
            w.text(schema_estimator_ref(tail.classes[k])[].name)
            w.word(saved_class_word(tail.classes[k]))
    w.word(1 if fitted else 0)
    w.word(_device_word_of(record))
    # lane wire5-core (core-labels-out W8, core-admission W-ADM8): the fit's y rank and dtype and the kept feature names
    # travel with the state (the record words the model file does not hold): int64 y_matrix, int64 y_dtype, int64 n,
    # n TEXT names
    w.word(_fit_marks(record))
    w.word(record.y_dtype)
    w.word(len(record.feature_names))
    for k in range(len(record.feature_names)):  # small-loop(the kept feature names, once per save)
        w.text(record.feature_names[k])
    w.word(record.feature_names_mode)  # lane wire6 (audit-move-a W1): the names' convention, one word after them
    w.word(1 if record.copied else 0)  # version 2: input_copied_ / fortran_copied_
    w.raw(Int(inner.unsafe_ptr()), len(inner))
    _ = inner  # read by the copy and the tag test above: alive past them (AGENTS.md part 6)
    w.word(values_mark)
    if values_mark != STATE_VALUES_NONE:
        var written = List[UInt8]()
        swap(written, tail.bytes)
        w.bytes.extend(written^)
    # version 3 (lane w776): the checksum of every byte after its own word, once per save (the two words before it, the
    # version and the length, are checked by themselves at the load)
    var checksum = state_blob_checksum(Int(w.bytes.unsafe_ptr()), len(w.bytes))
    w.patch(total_at + 8, UInt64(checksum))
    return _close_file(w, total_at)


def state_blob_checksum(bytes: Int, length: Int) raises -> Int:
    """The checksum a state blob carries (version 3, lane w776): the CRC-32 (core/native_archive_write.mojo
    `archive_crc32`, the one a model file's members carry) of the bytes from STATE_BLOB_SUM_FROM to the end. Any single
    changed byte, word or burst of at most 32 bits changes it. Written once per save, compared once per load, before
    anything of the blob is read or made; never per read of the state. One serial pass by its nature (each step of the
    CRC reads the one before), in the system's zlib; `length` is at least STATE_BLOB_LEAST."""
    return Int(archive_crc32(archive_zlib(), UInt32(0), bytes + STATE_BLOB_SUM_FROM, length - STATE_BLOB_SUM_FROM))


def _open_file(mut w: _Writer, tag: String, version: Int) -> Int:
    """core-owed-b (one body for the three writers: the state blob, `meta_archive_save`, `meta_settings_save`): the
    file's 16-byte tag, its version word and a length word `_close_file` fills in; returns where that word sits."""
    var span = tag.as_bytes()
    for k in range(len(span)):  # small-loop(the 16 bytes of the tag)
        w.bytes.append(span[k])
    w.word(version)
    var total_at = len(w.bytes)
    w.word(0)
    return total_at


def _close_file(mut w: _Writer, total_at: Int) -> List[UInt8]:
    """The file's length written into its length word (at `total_at`) and the bytes moved out of the writer, not copied
    (the writer stays destructible)."""
    w.patch(total_at, UInt64(len(w.bytes)))
    var bytes = List[UInt8]()
    swap(bytes, w.bytes)
    return bytes^


def meta_state_save_into(plan: MemberPlan, mut record: MemberSchemaRecord, state: Int, buf: Int, cap: Int,
                         abi: Int) raises -> Int:
    """mojolearn_state_save's TWO-CALL PROTOCOL (the model file's: built once at the sizing call, kept on the record's
    `save_bytes` for the copy call, dropped by the next fit, import, labels restore, set_params or free). The record's
    one `save_bytes` field is shared with mojolearn_model_save: kept bytes that are not a state blob (the 16-byte tag)
    are rebuilt here, and `meta_model_save_into` / `meta_handover_save_into` rebuild over a kept state blob, so a sizing
    call of one entry never answers the copy call of the other. Returns the blob's length."""
    var bytes = List[UInt8]()
    swap(bytes, record.save_bytes)  # the record keeps nothing unless put back below
    if buf == 0 or not _state_tagged(Int(bytes.unsafe_ptr()), len(bytes)):
        bytes = meta_state_bytes(plan, record, state, abi, True)
    var n = len(bytes)
    if buf == 0:
        swap(bytes, record.save_bytes)  # kept for the copy call
        return n
    if cap < n:
        swap(bytes, record.save_bytes)  # kept for the retry with a buffer of the length answered
        raise Error("ValueError: mojolearn core C API: mojolearn_state_save: the state blob needs " + String(n)
            + " bytes, buf holds " + String(cap))
    if n > 0:
        unsafe_memcpy(dest=_BytePtr(unsafe_from_address=buf), src=bytes.unsafe_ptr(), count=n)
    _ = bytes
    return n


def _blob_head(bytes: Int, length: Int) raises -> _Reader:
    """The checks a state blob's first words answer by themselves, in order: its tag, its version (the words after it are
    read where THIS version writes them) and its length. The reader stands at the checksum's word."""
    if length < STATE_BLOB_LEAST or not _state_tagged(bytes, length):
        raise Error("ValueError: mojolearn: the bytes are not a mojolearn state blob (they start with "
            + "\"mojolearn-state1\" and hold at least " + String(STATE_BLOB_LEAST) + " bytes; got " + String(length)
            + ")")
    var r = _Reader(bytes, 16, length)
    var version = r.word("the version")
    if version != STATE_BLOB_VERSION:
        raise Error("ValueError: mojolearn: the state blob is version " + String(version)
            + _other_version(version, STATE_BLOB_VERSION))
    var total = r.word("the blob length")
    if total != length:
        raise Error("ValueError: mojolearn: the state blob holds " + String(length) + " bytes; it says "
            + String(total) + " (a truncated or damaged blob)")
    return r^


def meta_state_class(bytes: Int, length: Int) raises -> String:
    """THE CLASS A STATE BLOB HOLDS (lane core-forms, R15; was Rust's SavedState framing and its Go / C++ twins: the class
    name written before the blob so the reader knew what to restore into): read from the blob's own header (the class
    `meta_state_load` reads), nothing made, nothing checked past the class. Refused in the same words as a load for
    bytes that are no blob. Once per ask."""
    var r = _blob_head(bytes, length)
    _ = r.word("the checksum")  # (compared by the load, not by a read of the class)
    _ = r.word("the C API version")
    _ = r.word("the class's schema word")
    return r.text("the class")


def meta_state_load(bytes: Int, length: Int, device: Int, expected: String, abi: Int,
                    foreign: Int = 0) raises -> MemberNamed:
    """A state from a STATE BLOB (`meta_state_bytes`; borrowed for the call), made on `device` (MOJOLEARN_DEVICE_*;
    ARCHIVE_DEVICE_DEFAULT: the device the saved state's own `device` setting named, as Python's unpickle made it
    from its parameters). `expected`: the class the caller restores into ("" any class): a blob of another class is
    refused BEFORE anything is made (row 21's words). So is a blob of another C API version, and one whose class, or a
    class it holds, this library describes otherwise ("this <class> was saved with another schema of <class> ... fit it
    again"); one saved before another class changed loads. The caller mints the handle.
    Once per unpickle."""
    var r = _blob_head(bytes, length)
    r.foreign = foreign
    if r.word("the checksum") != state_blob_checksum(bytes, length):
        # lane w776: the whole blob by its checksum, once, before a word of it is read or a state is made: a changed
        # value that is still a value (a threshold, a weight, a setting) loaded as another model and nothing said so
        raise Error("ValueError: mojolearn: the state blob does not match its checksum (a damaged blob)")
    var saved_abi = r.word("the C API version")
    var saved_word = r.word("the class's schema word")
    var name = r.text("the class")
    if saved_abi != abi:
        raise Error("ValueError: this " + name + " was saved with C API version " + String(saved_abi)
            + "; the loaded library has version " + String(abi) + ": fit it again")
    var changed = saved_class_changed(name, saved_word)
    if changed.byte_length() > 0:
        raise Error("ValueError: this " + name + " " + changed + ": fit it again")
    var others = r.count("the other classes", 16)
    _classes_held(r, others, name)
    _expect_class(name, expected)
    _ = r.mark("the fitted mark")  # (the inner bytes say it themselves: kept for a reader of the blob alone)
    var saved_device = r.word("the device")
    if saved_device != ARCHIVE_DEVICE_GPU and saved_device != ARCHIVE_DEVICE_CPU and (
            saved_device != ARCHIVE_DEVICE_DEFAULT):
        raise Error("ValueError: mojolearn: the state blob names device " + String(saved_device) + " (a damaged blob)")
    # lane wire5-core (core-labels-out W8, core-admission W-ADM8): the record words the inner bytes do not hold
    var marks = r.fit_marks()
    var y_dtype = r.word("the y dtype")
    var names = r.texts("the feature names")
    var names_mode = r.names_mode()  # lane wire6 (audit-move-a W1)
    var copied = r.mark("the copied input mark")
    var n = r.count("the inner bytes", 1)
    var inner = r.take(n, "the inner bytes")
    var dev = device
    if dev == ARCHIVE_DEVICE_DEFAULT and (saved_device == ARCHIVE_DEVICE_GPU or saved_device == ARCHIVE_DEVICE_CPU):
        dev = saved_device
    # lane w784: the states the inner bytes' nested estimators became, which the newest values below may name again
    var places = List[Int]()
    var made = _model_load(inner, n, dev, foreign, places)
    swap(r.ended, places)
    if member_host_class(made.record) != name:
        var held = member_host_class(made.record)
        _free_made(made)
        raise Error("ValueError: mojolearn: the state blob names a " + name + " and holds a " + held
            + " (a damaged blob)")
    if y_dtype < -1 or (y_dtype >= 0 and (y_dtype & 255) == MEMBER_LABELS_TEXT and len(made.record.labels) > 0
                        and not made.record.labels[0].is_text()):
        # numeric classes answered as TEXT: their words would be read as a text's bytes
        _free_made(made)
        raise Error("ValueError: mojolearn: the state blob's y dtype word " + String(y_dtype) + " is not its "
            + name + "'s (a damaged blob)")
    made.record.y_matrix = (marks & 1) != 0
    made.record.coef_sparse = (marks & 2) != 0
    made.record.y_dtype = y_dtype
    made.record.copied = copied
    made.record.feature_names = names^
    made.record.feature_names_mode = names_mode
    # lane w64-r-setparams: the newest named values after the inner bytes (`meta_state_bytes`), the blob's last section
    var values_mark = STATE_VALUES_NONE
    var saved = _Settings(-1, String(""), False)
    var set_keys = List[String]()
    try:
        values_mark = r.word("the newest values mark")
        if values_mark < STATE_VALUES_NONE or values_mark > STATE_VALUES_WAITING:
            raise Error("ValueError: mojolearn: the model bytes are malformed: the newest values mark is "
                + String(values_mark))
        if values_mark != STATE_VALUES_NONE:
            saved = _read_settings(r, 0)
        if values_mark == STATE_VALUES_OWN:
            set_keys = r.texts("the keys set_params changed")  # lane w66-py99
        r.done("the state blob")
    except error:
        _free_handles(saved.children)  # the nested states the settings made: nothing holds them
        _free_made(made)
        raise error^
    if values_mark != STATE_VALUES_NONE:
        _saved_values_apply(made, saved, values_mark == STATE_VALUES_WAITING, set_keys)
    return made^


def _saved_values_apply(mut made: MemberNamed, mut saved: _Settings, waiting: Bool, set_keys: List[String]):
    """THE NEWEST NAMED VALUES OF A STATE BLOB (lane w64-r-setparams; `meta_state_bytes`'s section after the inner
    bytes) given to the loaded state: each saved value that differs from what the inner bytes gave back (the record's
    value, else the class default) is sent to the core's set_params (core/member_host_params.mojo
    `member_host_set_params`: the state made again from them, its fit carried, or, where the member refuses the carry,
    the values WAIT for the next fit, as they did on the saved state: a WAITING tail only; an OWN tail's refused carry
    leaves the state as its inner bytes made it, audit w80a-state), so get_params, the next fit and a clone read the
    values the saved state held. `device` is never sent (the load's `device` argument decides it). A nested estimator
    value is sent only for a waiting replacement (a model file's own estimator values come back from the file; their
    handles always differ). The nested estimators' states the settings made are the state's own when its values
    name them (`_own_named`, as `_construct`), else freed. A
    refused set_params leaves the state as the inner bytes made it (the form before this section). Never raises.
    CARE: once per load; one compare per saved value, and a remake with one carry of the fitted blocks only when a
    value differs (a setting the class's model file cannot hold)."""
    var keys = List[String]()
    var values = List[SchemaValue]()
    if saved.index == made.record.index and made.record.named():
        try:
            ref e = schema_estimator_ref(made.record.index)[]
            # lane w80-state-tail (FOLLOWUPS w66-py99 doubt): whether the class's model file gives its named values back
            # (`_file_gives_values`: a params text, as every format but a checkpoint writes), read once per load
            var gives = not waiting and _file_gives_values(made.record)
            for k in range(len(saved.keys)):  # small-loop(the saved named values, once per load)
                if saved.keys[k] == "device":
                    continue
                ref v = saved.values[k]
                if (v.kind == SCHEMA_VALUE_ESTIMATOR or v.kind == SCHEMA_VALUE_ESTIMATOR_LIST) and not waiting:
                    continue
                # audit w64a-setparams: the record's OWN values are sent only where the model file gave the key back
                # with another value (numeric_mode as the mode the state ran in); a key the file does not restore is
                # not sent (a Sequential checkpoint's or a byte-LM trainer's record holds no values: a set_params of
                # every given value made the fitted state again, or left a replacement waiting that fits from scratch).
                # Lane w66-py99 (box job cpc1-0010, conv_c.py99_*_refused_settings_keep_the_fit: the last fit "was not
                # refused"): a key a set_params CHANGED and carried since the fit (`set_keys`, the OWN tail's list) is
                # compared with the class default too where the file did not give it back: a sequential forest's file
                # holds no numeric_mode, so set_params(numeric_mode='typo') was dropped by the load. A state no
                # set_params changed sends only what the file gave back otherwise (the audit's rule above stands).
                # Lane w80-state-tail (FOLLOWUPS w66-py99 doubt: RandomForestClassifier(numeric_mode='identical'),
                # fitted, came back numeric_mode None from a state blob: its sequential file holds no numeric_mode, and
                # a value given at CONSTRUCTION is in no set_keys; so was one a set_params gave before the last fit,
                # whose fit cleared set_keys): where the file gives the class's named values back (`gives`), a value
                # the saved state held (its record's values: those given at construction and by set_params) that the
                # file left out is compared with the class default too and sent where it differs, except a parameter
                # the file carries as its blocks (named arrays: `_blocks_param`). A class whose file gives no values
                # back (a Sequential checkpoint, the byte-LM trainer: `gives` False) sends only its `set_keys`, as
                # before: nothing remade, no replacement waiting from a load of an unchanged state
                var held_only = not waiting and not _has_key(set_keys, saved.keys[k]) and not (
                    gives and not _blocks_param(e, saved.keys[k]))
                if _saved_same(e, made.record, saved.keys[k], v, held_only):
                    continue
                keys.append(saved.keys[k].copy())
                values.append(v.copy())
        except:
            keys = List[String]()
            values = List[SchemaValue]()
    var ours = saved.index == made.record.index
    if len(keys) == 0:
        if len(saved.children) > 0:
            if ours:
                _streams_named(made.record, saved)
            _own_named(saved.children, _named_handles(made.record), List[Int]())  # (its nested estimators are freed)
        saved.children = List[Int]()
        return
    # audit w64a-setparams (ownership; lane w773: every class): a nested state the tail made and the set_params put in
    # the live or waiting values is kept and marked owned (the mint holds it: `meta_children_orphaned` reads the waiting
    # record too), never freed here. A nested state the inner load kept (`before`) that the set_params replaced is freed
    # (was left owned with no holder: never freed). CARE: once per load whose tail sends a value; a scan of a few handles
    var before = meta_children_orphaned(made.record)
    var pending_before = made.record.pending
    try:
        member_host_set_params(made.plan, made.state, made.record, keys, values)
    except:
        pass  # the state as its inner bytes made it
    if not waiting and made.record.pending != pending_before:
        # audit w80a-state (lane w80-state-tail's open doubt): an OWN tail is written only for a state whose every value
        # lives in its fit (a set_params whose carry was refused leaves the WAITING mark instead), so a load must not
        # leave a replacement waiting: it made the next fit start from scratch (a warm_start=True estimator lost the
        # fit it continues) and refused partial_fit in the carry's words, which the saved state did neither. Where the
        # member refuses the carry here, the replacement is dropped: the state stays as its inner bytes made it (the
        # rule above for a refused set_params). One compare per load whose tail sends a value
        member_host_pending_drop(made.record)
    if ours and len(saved.children) > 0:
        _streams_named(made.record, saved)
    var named = _named_handles(made.record)  # every handle the live or waiting record names
    if made.record.pending != 0:
        try:
            var waiting = member_state_find(made.record.pending)
            if ours and len(saved.children) > 0:
                _streams_named(waiting[].record, saved)
            var more = _named_handles(waiting[].record)
            for k in range(len(more)):  # small-loop(the handles the waiting record names: a few)
                named.append(more[k])
        except:
            pass
    _own_named(saved.children, named, before)
    saved.children = List[Int]()


def _has_key(keys: List[String], key: String) -> Bool:
    for k in range(len(keys)):  # small-loop(the keys a set_params changed since the fit: none to a few)
        if keys[k] == key:
            return True
    return False


def _file_gives_values(record: MemberSchemaRecord) -> Bool:
    """Whether a state's model file gave the class's named values back (lane w80-state-tail, `_saved_values_apply`): its
    loaded `record` holds a named value other than `device` and `numeric_mode`, the two every load puts itself
    (core/archive_load_state.mojo `archive_load_state`). A params text gives back every construct value but those two,
    the one the format carries in its own member (a forest's inference_engine, always put) and named arrays; a
    Sequential checkpoint (core/archive_member_entry.mojo `_archive_model_load_bytes`) and the byte-LM trainer
    (`member_host_adopt`) give back none. A scan of the loaded state's few keys, once per load."""
    for j in range(len(record.keys)):  # small-loop(the loaded state's named values)
        if record.keys[j] != "device" and record.keys[j] != "numeric_mode":
            return True
    return False


def _blocks_param(e: SchemaEstimator, key: String) -> Bool:
    """Parameter `key` of `e` is read as named arrays (a block's weights: its file carries them as blocks, never as a
    named value, core/archive_member_module.mojo `_named_arrays_param`). A scan of the class's parameters, once per
    saved value of a load."""
    for j in range(len(e.params)):  # small-loop(the class's parameters)
        if e.params[j].name == key:
            return e.params[j].reads == SCHEMA_NAMED_ARRAYS
    return False


def _saved_same(e: SchemaEstimator, record: MemberSchemaRecord, key: String, v: SchemaValue,
                held_only: Bool) -> Bool:
    """Whether the loaded `record` already holds saved value `v` for `key` (its own value, else the class default; a key
    the record and the class both lack answers True, so it is not sent; with `held_only`, a key the record lacks
    answers True too: audit w64a-setparams, the OWN tail):
    the same words (core/member_schema.mojo `_same_value`), or the same number as an int and a float (a language with
    one number type sends an untyped float the file gives back as the int it is). Once per saved value."""
    var have = SchemaValue(SCHEMA_VALUE_NONE, 0.0, String(""))
    var found = False
    for j in range(len(record.keys)):  # small-loop(the loaded state's named values)
        if record.keys[j] == key:
            have = record.values[j].copy()
            found = True
            break
    if not found and held_only:
        return True
    if not found:
        for j in range(len(e.params)):  # small-loop(the class's parameters)
            if e.params[j].name == key:
                have = e.params[j].default_value.copy()
                found = True
                break
    if not found:
        return True  # no parameter of the class (a reserved word): never sent, so one key cannot refuse the others
    if _same_value(have, v):
        return True
    if have.kind == SCHEMA_VALUE_INT and v.kind == SCHEMA_VALUE_FLOAT:
        return Float64(have.integer) == v.number
    if have.kind == SCHEMA_VALUE_FLOAT and v.kind == SCHEMA_VALUE_INT:
        return have.number == Float64(v.integer)
    return False


def meta_model_load_as(bytes: Int, length: Int, device: Int, expected: String) raises -> MemberNamed:
    """mojolearn_model_load with the class the caller loads into (row 21: Python's `load_bytes`, Julia's `load_model`,
    Go's `loadModel`, Rust's `load_named`, C++'s load each refused a file of another class in its own words; now the
    core's): the file loaded (`meta_model_load`), then a state of another class freed and refused in words. ""
    expected: any class (mojolearn_model_load). Once per load; one class compare. Lane onnx-port: a non-META file
    goes to `archive_model_load_class` with `expected`, so an ONNX model loaded by a class's own load is built as that
    class (a one-tree ensemble as a DecisionTree*, a forest as ExtraTrees*, a linear regression as Ridge); every other
    file loads as before (the class is checked below as before)."""
    var made: MemberNamed
    if _tagged(bytes, length):
        made = meta_model_load(bytes, length, device)
    else:
        var seeds = List[Int]()
        made = archive_model_load_class(bytes, length, device, expected, seeds)
        if len(seeds) > 0:
            _seed_streams_restored(made, seeds)
    if expected.byte_length() == 0:
        return made^
    var held = member_host_class(made.record)
    if held != expected:
        _free_made(made)
        raise _class_refusal(held, expected)
    return made^


def _expect_class(held: String, expected: String) raises:
    """The state blob's class check, before anything is made (`expected` "" takes any class)."""
    if expected.byte_length() > 0 and held != expected:
        raise _class_refusal(held, expected)


def _class_refusal(held: String, expected: String) -> Error:
    """THE ONE REFUSAL of a saved state of another class than the one the caller restores into (rows 15 and 21)."""
    return Error("TypeError: the model file holds a " + held + ", not a " + expected + ": load it as a " + held
        + " (its own class's load, or the load of any class)")


def meta_clone(plan: MemberPlan, record: MemberSchemaRecord, state: Int) raises -> MemberNamed:
    """scikit-learn's clone of EVERY state made by name (row 19: Python's `__sklearn_clone__` fell back to its
    constructor for a META state, refused by `member_host_clone` in words it matched by prefix, and for a state with a
    param grid or explicit folds, which the plain clone did not carry): a META state, or a state holding a grid or
    folds, is cloned through THE SETTINGS HAND-OVER (`meta_settings_save` then `meta_archive_load` on the default device,
    so the state's own `device` setting stands): its class, its settings, each nested estimator made again from its
    CURRENT settings (what scikit-learn's clone of the nested estimator object makes), its grid and folds; unfitted.
    Every other state: `member_host_clone` (unchanged: one compare chain more per clone). The CausalLM / parallel forms
    stay the C entry's (made by name again). Once per clone."""
    if not record.named():
        raise Error("ValueError: mojolearn core: a clone is made by the schema: make the state by name")
    if (plan.family != MEMBER_FAMILY_ENSEMBLE and len(record.grid_keys) == 0 and len(record.fold_train_ends) == 0
            and len(record.fold_test_ends) == 0):
        return member_host_clone(record)
    var bytes = meta_settings_save(plan, record, state)
    var made = meta_archive_load(Int(bytes.unsafe_ptr()), len(bytes), ARCHIVE_DEVICE_DEFAULT)
    _ = bytes  # read in place by the load: alive past it
    return made^


def meta_fitted_meta_clone(index: Int, keys: List[String], values: List[SchemaValue], src: MemberPlan, src_state: Int,
                           labels: List[MemberLabels], fitted_shape: List[Int], y_dtype: Int,
                           grid_from: Int = 0) raises -> Int:
    """A FITTED META state handed out as a NEW C state (lane parity-large-c, G17: best_estimator_ of a search over a
    meta-estimator base; owed in core/meta_admit_result.mojo `meta_fitted_clone`'s refusal). MODELS: `meta_clone`
    above (the settings hand-over: `meta_settings_save`, then `meta_archive_load`) and core/meta_admit_result.mojo
    `meta_fitted_clone` (made by name, its labels kept, minted; on a refusal freed). The META class `index` is made by
    name with the best candidate's `keys` / `values` (its nested estimators' settings as given), its record marked
    fitted with the search fit's `fitted_shape` and `labels`, then THE MODEL FILE'S ONE WALK carries the refitted
    META state `src_state` (on `src`) under that record: `meta_archive_save` writes the record's settings and the
    walk of every nested fitted state, `meta_archive_load` makes the class again by name from those settings and
    imports the walk (the bodies mojolearn_model_save / _load run). The made-by-name construction is freed; the
    loaded state is minted and its handle returned: the CALLER OWNS it (free it with mojolearn_member_free). Once
    per read; one save and one load of the fitted state, nothing else.
    `grid_from` (lane w50-core; 0: none): a SEARCH base's state, whose param grid and listed folds the made record
    takes (`meta_lend_grid`; a grid is a state's record, never a named value), so a search's best_estimator_ over a
    search answers its cv_results_ (its fitted tables are per candidate of that grid). Read live or held."""
    # lane rt3 (smoke a81d6963ca p3search :478, best_estimator_ over a BaggingRegressor base: "NotImplementedError:
    # ... BaggingRegressor is a meta-estimator: it is made with its nested estimators' state handles"): this was
    # `member_host_new_named`, which refuses every META class by design; the META construction by name (the reader's
    # construct stage, the kind's admission over the nested handles in `values`, `member_host_new_admitted`) is
    # core/member_host_params.mojo `member_host_named_state`, whose admitted plan the `meta_admit_release` calls
    # below release
    var made = member_host_named_state(index, keys, values)
    var handle = 0
    try:
        if len(labels) > 1:
            # owed-core audit: a META fitted on a 2-D y (a search's best MultiOutputClassifier) keeps every output's
            # classes, as `meta_fitted_clone` now does; the file's walk writes them all (`len(record.labels)` tables)
            made.record.keep_labels_outputs(labels.copy())
        elif len(labels) > 0:
            made.record.keep_labels(labels[0].copy())
        made.record.y_dtype = y_dtype  # lane w15-audit (item 2): the labels' form, written by the walk's LABELS
        made.record.fitted_shape = fitted_shape.copy()
        made.record.fitted = True
        if grid_from != 0:
            var lender_at = 0
            try:
                lender_at = Int(member_state_find_held(grid_from))
            except:
                lender_at = 0  # (no longer readable: nothing lent)
            if lender_at != 0:
                var lender = MemberStatePtr(unsafe_from_address=lender_at)
                if lender[].record.index == index:
                    meta_lend_grid(made.record, lender[].record)
        var bytes = meta_archive_save(src, made.record, src_state)
        var loaded = meta_archive_load(Int(bytes.unsafe_ptr()), len(bytes), ARCHIVE_DEVICE_DEFAULT)
        _ = len(bytes)  # read in place by the load: alive past it
        # lane w60a-live-state: the one mint of a loaded state (`_mint_kept`: its refusal frees the loaded member state
        # and plan store entry, as the inline form did, and the nested states the load kept for it; on success it holds
        # them: a fitted copy of a meta-estimator that renews its search keeps that search)
        handle = _mint_kept(loaded^)
    except error:
        member_state_unmade(made.plan, made.state)
        raise error^
    # the made-by-name construction gave its settings only: freed (its member state, then its plan store entry)
    member_state_unmade(made.plan, made.state)
    return handle


def meta_walk_copy(src: MemberPlan, src_state: Int, dst: MemberPlan, dst_state: Int) raises:
    """THE FITTED COPY OF A STATE THAT OWNS STATES (lane w39-owners, 2026-12-12; core/meta_fitted_copy.mojo calls it for
    `meta_holds_states`): THE MODEL FILE'S ONE WALK in memory, no new mechanism: `_save_member` writes `src_state`'s
    MEMBER node (its blocks, each nested state as a CHILD MEMBER recursively, a held state as a CHILD NAMED, a foreign
    child by its library), and `_load_member` imports it into `dst_state` (made with NEW on `dst`, unfitted): every
    nested state is made NEW on the plan `dst_state` holds for it and loaded from its own node, so `dst_state` owns
    states of its own and freeing either state never reaches the other's (was: meta_fitted_copy imported the source's
    META_BLOCK_NESTED handle words as they were, two owners of one state; a double free or a read of freed words when
    either was freed). A refusal frees the nested states not handed over (the caller frees `dst_state`). Once per copy:
    one save of the walk into one buffer and one load from it (one copy of each block more than a leaf's import)."""
    var w = _Writer()
    _save_member(w, src, src_state, 0)
    var r = _Reader(Int(w.bytes.unsafe_ptr()), 0, len(w.bytes))
    var head = _read_head(r, 0)
    if not head.present:
        raise Error("RuntimeError: mojolearn core C API: the fitted nested estimator holds no state to copy")
    _load_member(r, head, dst, dst_state, 0)
    _ = len(w.bytes)  # read in place by the load above (AGENTS.md part 6)


def meta_walk_copy_named(src: MemberPlan, src_state: Int, mut made: MemberNamed) raises:
    """`meta_walk_copy` into a state made by name from the source's settings (`meta_clone`), as a load does it
    (`_load_walk`): a fitted search's copy holds the best candidate, whatever estimators its grid names. `made.state` is
    another state after it when the source is a search. The caller frees `made` on a refusal. Once per copy."""
    var w = _Writer()
    _save_member(w, src, src_state, 0)
    var r = _Reader(Int(w.bytes.unsafe_ptr()), 0, len(w.bytes))
    var head = _read_head(r, 0)
    if not head.present:
        raise Error("RuntimeError: mojolearn core C API: the fitted estimator holds no state to copy")
    _load_walk(r, head, made, 0)
    _ = len(w.bytes)  # read in place by the load above (AGENTS.md part 6)


def meta_handover_bytes(plan: MemberPlan, record: MemberSchemaRecord, state: Int,
                        whole: Bool = False) raises -> List[UInt8]:
    """The state's hand-over bytes (`meta_handover_save_into`, the state blob's inner bytes, the thread checks'
    digest): a state not made by name is refused in the model file's words; a META or a held family:
    "mojolearn-meta-1"; a class whose own model file the core writes: that file, or, when that file refuses the
    fitted state's settings (DBSCAN / HDBSCAN fitted without prediction data, a ward AgglomerativeClustering: the
    Python `save` refusals, which stay mojolearn_model_save's), "mojolearn-meta-1" over the state, which
    `meta_archive_load` makes back by name as for any class without a file (lane nf-rest, 2026-12-12: such a fitted
    state had no hand-over and no state blob, so it could not be pickled or moved to the other column); any other
    class: "mojolearn-meta-1" over the state. Once per save."""
    var places = _Writer()
    return _handover_bytes(plan, record, state, whole, places)


def _handover_bytes(plan: MemberPlan, record: MemberSchemaRecord, state: Int, whole: Bool,
                    mut places: _Writer) raises -> List[UInt8]:
    """`meta_handover_bytes`; `places` as `_archive_bytes` gives it (nothing for a class's own model file)."""
    if not record.named():
        return archive_model_save(plan, record, state)  # refused in its words (made by mojolearn_member_new)
    if plan.family == MEMBER_FAMILY_ENSEMBLE or _held_family(plan.family) or nested_start_of(plan, state) != 0:
        return _archive_bytes(plan, record, state, whole, whole, places)
    if archive_class_format(record.name).byte_length() > 0:
        if not record.fitted:
            return archive_model_save(plan, record, state)  # the NotFittedError words of the class's save
        try:
            return archive_model_save(plan, record, state)
        except error:
            # lane w6-core (FOLLOWUPS 2026-12-12 07:10): only the class's documented settings refusal falls back to the
            # walk (`archive_save_settings_refused`, exact words class by class); every other save error is raised.
            # Was: a bare `except`, so a lost member or a bad block was hidden behind the walk.
            if not archive_save_settings_refused(String(error), record):
                raise error^
    return _archive_bytes(plan, record, state, whole, whole, places)


def archive_save_settings_refused(words: String, record: MemberSchemaRecord) -> Bool:
    """True only for a save refusal that says THIS class (`record.name`, the fitted state's) has no model file, or that
    its configuration has none, in the exact words of the body that raises it; any other refusal of a save (a lost
    member, a bad block, another class's words) is not. Read by `meta_handover_bytes` (the walk carries such a state)
    and the verify round trip (core/verify_run.mojo: nothing to round trip). Moved here from verify_run.mojo
    `_no_model_file` (lane w6-core) so both read one list. The list, by its raiser:
      AttributeError '<name>' object has no attribute 'save'     core/seam_archive.mojo, <family>/archive_unit_*.mojo
      AttributeError '<name>' object has no model file           core/archive_member_entry.mojo (byte LM, kind != 0)
      DBSCAN / SpectralClustering / AgglomerativeClustering.save: prediction data was not stored
                                                                 dbscan/archive_member_density.mojo,
                                                                 spectral/archive_member_spectral.mojo (fit without
                                                                 prediction_data)
      HDBSCAN.save: Prediction data not yet generated            hdbscan/hdbscan_member.mojo (fit without it)
      AgglomerativeClustering.save: linkage=..., metric=... has no predict rule to save
                                                                 dbscan/archive_member_density.mojo
      GaussianMixture.save: the model file holds a fit of the default options only (WIRING fix-classical AUDIT: 2 lanes)
                                                                 cluster/archive_member_cluster.mojo `archive_save_gmm`
      save does not store a model fitted on a fingerprint metric / kernel (WIRING fix-classical W3 addendum: 3 lanes)
                                                                 neighbors/archive_member_neighbors.mojo (metric),
                                                                 svm/archive_member_svm.mojo (kernel): only when the
                                                                 state's own metric / kernel is tanimoto, jaccard or minmax
    Once per refused save."""
    var name = record.name.copy()
    if words == "AttributeError: '" + name + "' object has no attribute 'save'":
        return True
    if words.startswith("AttributeError: '" + name + "' object has no model file"):
        return True
    if name == "DBSCAN" or name == "SpectralClustering" or name == "AgglomerativeClustering":
        if words.startswith("ValueError: mojolearn " + name + ".save: prediction data was not stored; fit with "):
            return True
    if name == "HDBSCAN":
        if words.startswith("ValueError: mojolearn HDBSCAN.save: Prediction data not yet generated. Fit with "):
            return True
    if name == "AgglomerativeClustering":
        if (words.startswith("NotImplementedError: mojolearn AgglomerativeClustering.save: linkage=")
                and words.find(" has no predict rule to save; ") >= 0):
            return True
    if name == "GaussianMixture":
        if words.startswith("NotImplementedError: mojolearn GaussianMixture.save: the model file holds a fit of the "
                            + "default options only; "):
            return True
    if words.startswith("ValueError: mojolearn: save does not store a model fitted on a fingerprint metric ('tanimoto', "):
        return _fingerprint_setting(record, String("metric"))
    if words.startswith("ValueError: mojolearn: save does not store a model fitted on a fingerprint kernel ('tanimoto', "):
        return _fingerprint_setting(record, String("kernel"))
    return False


def archive_walk_serves(words: String, record: MemberSchemaRecord) -> Bool:
    """Whether a save its class's own format refused in `words` is written as the state's walk (`meta_model_file_bytes`):
    a refusal of the fit's settings (`archive_save_settings_refused`; a fingerprint metric or kernel among them, whose rows
    the walk holds since lane w1087). Not a class without a model file (AttributeError). Once per refused save."""
    return archive_save_settings_refused(words, record) and not words.startswith("AttributeError:")


def _fingerprint_setting(record: MemberSchemaRecord, param: String) -> Bool:
    """The state's own `param` (its named value) is a fingerprint metric: tanimoto, jaccard or minmax (the raisers'
    rule, neighbors/archive_member_neighbors.mojo `_fingerprint_refuse`). Once per refused save."""
    try:
        var value = archive_named_value(record, param)
        return value.kind == SCHEMA_VALUE_TEXT and (value.text == "tanimoto" or value.text == "jaccard"
                                                    or value.text == "minmax")
    except:
        return False


def _device_word_of(record: MemberSchemaRecord) -> Int:
    """The state's own `device` setting as ARCHIVE_DEVICE_* ('gpu', 'cpu'; anything else, or no such setting, the
    default). One scan of the record's few keys, once per save."""
    for k in range(len(record.keys)):  # small-loop(the named values of one estimator)
        if record.keys[k] == "device":
            ref v = record.values[k]
            if v.kind == SCHEMA_VALUE_TEXT and v.text == "gpu":
                return ARCHIVE_DEVICE_GPU
            if v.kind == SCHEMA_VALUE_TEXT and v.text == "cpu":
                return ARCHIVE_DEVICE_CPU
            return ARCHIVE_DEVICE_DEFAULT
    return ARCHIVE_DEVICE_DEFAULT


def _state_tagged(bytes: Int, length: Int) -> Bool:
    """The bytes start with "mojolearn-state1"."""
    return _starts(bytes, length, String(STATE_BLOB_FORMAT))


def _drop_state_blob(mut record: MemberSchemaRecord):
    """A state blob kept on the record by a sizing call of mojolearn_state_save is never a model file's copy: dropped
    before mojolearn_model_save's protocol reads `save_bytes` (one 16-byte compare per save)."""
    if _state_tagged(Int(record.save_bytes.unsafe_ptr()), len(record.save_bytes)):
        record.save_bytes = List[UInt8]()


def _tagged(bytes: Int, length: Int) -> Bool:
    """The bytes start with "mojolearn-meta-1" (a ZIP starts "PK")."""
    return _starts(bytes, length, String(META_ARCHIVE_FORMAT))


def _starts(bytes: Int, length: Int, tag: String) -> Bool:
    """The bytes start with the 16-byte `tag` (16 byte compares)."""
    if bytes == 0 or length < 16:
        return False
    var want = tag.as_bytes()
    var have = _BytePtr(unsafe_from_address=bytes)
    for k in range(16):  # small-loop(the tag's 16 bytes)
        if have[unsafe_offset=k] != want[k]:
            return False
    return True


# ------------------------------------------------------------------ the writer


@always_inline
def _fit_marks(record: MemberSchemaRecord) -> Int:
    """The fit's y rank mark (1) and the mark of a state whose `sparsify` was called (2, lane w1107), one word."""
    return (1 if record.y_matrix else 0) + (2 if record.coef_sparse else 0)


struct _Writer(Movable):
    """The growing file: words, texts and raw blocks appended in place, every item 8-aligned from the first byte.
    `class_family` / `class_kind` / `class_name`: the last (family, kind) whose public class `_save_member` looked up
    (lane care-members: the nested states of one META are usually one family and kind, a Bagging's or an AdaBoost's
    hundreds of units, so the schema scan runs once per distinct pair, not once per nested state)."""
    var bytes: List[UInt8]
    var class_family: Int
    var class_kind: Int
    var class_name: String
    # lane w776: `shares`: an object two values name is written once (module note ONE OBJECT NAMED TWICE); `streams`: a
    # RandomStream given as a seed is written with its integer; and each nested estimator written so far, in the order
    # they ended (0: one its caller freed, which nothing names again), and whether with its fit
    var shares: Bool
    var streams: Bool
    var ended: List[Int]
    var ended_fit: List[Bool]
    # lane w1113: the classes whose settings or states the file holds, by table index, each once: a state blob's head
    # (`meta_state_bytes`) or a model file's class table (`_close_walk`) names each with its schema word. `held_for`:
    # _HELD_FOR_NONE for bytes this library reads back itself (a clone's), which keep none; `class_index`: the last pair's
    # class (-1: none names it), `class_held`: it is among them
    var classes: List[Int]
    var held_for: Int
    var class_index: Int
    var class_held: Bool

    def __init__(out self):
        self.shares = False
        self.streams = False
        self.ended = List[Int]()
        self.ended_fit = List[Bool]()
        self.classes = List[Int]()
        self.held_for = _HELD_FOR_NONE
        self.class_index = -1
        self.class_held = False
        self.bytes = List[UInt8]()
        self.class_family = -1
        self.class_kind = -1
        self.class_name = String("")

    def class_of(mut self, family: Int, kind: Int, named: Bool) raises -> String:
        """`_class_of`, the answer of the last pair asked kept (one compare pair for a repeated one). A state that is no
        NAMED node's own (`named`: its class is held already) has its class held here, once per distinct pair."""
        if family != self.class_family or kind != self.class_kind:
            var d = schema_directory()  # lane w622: once, before the pass (the pass reads its digits as before)
            self.class_index = _class_index(d, family, kind)
            self.class_name = d.name_at(self.class_index)
            self.class_family = family
            self.class_kind = kind
            self.class_held = False
        if not named and not self.class_held:
            self.hold(self.class_index)
            self.class_held = True
        return self.class_name.copy()

    def hold(mut self, index: Int):
        """The class at table index `index` is in the file (-1: a kind no class names). A scan of the few held so far, once
        per NAMED node or distinct member kind; one compare for bytes that keep none."""
        if index < 0 or self.held_for == _HELD_FOR_NONE:
            return
        for k in range(len(self.classes)):  # small-loop(the classes of one file: a handful)
            if self.classes[k] == index:
                return
        self.classes.append(index)

    def end_of(mut self, handle: Int, fit: Bool):
        """A nested estimator's node is written: the next place is its."""
        self.ended.append(handle)
        self.ended_fit.append(fit)

    def place_of(self, handle: Int, fit: Bool) -> Int:
        """Where the state `handle` was written in the same form before; -1: it was not, or this file shares nothing. A
        scan of the few nested estimators of one file, once per nested estimator."""
        if self.shares:
            for k in range(len(self.ended)):  # small-loop(the nested estimators of one file)
                if self.ended[k] == handle and self.ended_fit[k] == fit:
                    return k
        return -1

    def bits(mut self, value: UInt64):
        for k in range(8):  # small-loop(the 8 bytes of one word, little-endian)
            self.bytes.append(((value >> UInt64(8 * k)) & UInt64(255)).cast[DType.uint8]())

    def word(mut self, value: Int):
        self.bits(bitcast[DType.uint64](Int64(value)))

    def number(mut self, value: Float64):
        self.bits(bitcast[DType.uint64](value))

    def pad(mut self):
        while len(self.bytes) % 8 != 0:  # small-loop(at most 7 zero bytes)
            self.bytes.append(UInt8(0))

    def raw(mut self, address: Int, count: Int):
        """RAW: the count, `count` bytes copied from `address`, the padding."""
        self.word(count)
        if count > 0:
            var at = len(self.bytes)
            self.bytes.resize(at + count, UInt8(0))
            unsafe_memcpy(dest=_BytePtr(unsafe_from_address=Int(self.bytes.unsafe_ptr()) + at),
                          src=_BytePtr(unsafe_from_address=address), count=count)
        self.pad()

    def room(mut self, count: Int):
        """RAW of `count` zero bytes."""
        self.word(count)
        self.bytes.resize(len(self.bytes) + count, UInt8(0))
        self.pad()

    def text(mut self, value: String):
        var span = value.as_bytes()
        self.word(len(span))
        for k in range(len(span)):  # small-loop(the bytes of one name or text value)
            self.bytes.append(span[k])
        self.pad()

    def ints(mut self, values: List[Int]):
        self.word(len(values))
        for k in range(len(values)):  # small-loop(a shape, a class-count list or fold rows, once per save)
            self.word(values[k])

    def int64s(mut self, values: List[Int64]):
        self.word(len(values))
        for k in range(len(values)):  # small-loop(exact integers or fold rows of one value, once per save)
            self.word(Int(values[k]))

    def numbers(mut self, values: List[Float64]):
        self.word(len(values))
        for k in range(len(values)):  # small-loop(the numbers of one value or the NEW words of one state)
            self.number(values[k])

    def texts(mut self, values: List[String]):
        self.word(len(values))
        for k in range(len(values)):  # small-loop(the keys or texts of one value)
            self.text(values[k])

    def open(mut self) -> Int:
        """A CHILD's length word, written 0 now and patched by `close`."""
        var at = len(self.bytes)
        self.word(0)
        return at

    def close(mut self, at: Int):
        self.patch(at, UInt64(len(self.bytes) - at - 8))

    def patch(mut self, at: Int, value: UInt64):
        """The little-endian word at `at` (written 0 by `open` / `_open_file`) set to `value` (core-owed-d: the one
        patch of a CHILD's length and a file's total length)."""
        for k in range(8):  # small-loop(the 8 bytes of the length word)
            self.bytes[at + k] = ((value >> UInt64(8 * k)) & UInt64(255)).cast[DType.uint8]()


# ------------------------------------------------------------------ the reader


def _malformed(what: String, need: Int, at: Int, left: Int) -> Error:
    return Error("ValueError: mojolearn: the model bytes are truncated or malformed: " + what + " needs " + String(need)
        + " bytes at offset " + String(at) + ", " + String(left) + " remain")


struct _Reader(Movable):
    """A bounded view of the caller's bytes: `base` the file's first byte, `pos` the next item, `end` this node's end
    (a CHILD reads only its own bytes). Every read checks what remains first."""
    var base: Int
    var pos: Int
    var end: Int
    var foreign: Int  # how many FOREIGN nodes the bytes are inside of (`_foreign_inside`)
    # lane w776: the states made for the file's nested estimators, in the order they ended (`_Writer.ended`); a node being
    # read has the list, and `rejoin` gives it back
    var ended: List[Int]

    def __init__(out self, base: Int, pos: Int, end: Int):
        self.ended = List[Int]()
        self.base = base
        self.pos = pos
        self.end = end
        self.foreign = 0

    def need(self, count: Int, what: String) raises:
        if count < 0 or count > self.end - self.pos:
            raise _malformed(what, count, self.pos, self.end - self.pos)

    def bits(mut self, what: String) raises -> UInt64:
        self.need(8, what)
        var at = _BytePtr(unsafe_from_address=self.base + self.pos)
        var value = UInt64(0)
        for k in range(8):  # small-loop(the 8 bytes of one word)
            value |= at[unsafe_offset=k].cast[DType.uint64]() << UInt64(8 * k)
        self.pos += 8
        return value

    def word(mut self, what: String) raises -> Int:
        return Int(bitcast[DType.int64](self.bits(what)))

    def number(mut self, what: String) raises -> Float64:
        return bitcast[DType.float64](self.bits(what))

    def mark(mut self, what: String) raises -> Bool:
        """A word the writer writes as 0 or 1; any other is a damaged file."""
        var at = self.pos
        var value = self.word(what)
        if value != 0 and value != 1:
            raise Error("ValueError: mojolearn: the model bytes are malformed: " + what + " at offset " + String(at)
                + " is " + String(value) + ", neither 0 nor 1")
        return value == 1

    def fit_marks(mut self) raises -> Int:
        """The word of `_fit_marks`: 0 .. 3; any other is a damaged file."""
        var at = self.pos
        var value = self.word("the y rank mark")
        if value < 0 or value > 3:
            raise Error("ValueError: mojolearn: the model bytes are malformed: the y rank mark at offset " + String(at)
                + " is " + String(value) + ", not 0 to 3")
        return value

    def names_mode(mut self) raises -> Int:
        """The convention word of the fit's feature names (core/admission_feature_names.mojo)."""
        var mode = self.word("the feature names' convention")
        if mode != FEATURE_NAMES_EXACT and mode != FEATURE_NAMES_BY_NAME:
            raise Error("ValueError: mojolearn: the model bytes are malformed: the feature names carry the convention "
                + "word " + String(mode))
        return mode

    def done(self, what: String) raises:
        """This node ends here: bytes after its last item mean a count in it was lowered. Once per node."""
        if self.pos != self.end:
            raise Error("ValueError: mojolearn: the model bytes are malformed: " + String(self.end - self.pos)
                + " bytes follow the end of " + what + " at offset " + String(self.pos))

    def count(mut self, what: String, unit: Int) raises -> Int:
        """A count of items of at least `unit` bytes each: refused when the bytes left cannot hold them (no list is
        ever sized from a count the file cannot back)."""
        var at = self.pos
        var n = self.word(what)
        if n < 0 or n > (self.end - self.pos) // unit:
            raise Error("ValueError: mojolearn: the model bytes are truncated or malformed: " + what + " counts "
                + String(n) + " items at offset " + String(at) + ", " + String(self.end - self.pos) + " bytes remain")
        return n

    def take(mut self, count: Int, what: String) raises -> Int:
        """`count` bytes and their padding: the address of the first."""
        var padded = (count + 7) // 8 * 8
        self.need(padded, what)
        var address = self.base + self.pos
        self.pos += padded
        return address

    def text(mut self, what: String) raises -> String:
        var n = self.count(what, 1)
        var address = self.take(n, what)
        if n == 0:
            return String("")
        var span = Span(unsafe_ptr=Pointer[UInt8, ImmUntrackedOrigin](unsafe_from_address=address), length=n)
        try:
            return String(from_utf8=span)
        except:
            raise Error("ValueError: mojolearn: the model bytes are malformed: " + what + " is not UTF-8 text")

    def ints(mut self, what: String) raises -> List[Int]:
        var n = self.count(what, 8)
        var values = List[Int](capacity=n)
        for _ in range(n):  # small-loop(a shape, a class-count list or fold rows, once per load)
            values.append(self.word(what))
        return values^

    def int64s(mut self, what: String) raises -> List[Int64]:
        var n = self.count(what, 8)
        var values = List[Int64](capacity=n)
        for _ in range(n):  # small-loop(the exact integers of one value, once per load)
            values.append(Int64(self.word(what)))
        return values^

    def numbers(mut self, what: String) raises -> List[Float64]:
        var n = self.count(what, 8)
        var values = List[Float64](capacity=n)
        for _ in range(n):  # small-loop(the numbers of one value or the NEW words of one state)
            values.append(self.number(what))
        return values^

    def texts(mut self, what: String) raises -> List[String]:
        var n = self.count(what, 8)
        var values = List[String](capacity=n)
        for _ in range(n):  # small-loop(the keys or texts of one value)
            values.append(self.text(what))
        return values^

    def child(mut self, what: String, depth: Int) raises -> _Reader:
        """A CHILD: its length checked against what remains of this node BEFORE anything of it is read, and its depth
        against the cap; the parent moves past it."""
        _depth(depth)
        var at = self.pos
        var length = self.word(what + "'s length")
        if length < 0 or length % 8 != 0 or length > self.end - self.pos:
            raise Error("ValueError: mojolearn: the model bytes are truncated or malformed: " + what + " at offset "
                + String(at) + " says " + String(length) + " bytes, " + String(self.end - self.pos) + " remain")
        var sub = _Reader(self.base, self.pos, self.pos + length)
        sub.foreign = self.foreign
        swap(sub.ended, self.ended)
        self.pos += length
        return sub^

    def rejoin(mut self, mut sub: _Reader):
        """`sub`, a `child` of this node, is read: the file's nested estimators so far go on here."""
        swap(self.ended, sub.ended)


def _depth(depth: Int) raises:
    if depth > META_ARCHIVE_DEPTH_CAP:
        raise Error("ValueError: mojolearn: the model bytes nest deeper than " + String(META_ARCHIVE_DEPTH_CAP)
            + " levels of nested estimators (a damaged or hostile file)")


def _foreign_inside(r: _Reader) raises -> Int:
    """The FOREIGN nodes the bytes of the node just read are inside of. A FOREIGN node holds a whole file, whose depth
    starts at 0 again, so the nodes are counted on their own: a library writes one only for a library it forwards to
    (fast GPU, then identical GPU, then CPU: core/column_forward.mojo), so a saved file holds at most two inside one
    another, and a file nested past META_FOREIGN_DEPTH_CAP is refused before the stack grows with it."""
    if r.foreign >= META_FOREIGN_DEPTH_CAP:
        raise Error("ValueError: mojolearn: the model bytes nest more than " + String(META_FOREIGN_DEPTH_CAP)
            + " nested estimators of other libraries inside one another (a damaged or hostile file)")
    return r.foreign + 1


# ------------------------------------------------------------------ THE SAVE


def _fits(index: Int) -> Bool:
    """(lane lack-a2) Schema estimator `index` has a fit method (a FIT op); False for the classes Python counts
    fitted from construction. One pass over its methods, once per hand-over."""
    try:
        ref e = schema_estimator_ref(index)[]
        for i in range(len(e.methods)):  # small-loop(the estimator's methods)
            if e.methods[i].op == MEMBER_OP_FIT:
                return True
    except:
        return True
    return False


def meta_archive_save(plan: MemberPlan, record: MemberSchemaRecord, state: Int, shares: Bool = False,
                      streams: Bool = False) raises -> List[UInt8]:
    """The "mojolearn-meta-1" bytes of the fitted META `state` made by name (module note). Refused in words: an
    unfitted state (scikit-learn's NotFittedError words), anything the walk cannot carry (module note). `shares`,
    `streams`: `_Writer`'s (a caller's save; a copy made through these bytes takes neither), and a caller's save names the
    classes it holds (the CLASSES section). Once per save."""
    var places = _Writer()
    if shares:
        places.held_for = _HELD_FOR_FILE
    return _archive_bytes(plan, record, state, shares, streams, places)


def _archive_bytes(plan: MemberPlan, record: MemberSchemaRecord, state: Int, shares: Bool, streams: Bool,
                   mut places: _Writer) raises -> List[UInt8]:
    """`meta_archive_save`; the nested estimators it wrote (`_Writer.ended`, `ended_fit`) are moved into `places`, for a
    state blob's last section (`meta_state_bytes`), and the classes it holds (`classes`), for its head."""
    # lane iterimp-save (2026-12-10): an IterativeImputer is saved by the same walk (module note THE ITERATIVEIMPUTER);
    # its refusal here ("not saved to bytes yet") is gone
    var fitted = True
    if not record.fitted and not _fit_in_member(plan.family) and not _member_holds(plan, state):
        # (leftovers2) a held family is always saved with its walk: its fit lives in the member (conformalize, the
        # explainer's construction), not in the record; an unfitted one walks its empty words, as Python pickles it
        if plan.family != MEMBER_FAMILY_ENSEMBLE and not _fits(record.index):
            # (lane lack-a2) a class with no fit (the copulas, the GP kernel specifications: fitted from construction,
            # as in Python): the hand-over is its settings alone, which the other library makes by name
            fitted = False
        else:
            raise Error("NotFittedError: This " + record.name + " instance is not fitted yet. Call 'fit' with "
                + "appropriate arguments before using this estimator.")
    var w = _Writer()
    w.shares = shares
    w.streams = streams
    w.held_for = places.held_for
    var total_at = _open_file(w, String(META_ARCHIVE_FORMAT), META_ARCHIVE_VERSION)
    _save_named(w, record, plan, state, fitted, 0)
    var bytes = _close_walk(w, total_at)
    swap(places.ended, w.ended)
    swap(places.ended_fit, w.ended_fit)
    swap(places.classes, w.classes)
    return bytes^


def meta_settings_save(plan: MemberPlan, record: MemberSchemaRecord, state: Int,
                       whole: Bool = False) raises -> List[UInt8]:
    """THE SETTINGS HAND-OVER (lane misc-b2, 2026-12-07; core/check_entry.mojo `check(fit_both=True)`, Python's
    `_check_both.rebuilt` / `on_device(fitted=False)`: the same class and parameters built on the other side): the
    "mojolearn-meta-1" bytes of `record`'s class and settings (its nested estimators' settings as CHILD NAMEDs, its grid
    and folds) under the top mark META_MARK_SETTINGS, fitted or not, for every class made by name; `meta_archive_load`
    makes it back by name, UNFITTED, on the device it is given (its `device` parameter set as for any load). Nothing
    fitted is read or written. Once per check; no loop beyond the settings' own values."""
    var places = _Writer()
    return _settings_bytes(plan, record, state, whole, places)


def _settings_bytes(plan: MemberPlan, record: MemberSchemaRecord, state: Int, whole: Bool,
                    mut places: _Writer) raises -> List[UInt8]:
    """`meta_settings_save`; `places` as `_archive_bytes` gives it."""
    if not record.named():
        raise Error("TypeError: check: fit_both rebuilds the estimator by name in the other library: make it by name "
            + "(mojolearn_estimator_new_named)")
    var w = _Writer()
    w.shares = whole
    w.streams = whole
    w.held_for = places.held_for
    var total_at = _open_file(w, String(META_ARCHIVE_FORMAT), META_ARCHIVE_VERSION)
    _save_named(w, record, plan, state, False, 0, True)
    var bytes = _close_walk(w, total_at)
    swap(places.ended, w.ended)
    swap(places.ended_fit, w.ended_fit)
    swap(places.classes, w.classes)
    return bytes^


def _hold_named(mut w: _Writer, record: MemberSchemaRecord) raises:
    """The classes a NAMED node's meaning depends on: the state's own and, for each estimator parameter it was given none
    of, the class its description names for None ("default_estimator"), whose defaults the next fit of the loaded state
    reads (a class that is named so names none itself: tools/tests/test_gen_member_schema.py). One pass over the class's
    parameters per NAMED node of a caller's save."""
    if record.index < 0:
        return  # (no class to name: the save refuses such a state in its own words)
    w.hold(record.index)
    ref e = schema_estimator_ref(record.index)[]
    for j in range(len(e.params)):  # small-loop(the class's parameters)
        if e.params[j].est_default_name.byte_length() == 0:
            continue
        var given = False
        for k in range(len(record.keys)):  # small-loop(the state's named values)
            if record.keys[k] == e.params[j].name:
                given = record.values[k].kind != SCHEMA_VALUE_NONE
        if not given:
            w.hold(schema_find(e.params[j].est_default_name))


def _close_walk(mut w: _Writer, total_at: Int) raises -> List[UInt8]:
    """`_close_file` of a "mojolearn-meta-1" file, its CLASSES section written first (module note): the classes the file
    holds, each with its schema word, for a caller's model file (_HELD_FOR_FILE); none for the bytes inside a state blob,
    whose head names them, and for the bytes this library reads back itself. One name and one word a class, once per save."""
    var at = len(w.bytes)
    var count = len(w.classes) if w.held_for == _HELD_FOR_FILE else 0
    w.word(count)
    for k in range(count):  # small-loop(the classes inside one file: a handful)
        var index = w.classes[k]
        w.text(schema_estimator_ref(index)[].name)
        w.word(saved_class_word(index))
    w.word(at)
    return _close_file(w, total_at)


def _classes_held(mut r: _Reader, count: Int, what: String) raises:
    """`count` classes, a TEXT and a schema word each, of a state of class `what` ("": the first one named): the first this
    library describes otherwise is refused in words. ONE BODY of a state blob's head and a model file's CLASSES section.
    One name scan and one compare a class, once per load."""
    var owner = what.copy()
    for _ in range(count):  # small-loop(the classes inside one file: a handful)
        var name = r.text("a class's name")
        var word = r.word("a class's schema word")
        if owner.byte_length() == 0:
            owner = name.copy()
        var changed = saved_class_changed(name, word)
        if changed.byte_length() > 0:
            raise Error("ValueError: this " + owner + " " + changed + ": fit it again")


def _save_named(mut w: _Writer, record: MemberSchemaRecord, plan: MemberPlan, state: Int, fitted: Bool,
                depth: Int, settings_mark: Bool = False, with_fit: Bool = True) raises:
    """NAMED: `record`'s class and settings (its nested estimators' settings as CHILD NAMEDs, recursively), its grid
    and folds; with `fitted`, its fitted shape, labels and the MEMBER walk of `state` on `plan`. `settings_mark` (lane
    misc-b2, the top of a settings hand-over only): the mark META_MARK_SETTINGS, nothing fitted written, and no
    nested estimator of the subtree saved with a fit (`with_fit` False below it; leftovers2: a held family's values)."""
    _depth(depth)
    if w.held_for != _HELD_FOR_NONE:
        _hold_named(w, record)
    w.text(record.name)
    var mark = 1 if fitted else 0
    if settings_mark:
        mark = META_MARK_SETTINGS
    elif fitted and not record.fitted and _saves_whole(plan.family):
        mark = META_MARK_HELD  # lane w776: its member's state follows, which no fit made
    w.word(mark)
    var fit_values = with_fit and not settings_mark
    var used = List[Bool](length=len(record.nested_index), fill=False)
    # lane meta-rest (THE FOREIGN CHILD): the pairs (u, H) of this META's plan store entry, read once per META node
    # (core/seam_meta_foreign.mojo); empty, with no lock, for every other plan (a kept copy's MemberPlan() included)
    var foreign = seam_meta_plan_foreign(plan)
    w.word(len(record.keys))
    for k in range(len(record.keys)):  # small-loop(the named values of one estimator)
        w.text(record.keys[k])
        # (an ImportedTreeModel's model_file carries the model's text: core/member_host_door.mojo `_imported_source`)
        _save_value(w, record.values[k], record, used, depth, foreign, fit_values)
    w.word(len(record.grid_keys))
    # the construction kept copies of the named values' estimators and none of a grid's: a candidate its caller freed is
    # refused in `_save_template`'s words, never read from the copy another estimator of its class left
    var none_kept = List[Bool](length=len(record.nested_index), fill=True)
    var at = 0
    for g in range(len(record.grid_keys)):  # small-loop(the grid entries of one search)
        w.word(record.grid_dicts[g])
        w.text(record.grid_keys[g])
        var c = record.grid_counts[g]
        w.word(c)
        for j in range(c):  # small-loop(the candidate values of one grid entry)
            _save_value(w, record.grid_values[at + j], record, none_kept, depth, List[Int](), False)
        at += c
    w.word(1 if record.grid_listed else 0)  # lane wire6 (audit-move-a W3): the grid was given as a list of dicts
    w.int64s(record.fold_train)
    w.ints(record.fold_train_ends)
    w.int64s(record.fold_test)
    w.ints(record.fold_test_ends)
    if not fitted:
        return
    w.ints(record.fitted_shape)
    w.word(len(record.labels))
    # lane w15-audit (item 2): TEXT classes of a fit on OBJECT labels say so in their dtype word (MEMBER_TEXT_OBJECTS
    # beside MEMBER_LABELS_TEXT, `_read_labels` takes it off and the load's record keeps the form), so a META's model
    # file, a nested held state, a best_estimator_ / fitted META clone (both made through this walk) answer classes_ and
    # predict in the form the fit had; was dropped (only the state blob's envelope carried record.y_dtype). One AND
    var objects_word = MEMBER_TEXT_OBJECTS if (record.y_dtype >= 0
                                               and (record.y_dtype & MEMBER_TEXT_OBJECTS) != 0) else 0
    for j in range(len(record.labels)):  # small-loop(the outputs' class labels: one, or one per output)
        ref labels = record.labels[j]
        w.word(labels.dtype | (objects_word if labels.dtype == MEMBER_LABELS_TEXT else 0))
        w.word(len(labels.words))
        for q in range(len(labels.words)):  # small-loop(the classes of one output)
            w.bits(labels.words[q])
        w.raw(Int(labels.text.unsafe_ptr()), len(labels.text))
    # version 3: the dtype of the fit's NUMERIC labels (int32 labels: MEMBER_I32), which LABELS stores as int64 / float64
    # words, so the load answers classes_ and predict in it as the fitted state did (`_load_fit`); -1 for text labels
    # (their form is the LABELS word above) and for no labels. One word per fitted NAMED
    var labels_dtype = -1
    if record.y_dtype >= 0 and len(record.labels) > 0 and not record.labels[0].is_text():
        labels_dtype = record.y_dtype & 255
    w.word(labels_dtype)
    # version 4: the fit's y rank and feature names, which the record holds and no member block does. Two words and the
    # names per fitted NAMED
    w.word(_fit_marks(record))
    w.texts(record.feature_names)
    w.word(record.feature_names_mode)
    w.word(1 if record.copied else 0)  # version 5: input_copied_ / fortran_copied_, one word per fitted NAMED
    # core-owed-b (2026-12-11; adapter audit cxa-adapters-b: SGDClassifier, LinearSVC, Perceptron, RidgeClassifier,
    # PassiveAggressiveClassifier, LogisticRegressionCV restored from a state blob were refused "... needs its class
    # count at import"): the k-NN rule below holds for EVERY classifier made by name whose hand-over is this archive (a
    # class with no model file of its own): its plan carries no class count, so the head takes it from the record's
    # tables. Was the NEIGHBORS family only. A META's and a held family's counts come from their own walk (unchanged)
    var held = plan.copy()
    if (plan.family != MEMBER_FAMILY_ENSEMBLE and not _held_family(plan.family)
            and plan.classes == 0 and len(plan.class_counts) == 0):
        # lane labels-2d, audit labels-2d D3: a k-NN classifier fitted on labels by name (RadiusNeighborsClassifier,
        # which has no model file of its own, so its hand-over is this archive): the member's completing import reads
        # the class count (`call.classes`, one output: cluster/neighbors_member.mojo `_import` refuses 0) or each
        # output's (`call.class_counts`), which a state made by name does not carry in its plan (no fit sets
        # plan.classes); the head takes them from the record's tables, as the k-NN file does. Before this a fitted
        # one-output RadiusNeighborsClassifier's hand-over wrote 0 and did not load. One family compare for every
        # other save
        if len(record.labels) == 1:
            held.classes = record.labels[0].count()
        elif len(record.labels) > 1:
            for j in range(len(record.labels)):  # small-loop(the outputs)
                held.class_counts.append(record.labels[j].count())
        elif (record.mask & MEMBER_CAN_CLASSIFIER) != 0:
            held.classes = _codes_count(plan, record, state)
    _save_member(w, held, state, depth + 1, True)


def _codes_count(plan: MemberPlan, record: MemberSchemaRecord, state: Int) -> Int:
    """The class count of a classifier fitted on class codes 0 .. k-1 (its record keeps no labels), as its fitted shape
    says it (core/member_host_surface.mojo `member_host_shape`: what a plain file's class table reads,
    core/archive_member_common.mojo `archive_classes_member`); 0 when the family answers no shape. Lane w723: the head
    said 0, so a RidgeClassifier fitted on codes was refused at the load "needs its class count". Once per save."""
    try:
        return member_host_shape(plan, state, record.mask, record.kind, record.fitted_shape)[2]
    except:
        return 0


def _save_value(mut w: _Writer, v: SchemaValue, record: MemberSchemaRecord, mut used: List[Bool], depth: Int,
                foreign: List[Int], with_fit: Bool) raises:
    """VALUE: every field of a named value; an estimator value's handles as markers and CHILD NAMEDs (a nested
    estimator of the other library as a CHILD FOREIGN: `_save_template`, lane meta-rest). `foreign`: the pairs of the
    record's own META plan (`seam_meta_plan_foreign`)."""
    w.word(v.kind)
    w.number(v.number)
    # lane w696c: an estimator value's `integer` is its state's HANDLE, a number of this process: 0 is written (a load
    # never read it: `_read_value` puts the state it made). Written as it was, two saves of one model differed, so the
    # model file of every estimator that holds an estimator had another model_sha256 in each process
    w.word(0 if v.kind == SCHEMA_VALUE_ESTIMATOR else Int(v.integer))
    w.word(v.cols)
    w.text(v.text)
    # the elements WHERE THEY ARE (lane care-members): a LENT view (core/member_lent.mojo: `numbers` empty, the elements
    # in the caller's memory) wrote an empty list, so the loaded state lost the array; the file holds the elements and
    # the loaded value owns them (as the plain save's `archive_named_value` reads a view: `lent_owned`). One pass, no copy
    var count = lent_len(v)
    w.word(count)
    if lent_is_f32(v):
        # (lane parity-wiring, PW-4) a float32 view: its elements widened exactly as they are written
        var src32 = MutPointer[Float32, MutUntrackedOrigin](unsafe_from_address=v.lent_data)
        for k in range(count):  # small-loop(the numbers of one value, once per save)
            w.number(Float64(src32[unsafe_offset=k]))
    else:
        var src = lent_f64_ptr(v)
        for k in range(count):  # small-loop(the numbers of one value, once per save)
            w.number(src[unsafe_offset=k])
    _ = len(v.numbers)  # read through `src` above (an owned value's elements)
    w.texts(v.keys)
    w.int64s(v.exact)
    w.texts(v.texts)
    w.ints(v.shape)  # version 4: an array parameter's own extents and element type (SchemaValue.shape / elem_dtype)
    w.word(v.elem_dtype)
    if v.kind != SCHEMA_VALUE_ESTIMATOR and v.kind != SCHEMA_VALUE_ESTIMATOR_LIST:
        if not w.streams or not seed_marked(v):
            w.word(0)
            return
        # lane w776 (A RandomStream GIVEN AS A SEED): the stream, at its position, whatever else is saved of its holder
        w.word(1)
        _save_template(w, v, 0, record, used, depth + 1, True, foreign)
        return
    w.word(len(v.handles))
    for i in range(len(v.handles)):  # small-loop(the handles of one estimator value)
        var h = Int(v.handles[i])
        if h == SCHEMA_HANDLE_DROP:
            w.word(_MARK_DROP)
        elif h == SCHEMA_HANDLE_PASSTHROUGH:
            w.word(_MARK_PASSTHROUGH)
        elif h <= 0:
            w.word(_MARK_NONE)
        else:
            # the marker (CHILD or FOREIGN) and the node are written by `_save_template`, which decides (lane meta-rest)
            _save_template(w, v, i, record, used, depth + 1, with_fit, foreign)


def _save_template(mut w: _Writer, v: SchemaValue, i: Int, record: MemberSchemaRecord, mut used: List[Bool],
                   depth: Int, with_fit: Bool, foreign: List[Int]) raises:
    """A nested estimator's settings (module note THE NESTED ESTIMATORS' SETTINGS AT SAVE), its marker first: its live
    handle's record, else the copy `record` kept at construction (the first unused entry of its class), else refused
    in words. Lane meta-rest (module note THE FOREIGN CHILD): a live handle of a library this one forwards to is
    written by that library as its state blob (CHILD FOREIGN); a freed one whose kept copy is at a position the
    record's META plan holds a foreign pair for (`foreign`: (u, H); the kept copies are in the admission's nested
    order, core/member_host_params.mojo `member_host_meta_new_named`) as a state blob of that copy's settings, tagged
    with H's library (module note THE FOREIGN CHILD). One compare more per nested
    estimator of a save; the forwarded calls only for such an estimator."""
    var h = Int(v.handles[i])
    var want = v.nested[i].index if i < len(v.nested) else -1
    var live = 0
    var other = False  # lane meta-rest: a live state of a library this one forwards to, made by name
    var other_library = -1
    var other_family = -1
    var other_kind = -1
    try:
        # lane w60a-live-state: a nested state its C caller freed while this state HOLDS it (free-pending: the search an
        # IterativeImputer, RFE or carrier renews per fit, core/member_state_ops.mojo `member_state_hold_callers`) is
        # whole and current, and is saved as it is, with its grid and folds (a record's, never a named value: the
        # construction copy below has none, so the loaded state's search lost its grid). A live handle pays nothing
        # more (the held lookup runs only after the live one refused); once per nested estimator of a save
        var entry = member_state_find_held(h)
        if (entry[].library == MEMBER_STATE_LIBRARY and entry[].record.named()
                and (want < 0 or entry[].record.index == want)):
            live = Int(entry)
        elif (entry[].live and entry[].library != MEMBER_STATE_LIBRARY and column_forward_owned(entry[].library)
                and entry[].record.named() and (want < 0 or entry[].record.index == want)):
            other = True
            other_library = entry[].library
            other_family = entry[].family
            other_kind = entry[].plan.kind
    except:
        live = 0  # a freed handle: the construction's copy below
    if live != 0:
        var entry = MemberStatePtr(unsafe_from_address=live)
        # lane w776: a stream or a generator is its position, whoever holds it
        var held = entry[].plan.family == MEMBER_FAMILY_RANDSTREAM or entry[].plan.family == MEMBER_FAMILY_NN_GENERATOR
        if (with_fit or w.streams) and record.index >= 0 and not held:
            var holder = schema_estimator_ref(record.index)[].family
            # leftovers2: a conformal class's or an explainer's estimator value names ITS OWN copy (the construction
            # cloned it): saved with its fit, so the load's construction copies it fitted as the first one did (a
            # settings hand-over, check(fit_both=True), keeps the settings only). Lane w776: and a state no fit made
            # (THE STATES NO FIT MADE) that any holder but a meta-estimator uses as it is
            held = (with_fit and _held_family(holder)) or (
                holder != MEMBER_FAMILY_ENSEMBLE and _saves_whole(entry[].plan.family))
        var place = w.place_of(h, held)
        if place >= 0:
            w.word(_MARK_SHARED)  # lane w776 (ONE OBJECT NAMED TWICE)
            w.word(place)
            return
        if held and entry[].record.pending != 0:
            _save_waiting(w, h, entry[].record.pending, depth)
            return
        w.word(_MARK_CHILD)
        var at = w.open()
        if held:
            _save_held(w, h, depth)
        else:
            # lane w784: its newest settings, as get_params answers them and its own clone takes them: a set_params that waits
            # for its next fit was left out, and the loaded holder fitted it with the values before
            var newest = entry
            if entry[].record.pending != 0:
                newest = member_state_find(entry[].record.pending)
            _save_named(w, newest[].record, newest[].plan, newest[].state, False, depth, False, with_fit)
        w.close(at)
        w.end_of(h, held)
        return
    var copy_at = _kept_at(record, used, want)
    if other:
        # its current settings, as Python's pickle holds the nested object as it is now; its kept copy is taken so a
        # later freed handle of the same class reads the next one
        if copy_at >= 0:
            used[copy_at] = True
        _save_foreign(w, other_library, other_family, other_kind, h, COLUMN_FORWARD_STATE_SAVE_ENTRY)
        return
    if record.index >= 0 and with_fit and schema_estimator_ref(record.index)[].family == MEMBER_FAMILY_CROSS_VENDOR:
        # lane w776: a Worker's `state` its caller freed (it keeps its feed, rates and trainer alive): the trainer made
        # from it is among the Worker's saved parts, so the load needs no other
        if copy_at >= 0:
            used[copy_at] = True
        w.word(_MARK_NONE)
        return
    if copy_at >= 0:
        used[copy_at] = True
        var kept = MemberSchemaRecord()
        kept.index = want
        kept.name = schema_estimator_ref(want)[].name.copy()
        kept.keys = record.nested_keys[copy_at].copy()
        kept.values = record.nested_values[copy_at].copy()
        var held = _foreign_held(foreign, copy_at, want, len(record.nested_index) == 1)
        if held != 0:
            # a freed nested meta-estimator of the other library (lane meta-rest): its construction copy's settings
            # (this record's: a search's pairs after a fit are its candidates', not its base's), with its own nested
            # estimators' copies taken from H's record (the other library's copy of it keeps them), as a state blob
            # that library makes back (the settings format is the same in every library: core code, one body)
            var source = member_state_find(held)
            var library = source[].library
            var family = source[].family
            kept.nested_index = source[].record.nested_index.copy()
            kept.nested_stages = source[].record.nested_stages.copy()
            kept.nested_keys = source[].record.nested_keys.copy()
            kept.nested_values = source[].record.nested_values.copy()
            var blob = meta_state_bytes(MemberPlan(), kept, 0, COLUMN_FORWARD_ABI_VERSION)
            _write_foreign(w, library, family, 0, blob)
            return
        w.word(_MARK_CHILD)
        var at = w.open()
        _save_named(w, kept, MemberPlan(), 0, False, depth)
        w.close(at)
        w.end_of(0, False)
        return
    if record.index >= 0 and with_fit and schema_estimator_ref(record.index)[].family == MEMBER_FAMILY_LM_CAUSAL:
        # lane w776: a CausalLM's plan its caller freed: the model's saved parts hold the plan's text themselves, so the
        # load makes the model from them (`_blank`). Was refused: "keep its handle alive until the save"
        w.word(_MARK_NONE)
        return
    # audit verify-parts K6 (2026-12-09; native check core_state_check test_meta_clone_is_made_from_settings, which
    # reading could not settle): on this refusal path only, with MOJOLEARN_VERIFY_TRACE=1, what the lookup had: `want`
    # (the value's nested class index; -1 skips the kept copies), the value's nested count, and every kept copy's class
    # index and whether it was used. Nothing on a save that finds its copy
    if String(getenv("MOJOLEARN_VERIFY_TRACE", "")) == "1":
        print("mojolearn trace _save_template: want", want, "value nested", len(v.nested), "handles", len(v.handles),
              "kept", len(record.nested_index), flush=True)
        for j in range(len(record.nested_index)):  # small-loop(the kept nested estimators, on a refusal only)
            print("mojolearn trace _save_template: kept", j, "index", record.nested_index[j], "used",
                  used[j] if j < len(used) else False, flush=True)
    var shown = v.nested[i].name.copy() if i < len(v.nested) else String("estimator")
    raise Error("ValueError: mojolearn core C API: the nested " + shown + " (state " + String(h) + ") of this "
        + record.name + " was freed and the meta-estimator kept no copy of its settings (a nested meta-estimator's own "
        + "nested estimators, a cv splitter or a scorer): keep its handle alive until the save")


def _kept_at(record: MemberSchemaRecord, used: List[Bool], want: Int) -> Int:
    """The first unused construction copy of class `want` in `record` (-1: none, or `want` < 0). A scan of the
    handful of nested estimators, once per nested estimator of a save."""
    if want < 0:
        return -1
    for j in range(len(record.nested_index)):  # small-loop(the nested estimators the construction kept)
        if not used[j] and record.nested_index[j] == want:
            return j
    return -1


def meta_lend_grid(mut dst: MemberSchemaRecord, src: MemberSchemaRecord):
    """A search's param grid and listed folds (its record's, never a named value: a construction by name from its
    settings alone has none) copied from `src` into `dst` when `dst` has no grid of its own (lane w50-core: a candidate
    of a grid over a search base, model_selection/meta_admit_search.mojo `_settings_made`, and its refitted best,
    `meta_fitted_meta_clone`). Once per such candidate or best; a few small lists."""
    if len(dst.grid_keys) > 0:
        return
    dst.grid_dicts = src.grid_dicts.copy()
    dst.grid_keys = src.grid_keys.copy()
    dst.grid_counts = src.grid_counts.copy()
    dst.grid_values = src.grid_values.copy()
    dst.grid_listed = src.grid_listed
    if len(dst.fold_test_ends) == 0:
        dst.fold_train = src.fold_train.copy()
        dst.fold_train_ends = src.fold_train_ends.copy()
        dst.fold_test = src.fold_test.copy()
        dst.fold_test_ends = src.fold_test_ends.copy()


# (`meta_kept_copy`, the construction copy of one nested handle: moved unchanged to core/meta_kept_copy.mojo by lane
# w60-live-state, so core/member_host_params.mojo, which this module imports, reads it too)


def _foreign_held(foreign: List[Int], u: Int, want: Int, single: Bool) -> Int:
    """The other library's C state H of the foreign pair at nested position `u` (lane meta-rest; `foreign` the pairs
    (u, H) of the META plan, core/seam_meta_foreign.mojo), when H is a live state of class `want`; 0 otherwise (the
    position is this library's). `single`: the META holds one nested estimator (a search's base, a unit kind's), so
    any pair of that class names it (a fitted search's pairs are its admitted candidates', at their slots). A scan of
    a handful of words; the table read only for a pair taken."""
    for k in range(len(foreign) // 2):  # small-loop(the META's foreign nested meta-estimators)
        if foreign[2 * k] != u and not single:
            continue
        var h = foreign[2 * k + 1]
        try:
            var entry = member_state_find(h)
            if entry[].record.named() and entry[].record.index == want:
                return h
        except:
            pass  # gone: the position is saved from its copy, as before
    return 0


def _save_foreign(mut w: _Writer, library: Int, family: Int, kind: Int, handle: Int, which: Int) raises:
    """A FOREIGN node (module note THE FOREIGN CHILD), its marker first: C state `handle` of library `library` (a word
    `column_forward_owned` answers True for) written BY THAT LIBRARY through `which` (its state blob, or its model
    file: core/column_forward.mojo `column_forward_bytes`), copied once into the file. Once per foreign nested
    estimator of a save."""
    var bytes = column_forward_bytes(library, which, family, handle)
    _write_foreign(w, library, family, kind, bytes)


def _write_foreign(mut w: _Writer, library: Int, family: Int, kind: Int, bytes: List[UInt8]):
    """The marker and the FOREIGN node around `bytes` (that library's state blob or model file), copied once."""
    w.word(_MARK_FOREIGN)
    var at = w.open()
    w.word(library)
    w.word(family)
    w.word(kind)
    w.raw(Int(bytes.unsafe_ptr()), len(bytes))
    _ = len(bytes)  # read through its address above
    w.close(at)


struct MetaForeignNested(Movable):
    """The foreign nested meta-estimators of one META node (lane meta-rest): for each pair (u, H) of its plan store
    entry, H (the other library's unfitted copy, whose record holds its settings) and the plan store entry of that
    library H's plan names (`entries`): a nested plan whose NEW words name that entry was made from H's plan (every
    per-fit nested state, every unit of a unit kind, a search's refitted best). Read once per META node of a save
    that walks nested states, or of a nested attribute read (ensemble/meta_admit_result.mojo)."""
    var held: List[Int]
    var entries: List[Int]

    def __init__(out self, plan: MemberPlan) raises:
        self.held = List[Int]()
        self.entries = List[Int]()
        var pairs = seam_meta_plan_foreign(plan)
        for k in range(len(pairs) // 2):  # small-loop(the META's foreign nested meta-estimators)
            var h = pairs[2 * k + 1]
            try:
                var entry = member_state_find(h)
                if len(entry[].plan.params) >= 2:
                    self.held.append(h)
                    self.entries.append(Int(entry[].plan.params[1]))
            except:
                pass  # gone: no nested state can be made from it

    def of(self, plan: MemberPlan) -> Int:
        """H for a nested state on `plan` when that plan was made from a foreign pair's H; 0 otherwise (one family
        compare per nested state, a scan of a handful of words for a META plan)."""
        if len(self.held) == 0 or plan.family != MEMBER_FAMILY_ENSEMBLE or len(plan.params) < 2:
            return 0
        var named = Int(plan.params[1])
        for k in range(len(self.held)):  # small-loop(the META's foreign nested meta-estimators)
            if self.entries[k] == named:
                return self.held[k]
        return 0


def _save_foreign_member(mut w: _Writer, plan: MemberPlan, state: Int, held: Int) raises:
    """A fitted nested state of the other library (module note THE FOREIGN CHILD, MEMBER side): a state table entry is
    minted for member state `state` on `plan` under that library's word, with H's (`held`) settings record marked
    fitted, so THAT library's mojolearn_model_save writes it as its own model file (its code walks its own state);
    the entry is then released without freeing `state` (the outer META still holds it). Once per such nested state of
    a save."""
    var source = member_state_find(held)
    var library = source[].library
    var bytes = _foreign_model_bytes(library, plan, state, source[].record.copy())
    _write_foreign(w, library, MEMBER_FAMILY_ENSEMBLE, plan.kind, bytes)


def _foreign_model_bytes(library: Int, plan: MemberPlan, state: Int,
                         var record: MemberSchemaRecord) raises -> List[UInt8]:
    """The model file of member state `state` on `plan` (a META state the other library's member made), written BY
    THAT LIBRARY (`library`): a state table entry minted for it under that library's word with `record` (its settings,
    marked fitted), that library's mojolearn_model_save through the forward (its code walks its own state), then the
    entry released WITHOUT freeing `state` (its holder keeps it). On a refusal the entry is released the same way.
    Once per foreign fitted nested state of a save or a read."""
    record.fitted = True
    record.save_bytes = List[UInt8]()
    var temp = member_state_mint(plan.copy(), state, record^)
    var bytes = List[UInt8]()
    try:
        var entry = member_state_find(temp)
        entry[].library = library  # the library whose code made `state` (its own save then reads it)
        bytes = column_forward_bytes(library, COLUMN_FORWARD_MODEL_SAVE_ENTRY, MEMBER_FAMILY_ENSEMBLE, temp)
    except error:
        member_state_release(temp)  # the entry only: `state` stays its holder's
        raise error^
    member_state_release(temp)
    return bytes^


def _class_index(d: SchemaDirectory, family: Int, kind: Int) -> Int:
    """The public class of member `family` and `kind` (the first schema estimator of that pair) by its index in the table's
    directory `d`, -1 when no class names it (an internal kind). One pass over the schema per distinct (family, kind) per
    save (`_Writer.class_of` keeps the last answer)."""
    for i in range(d.count):  # small-loop(the schema's estimators, once per distinct family and kind)
        if d.family_at(i) == family and d.kind_at(i) == kind:
            return i
    return -1


def _class_of(family: Int, kind: Int) raises -> String:
    """`_class_index`'s class by its own name (the index holds the constructor's), "" for none: a refusal's word."""
    var d = schema_directory()
    return d.name_at(_class_index(d, family, kind))


def _save_member(mut w: _Writer, plan: MemberPlan, state: Int, depth: Int, named: Bool = False) raises:
    """MEMBER: the state's head (class, family, kind, classes, counts, NEW words) and its EXPORT-by-index walk; a META's
    nested states as CHILD MEMBERs in member order, recursively. `named`: the fit of a NAMED node, whose load makes the
    state from the node's settings and reads no NEW word (`_load_fit`)."""
    _depth(depth)
    var meta = plan.family == MEMBER_FAMILY_ENSEMBLE
    var class_name = w.class_of(plan.family, plan.kind, named)  # the schema scan once per distinct pair (lane care-members)
    w.text(class_name)
    w.word(plan.family)
    w.word(plan.kind)
    var view = MetaStateView()
    var classes = plan.classes
    if meta and state != 0:
        if plan.kind == META_ITERIMP:
            # lane iterimp-save (module note THE ITERATIVEIMPUTER): its step states, from its own owner
            view = _iterimp_view(state)
        else:
            view = seam_meta_state_view(state)  # the nested plans and states, copied once (refused when not fitted)
        classes = view.classes
    w.word(classes)
    w.ints(plan.class_counts)
    if (meta or named) and len(plan.params) > 0:
        # (lane w723: and the words of a NAMED node's own fit, one of which may be a splitter's handle, RidgeCV's cv)
        # lane w696c: a META's NEW words after its kind name THIS process's plan store entry (and its thread cap): the
        # load reads the kind word alone (`_load_member`, `_iterimp_step_plan`), so the others are not written; two
        # saves of one model differed by them
        w.numbers(List[Float64](length=1, fill=plan.params[0]))
    elif member_handle_word(plan.family, plan.params) >= 0:
        w.numbers(member_handle_words_saved(plan.family, plan.params))  # (lane w1072: a held estimator's word as 0)
    else:
        w.numbers(plan.params)
    if state == 0:
        w.word(0)  # no state (a search fitted with refit=False holds no refitted best)
        return
    w.word(1)
    # lane w800: a Sequential whose parameters nothing has made yet is its layers and configuration, two blocks by name
    var declared = plan.family == MEMBER_FAMILY_NN_SEQUENTIAL and _sequential_declared(plan, state)
    if plan.family == MEMBER_FAMILY_NN_SEQUENTIAL and not declared:
        # lane w776: a Sequential's whole state is its model file, the one block its IMPORT takes (its blocks by index are
        # reads: the walk wrote them and no load took them)
        var file = archive_sequential_bytes(plan, state)
        w.word(1)
        w.word(SEQ_BLOCK_CHECKPOINT)
        w.word(_FORM_RAW)
        w.word(1)
        w.word(len(file))
        w.word(MEMBER_U8)
        w.word(len(file))
        w.bytes.extend(file^)
        w.pad()
        return
    # lane w776: a member that saves itself hands its parts by name (core/saved_parts.mojo), any
    # other its blocks by index: the first block's name and the flags, chosen once
    var parts = _saves_parts(plan.family) or declared
    var first_block = SEQ_BLOCK_DECLARED if declared else (MEMBER_BLOCK_SAVED if parts else 0)
    var walk_flags = 0 if parts else MEMBER_BLOCK_BY_INDEX
    var first = member_call_of(plan, state)
    first.block = first_block
    first.flags = walk_flags
    _ = member_call(plan.member, MEMBER_OP_EXPORT, first)
    var count = first.out_cols
    if count < 1:
        raise Error("RuntimeError: mojolearn core C API: a nested " + _shown(plan) + " state exports no block to save")
    # A state fitted on class codes may state more classes than it was given rows, and its blocks then hold no value a class.
    # The load holds a count to the bytes of the file (`_class_counts_held`), so a file shorter than its counts carries one
    # zero byte a class: every model saved here loads, and a number alone still sizes nothing. Two compares per member
    var stated = 0
    for k in range(len(plan.class_counts)):  # small-loop(the outputs of one member)
        stated += plan.class_counts[k]
    stated = max(stated, classes)
    var room = stated > len(w.bytes)
    w.word(count + (1 if room else 0))
    if room:
        w.word(_BLOCK_CLASS_ROOM)
        w.word(_FORM_RAW)
        w.word(stated)
        w.word(1)
        w.word(MEMBER_U8)
        w.room(stated)
    for i in range(count):  # small-loop(the fitted blocks of one state)
        var exported = member_call_of(plan, state)
        if i == 0:
            # lane w784: the first block is the one the count was asked with, its view still the member's: it was asked for
            # again, and a member that gathers its state at part 0 (a trainer's, an optimizer's, a CausalLM's tensors)
            # brought it down from its device twice
            swap(exported, first)
        else:
            exported.block = first_block + i
            exported.flags = walk_flags
            _ = member_call(plan.member, MEMBER_OP_EXPORT, exported)
        w.word(exported.block)  # the name to import it under
        if meta and exported.block == META_BLOCK_NESTED:
            w.word(_FORM_CHILDREN)
            w.word(len(view.states))
            # lane meta-rest (THE FOREIGN CHILD): a nested state made from a foreign pair's plan is written by its
            # library; the pairs are read once per META node (none: no lock beyond the seam's one read)
            var foreign = MetaForeignNested(plan)
            for u in range(len(view.states)):  # small-loop(the nested states of one META, in member order)
                var held = foreign.of(view.plans[u]) if view.states[u] != 0 else 0
                if held != 0:
                    _save_foreign_member(w, view.plans[u], view.states[u], held)
                    continue
                w.word(_MARK_CHILD)
                var at = w.open()
                _save_member(w, view.plans[u], view.states[u], depth + 1)
                w.close(at)
            continue
        if exported.block == MEMBER_BLOCK_HELD and (_held_family(plan.family) or plan.family == MEMBER_FAMILY_GBDT):
            # leftovers2: the C states this state holds (a conformal class's fitted estimator_ / estimators_; lane w1072:
            # the fitted estimator a boosting starts from), each a whole NAMED node (form 2)
            var held = exported.dst
            var m = (held.rows if held.rows > 0 else 0) * (held.cols if held.cols > 0 else 0)
            if m > 0 and held.dtype != MEMBER_I64:
                raise Error("RuntimeError: mojolearn core C API: the held states of a " + _shown(plan)
                    + " are not int64 handles")
            var handles = List[Int](capacity=m)
            for k in range(m):  # small-loop(the held states of one state, read before any is saved)
                handles.append(Int(MutPointer[Int64, MutUntrackedOrigin](unsafe_from_address=held.data)[unsafe_offset=k]))
            w.word(_FORM_NAMED)
            w.word(m)
            for k in range(m):  # small-loop(the held states of one state)
                if handles[k] <= 0:
                    w.word(_MARK_NONE)
                    continue
                w.word(_MARK_CHILD)
                var at = w.open()
                _save_held(w, handles[k], depth + 1)
                w.close(at)
            continue
        # audit r8-core: no second export by name here (lane r8-core added `_host_block`, deleted by its audit): the walk's
        # EXPORT carries no device flag, so every member answers HOST words (core/member_abi.mojo WHERE THE WORDS LIVE;
        # a GPU column's device-only block comes down once inside the member, decomposition/xdecomp_member.mojo
        # `_export_mani`; the one device answer in the tree needs XDECOMP_MANI_EXPORT_DEVICE, 2^48, which no save
        # passes). A GPU column's nested estimator is saved as its plain save is; a device view is a member defect
        # (`_save_view`), and a re-export by name, also without the flag, could only answer the same
        w.word(_FORM_RAW)
        _save_view(w, exported.dst, plan, exported.block)
    if parts:
        # what the member gathered for this save is dropped (THE SAVED PARTS), once per saved state
        var over = member_call_of(plan, state)
        over.block = first_block
        over.flags = MEMBER_SAVED_RELEASE
        _ = member_call(plan.member, MEMBER_OP_EXPORT, over)


def _iterimp_view(state: Int) raises -> MetaStateView:
    """(lane iterimp-save; module note THE ITERATIVEIMPUTER) A fitted IterativeImputer's step states as a META's nested
    view: each step's state and the plan transform calls it on (the supplied estimator's plan with the step's class
    count, x_prep/meta_iterimp_owner.mojo `_held_steps`); none for the built-in ridge (its walk has no nested block).
    The states stay the imputer's. Once per IterativeImputer node of a save."""
    var steps = seam_meta_iterimp_steps(state)
    var view = MetaStateView()
    view.kind = META_ITERIMP
    for u in range(len(steps.states)):  # small-loop(the imputation steps of one imputer, once per save)
        var p = steps.plan.copy()
        p.classes = len(steps.classes[u]) if u < len(steps.classes) else 0
        view.plans.append(p^)
        view.states.append(steps.states[u])
    return view^


def _iterimp_step_plan(held: MemberPlan, child: _Head) raises -> MemberPlan:
    """(lane iterimp-save) The plan step state `child` of a loaded IterativeImputer is made on: `held`, the supplied
    estimator's plan the imputer holds (`seam_meta_iterimp_nested_plan`, read once per imputer node by the caller:
    refused in words for the built-in ridge), of the family and kind the file names (else refused in words), with the
    saved NEW words and class count. Once per loaded step (a plan copy, no seam call)."""
    var p = held.copy()
    if child.family != p.family or child.kind != p.kind:
        raise Error("ValueError: mojolearn: the model bytes hold an imputation step of member family "
            + String(child.family) + " kind " + String(child.kind) + " where this IterativeImputer's estimator is "
            + "family " + String(p.family) + " kind " + String(p.kind))
    if p.family != MEMBER_FAMILY_ENSEMBLE:
        p.params = member_handle_words_loaded(p.family, child.words, p.params)
    elif len(child.words) < 1 or len(p.params) < 1 or child.words[0] != p.params[0]:
        # (wave33-core-causes C) a meta-estimator step keeps the HELD words: the saved ones name the saving process's
        # plan store copy (stale here), as the META branch of `_load_member` keeps its own; only the kind word is checked
        raise Error("ValueError: mojolearn: the model bytes hold an imputation step of another meta-estimator kind "
            + "than this IterativeImputer's estimator")
    p.classes = child.classes
    return p^


def _shown(plan: MemberPlan) raises -> String:
    var name = _class_of(plan.family, plan.kind)
    if name.byte_length() == 0:
        return "member family " + String(plan.family) + " kind " + String(plan.kind)
    return name^


def _save_view(mut w: _Writer, block: MemberMatrix, plan: MemberPlan, name: Int) raises:
    """A RAW block: rows, cols, dtype and its rows x cols elements row-major, copied once from the member's host view
    (a dense view in one copy; a strided one row by row). An export without a device flag answers host words (member
    ABI), so a device view here is a member's defect, refused as such."""
    var rows = block.rows if block.rows > 0 else 0
    var cols = block.cols if block.cols > 0 else 0
    var eb = member_dtype_bytes(block.dtype)
    var count = rows * cols
    if count > 0 and block.home != MEMBER_HOME_HOST:
        raise Error("RuntimeError: mojolearn core C API: block " + String(name) + " of a nested " + _shown(plan)
            + " is in device memory where host memory was asked for (an internal error; please "
            + "report it)")
    if count > 0 and (eb == 0 or block.data == 0):
        raise Error("RuntimeError: mojolearn core C API: block " + String(name) + " of a nested " + _shown(plan)
            + " has no element bytes (dtype " + String(block.dtype) + ")")
    w.word(rows)
    w.word(cols)
    w.word(block.dtype)
    var nbytes = count * eb
    if count == 0:
        w.word(0)
        return
    var first = block.data + block.offset * block.stride * eb
    if block.stride == cols or rows == 1:
        var at = len(w.bytes) + 8  # the block's bytes follow RAW's count word
        w.raw(first, nbytes)
        # the saved copy of a float block with the one NaN word of its format (core/nan_canon.mojo), so two machines'
        # saved states are equal; the member's own words are not touched. An integer block: one dtype compare
        _ = nan_canon_words(Int(w.bytes.unsafe_ptr()) + at, block.dtype, count)
        return
    w.word(nbytes)
    # the file grown ONCE by the block's bytes (lane care-members: was one resize per row), then one copy of each row
    var base = len(w.bytes)
    w.bytes.resize(base + nbytes, UInt8(0))
    var into = Int(w.bytes.unsafe_ptr()) + base
    for r in range(rows):  # driver-loop: over the rows of a strided block (one copy of each row)
        unsafe_memcpy(dest=_BytePtr(unsafe_from_address=into + r * cols * eb),
                      src=_BytePtr(unsafe_from_address=first + r * block.stride * eb), count=cols * eb)
    _ = nan_canon_words(into, block.dtype, count)  # the saved copy: the one NaN word (as above)
    w.pad()


# ------------------------------------------------------------------ THE LOAD


def meta_archive_load(bytes: Int, length: Int, device: Int, foreign: Int = 0) raises -> MemberNamed:
    """A fitted META state from "mojolearn-meta-1" bytes (borrowed for the call: every block is copied in by its
    member's IMPORT), made on `device` (MOJOLEARN_DEVICE_*, as mojolearn_model_load takes it: given to the top
    estimator as its `device` parameter). The caller mints its handle. Refused in words (module note); a refusal frees
    every state the load made. Once per load."""
    var places = List[Int]()
    return _archive_load(bytes, length, device, foreign, places)


def _other_version(found: Int, reads: Int) -> String:
    """The end of a refusal of a file or a state blob of another version than the one this library reads: that version, and
    what to do with the bytes."""
    var said = "; this library reads version " + String(reads)
    if found > reads:
        return said + " (saved by a newer Mojolearn: load it there)"
    return said + " (saved by an older Mojolearn: load it with the one that wrote it, or fit and save again with this one)"


def _file_reader(bytes: Int, length: Int) raises -> _Reader:
    """A "mojolearn-meta-1" file's first words checked, in order: its tag, its version (another one is refused by both
    numbers), its length and the classes it holds (one this library describes otherwise is refused by its name). The reader
    stands at the top NAMED and ends with it."""
    if bytes == 0 or length < 32:
        raise Error("ValueError: mojolearn: the model bytes are truncated: a mojolearn-meta-1 file is at least 32 bytes, "
            + "got " + String(length))
    if not _tagged(bytes, length):
        raise Error("ValueError: mojolearn: the model bytes do not start with \"mojolearn-meta-1\"")
    var r = _Reader(bytes, 16, length)
    var version = r.word("the version")
    if version != META_ARCHIVE_VERSION:
        raise Error("ValueError: mojolearn: the model bytes are mojolearn-meta-1 version " + String(version)
            + _other_version(version, META_ARCHIVE_VERSION))
    var total = r.word("the file length")
    if total != length:
        raise Error("ValueError: mojolearn: the model bytes hold " + String(length) + " bytes; the file says "
            + String(total) + " (a truncated or damaged file)")
    # version 7: the CLASSES section, before anything of the file is made; the reader handed back ends where it starts
    var last = _Reader(bytes, length - 8, length)
    var at = last.word("the classes' place")
    if at < 32 or at > length - 16 or at % 8 != 0:
        raise Error("ValueError: mojolearn: the model bytes are malformed: the file says its classes start at byte "
            + String(at) + " of " + String(length))
    var classes = _Reader(bytes, at, length - 8)
    var held = classes.count("the file's classes", 16)
    _classes_held(classes, held, String(""))
    classes.done("the file's classes")
    r.end = at
    return r^


def _archive_load(bytes: Int, length: Int, device: Int, foreign: Int, mut places: List[Int]) raises -> MemberNamed:
    """`meta_archive_load`; the states made for the file's nested estimators, in the order they ended, are moved into
    `places` (`_model_load`)."""
    var r = _file_reader(bytes, length)
    r.foreign = foreign
    var s = _read_settings(r, 0)
    if s.name == "ImportedTreeModel":
        for k in range(len(s.keys)):  # small-loop(its three named values)
            if s.keys[k] == "model_file" and s.values[k].kind == SCHEMA_VALUE_TEXT and len(s.values[k].keys) != 1:
                # (its save always writes the text beside the path: `_save_named`; without it the construction would
                # read whatever file the path names)
                raise Error("ValueError: mojolearn: the model bytes name the ImportedTreeModel's model_file and hold "
                    + String(len(s.values[k].keys)) + " texts of it, not one")
    if not s.settings and not s.fitted and (
            schema_estimator_ref(s.index)[].family == MEMBER_FAMILY_ENSEMBLE or _fits(s.index)):
        _free_handles(s.children)
        raise Error("ValueError: mojolearn: the model bytes hold no fitted state")
    if not s.fitted:
        _settings_end(r, s)  # (a fitted node ends after its walk: `_load_fit`)
    if s.settings or not s.fitted:
        # made by name on `device`, unfitted, nothing imported: (lane misc-b2) a SETTINGS HAND-OVER
        # (`meta_settings_save`, check(fit_both=True)), for any class; (lane lack-a2) the settings-only hand-over of a
        # class with no fit (`meta_archive_save`). ONE body (lane audit-lack: the two were word-for-word copies)
        if device != ARCHIVE_DEVICE_DEFAULT:
            if device != ARCHIVE_DEVICE_GPU and device != ARCHIVE_DEVICE_CPU:
                _free_handles(s.children)
                raise Error("ValueError: mojolearn core C API: device is MOJOLEARN_DEVICE_GPU, _CPU or _DEFAULT, got "
                    + String(device))
            _no_device_refused(s)
            _put_value(s, String("device"), archive_value_text(String("gpu") if device == ARCHIVE_DEVICE_GPU
                                                               else String("cpu")))
        swap(places, r.ended)
        return _construct(s)
    # (lane lack-a2) a non-META class is the check driver's state hand-over (`meta_handover_save_into`): made by name
    # from its settings and its walk imported, as a META's nested state is (`_load_member`). Lane w776: also a class with
    # a model file of its own, whose hand-over is this walk when that file refuses the fit's settings (DBSCAN fitted
    # without prediction data: `meta_handover_bytes`) or holds a state no fit made (a TransformerBlock, a Sequential):
    # it was refused here ("is saved in its own format"), so such a blob saved and never loaded
    if device != ARCHIVE_DEVICE_DEFAULT:
        if device != ARCHIVE_DEVICE_GPU and device != ARCHIVE_DEVICE_CPU:
            _free_handles(s.children)
            raise Error("ValueError: mojolearn core C API: device is MOJOLEARN_DEVICE_GPU, _CPU or _DEFAULT, got "
                + String(device))
        _no_device_refused(s)
        _put_value(s, String("device"), archive_value_text(String("gpu") if device == ARCHIVE_DEVICE_GPU
                                                           else String("cpu")))
    var unfit = s.unfit
    var made = _construct(s)
    _load_fit(r, made, 1, unfit)
    swap(places, r.ended)
    return made^


def _load_fit(mut r: _Reader, mut made: MemberNamed, depth: Int, unfit: Bool = False) raises:
    """A fitted NAMED's tail into the state made by name from its settings: the fitted shape, the labels and the MEMBER
    walk imported (`_load_member`); the record keeps the saved shape and labels. ONE body for the file's top and for
    a held state's NAMED (leftovers2: a conformal class's fitted copies). `unfit` (lane w776): the member's state was made
    by no fit, so the record stays unfitted. A refusal frees `made`."""
    try:
        var shape = r.ints("the fitted shape")
        var outputs = r.count("the label lists", 8)
        var labels = List[MemberLabels](capacity=outputs)
        var objects = False
        for _ in range(outputs):  # small-loop(the outputs' class labels)
            labels.append(_read_labels(r, made.record.name, objects))
        var labels_dtype = r.word("the label dtype")
        if labels_dtype >= 0 and not (
                len(labels) > 0 and not labels[0].is_text() and (
                    labels_dtype == MEMBER_I32 or labels_dtype == MEMBER_I64 or labels_dtype == MEMBER_F32
                    or labels_dtype == MEMBER_F64 or member_keeps_label_dtype(labels_dtype))):
            raise Error("ValueError: mojolearn: the model bytes are malformed: the " + made.record.name
                + "'s label dtype word " + String(labels_dtype) + " is no dtype of its numeric classes")
        var marks = r.fit_marks()
        var feature_names = r.texts("the feature names")
        var names_mode = r.names_mode()
        var copied = r.mark("the copied input mark")
        var head = _read_head(r, depth)
        if not head.present:
            raise Error("ValueError: mojolearn: the model bytes hold no fitted state for the " + made.record.name)
        _labels_whole(made.record.name, labels, head)
        archive_shape_whole(shape, r.end)
        _load_walk(r, head, made, depth)
        r.done("the " + made.record.name)
        _labels_of_state(made, labels)
        made.record.forget_fit()
        # (a text vectorizer's record is never marked: its member answers whether it is fitted, `_fit_in_member`)
        made.record.fitted = made.plan.family != MEMBER_FAMILY_TEXT_FEATURES and not unfit
        made.record.shape_imported = False
        if len(shape) == 3:
            made.record.fitted_shape = shape^
        made.record.labels = labels^
        made.record.copied = copied  # version 5 (after `forget_fit`, which clears it)
        if unfit and _saves_parts(made.plan.family):
            _say_unrestored(made)
        if objects:
            # lane w15-audit (item 2): the fit's y word as a fit on object labels keeps it (core/member_state_ops.mojo
            # `member_state_fit`: TEXT | MEMBER_TEXT_OBJECTS); a state blob's envelope sets the same word after this
            made.record.y_dtype = MEMBER_LABELS_TEXT | MEMBER_TEXT_OBJECTS
        elif labels_dtype >= 0:
            # version 3: the dtype of the fit's numeric labels, so classes_ and predict answer in it as the fitted
            # state did (int32 labels predict int32); set once per load, read by every predict as for a fitted state.
            # A state blob's envelope sets the same word after this
            made.record.y_dtype = labels_dtype
        # version 4: the fit's y rank and feature names (after `forget_fit`, which clears them; a state blob's envelope
        # sets the same words after this)
        made.record.y_matrix = (marks & 1) != 0
        made.record.coef_sparse = (marks & 2) != 0
        made.record.feature_names = feature_names^
        made.record.feature_names_mode = names_mode
    except error:
        _free_made(made)
        # (the arrays of a damaged file that no member takes are refused as the file's, never as the library's error)
        raise Error(state_load_refusal(made.record.name, String(error)))


def _say_unrestored(mut made: MemberNamed) raises:
    """What no file holds and the caller gives again (a joined optimizer's connection), in the member's words
    (core/saved_parts.mojo MEMBER_SAVED_ASK), as the warnings of the loaded state: mojolearn_member_capabilities flags them
    and mojolearn_estimator_notice answers them, as a construction's. Two member calls per loaded state of these
    families."""
    var ask = member_call_of(made.plan, made.state)
    ask.block = MEMBER_BLOCK_SAVED
    ask.flags = MEMBER_SAVED_ASK
    _ = member_call(made.plan.member, MEMBER_OP_EXPORT, ask)
    if ask.dst.rows * ask.dst.cols > 0:
        var texts = saved_take_texts(ask.dst, made.record.name, "warnings")
        for i in range(len(texts)):  # small-loop(at most one)
            made.record.add_call_notice(MEMBER_NOTICE_CATEGORY_USER, texts[i].copy())
    ask.flags = MEMBER_SAVED_RELEASE
    _ = member_call(made.plan.member, MEMBER_OP_EXPORT, ask)


def _labels_of_state(made: MemberNamed, labels: List[MemberLabels]) raises:
    """The class counts the loaded state itself holds, against the file's label tables (lane w696c): a label transformer
    (LabelBinarizer, MultiLabelBinarizer) keeps its class count K in its own SCALARS and a MultiOutputClassifier each
    output's in its walk, not in the head `_labels_whole` reads, and both answer codes below those counts, which are
    decoded with no test a row: a file whose tables are shorter was read past their end. Once per fitted node of a load:
    one bit test and one compare for every other state; one export of a few words, or one read of the nested plans."""
    if len(labels) == 0:
        return
    var whole = True
    if (made.record.mask & MEMBER_LABEL_TRANSFORMER) != 0:
        var scalars = MemberCall(made.plan.route, made.state)
        scalars.block = MEMBER_BLOCK_SCALARS
        _ = member_call(made.plan.member, MEMBER_OP_EXPORT, scalars)
        whole = (scalars.dst.dense_host(MEMBER_F64) and scalars.dst.cols >= 1
                 and Float64(labels[0].count()) >= MutPointer[Float64, MutUntrackedOrigin](
                     unsafe_from_address=scalars.dst.data)[unsafe_offset=0])
    elif made.plan.family == MEMBER_FAMILY_ENSEMBLE and made.plan.kind == META_MULTI_CLASSIFIER:
        var view = seam_meta_state_view(made.state)
        whole = len(labels) == len(view.plans)
        for j in range(len(labels) if whole else 0):  # small-loop(the outputs, once per load)
            whole = whole and labels[j].count() >= view.plans[j].classes
    elif made.plan.family == MEMBER_FAMILY_NEIGHBORS:
        # a radius classifier decodes each output's codes with that output's table: one table an output of the state
        # (its count block, empty for one output), whose counts are the head's (`_labels_whole`)
        var per_output = MemberCall(made.plan.route, made.state)
        per_output.block = _NEIGHBORS_CLASSES_PER_OUTPUT
        _ = member_call(made.plan.member, MEMBER_OP_EXPORT, per_output)
        whole = len(labels) == max(per_output.dst.rows * per_output.dst.cols, 1)
    if not whole:
        raise Error("ValueError: mojolearn: the model bytes are malformed: the " + made.record.name + " holds fewer class "
            + "labels than classes")


def _labels_whole(name: String, labels: List[MemberLabels], head: _Head) raises:
    """The saved class labels name every class the saved state has: predict reads label `code` for a class code below
    the state's class count, with no test a row. One output: `head.classes`; several with their own counts
    (`head.counts`): one table each. (A META of several outputs keeps its counts in its own walk, not in the head.)
    A few compares, once per fitted node of a load."""
    var whole = True
    if len(labels) == 1:
        whole = labels[0].count() >= head.classes
    elif len(labels) > 1 and len(head.counts) > 0:
        whole = len(labels) == len(head.counts)
        if whole:
            for j in range(len(labels)):  # small-loop(the outputs)
                whole = whole and labels[j].count() >= head.counts[j]
    elif len(labels) > 1 and head.family == MEMBER_FAMILY_NEIGHBORS:
        whole = False  # (a labelled radius classifier's save always writes its counts)
    if not whole:
        raise Error("ValueError: mojolearn: the model bytes are malformed: the " + name + " holds fewer class labels than "
            + "classes")


def _fit_in_member(family: Int) -> Bool:
    """A family whose fit lives in its member, not in the record's `fitted` word: it is always saved with its walk, an
    unfitted one its empty words. A held family, and the text vectorizers, whose fit is a query and no FIT (lane w723:
    their state blob held the settings alone, so a pickled CountVectorizer lost its vocabulary). Three compares."""
    return _held_family(family) or family == MEMBER_FAMILY_TEXT_FEATURES


# (lane w1098a: `_saves_parts` and `_saves_whole` are core/saved_parts.mojo's `member_saves_parts` / `member_saves_whole`:
# a session's nodes ask them too, and compile none of this file)


def _sequential_declared(plan: MemberPlan, state: Int) raises -> Bool:
    """Whether a Sequential has layers or a configuration and no parameters yet (core/sequential_blocks.mojo). Once per
    saved Sequential."""
    var ask = member_call_of(plan, state)
    ask.block = SEQ_BLOCK_DECLARED
    ask.flags = MEMBER_SAVED_ASK
    _ = member_call(plan.member, MEMBER_OP_EXPORT, ask)
    return ask.out_cols > 0


def _member_holds(plan: MemberPlan, state: Int) raises -> Bool:
    """Whether a state of a `_saves_whole` family holds more than its settings; False for every other family, one compare
    chain. A member's refusal is raised (a state that cannot be saved whole says why), never read as "holds nothing". Once
    per saved state."""
    if state == 0 or not _saves_whole(plan.family):
        return False
    var ask = member_call_of(plan, state)
    if plan.family == MEMBER_FAMILY_NN_SEQUENTIAL:
        # its parameters exist after a fit, a step, a load or a call that made them
        ask.block = MEMBER_BLOCK_SCALARS
        try:
            _ = member_call(plan.member, MEMBER_OP_EXPORT, ask)
        except error:
            if String(error).startswith("NotFittedError:"):
                # (lane w800: its layers and what configure was given, which its settings do not say)
                return _sequential_declared(plan, state)
            raise error^
        return True
    ask.block = MEMBER_BLOCK_SAVED
    ask.flags = MEMBER_SAVED_ASK
    _ = member_call(plan.member, MEMBER_OP_EXPORT, ask)
    return ask.out_cols > 0


def _walks(plan: MemberPlan, state: Int) -> Bool:
    """Whether a held state answers an EXPORT-by-index walk (it holds a fit to save): its block count, asked once; a
    refusal (scikit-learn's NotFittedError words of an unfitted state) is False."""
    if state == 0:
        return False
    try:
        var first = member_call_of(plan, state)
        first.block = 0
        first.flags = MEMBER_BLOCK_BY_INDEX
        _ = member_call(plan.member, MEMBER_OP_EXPORT, first)
        return first.out_cols > 0
    except:
        return False


def _save_held(mut w: _Writer, handle: Int, depth: Int) raises:
    """A held C state as a NAMED node: its record's class and settings, and (when it walks) its fit. Lane
    w60a-live-state: read held too (a state its C caller freed while a holder keeps it is whole; `_save_template` now
    hands such a handle here); a live one pays nothing more."""
    var entry = member_state_find_held(handle)
    if not entry[].record.named():
        raise Error("ValueError: mojolearn core C API: a held estimator (state " + String(handle) + ") was made by "
            + "mojolearn_member_new; the model file saves states made by name")
    var fitted = _member_holds(entry[].plan, entry[].state)
    if not fitted and not _saves_whole(entry[].plan.family):
        fitted = entry[].record.fitted or _walks(entry[].plan, entry[].state)
    _save_named(w, entry[].record, entry[].plan, entry[].state, fitted, depth)


def _save_waiting(mut w: _Writer, handle: Int, pending: Int, depth: Int) raises:
    """_MARK_WAITING: held state `handle` with its fit, then the values of the replacement `pending` that waits on it (its
    class and settings, in the form a state blob's own waiting values have: `meta_state_bytes`), so the loaded estimator
    predicts with the fit and get_params answers, and its next fit takes, the newest values. Lane w784: they were left
    out. Once per such nested estimator of a save; any other pays one compare."""
    w.word(_MARK_WAITING)
    var at = w.open()
    _save_held(w, handle, depth)
    w.close(at)
    var waiting = member_state_find(pending)
    at = w.open()
    _save_named(w, waiting[].record, waiting[].plan, waiting[].state, False, depth, not _held_family(waiting[].plan.family))
    w.close(at)
    w.end_of(handle, True)


def _load_waiting(mut r: _Reader, depth: Int) raises -> Int:
    """`_save_waiting`'s two nodes made back into one minted state: the held one with its fit, then the waiting values given to
    its set_params, which wait again (`_saved_values_apply`). A refusal frees what was made."""
    var sub = r.child("a nested estimator", depth)
    var made = _load_held_made(sub, depth)
    r.rejoin(sub)
    try:
        var node = r.child("a nested estimator's waiting settings", depth)
        var saved = _read_settings(node, depth)
        if saved.fitted or saved.index != made.record.index:
            _free_handles(saved.children)
            raise Error("ValueError: mojolearn: the model bytes are malformed: the waiting settings of a "
                + made.record.name + " are a " + saved.name + "'s, or carry a fit")
        _settings_end(node, saved)
        r.rejoin(node)
        _saved_values_apply(made, saved, True, List[String]())
    except error:
        _free_made(made)
        raise error^
    return _mint_kept(made^)


def _load_held(mut r: _Reader, depth: Int) raises -> Int:
    """`_load_held_made`, minted; its handle (the caller hands it to its holder, or frees it on a refusal)."""
    return _mint_kept(_load_held_made(r, depth))  # lane w60a-live-state: the nested states a load kept held by it


def _load_held_made(mut r: _Reader, depth: Int) raises -> MemberNamed:
    """A held C state's NAMED made back: by name from its settings, its fit imported when it holds one; not minted."""
    var s = _read_settings(r, depth)
    if s.settings:
        _free_handles(s.children)
        raise Error("ValueError: mojolearn: the model bytes are malformed: a held estimator carries a settings mark")
    var fitted = s.fitted
    var unfit = s.unfit
    if not fitted:
        _settings_end(r, s)
    var made = _construct(s)
    if fitted:
        _load_fit(r, made, depth + 1, unfit)
    return made^


struct _Settings(Movable):
    """A NAMED node's settings as read: its schema index and class, its named values (estimator values holding the
    handles of the states made for them, which `children` lists until they are freed), its grid and folds."""
    var index: Int
    var name: String
    var fitted: Bool
    var settings: Bool  # lane misc-b2: the top of a settings hand-over (META_MARK_SETTINGS)
    var unfit: Bool  # lane w776: its member's state follows and no fit made it (META_MARK_HELD; `fitted` is set too)
    var keys: List[String]
    var values: List[SchemaValue]
    var children: List[Int]
    var grid_dicts: List[Int]
    var grid_keys: List[String]
    var grid_counts: List[Int]
    var grid_values: List[SchemaValue]
    var grid_listed: Bool  # lane wire6 (audit-move-a W3)
    var fold_train: List[Int64]
    var fold_train_ends: List[Int]
    var fold_test: List[Int64]
    var fold_test_ends: List[Int]

    def __init__(out self, index: Int, var name: String, fitted: Bool):
        self.index = index
        self.name = name^
        self.fitted = fitted
        self.settings = False
        self.unfit = False
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.children = List[Int]()
        self.grid_dicts = List[Int]()
        self.grid_keys = List[String]()
        self.grid_counts = List[Int]()
        self.grid_values = List[SchemaValue]()
        self.grid_listed = False
        self.fold_train = List[Int64]()
        self.fold_train_ends = List[Int]()
        self.fold_test = List[Int64]()
        self.fold_test_ends = List[Int]()


def _read_settings(mut r: _Reader, depth: Int) raises -> _Settings:
    """A NAMED's settings: its class checked FIRST (an estimator this library describes and serves), then its values
    (each nested estimator's settings made into a state by `_load_template`, recursively), grid and folds. A refusal
    frees the states made so far."""
    _depth(depth)
    var name = r.text("a class name")
    var index = schema_find(name)
    if index < 0:
        raise Error("ValueError: mojolearn: the model bytes name the estimator class '" + name + "', which this "
            + "library does not describe (a damaged file, or one saved by a newer library)")
    ref e = schema_estimator_ref(index)[]
    var refusal = member_host_named_refusal(e)
    if refusal.byte_length() > 0:
        raise Error("ValueError: mojolearn: the model bytes name the estimator class '" + name + "', which this "
            + "library does not serve: " + refusal)
    var mark = r.word("the fitted mark")
    if mark != 0 and mark != 1 and mark != META_MARK_SETTINGS and not (
            mark == META_MARK_HELD and _saves_whole(e.family)):
        raise Error("ValueError: mojolearn: the model bytes are malformed: the fitted mark of a " + name + " is "
            + String(mark))
    # leftovers2: a held family's estimator values may be fitted NAMEDs; lane w776: any holder's but a meta-estimator's,
    # whose value is a state no fit made (`_save_template`)
    var held = e.family != MEMBER_FAMILY_ENSEMBLE
    var s = _Settings(index, name^, mark != 0 and mark != META_MARK_SETTINGS)
    s.unfit = mark == META_MARK_HELD
    s.settings = mark == META_MARK_SETTINGS  # lane misc-b2: a settings hand-over's top (one compare per NAMED)
    try:
        var n = r.count("the named values", 8)
        for _ in range(n):  # small-loop(the named values of one estimator)
            var key = r.text("a parameter name")
            var value = _read_value(r, depth, s.children, held)
            s.keys.append(key^)
            s.values.append(value^)
        var g = r.count("the grid entries", 8)
        for _ in range(g):  # small-loop(the grid entries of one search)
            var d = r.word("a grid dict index")
            if d < 0 or d > r.end:
                # a grid is laid out dict by dict up to its greatest index (model_selection/split_grid.mojo; an index
                # no entry names is an empty dict): never more of them than the file has bytes
                raise Error("ValueError: mojolearn: the model bytes are malformed: grid dict index " + String(d))
            s.grid_dicts.append(d)
            s.grid_keys.append(r.text("a grid key"))
            var c = r.count("a grid entry's values", 8)
            s.grid_counts.append(c)
            for _ in range(c):  # small-loop(the candidate values of one grid entry)
                s.grid_values.append(_read_value(r, depth, s.children))
        s.grid_listed = r.mark("the grid's list mark")  # lane wire6 (audit-move-a W3)
        s.fold_train = r.int64s("the fold train rows")
        s.fold_train_ends = r.ints("the fold train ends")
        s.fold_test = r.int64s("the fold test rows")
        s.fold_test_ends = r.ints("the fold test ends")
        if len(s.fold_train_ends) != len(s.fold_test_ends):
            raise Error("ValueError: mojolearn: the model bytes are malformed: the folds need a train and a test side "
                + "each")
        _folds_whole(s.fold_train, s.fold_train_ends)
        _folds_whole(s.fold_test, s.fold_test_ends)
    except error:
        _free_handles(s.children)
        raise error^
    return s^


def _settings_end(r: _Reader, s: _Settings) raises:
    """A NAMED node with no fit ends after its settings (`_Reader.done`); a refusal frees the nested estimators' states."""
    try:
        r.done("the settings of the " + s.name)
    except error:
        _free_handles(s.children)
        raise error^


def _folds_whole(rows: List[Int64], ends: List[Int]) raises:
    """One side of the saved folds: each fold ends at or after the one before, the last at the last row, so a fit slices
    the rows by these ends freely. A row number is judged by the fit, which knows the rows (`meta_admit_folds`: one below
    0 counts from the end), as a caller's own folds are. Once per load: one pass over the ends."""
    var at = 0
    for k in range(len(ends)):  # small-loop(the saved folds)
        if ends[k] < at or ends[k] > len(rows):
            raise Error("ValueError: mojolearn: the model bytes are malformed: fold " + String(k) + " ends at row "
                + String(ends[k]) + " of " + String(len(rows)) + ", after " + String(at))
        at = ends[k]
    if at != len(rows):
        raise Error("ValueError: mojolearn: the model bytes are malformed: the folds hold " + String(at) + " of "
            + String(len(rows)) + " saved rows")


def _read_value(mut r: _Reader, depth: Int, mut children: List[Int],
                fitted_ok: Bool = False) raises -> SchemaValue:
    """A VALUE; each CHILD NAMED made into a state (its handle kept in `children` until the parent is made)."""
    var kind = r.word("a value kind")
    var v = SchemaValue(kind, 0.0, String(""))
    v.number = r.number("a value's number")
    v.integer = Int64(r.word("a value's integer"))
    v.cols = r.word("a value's columns")
    v.text = r.text("a value's text")
    v.numbers = r.numbers("a value's numbers")
    v.keys = r.texts("a value's keys")
    v.exact = r.int64s("a value's integers")
    v.texts = r.texts("a value's texts")
    v.shape = r.ints("a value's extents")
    v.elem_dtype = r.word("a value's element type")
    _extents_whole(v)
    var h = r.count("a value's estimators", 8)
    var seeded = kind == SCHEMA_VALUE_INT and h == 1  # lane w776: a RandomStream given as a seed (checked below)
    if h > 0 and not seeded and (
            kind != SCHEMA_VALUE_ESTIMATOR and kind != SCHEMA_VALUE_ESTIMATOR_LIST):
        raise Error("ValueError: mojolearn: the model bytes are malformed: a value of kind " + String(kind)
            + " holds nested estimators")
    for _ in range(h):  # small-loop(the handles of one estimator value)
        var mark = r.word("a nested estimator mark")
        if mark == _MARK_DROP:
            v.handles.append(Int64(SCHEMA_HANDLE_DROP))
            v.nested.append(SchemaNested())
        elif mark == _MARK_PASSTHROUGH:
            v.handles.append(Int64(SCHEMA_HANDLE_PASSTHROUGH))
            v.nested.append(SchemaNested())
        elif mark == _MARK_NONE:
            v.handles.append(Int64(0))
            v.nested.append(SchemaNested())
        elif mark == _MARK_CHILD:
            var sub = r.child("a nested estimator", depth + 1)
            var handle = _load_template(sub, depth + 1, fitted_ok or seeded)
            r.rejoin(sub)
            r.ended.append(handle)
            children.append(handle)
            v.handles.append(Int64(handle))
            v.nested.append(_nested_of(handle))
        elif mark == _MARK_WAITING and fitted_ok:
            # lane w784: a nested estimator held with its fit, and the values that wait for its next one
            var handle = _load_waiting(r, depth + 1)
            r.ended.append(handle)
            children.append(handle)
            v.handles.append(Int64(handle))
            v.nested.append(_nested_of(handle))
        elif mark == _MARK_SHARED:
            # lane w776 (ONE OBJECT NAMED TWICE): the state made at that place; one its holder did not keep is no longer
            # live and is refused in the state table's words
            var place = r.word("a shared estimator's place")
            if place < 0 or place >= len(r.ended):
                raise Error("ValueError: mojolearn: the model bytes are malformed: a shared estimator at place "
                    + String(place) + " of " + String(len(r.ended)))
            var handle = r.ended[place]
            member_state_mark_shared(handle)
            if not _has_handle(children, handle):
                children.append(handle)
            v.handles.append(Int64(handle))
            v.nested.append(_nested_of(handle))
        elif mark == _MARK_FOREIGN:
            # lane meta-rest (THE FOREIGN CHILD): made back by the library that wrote it; freed there after the
            # parent's construction cloned it (`_free_handles`)
            var sub = r.child("a nested estimator of another library", depth + 1)
            var handle = _load_foreign_value(sub)
            r.rejoin(sub)
            children.append(handle)
            v.handles.append(Int64(handle))
            v.nested.append(_nested_of(handle))
        else:
            raise Error("ValueError: mojolearn: the model bytes are malformed: nested estimator mark " + String(mark))
    if seeded:
        if v.handles[0] <= 0 or not seed_is_stream(Int(v.handles[0])):
            raise Error("ValueError: mojolearn: the model bytes are malformed: a seed holds a state that is no RandomStream")
        v.nested = List[SchemaNested]()  # (the marked value's form: core/seed_stream.mojo `seed_value_of`)
        member_state_streams_note()
    elif kind == SCHEMA_VALUE_ESTIMATOR:
        # the state made here, never a handle number of the file
        v.integer = v.handles[0] if len(v.handles) > 0 else Int64(0)
    elif kind == SCHEMA_VALUE_ESTIMATOR_LIST:
        v.integer = Int64(len(v.handles))
    elif kind == SCHEMA_VALUE_TREE:
        tree_check(v)
    archive_value_whole(v)
    return v^


def _extents_whole(v: SchemaValue) raises:
    """A saved array value's own extents (version 4) hold its elements exactly: at most 8 of them, each no longer than
    the elements (or 0), their product the count, checked as it is taken so that none wraps. One length test for a
    value with none (every vector and matrix), once per saved value of a load."""
    var whole = len(v.shape) <= 8 and v.elem_dtype >= -1 and v.elem_dtype <= 255
    if whole and len(v.shape) > 0:
        var held = len(v.numbers)
        var product = 1
        for k in range(len(v.shape)):  # small-loop(the extents of one array: at most 8)
            var e = v.shape[k]
            if e < 0 or (held > 0 and e > held):
                whole = False
                break
            product = 0 if (e == 0 or product == 0) else (product * e if product <= held // e else held + 1)
        whole = whole and product == held
    if not whole:
        raise Error("ValueError: mojolearn: the model bytes are malformed: a saved array's extents do not hold its "
            + "elements")


def _nested_of(handle: Int) raises -> SchemaNested:
    """What the state made for a nested estimator is (the C library's resolution of a caller's handle)."""
    var entry = member_state_find(handle)
    return member_host_nested(entry[].plan, entry[].state, entry[].record, handle)


struct _Foreign(Movable):
    """A FOREIGN node as read (module note THE FOREIGN CHILD): the library word that wrote it, the family and kind of
    the state it holds, and its bytes in place (`address`, `length`: borrowed from the caller's buffer)."""
    var library: Int
    var family: Int
    var kind: Int
    var address: Int
    var length: Int

    def __init__(out self, mut r: _Reader) raises:
        var library = r.word("a foreign node's library word")
        var family = r.word("a foreign node's family")
        var kind = r.word("a foreign node's kind")
        var length = r.count("a foreign node's bytes", 1)
        var address = r.take(length, "a foreign node's bytes")
        r.done("a foreign node")
        self.library = library
        self.family = family
        self.kind = kind
        self.length = length
        self.address = address

    def own(self) -> Bool:
        """The node was written by THIS library (a file a GPU library saved, loaded in the library it named)."""
        return self.library == MEMBER_STATE_LIBRARY

    def reachable(self) raises:
        """Refused in words naming the library when this library neither is nor forwards to it."""
        if not self.own() and not column_forward_owned(self.library):
            raise Error("ValueError: mojolearn: the model bytes hold a nested estimator made by "
                + column_forward_library_words(self.library) + ", which this " + member_route_column_name()
                + " library cannot load: install that library of the same Mojolearn version beside "
                + "this one, or load the file where it is installed")


def _load_foreign_value(mut r: _Reader) raises -> Int:
    """A FOREIGN node of a VALUE (a nested estimator's state blob, lane meta-rest) made back into a minted C state by
    the library that wrote it (forwarded mojolearn_state_load; this library's own `meta_state_load` when the word is its
    own); its handle (freed with the parent's other children, `_free_handles`). Once per such nested estimator."""
    var node = _Foreign(r)
    var inside = _foreign_inside(r)
    node.reachable()
    if not node.own():
        return column_forward_load(node.library, COLUMN_FORWARD_STATE_LOAD_ENTRY, node.address, node.length)
    return _own_blob_state(node.address, node.length, inside)


def _own_blob_state(address: Int, length: Int, foreign: Int = 0) raises -> Int:
    """A state blob of THIS library made back into a minted C state (`meta_state_load`, then the mint); its handle.
    Once per such nested estimator."""
    var made = meta_state_load(address, length, ARCHIVE_DEVICE_DEFAULT, String(""), COLUMN_FORWARD_ABI_VERSION, foreign)
    return _mint_kept(made^)  # lane w60a-live-state: the nested states a load kept held by the minted state


def meta_foreign_named(library: Int, record: MemberSchemaRecord) raises -> Int:
    """A C state made BY LIBRARY `library` from the settings of `record` (its class, named values, grid and folds; its
    nested estimators' live handles, or the construction copies its `nested_*` keep: the settings hand-over's one
    body), unfitted: the record's settings written as a state blob here (the format is the same core code in every
    library) and made back by that library (forwarded mojolearn_state_load; this library's own load for its own word).
    Lane meta-rest: a search's candidate over a base the other library made, a nested `a__b` key on a nested estimator
    that library made (ensemble / model_selection). Answers the handle: free it in that library
    (core/column_forward.mojo `column_forward_free`; `_free_handles` frees either kind). Once per such candidate."""
    var blob = meta_state_bytes(MemberPlan(), record, 0, COLUMN_FORWARD_ABI_VERSION)
    var made = 0
    if library == MEMBER_STATE_LIBRARY:
        made = _own_blob_state(Int(blob.unsafe_ptr()), len(blob))
    else:
        made = column_forward_load(library, COLUMN_FORWARD_STATE_LOAD_ENTRY, Int(blob.unsafe_ptr()), len(blob))
    _ = len(blob)  # read through its address above
    return made


def meta_foreign_fitted_handle(held: Int, src: MemberPlan, src_state: Int, keys: List[String],
                               values: List[SchemaValue], labels: List[MemberLabels],
                               fitted_shape: List[Int], y_dtype: Int) raises -> Int:
    """A FITTED nested meta-estimator of the other library handed out as a NEW C state of THAT library (lane
    meta-rest; the foreign form of `meta_fitted_meta_clone`: a search's best_estimator_ over a base that library made,
    an outer META's nested attribute): the fitted member state `src_state` on `src` written by that library as its model
    file (`_foreign_model_bytes`, under the settings `keys` / `values` with H's (`held`) construction copies of its own
    nested estimators, `labels` and `fitted_shape`) and loaded back by it (forwarded mojolearn_model_load). The caller
    OWNS the handle (mojolearn_member_free forwards its free to that library). Once per read."""
    var source = member_state_find(held)
    var library = source[].library
    var record = source[].record.copy()
    record.keys = keys.copy()
    record.values = values.copy()
    if len(labels) > 1:
        record.keep_labels_outputs(labels.copy())  # owed-core audit: every output's classes (the file holds them all)
    elif len(labels) > 0:
        record.keep_labels(labels[0].copy())
    record.y_dtype = y_dtype  # lane w15-audit (item 2): the labels' form, written by that library's LABELS
    record.fitted_shape = fitted_shape.copy()
    var bytes = _foreign_model_bytes(library, src, src_state, record^)
    var made = column_forward_load(library, COLUMN_FORWARD_MODEL_LOAD_ENTRY, Int(bytes.unsafe_ptr()), len(bytes))
    _ = len(bytes)  # read through its address above
    return made


def _load_foreign_nested(mut r: _Reader, state: Int, u: Int, mut plan: MemberPlan, held: MemberPlan,
                         iterimp: Bool) raises -> Int:
    """A FOREIGN node of a META's nested states (a fitted nested meta-estimator's model file, lane meta-rest): `plan`
    set to the one nested state `u` of the META `state` is made on (`seam_meta_state_nested_plan`: the kind the file
    names must be the one the META holds there; lane w35-core: for an IterativeImputer, `iterimp`, its step plan `held`,
    the other library's member, route and words its owner holds, of the kind the file names, as `_iterimp_step_plan`
    checks a CHILD's), then the file loaded BY ITS LIBRARY (forwarded mojolearn_model_load;
    this library's `meta_archive_load` for its own word), its fitted member state taken out of the state that load made
    (a fresh unfitted state of the same plan put in its place, so that state's free frees only what it still holds)
    and that state freed in its library. Answers the fitted member state: the META's IMPORT takes it. A refusal frees
    what it made. Once per such nested state of a load."""
    var node = _Foreign(r)
    var inside = _foreign_inside(r)
    node.reachable()
    if node.family != MEMBER_FAMILY_ENSEMBLE:
        raise Error("ValueError: mojolearn: the model bytes are malformed: a nested state of another library is member "
            + "family " + String(node.family) + ", not a meta-estimator")
    if iterimp:
        if held.family != node.family or held.kind != node.kind:
            raise Error("ValueError: mojolearn: the model bytes hold an imputation step of member family "
                + String(node.family) + " kind " + String(node.kind) + " where this IterativeImputer's estimator is "
                + "family " + String(held.family) + " kind " + String(held.kind))
        plan = held.copy()
    else:
        plan = seam_meta_state_nested_plan(state, u, node.family, node.kind)
    var kept = 0
    if node.own():
        var made = meta_archive_load(node.address, node.length, ARCHIVE_DEVICE_DEFAULT, inside)
        try:
            _same_member(made.plan, plan)
            var spare = member_call_of(made.plan)
            _ = member_call(made.plan.member, MEMBER_OP_NEW, spare)
            kept = made.state
            made.state = spare.state  # the loaded state's free now frees the spare: the fitted one is the outer's
        except error:
            _free_made(made)
            raise error^
        _free_made(made)
        return kept
    var handle = column_forward_load(node.library, COLUMN_FORWARD_MODEL_LOAD_ENTRY, node.address, node.length)
    try:
        var entry = member_state_find(handle)
        _same_member(entry[].plan, plan)
        var loaded = entry[].plan.copy()
        var spare = member_call_of(loaded)
        _ = member_call(loaded.member, MEMBER_OP_NEW, spare)  # that library's member code (its entry)
        _ = len(loaded.params)  # read by NEW through the address above
        kept = entry[].state
        entry[].state = spare.state  # its free (in its library) now frees the spare: the fitted one is the outer's
    except error:
        column_forward_free(node.library, MEMBER_FAMILY_ENSEMBLE, handle)  # with the fitted state: nothing kept
        raise error^
    column_forward_free(node.library, MEMBER_FAMILY_ENSEMBLE, handle)
    return kept


def _same_member(loaded: MemberPlan, held: MemberPlan) raises:
    """The state a FOREIGN node loaded is of the META kind the outer holds there: else refused in words before the
    outer takes it. (The member addresses are not compared: a split library's units each hold a copy of the META
    member, ensemble/meta_admit.mojo's note.)"""
    if loaded.family != held.family or loaded.kind != held.kind:
        raise Error("ValueError: mojolearn: the model bytes hold a nested meta-estimator of another kind or library "
            + "than this estimator holds there (family " + String(loaded.family) + " kind " + String(loaded.kind)
            + "; held: family " + String(held.family) + " kind " + String(held.kind) + ")")


def _load_template(mut r: _Reader, depth: Int, fitted_ok: Bool) raises -> Int:
    """A nested estimator's settings made into a minted state (its own nested estimators first); its handle. With
    `fitted_ok` (the value of a held family's class: leftovers2) a fitted NAMED is made with its fit (`_load_held`),
    so the holder's construction copies it fitted, as at its first construction."""
    if fitted_ok:
        return _load_held(r, depth)
    var s = _read_settings(r, depth)
    if s.fitted or s.settings:
        _free_handles(s.children)
        raise Error("ValueError: mojolearn: the model bytes are malformed: a nested estimator's settings carry a fit")
    _settings_end(r, s)
    var made = _construct(s)
    return _mint_kept(made^)  # lane w60a-live-state: the nested states a load kept held by the minted state


def _construct(mut s: _Settings) raises -> MemberNamed:
    """THE construction by name every C state takes (`member_host_named_state`; a specification value's fit-stage
    checks as the C library keeps them), the grid and folds put back into the record; the nested estimators' states
    are freed on a refusal. On success each one the made record names is the made state's own, at every depth (lane w773;
    lane w60a-live-state's rule for a meta-estimator that renews its search, now every class's): kept and marked owned
    (`_own_named`), held by the state's mint (`meta_children_adopt`: freed with the state, one owner) or freed with the
    made state on a refusal (`_free_made`). So the handle get_params answers is live, as the caller's own is after a
    construction by the caller. Was: freed here, the handle dead. CARE: one length test for a state with no nested
    estimator; a scan of a few handles for the others, once per load."""
    if len(s.children) > 0:
        # lane w1072: RANSACRegressor's NEW, a boosting's fit and a DRLearner's call entries another unit publishes; one
        # schema read, for a state that names an estimator
        try:
            var holder = schema_estimator_ref(s.index)[].family
            if holder == MEMBER_FAMILY_GBDT or holder == MEMBER_FAMILY_LINEAR_EXT or holder == MEMBER_FAMILY_CAUSAL:
                seam_meta_holders_open()
        except error:
            _free_handles(s.children)
            raise error^
    var made = _named_or_free(s)
    try:
        if made.plan.family != MEMBER_FAMILY_ENSEMBLE:
            member_host_spec_nested_fit(made.record, s.values)
    except error:
        _free_handles(s.children)
        _free_made(made)
        raise error^
    # lane w64-r-setparams (R adapter, box job cpc1-0006, iterimp_save.conformal_set_params_keeps_its_held_estimator
    # call 5: set_params(confidence_level=...) of a restored SplitConformalRegressor refused "state <h> is not a live
    # member state"): a conformal class or a cloning explainer HOLDS the caller's estimator its record names
    # (core/member_state_ops.mojo `member_state_hold_callers`: its set_params, clone and get_params read that state), and
    # keeps no construction copy of it; a load's caller is this load, so its estimator states are kept and held the same
    # way (`meta_children_orphaned` / `meta_children_adopt`); was freed here, so the restored state named a freed
    # estimator and its set_params (R copies a model by save / load before each set_params) could not make it again
    if made.plan.family == MEMBER_FAMILY_ENSEMBLE and made.record.kind == META_FROZEN and len(s.children) > 0:
        # lane w696c: a FrozenEstimator takes its estimator's role (scikit-learn's frozen/_frozen.py __sklearn_tags__;
        # core/member_host_params.mojo `member_host_adopt_fitted`, which a construction by the caller runs and a load
        # does not: its fit comes from the walk): a loaded one was no classifier to a meta-estimator given it
        try:
            made.record.role = member_state_find(s.children[0])[].record.role
        except:
            pass  # (a child another library made and no longer names: the class's own role stays)
    swap(made.record.grid_dicts, s.grid_dicts)
    swap(made.record.grid_keys, s.grid_keys)
    swap(made.record.grid_counts, s.grid_counts)
    swap(made.record.grid_values, s.grid_values)
    if len(s.children) > 0:
        _own_named(s.children, _named_handles(made.record), List[Int]())  # (a grid's candidate may name a stream)
        # as the construction by the caller marks them: a specification its holder copied refuses its own set_params
        member_host_lend_specs(s.values, s.name)
    s.children = List[Int]()
    made.record.grid_listed = s.grid_listed
    swap(made.record.fold_train, s.fold_train)
    swap(made.record.fold_train_ends, s.fold_train_ends)
    swap(made.record.fold_test, s.fold_test)
    swap(made.record.fold_test_ends, s.fold_test_ends)
    return made^


def _named_or_free(s: _Settings) raises -> MemberNamed:
    """`member_host_named_state` of the settings (or, for a state whose saved parts follow and whose settings cannot make
    its class, `_blank`); its refusal frees the nested estimators' states first."""
    try:
        if s.fitted:
            ref e = schema_estimator_ref(s.index)[]
            if _saves_parts(e.family) and (e.name.find(".") >= 0 or _lacks_required(e, s) or (
                    e.family == MEMBER_FAMILY_NN_SESSION and e.kind >= _SESSION_KINDS_ANSWERED)):
                # (a constructor that reads a file or a caller's table, `CausalLM.load`, `Embedding.from_pretrained`: what
                # it read is in the parts, and the file may be gone; a Program, which a Session's capture answers)
                return _blank(e, s)
            if e.family == MEMBER_FAMILY_CROSS_VENDOR or e.family == MEMBER_FAMILY_NN_LAYER:
                # told that its parts follow (MEMBER_NEW_LOADED): a Worker's own trainer comes with them, and a layer
                # takes no draw from the process's default sequence for weights the parts replace
                return member_host_new_named(s.index, s.keys, s.values, loads=True)
        return member_host_named_state(s.index, s.keys, s.values)
    except error:
        _free_handles(s.children)
        raise error^


def _value_given(s: _Settings, key: String) -> Bool:
    """The settings hold a value for `key`: neither None nor an estimator that names no state."""
    for k in range(len(s.keys)):  # small-loop(the named values of one state)
        if s.keys[k] == key:
            ref v = s.values[k]
            if v.kind == SCHEMA_VALUE_ESTIMATOR:
                return len(v.handles) > 0 and v.handles[0] > 0
            return v.kind != SCHEMA_VALUE_NONE
    return False


def _lacks_required(e: SchemaEstimator, s: _Settings) -> Bool:
    """The settings lack a parameter class `e` cannot be made by name without: the saved state was answered by a method (a
    TransformerState of `allocate_state`, a CausalLM of `CausalLM.load`) or its value is gone (a CausalLM's plan its
    caller freed). One scan of the class's parameters, once per loaded state that saves itself."""
    for j in range(len(e.params)):  # small-loop(the class's parameters)
        if _bound_by_name(e.params[j]) and not _value_given(s, e.params[j].name):
            return True
    return False


def _answered_bare(record: MemberSchemaRecord) raises -> Bool:
    """A state that a method or a function answered (a BpeVocabularyTrainer's vocabulary, a corpus's tokenizer), whose record
    has no named value, of a class that cannot be made by name without one. A construction by name always has the
    required ones, so none of those is meant. One length test for every state that has a setting; once per save."""
    if len(record.keys) > 0:
        return False
    ref e = schema_estimator_ref(record.index)[]
    for j in range(len(e.params)):  # small-loop(the class's parameters)
        if _bound_by_name(e.params[j]):
            return True
    return False


def _blank(e: SchemaEstimator, s: _Settings) raises -> MemberNamed:
    """An EMPTY state of class `e` on this library's column (core/saved_parts.mojo MEMBER_NEW_BLANK), which the saved
    parts that follow fill (`_load_fit`), its record the one a state a method answered has (`member_host_adopt`) with the
    saved values it has. Once per such load."""
    var device = ARCHIVE_DEVICE_DEFAULT
    for k in range(len(s.keys)):  # small-loop(the named values of one state)
        if s.keys[k] == "device" and s.values[k].kind == SCHEMA_VALUE_TEXT:
            device = ARCHIVE_DEVICE_CPU if s.values[k].text == "cpu" else ARCHIVE_DEVICE_GPU
    var plan = member_route(e.family, e.kind, device, MEMBER_ROUTE_MODE_DEFAULT, -1)
    plan.params = [Float64(e.kind)]
    var call = member_call_of(plan)
    call.flags = MEMBER_NEW_BLANK
    _ = member_call(plan.member, MEMBER_OP_NEW, call)
    _ = len(plan.params)  # read by NEW through its address
    var made = member_host_adopt(s.index, plan^, call.state)
    for k in range(len(s.keys)):  # small-loop(the named values of one state)
        if _value_given(s, s.keys[k]):
            made.record.keys.append(s.keys[k].copy())
            made.record.values.append(s.values[k].copy())
    return made^


def _put_value(mut s: _Settings, key: String, var value: SchemaValue):
    for k in range(len(s.keys)):  # small-loop(the named values of one estimator)
        if s.keys[k] == key:
            s.values[k] = value^
            return
    s.keys.append(key.copy())
    s.values.append(value^)


def _no_device_refused(s: _Settings) raises:
    """Lane w90a-forward (L40S run 4: MCMC holding a NUTS, LanguageModelInference holding a LanguageModelConfig,
    restored with MOJOLEARN_DEVICE_CPU): a load asked for a device of a class that takes no `device` parameter is
    refused in the plain format's words (core/archive_load_state.mojo `archive_load_state`: "takes no device; load it
    with MOJOLEARN_DEVICE_DEFAULT"), its nested states freed; was a `device` value put into its construction, refused as
    "TypeError: NUTS.__init__() got an unexpected keyword argument 'device'". Once per load given a device."""
    if not archive_schema_has(s.index, String("device")):
        _free_handles(s.children)
        raise Error("ValueError: mojolearn core C API: " + s.name + " takes no device; load it with "
            + "MOJOLEARN_DEVICE_DEFAULT")


def _streams_named(mut record: MemberSchemaRecord, saved: _Settings):
    """The streams a state blob's last section holds, named again by the record of the state its model file made: the file
    holds each seed's integer alone (module note A RandomStream GIVEN AS A SEED). One kind compare per saved value."""
    for k in range(len(saved.keys)):  # small-loop(the saved named values)
        if not seed_marked(saved.values[k]):
            continue
        var at = -1
        for j in range(len(record.keys)):  # small-loop(the state's named values)
            if record.keys[j] == saved.keys[k]:
                at = j
        if at < 0:
            record.keys.append(saved.keys[k].copy())
            record.values.append(saved.values[k].copy())
        else:
            record.values[at] = saved.values[k].copy()
    for k in range(min(len(record.grid_values), len(saved.grid_values))):  # small-loop(a search's candidate values)
        if seed_marked(saved.grid_values[k]):
            record.grid_values[k] = saved.grid_values[k].copy()


def _free_made(made: MemberNamed):
    """Free a state made but not minted (its META plan store entry with it). Never raises. Lane w60a-live-state: with
    the nested states `_construct` kept for it (`meta_children_orphaned`; nothing for any other state)."""
    member_state_unmade(made.plan, made.state)
    _free_handles(meta_children_orphaned(made.record))


def meta_renews_callers(plan: MemberPlan, record: MemberSchemaRecord) -> Bool:
    """Whether the ENSEMBLE state on `plan` admits its nested search again from that search's own STATE at its fits,
    so it HOLDS the nested states its record names: an RFE, a carrier or an IterativeImputer over a search
    (core/meta_words.mojo `meta_rfe_renews`, `meta_carrier_renews`, `meta_iterimp_renews`), or a search over a search
    base. ONE body (lane w60a-live-state: was core/member_state_ops.mojo `_renews_callers`, which now calls it): the
    construction's hold (`member_state_hold_callers`), the clone (`_clone_of`) and the load (`_construct`) ask it. A few
    compares and one schema read; once per construction, set_params, clone or load."""
    var renews = meta_rfe_renews(plan) or meta_carrier_renews(plan) or meta_iterimp_renews(plan)
    if meta_search_renews(plan) and len(record.nested_index) == 1:
        var base = record.nested_index[0]
        try:
            if base >= 0:
                renews = renews or meta_admit_search_serves(schema_estimator_ref(base)[])
        except:
            pass
    return renews


def _load_owns(named: List[Int], child: Int) -> Bool:
    """Whether a loaded state owns nested state `child` a load made for it: when a value of it names it (`named`). One
    rule for every class and depth (lane w773): the loaded holder is the only one that can free it, whole
    (core/member_state_drop.mojo: a nested meta-estimator's plan store entry and another library's state with it)."""
    return _has_handle(named, child)


def _own_named(children: List[Int], named: List[Int], before: List[Int]):
    """The nested states a load made (`children`) that the made state's values name (`named`) marked owned, with no holder
    until its mint holds them (`meta_children_adopt`); the others freed, and those of `before` (states owned earlier in
    this load) no longer named. Once per load with nested estimators. Never raises."""
    var gone = List[Int]()
    for k in range(len(children)):  # small-loop(the nested estimators of one value list)
        if _load_owns(named, children[k]):
            member_state_mark_owned(children[k])
        else:
            gone.append(children[k])
    for k in range(len(before)):  # small-loop(the nested states the inner load kept: a few)
        if not _has_handle(named, before[k]):
            gone.append(before[k])
    _free_handles(gone)


def _mint_kept(var made: MemberNamed) raises -> Int:
    """The one mint of a state this file made (a held state, a nested template, a nested state blob): its handle; the
    nested states `_construct` kept for it (`meta_children_orphaned`, read before its record moves into the table)
    held by it (`meta_children_adopt`), or freed with it on the table's refusal (full). Lane w60a-live-state: the three
    sites' body, which freed the made state only. Once per such state; one length compare for any state that is not a
    meta-estimator."""
    var children = meta_children_orphaned(made.record)
    var record = MemberSchemaRecord()
    swap(record, made.record)
    var handle = 0
    try:
        handle = member_state_mint(made.plan.copy(), made.state, record^)
    except error:
        _free_made(made)
        _free_handles(children)
        raise error^
    meta_children_adopt(handle, children)
    if member_state_streams_seen():
        # lane w776: a stream a nested estimator was given is held by it, as core/member_state_ops.mojo `_seed_keep`
        # does at every other mint
        var at = member_state_find(handle)
        var want = List[Int]()
        at[].record.seeds = seed_handles(at[].record, want)
        if at[].record.pending != 0:
            # (lane w784: a waiting replacement's too, as core/member_state_ops.mojo `_seed_want` does)
            var waiting = member_state_find(at[].record.pending)
            waiting[].record.seeds = seed_handles(waiting[].record, want)
            at[].record.seeds |= waiting[].record.seeds
        member_state_hold_more(at, want)
    return handle


def _read_labels(mut r: _Reader, est: String, mut objects: Bool) raises -> MemberLabels:
    """LABELS: numeric classes as their words; TEXT classes rebuilt from their packed NUL-ended values (checked: the
    count of values is the count of classes and the text ends with a NUL, so no read leaves the buffer). `objects` set
    when TEXT classes carry MEMBER_TEXT_OBJECTS (the fit's labels were objects; lane w15-audit item 2), left otherwise."""
    var dtype = r.word("a label dtype")
    if dtype == (MEMBER_LABELS_TEXT | MEMBER_TEXT_OBJECTS):
        dtype = MEMBER_LABELS_TEXT
        objects = True
    var count = r.count("the classes", 8)
    var words = List[UInt64](capacity=count)
    for _ in range(count):  # small-loop(the classes of one output)
        words.append(r.bits("a class word"))
    var n = r.count("the class text", 1)
    var address = r.take(n, "the class text")
    if dtype == MEMBER_LABELS_TEXT:
        var text = _BytePtr(unsafe_from_address=address)
        var nuls = 0
        for k in range(n):  # small-loop(the bytes of the class names, once per load)
            if text[unsafe_offset=k] == 0:
                nuls += 1
        if count < 1 or nuls != count or text[unsafe_offset=n - 1] != 0:
            raise Error("ValueError: mojolearn: the model bytes are malformed: the TEXT classes are not " + String(count)
                + " NUL-ended values")
        return member_labels_text_restore(address, count, est)
    if dtype != MEMBER_F64 and dtype != MEMBER_I64:
        raise Error("ValueError: mojolearn: the model bytes are malformed: class labels of dtype " + String(dtype))
    return MemberLabels(dtype, words^)


struct _Head(Movable):
    """A MEMBER's head: its class, family, kind, the classes and counts of its MEMBER_IMPORT_DONE, its NEW words."""
    var name: String
    var index: Int  # the class's schema estimator (`_read_head`'s one lookup), -1 for no name
    var family: Int
    var kind: Int
    var classes: Int
    var counts: List[Int]
    var words: List[Float64]
    var present: Bool

    def __init__(out self):
        self.name = String("")
        self.index = -1
        self.family = -1
        self.kind = -1
        self.classes = 0
        self.counts = List[Int]()
        self.words = List[Float64]()
        self.present = False


def _words_own_memory(head: _Head) raises:
    """A nested state's NEW words come from the file, so they may not be words a member reads as the ADDRESS of a
    caller's array (core/member_lent.mojo: the mixed models, state-space, kriging and neural-block families). A class
    of those families that takes an array at construction is not fitted inside a meta-estimator (its data are its
    constructor's, its fit takes no X), so no saved file holds one there; one that takes none (VariogramModel) has no such
    word. Two compares per nested state, once per load; a scan of the class's parameters for those families only (the
    class `_read_head` already looked up, never a second lookup)."""
    if not (lent_family_reads(head.family, SCHEMA_PACK_COUNT_TAIL)
            or lent_family_reads(head.family, SCHEMA_PACK_MATRIX_WORDS)):
        return
    var arrays = head.index < 0  # (the class `_read_head` found; a head with no name is refused here)
    if head.index >= 0:
        ref e = schema_estimator_ref(head.index)[]
        for p in range(len(e.params)):  # small-loop(the parameters of one class)
            if e.params[p].pack == SCHEMA_PACK_COUNT_TAIL or e.params[p].pack == SCHEMA_PACK_MATRIX_WORDS:
                arrays = True
                break
    if arrays:
        raise Error("ValueError: mojolearn: the model bytes hold a nested state of member family " + String(head.family)
            + ", which no meta-estimator fits (a damaged or hostile file)")


def _class_counts_held(counts: List[Int], held: Int) raises:
    """Class counts read from the file size buffers at the import (the k-NN member's marks, cluster/neighbors_member.mojo
    `_present_codes`), before anything there is allocated: together they are at most `held`, the bytes of the file up
    to this node's end. A fit on labels wrote eight bytes a class there; one on class codes a word a row, beside its
    settings, and a byte a class where those are fewer (`_save_member`). A code is an int32 word. One compare a count,
    once per member of a load."""
    var left = min(held, 2147483647)
    for k in range(len(counts)):  # small-loop(the outputs of one member)
        if counts[k] < 0 or counts[k] > left:
            raise Error("ValueError: mojolearn: the model bytes are malformed: a member's class count is out of range ("
                + String(counts[k]) + " classes, in a file of " + String(held) + " bytes)")
        left -= counts[k]


def _read_head(mut r: _Reader, depth: Int) raises -> _Head:
    """A MEMBER's head, its class checked FIRST: a named class must be one this library describes, of the family and
    kind the file names."""
    _depth(depth)
    var head = _Head()
    head.name = r.text("a member class name")
    head.family = r.word("a member family")
    head.kind = r.word("a member kind")
    if head.name.byte_length() > 0:
        var index = schema_find(head.name)
        if index < 0:
            raise Error("ValueError: mojolearn: the model bytes name a nested estimator class '" + head.name
                + "', which this library does not describe (a damaged file, or one saved by a newer library)")
        head.index = index
        ref e = schema_estimator_ref(index)[]
        if e.family != head.family or e.kind != head.kind:
            raise Error("ValueError: mojolearn: the model bytes name a nested " + head.name + " of member family "
                + String(head.family) + " kind " + String(head.kind) + "; the class is family " + String(e.family)
                + " kind " + String(e.kind))
    head.classes = r.word("a member's classes")
    head.counts = r.ints("a member's class counts")
    _class_counts_held([head.classes], r.end)
    _class_counts_held(head.counts, r.end)
    head.words = r.numbers("a member's NEW words")
    head.present = r.mark("a member's state mark")
    return head^


def _search_words_ahead(r: _Reader) raises -> List[Float64]:
    """The fitted words of the search whose blocks are next in `r` (META_BLOCK_SEARCH, which stands after its nested
    state's bytes); empty when no whole block of them is there (the walk itself refuses a damaged file). `r` does not move:
    the nested state is passed over by its length. Once per loaded search with a grid."""
    var words = List[Float64]()
    var ahead = _Reader(r.base, r.pos, r.end)
    var count = ahead.count("a state's blocks", 8)
    for _ in range(count):  # small-loop(the fitted blocks of one search, to its words)
        var name = ahead.word("a block name")
        var form = ahead.word("a block form")
        if form == _FORM_CHILDREN:
            var m = ahead.count("the nested states", 8)
            for _ in range(m):  # small-loop(a search's one nested state)
                _ = ahead.word("a nested state mark")
                var length = ahead.count("a nested state", 1)
                _ = ahead.take(length, "a nested state")
            continue
        if form != _FORM_RAW:
            return words^
        var rows = ahead.word("a block's rows")
        var cols = ahead.word("a block's columns")
        var dtype = ahead.word("a block's dtype")
        var nbytes = ahead.count("a block's bytes", 1)
        var at = ahead.pos
        _ = ahead.take(nbytes, "a block's bytes")
        if name != META_BLOCK_SEARCH:
            continue
        if dtype != MEMBER_F64 or nbytes % 8 != 0 or rows < 1 or cols < 1:
            return words^
        var block = _Reader(r.base, at, at + nbytes)
        words = List[Float64](capacity=nbytes // 8)
        for _ in range(nbytes // 8):  # small-loop(a search's fitted words, as its import copies them)
            words.append(block.number("a search word"))
        return words^
    return words^


def _search_best(r: _Reader, plan: MemberPlan, outer: MemberPlan, u: Int, record: MemberSchemaRecord) raises -> List[Int]:
    """Before a fitted search is read into a state made on `plan`: the search's plan store entry made its best candidate's
    (core/seam_meta.mojo `seam_meta_search_load_best`, which says why), `outer` and `u` for a search nested in another
    meta-estimator. Answers the states made for it, freed by the caller after the walk; none for a plan of any other
    kind (one compare per state of a file)."""
    if not meta_search_renews(plan):
        return List[Int]()
    var words = _search_words_ahead(r)
    if len(words) == 0:
        return List[Int]()
    return seam_meta_search_load_best(plan, meta_admit_handle(outer), u, record, words)


def _load_walk(mut r: _Reader, head: _Head, mut made: MemberNamed, depth: Int) raises:
    """`_load_member` into a state made by name from its settings. A search's state is made again on its best candidate's
    plan first (`_search_best`): its nested members are the best's. Once per NAMED node of a load, or fitted copy."""
    var lent = _search_best(r, made.plan, MemberPlan(), 0, made.record)
    try:
        if len(lent) > 0:
            var fresh = member_call_of(made.plan)
            _ = member_call(made.plan.member, MEMBER_OP_NEW, fresh)
            var before = MemberCall(made.plan.route, made.state)
            made.state = fresh.state  # (freed with `made` from here, whatever is refused below)
            try:
                _ = member_call(made.plan.member, MEMBER_OP_FREE, before)
            except:
                pass
            var probe = MemberCall(made.plan.route, made.state)
            made.record.mask = member_call(made.plan.member, MEMBER_OP_CAPABILITIES, probe)
        _load_member(r, head, made.plan, made.state, depth)
    except error:
        _free_handles(lent)
        raise error^
    _free_handles(lent)


def _load_member(mut r: _Reader, head: _Head, plan: MemberPlan, state: Int, depth: Int) raises:
    """THE IMPORT WALK of one state (`state`, made with NEW on `plan`): its blocks in order, the last with
    MEMBER_IMPORT_DONE and the saved classes and counts; a META's nested states made (`meta_state_nested_plan`, the
    saved NEW words), loaded recursively and handed over with META_BLOCK_NESTED, then the saved words set on its plans
    (`meta_state_nested_words`). A refusal frees the nested states not yet handed over (the caller frees `state`)."""
    if head.family != plan.family or head.kind != plan.kind:
        raise Error("ValueError: mojolearn: the model bytes hold member family " + String(head.family) + " kind "
            + String(head.kind) + " where this estimator holds family " + String(plan.family) + " kind "
            + String(plan.kind))
    # lane iterimp-save: an IterativeImputer's step states are nested states too (module note THE ITERATIVEIMPUTER),
    # made on the plan its owner holds; it has no plan store entry, so no nested words are set on it after
    var iterimp = plan.family == MEMBER_FAMILY_ENSEMBLE and plan.kind == META_ITERIMP
    var meta = plan.family == MEMBER_FAMILY_ENSEMBLE and not iterimp
    var count = r.count("a state's blocks", 8)
    if count < 1:
        raise Error("ValueError: mojolearn: the model bytes hold a state with no fitted block")
    var nested_words = List[List[Float64]]()
    var counts = head.counts.copy()
    if len(counts) > 0:
        # a closing 0: a member reads as many counts as ITS blocks say it has outputs and refuses a count below 1, so a
        # file whose blocks say more outputs than it has counts ends there
        counts.append(0)
    var parts = _saves_parts(plan.family)
    for i in range(count):  # small-loop(the fitted blocks of one state)
        var name = r.word("a block name")
        if parts and name != MEMBER_BLOCK_SAVED + i:
            # lane w784: a member takes its parts in their order and checks the whole at the last: one left out, or given
            # twice, left an array of the state's own size where the words say another
            raise Error("ValueError: mojolearn: the model bytes are malformed: block " + String(name) + " stands where part "
                + String(i) + " of a saved state does")
        var form = r.word("a block form")
        var last = i == count - 1
        var call = MemberCall(plan.route, state)
        call.block = name
        call.flags = MEMBER_IMPORT_DONE if last else 0
        if last and plan.family == MEMBER_FAMILY_FORECAST:
            # (lane lack-a2) an ARIMA hand-over is a C state: its completing import marks it public-form
            # (tsa/forecast_member.mojo THE C FORM); its last block (the information criteria) is copied whatever the
            # flag, so nothing is borrowed
            call.flags |= MEMBER_SERIES_MAJOR
        call.classes = head.classes if last else 0
        if last and len(counts) > 0:
            call.class_counts = Int(counts.unsafe_ptr())
        if form == _FORM_CHILDREN:
            if not (meta or iterimp) or name != META_BLOCK_NESTED or last:
                # (never the last block: its IMPORT then only takes the handles or refuses before taking them, so a
                # refusal below frees states the META does not hold)
                raise Error("ValueError: mojolearn: the model bytes are malformed: nested states under block "
                    + String(name) + " (block " + String(i) + " of " + String(count) + ") of a state that takes none "
                    + "there")
            var m = r.count("the nested states", 8)
            var handles = List[Int64](capacity=m)
            var plans = List[MemberPlan](capacity=m)
            var lent = List[Int]()  # the states a nested search's best candidate is read from (`_search_best`)
            try:
                # audit iterimp-save (Care): an IterativeImputer's step plan read ONCE per imputer node through its
                # seam (a split build's unit call), not once per step (steps = features x rounds)
                var step_plan = MemberPlan()
                if iterimp and m > 0:
                    step_plan = seam_meta_iterimp_nested_plan(state)
                for u in range(m):  # small-loop(the nested states of one META, in member order)
                    var mark = r.word("a nested state mark")  # version 2 (lane meta-rest)
                    if mark == _MARK_FOREIGN:
                        # THE FOREIGN CHILD: the fitted nested state its library loaded; the plan this META holds
                        # there keeps its words (they name this META's own copy in that library). Lane w35-core: an
                        # IterativeImputer over a meta-estimator another library made writes its steps so too (was
                        # refused "never another library's state"), each on the step plan its owner holds
                        var outer_plan = MemberPlan()
                        var foreign_sub = r.child("a nested state of another library", depth + 1)
                        var taken = _load_foreign_nested(foreign_sub, state, u, outer_plan, step_plan, iterimp)
                        r.rejoin(foreign_sub)
                        handles.append(Int64(taken))
                        plans.append(outer_plan.copy())
                        nested_words.append(outer_plan.params.copy())
                        continue
                    if mark != _MARK_CHILD:
                        raise Error("ValueError: mojolearn: the model bytes are malformed: nested state mark "
                            + String(mark))
                    var sub = r.child("a nested state", depth + 1)
                    var child = _read_head(sub, depth + 1)
                    _words_own_memory(child)
                    nested_words.append(child.words.copy())
                    if not child.present:
                        # no state (a search fitted with refit=False): the META takes handle 0 there
                        handles.append(Int64(0))
                        plans.append(MemberPlan())
                    elif iterimp:
                        # lane iterimp-save: a step state on the plan the imputer holds, its saved words and classes
                        var p = _iterimp_step_plan(step_plan, child)
                        var made = member_call_of(p)
                        _ = member_call(p.member, MEMBER_OP_NEW, made)
                        handles.append(Int64(made.state))
                        plans.append(p.copy())
                        _load_member(sub, child, p, made.state, depth + 1)
                    else:
                        var p = seam_meta_state_nested_plan(state, u, child.family, child.kind)
                        if p.family != MEMBER_FAMILY_ENSEMBLE:
                            p.params = member_handle_words_loaded(p.family, child.words, p.params)
                            nested_words[len(nested_words) - 1] = p.params.copy()
                        elif len(child.words) < 1 or len(p.params) < 1 or child.words[0] != p.params[0]:
                            raise Error("ValueError: mojolearn: the model bytes hold a nested meta-estimator of another "
                                + "kind than this estimator holds there")
                        if meta_search_renews(p):  # (one compare per nested state of a META)
                            lent.extend(_search_best(sub, p, plan, u, MemberSchemaRecord()))
                        var made = member_call_of(p)
                        _ = member_call(p.member, MEMBER_OP_NEW, made)
                        handles.append(Int64(made.state))
                        plans.append(p.copy())
                        _load_member(sub, child, p, made.state, depth + 1)
                    sub.done("a nested state")
                    r.rejoin(sub)
                call.x = MemberMatrix(Int(handles.unsafe_ptr()), 1, m, MEMBER_I64)
                _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
                _ = len(handles)  # read by IMPORT through the address above
            except error:
                for u in range(len(handles)):  # small-loop(the nested states not handed over)
                    if handles[u] != 0 and u < len(plans):
                        var drop = MemberCall(plans[u].route, Int(handles[u]))
                        try:
                            _ = member_call(plans[u].member, MEMBER_OP_FREE, drop)
                        except:
                            pass
                _free_handles(lent)
                raise error^
            _free_handles(lent)
            continue
        if form == _FORM_NAMED:
            if (not (_held_family(plan.family) or plan.family == MEMBER_FAMILY_GBDT) or name != MEMBER_BLOCK_HELD
                    or last):
                raise Error("ValueError: mojolearn: the model bytes are malformed: held states under block "
                    + String(name) + " (block " + String(i) + " of " + String(count) + ") of a state that takes none "
                    + "there")
            var m = r.count("the held states", 8)
            var made_held = List[Int64](capacity=m)
            try:
                for _ in range(m):  # small-loop(the held states of one state)
                    var mark = r.word("a held state mark")
                    if mark == _MARK_NONE:
                        made_held.append(Int64(0))
                    elif mark == _MARK_CHILD:
                        var sub = r.child("a held state", depth + 1)
                        made_held.append(Int64(_load_held(sub, depth + 1)))
                        r.rejoin(sub)
                    else:
                        raise Error("ValueError: mojolearn: the model bytes are malformed: held state mark "
                            + String(mark))
                call.x = MemberMatrix(Int(made_held.unsafe_ptr()), 1, m, MEMBER_I64)
                _ = member_call(plan.member, MEMBER_OP_IMPORT, call)  # the holder owns them from here
                _ = len(made_held)  # read by IMPORT through the address above
            except error:
                var loose = List[Int](capacity=len(made_held))
                for k in range(len(made_held)):  # small-loop(the held states not handed over)
                    if made_held[k] > 0:
                        loose.append(Int(made_held[k]))
                _free_handles(loose)
                raise error^
            continue
        if form != _FORM_RAW:
            raise Error("ValueError: mojolearn: the model bytes are malformed: block form " + String(form))
        var rows = r.word("a block's rows")
        var cols = r.word("a block's columns")
        var dtype = r.word("a block's dtype")
        var nbytes = r.count("a block's bytes", 1)
        var address = r.take(nbytes, "a block's bytes")
        var eb = member_dtype_bytes(dtype)
        var fits = rows >= 0 and cols >= 0
        if fits and rows > 0 and cols > 0:
            fits = eb > 0 and rows <= nbytes and cols <= nbytes // rows and rows * cols * eb == nbytes
        elif fits:
            # (rows of no columns have no bytes to count them by, and a member sizes its row arrays by them: at most one
            # a byte of the file, as rows of any width are)
            fits = nbytes == 0 and (cols > 0 or rows <= r.end)
        if not fits:
            raise Error("ValueError: mojolearn: the model bytes are malformed: block " + String(name) + " says "
                + String(rows) + " x " + String(cols) + " of dtype " + String(dtype) + " in " + String(nbytes) + " bytes")
        if name == _BLOCK_CLASS_ROOM and not last:
            continue  # (its bytes back the head's class counts; no member reads them)
        if dtype == MEMBER_I64 and (
                (plan.family == MEMBER_FAMILY_NEIGHBORS and name == _NEIGHBORS_CLASSES_PER_OUTPUT)
                or (meta and plan.kind == META_MULTI_CLASSIFIER and name == _MULTI_CLASSES_PER_OUTPUT)):
            # the counts a state of several outputs reads from its own block where the head has none (a forest's are held
            # to its leaf width by its import)
            var at = address - r.base
            var words = _Reader(r.base, at, at + nbytes)
            var held = List[Int](capacity=rows * cols)  # (its words are in the file: checked above)
            for _ in range(rows * cols):  # small-loop(the outputs of one member)
                held.append(words.word("a class count"))
            _class_counts_held(held, r.end)
        var aligned = List[UInt64]()
        var data = address
        if nbytes > 0 and address % 8 != 0:
            # the caller's buffer is not 8-aligned: one more copy, so the member's IMPORT reads aligned words
            aligned = List[UInt64](length=(nbytes + 7) // 8, fill=UInt64(0))
            unsafe_memcpy(dest=_BytePtr(unsafe_from_address=Int(aligned.unsafe_ptr())),
                          src=_BytePtr(unsafe_from_address=address), count=nbytes)
            data = Int(aligned.unsafe_ptr())
        call.x = MemberMatrix(data, rows, cols, dtype)
        _ = member_call(plan.member, MEMBER_OP_IMPORT, call)
        _ = len(aligned)  # read by IMPORT through the address above
        _ = len(counts)
    if meta:
        seam_meta_state_nested_words(state, nested_words)

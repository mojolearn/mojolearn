# SPDX-License-Identifier: Apache-2.0
# LatentDirichletAllocation's keys and the two UNPACK readers its public door
# (providers/python/member_xdecomp_boundary_door.mojo `lda_public_*`, over the
# XDecomp member, core/xdecomp_member.mojo kind 15) reads through: `_init_fields`
# (the `_init` attributes: priors, seed, draw counters) and `_batch_size`.
from std.python import Python, PythonObject
from bindings.native_loaded_module_door import native_loaded_module
from bindings.py_balanced import py_call, py_type, py_setitem
from bindings.decomp_owner_common_unpack import decomp_float, decomp_seed
from core.shared_slot import SharedSlot
from bindings.py_keys import py_key, py_op_add
from bindings.py_balanced import py_item


# ---- from bindings/lda_keys_unpack.mojo (inlined: its one importer is this file) ----
# SPDX-License-Identifier: Apache-2.0
# The lda family's held name keys and operation codes (bindings/py_keys.mojo
# has the form and its cost rule). Written by the boundary codemod of lane
# fx-boundary-core; a name the family starts to read is added in the three
# places below (field, None, fill), and the slot name keeps its V<n> until a
# wheel that holds the old layout could meet this one in a process (bump
# `V<n>` and the version together then: core/shared_slot.mojo).



struct LdaKeys(Defaultable, Movable):
    # Immutable interface names only: no model, state or user data.
    var ready: Bool
    var ops: PythonObject
    var k__draw: PythonObject
    var k__seed: PythonObject
    var k_batch_size: PythonObject
    var k_bound_: PythonObject
    var k_components_: PythonObject
    var k_doc_topic_prior: PythonObject
    var k_doc_topic_prior_: PythonObject
    var k_evaluate_every: PythonObject
    var k_exp_dirichlet_component_: PythonObject
    var k_learning_decay: PythonObject
    var k_learning_method: PythonObject
    var k_learning_offset: PythonObject
    var k_max_doc_update_iter: PythonObject
    var k_max_iter: PythonObject
    var k_mean_change_tol: PythonObject
    var k_n_batch_iter_: PythonObject
    var k_n_components: PythonObject
    var k_n_features_in_: PythonObject
    var k_n_iter_: PythonObject
    var k_perp_tol: PythonObject
    var k_random_state: PythonObject
    var k_topic_word_prior: PythonObject
    var k_topic_word_prior_: PythonObject
    var k_total_samples: PythonObject

    def __init__(out self):
        self.ready = False
        self.ops = PythonObject(None)
        self.k__draw = PythonObject(None)
        self.k__seed = PythonObject(None)
        self.k_batch_size = PythonObject(None)
        self.k_bound_ = PythonObject(None)
        self.k_components_ = PythonObject(None)
        self.k_doc_topic_prior = PythonObject(None)
        self.k_doc_topic_prior_ = PythonObject(None)
        self.k_evaluate_every = PythonObject(None)
        self.k_exp_dirichlet_component_ = PythonObject(None)
        self.k_learning_decay = PythonObject(None)
        self.k_learning_method = PythonObject(None)
        self.k_learning_offset = PythonObject(None)
        self.k_max_doc_update_iter = PythonObject(None)
        self.k_max_iter = PythonObject(None)
        self.k_mean_change_tol = PythonObject(None)
        self.k_n_batch_iter_ = PythonObject(None)
        self.k_n_components = PythonObject(None)
        self.k_n_features_in_ = PythonObject(None)
        self.k_n_iter_ = PythonObject(None)
        self.k_perp_tol = PythonObject(None)
        self.k_random_state = PythonObject(None)
        self.k_topic_word_prior = PythonObject(None)
        self.k_topic_word_prior_ = PythonObject(None)
        self.k_total_samples = PythonObject(None)


# V2: the driver entry name key went (the driver is a table operation, lane dw-decomp).
comptime _LDA_KEYS = SharedSlot[LdaKeys, "MojolearnLdaKeysV2", 2]


def _lda_keys_fill(nk: UnsafePointer[LdaKeys, MutUntrackedOrigin]) raises:
    # Once per process. `ready` is set last, so a fill that raised is run
    # again whole by the next call.
    nk[].k__draw = py_key("_draw")
    nk[].k__seed = py_key("_seed")
    nk[].k_batch_size = py_key("batch_size")
    nk[].k_bound_ = py_key("bound_")
    nk[].k_components_ = py_key("components_")
    nk[].k_doc_topic_prior = py_key("doc_topic_prior")
    nk[].k_doc_topic_prior_ = py_key("doc_topic_prior_")
    nk[].k_evaluate_every = py_key("evaluate_every")
    nk[].k_exp_dirichlet_component_ = py_key("exp_dirichlet_component_")
    nk[].k_learning_decay = py_key("learning_decay")
    nk[].k_learning_method = py_key("learning_method")
    nk[].k_learning_offset = py_key("learning_offset")
    nk[].k_max_doc_update_iter = py_key("max_doc_update_iter")
    nk[].k_max_iter = py_key("max_iter")
    nk[].k_mean_change_tol = py_key("mean_change_tol")
    nk[].k_n_batch_iter_ = py_key("n_batch_iter_")
    nk[].k_n_components = py_key("n_components")
    nk[].k_n_features_in_ = py_key("n_features_in_")
    nk[].k_n_iter_ = py_key("n_iter_")
    nk[].k_perp_tol = py_key("perp_tol")
    nk[].k_random_state = py_key("random_state")
    nk[].k_topic_word_prior = py_key("topic_word_prior")
    nk[].k_topic_word_prior_ = py_key("topic_word_prior_")
    nk[].k_total_samples = py_key("total_samples")
    var ops = Python.dict()
    nk[].ops = ops
    nk[].ready = True


@always_inline
def lda_keys() raises -> UnsafePointer[LdaKeys, MutUntrackedOrigin]:
    """The family's keys: one slot fetch and one flag test. Fetch once per
    function, outside loops."""
    var nk = _LDA_KEYS.get_or_create_ptr()
    if not nk[].ready:
        _lda_keys_fill(nk)
    return nk


def _batch_size(fields: PythonObject) raises -> Int:
    """The online batch size: a positive int (not a bool)."""
    var nk = lda_keys()
    var b = native_loaded_module("builtins")
    var bs = py_item(fields, nk[].k_batch_size)
    if py_type(bs) is b.bool or not Bool(py=py_call(b.isinstance, bs, b.int)) or Int(py=bs) < 1:
        raise Error("batch_size must be a positive integer")
    return Int(py=bs)


def _init_fields(fields: PythonObject) raises:
    """`_init`'s attributes: the priors (1 / n_components when None), the
    seed and the draw counters."""
    var nk = lda_keys()
    var nc = py_item(fields, nk[].k_n_components)
    var doc = py_item(fields, nk[].k_doc_topic_prior)
    var topic = py_item(fields, nk[].k_topic_word_prior)
    var inverse = PythonObject(1.0 / decomp_float(nc))
    py_setitem(fields, nk[].k_doc_topic_prior_, inverse if doc is None else doc)
    py_setitem(fields, nk[].k_topic_word_prior_, inverse if topic is None else topic)
    # `_seed_of`: refused when not None or an int; kept as given (None: 0)
    var seed = py_item(fields, nk[].k_random_state)
    _ = decomp_seed(seed)
    py_setitem(fields, nk[].k__seed, PythonObject(0) if seed is None else seed)
    py_setitem(fields, nk[].k__draw, PythonObject(0))
    py_setitem(fields, nk[].k_n_batch_iter_, PythonObject(1))
    py_setitem(fields, nk[].k_n_iter_, PythonObject(0))


# TOMBSTONE-NOTE (lane typed-core-L5, wave 5): `_run`, `lda_fit`, `lda_partial_fit`, `lda_query`, `lda_project`
# (and `_address`, the `_FIT` .. `_PERPLEXITY` op codes) are gone: every LatentDirichletAllocation operation is the
# public door's `lda_public_fit` / `lda_public_partial_fit` / `lda_public_query` over the XDecomp member
# (providers/python/member_xdecomp_boundary_door.mojo, core/xdecomp_member.mojo kind 15: the same LDARequest
# through the same table entry); recoverable at the parent of the switch commit. `_batch_size`, `_init_fields` and
# the keys stay: the public door reads through them.

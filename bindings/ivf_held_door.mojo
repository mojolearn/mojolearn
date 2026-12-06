# SPDX-License-Identifier: Apache-2.0
"""THE IVF STATE's adapter (lane IVF, wave 6): `IVFIndex`'s resident IVF-Flat
index is a state of the neighbors member (core/neighbors_member.mojo, THE IVF
KIND; numbers in core/neighbors_ivf_words.mojo). Its ONE owner object, a
`MemberHeldOwner` (bindings/member_held_owner_unpack.mojo), sits in the
estimator's `_resident` field; the owner's `__del__` frees the state, whose
FREE releases the handle through the image that minted it. So the handle is
released exactly once, when the last holder of the owner lets it go:
  * the estimator (its death, or the field replaced by a refit, an extend or
    a search that made a new state, or cleared by set_params);
  * a cross-device twin handed the same field (python/mojolearn/_check_both.py
    `on_device` copies the fields; the twin never searches through it: its
    image key differs, so its first search exports the list vectors through it
    and makes its own state, then drops it);
  * a search, export or extend in flight on another thread (it keeps the owner
    named until its call has returned).
Before lane IVF the field held the tuple `(key, handle, binding)` and four
paths released the handle themselves (fit and extend and a stale key through
bindings/neighbors_ann_native_door.mojo `ivf_release_held`, the native
finalizer bindings/host_archive_lifetime_door.mojo), with a borrowed mark for
the twin.

THE KEY (the owner's `views`, 17 words or more): the (data address, identity)
pairs of `centers_`, `center_norms_`, `list_offsets_`, `list_indices_`,
`list_data_` (-1, -1 for a device index whose list vectors are not on the
host: `_device_list_data`), then n_rows_, n_features_in_, n_lists_,
metric_code_, the IVF table key word of the image, then the (address,
identity) pairs of the list vectors exported from the state into an
estimator holding it (-1, -1: none yet; one pair per export, at most one per
holder, since an export clears that holder's `_device_list_data`). The
query's key is the first 15 words; it hits when they are the owner's, the
list-vector pair matching either the fifth pair or an exported one (the old
door rewrote its tuple's fifth key at an export, so a search after `clone`,
pickling or a shard split reused the handle; the owner may be shared with a
twin, so no recorded pair is ever rewritten: audit AIVF, wave 6, made the
record a list, because a twin's export overwrote its source's and the
source's next search prepared again, which the old per-estimator tuples
never did). The owner PINS every keyed array (case (b) of THE OBJECT
KEY, bindings/member_held_view_door.mojo): their identities are not reused
while it lives. The arrays are not views of the owner, so no cycle.

This file is the leaf every door that touches the state imports (the fit, the
queries, the saved-model writer, the shard driver); it imports no family door.
SERIAL BY NATURE: one record read and a few compares per public call.
"""
from std.python import Python, PythonObject
from std.python.bindings import lookup_py_type_object
from std.python._cpython import GILReleased
from bindings.py_balanced import py_call, py_get, py_type, py_contains, py_setitem
from bindings.member_held_owner_unpack import MemberHeldOwner, member_held_type_ready
from bindings.family_common_pack import family_array
from bindings.classical_arrays_door import classical_address
from bindings.p3nc_fitted_freeze_unpack import fitted_freeze
from core.ivf_entry_table import IvfIndexSpans
from core.member_abi import (
    MemberMatrix, MemberPlan, MEMBER_I32, MEMBER_OP_FIT, MEMBER_OP_PREDICT, MEMBER_FAMILY_QUERY,
    MEMBER_FIT_OPTIONS, member_call, member_call_of, member_free, member_new,
)
from core.neighbors_ivf_words import NB_QUERY_IVF_EXPORT

#: The query's key words (five pairs, four index words, the image key word).
comptime IVF_HELD_QUERY_WORDS = 15
#: The owner's key words: the query's, then the exported list vectors' pair.
comptime IVF_HELD_OWNER_WORDS = 17


def ivf_held_owner(fields: PythonObject) raises -> PythonObject:
    """The state owner in `_resident`, or None. Anything else there was
    written by hand and is refused in the words the query door used for a
    replaced resident tuple (`_resident_owner`)."""
    var held = py_get(fields, "_resident")
    if held is None:
        return held
    if py_type(held) is not lookup_py_type_object[MemberHeldOwner]():
        raise Error("TypeError: native resident state was replaced")
    return held


def ivf_held_drop(fields: PythonObject) raises:
    """Drop the estimator's hold on its IVF state (fit, extend, a search whose
    key missed): where the old doors released the handle (`ivf_release_held`).
    The state's FREE releases it when the last holder of the owner lets it go.
    A hand-written `_resident` is refused in `ivf_release_held`'s words."""
    var held = py_call(fields.pop, PythonObject("_resident"), PythonObject(None))
    if held is not None and py_type(held) is not lookup_py_type_object[MemberHeldOwner]():
        raise Error("TypeError: ANN resident state requires its native key, handle and module")


@always_inline
def ivf_held_pair(mut keys: List[Int], value: PythonObject, address: Int):
    """One fitted array's key pair: its data address and its identity."""
    keys.append(address)
    keys.append(Int(value._obj_ptr))


def ivf_held_hit(owner: PythonObject, keys: List[Int]) raises -> Bool:
    """Whether `owner`'s state is the index of the arrays and words `keys`
    names (THE KEY above): one compare per word."""
    var native = owner.downcast_value_ptr[MemberHeldOwner]()
    var held = len(native[].views)
    if len(keys) != IVF_HELD_QUERY_WORDS or held < IVF_HELD_OWNER_WORDS:
        return False
    for i in range(IVF_HELD_QUERY_WORDS):  # small-loop(the fixed key words)
        if i == 8 or i == 9:
            continue
        if native[].views[i] != keys[i]:
            return False
    if native[].views[8] == keys[8] and native[].views[9] == keys[9]:
        return True
    if keys[8] == -1:
        return False
    var at = IVF_HELD_QUERY_WORDS
    while at + 1 < held:  # small-loop(the recorded exports: one per holder of the owner, one in general)
        if native[].views[at] == keys[8] and native[].views[at + 1] == keys[9]:
            return True
        at += 2
    return False


def ivf_held_state(owner: PythonObject) raises -> Int:
    return owner.downcast_value_ptr[MemberHeldOwner]()[].state


def ivf_held_stamp_term(held: PythonObject) raises -> PythonObject:
    """The `_resident` term of the query door's admission stamp
    (bindings/neighbor_query_native_door.mojo `_admit_state`, kept in the
    prepared registry until the next fit or extend): the owner's `pins`
    tuple, never the owner. Audit AIVF, wave 6: the stamp held the owner
    itself, so a state dropped by set_params or by a search that missed stayed
    alive (with its device index) until the next refit, the next admission or
    the estimator's death. The tuple names the same state while it lives (a
    new state, and an export recorded by `ivf_held_exported`, each make a new
    tuple: the points where the old door rewrote its `_resident` tuple, so the
    stamp misses exactly where it did), and the stamp holding it keeps its
    identity from being reused. `held` is the raw field: anything that is not
    an owner is returned as it is (the caller refuses it at the old point);
    None for no state. One type compare and one field read; no refusal."""
    if held is None or py_type(held) is not lookup_py_type_object[MemberHeldOwner]():
        return held
    return held.downcast_value_ptr[MemberHeldOwner]()[].pins


def ivf_held_export(owner: PythonObject, address: Int, rows: Int, cols: Int) raises:
    """The state's list vectors written to `rows` x `cols` float32 words at
    `address` (NB_QUERY_IVF_EXPORT; the device index's export, GIL HELD as
    every caller held it: the image's registry is serialized by it)."""
    var native = owner.downcast_value_ptr[MemberHeldOwner]()
    var call = member_call_of(native[].plan, native[].state)
    call.params = 0
    call.param_count = 0
    call.block = NB_QUERY_IVF_EXPORT
    call.dst = MemberMatrix(address, rows, cols)
    call.flags = MEMBER_FIT_OPTIONS | MEMBER_FAMILY_QUERY
    _ = member_call(native[].plan.member, MEMBER_OP_PREDICT, call)
    _ = owner  # the owner keeps the state (and its index) alive past the call


def ivf_held_exported(owner: PythonObject, data: PythonObject, address: Int) raises:
    """Record `data` (the list vectors just exported from the owner's state
    into an estimator holding it) beside the owner's key, and pin it. A pair
    already recorded is never rewritten (the owner may be a cross-device
    twin's too: each holder's export keeps its own pair)."""
    var native = owner.downcast_value_ptr[MemberHeldOwner]()
    if len(native[].views) < IVF_HELD_OWNER_WORDS:
        return
    if native[].views[IVF_HELD_QUERY_WORDS] == -1:
        native[].views[IVF_HELD_QUERY_WORDS] = address
        native[].views[IVF_HELD_QUERY_WORDS + 1] = Int(data._obj_ptr)
    else:
        native[].views.append(address)
        native[].views.append(Int(data._obj_ptr))
    # The old pins are read into a local first: the field is never both the destination and an argument of the
    # call that builds its new value (core/decomposition_member.mojo `_fit_pca`, lane TFIX3-B / AUDIT-T3).
    var old_pins = native[].pins.copy()
    native[].pins = Python.tuple(old_pins, data)


def ivf_held_materialize(fields: PythonObject, freeze: Bool, context: PythonObject) raises -> PythonObject:
    """A device index's list vectors made host `list_data_` (the old doors'
    `_ivf_materialize` / `_ivf_snapshot_materialize` / the shard driver's and
    extend's export): one export through the state, `list_data_` set and the
    `_device_list_data` mark dropped, the export recorded beside the owner's
    key. `freeze`: the array is read-only (every caller but the shard driver
    and extend froze it). The new array, or None when the list vectors were
    on the host already. Once per first read of the list vectors."""
    if not py_contains(fields, "_device_list_data"):
        return PythonObject(None)
    var owner = ivf_held_owner(fields)
    if owner is None:
        raise Error("RuntimeError: resident IVF index was released before its list data was read")
    var n = Int(py=fields["n_rows_"])
    var dim = Int(py=fields["n_features_in_"])
    var data = family_array(Python.tuple(n, dim), "<f4", context)
    var address = Int(py=classical_address(data))
    ivf_held_export(owner, address, n, dim)
    if freeze:
        # The resident state keeps this data on the device (hazard class A).
        _ = fitted_freeze(data, context)
    py_setitem(fields, "list_data_", data)
    _ = py_call(fields.pop, "_device_list_data")
    ivf_held_exported(owner, data, address)
    return data


def ivf_held_make(plan: MemberPlan, family: Int, key_word: Int, n_lists: Int, metric: Int, iters: Int, seed: Int,
                  x: Int, n: Int, dim: Int, spans: IvfIndexSpans, on_device: Bool) raises -> Int:
    """NEW + FIT of an IVF state (THE IVF KIND): the resident BUILD of the `n`
    rows at `x` into the four outputs at `spans` (`family` NB_IVF_BUILD), or
    the PREPARE of the five fitted arrays (`x` the list vectors). The GIL as
    the door's `ivf_door_build` / `ivf_door_prepare` held it: kept on a GPU
    image, released on a CPU one. The state is the caller's to keep (or free)."""
    var call = member_new(plan)
    var words: List[Float64] = [Float64(family), Float64(key_word), Float64(n_lists), Float64(metric),
                                Float64(iters), Float64(seed)]
    try:
        call.x = MemberMatrix(x, n, dim)
        call.dst = MemberMatrix(spans.centers, n_lists, dim)
        call.weights = MemberMatrix(spans.center_norms, n_lists, 1)
        call.y = MemberMatrix(spans.offsets, n_lists + 1, 1, MEMBER_I32)
        call.column_index = MemberMatrix(spans.indices, n, 1, MEMBER_I32)
        call.params = Int(words.unsafe_ptr())
        call.param_count = len(words)
        call.flags = MEMBER_FIT_OPTIONS
        if on_device:
            _ = member_call(plan.member, MEMBER_OP_FIT, call)
        else:
            with GILReleased(Python()):
                _ = member_call(plan.member, MEMBER_OP_FIT, call)
    except error:
        member_free(plan, call)
        raise error^
    _ = len(words)  # the member read the option words by address
    return call.state


def ivf_held_keep(plan: MemberPlan, state: Int, scope: PythonObject, pins: PythonObject,
                  keys: List[Int]) raises -> PythonObject:
    """The owner of a fresh IVF state, keyed by `keys` (the query's 15 words;
    no export recorded) and pinning `pins` (the keyed arrays and the images).
    From the call on the owner frees the state; on a refusal here the state
    is freed before the error leaves."""
    if not member_held_type_ready() or len(keys) != IVF_HELD_QUERY_WORDS:
        var call = member_call_of(plan, state)
        member_free(plan, call)
        if len(keys) != IVF_HELD_QUERY_WORDS:
            raise Error("RuntimeError: mojolearn IVFIndex: the resident index key is malformed")
        raise Error("ImportError: mojolearn: the held member state type is not loaded "
            + "(the runtime classical host image registers it)")
    var views = List[Int](capacity=IVF_HELD_OWNER_WORDS)
    for i in range(IVF_HELD_QUERY_WORDS):  # small-loop(the fixed key words)
        views.append(keys[i])
    views.append(-1)
    views.append(-1)
    return PythonObject(alloc=MemberHeldOwner(plan.copy(), state, scope, scope, pins, views^, List[Float64]()))

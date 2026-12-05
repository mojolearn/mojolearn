# SPDX-License-Identifier: Apache-2.0
"""PolynomialFeatures' PUBLIC adapter (lane pyout-w4f-L6, docs/plans/PYTHON_OUT_OF_CORE.md wave 4): fit,
fit_transform and transform as UNPACK -> `member_call` -> PACK over the Prep member kind 4 (core/prep_member.mojo),
the one implementation, on THE VIEW HOLD (bindings/member_held_view_door.mojo; recipe: the lane typed-core-L1 RESULT
"Lifetime scheme v2"). The estimator's door (bindings/prep_stateless_native_door.mojo `_stateless_kinds`) keeps the
public lifecycle around these and decides and computes nothing of its own.

  UNPACK  the image selection of the door (`stateless_entries` on the process's default mode at fit, on
          `numeric_mode_` at transform), X through the door's admission (`xprep_values`), the door's `_fit` checks
          (order, degree: `prep_poly_words`, per fit as the door read them) and its transform refusals in its words
          (not fitted, X's width, the term table against n_output_features_), `order` per transform; the route
          admission on the estimator's FIRST fit only: a refit reuses the held plan (`member_held_route_plan`).
  RUN     one member operation, the GIL released (kind 4 is MEMBER_GIL_DOOR: the door released it around its
          transport): FIT into a NEW state (the term table of X's width, `_poly_terms`), then for fit_transform the
          TRANSFORM on that state (the door's fit_transform was its `_fit` then its `_transform`); TRANSFORM on the held
          state. The output's arena is the door's (`xprep_storage` of its layout, `prep_poly_dst_arena`), handed as
          `dst` under MEMBER_DST_ARENA: the member runs in it and copies nothing; order='F' is MEMBER_DST_F_ORDER (the
          door's transpose stage, a large block through the image's output region into the door's output store).
  PACK    the door's `_fit` attributes in its order: `_poly_index`, `_poly_start` (VIEWS of the state's blocks
          POLY_INDEX / POLY_START), `n_output_features_`, `powers_` (int64, from the term table by the door's
          `_poly_powers`), `n_features_in_`, `numeric_mode_`; the output as the door built it (`_take_f` for 'F',
          `xprep_take` at the layout's output word for 'C', the door's empty blocks for no output words).

THE BLOCK LIST of PolynomialFeatures: `_poly_index` -> POLY_INDEX (float32 words, at least one), `_poly_start` ->
POLY_START (n_output_features_ + 1), SCALARS [n_features_in_, n_output_features_] (words, compared: the door's
transform read them per call). `powers_` is not read by any operation (the door's transform never read it). A MISS
(no owner: unpickle, clone, copy; a replaced term table or a changed width) imports the fields once
(`prep_poly_state`), holds them and re-points `_poly_index` / `_poly_start` to the new views. Without the owner type
loaded (`member_held_type_ready` False) the fit's term table is copied out and each transform imports once and frees
(the meta callers' loose rule).

SERIAL BY NATURE: one public operation's UNPACK and PACK; the member's program runs X's words on the image.
"""
from std.memory import unsafe_memcpy
from std.python import Python, PythonObject
from bindings.py_balanced import py_item, py_call, py_type, py_setitem, py_contains, py_fields
from bindings.py_scalars import builtin_types
from bindings.member_owner_unpack import MemberOwner
from bindings.member_held_owner_unpack import member_held_type_ready
from bindings.member_held_view_door import (
    member_held_object_keep, member_held_view_identify, member_held_object_view, member_held_key,
    member_held_route_plan,
)
from bindings.member_view_array_pack import member_view_array
from bindings.prep_stateless_route_unpack import stateless_entries, stateless_caps
from bindings.prep_stateless_words_unpack import _take_f
from bindings.x_prep_native_owner_door import xprep_take
from bindings.classical_arrays_door import classical_address, classical_typed, classical_wrap_array
from providers.python.member_held_field_unpack import held_field_address
from core.hostptr import f32_ptr
from providers.python.member_prep_route_unpack import prep_member_resolve
from core.member_abi import (
    MemberPlan, MemberCall, member_call, member_call_of, member_new, member_free,
    MEMBER_OP_FIT, MEMBER_OP_TRANSFORM, MEMBER_OP_EXPORT, MEMBER_BLOCK_SCALARS, MEMBER_DST_F_ORDER,
)
from core.member_families import MEMBER_FAMILY_PREP
from core.prep_member import (
    PREP_KIND_POLYNOMIAL, PREP_POLY_PARAM_COUNT, PREP_BLOCK_POLY_INDEX, PREP_BLOCK_POLY_START, prep_poly_dst_arena,
)
from x_prep.prep_stateless_native_run import I64P, _poly_powers
from providers.python.member_prep_route_unpack import prep_route_admit, prep_poly_words, prep_poly_state
from providers.python.prep_binarizer_public_door import (
    _BinarizerX, _binarizer_x, prep_stateless_member_call, prep_stateless_dst,
)


def _plan(model: PythonObject, fields: PythonObject, entries: PythonObject, run: PythonObject,
    serving: Bool) raises -> MemberPlan:
    """The member plan of this estimator's route: the one its held state was made with on this image selection and
    context (a refit resolves nothing; the parameter words are read again with the door's checks, as the door's
    `_fit` read them per fit), else admitted and resolved ONCE here. A serving admission (a transform's miss) reads
    no parameter word: the door's transform never checked order or degree, and the held state carries the table."""
    var prior = member_held_route_plan(model, entries, run)
    if prior.published:
        var plan = MemberPlan()
        swap(plan, prior.plan)  # moved out of the view: no second copy (SHR-B)
        if not serving:
            plan.params = prep_poly_words(fields, run)
        return plan^
    var owner = MemberOwner()
    owner.serving = serving
    owner.plan.family = MEMBER_FAMILY_PREP
    owner.plan.kind = PREP_KIND_POLYNOMIAL
    var words = List[Float64](length=PREP_POLY_PARAM_COUNT, fill=0.0)
    words[0] = Float64(PREP_KIND_POLYNOMIAL)
    if not serving:
        words = prep_poly_words(fields, run)
    prep_route_admit(model, entries, run, owner, stateless_caps(model, entries), False)
    owner.plan.params = words^
    owner.plan.member = prep_member_resolve(MEMBER_FAMILY_PREP, owner.plan.route)
    owner.published = True
    return owner.plan.copy()


struct _PolyTable(Copyable, Movable):
    """The fitted term table's shape of one PACK: X's width, n_output_features_, and the two blocks' word counts."""
    var d: Int
    var nout: Int
    var index_words: Int
    var start_words: Int

    def __init__(out self, d: Int, nout: Int, index_words: Int, start_words: Int):
        self.d = d
        self.nout = nout
        self.index_words = index_words
        self.start_words = start_words


def _copy_words(address: Int, count: Int, run: PythonObject) raises -> PythonObject:
    # The loose rule's PACK (no owner type): the door's own float32 array of the words (`_words`), one copy.
    var out = classical_typed(Python.tuple(count), "<f4", run["output_context"])
    unsafe_memcpy(dest=f32_ptr(Int(py=classical_address(out))), src=f32_ptr(address), count=count)
    _ = out  # keep the Python object alive through the copy above
    return out


def _pack(model: PythonObject, fields: PythonObject, entries: PythonObject, run: PythonObject, plan: MemberPlan,
    state: Int, mode: PythonObject, fit: Bool, mut keeper: PythonObject) raises -> _PolyTable:
    """PACK AS VIEWS: hand `state` to the estimator's held owner (one record write) and point `_poly_index` and
    `_poly_start` at views of its blocks; `fit`: also the door's other `_fit` attributes, in its order. Without the
    owner type the blocks are copied out and the caller frees `state`. On a failed EXPORT `state` is freed here.
    `keeper` receives the owner (THE SAFETY RULES 1, wave 7 round 3, R3-PREP: the caller's run on `state` names it
    after its window; the record and the re-pointed fields alone may be replaced by another thread meanwhile)."""
    var call = MemberCall(plan.route, state)
    var d = 0
    var nout = 0
    var index_address = 0
    var index_words = 0
    var start_address = 0
    var start_words = 0
    var output_context = PythonObject(None)
    try:
        call.block = MEMBER_BLOCK_SCALARS
        call.flags = 0
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        var scalars = MutPointer[Float64, MutUntrackedOrigin](unsafe_from_address=call.dst.data)
        d = Int(scalars[0])
        nout = Int(scalars[1])
        call.block = PREP_BLOCK_POLY_INDEX
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        index_address = call.dst.data
        index_words = call.dst.rows * call.dst.cols
        call.block = PREP_BLOCK_POLY_START
        _ = member_call(plan.member, MEMBER_OP_EXPORT, call)
        start_address = call.dst.data
        start_words = call.dst.rows * call.dst.cols
        output_context = py_item(run, "output_context")  # before the keep (THE SAFETY RULES 4)
    except error:
        member_free(plan, call)
        raise error^
    var index_array = PythonObject(None)
    var start_array = PythonObject(None)
    if member_held_type_ready():
        # THE OBJECT FORM (wave 6): keys `_poly_index` and `_poly_start` as (block address, the published view).
        var words: List[Float64] = [Float64(d), Float64(nout)]
        var owner = member_held_object_keep(model, entries, run, entries, plan, state, words^)
        keeper = owner
        index_array = member_view_array(owner, index_address, index_words, 0, "<f4", output_context)
        start_array = member_view_array(owner, start_address, start_words, 0, "<f4", output_context)
        var keys = List[Int](capacity=4)
        member_held_key(keys, index_array, index_address)
        member_held_key(keys, start_array, start_address)
        member_held_view_identify(owner, keys, List[Int]())
    else:
        index_array = _copy_words(index_address, index_words, run)
        start_array = _copy_words(start_address, start_words, run)
    py_setitem(fields, "_poly_index", index_array)
    py_setitem(fields, "_poly_start", start_array)
    if fit:
        # powers_ from the term table, as the door's `_fit` (`_poly_powers` over its index and start words).
        var index = List[Int](capacity=index_words)
        var start = List[Int](capacity=start_words)
        var ip = f32_ptr(index_address)
        var sp = f32_ptr(start_address)
        for i in range(index_words):  # driver-loop: over polynomial term table words (feature metadata)
            index.append(Int(ip[i]))
        for i in range(start_words):  # driver-loop: over polynomial term starts (feature metadata)
            start.append(Int(sp[i]))
        var powers = classical_typed(Python.tuple(max(nout, 1), d), "<i8", output_context)
        _poly_powers(I64P(unsafe_from_address=Int(py=classical_address(powers))), d, nout, index, start)
        _ = powers  # keep the Python object alive through the native call above
        py_setitem(fields, "n_output_features_", nout)
        py_setitem(fields, "powers_", powers)
        py_setitem(fields, "n_features_in_", d)
        py_setitem(fields, "numeric_mode_", mode)
    return _PolyTable(d, nout, index_words, start_words)


def _apply(plan: MemberPlan, state: Int, x: _BinarizerX, table: _PolyTable, fortran: Bool,
    run: PythonObject) raises -> PythonObject:
    """RUN of the door's `_transform` on `state` in the door's arena, then its output PACK."""
    var layout = prep_poly_dst_arena(x.rows, x.cols, table.index_words, table.start_words, fortran, plan.route.flags)
    var call = member_call_of(plan, state)
    if fortran:
        call.flags |= MEMBER_DST_F_ORDER
    var dst = prep_stateless_dst(call, layout, x.rows, table.nout, run)
    prep_stateless_member_call(plan, call, MEMBER_OP_TRANSFORM, x.x, x.row_index, x.record[1], run)
    var words = x.rows * table.nout
    var result = PythonObject(None)
    if fortran and words > 0:
        # The door's `_take_f` of the transposed block (its arena, or its output store: `layout.out` 0).
        result = _take_f(dst[0], layout.out, x.rows, table.nout, run)
    elif fortran:
        # an empty block
        result = classical_wrap_array(py_call(run["array_type"], "f"), Python.tuple(x.rows, table.nout), "<f4", "F",
                                      run["output_context"])
    elif words == 0:
        result = classical_wrap_array(py_call(run["array_type"], "f"), Python.tuple(x.rows, table.nout), "<f4", "C",
                                      run["output_context"])
    else:
        result = xprep_take(dst[0], layout.out, x.rows, table.nout, run["output_context"])
    _ = dst
    return result


def poly_public_fit(model: PythonObject, source: PythonObject, run: PythonObject, project: Bool) raises -> PythonObject:
    """fit (`project` False: returns `model`) or fit_transform (returns the expanded training rows) of the public
    PolynomialFeatures `model` on its route context `run`."""
    var fields = py_fields(model)
    # UNPACK, in the door's order: the selection on the default mode, X, then the `_fit` checks (in `_plan`).
    var mode = run["backend_fields"]["_DEFAULT_MODE"]
    var entries = stateless_entries(model, mode, run)
    var x = _binarizer_x(source, entries, run)
    var plan = _plan(model, fields, entries, run, False)
    var call = member_new(plan)
    try:
        # RUN: the term table of X's width.
        prep_stateless_member_call(plan, call, MEMBER_OP_FIT, x.x, x.row_index, x.record[1], run)
    except error:
        member_free(plan, call)
        raise error^
    var loose = not member_held_type_ready()
    var state = call.state
    var keeper = PythonObject(None)
    var output = PythonObject(None)
    try:
        # PACK, in the door's `_fit` order (inside the try: a raise of the copying PACK frees the loose state).
        var table = _pack(model, fields, entries, run, plan, state, mode, True, keeper)
        if project:
            # The door's fit_transform: its `_transform` on the X converted for the fit, `order` read from the
            # estimator then.
            output = _apply(plan, state, x, table, String(fields["order"]) == "F", run)
    finally:
        if loose:
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper  # THE SAFETY RULES 1: the owner of the state the fit_transform ran on
    _ = x^
    _ = entries
    if project:
        return output
    return model


def poly_public_transform(model: PythonObject, source: PythonObject, run: PythonObject) raises -> PythonObject:
    """transform of the public PolynomialFeatures `model` on its route context `run`, with the door's refusals in
    its words and order."""
    var fields = py_fields(model)
    if not py_contains(fields, "n_features_in_"):
        raise Error("RuntimeError: mojolearn: this " + String(py_type(model).__name__) + " instance is not fitted yet")
    # UNPACK: the fitted mode's image (X is admitted on it), X, the door's width check, its term table reads.
    var mode = fields["numeric_mode_"]
    var entries = stateless_entries(model, mode, run)
    var x = _binarizer_x(source, entries, run)
    var fitted = fields["n_features_in_"]
    var bt = builtin_types()
    if py_type(fitted) is not bt[].t_int or Int(py=fitted) != x.cols:
        raise Error("mojolearn: X has " + String(x.cols) + " features, " + String(py_type(model).__name__) + " was fitted with "
                    + String(py_call(bt[].t_str, fitted)))
    var index = fields["_poly_index"]
    var start = fields["_poly_start"]
    var nout = Int(py=fields["n_output_features_"])
    var start_words = Int(py=start.size)
    if start_words != nout + 1:
        raise Error("RuntimeError: PolynomialFeatures term table does not match n_output_features_")
    var table = _PolyTable(x.cols, nout, Int(py=index.size), start_words)
    var fortran = String(fields["order"]) == "F"
    var keys = List[Int](capacity=4)
    member_held_key(keys, index, held_field_address(index))
    member_held_key(keys, start, held_field_address(start))
    var words: List[Float64] = [Float64(x.cols), Float64(nout)]
    var held = member_held_object_view(model, entries, run, keys, words)
    _ = index
    _ = start
    var plan = MemberPlan()
    swap(plan, held.plan)  # moved out of the view: no second copy (SHR-B)
    var state = held.state
    var keeper = held.keeper
    var loose = False
    if not held.published:
        # A MISS: a serving admission on the fitted mode's image, the fields imported ONCE, then held and the term
        # table re-pointed at the new state's views.
        plan = _plan(model, fields, entries, run, True)
        state = prep_poly_state(fields, run, plan)
        if member_held_type_ready():
            table = _pack(model, fields, entries, run, plan, state, PythonObject(None), False, keeper)
        else:
            loose = True
    var output = PythonObject(None)
    try:
        output = _apply(plan, state, x, table, fortran, run)
    finally:
        if loose:
            var free_call = MemberCall(plan.route, state)
            member_free(plan, free_call)
    _ = keeper
    _ = x^
    _ = entries
    return output

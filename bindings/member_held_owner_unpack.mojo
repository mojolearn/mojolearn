# SPDX-License-Identifier: Apache-2.0
"""The ONE held fitted member state of a fitted estimator: the native owner
type and its registration (bindings/member_held_door.mojo holds the calls).

A predict-side caller (a meta-estimator's predict, bagging / AdaBoost predict,
an explainer) needs the FITTED state of a member estimator as a member handle
(core/member_abi.mojo). Importing the fitted attributes into a new state at
every public call is a copy of the fitted state per call. Instead the
estimator keeps one `MemberHeldOwner` in its native record table
(bindings/py_model_records.mojo, the table that keeps its device route): the
typed plan, the state handle, the generation word of the estimator the state
was imported from, and the pins that keep the member's images loaded.

Lifetime: the record table releases the owner when the estimator dies (its
weak reference's finalizer) or when a newer owner replaces it; `__del__`
frees the member state. A public operation that reads the owner keeps the
Python object named until its RUN has joined, so a refit on another thread
releases the old state only after the operations in flight on it return.

The type is registered ONCE, by the runtime classical host (the module that
owns the device route owner type); every other image allocates and downcasts
through the registered type and registers nothing.

SERIAL BY NATURE: one type registration per process.
"""
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder, lookup_py_type_object
from bindings.py_type_registry import py_type_absent, py_type_attach
from core.member_abi import MemberPlan, MemberCall, member_free
from bindings.native_owner_registry_unpack import register_native_owner_type

#: The record name under `RECORDS_PREPARED` (one per estimator).
comptime MEMBER_HELD_SLOT = "member_held_state_v1"


struct MemberHeldOwner(Movable, Writable):
    """One fitted member state and what it was made for."""
    var plan: MemberPlan
    var state: Int
    # The estimator's generation word when the state was imported (or
    # adopted at fit): any later change of its instance dictionary, its
    # `__dict__` object or its class is another word.
    var generation: Int
    # The import-time class plan and the family context the state was
    # admitted with. Held, so their addresses stay theirs; a hit compares
    # identities only.
    var plan_key: PythonObject
    var context: PythonObject
    # What keeps the member's images loaded (the admission's pins). Never the
    # estimator itself: a record must not retain its owner.
    var pins: PythonObject
    # THE VIEW HOLD (bindings/member_held_door.mojo `member_held_view`; every
    # Python version): the data address of every fitted block the estimator's
    # public attributes must still be (at fit: the state's own EXPORT views,
    # which ARE the public arrays; after an import: the fields' buffers the
    # state was imported from), and the fitted scalar attributes as Float64
    # words. A hit is one compare per entry. Empty for a generation hold.
    # THE OBJECT FORM (lane HK, wave 5; member_held_view_door.mojo "THE
    # OBJECT KEY") keeps here [key count, (address, identity) pairs..., extra
    # pairs...]; the same field, so the layout of this type is unchanged.
    var views: List[Int]
    var words: List[Float64]

    def __init__(out self, var plan: MemberPlan, state: Int, generation: Int, plan_key: PythonObject,
        context: PythonObject, pins: PythonObject):
        self.plan = plan^
        self.state = state
        self.generation = generation
        self.plan_key = plan_key
        self.context = context
        self.pins = pins
        self.views = List[Int]()
        self.words = List[Float64]()

    def __init__(out self, var plan: MemberPlan, state: Int, plan_key: PythonObject, context: PythonObject,
        pins: PythonObject, var views: List[Int], var words: List[Float64]):
        """THE VIEW HOLD's owner: no generation word (0), the blocks and
        scalars instead. The public fitted arrays of a fit are views of this
        state's blocks and pin this object (their `_pin`), so the state lives
        as long as the estimator's record or any of those arrays does."""
        self.plan = plan^
        self.state = state
        self.generation = 0
        self.plan_key = plan_key
        self.context = context
        self.pins = pins
        self.views = views^
        self.words = words^

    def __del__(deinit self):
        # The images are pinned until the fields below are released, so the
        # member's entry is still loaded for this FREE. Never raises.
        if self.state != 0:
            var call = MemberCall(self.plan.route, self.state)
            member_free(self.plan, call)
        _ = self.pins
        _ = self.context
        _ = self.plan_key

    def write_to(self, mut writer: Some[Writer]):
        writer.write("MemberHeldOwner(family=", self.plan.family, ", kind=", self.plan.kind, ")")

    def write_repr_to(self, mut writer: Some[Writer]):
        self.write_to(writer)


def register_member_held_owner(mut module: PythonModuleBuilder) raises:
    """Module setup of the ONE registering image (before `finalize()`)."""
    var existing = PythonObject(None)
    try:
        existing = lookup_py_type_object[MemberHeldOwner]()
    except error:
        if not py_type_absent(error):
            raise error
        _ = module.add_type[MemberHeldOwner]("_MemberHeldOwner")
        return
    py_type_attach(module.module, "_MemberHeldOwner", existing)


def member_held_owner_pins(value: Int, index: Int) abi("C") -> Int:
    """The native owner inspector of `MemberHeldOwner`
    (bindings/native_owner_registry_unpack.mojo `NativeOwnerPins`), so a
    reinitialization that drops a public fitted VIEW (its `_pin` is this
    owner: bindings/member_view_array_pack.mojo) admits the owner like the
    other registered native owners (bindings/native_owner_lifetime_door.mojo
    `native_release_admit`; lane RL, wave 6: before it, set_params and every
    refit of a model whose fitted arrays are views were refused there).

    It reports NO retained Python owner (request -1 returns 0), because the
    reset that reaches it through a view cannot run Python code by dropping it:
      * its own release is native: `__del__` frees the member state through
        the member's FREE entry (Python-free), and only when the LAST
        reference goes, so a reset never frees a state another public view
        or the estimator's record still pins (THE VIEW HOLD: the owner frees
        the state, never the caller; the walk itself releases nothing);
      * every reset releases the held record only AFTER its field admission
        and dictionary reset (bindings/full_reset_params_native_door.mojo
        `member_records_drop` after `_reset` / `_linear_set` / ...;
        providers/python/linear_metadata_boundary_door.mojo
        `member_held_drop` after `PyDict_Clear`; a refit's `records_put` after
        its `classical_fit_replacements_admit`), so while the fields are
        dropped the model's own owner is still held by its record;
      * what the owner retains (`plan_key`, `context`, `pins`) is released by
        the record table on every refit (`records_put`), set_params
        (`records_drop`) and model death (the native death callback) with no
        admission at all: the estimator's route owner, the import-time family
        context, the images' modules and entry tables (held by `sys.modules`
        and the bindings), and the fit buffers a kind borrows, which the
        families also publish as fitted fields (e.g. GaussianProcess
        `X_train_`, providers/python/gpc_member_public_door.mojo:297-299), so
        the reset admits those as the fields they are. Reporting them here
        would walk the route owner's estimator class and the whole family
        context on every drop of every view and refuse them (a class is not a
        releasable owner), which is the defect this inspector removes.
    A null owner is refused (-1), as the other inspectors do."""
    if value == 0 or index != -1:
        return -1
    return 0


def register_member_held_owner_identity(published: PythonObject) raises:
    """After `PythonModuleBuilder.finalize()` of the ONE registering image
    (Mojo 1.2 creates the type object in finalize(); see
    bindings/native_owner_registry_unpack.mojo): the exact owner identity and
    its inspector, so `native_release_admit` admits it by its registered type."""
    register_native_owner_type[MemberHeldOwner](published, member_held_owner_pins)


def member_held_type_ready() -> Bool:
    """True when the owner type exists in this interpreter (the registering
    image is loaded). False: nothing can be held and a caller's state is its
    own to free."""
    try:
        _ = lookup_py_type_object[MemberHeldOwner]()
        return True
    except:
        return False

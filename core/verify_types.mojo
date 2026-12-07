# SPDX-License-Identifier: Apache-2.0
"""THE CORE VERIFY'S WORDS AND RECORDS (lane CORE-VERIFY, 2026-12-06): the constants the C header mirrors
(capi/mojolearn_core.h MOJOLEARN_VERIFY_*, checked by tools/ops/check_capi_header.py) and the records of the generated
table core/verify_table.mojo (tools/ops/gen_verify_table.py), read by core/core_verify.mojo. No state, no Python.
"""
from core.member_schema_types import SchemaValue

#: `mojolearn_verify_run`'s lane word for every lane
comptime VERIFY_ALL = -1
#: a flag of `mojolearn_verify_run`: the lane's first input word is changed by one unit in its last place (its raw
#: little-endian word + 1: one ULP of a float, one of an integer) and the lane is expected to report DIFFERS
comptime VERIFY_FLAG_TAMPER = 1
#: a lane's kind
comptime VERIFY_KIND_ESTIMATOR = 0
comptime VERIFY_KIND_FUNCTION = 1
#: a lane's outcome
comptime VERIFY_OUTCOME_MATCHED = 0        # its digest equals the recorded reference
comptime VERIFY_OUTCOME_DIFFERS = 1        # its digest differs from the recorded reference (a FAIL)
comptime VERIFY_OUTCOME_OWED = 2           # no reference recorded yet: never a pass (its digest is reported)
comptime VERIFY_OUTCOME_REFUSED = 3        # the lane did not run to a digest: its refusal in `text` (a FAIL)
comptime VERIFY_OUTCOME_NOT_ON_COLUMN = 4  # the estimator / function has kernels on a GPU column only, and this is the CPU

#: how a lane's fixture is handed to its fit (tools/ops/gen_member_schema.py FIT_FORMS; capi/tests/conformance.h
#: MOJOLEARN_CONFORMANCE_FIT_*; capi/tests/capi_smoke.c `case_fit_of` reads the same words)
comptime VERIFY_FIT_XY = 0
comptime VERIFY_FIT_Y_ONLY = 1
comptime VERIFY_FIT_LABEL_COUNTS = 2
comptime VERIFY_FIT_Y_COLUMN = 3
comptime VERIFY_FIT_Y_PAIRS = 4
comptime VERIFY_FIT_EPOCHS = 5

#: what a lane's CALL reads of its fixture (lane VERIFY-COVER; tools/ops/gen_verify_table.py CALL_INPUTS): nothing (an
#: X-less method: a random stream's draws), X, or X and the float y (a stratified splitter's labels)
comptime VERIFY_INPUT_NONE = 0
comptime VERIFY_INPUT_X = 1
comptime VERIFY_INPUT_XY = 2


struct VerifyRef(Copyable, Movable):
    """One ESTIMATOR / ESTIMATOR_LIST value of a lane's construction (lane VERIFY-COVER): parameter `param` names the
    states made earlier by the lane (`makes`: their indexes in `VerifyLane.makes`, in order), one handle (`is_list`
    False) or a list of them (`names` the (name, estimator) pairs' names; empty: an unnamed list). Resolved into the
    value the C library decodes from MOJOLEARN_VALUE_ESTIMATOR / _LIST (core/core_verify.mojo `_ref_value`)."""
    var param: String
    var is_list: Bool
    var makes: List[Int]
    var names: List[String]

    def __init__(out self, var param: String, is_list: Bool, var makes: List[Int], var names: List[String]):
        self.param = param^
        self.is_list = is_list
        self.makes = makes^
        self.names = names^


struct VerifyMake(Copyable, Movable):
    """A state a lane makes BEFORE its own (lane VERIFY-COVER): a nested estimator of a meta-estimator, a
    specification handed to the estimator that reads it (a GP kernel to GaussianProcessRegressor, a family to GEE, a
    model to a sampler): made by name with its values and its own references to earlier makes."""
    var estimator: String
    var keys: List[String]
    var values: List[SchemaValue]
    var refs: List[VerifyRef]
    # lane p1b2 (2026-12-07): the make is FITTED before the states that reference it are made (a holder's or a
    # function's estimator must be fitted: ParallelQueries, ReferenceShardedNeighbors, DistributedIVFIndex,
    # ParallelForestPredictor, the prediction functions of the parallel modules): an estimator lane fits it on the
    # lane's fixture as the C smoke fits a conformance case; a function lane on its arrays "X" and "y"
    var fit: Bool
    # its own fit arrays ("X", "y": the estimator-case form's `prefit`); none: a function lane's own X and y
    var fit_arrays: List[VerifyArray]

    def __init__(out self, var estimator: String):
        self.estimator = estimator^
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.refs = List[VerifyRef]()
        self.fit = False
        self.fit_arrays = List[VerifyArray]()


struct VerifyGrid(Copyable, Movable):
    """One param_grid / param_distributions entry of a lane's search (lane VERIFY-COVER): dict `which` (its index in a
    list of dicts), key `key`, its candidate values; given to the state as mojolearn_estimator_grid gives it
    (core/member_host_door.mojo `member_host_grid`) before the fit or the call."""
    var which: Int
    var key: String
    var values: List[SchemaValue]

    def __init__(out self, which: Int, var key: String):
        self.which = which
        self.key = key^
        self.values = List[SchemaValue]()


struct VerifyArray(Copyable, Movable):
    """One array argument of a function lane: `key`, its dtype (MEMBER_* / RESULT_DTYPE_TEXT), its extents (`shape`:
    the rank is its length, as the C function smoke ranks it) and its little-endian row-major bytes (TEXT: the values,
    each NUL-ended)."""
    var key: String
    var dtype: Int
    var shape: List[Int64]
    var bytes: List[UInt8]

    def __init__(out self, var key: String, dtype: Int, var shape: List[Int64], var bytes: List[UInt8]):
        self.key = key^
        self.dtype = dtype
        self.shape = shape^
        self.bytes = bytes^


struct VerifyLane(Movable):
    """One lane: its name (the estimator's class name, or the function's path), kind, recorded reference digest ("":
    OWED), whether its kernels exist on a GPU column only, and its inputs. An estimator lane: its fixture, fit form,
    whether a partial fit runs first, its construct values and fit keywords (the conformance case's). A function lane:
    its named values (`keys` / `values`) and its arrays.
    Lane VERIFY-COVER: an estimator lane may make, fit and digest ANOTHER schema estimator than its name (`estimator`:
    a specification's lane is the estimator that reads it, made with the specification's handle), make other states
    first (`makes`, handed over through `refs`), give a search its grid (`grid`), fit through a FIT method of another
    name (`fit_method`: ParticleFilter's filter; "" no fit: a splitter, a copula), and digest the outputs of one method
    call (`call_method`, its keywords and what it reads of the fixture) instead of the fitted state."""
    var name: String
    var kind: Int
    var expected: String
    var gpu_only: Bool
    var fixture: Int
    var fit_form: Int
    var before_fit: Bool
    var keys: List[String]
    var values: List[SchemaValue]
    var fit_keys: List[String]
    var fit_values: List[SchemaValue]
    var arrays: List[VerifyArray]
    var estimator: String       # "" the lane's name
    var fit_method: String
    var makes: List[VerifyMake]
    var refs: List[VerifyRef]
    var grid: List[VerifyGrid]
    var call_method: String
    var call_input: Int
    var call_keys: List[String]
    var call_values: List[SchemaValue]

    def __init__(out self, var name: String, kind: Int, var expected: String, gpu_only: Bool):
        self.name = name^
        self.estimator = String("")  # "": the lane's own name (no copy per lane)
        self.kind = kind
        self.expected = expected^
        self.gpu_only = gpu_only
        self.fixture = 0
        self.fit_form = VERIFY_FIT_XY
        self.before_fit = False
        self.keys = List[String]()
        self.values = List[SchemaValue]()
        self.fit_keys = List[String]()
        self.fit_values = List[SchemaValue]()
        self.arrays = List[VerifyArray]()
        self.fit_method = String("fit")
        self.makes = List[VerifyMake]()
        self.refs = List[VerifyRef]()
        self.grid = List[VerifyGrid]()
        self.call_method = String("")
        self.call_input = VERIFY_INPUT_NONE
        self.call_keys = List[String]()
        self.call_values = List[SchemaValue]()

    def builds(self) -> Bool:
        """The lane makes other states first, or hands its state a grid (run serially: module note of
        core/core_verify.mojo, PARALLEL PLAN)."""
        return len(self.makes) > 0 or len(self.refs) > 0 or len(self.grid) > 0


struct VerifyFixture(Movable):
    """One conformance fixture (tools/ops/gen_member_schema.py `fixtures()`): row-major float32 X, float32 y, int32 class
    codes and their count."""
    var name: String
    var rows: Int
    var cols: Int
    var x: List[Float32]
    var y: List[Float32]
    var codes: List[Int32]
    var classes: Int

    def __init__(out self, var name: String, rows: Int, cols: Int, var x: List[Float32], var y: List[Float32],
                 var codes: List[Int32], classes: Int):
        self.name = name^
        self.rows = rows
        self.cols = cols
        self.x = x^
        self.y = y^
        self.codes = codes^
        self.classes = classes


@always_inline
def _nibble(c: UInt8) -> UInt8:
    """One lowercase or uppercase hex digit's value (the generator writes lowercase)."""
    if c >= 97:
        return c - 87
    if c >= 65:
        return c - 55
    return c - 48


def verify_hex_bytes(text: String) -> List[UInt8]:
    """The bytes of a hex text (two digits a byte): a function lane's array as the generator writes it. Once per
    lane run, a few kilobytes at most."""
    var raw = text.as_bytes()
    var n = len(raw) // 2
    var out = List[UInt8](length=n, fill=UInt8(0))
    for i in range(n):  # small-loop(the bytes of one lane array, once per lane run)
        out[i] = (_nibble(raw[2 * i]) << 4) | _nibble(raw[2 * i + 1])
    return out^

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
    its named values (`keys` / `values`) and its arrays."""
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

    def __init__(out self, var name: String, kind: Int, var expected: String, gpu_only: Bool):
        self.name = name^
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

/-
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

THE LEAN 4 RUNTIME OF MOJOLEARN (lane lean4, 2026-12-07): the hand-written part of the adapter. It declares the values
and arrays that cross to the core, the `Estimator` handle, and the calls of the one C file (lean/c/mojolearn_lean.c,
`@[extern]`), which loads `libmojolearn_core` and calls the core's C interface (capi/mojolearn_core.h). Everything
estimator-specific (the parameter structures, the methods, the attributes, the functions, the constants, the verify)
is GENERATED into lean/Mojolearn/Generated/ from capi/mojolearn_api.json by
tools/ops/adapter_templates/lean_template.py.

An adapter computes nothing: this file lays values out and reads answers. The layouts the C file reads are fixed here
(constructor order, field order): change one only together with the C file.
-/
namespace Mojolearn

/-- The element type of an `NDArray`, in the order the C file maps to the core's dtype codes (do not reorder). -/
inductive DType where
  | f32 | f64 | i32 | i64 | u8 | text | f16 | bf16 | u32 | i8 | c64 | c128 | bool | i16 | u16 | u64 | datetimeNs
  -- (lane w20-forms, found by the light tier: int64 ticks of a unit, MOJOLEARN_DTYPE_DATETIME 20 / _TIMEDELTA 23, a
  -- resample's fields; an answer holding one failed the whole call)
  | datetime | timedelta
  deriving Repr, BEq, DecidableEq, Inhabited

namespace DType

/-- The bytes of one element (`text`: one byte of the NUL-separated values). -/
def size : DType → Nat
  | .f32 => 4 | .f64 => 8 | .i32 => 4 | .i64 => 8 | .u8 => 1 | .text => 1 | .f16 => 2 | .bf16 => 2 | .u32 => 4
  | .i8 => 1 | .c64 => 8 | .c128 => 16 | .bool => 1 | .i16 => 2 | .u16 => 2 | .u64 => 8 | .datetimeNs => 8
  | .datetime => 8 | .timedelta => 8

/-- The dtype's name in the manifest's words ("F32", "I64", ...). -/
def name : DType → String
  | .f32 => "F32" | .f64 => "F64" | .i32 => "I32" | .i64 => "I64" | .u8 => "U8" | .text => "TEXT" | .f16 => "F16"
  | .bf16 => "BF16" | .u32 => "U32" | .i8 => "I8" | .c64 => "C64" | .c128 => "C128" | .bool => "BOOL"
  | .i16 => "I16" | .u16 => "U16" | .u64 => "U64" | .datetimeNs => "DATETIME_NS" | .datetime => "DATETIME"
  | .timedelta => "TIMEDELTA"

end DType

/-- A state of the core (an estimator, a specification, a splitter...): an opaque handle the core owns, freed exactly
once when the Lean object is dropped. -/
opaque EstimatorPointed : NonemptyType
/-- A state of the core (see `EstimatorPointed`). -/
def Estimator : Type := EstimatorPointed.type
instance : Nonempty Estimator := EstimatorPointed.property

/-- Lane w687 (ABI 17): the owner of one DLPack tensor (a `DLManagedTensor *`, or a `DLManagedTensorVersioned *`) a
C producer made; Lean has no GPU array type, so its address is the form. Its finalizer calls the tensor's deleter
exactly once (`DLPackTensor.free` first, or `DLPackTensor.release` to hand it to another consumer). -/
opaque DLPackTensorPointed : NonemptyType
def DLPackTensor : Type := DLPackTensorPointed.type
instance : Nonempty DLPackTensor := DLPackTensorPointed.property

/-- A value that goes with an object's array (`Buffer.held`): a path's interpolation. -/
inductive HeldWord where
  | flag (v : Bool)
  | count (v : Int64)
  | word (v : String)
  deriving Inhabited

/-- The storage of an `NDArray`: bytes, or (float64) a `FloatArray`. Both are Lean's unboxed scalar arrays, which the
core reads and writes in place. `sparse` is a sparse matrix's parts (`NDArray.csr`, `.csc`, `.coo`): its stored values
(none: every stored value is 1, a pattern matrix), its minor indices and its pointers (CSR / CSC offsets, COO row
indices), with the layout (1 CSR, 2 CSC, 3 COO), the flags (1 indices count from 1, 2 canonical) and the two index
types. `table` is THE TABLE X (`Table.toNDArray`, lane forms-c): its columns, each a `column`: its values' buffer and
dtype (numbers, or a categorical's codes), its texts (a text column's values, `none` missing; a categorical's
categories), its kind (1 numbers, 2 texts, 5 codes: capi/mojolearn_core.h MOJOLEARN_COLUMN_*) and flags (1: codes
counting from 1). The C file reads this layout: do not reorder the constructors or the fields. -/
inductive Buffer where
  | bytes (b : ByteArray)
  | floats (f : FloatArray)
  | sparse (data : Option Buffer) (indices pointers : Buffer) (layout flags : UInt8) (indexType pointerType : DType)
  | table (columns : Array Buffer)
  | column (data : Buffer) (texts : Array (Option String)) (kind flags : UInt8) (dtype : DType)
  /-- Lane w687: a DLPack tensor given as itself (`NDArray.ofDLPack`); `out` marks a run's own output. -/
  | dlpack (tensor : DLPackTensor) (out : Bool)
  /-- Lane w885: a tensor of the `Session` `owner` (`parts` its id), or a sparse matrix whose parts are (`format` "csr",
  "csc", "coo"; `parts` data, indices, indptr and, unless the shape is the array's own, shape). It holds no value: a
  function given one runs in that session (`Runtime.function`). The C file reads the constructor's index: a new
  constructor goes after it. -/
  | session (owner : Estimator) (format : String) (parts : Array Int64)
  /-- Lane w1325: an object given where a function takes one of its arrays (`NDArray.withHeld`): that array's storage, and
  the further arguments that go with it by their names (a control path's knots, each with its shape, type and unit, and its
  interpolation). `Runtime.function` gives them to the call. After `session`: the C file reads this index too. -/
  | held (array : Buffer) (arrays : Array (String × Buffer × Array Nat × DType × Int64)) (values : Array (String × HeldWord))
  deriving Inhabited

/-- A dense, row-major array: its storage, its extents (axis 0 first) and its element type. Float32, int32, int64 and
the other fixed-width types are a `ByteArray` of little-endian elements; float64 may be a `FloatArray`; `text` is the
values' UTF-8 bytes, each followed by a NUL byte (`NDArray.ofStrings`). An array is handed to the core by pointer: the
core converts a dtype it does not take as given once, never the adapter. `unit` is THE TIME UNIT WORD of a `datetime`
or `timedelta` array the core answered (capi/mojolearn_core.h mojolearn_result_fields word 14: numpy's
NPY_DATETIMEUNIT number in the low 8 bits, D 4, h 5, m 6, s 7, ms 8, us 9, ns 10, and its multiplier above them:
datetime64[10s] is 7 + 10 * 256), so its int64 ticks keep their unit, and such an array given to a call goes with that
unit (the descriptor's unit and multiplier); -1 for every other array. The C file reads this
layout (`unit`, an 8-byte scalar, is stored before `dtype`'s byte): do not reorder the fields. -/
structure NDArray where
  buffer : Buffer
  shape : Array Nat
  dtype : DType
  unit : Int64 := -1
  deriving Inhabited

namespace NDArray

/-- A float64 array over a `FloatArray` (no copy); a vector unless `shape` says otherwise. -/
def ofFloatArray (a : FloatArray) (shape : Array Nat := #[a.size]) : NDArray := ⟨.floats a, shape, .f64, -1⟩

/-- An array over raw little-endian bytes of `dtype` (no copy). -/
def ofBytes (b : ByteArray) (dtype : DType) (shape : Array Nat) : NDArray := ⟨.bytes b, shape, dtype, -1⟩

/-- Lane w1325: this array of an object with the arguments that go with it where a function takes the object
(`Buffer.held`; no element is copied). -/
def withHeld (a : NDArray) (arrays : Array (String × NDArray)) (values : Array (String × HeldWord)) : NDArray :=
  { a with buffer := .held a.buffer (arrays.map fun (n, b) => (n, b.buffer, b.shape, b.dtype, b.unit)) values }

/-- An object's array alone (`withHeld` undone); any other array is itself. -/
def bare (a : NDArray) : NDArray :=
  match a.buffer with
  | .held b _ _ => { a with buffer := b }
  | _ => a

/-- A FRESH copy of an array the core writes (lane w682b: a function's in-place array, `nn.init`'s tensor,
`clip_grad_norm_`'s gradients): its storage copied once into a new buffer only the call holds, so the core never
writes the caller's value, which may be shared. A sparse matrix or a table is the array itself (nothing of it is
written: the core refuses it there in its words). The forms are those this file uses elsewhere (audit w682d): the bytes
appended to `ByteArray.empty` (as `packText` builds its buffer; the shared empty array is copied, so the result is a
new buffer), the doubles folded into a new `FloatArray` with `(init := ...)` as `args.foldl` below. -/
def fresh (a : NDArray) : NDArray :=
  match a.buffer with
  | .bytes b => { a with buffer := .bytes (ByteArray.empty ++ b) }
  | .floats f => { a with buffer := .floats (f.foldl (init := FloatArray.mkEmpty f.size) (fun acc x => acc.push x)) }
  -- (lane w701: a producer's DLPack tensor is written where it lies, marked as `dlpackOut` marks one; the core refuses a
  -- read-only one, a lent one included: `DLPackTensor.lend` lends a Lean value read-only)
  | .dlpack t _ => { a with buffer := .dlpack t true }
  | _ => a

/-- Lane w687 (ABI 17): a DLPack tensor where a model's array or X goes (an imported program's `run_torch` / `run` on
CUDA or ROCm tensors): the tensor goes as itself and Mojolearn's core reads its device, type and shape, refusing in its
words what it cannot read (this array's own `shape` and `dtype` are not read); a function's array too, on the host (and
on the device for one it fills, `nn.init`'s tensor). A named value takes host data. Synchronize the producer first, or give the run its stream (`stream`, the handle as an integer). -/
def ofDLPack (t : DLPackTensor) : NDArray := ⟨.dlpack t false, #[], .f32, -1⟩

/-- The same tensor as one of a run's own outputs, written by the core (after the inputs, one per program output). -/
def dlpackOut (t : DLPackTensor) : NDArray := ⟨.dlpack t true, #[], .f32, -1⟩

/-- The owner of a run's device output (a field on the device, answered as `ofDLPack` of the core's export), or none
for any other array. -/
def dlpackTensor? (a : NDArray) : Option DLPackTensor :=
  match a.buffer with
  | .dlpack t _ => some t
  | _ => none

/-- A float64 vector of the values. -/
def vector (xs : Array Float) : NDArray := ofFloatArray ⟨xs⟩ #[xs.size]

/-- A float64 matrix from its rows (laid out row-major once); refused when the rows differ in length. -/
def ofRows (rows : Array (Array Float)) : Except String NDArray := do
  let cols := if h : 0 < rows.size then rows[0].size else 0
  let mut flat : Array Float := #[]
  for r in rows do
    if r.size != cols then throw s!"NDArray.ofRows: a row of {r.size} values in a matrix of {cols} columns"
    flat := flat ++ r
  return ofFloatArray ⟨flat⟩ #[rows.size, cols]

/-- The byte a MISSING text label travels as, then its NUL (capi/mojolearn_core.h MOJOLEARN_TEXT_NA). -/
def textNA : UInt8 := 255
/-- The byte a value of ANOTHER TYPE among text labels travels as, then its type name, then its NUL
(capi/mojolearn_core.h MOJOLEARN_TEXT_MIXED). -/
def textMixed : UInt8 := 254

/-- One value of a text label list: a text, a missing label (Python's None), or a value of another type (Python's 3
among str labels), named by its type ("int"; "" names none). -/
inductive TextLabel where
  | text (s : String)
  | missing
  | other (typeName : String)

/-- The one packer of the core's TEXT form (ofStrings, ofLabels, ofTextLabels): each value's UTF-8 bytes and a NUL,
back to back (the one packing copy); a missing label is `textNA`, a value of another type `textMixed` and its type
name. A text holding a NUL character is refused by the core, which gets the bytes' count beside the values' (lane w712;
deleted: the search of every text here and its own words). -/
private def packText {α : Type} (xs : Array α) (label : α → TextLabel) : NDArray := Id.run do
  let mut b := ByteArray.empty
  for x in xs do
    match label x with
    | .text s => b := b ++ s.toUTF8
    | .missing => b := b.push textNA
    | .other t => b := b.push textMixed ++ t.toUTF8
    b := b.push 0
  return ⟨.bytes b, #[xs.size], .text, -1⟩

/-- Text values (class labels, names) in the core's TEXT form: each value's UTF-8 bytes and a NUL, back to back (the
one packing copy). A value holding a NUL character is refused by the call that is given it. -/
def ofStrings (xs : Array String) : Except String NDArray := .ok (packText xs .text)

/-- The text labels of SEVERAL OUTPUTS from their rows (one array per sample, one label per output), laid out row by
row once in `ofStrings`' form with shape #[rows, outputs]; refused when the rows differ in length. -/
def ofStringRows (rows : Array (Array String)) : Except String NDArray := do
  let cols := if h : 0 < rows.size then rows[0].size else 0
  for r in rows do
    if r.size != cols then throw s!"NDArray.ofStringRows: a row of {r.size} texts in a matrix of {cols} columns"
  return { packText (rows.foldl (init := #[]) (fun acc r => acc ++ r)) .text with shape := #[rows.size, cols] }

/-- Class labels some of which are MISSING (`none`, Python's None; lane thin9-g3, capi/mojolearn_core.h
MOJOLEARN_TEXT_NA): `ofStrings`' form with a missing label as the one byte 255 and its NUL, which the core refuses or
admits in scikit-learn's words. -/
def ofLabels (xs : Array (Option String)) : Except String NDArray :=
  .ok (packText xs fun
    | some s => .text s
    | Option.none => .missing)

/-- A MIXED label list (texts, missing labels and values of other types; capi/mojolearn_core.h MOJOLEARN_TEXT_MIXED):
`ofLabels`' form with a value of another type as the byte 254, its type name and its NUL, which the core refuses in
np.unique's words naming that type. -/
def ofTextLabels (xs : Array TextLabel) : Except String NDArray := .ok (packText xs id)

/-- Bytes as a u8 vector (a byte-level model's text: `NDArray.ofUTF8 "hello"`; no copy of the bytes). -/
def ofUTF8 (s : String) : NDArray := ofBytes s.toUTF8 .u8 #[s.utf8ByteSize]

private def sparseOf (layout : UInt8) (rows cols : Nat) (data : Option NDArray) (indices pointers : NDArray)
    (oneBased canonical : Bool) : NDArray :=
  let flags : UInt8 := (if oneBased then 1 else 0) + (if canonical then 2 else 0)
  ⟨.sparse (data.map (·.buffer)) indices.buffer pointers.buffer layout flags indices.dtype pointers.dtype,
   #[rows, cols], (data.map (·.dtype)).getD .f64, -1⟩

/-- A sparse matrix of `rows` x `cols` in CSR form: `data` its stored values (none: a pattern matrix, every stored
value 1), `indices` their columns, `indptr` the `rows + 1` offsets (int32 or int64 NDArrays). No part is copied: the
core reads them in place and admits CSR, CSC and COO where the method takes a sparse X (elsewhere it makes the matrix
dense itself). `oneBased`: indices count from 1; `canonical`: you promise ascending indices within each row, no
duplicates. -/
def csr (rows cols : Nat) (data : Option NDArray) (indices indptr : NDArray) (oneBased canonical : Bool := false) :
    NDArray := sparseOf 1 rows cols data indices indptr oneBased canonical

/-- A sparse matrix in CSC form: `indices` the rows of the stored values, `indptr` the `cols + 1` offsets. -/
def csc (rows cols : Nat) (data : Option NDArray) (indices indptr : NDArray) (oneBased canonical : Bool := false) :
    NDArray := sparseOf 2 rows cols data indices indptr oneBased canonical

/-- A sparse matrix in COO form: the stored values with their `row` and `col` indices. -/
def coo (rows cols : Nat) (data : Option NDArray) (row col : NDArray) (oneBased : Bool := false) : NDArray :=
  sparseOf 3 rows cols data col row oneBased false

/-- Whether the array is a sparse matrix (`csr`, `csc`, `coo`). -/
def isSparse (a : NDArray) : Bool :=
  match a.buffer with
  | .sparse .. => true
  | _ => false

/-- The element count (the product of the extents). -/
def size (a : NDArray) : Nat := a.shape.foldl (· * ·) 1

/-- The raw bytes: the `ByteArray` itself (no copy), or a `FloatArray`'s doubles copied once. -/
@[extern "ml_lean_nd_bytes"]
opaque bytes (a : @& NDArray) : ByteArray

/-- Element `i` in row-major order as a `Float` (a float32 widens exactly; NaN for text, complex, half precision or an
index past the end). Reading only: no arithmetic on the data. -/
@[extern "ml_lean_nd_float"]
opaque getFloat (a : @& NDArray) (i : USize) : Float

/-- Element `i` of an integer array as an `Int64` (0 for another dtype or past the end). -/
@[extern "ml_lean_nd_int"]
opaque getInt (a : @& NDArray) (i : USize) : Int64

/-- The float64 storage itself when the array is a `FloatArray`. -/
def floatArray? (a : NDArray) : Option FloatArray :=
  match a.buffer with
  | .floats f => some f
  | _ => none

/-- What `strings?` gives for a MISSING text (Python's None: a missing category of an encoder's column of texts, a cell
its `inverseTransform` names none for): the noncharacter U+10FFFF, which no text of a language holds. -/
def missingText : String := String.singleton (Char.ofNat 0x10FFFF)

/-- The values of a TEXT answer some of which are missing (`textNA` alone), split byte by byte. -/
private def splitMissing (b : ByteArray) : Array String := Id.run do
  let mut out := #[]
  let mut start := 0
  for i in [0:b.size] do
    if b.get! i == 0 then
      let one := b.extract start i
      out := out.push (if one.size == 1 && one.get! 0 == textNA then missingText else String.fromUTF8! one)
      start := i + 1
  return out

/-- The text values of a `text` array (a missing one `missingText`). -/
def strings? (a : NDArray) : Option (Array String) :=
  match a.buffer, a.dtype with
  | .bytes b, .text => some (match String.fromUTF8? b with
    | some s => s.splitOn "\x00" |>.toArray |>.pop
    | none => splitMissing b)
  | _, _ => none

instance : ToString NDArray where
  toString a := s!"NDArray({a.dtype.name}, {a.shape})"

end NDArray

/-- One column of a `Table` (lane forms-c, THE TABLE X): numbers (a rank-1 `NDArray` of any dtype the core takes,
lent by pointer); texts (`none` a missing value; laid out once by the C file as the core's text cells); or a
categorical by its codes (a rank-1 integer `NDArray`: from 0 with a negative code missing, or, `oneBased`, from 1 with 0
missing) and its categories in code order. -/
inductive Column where
  | numbers (values : NDArray)
  | texts (values : Array (Option String))
  | codes (codes : NDArray) (categories : Array String) (oneBased : Bool := false)
  deriving Inhabited

/-- THE TABLE X (capi/mojolearn_core.h "A TABLE X"): an X whose columns are not all numbers, its `columns` in feature
order, each of `rows` values. Any method whose X may be a table takes it where it takes an `NDArray` X (`Coe`:
`Table.toNDArray`). Nothing is encoded, sorted or parsed by the adapter: the core keys the categories, and only
GradientBoosting (its `cat_features`) reads a text or categorical column; any other estimator refuses one in words.
The columns' buffers are lent for the call (Lean keeps them alive while the table is referenced); the core copies what
a fitted model keeps (its category map). -/
structure Table where
  rows : Nat
  columns : Array Column
  deriving Inhabited

namespace Table

/-- The table as an X `NDArray` (`Buffer.table`, shape #[rows, columns]): the columns' own buffers, no copy. -/
def toNDArray (t : Table) : NDArray :=
  ⟨.table (t.columns.map fun
      | .numbers v => .column v.buffer #[] 1 0 v.dtype
      | .texts xs => .column (.bytes ByteArray.empty) xs 2 0 .u8
      | .codes c cats one => .column c.buffer (cats.map some) 5 (if one then 1 else 0) c.dtype),
   #[t.rows, t.columns.size], .f64, -1⟩

end Table

instance : Coe Table NDArray := ⟨Table.toNDArray⟩

/-- The points asked for: one array of them, or the coordinate arrays, one per dimension, which broadcast against one
another (SciPy's `(X, Y)`): `griddata points values xi`, `griddata points values #[x, y]`. -/
structure Points where
  arrays : Array NDArray

instance : Coe NDArray Points := ⟨fun a => ⟨#[a]⟩⟩
instance : Coe (Array NDArray) Points := ⟨Points.mk⟩

/-- A member of a list of estimators (a meta-estimator's `estimators`): a model, or scikit-learn's 'drop' /
'passthrough'. (`Nested` is an estimator's name: GEE's nested working correlation.) -/
inductive NestedEstimator where
  | model (e : Estimator)
  | drop
  | passthrough

/-- A value that crosses to or from the core: Python's None, int, float, bool and str; a tuple of numbers
(`numbers`); exact integers, texts; an array; a dict (`map`); a nested estimator or a list of them; a nested value
sent whole (`tree`, Python's lists and dicts of anything: a param grid; arrays inside it go in a construction's array
block); byte strings. `list`, `tuple` and `fields` come back from the core (a list attribute, a result's named
fields); a `list` or `tuple` of nested values, and every `map`, given as a parameter is sent as one nested value (the
core reads a flat map of numbers or booleans as a dict). `tensor` is a
tensor of a neural session (the session model and the core's id: the session's operations take and return them; a
list of tensors goes as the core's tensor list); `record` is an object for the digest functions (its class name and
every field); `bigint` is an integer outside Int64 as its decimal digits (`Value.ofNatural` of a Nat past 2^63 - 1):
the header's one form of such an integer (MOJOLEARN_VALUE_UNTYPED | INT, a MOJOLEARN_TREE_BIGINT node inside a nested
value), which the core takes or refuses in its own words (was wrapped by Int64.ofNat, in silence). The C file reads
this layout: do not reorder the constructors. -/
inductive Value where
  | none
  | int (v : Int64)
  | float (v : Float)
  | bool (v : Bool)
  | text (v : String)
  | numbers (v : FloatArray)
  | integers (v : Array Int64)
  | texts (v : Array String)
  | array (v : NDArray)
  | map (v : Array (Value × Value))
  | estimator (v : Estimator)
  | estimators (names : Array String) (items : Array NestedEstimator)
  | tree (v : Value)
  | bytes (v : Array ByteArray)
  | list (v : Array Value)
  | tuple (v : Array Value)
  | fields (v : Array (String × Value))
  | tensor (session : Estimator) (id : Int64)
  | record (cls : String) (fields : Array (String × Value))
  | bigint (digits : String)

instance : Inhabited Value := ⟨.none⟩

/-- A natural number as a value: an int inside Int64, else its digits (`bigint`, the header's one form of an integer
outside int64; the core decides). Never wrapped. -/
def Value.ofNatural (n : Nat) : Value :=
  if n < 9223372036854775808 then .int (Int64.ofNat n) else .bigint (toString n)

/-- Keywords given by name: `#[("tol", 1e-4), ("solver", "eig")]`. -/
abbrev Kwargs := Array (String × Value)

instance {n : Nat} : OfNat Value n := ⟨Value.ofNatural n⟩
instance : OfScientific Value := ⟨fun m s e => .float (OfScientific.ofScientific m s e)⟩
instance : Neg Value := ⟨fun
  | .int i => .int (-i)
  | .float f => .float (-f)
  -- an integer outside Int64 negated as its digits (was left positive: `-18446744073709551621` kept its sign); 2^63
  -- negated is -2^63, an Int64 (Int64.ofNat 2^63 is that word)
  | .bigint d =>
    if d == "9223372036854775808" then .int (Int64.ofNat 9223372036854775808)
    else if d.startsWith "-" then .bigint (d.replace "-" "") else .bigint ("-" ++ d)
  | v => v⟩
instance : Coe Float Value := ⟨.float⟩
instance : Coe Bool Value := ⟨.bool⟩
instance : Coe String Value := ⟨.text⟩
instance : Coe Int64 Value := ⟨.int⟩
instance : Coe NDArray Value := ⟨.array⟩
instance : Coe Estimator Value := ⟨.estimator⟩
instance : Coe FloatArray Value := ⟨.numbers⟩
instance : Coe (Array String) Value := ⟨.texts⟩

namespace Value

/-- The array of an answer. -/
def ndarray? : Value → Option NDArray
  | .array a => some a
  | _ => Option.none

/-- A number answer as a `Float` (an int too). -/
def float? : Value → Option Float
  | .float f => some f
  | .int i => some (Float.ofInt i.toInt)
  | _ => Option.none

/-- A text answer. -/
def text? : Value → Option String
  | .text s => some s
  | _ => Option.none

/-- A texts answer (one text as a list of one; the labels of several outputs, a text array of shape #[rows, outputs],
row by row). -/
def texts? : Value → Option (Array String)
  | .texts a => some a
  | .text s => some #[s]
  | .array a => a.strings?
  | _ => Option.none

/-- Field `name` of a result's fields. -/
def field? (v : Value) (name : String) : Option Value :=
  match v with
  | .fields fs => (fs.find? (·.1 == name)).map (·.2)
  | _ => Option.none

/-- A sparse matrix whose parts are tensors of a `Session`, by the names of SciPy's parts: what `Session.function` is given
where the reference takes a sparse matrix, and what it answers (`v.field? "data"`). `format` "csc" is a CSC matrix; for
"coo", `indices` are the columns and `indptr` the rows. `shape` is `[rows, columns]`, or a tensor holding them. Rows and
columns count from 0. -/
def sparseTensor (data indices indptr shape : Value) (format : String := "csr") : Value :=
  let (minor, major) := if format == "coo" then ("col", "row") else ("indices", "indptr")
  .fields #[("@sparse", .text format), ("data", data), (minor, indices), (major, indptr), ("shape", shape)]

/-- A session's tensor (or a sparse matrix of them, `Value.sparseTensor`) where a function takes an array: `Fft.rfft x`
runs in x's session (`Runtime.function`). Any other value is the array it holds, or an empty one, which the core refuses. -/
def asArray : Value → NDArray
  | .array a => a
  | .tensor owner id => ⟨.session owner "" #[id], #[], .f32, -1⟩
  | .fields fs =>
    let part (names : List String) : Option (Estimator × Int64) :=
      (fs.find? fun (n, _) => names.contains n).bind fun (_, v) => match v with
        | .tensor owner id => some (owner, id)
        | _ => Option.none
    let format := match fs.find? (·.1 == "@sparse") with
      | some (_, .text f) => f
      | _ => "csr"
    match part ["data"], part ["indices", "col"], part ["indptr", "row"] with
    | some (owner, d), some (_, i), some (_, p) =>
      match part ["shape"], (fs.find? (·.1 == "shape")).map (·.2) with
      | some (_, s), _ => ⟨.session owner format #[d, i, p, s], #[], .f32, -1⟩
      | Option.none, some (.list #[.int r, .int c]) =>
        ⟨.session owner format #[d, i, p], #[r.toInt.toNat, c.toInt.toNat], .f32, -1⟩
      | _, _ => default
    | _, _, _ => default
  | _ => default

instance : Coe Value NDArray := ⟨asArray⟩
instance : Coe Value (Option NDArray) := ⟨fun v => some v.asArray⟩

/-- The model of an answer that is a state. -/
def estimator? : Value → Option Estimator
  | .estimator e => some e
  | _ => Option.none

/-- A short rendering (arrays by dtype and shape). -/
partial def render : Value → String
  | .none => "none"
  | .int i => toString i
  | .float f => toString f
  | .bool b => toString b
  | .text s => toString (repr s)
  | .numbers f => s!"numbers{f.toList}"
  | .integers a => s!"integers{a}"
  | .texts a => s!"texts{a}"
  | .array a => toString a
  | .map kv => "{" ++ ", ".intercalate (kv.toList.map fun (k, v) => render k ++ ": " ++ render v) ++ "}"
  | .estimator _ => "<estimator>"
  | .estimators names items => s!"<{items.size} estimators {names}>"
  | .tree v => "tree " ++ render v
  | .bytes a => s!"<{a.size} byte strings>"
  | .list a => "[" ++ ", ".intercalate (a.toList.map render) ++ "]"
  | .tuple a => "(" ++ ", ".intercalate (a.toList.map render) ++ ")"
  | .fields fs => "{" ++ ", ".intercalate (fs.toList.map fun (k, v) => k ++ " = " ++ render v) ++ "}"
  | .tensor _ id => s!"tensor({id})"
  | .record c fs => c ++ "{" ++ ", ".intercalate (fs.toList.map fun (k, v) => k ++ " = " ++ render v) ++ "}"
  | .bigint d => d

instance : ToString Value := ⟨render⟩

/-- Explicit cross-validation folds (scikit-learn's `cv` as (train, test) index pairs, rows counted from 0), sent as one
nested value, a list of (train, test) tuples of row lists, which the core recognises as folds:
`cv := Value.ofFolds #[(#[0, 1, 2], #[3, 4]), (#[3, 4], #[0, 1, 2])]`. A row past Int64 goes as its digits (never
wrapped); the core refuses it in its words. -/
def ofFolds (pairs : Array (Array Nat × Array Nat)) : Value :=
  .list (pairs.map fun (train, test) =>
    .tuple #[.list (train.map Value.ofNatural), .list (test.map Value.ofNatural)])

/-- The tensor of an answer. -/
def tensor? : Value → Option (Estimator × Int64)
  | .tensor s id => some (s, id)
  | _ => Option.none

/-- The items of a list answer (a list attribute, a session's tensors, a protocol's items). -/
def items? : Value → Option (Array Value)
  | .list a => some a
  | .tuple a => some a
  | _ => Option.none

/-- The array of an answer, or the IO error naming what came instead. -/
def toNDArray (v : Value) : IO NDArray :=
  match v with
  | .array a => pure a
  | other => throw (IO.userError s!"mojolearn (Lean 4 adapter): expected an array, got {other.render}")

/-- The number of an answer, or the IO error naming what came instead. -/
def toFloat (v : Value) : IO Float :=
  match v.float? with
  | some f => pure f
  | Option.none => throw (IO.userError s!"mojolearn (Lean 4 adapter): expected a number, got {v.render}")

end Value

/-- A constructor or method argument: not given (`unset`: the core's default, the default the documentation shows) or
given. Literals coerce: `alpha := 0.5`, `solver := "eig"`, `fitIntercept := false`, `nClusters := 3`, `device := .none`
(Python's None). -/
inductive Arg where
  | unset
  | given (v : Value)

instance : Inhabited Arg := ⟨.unset⟩

/-- Python's None, given. -/
def Arg.none : Arg := .given .none

instance : Coe Value Arg := ⟨.given⟩
instance {n : Nat} : OfNat Arg n := ⟨.given (Value.ofNatural n)⟩
instance : OfScientific Arg := ⟨fun m s e => .given (.float (OfScientific.ofScientific m s e))⟩
instance : Neg Arg := ⟨fun
  | .given v => .given (-v)
  | a => a⟩
instance : Coe Float Arg := ⟨fun f => .given (.float f)⟩
instance : Coe Bool Arg := ⟨fun b => .given (.bool b)⟩
instance : Coe String Arg := ⟨fun s => .given (.text s)⟩
instance : Coe Int64 Arg := ⟨fun i => .given (.int i)⟩
instance : Coe NDArray Arg := ⟨fun a => .given (.array a)⟩
instance : Coe Estimator Arg := ⟨fun e => .given (.estimator e)⟩
instance : Coe FloatArray Arg := ⟨fun f => .given (.numbers f)⟩
instance : Coe (Array String) Arg := ⟨fun a => .given (.texts a)⟩
/-- A list of arrays (an optimizer's parameters, kept by the model it makes). -/
instance : Coe (Array NDArray) Arg := ⟨fun a => .given (.list (a.map .array))⟩

namespace Runtime

/-- The slot number of a call made by name at run time (the dynamic `Estimator.call`): its core words are read for
that call. Generated methods pass their own slot, whose words are read once. -/
def noSlot : UInt32 := 0xFFFFFFFF

/-- The given arguments as named values (an `unset` one is not sent: the core takes its default), then `kwargs`. -/
def given (args : Array (String × Arg)) (kwargs : Kwargs) : Kwargs :=
  args.foldl (init := #[]) (fun acc (k, a) => match a with
    | .unset => acc
    | .given v => acc.push (k, v)) ++ kwargs

/-- An optional array keyword (a forecaster's `exog`): given when present. -/
def opt (a : Option NDArray) : Arg :=
  match a with
  | some x => .given (.array x)
  | Option.none => .unset

/-- Lane w687 (ABI 17): owns the DLPack tensor at `address` (a `DLManagedTensor *`; `versioned`: a
`DLManagedTensorVersioned *`); its deleter is called exactly once, by `DLPackTensor.free` or the finalizer. -/
@[extern "ml_lean_dlpack_own"]
opaque DLPackTensor.own (address : UInt64) (versioned : Bool := false) : IO DLPackTensor

/-- Calls the tensor's deleter now (once; a freed or released tensor is left as it is). -/
@[extern "ml_lean_dlpack_free"]
opaque DLPackTensor.free (t : @& DLPackTensor) : IO Unit

/-- Hands the tensor's address to another DLPack consumer (which then calls the deleter); the owner is disarmed. -/
@[extern "ml_lean_dlpack_release"]
opaque DLPackTensor.release (t : @& DLPackTensor) : IO UInt64

/-- The tensor's address (0 once freed or released). -/
@[extern "ml_lean_dlpack_address"]
opaque DLPackTensor.address (t : @& DLPackTensor) : UInt64

/-- Lane w691: a CPU DLPack tensor over a dense NDArray's own memory, made by the core with no copy and owned by the
answer: `DLPackTensor.free` (or the finalizer) calls its deleter exactly once. The owner keeps the NDArray while the
tensor lives. Give it where an array goes with `NDArray.ofDLPack`. Text, date-time and 4-byte logical arrays are
refused in the core's words. -/
@[extern "ml_lean_dlpack_lend"]
opaque DLPackTensor.lend (a : @& NDArray) (versioned : Bool := false) : IO DLPackTensor

/-- Records the schema hash the generated files were written from (the load refuses a library of another). -/
@[extern "ml_lean_expect_schema"]
opaque expectSchema (hash : UInt64) : IO Unit

/-- Lane thin9-g3: `true` answers every rank-0 output (a method's scalar, a rank-0 attribute or RESULT field) as a
rank-0 `NDArray` of its stored dtype and bytes; `false` (the default) as the Lean number (`Value.int` / `.float` /
`.bool`). For a caller that checks the stored form (the conformance runner's `dtype` and `bits`); process-wide. -/
@[extern "ml_lean_answer_rank_zero"]
opaque answerRankZero (asArray : Bool) : IO Unit

/-- Loads the core library now (it is loaded at the first call otherwise); answers its path. -/
@[extern "ml_lean_load"]
opaque load : IO String

/-- THE ONE-CALL CONSTRUCTION: `name` (a class, or a named constructor's entry "Class.method") from named values, the
construction's array `block`, the arrays the model keeps (`held`, the value of param `heldName`; `lift`: param groups,
one nested value whose arrays are the block's) and the data of a class that fits on it. Every array value is lent (the
core decides view or copy; the model keeps the arrays). -/
@[extern "ml_lean_construct"]
opaque constructWith (name : @& String) (values : @& Kwargs) (data : @& Option NDArray)
    (block : @& Array (String × NDArray)) (held : @& Value) (heldName : @& String) (lift : UInt8) : IO Estimator

/-- A construction from named values (and the data of a class that fits on it). -/
def construct (name : String) (values : Kwargs) (data : Option NDArray) : IO Estimator :=
  constructWith name values data #[] .none "" 0

/-- ONE METHOD CALL; `classes` (lane thin8-g3): a fit's `y` given as class codes `0 .. classes-1` with their count (the C
form's `classes` word), 0 for `y` as you hold it (the core routes it: labels encoded, targets cast). -/
@[extern "ml_lean_call"]
opaque callClasses (e : @& Estimator) (slot : UInt32) (method : @& String) (X y w : @& Option NDArray)
    (kwargs : @& Kwargs) (classes : UInt32) : IO Value

/-- ONE METHOD CALL of a generated slot (`noSlot`: by name), `y` as you hold it. -/
@[inline] def call (e : Estimator) (slot : UInt32) (method : String) (X y w : Option NDArray) (kwargs : Kwargs) :
    IO Value :=
  callClasses e slot method X y w kwargs 0

/-- THE RICH CALL (the neural surface's typed admissions): X in its form (`xForm` 0 as any method's, bytes and token
ids included: the core reads them; 3 ragged: the items `xItems`, each as it is, the core joins them), y, sample weights, the keywords, the array
`block` in the declared order, and the outputs `(name, word)`: word = kind (0 data, 1 tensor, 2 tensors, 3 state, 4 int,
5 scalar, 6 self, 7 none) + 16 when it may be absent. No outputs (`#[]`, a call by name that does not know its outputs:
lane mrun-g3, the conformance runner's member cases): every output, the RESULT read whole as `call` reads it (one output
itself, several a `Value.fields`), or the call's number when it keeps none. -/
@[extern "ml_lean_call_rich"]
opaque callRich (e : @& Estimator) (slot : UInt32) (method : @& String) (X y w : @& Option NDArray) (xForm : UInt8)
    (xItems : @& Array NDArray) (kwargs : @& Kwargs) (block : @& Array (String × NDArray))
    (outputs : @& Array (String × Nat)) : IO Value

/-- The tensors a session's call answered, each with its name and the class of the estimator it is ("" for an array); and
apart from them the one that is, from this call on, the estimator it was made on (the core's output "state": its place
among the tensors, from 1; 0 none). -/
def sessionParts (got : Value) : Array (String × String × Value) × Option Value :=
  let tensors := ((got.field? "outputs").bind Value.items?).getD #[]
  let texts (name : String) : Array String := ((got.field? name).bind Value.texts?).getD #[]
  let place : Nat := match got.field? "state" with
    | some (.int k) => k.toInt.toNat
    | _ => 0
  let all := (texts "names").zip ((texts "classes").zip tensors)
  let others := (Array.range all.size).filterMap fun k => if k + 1 == place then Option.none else all[k]?
  (others, if place == 0 then Option.none else (all[place - 1]?).map fun part => part.2.2)

/-- The answer of a session's call (lane w885) from its tensors and their names: one output itself, several as
`Value.fields` in the reference's order (none, a fit's, as the empty ones); the parts of one output ("lap.indptr",
"coeffs.0") put together. Layout only. -/
def functionAnswer (got : Value) : IO Value := do
  let mut fields : Array (String × Value) := #[]
  for (called, _, held) in (sessionParts got).1 do
    -- (lane w907: a tensor named "names.@texts" stands for texts, which the session's function_value of it answers)
    let isTexts := called.endsWith ".@texts"
    let name := if isTexts then called.dropRight 7 else called
    let tensor ← match isTexts, held with
      | true, .tensor owner id =>
        callRich owner noSlot "function_value" Option.none Option.none Option.none 0 #[] #[("h", .tensor owner id)] #[]
          #[("array", 0)]
      | _, _ => pure held
    match name.splitOn "." with
    | [whole, part] =>
      match fields.back? with
      | some (last, .fields parts) =>
        if last == whole then
          fields := fields.pop.push (whole, .fields (parts.push (part, tensor)))
        else
          fields := fields.push (whole, .fields #[(part, tensor)])
      | _ => fields := fields.push (whole, .fields #[(part, tensor)])
    | _ => fields := fields.push (name, tensor)
  let whole (v : Value) : Value :=
    match v.field? "data", v.field? "indices", v.field? "indptr", v.field? "shape" with
    | some d, some i, some p, some s => Value.sparseTensor d i p s
    | _, _, _, _ => match v with
      | .fields parts => if parts.all (fun p => p.1.all Char.isDigit) then .list (parts.map (·.2)) else v
      | _ => v
  let answer := fields.map fun (name, v) => (name, whole v)
  if answer.size == 1 then
    return answer[0]!.2
  return .fields answer

/-- The arrays the model keeps (its construction's held arrays, written in place by the core). -/
@[extern "ml_lean_held"]
opaque held (e : @& Estimator) : IO (Array NDArray)

/-- The arrays a method added to the model's held ones (lane w667, the manifest's "holds": an optimizer's
add_param_group), kept after the call: every later held block passes them after the others. -/
@[extern "ml_lean_hold_more"]
opaque holdMore (e : @& Estimator) (arrays : @& Array NDArray) : IO Unit

/-- The arrays ANOTHER model keeps, given as an argument (adapters4, genfix4 G4-2, the manifest's "held_by":
GradScaler.step's optimizer passes its own params first in the block); none for any other argument (the core then
refuses the call in its words). -/
def heldOf : Arg → IO (Array NDArray)
  | .given (.estimator e) => held e
  | _ => pure #[]

/-- A fitted attribute by its Python name: the core's whole answer in one call (lane adopt-jl-lean, core-forms B1:
mojolearn_estimator_present; a keyed state attribute is a `Value.fields` of its states by key, a composed one its
fields; was a RESULT-attribute flag and a second read for a keyed one). -/
@[extern "ml_lean_attribute"]
opaque attr (e : @& Estimator) (name : @& String) : IO Value

/-- A dense array attribute in one copy straight into its `NDArray` (`dtype` the C library's dtype word, chosen when
the package was generated): its extents, then the copy (audit adopt-jl-lean; `attr` would copy it twice). -/
@[extern "ml_lean_attribute_dense"]
opaque attrDense (e : @& Estimator) (name : @& String) (dtype : UInt32) : IO Value

-- (Deleted, lane adapters-thin K2: `split`, the per-output cut of a split method's answer. The core answers a fit of
-- several outputs in THE LIST FORM and `call` answers its `Value.list` of arrays as it is.)

@[extern "ml_lean_set_params"]
opaque setParams (e : @& Estimator) (values : @& Kwargs) : IO Unit

/-- Lane thin9-g3: assigns fitted attribute `name` (mojolearn_estimator_set_attribute): the array is described as every
array argument is; the core takes only an attribute its schema declares assignable, at its current shape, in Python's
words, and copies the values. -/
@[extern "ml_lean_set_attribute"]
opaque setAttr (e : @& Estimator) (name : @& String) (a : @& NDArray) : IO Unit

/-- Lane thin9-g3: a model made from another framework's model description (mojolearn_estimator_new_framework:
`framework` "parsnip", its `model` and `mode`, the values in that framework's words); the core chooses the estimator. -/
@[extern "ml_lean_new_framework"]
opaque newFramework (framework model mode : @& String) (values : @& Kwargs) : IO Estimator

@[extern "ml_lean_get_param"]
opaque getParam (e : @& Estimator) (key : @& String) : IO Value

@[extern "ml_lean_param_names"]
opaque paramNames (e : @& Estimator) (deep : UInt8) : IO (Array String)

/-- scikit-learn's `get_params(deep)` whole, in one call (lane adopt-jl-lean, core-forms B4:
mojolearn_estimator_get_params). -/
@[extern "ml_lean_get_params"]
opaque getParamsAll (e : @& Estimator) (deep : UInt8) : IO (Array (String × Value))

/-- The class a saved state's bytes hold (mojolearn_state_class; lane adopt-jl-lean, core-forms R15). -/
@[extern "ml_lean_state_class"]
opaque stateClass (bytes : @& ByteArray) : IO String

/-- The item count of a list attribute (mojolearn_estimator_attribute_items); `refuse` 1: an attribute that is no list
is refused in the core's words (lane adopt-jl-lean, core-forms R13). -/
@[extern "ml_lean_attribute_items"]
opaque attributeItems (e : @& Estimator) (name : @& String) (refuse : UInt8) : IO Value

/-- The refusal a call on a closed model of class `cls` meets, as the core parses it: its `kind`, `message` and `text`
fields (lane adopt-jl-lean, core-forms B8b; a Lean model is freed by its finalizer only, so no Lean call meets it). -/
@[extern "ml_lean_closed_words"]
opaque closedWords (cls : @& String) : IO Value

/-- What the last refusal on this thread is, for a program: its fields, `error` the core's stable identifier
("INVALID_ARGUMENT", "NOT_FITTED", ...), `operation`, `argument`, `reason`, `supported` and `see` ("" where it states
none) beside its `kind`, `message` and `text`; `none` when nothing was refused. Read it in the `catch` of the refused
call, before another call. -/
@[extern "ml_lean_last_refusal"]
opaque lastRefusal : IO Value

/-- What a warning is, for a program: the fields a refusal has (`lastRefusal`), `error` the core's stable identifier
("NOT_CONVERGED"; "" for a warning about none of their conditions), `operation`, `argument`, `reason`, `supported` and
`see`. `text` is the warning's words, `operation` what was called ("Lasso"), "" to read it from the words. -/
@[extern "ml_lean_notice_details"]
opaque noticeDetails (text : @& String) (operation : @& String) : IO Value

/-- The identifier of the last refusal on this thread ("NOT_FITTED"), "" when nothing was refused. -/
def errorCode : IO String := do
  let mut code := ""
  if let .fields fs ← lastRefusal then
    for (name, value) in fs do
      if name == "error" then
        if let .text said := value then
          code := said
  return code

@[extern "ml_lean_clone"]
opaque clone (e : @& Estimator) : IO Estimator

@[extern "ml_lean_class"]
opaque className (e : @& Estimator) : IO String

@[extern "ml_lean_digest"]
opaque digest (e : @& Estimator) (training : UInt8) : IO String

@[extern "ml_lean_used"]
opaque used (e : @& Estimator) : IO (Array String)

@[extern "ml_lean_column"]
opaque column : IO (Array String)

@[extern "ml_lean_version"]
opaque version : IO String

@[extern "ml_lean_save"]
opaque save (e : @& Estimator) (modelFile : UInt8) : IO ByteArray

@[extern "ml_lean_load_state"]
opaque loadState (bytes : @& ByteArray) (expected : @& String) (modelFile : UInt8) : IO Estimator

/-- The format tag of model file bytes ("mojolearn-embedding-1"), read without loading them (the core's
mojolearn_model_format). -/
@[extern "ml_lean_model_format"]
opaque modelFormat (bytes : @& ByteArray) : IO String

/-- A method's core words by name: #[op, fit_output, inputs, output, output dtype, role, query]. -/
@[extern "ml_lean_method_info"]
opaque methodInfo (cls method : @& String) : IO (Array Int64)

/-- A function's required arrays by path: the count of its arrays the core does not mark optional (mojolearn_function_
array), for the runners (a function with no succeeding case that requires arrays has no values to replay its stated
refusal with, as cpp/tests/conformance.cpp `required_arrays`). -/
@[extern "ml_lean_function_required_arrays"]
opaque functionRequiredArrays (path : @& String) : IO Nat

/-- Lane forms-c (for tests): the mojolearn_table a `Table` X is laid out as, read back without a core call:
#[rows, cols, pieces], then per piece #[kind, feature, rows, flags, count, values' dtype code (-1 for text cells),
values' extent (-1)], a text piece followed by its rows tags, its rows + 1 offsets and its text bytes, a codes piece by
its categories' text piece. -/
@[extern "ml_lean_table_words"]
opaque tableWords (X : @& NDArray) : IO (Array Int64)

@[extern "ml_lean_function"]
opaque functionCall (slot : UInt32) (path : @& String) (arrays : @& Array (String × Option NDArray))
    (values : @& Kwargs) : IO Value

/-- The session a call's arguments name (lane w885): a tensor's, or the one `Session.here` gives. -/
def sessionOf? (arrays : Array (String × Option NDArray)) (values : Kwargs) : Option Estimator :=
  let given := arrays.findSome? fun (_, a) => match a.map (·.bare.buffer) with
    | some (.session owner _ _) => some owner
    | _ => Option.none
  given.orElse fun _ => values.findSome? fun (_, v) => match v with
    | .tensor owner _ => some owner
    | _ => Option.none

/-- What goes with an object's array (`NDArray.withHeld`): the arrays and the values, by the function's names (lane w1325). -/
def heldBeside (a : NDArray) : Array (String × NDArray) × Kwargs :=
  match a.buffer with
  | .held _ arrays values =>
    (arrays.map fun (n, buffer, shape, dtype, unit) => (n, (⟨buffer, shape, dtype, unit⟩ : NDArray)),
     values.map fun (n, v) => match v with
       | .flag b => (n, Value.bool b)
       | .count i => (n, Value.int i)
       | .word s => (n, Value.text s))
  | _ => (#[], #[])

/-- A call's arguments with what goes with the objects among its arrays; an argument the call gives itself stands. -/
def withBeside (arrays : Array (String × Option NDArray)) (values : Kwargs) :
    Array (String × Option NDArray) × Kwargs := Id.run do
  let mut lent := arrays.map fun (k, a) => (k, a.map NDArray.bare)
  let mut named := values
  for (_, a) in arrays do
    if let some a := a then
      let (more, words) := heldBeside a
      for (n, b) in more do
        unless lent.any (fun (k, given) => k == n && given.isSome) do
          lent := lent.push (n, some b)
      for (n, v) in words do
        unless named.any (·.1 == n) do
          named := named.push (n, v)
  return (lent, named)

/-- `sessionValue` of an array that is no object's. -/
def sessionPlain (owner : Estimator) (a : NDArray) : Value :=
  match a.buffer with
  | .session _ format parts =>
    let part (k : Nat) : Value := .tensor owner parts[k]!
    if format.isEmpty then part 0
    else
      let shape := if parts.size > 3 then part 3 else .list (a.shape.map fun n => .int (Int64.ofNat n))
      Value.sparseTensor (part 0) (part 1) (part 2) shape format
  | _ => .array a

/-- An array argument of a session's call: a tensor, a sparse matrix of tensors, or the caller's array itself, which goes
in the call's array block as it is. An object's array goes under the core's mark, with what goes with it. -/
def sessionValue (owner : Estimator) (a : NDArray) : Value :=
  match a.buffer with
  | .held _ _ _ =>
    let (arrays, values) := heldBeside a
    .fields (#[("@held", sessionPlain owner a.bare)] ++ arrays.map (fun (n, b) => (n, sessionPlain owner b)) ++ values)
  | _ => sessionPlain owner a

/-- A value of a session's call: an array as `sessionValue` gives it, any other as it is. -/
def sessionGiven (owner : Estimator) (v : Value) : Value := match v with
  | .array a => sessionValue owner a
  | other => other

/-- THE ONE CALL a session makes of what `path` names (a function, a class, a class's member): its arguments by position and
by name. The core binds them. -/
def sessionCall (owner : Estimator) (path : String) (positional : Array Value) (named : Kwargs) : IO Value :=
  let given (key : String) (v : Value) (isGiven : Bool) : Kwargs := if isGiven then #[(key, .tree v)] else #[]
  let what : Kwargs := #[("function", .text path)]
  callRich owner noSlot "function" Option.none Option.none Option.none 0 #[]
    (what ++ given "positional" (.list positional) (!positional.isEmpty) ++ given "arguments" (.fields named) (!named.isEmpty))
    #[] #[("outputs", 2), ("names", 0), ("leading", 4), ("classes", 0), ("state", 4)]

/-- A function's call made in session `owner`: every argument by its name, a list's arrays under one. The core binds them. -/
def functionIn (owner : Estimator) (path : String) (arrays : Array (String × Option NDArray)) (values : Kwargs) :
    IO Value := do
  let mut named : Array (String × Array Value) := #[]
  for (key, a) in arrays do
    if let some a := a then
      let v := sessionValue owner a
      match named.findIdx? (·.1 == key) with
      | some k => named := named.modify k fun (n, vs) => (n, vs.push v)
      | Option.none => named := named.push (key, #[v])
  let given := named.map (fun (n, vs) => (n, if vs.size == 1 then vs[0]! else Value.list vs)) ++
    values.filter (·.1 != "@session")
  functionAnswer (← sessionCall owner path #[] given)

/-- One call of the function at `path`; with a tensor of a `Session` in an array's or a value's place, the call is made in
that session and answers its tensors; with an object in an array's place, what goes with it is given too (lane w1325). (An
ordinary call tests nothing for either: the C file meets no tensor and no object.) -/
def function (slot : UInt32) (path : String) (arrays : Array (String × Option NDArray)) (values : Kwargs) :
    IO Value := do
  try
    functionCall slot path arrays values
  catch e =>
    let says (mark : String) : Bool := (e.toString.splitOn mark).length > 1
    let held := says "[@held]"
    if !held && !says "[@session]" then throw e
    match sessionOf? arrays values with
    | some owner => functionIn owner path arrays values
    | Option.none =>
      if !held then throw e
      let (lent, named) := withBeside arrays values
      functionCall slot path lent named

/-- `function` where the core takes some named values among the arrays (`numbers`: an orbit's `mu`, one number or one for each
body): an array given for one goes there as itself, a number as an array of rank 0 (in a session, the number it is), and
Python's None as an array not given. -/
def functionNumbers (slot : UInt32) (path : String) (arrays : Array (String × Option NDArray)) (numbers : Array String)
    (values : Kwargs) : IO Value :=
  let named := fun (key : String) => numbers.contains key
  let lent := arrays ++ values.filterMap fun (k, v) => match v with
    | .array a => if named k then some (k, some a) else Option.none
    | _ => Option.none
  let left := values.filter fun (k, v) => match v with
    | .array _ => !named k
    | .none => !named k
    | _ => true
  match sessionOf? lent left with
  | some owner => functionIn owner path lent left
  | Option.none =>
    let scalars := left.filterMap fun (k, v) => match v with
      | .float x => if named k then some (k, some (NDArray.ofFloatArray ⟨#[x]⟩ #[])) else Option.none
      | .int x => if named k then some (k, some (NDArray.ofFloatArray ⟨#[Float.ofInt x.toInt]⟩ #[])) else Option.none
      | _ => Option.none
    let rest := left.filter fun (k, v) => match v with
      | .float _ | .int _ => !named k
      | _ => true
    function slot path (lent ++ scalars) rest

-- (Deleted, lane w630a 2026-12-23: `functionShaped`, a function whose output is one RESULT field per key, genfix4
-- G4-1, whose one user was read_h5ad's `elements`; read_h5ad answers a SingleCellData now, task L7.)

/-- A function whose one argument travels as ONE TREE (the digest of any value; plan `tree_filled`): a numeric array
goes whole as `source`; any other value as one nested value under `paramKey` (the core writes its structure) and the
arrays inside it as the list `arrayKey`. -/
@[extern "ml_lean_function_filled"]
opaque functionFilled (slot : UInt32) (path source arrayKey paramKey : @& String) (value : @& Value)
    (values : @& Kwargs) : IO Value

/-- An array block entry. -/
def blockOne (key : String) (a : NDArray) : Array (String × NDArray) := #[(key, a)]

/-- An optional array block entry (absent: none). -/
def blockOpt (key : String) (a : Option NDArray) : Array (String × NDArray) :=
  match a with
  | some x => #[(key, x)]
  | Option.none => #[]

/-- A list of arrays under one key, in order. -/
def blockMany (key : String) (xs : Array NDArray) : Array (String × NDArray) := xs.map fun a => (key, a)

/-- Named arrays, under their own names (a method whose arrays are named, a construction's named arrays). -/
def blockNamed (xs : Array (String × NDArray)) : Array (String × NDArray) := xs

/-- Append an optional function input only when the caller supplied its buffer. -/
@[inline] def pushOptionalArray (xs : Array (String × Option NDArray)) (key : String) (a : Option NDArray) :
    Array (String × Option NDArray) :=
  match a with
  | none => xs
  | some x => xs.push (key, some x)

/-- A function's NAMED array list: each item under "key.name". -/
def listNamed (key : String) (xs : Array (String × NDArray)) : Array (String × Option NDArray) :=
  xs.map fun (n, a) => (key ++ "." ++ n, Option.some a)

/-- A function's answer with the copies the core wrote of the arrays it reads then writes (lane w682b:
`clip_grad_norm_`'s gradients, `NDArray.fresh`), after its outputs by name: a Lean array is a value, so the caller's is
never written and the written copy is returned. `single` names the one output of a function that has one (its answer
is that output itself); "" for a function of several (its answer is `Value.fields`). -/
def withWritten (v : Value) (single : String) (written : Array (String × Value)) : Value :=
  match v with
  | .fields fs => if single.isEmpty then .fields (fs ++ written) else .fields (#[(single, v)] ++ written)
  | other => .fields (#[(single, other)] ++ written)

/-- A parameter whose value goes as ONE nested value (a param grid, a JSON-text parameter): the core reads it whole. -/
def asTree (a : Arg) : Arg :=
  match a with
  | .given .none => a
  | .given (.tree v) => .given (.tree v)
  | .given v => .given (.tree v)
  | .unset => .unset

/-- A dict-delivered parameter (its dict form of named arrays, or one array): the arrays go in the construction's block
under their names, and the core takes them from the named block (lane adapters-thin, row 35: no counts are sent; the
core decides). Any other value is sent as it is. -/
def delivered (key : String) (a : Arg) : Arg × Array (String × NDArray) :=
  match a with
  | .given (.array x) => (.unset, #[(key, x)])
  | .given (.map kv) =>
    let named := kv.filterMap fun (k, v) => match k, v with
      | .text n, .array x => some (n, x)
      | _, _ => Option.none
    if named.size == kv.size && named.size > 0 then (.unset, named) else (a, #[])
  | other => (other, #[])

/-- The integer `i` as an argument (an index). -/
def intArg (i : Nat) : Arg := .given (Value.ofNatural i)

/-- The value of an argument (`unset`: none). -/
def argValue : Arg → Value
  | .given v => v
  | .unset => .none

/-- lane w664 (the manifest's class-level "varargs": `Sequential.ofLayers #[l1, l2, l3]`): the items as the ONE
unnamed estimator-list value the parameter's field sends (`.estimators #[] items`: the same C call), the field as the
caller set it when there is no item; the items and the field both given are refused (one would be dropped). Once per
construction; the items are declarations the core copies. -/
def itemsArg (cls key : String) (items : Array Estimator) (field : Arg) : IO Arg :=
  if items.isEmpty then pure field
  else match field with
    | .unset => pure (.given (.estimators #[] (items.map NestedEstimator.model)))
    -- (lane w664a: the words every language's varargs form refuses it with)
    | .given _ => throw (IO.userError s!"TypeError: {cls}() got {key} twice: as the arguments and by name; give them once")

/-- lane w664a (the manifest's "sequence_of": `Sequential.size` / `Sequential.get`): the items of a list or tuple
answer as the core nested it (the method's `Value`), none for any other answer. Nothing is counted or built here. -/
def itemsOf : Value → Array Value
  | .list v => v
  | .tuple v => v
  | _ => #[]

-- (Deleted, lane thin3-g3: nulEnd, textForm and textForms, a function output's U8 bytes as a String without its
-- trailing NULs (utf8 / json) or as a bool array (bool). The core answers such an output as ONE TEXT value or as
-- MOJOLEARN_DTYPE_BOOL (thin2-core row 32: core/function_call.mojo `_nest_outputs`), which the C file reads as
-- `Value.text` / a bool NDArray.)

-- `lane`: the generated verify's (the manifest's verify_all, or what `verifyLane` answered)
@[extern "ml_lean_verify"]
opaque verifyIn (coverage : UInt8) (flags : UInt32) (lane : Int64) : IO Value

/-- The core verify over every lane (its call form before the optional verify test: unchanged for existing callers). -/
def verify (coverage : UInt8) (flags : UInt32) : IO Value := verifyIn coverage flags (-1 : Int64)

/-- The lane of the verify test named `test` (mojolearn_verify_find: an unknown name is refused in the core's words). -/
@[extern "ml_lean_verify_lane"]
opaque verifyLane (test : @& String) : IO Int64

/-- Column `name` of a result's fields as texts (the verify's tables). -/
def columnTexts (v : Value) (name : String) : Array String :=
  match v.field? name with
  | some (.texts a) => a
  | some (.text s) => #[s]
  | _ => #[]

/-- Column `name` of a result's fields as integers (the verify's tables). -/
def columnInts (v : Value) (name : String) : Array Int64 :=
  match v.field? name with
  | some (.array a) => (Array.range a.size).map fun i => a.getInt i.toUSize
  | some (.int i) => #[i]
  | _ => #[]

/-! THE CONTAINERS (lane adapters-thin, THE CORE FORMS of tools/ops/adapter_templates/plan.py): the core answers a
tuple, a list, rows of a flat read, a CSR matrix and a function output cut by its sizes as a NESTED RESULT, which the C
file's one reader (c/mojolearn_lean.c `ml_result_value`) answers as `Value.tuple` / `.list` / `.fields` / a CSR
`NDArray`; nothing here pairs, zips or squares. (Deleted: natOf, csrRecord, slice, lengthsOf, shapeOutputs; lane
adopt-jl-lean, core-forms B1: containDict and typedItem, the one map built from two reads: a STATE attribute keyed by
another is the core's NAMED_STATES answer.) (Deleted, lane thin5-g3: `contain` and `typedItems`, the flat list of the
records / named / ragged containers: the core writes them nested for every language, read by the same reader.) -/

/-- The items of a read in Python's row-major order: an array's elements (an integer dtype as `.int`, a bool as
`.bool`, text as `.text`, any other dtype as `.float`), a list's or tuple's items, a number alone as one item. -/
def items (v : Value) : Array Value :=
  match v with
  | .array a =>
    match a.dtype with
    | .text => (a.strings?.getD #[]).map Value.text
    | .bool => (Array.range a.size).map fun i => Value.bool (a.getInt i.toUSize != 0)
    | .i32 | .i64 | .u8 | .u32 | .i8 | .i16 | .u16 | .u64 | .datetime | .timedelta =>
      (Array.range a.size).map fun i => Value.int (a.getInt i.toUSize)
    | _ => (Array.range a.size).map fun i => Value.float (a.getFloat i.toUSize)
  | .list xs => xs
  | .tuple xs => xs
  | .numbers f => (Array.range f.size).map fun i => Value.float (f.get! i)
  | .integers xs => xs.map Value.int
  | .texts xs => xs.map Value.text
  | other => #[other]


-- (Deleted, lane adopt-jl-lean, core-forms B1: containDict, a STATE read keyed by a second read's values: the core
-- answers a keyed state attribute as NAMED_STATES in its one present RESULT, read as fields by key.)

-- (Deleted, lane thin5-g3: withoutOutputs, a function's answer filtered of its `sizes` outputs: the core leaves them
-- out of the RESULT itself, core/function_call.mojo `_nest_outputs`.)

/-- A method's answer read from the core a WINDOW at a time (thin-g3; the manifest's "iterated": LeavePOut.split over
split_window, as Python's generator, C++'s and Rust's `Windows`, Julia's lazy sequence): `for (train, test) in ← m.split
X do ...` asks the core for the splits `chunk` at a time and yields each split as the core answers it, a (train, test)
pair of row-index arrays (lane thin3-g3: the core answers a window as a list of (train, test) tuples, thin2-core item 2;
no window is cut here). Only the window starts are counted here; the splits are the core's. -/
structure Windows where
  /-- The window method: the answer of at most `size` splits from position `start`. -/
  window : (start size : Nat) → IO Value
  /-- The number of splits in all (the core's count, read once). -/
  total : Nat
  /-- The most splits one window holds. -/
  chunk : Nat

instance : ForIn IO Windows (Value × Value) where
  forIn w b f := do
    let step := max w.chunk 1
    let mut acc := b
    for k in [0:(w.total + step - 1) / step] do  -- driver-loop: over the windows (one core call each)
      let window ← w.window (k * step) step
      -- (thin4-g3 audit: a window that is not the core's list of pairs is refused in words, never walked as empty)
      let pairs ← match window with
        | .list ps => pure ps
        | other => throw (IO.userError s!"mojolearn (Lean 4 adapter): a window is not a list of splits: {other.render}")
      for pair in pairs do  -- driver-loop: over one window's splits (the core's pairs, no copy)
        match pair with
        | .tuple #[train, test] =>
          match ← f (train, test) acc with
          | .done a => return a
          | .yield a => acc := a
        | other =>
          throw (IO.userError s!"mojolearn (Lean 4 adapter): a window split is not a (train, test) pair: {other.render}")
    return acc

/-- The count a count method answers: the core answers it as an int64 (an int, or an integer array of one element),
read exactly. (Was: a negative count read as 0 and a float count truncated, in silence: a rule of this adapter's own.
A value a `Nat` cannot hold exactly is no count, and is said so.) -/
def countOf (v : Value) : IO Nat :=
  let exact (i : Int) : IO Nat :=
    if i < 0 then throw (IO.userError s!"mojolearn (Lean 4 adapter): the core answered the count {i}") else pure i.toNat
  match v with
  | .int i => exact i.toInt
  | .array a =>
    match a.dtype with
      | .f32 | .f64 => throw (IO.userError s!"mojolearn (Lean 4 adapter): expected one int64 count, got {v.render}")
      | _ => if a.size != 1 then throw (IO.userError s!"mojolearn (Lean 4 adapter): expected one count, got {v.render}")
             else exact (a.getInt 0).toInt
  | other => throw (IO.userError s!"mojolearn (Lean 4 adapter): expected a count, got {other.render}")

-- (Deleted, lane runtime-decisions: seriesOfNd, seriesOf, exogRows and exogFrom, the regressors' layout by the series
-- count; the core takes exog in any rank: core/member_call_forms.mojo member_call_exog, tsa/forecast_member.mojo
-- forecast_exog_rows.)

-- (Deleted, lane thin6-g3: boolsOf, a function's scalar I64 flags made `.bool` by the plan's names. The core answers
-- such a flag as MOJOLEARN_DTYPE_BOOL (thin6-core M3), read by the C file as `Value.bool`.)

/-- A NEW state handle a function answered, of member family `family`, as an `Estimator` that owns it (`.none` for 0). -/
@[extern "ml_lean_adopt"]
opaque adopt (family handle : Int64) : IO Value

/-- The state handle an `Estimator` holds (compared with a function's answered handle). -/
@[extern "ml_lean_state_handle"]
opaque stateHandle (e : @& Estimator) : Int64

/-- lane forms-b round 2 (wiring-core's function output keys): each output in `states` (plan `state_rows_outputs`), NEW
states the core answers as int64 rows (family, handle) (lane thin3-g3, thin2-core rows 16-17: the core pairs them and
leaves the families output out), as a list of models that own them (handle 0: `.none`); each `(output, family, given
param)` scalar handle as a model, the caller's own `Estimator` when it is the handle given as that param (never adopted
twice), 0 as `.none`. Ownership only. -/
def functionStates (states : Array String) (handles : Array (String × Int64 × String)) (given : Kwargs)
    (v : Value) : IO Value := do
  let _ := given  -- Retained for callers of this helper. Marked outputs already hold their input object.
  match v with
  | .fields fs =>
    let mut out : Array (String × Value) := #[]
    for (k, x) in fs do
      if states.contains k then
        out := out.push (k, ← stateRows x)
      else
        match handles.find? (·.1 == k) with
        | some (_, fam, _) => out := out.push (k, ← answeredHandle fam x)
        | Option.none => out := out.push (k, x)
    return .fields out
  | other =>
    if states.size > 0 then stateRows other
    else match handles[0]? with
      | some (_, fam, _) => answeredHandle fam other
      | Option.none => return other
where
  stateRows (x : Value) : IO Value := do
    match x with
    | .none => return .none
    | _ =>
      let words := items x
      let mut models : Array Value := #[]
      for j in [0:words.size / 2] do  -- driver-loop: over the answered states (one adoption each)
        let fam := match words[2 * j]! with | .int i => i | _ => 0
        let h := match words[2 * j + 1]! with | .int i => i | _ => 0
        models := models.push (← adopt fam h)
      return .list models
  answeredHandle (fam : Int64) (x : Value) : IO Value := do
    if let .estimator _ := x then return x
    let h := match x with
      | .int i => i
      | .array a => a.getInt 0
      | _ => 0
    if h == 0 then return .none
    adopt fam h

/-- audit w632a: the ONE new state a function answered (its one "state" output, the core's [family, handle] words:
read_h5ad's adata, import_model's program, importers.onnx.read's graph) as the `Estimator` that owns it (freed once,
by its finalizer); refused in words when the call answered none. The generated function returns it as the model of its
class (`⟨e⟩`), as Python's returns its object. Ownership only: one adoption per call. -/
def oneState (path : String) (v : Value) : IO Estimator := do
  let x : Value := match v with
    | .fields fs => (fs[0]?.map (·.2)).getD Value.none
    | other => other
  let words := items x
  let fam : Int64 := match words[0]? with
    | some (.int i) => i
    | _ => 0
  let h : Int64 := match words[1]? with
    | some (.int i) => i
    | _ => 0
  if words.size != 2 || h == 0 then
    throw (IO.userError s!"RuntimeError: mojolearn: {path} answered no new state")
  match (← adopt fam h) with
  | .estimator e => return e
  | other => throw (IO.userError s!"RuntimeError: mojolearn: {path}'s new state is not a model: {other.render}")

/-- A whole argument's C-only parts (a record such as `read_smiles`' result, given as its named arrays): each a
function array under its own name. -/
def parts (xs : Array (String × NDArray)) : Array (String × Option NDArray) :=
  xs.map fun (n, a) => (n, Option.some a)

end Runtime

namespace Estimator

/-- Makes estimator `name` (its Python class name, or a named constructor's "Class.method") from named values (and its
construction's named arrays, `block`): the dynamic form of the generated constructors. -/
def make (name : String) (args : Kwargs := #[]) (block : Array (String × NDArray) := #[]) : IO Estimator :=
  Runtime.constructWith name args Option.none block .none "" 0

/-- Makes the model another framework describes (`framework` "parsnip": its model name, its mode and its arguments by
that framework's names, `set_engine()`'s by the estimator's): the core chooses the estimator and converts the values. -/
def makeFramework (framework model mode : String) (args : Kwargs := #[]) : IO Estimator :=
  Runtime.newFramework framework model mode args

/-- Fits on `X` (and `y`, `sampleWeight` where the estimator takes them): the dynamic form of the generated `fit`.
`classes`: `y` given as class codes `0 .. classes-1` with their count (the C library's form); 0 (the default) for `y`
as you hold it. -/
def fit (e : Estimator) (X : NDArray) (y : Option NDArray := Option.none) (sampleWeight : Option NDArray := Option.none)
    (kwargs : Kwargs := #[]) (classes : Nat := 0) : IO Unit := do
  let _ ← Runtime.callClasses e Runtime.noSlot "fit" (some X) y sampleWeight kwargs classes.toUInt32

/-- Calls method `method` by its Python name (`predict`, `transform`, `fit_transform`, ...): the dynamic form of the
generated methods. `classes`: a fit's `y` as class codes with their count, as `fit`'s. -/
def call (e : Estimator) (method : String) (X : Option NDArray := Option.none) (y : Option NDArray := Option.none)
    (sampleWeight : Option NDArray := Option.none) (kwargs : Kwargs := #[]) (classes : Nat := 0) : IO Value :=
  Runtime.callClasses e Runtime.noSlot method X y sampleWeight kwargs classes.toUInt32

/-- A fitted attribute by its Python name (`coef_`, a search's `cv_results_`): the core answers its form. -/
def attr (e : Estimator) (name : String) : IO Value :=
  Runtime.attr e name

/-- Assigns fitted attribute `name` (Python's `est.components_ = A`): taken for an attribute the estimator declares
assignable, at its current shape (IncrementalPCA's `components_`, KernelPCA's `eigenvectors_`, ...); the next call uses
it. Any other is refused in Python's words. The values are copied. -/
def setAttr (e : Estimator) (name : String) (a : NDArray) : IO Unit := Runtime.setAttr e name a

/-- scikit-learn's `set_params`: the named values replace the model's own (`a__b` keys reach a nested estimator). -/
def setParams (e : Estimator) (kwargs : Kwargs) : IO Unit := Runtime.setParams e kwargs

/-- scikit-learn's `get_params()[key]`. A nested estimator (or a list of them, or a nested value) is the value you gave,
as Python's `get_params` returns the same object; a deep key (`estimator__alpha`) is answered by the core. -/
def getParam (e : Estimator) (key : String) : IO Value := Runtime.getParam e key

/-- The arrays the model keeps (an optimizer's parameters): the core writes them in place at each step, so read them
here after a step; do not share them with other code meanwhile. -/
def held (e : Estimator) : IO (Array NDArray) := Runtime.held e

/-- scikit-learn's `get_params(deep)`: every key the core lists with its value, in one core call (a model, a list of
models or a nested value given answers as given; a dict value is a `Value.fields` by key). -/
def getParams (e : Estimator) (deep : Bool := true) : IO (Array (String × Value)) :=
  Runtime.getParamsAll e (if deep then 1 else 0)

/-- scikit-learn's `clone`: a new unfitted model with the same parameters. -/
def clone (e : Estimator) : IO Estimator := Runtime.clone e

/-- The Python class name of the model. -/
def className (e : Estimator) : IO String := Runtime.className e

/-- The fitted digest (64 hex digits): the same on every device in identical mode. -/
def digest (e : Estimator) : IO String := Runtime.digest e 0

/-- The digest of the training records (iteration counts, losses). -/
def trainingDigest (e : Estimator) : IO String := Runtime.digest e 1

/-- 'identical' or 'fast': the numeric mode the model runs in. -/
def numericModeUsed (e : Estimator) : IO String := do return (← Runtime.used e)[2]!

/-- 'cpu', 'metal', 'cuda' or 'hip': the vendor the model runs on. -/
def vendorUsed (e : Estimator) : IO String := do return (← Runtime.used e)[1]!

/-- The model's whole state (fitted or not) as bytes, for `loadState`. -/
def saveState (e : Estimator) : IO ByteArray := Runtime.save e 0

/-- A model from `saveState`'s bytes; refused unless of class `expected` ("" any). -/
def loadState (bytes : ByteArray) (expected : String := "") : IO Estimator := Runtime.loadState bytes expected 0

/-- The Python class name `saveState`'s bytes hold (the state carries its class; nothing is made). -/
def stateClass (bytes : ByteArray) : IO String := Runtime.stateClass bytes

/-- The model file bytes (the format Python's `save` writes): write them with `IO.FS.writeBinFile`. -/
def saveModel (e : Estimator) : IO ByteArray := Runtime.save e 1

/-- A fitted model from model file bytes; refused unless of class `expected` ("" any). -/
def loadModel (bytes : ByteArray) (expected : String := "") : IO Estimator := Runtime.loadState bytes expected 1

/-- The format tag of model file bytes (`saveModel`'s), without loading them. -/
def modelFormat (bytes : ByteArray) : IO String := Runtime.modelFormat bytes

/-- Calls method `method` by its Python name with its declared arrays (`block`: (key, NDArray), e.g. Embedding's
`ids`) and answers every output: one output itself, several a `Value.fields` (the dynamic form of the generated methods
that take arrays). The arrays are lent for the call; keep them while the model may still read them (a layer's forward
input until its backward). `classes` (as `call`'s): a fit's `y` given as class codes `0 .. classes-1` with their count,
passed as mojolearn_member_call_named's reserved keyword "__classes__" (lane del-g3, core12); 0 for `y` as you hold it. -/
def callArrays (e : Estimator) (method : String) (X : Option NDArray := Option.none) (y : Option NDArray := Option.none)
    (sampleWeight : Option NDArray := Option.none) (kwargs : Kwargs := #[]) (block : Array (String × NDArray) := #[])
    (classes : Nat := 0) : IO Value :=
  let kw := if classes > 0 then kwargs.push ("__classes__", Value.ofNatural classes) else kwargs
  Runtime.callRich e Runtime.noSlot method X y sampleWeight 0 #[] kw block #[]

end Estimator

/-- An estimator of a `Session` (lane w897): `let pca ← PCA.newIn s { nComponents := 3 }`, then `let _ ← pca.fit #[x]` and
`let z ← pca.transform #[x]`. Its methods take what the class's take, in the reference's order: a tensor of the session, an
array, any `Value` (what is given by name in `kwargs`, by Python name), and answer tensors: each call is a node of the
session. Its state is a value of the session too, so a saved program carries it. The core binds the arguments, and refuses
what the class does not have in its own words. -/
structure SessionEstimator where
  /-- The session. -/
  owner : Estimator
  /-- The class's name. -/
  cls : String
  /-- The tensor of the session that is the estimator now (its id). -/
  id : IO.Ref Int64

namespace SessionEstimator

/-- The estimator that is tensor `k` of a session's call. -/
def ofParts (owner : Estimator) (got : Value) (k : Nat) : IO SessionEstimator := do
  match (Runtime.sessionParts got).1[k]? with
  | some (_, cls, .tensor _ id) =>
    if cls.isEmpty then throw (IO.userError s!"TypeError: output {k} of the call is no estimator")
    else return { owner := owner, cls := cls, id := (← IO.mkRef id) }
  | _ => throw (IO.userError s!"TypeError: the call answered no output {k}")

/-- The estimator `cls` made in a session from its settings by Python name (`PCA.newIn`). -/
def make (owner : Estimator) (cls : String) (settings : Kwargs) : IO SessionEstimator := do
  ofParts owner (← Runtime.sessionCall owner cls #[] settings) 0

/-- What `path` names, called as its reference writes it, `args` by position in the reference's order and `kwargs` by its
names: `SessionEstimator.callIn s "fft.rfft" #[x, 8]` is `s.fft.rfft(x, 8)`. Lean has no attribute whose name is read at run
time, and a member a function would write every wrapper twice: the path is a text. -/
def callIn (session : Estimator) (path : String) (args : Array Value := #[]) (kwargs : Kwargs := #[]) : IO Value := do
  Runtime.functionAnswer (← Runtime.sessionCall session path (args.map (Runtime.sessionGiven session))
    (kwargs.map fun (key, v) => (key, Runtime.sessionGiven session v)))

/-- The class made in a session as its reference writes it: `SessionEstimator.makeIn s "KMeans" #[4]` is `s.KMeans(4)`. -/
def makeIn (session : Estimator) (cls : String) (args : Array Value := #[]) (kwargs : Kwargs := #[]) :
    IO SessionEstimator := do
  ofParts session (← Runtime.sessionCall session cls (args.map (Runtime.sessionGiven session))
    (kwargs.map fun (key, v) => (key, Runtime.sessionGiven session v))) 0

/-- The tensor of the session that is the estimator now: what another call, or another estimator as a setting, is given for
it: `GridSearchCV.newIn s { estimator := (← ridge.tensor), paramGrid := grid }`. It goes there as it is, its fit with it. -/
def tensor (e : SessionEstimator) : IO Value := return .tensor e.owner (← e.id.get)

/-- The answer of member `name` as the core gave it, the estimator's new state kept. -/
def ask (e : SessionEstimator) (name : String) (args : Array Value) (kwargs : Kwargs) : IO Value := do
  let got ← Runtime.sessionCall e.owner (e.cls ++ "." ++ name)
    (#[← e.tensor] ++ args.map (Runtime.sessionGiven e.owner))
    (kwargs.map fun (key, v) => (key, Runtime.sessionGiven e.owner v))
  match (Runtime.sessionParts got).2 with
  | some (.tensor _ id) => e.id.set id
  | _ => pure ()
  return got

/-- The call of member `name` of the class: `args` by position, `kwargs` by Python name. -/
def call (e : SessionEstimator) (name : String) (args : Array Value := #[]) (kwargs : Kwargs := #[]) : IO Value := do
  Runtime.functionAnswer (← e.ask name args kwargs)

/-- A fitted attribute, by its Python name. One that is texts (`feature_names_in_`) answers them, as a method that answers
texts does. -/
def attribute (e : SessionEstimator) (name : String) : IO Value := e.call name

/-- A fitted attribute that is an estimator (`search.model "best_estimator_"`), or item `k` of one that is a list. -/
def model (e : SessionEstimator) (name : String) (k : Nat := 0) : IO SessionEstimator := do
  ofParts e.owner (← e.ask name #[] #[]) k

end SessionEstimator

/-- The loaded library's column: #[device, vendor, mode] ("cpu", "cpu", "identical"). -/
def column : IO (Array String) := Runtime.column

/-- The Mojolearn version the loaded library was built with. -/
def version : IO String := Runtime.version

/-! THE GENERATED CLASSES' COMMON DECLARATIONS (thin-g3, adapters-dedup Layer 2, the compact form): every generated class
`E` (lean/Mojolearn/Generated) declares inside `namespace E` the same scikit-learn methods over its `model`; one macro
line each writes them, with the names, signatures and docs the template wrote one by one. The names are the caller's
(`mkIdent`, no macro scope): `E.setParams`, `E.loadState`, ... as before; `Params` is the class's own structure. -/

open Lean in
/-- `mojolearn_common E "Name"` (inside `namespace E`): `setParams`, `getParam`, `getParams`, `clone`, `digest`,
`trainingDigest`, `numericModeUsed`, `vendorUsed`, `setAttr`, `saveState` and `loadState` of the generated class `E` whose Python
name is "Name". -/
macro "mojolearn_common " E:ident name:str : command => do
  let params := mkIdent `Params
  -- (the binder names `p` and `kwargs` are made unhygienic with mkIdent, as `new`'s are: a quoted binder name gets
  -- the macro's scope, and a caller's named argument `(kwargs := ...)` is then "Invalid argument name")
  let pId := mkIdent `p
  let kwargsId := mkIdent `kwargs
  `(
  /-- scikit-learn's `set_params`: the given fields replace the model's own (a fit is kept where the core can carry it). -/
  def $(mkIdent `setParams) (m : $E) ($pId : $params := {}) ($kwargsId : Kwargs := #[]) : IO Unit :=
    Runtime.setParams m.model (Runtime.given ($pId).toArgs $kwargsId)
  /-- scikit-learn's `get_params()[key]`, by Python name. -/
  def $(mkIdent `getParam) (m : $E) (key : String) : IO Value := m.model.getParam key
  /-- scikit-learn's `get_params(deep)`. -/
  def $(mkIdent `getParams) (m : $E) (deep : Bool := true) : IO (Array (String × Value)) := m.model.getParams deep
  /-- scikit-learn's `clone`: a new unfitted model of this class with the same parameters. -/
  def $(mkIdent `clone) (m : $E) : IO $E := do return ⟨← m.model.clone⟩
  /-- The fitted digest (64 hex digits): the same on every device in identical mode. -/
  def $(mkIdent `digest) (m : $E) : IO String := m.model.digest
  /-- The digest of the training records. -/
  def $(mkIdent `trainingDigest) (m : $E) : IO String := m.model.trainingDigest
  /-- 'identical' or 'fast': the numeric mode the model runs in. -/
  def $(mkIdent `numericModeUsed) (m : $E) : IO String := m.model.numericModeUsed
  /-- 'cpu', 'metal', 'cuda' or 'hip': the vendor the model runs on. -/
  def $(mkIdent `vendorUsed) (m : $E) : IO String := m.model.vendorUsed
  /-- Assigns a fitted attribute by Python name (one the estimator declares assignable, at its current shape). -/
  def $(mkIdent `setAttr) (m : $E) (name : String) (a : NDArray) : IO Unit := m.model.setAttr name a
  /-- The model's whole state (fitted or not) as bytes, for `loadState`. -/
  def $(mkIdent `saveState) (m : $E) : IO ByteArray := m.model.saveState
  /-- A model of this class from `saveState`'s bytes (refused for another class). -/
  def $(mkIdent `loadState) (bytes : ByteArray) : IO $E := do return ⟨← Estimator.loadState bytes $name⟩)

/-- `/-- doc -/ mojolearn_model E` (lane thin4-g3, docs-once): the generated class `E`, a structure of one field `model`
(the core's state, with its field doc) and its coercion to `Estimator`; the class doc given is the structure's. -/
macro doc:docComment "mojolearn_model " E:ident : command =>
  `($doc:docComment
  structure $E where
    /-- The core's state of this model (the dynamic `Estimator` API reads it too). -/
    model : Estimator
  instance : Coe $E Estimator := ⟨fun m => m.model⟩)

open Lean in
/-- `mojolearn_new E "Name"` (lane thin4-g3, docs-once; inside `namespace E`, a class made from its parameters alone):
`new`, ONE construction by name of "Name" from `Params` and `kwargs`. Its doc names the class (lane thin5-g3): a plain
doc comment node is the `/--` atom and the atom of the body with its closing `-/` (Init/Meta/Defs.lean
`TSyntax.getDocString`, Lean/Parser/Term.lean `docComment`), built here from "Name". -/
macro "mojolearn_new " E:ident name:str : command => do
  let params := mkIdent `Params
  -- (the binder names `p` and `kwargs` are made unhygienic with mkIdent: a quoted binder name gets the macro's scope,
  -- and a caller's named argument `Ridge.new (kwargs := ...)` was "Invalid argument name `kwargs`")
  let pId := mkIdent `p
  let kwargsId := mkIdent `kwargs
  let doc : TSyntax `Lean.Parser.Command.docComment := ⟨(mkNode `Lean.Parser.Command.docComment
    #[mkAtom "/--", mkAtom s!" A new `{name.getString}` from its parameters (and `kwargs`, by Python name). -/"]).raw⟩
  `(
  $doc:docComment
  def $(mkIdent `new) ($pId : $params := {}) ($kwargsId : Kwargs := #[]) : IO $E := do
    return ⟨← Runtime.construct $name (Runtime.given ($pId).toArgs $kwargsId) Option.none⟩
  /-- The same class made in a `Session`, from the same parameters: an estimator whose methods take and answer the
  session's tensors (`SessionEstimator`). -/
  def $(mkIdent `newIn) (session : Estimator) ($pId : $params := {}) ($kwargsId : Kwargs := #[]) :
      IO SessionEstimator :=
    SessionEstimator.make session $name (Runtime.given ($pId).toArgs $kwargsId))

open Lean in
/-- `mojolearn_model_file E "Name"` (inside `namespace E`, a class the model file serves): `saveModel` and
`loadModel`. -/
macro "mojolearn_model_file " E:ident name:str : command =>
  `(
  /-- The model file bytes (the format Python's `save` writes). -/
  def $(mkIdent `saveModel) (m : $E) : IO ByteArray := m.model.saveModel
  /-- A fitted model of this class from model file bytes (refused for another class). -/
  def $(mkIdent `loadModel) (bytes : ByteArray) : IO $E := do return ⟨← Estimator.loadModel bytes $name⟩)

end Mojolearn

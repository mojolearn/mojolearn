/-
SPDX-License-Identifier: Apache-2.0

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
  deriving Repr, BEq, DecidableEq, Inhabited

namespace DType

/-- The bytes of one element (`text`: one byte of the NUL-separated values). -/
def size : DType → Nat
  | .f32 => 4 | .f64 => 8 | .i32 => 4 | .i64 => 8 | .u8 => 1 | .text => 1 | .f16 => 2 | .bf16 => 2 | .u32 => 4
  | .i8 => 1 | .c64 => 8 | .c128 => 16 | .bool => 1 | .i16 => 2 | .u16 => 2 | .u64 => 8 | .datetimeNs => 8

/-- The dtype's name in the manifest's words ("F32", "I64", ...). -/
def name : DType → String
  | .f32 => "F32" | .f64 => "F64" | .i32 => "I32" | .i64 => "I64" | .u8 => "U8" | .text => "TEXT" | .f16 => "F16"
  | .bf16 => "BF16" | .u32 => "U32" | .i8 => "I8" | .c64 => "C64" | .c128 => "C128" | .bool => "BOOL"
  | .i16 => "I16" | .u16 => "U16" | .u64 => "U64" | .datetimeNs => "DATETIME_NS"

end DType

/-- The storage of an `NDArray`: bytes, or (float64) a `FloatArray`. Both are Lean's unboxed scalar arrays, which the
core reads and writes in place. -/
inductive Buffer where
  | bytes (b : ByteArray)
  | floats (f : FloatArray)
  deriving Inhabited

/-- A dense, row-major array: its storage, its extents (axis 0 first) and its element type. Float32, int32, int64 and
the other fixed-width types are a `ByteArray` of little-endian elements; float64 may be a `FloatArray`; `text` is the
values' UTF-8 bytes, each followed by a NUL byte (`NDArray.ofStrings`). An array is handed to the core by pointer: the
core converts a dtype it does not take as given once, never the adapter. -/
structure NDArray where
  buffer : Buffer
  shape : Array Nat
  dtype : DType
  deriving Inhabited

namespace NDArray

/-- A float64 array over a `FloatArray` (no copy); a vector unless `shape` says otherwise. -/
def ofFloatArray (a : FloatArray) (shape : Array Nat := #[a.size]) : NDArray := ⟨.floats a, shape, .f64⟩

/-- An array over raw little-endian bytes of `dtype` (no copy). -/
def ofBytes (b : ByteArray) (dtype : DType) (shape : Array Nat) : NDArray := ⟨.bytes b, shape, dtype⟩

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

/-- Text values (class labels, names) in the core's TEXT form: each value's UTF-8 bytes and a NUL, back to back (the
one packing copy). A value holding a NUL character cannot be passed and is refused. -/
def ofStrings (xs : Array String) : Except String NDArray := do
  let mut b := ByteArray.empty
  for s in xs do
    if s.any (· == '\x00') then throw s!"NDArray.ofStrings: the value {repr s} holds a NUL character"
    b := b ++ s.toUTF8
    b := b.push 0
  return ⟨.bytes b, #[xs.size], .text⟩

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
  | .bytes _ => none

/-- The text values of a `text` array. -/
def strings? (a : NDArray) : Option (Array String) :=
  match a.buffer, a.dtype with
  | .bytes b, .text => some ((String.fromUTF8! b).splitOn "\x00" |>.toArray |>.pop)
  | _, _ => none

instance : ToString NDArray where
  toString a := s!"NDArray({a.dtype.name}, {a.shape})"

end NDArray

/-- A state of the core (an estimator, a specification, a splitter...): an opaque handle the core owns, freed exactly
once when the Lean object is dropped. -/
opaque EstimatorPointed : NonemptyType
/-- A state of the core (see `EstimatorPointed`). -/
def Estimator : Type := EstimatorPointed.type
instance : Nonempty Estimator := EstimatorPointed.property

/-- A member of a list of estimators (a meta-estimator's `estimators`): a model, or scikit-learn's 'drop' /
'passthrough'. -/
inductive Nested where
  | model (e : Estimator)
  | drop
  | passthrough

/-- A value that crosses to or from the core: Python's None, int, float, bool and str; a tuple of numbers
(`numbers`); exact integers, texts; an array; a dict (`map`); a nested estimator or a list of them; a nested value
sent whole (`tree`, Python's lists and dicts of anything: a param grid); byte strings. `list`, `tuple` and `fields`
come back from the core (a list attribute, a result's named fields); a `list`, `tuple` or `map` of nested values given
as a parameter is sent as one nested value. The C file reads this layout: do not reorder the constructors. -/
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
  | estimators (names : Array String) (items : Array Nested)
  | tree (v : Value)
  | bytes (v : Array ByteArray)
  | list (v : Array Value)
  | tuple (v : Array Value)
  | fields (v : Array (String × Value))

instance : Inhabited Value := ⟨.none⟩

/-- Keywords given by name: `#[("tol", 1e-4), ("solver", "eig")]`. -/
abbrev Kwargs := Array (String × Value)

instance {n : Nat} : OfNat Value n := ⟨.int (OfNat.ofNat n)⟩
instance : OfScientific Value := ⟨fun m s e => .float (OfScientific.ofScientific m s e)⟩
instance : Neg Value := ⟨fun
  | .int i => .int (-i)
  | .float f => .float (-f)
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

/-- A texts answer (one text as a list of one). -/
def texts? : Value → Option (Array String)
  | .texts a => some a
  | .text s => some #[s]
  | _ => Option.none

/-- Field `name` of a result's fields. -/
def field? (v : Value) (name : String) : Option Value :=
  match v with
  | .fields fs => (fs.find? (·.1 == name)).map (·.2)
  | _ => Option.none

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

instance : ToString Value := ⟨render⟩

/-- The array of an answer, or the IO error naming what came instead. -/
def toNDArray (v : Value) : IO NDArray :=
  match v with
  | .array a => pure a
  | other => throw (IO.userError s!"mojolearn (Lean adapter): expected an array, got {other.render}")

/-- The number of an answer, or the IO error naming what came instead. -/
def toFloat (v : Value) : IO Float :=
  match v.float? with
  | some f => pure f
  | Option.none => throw (IO.userError s!"mojolearn (Lean adapter): expected a number, got {v.render}")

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
instance {n : Nat} : OfNat Arg n := ⟨.given (.int (OfNat.ofNat n))⟩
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

/-- Records the schema hash the generated files were written from (the load refuses a library of another). -/
@[extern "ml_lean_expect_schema"]
opaque expectSchema (hash : UInt64) : IO Unit

/-- Loads the core library now (it is loaded at the first call otherwise); answers its path. -/
@[extern "ml_lean_load"]
opaque load : IO String

@[extern "ml_lean_construct"]
opaque construct (name : @& String) (values : @& Kwargs) (data : @& Option NDArray) : IO Estimator

@[extern "ml_lean_call"]
opaque call (e : @& Estimator) (slot : UInt32) (method : @& String) (X y w : @& Option NDArray)
    (kwargs : @& Kwargs) : IO Value

@[extern "ml_lean_attribute"]
opaque attribute (e : @& Estimator) (name : @& String) (result : UInt8) : IO Value

@[extern "ml_lean_set_params"]
opaque setParams (e : @& Estimator) (values : @& Kwargs) : IO Unit

@[extern "ml_lean_get_param"]
opaque getParam (e : @& Estimator) (key : @& String) : IO Value

@[extern "ml_lean_param_names"]
opaque paramNames (e : @& Estimator) (deep : UInt8) : IO (Array String)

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

/-- A method's core words by name: #[op, fit_output, inputs, output, output dtype, role, query]. -/
@[extern "ml_lean_method_info"]
opaque methodInfo (cls method : @& String) : IO (Array Int64)

@[extern "ml_lean_function"]
opaque function (slot : UInt32) (path : @& String) (arrays : @& Array (String × Option NDArray))
    (values : @& Kwargs) : IO Value

@[extern "ml_lean_verify"]
opaque verify (coverage : UInt8) (flags : UInt32) : IO Value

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

end Runtime

namespace Estimator

/-- Makes estimator `name` (its Python class name) from named values: the dynamic form of the generated
constructors. -/
def make (name : String) (args : Kwargs := #[]) : IO Estimator := Runtime.construct name args Option.none

/-- Fits on `X` (and `y`, `sampleWeight` where the estimator takes them): the dynamic form of the generated `fit`. -/
def fit (e : Estimator) (X : NDArray) (y : Option NDArray := Option.none) (sampleWeight : Option NDArray := Option.none)
    (kwargs : Kwargs := #[]) : IO Unit := do
  let _ ← Runtime.call e Runtime.noSlot "fit" (some X) y sampleWeight kwargs

/-- Calls method `method` by its Python name (`predict`, `transform`, `fit_transform`, ...): the dynamic form of the
generated methods. -/
def call (e : Estimator) (method : String) (X : Option NDArray := Option.none) (y : Option NDArray := Option.none)
    (sampleWeight : Option NDArray := Option.none) (kwargs : Kwargs := #[]) : IO Value :=
  Runtime.call e Runtime.noSlot method X y sampleWeight kwargs

/-- A fitted attribute by its Python name (`coef_`); `result` for an attribute the core answers as a result (a
search's `cv_results_`). -/
def attribute (e : Estimator) (name : String) (result : Bool := false) : IO Value :=
  Runtime.attribute e name (if result then 1 else 0)

/-- scikit-learn's `set_params`: the named values replace the model's own (`a__b` keys reach a nested estimator). -/
def setParams (e : Estimator) (kwargs : Kwargs) : IO Unit := Runtime.setParams e kwargs

/-- scikit-learn's `get_params()[key]`. A nested estimator is not answered (it is the value you gave). -/
def getParam (e : Estimator) (key : String) : IO Value := Runtime.getParam e key

/-- scikit-learn's `get_params(deep)`: every key the core lists with its value; a key whose value is a nested
estimator is left out (it is the value you gave). -/
def getParams (e : Estimator) (deep : Bool := true) : IO (Array (String × Value)) := do
  let names ← Runtime.paramNames e (if deep then 1 else 0)
  let mut out := #[]
  for k in names do
    try
      out := out.push (k, ← Runtime.getParam e k)
    catch err =>
      unless (toString err).startsWith "mojolearn (Lean adapter): get_param(" do throw err
  return out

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

/-- The model file bytes (the format Python's `save` writes): write them with `IO.FS.writeBinFile`. -/
def saveModel (e : Estimator) : IO ByteArray := Runtime.save e 1

/-- A fitted model from model file bytes; refused unless of class `expected` ("" any). -/
def loadModel (bytes : ByteArray) (expected : String := "") : IO Estimator := Runtime.loadState bytes expected 1

end Estimator

/-- The loaded library's column: #[device, vendor, mode] ("cpu", "cpu", "identical"). -/
def column : IO (Array String) := Runtime.column

/-- The Mojolearn version the loaded library was built with. -/
def version : IO String := Runtime.version

end Mojolearn

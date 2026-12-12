/-
SPDX-License-Identifier: Apache-2.0

THE LIGHT FORMS TEST of the Lean adapter (lane w18-stub, 2026-12-12): the adapter over the STUB core library
(src/capi/tests/stub/mojolearn_stub.c, built by tools/ops/adapter_forms.sh into a directory of its own; the C shim opens
it with dlopen from MOJOLEARN_LIB_DIR, as it opens the real library). No estimator math, no fixture: what the adapter
SENDS is checked in the stub's record of the call (stub.echo's TEXT output), what it READS in the canned answers of the
stub's functions. Outside every Lake target (the adapter's build and `lake test` are unchanged); the light tier runs it
with the built library loaded:

    lake build Mojolearn:shared
    lake env lean --load-dynlib=<.lake/build/lib/lib...Mojolearn.so|dylib> --run StubForms.lean

What it cannot catch: anything the core computes or decides (that stays with the conformance cases).
-/
import Mojolearn
open Mojolearn

def dynamicSlot : UInt32 := 0xFFFFFFFF

def stub (path : String) (arrays : Array (String × Option NDArray) := #[]) (values : Kwargs := #[]) : IO Value :=
  Runtime.function dynamicSlot path arrays values

/-- Output `name` of an answer: a field of a `fields` answer, else the answer itself (a function of one output). -/
def output (v : Value) (name : String) : Value :=
  match v with
  | .fields fs => match fs.find? (fun p => p.1 == name) with
    | some p => p.2
    | none => .none
  | other => other

def textOf : Value → String
  | .text s => s
  | _ => ""

def lineOf (record head : String) : String :=
  match (record.splitOn "\n").find? (fun l => l.startsWith (head ++ " ")) with
  | some l => l
  | none => ""

def has (l : String) (parts : List String) : Bool :=
  parts.all (fun p => (l.splitOn p).length > 1)

def echo (arrays : Array (String × Option NDArray) := #[]) (values : Kwargs := #[]) : IO String := do
  return textOf (output (← stub "stub.echo" arrays values) "call")

def bytesOf (dtype : DType) (xs : List UInt8) (shape : Array Nat) : NDArray :=
  NDArray.ofBytes ⟨xs.toArray⟩ dtype shape

def refusal (act : IO Value) : IO String := do
  try
    let _ ← act
    return ""
  catch e =>
    return toString e

def main : IO UInt32 := do
  let failures ← IO.mkRef (0 : Nat)
  let check (name : String) (ok : Bool) : IO Unit := do
    if ok then IO.println s!"PASS {name}" else do
      failures.modify (· + 1)
      IO.println s!"FAIL {name}"
  -- the load and the handshake answered by the stub
  let v ← Mojolearn.version
  check "library is the stub" (v == "0.0.0+stub")
  -- SENT: a matrix, a cube, a scalar, the byte dtypes, text labels
  let m := NDArray.ofFloatArray ⟨#[1, 2, 3, 4, 5, 6]⟩ #[2, 3]
  let l ← echo #[("a", some m)]
  check "matrix sent" (has (lineOf l "array a") ["dtype=F64", "rank=2 shape=2x3", "sum=21", "row0=1,2,3"])
  let cube := NDArray.ofFloatArray ⟨#[0, 1, 2, 3, 4, 5, 6, 7]⟩ #[2, 2, 2]
  check "rank 3 sent" (has (lineOf (← echo #[("a", some cube)]) "array a") ["rank=3 shape=2x2x2", "sum=28"])
  let scalar := NDArray.ofFloatArray ⟨#[2.5]⟩ #[]
  check "rank 0 sent" (has (lineOf (← echo #[("a", some scalar)]) "array a") ["rank=0", "sum=2.5"])
  for (dt, name) in [(DType.u8, "U8"), (DType.i8, "I8"), (DType.bool, "BOOL")] do
    let a := bytesOf dt [1, 0, 1] #[3]
    check s!"{name} sent" (has (lineOf (← echo #[("a", some a)]) "array a") [s!"dtype={name} ", "sum=2"])
  match NDArray.ofStrings #["x", "yy"] with
  | .ok labels => check "text labels sent" (has (lineOf (← echo #[("a", some labels)]) "array a") ["texts=x|yy"])
  | .error e => check s!"text labels packed: {e}" false
  -- SENT: named values
  let rec_ ← echo #[] #[("alpha", .float 0.5), ("n", .int 3), ("name", .text "hi"), ("flag", .bool true),
                       ("nothing", .none)]
  check "float value" (has (lineOf rec_ "value alpha") ["kind=FLOAT", "number=0.5"])
  check "int value" (has (lineOf rec_ "value n") ["kind=INT", "integer=3"])
  check "text value" (has (lineOf rec_ "value name") ["kind=TEXT", "text=hi"])
  check "bool value" (has (lineOf rec_ "value flag") ["kind=BOOL"])
  check "none value" (has (lineOf rec_ "value nothing") ["kind=NONE"])
  -- each READ case on its own: an exception is that case's FAIL, the others still run (lane w20-forms: the second run
  -- died on the first exception)
  let case (name : String) (act : IO Bool) : IO Unit := do
    try
      check name (← act)
    catch e =>
      failures.modify (· + 1)
      IO.println s!"FAIL {name}: {e}"
  let field (path name : String) (ok : Value → Bool) : IO Bool := do
    return ok (output (← stub path) name)
  let ints (a : NDArray) : List Int64 := (List.range a.size).map fun i => a.getInt i.toUSize
  -- READ: the RESULT forms, every dtype the core may answer
  case "text field" (field "stub.dtypes" "text" fun | .texts t => t == #["a", "bc", ""] | _ => false)
  case "f64 field" (field "stub.dtypes" "f64" fun | .array _ => true | _ => false)
  case "none field" (field "stub.dtypes" "none" fun | .none => true | _ => false)
  case "i16 field" (field "stub.dtypes" "i16" fun
    | .array a => a.dtype == .i16 && ints a == [-32768, 32767] | _ => false)
  case "u16 field" (field "stub.dtypes" "u16" fun | .array a => a.dtype == .u16 && ints a == [0, 65535] | _ => false)
  case "u64 field" (field "stub.dtypes" "u64" fun | .array a => a.dtype == .u64 && a.size == 2 | _ => false)
  case "datetime field" (field "stub.dtypes" "datetime" fun
    | .array a => a.dtype == .datetime && ints a == [0, 86400] && a.unit == 7 + 256 | _ => false)
  -- (the unit word kept beside the ticks: seconds 7 | 1 << 8, ten milliseconds 8 | 10 << 8; lane w22-tools)
  case "timedelta field" (field "stub.dtypes" "timedelta" fun
    | .array a => a.dtype == .timedelta && ints a == [10, -5] && a.unit == 8 + 10 * 256 | _ => false)
  case "scalar output" (field "stub.ranks" "r0" fun | .float x => x == 1.5 | _ => false)
  case "dst output" (field "stub.ranks" "r2" fun | .array a => a.shape == #[2, 3] | _ => false)
  case "rank 3 output" (field "stub.ranks" "r3" fun | .array a => a.shape == #[2, 2, 2] | _ => false)
  case "zero-width output" (field "stub.ranks" "zw" fun | .array a => a.shape == #[2, 0] | _ => false)
  case "absent output" (field "stub.ranks" "absent" fun | .none => true | _ => false)
  case "tuple output" (field "stub.nested" "a" fun | .tuple items => items.size == 2 | _ => false)
  case "byte strings" (field "stub.bytes" "items" fun
    | .list items => items.size == 2 | .bytes bs => bs.size == 2 | _ => false)
  -- READ: errors by their class word
  for word in ["ValueError", "TypeError", "KeyError", "NotImplementedError", "RuntimeError", "NotFittedError"] do
    case s!"refusal {word}" do
      let text ← refusal (stub "stub.refuse" #[] #[("kind", .text word)])
      return has text [word, s!"stub refusal of kind {word}"]
  -- a refused set_params leaves the state
  case "set_params refused, state unchanged" do
    let est ← Estimator.make "KMeans" #[("n_clusters", .int 3)]
    let refused ← (do Estimator.setParams est #[("n_clusters", .text "refuse")]; return false) <|> pure true
    let kept ← Estimator.getParam est "n_clusters"
    return refused && (match kept with | .int k => k == 3 | _ => false)
  -- (wave 32) SENT: a datetime / timedelta array goes with its unit word (NDArray.unit: numpy's unit number in the low
  -- 8 bits into the descriptor's unit, the multiplier above them into its count), as Python's datetime64[s] does; the
  -- unit was dropped before (the ticks reached the core with none)
  let dt : NDArray := { bytesOf .datetime [0, 0, 0, 0, 0, 0, 0, 0, 0x80, 0x51, 0x01, 0, 0, 0, 0, 0] #[2] with
                        unit := 7 + 256 }
  case "datetime sent with its unit" do
    return has (lineOf (← echo #[("a", some dt)]) "array a") ["dtype=DATETIME", "unit=7 count=1", "sum=86400"]
  let td : NDArray := { bytesOf .timedelta [10, 0, 0, 0, 0, 0, 0, 0, 0xFB, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF]
                          #[2] with unit := 8 + 10 * 256 }
  case "timedelta sent with its unit" do
    return has (lineOf (← echo #[("a", some td)]) "array a") ["dtype=TIMEDELTA", "unit=8 count=10", "sum=5"]
  -- (wave 32, as python_capi/tests/test_stub_forms.py and go stub_forms_test.go) THE ONE-CALL CONSTRUCTION
  -- (Runtime.constructWith, mojolearn_estimator_new_with_block): named block arrays, x and the values in one call. Lean
  -- reaches no stub symbol (stub_last_call / stub_live_states, read by the C, C++, Python and Julia forms tests), so
  -- this checks what Lean sees: the state holds its values, and a refused construction raises the core's refusal.
  let w := bytesOf .f32 [0, 0, 0x80, 0x3F, 0, 0, 0, 0x40, 0, 0, 0x40, 0x40, 0, 0, 0x80, 0x40] #[2, 2]
  case "construction with a block and x" do
    let est ← Runtime.constructWith "StubBlock" #[("alpha", .int 4)]
      (some (NDArray.ofFloatArray ⟨#[1, 2, 3]⟩ #[1, 3])) #[("weights", w)] .none "" 0
    let alpha ← Estimator.getParam est "alpha"
    return match alpha with | .int k => k == 4 | _ => false
  case "construction with an unnamed block" do
    let est ← Estimator.make "StubBlock" #[] #[("", w)]
    let _ ← Estimator.getParams est
    return true
  case "refused construction with a block" do
    let text ← refusal (do
      let _ ← Estimator.make "StubBlock" #[("alpha", .text "refuse")] #[("weights", w)]
      return Value.none)
    return has text ["ValueError"]
  let failed ← failures.get
  IO.println s!"lean stub forms: {failed} failure(s)"
  return if failed == 0 then 0 else 1

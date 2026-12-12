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
  -- READ: the RESULT forms
  let d ← stub "stub.dtypes"
  check "text field" (match output d "text" with | .texts t => t == #["a", "bc", ""] | _ => false)
  check "f64 field" (match output d "f64" with | .array _ => true | _ => false)
  check "none field" (match output d "none" with | .none => true | _ => false)
  let r ← stub "stub.ranks"
  check "scalar output" (match output r "r0" with | .float x => x == 1.5 | _ => false)
  check "dst output" (match output r "r2" with | .array a => a.shape == #[2, 3] | _ => false)
  check "rank 3 output" (match output r "r3" with | .array a => a.shape == #[2, 2, 2] | _ => false)
  check "zero-width output" (match output r "zw" with | .array a => a.shape == #[2, 0] | _ => false)
  check "absent output" (match output r "absent" with | .none => true | _ => false)
  let n ← stub "stub.nested"
  check "tuple output" (match output n "a" with | .tuple items => items.size == 2 | _ => false)
  let b ← stub "stub.bytes"
  check "byte strings" (match output b "items" with | .list items => items.size == 2 | .bytes bs => bs.size == 2 | _ => false)
  -- READ: errors by their class word
  for word in ["ValueError", "TypeError", "KeyError", "NotImplementedError", "RuntimeError", "NotFittedError"] do
    let text ← refusal (stub "stub.refuse" #[] #[("kind", .text word)])
    check s!"refusal {word}" (has text [word, s!"stub refusal of kind {word}"])
  -- a refused set_params leaves the state
  let est ← Estimator.make "KMeans" #[("n_clusters", .int 3)]
  let refused ← (do Estimator.setParams est #[("n_clusters", .text "refuse")]; return false) <|> pure true
  check "set_params refused" refused
  let kept ← Estimator.getParam est "n_clusters"
  check "state unchanged" (match kept with | .int k => k == 3 | _ => false)
  let failed ← failures.get
  IO.println s!"lean stub forms: {failed} failure(s)"
  return if failed == 0 then 0 else 1

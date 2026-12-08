/-
SPDX-License-Identifier: Apache-2.0

THE LEAN RUNNER OF THE CROSS-LANGUAGE IDENTITY CASES (lane lean4; contract:
verification/records/cross_language_identity/README.md). It reads tests/xlang_identity/cases/cases.json itself
(Lean.Json, so no generated table is needed), makes each case's estimator BY NAME with the case's values
(`Mojolearn.Estimator.make`: the same C calls the generated constructors make, without a type chosen at compile time),
fits it, and writes each output exactly as the core answered it (the case's dtype must be the answer's: nothing is
converted) to <out_dir>/<case>.<output>.bin, row-major, in the host's byte order (little-endian on every host the
core is built for, as the cases are); <out_dir>/<case>.status is "ok" or the error's text.

    lake build && .lake/build/bin/xlang_lean <cases_dir> <out_dir>     (MOJOLEARN_LIB_DIR / _LIB_NAME set)

Serial by nature: eight small fits sharing one library load.
-/
import Lean.Data.Json
import Mojolearn

open Lean Mojolearn

def dtypeOf : String → Except String DType
  | "F32" => .ok .f32
  | "F64" => .ok .f64
  | "I32" => .ok .i32
  | "I64" => .ok .i64
  | d => .error s!"xlang_lean: the dtype {d} is not a case dtype"

def readArray (dir : System.FilePath) (spec : Json) : IO NDArray := do
  let file ← IO.ofExcept (spec.getObjValAs? String "file")
  let dtype ← IO.ofExcept (spec.getObjValAs? String "dtype" >>= dtypeOf)
  let shape ← IO.ofExcept (spec.getObjValAs? (Array Nat) "shape")
  let bytes ← IO.FS.readBinFile (dir / file)
  return NDArray.ofBytes bytes dtype shape

/-- A case parameter as the value of its schema kind. -/
def paramValue (p : Json) : IO (String × Value) := do
  let name ← IO.ofExcept (p.getObjValAs? String "name")
  let kind ← IO.ofExcept (p.getObjValAs? String "kind")
  let v ← IO.ofExcept (p.getObjVal? "value")
  let value ← match kind with
    | "int" => do let i ← IO.ofExcept v.getInt?; pure (Value.int (Int64.ofInt i))
    | "float" => do let n ← IO.ofExcept v.getNum?; pure (Value.float n.toFloat)
    | "bool" => do let b ← IO.ofExcept v.getBool?; pure (Value.bool b)
    | "str" => do let s ← IO.ofExcept v.getStr?; pure (Value.text s)
    | k => throw (IO.userError s!"xlang_lean: the kind {k} of {name}")
  return (name, value)

/-- The 8 little-endian bytes of a float64 (a scalar answer of a F64 output). -/
def floatBytes (f : Float) : ByteArray :=
  let b := f.toBits
  ⟨(Array.range 8).map fun k => (b >>> (8 * k).toUInt64).toUInt8⟩

/-- The answer's bytes, refused unless its dtype is the case's. -/
def outputBytes (id name want : String) (v : Value) : IO ByteArray := do
  match v with
  | .array a =>
    unless a.dtype.name == want do
      throw (IO.userError s!"xlang_lean: {id}.{name}: Lean answers {a.dtype.name}, cases.json says {want}")
    return a.bytes
  | .float f =>
    unless want == "F64" do throw (IO.userError s!"xlang_lean: {id}.{name}: Lean answers a Float, cases.json says {want}")
    return floatBytes f
  | other => throw (IO.userError s!"xlang_lean: {id}.{name}: Lean answers {other}")

def runCase (c spec : Json) (dir out : System.FilePath) : IO Unit := do
  let id ← IO.ofExcept (c.getObjValAs? String "id")
  let estimator ← IO.ofExcept (c.getObjValAs? String "estimator")
  let params ← (← IO.ofExcept (c.getObjValAs? (Array Json) "params")).mapM paramValue
  -- an input array of cases.json "arrays", read from its file (a few small files per case)
  let input (k : String) : IO NDArray := do
    readArray dir (← IO.ofExcept (spec.getObjVal? "arrays" >>= (·.getObjVal? k)))
  let fit ← IO.ofExcept (c.getObjVal? "fit")
  let fitMethod ← IO.ofExcept (fit.getObjValAs? String "method")
  let X ← input (← IO.ofExcept (fit.getObjValAs? String "X"))
  let y ← match fit.getObjValAs? String "y" with
    | .ok k => some <$> input k
    | .error _ => pure none
  let model ← Estimator.make estimator params
  let fitOut := (fit.getObjVal? "output").toOption
  let answer ← model.call fitMethod (some X) y
  if let some o := fitOut then
    let name ← IO.ofExcept (o.getObjValAs? String "name")
    let dtype ← IO.ofExcept (o.getObjValAs? String "dtype")
    IO.FS.writeBinFile (out / s!"{id}.{name}.bin") (← outputBytes id name dtype answer)
  for o in ← IO.ofExcept (c.getObjValAs? (Array Json) "outputs") do
    let name ← IO.ofExcept (o.getObjValAs? String "name")
    let dtype ← IO.ofExcept (o.getObjValAs? String "dtype")
    let value ← match o.getObjValAs? String "method", o.getObjValAs? String "attribute" with
      | .ok m, _ => do model.call m (some (← input (← IO.ofExcept (o.getObjValAs? String "X"))))
      | _, .ok a => model.attribute a
      | _, _ => throw (IO.userError s!"xlang_lean: {id}.{name} has neither a method nor an attribute")
    IO.FS.writeBinFile (out / s!"{id}.{name}.bin") (← outputBytes id name dtype value)

def main (args : List String) : IO UInt32 := do
  let [dir, out] := args | do
    IO.eprintln "usage: xlang_lean <cases_dir> <out_dir>"
    return 2
  let spec ← IO.ofExcept (Json.parse (← IO.FS.readFile (System.FilePath.mk dir / "cases.json")))
  let mut failures := 0
  for c in ← IO.ofExcept (spec.getObjValAs? (Array Json) "cases") do
    let id := (c.getObjValAs? String "id").toOption.getD "?"
    let mut status := "ok"
    try
      runCase c spec (System.FilePath.mk dir) (System.FilePath.mk out)
    catch e =>
      status := toString e
    if status != "ok" then failures := failures + 1
    IO.FS.writeFile (System.FilePath.mk out / s!"{id}.status") status
    IO.println s!"xlang_lean: {id} {if status == "ok" then "ok" else "FAILED"}"
  return if failures > 0 then 1 else 0

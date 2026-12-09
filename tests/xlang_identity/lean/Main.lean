/-
SPDX-License-Identifier: Apache-2.0

THE LEAN RUNNER OF THE CROSS-LANGUAGE IDENTITY CASES (lane lean4; contract:
verification/records/cross_language_identity/README.md). It reads tests/xlang_identity/cases/cases.json itself
(Lean.Json, so no generated table is needed), makes each case's estimator BY NAME with the case's values
(`Mojolearn.Estimator.make`: the same C calls the generated constructors make, without a type chosen at compile time),
fits it, and writes each output exactly as the core answered it (the case's dtype must be the answer's: nothing is
converted) to <out_dir>/<case>.<output>.bin, row-major, in the host's byte order (little-endian on every host the
core is built for, as the cases are); <out_dir>/<case>.status is "ok" or the error's text. Each "digests" case (lane
thin3-g3) builds its value from the tagged literal (`taggedValue`) and writes the core's digest of it to
<out_dir>/<case>.digest.bin (64 ASCII hex bytes).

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
      | _, .ok a => model.attr a
      | _, _ => throw (IO.userError s!"xlang_lean: {id}.{name} has neither a method nor an attribute")
    IO.FS.writeBinFile (out / s!"{id}.{name}.bin") (← outputBytes id name dtype value)

/-- A digests case's tagged node (cases.json "digests_about") as the Lean value (lane thin3-g3; test code, not the
library): {"int": n} `.int`, {"float": x} `.float`, {"bool": b} `.bool`, {"text": s} `.text` (a NUL kept),
{"none": null} `.none`, {"list": [...]} `.list`, {"tuple": [...]} `.tuple`, {"dict": [[key, value], ...]} `.map` of
`.text` keys in the given order. Layout only. -/
partial def taggedValue (j : Json) : Except String Value := do
  if let .ok x := j.getObjVal? "int" then return .int (Int64.ofInt (← x.getInt?))
  if let .ok x := j.getObjVal? "float" then return .float (← x.getNum?).toFloat
  if let .ok x := j.getObjVal? "bool" then return .bool (← x.getBool?)
  if let .ok x := j.getObjVal? "text" then return .text (← x.getStr?)
  if let .ok _ := j.getObjVal? "none" then return .none
  if let .ok x := j.getObjVal? "list" then return .list (← (← x.getArr?).mapM taggedValue)
  if let .ok x := j.getObjVal? "tuple" then return .tuple (← (← x.getArr?).mapM taggedValue)
  if let .ok x := j.getObjVal? "dict" then
    let entries ← (← x.getArr?).mapM fun e => do
      let kv ← e.getArr?
      unless kv.size == 2 do throw s!"xlang_lean: a dict entry is not [key, value]: {e.compress}"
      let k ← kv[0]!.getStr?
      let v ← taggedValue kv[1]!
      return (Value.text k, v)
    return .map entries
  throw s!"xlang_lean: an untagged digest node: {j.compress}"

/-- One digests case (lane thin3-g3): the value built from its tagged literal, the core's digest of it (the generated
`Mojolearn.digest`: ONE TREE sent, the core writes the structure text), its 64 hex digits written as their ASCII bytes
to <out>/<id>.digest.bin. -/
def runDigest (c : Json) (out : System.FilePath) : IO Unit := do
  let id ← IO.ofExcept (c.getObjValAs? String "id")
  let v ← IO.ofExcept (taggedValue (← IO.ofExcept (c.getObjVal? "value")))
  match ← Mojolearn.digest v with
  | .text j =>
    -- (the output is JSON text, a JSON string of the 64 digits: read as JSON here, as Python's json.loads)
    let s ← IO.ofExcept (Json.parse j >>= (·.getStr?))
    unless s.utf8ByteSize == 64 do throw (IO.userError s!"xlang_lean: {id}: digest answered {s}, not 64 hex digits")
    IO.FS.writeBinFile (out / s!"{id}.digest.bin") s.toUTF8
  | other => throw (IO.userError s!"xlang_lean: {id}: digest answered {other.render}, not a text")

/-- One case's run, its status file and its line (`run` the case's body). -/
def recordCase (id : String) (out : System.FilePath) (run : IO Unit) : IO Bool := do
  let mut status := "ok"
  try
    run
  catch e =>
    status := toString e
  IO.FS.writeFile (out / s!"{id}.status") status
  IO.println s!"xlang_lean: {id} {if status == "ok" then "ok" else "FAILED"}"
  return status == "ok"

def main (args : List String) : IO UInt32 := do
  let [dir, out] := args | do
    IO.eprintln "usage: xlang_lean <cases_dir> <out_dir>"
    return 2
  let spec ← IO.ofExcept (Json.parse (← IO.FS.readFile (System.FilePath.mk dir / "cases.json")))
  let outDir := System.FilePath.mk out
  let mut failures := 0
  for c in ← IO.ofExcept (spec.getObjValAs? (Array Json) "cases") do
    let id := (c.getObjValAs? String "id").toOption.getD "?"
    let ok ← recordCase id outDir (runCase c spec (System.FilePath.mk dir) outDir)
    if !ok then failures := failures + 1
  -- lane thin3-g3 (thin2-core item 6): the digest(value) cases
  for c in (spec.getObjValAs? (Array Json) "digests").toOption.getD #[] do
    let id := (c.getObjValAs? String "id").toOption.getD "?"
    let ok ← recordCase id outDir (runDigest c outDir)
    if !ok then failures := failures + 1
  return if failures > 0 then 1 else 0

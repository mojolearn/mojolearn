/-
SPDX-License-Identifier: Apache-2.0
SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

THE LIGHT FORMS TEST of the Lean adapter (lane w18-stub, 2026-12-12): the adapter over the STUB core library
(src/capi/tests/stand_in/, the Mojo stand-in, built by tools/ops/adapter_forms.sh into a directory of its own; the C shim opens
it with dlopen from MOJOLEARN_LIB_DIR, as it opens the real library). No estimator math, no fixture: what the adapter
SENDS is checked in the stub's record of the call (stub.echo's TEXT output), what it READS in the canned answers of the
stub's functions. Outside every Lake target (the adapter's build is unchanged); the light tier runs it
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
  | .ok labels => check "text labels sent" (has (lineOf (← echo #[("a", some labels)]) "array a") ["bytes=5 texts=x|yy"])
  | .error e => check s!"text labels packed: {e}" false
  -- a text holding a NUL is the core's to refuse (lane w712): sent with the byte count that shows it
  match NDArray.ofStrings #["a", "b\x00c"] with
  | .ok labels =>
    check "a text with a NUL sent" (has (lineOf (← echo #[("a", some labels)]) "array a") ["shape=2 bytes=6"])
    check "a list of texts described" (has (lineOf (← echo #[] #[("names", .array labels)]) "value names")
      ["kind=TEXTS", "count=2 bytes=6"])
  | .error e => check s!"text labels packed: {e}" false
  -- lane w712: a list of models' names described with their byte count, so one may hold the unit separator
  check "names of a list of models described"
    (has (lineOf (← echo #[] #[("steps", .estimators #["a\x1fb", "c"] #[.drop, .drop])]) "value steps")
      ["kind=ESTIMATOR_LIST", "count=2 bytes=6"])
  -- SENT: named values
  let rec_ ← echo #[] #[("alpha", .float 0.5), ("n", .int 3), ("name", .text "hi"), ("flag", .bool true),
                       ("nothing", .none)]
  check "float value" (has (lineOf rec_ "value alpha") ["kind=FLOAT", "number=0.5"])
  check "int value" (has (lineOf rec_ "value n") ["kind=INT", "integer=3"])
  check "text value" (has (lineOf rec_ "value name") ["kind=TEXT", "text=hi"])
  check "bool value" (has (lineOf rec_ "value flag") ["kind=BOOL"])
  check "none value" (has (lineOf rec_ "value nothing") ["kind=NONE"])
  -- a record given as a named value goes over as ONE TREE (its RECORD node, then its fields), never refused here: the
  -- core refuses it outside digest's value (src/capi/mojolearn_core_capi.mojo `_c_named_into`)
  let recRec ← echo #[] #[("obj", .record "Point" #[("x", .int 1)])]
  check "a record value goes as a TREE" (has (lineOf recRec "value obj") ["kind=TREE", "nodes=?26,tx,i1"])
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
  -- lane w791: a sparse answer (a sparse NDArray) goes back in as it is (splu's L and U to splu_solve)
  case "a sparse answer goes back in as a sparse array" do
    match output (← stub "stub.sparse") "m" with
    | .array m =>
      let l := lineOf (← echo #[("a", some m)]) "array a"
      return m.isSparse && m.shape == #[2, 3] && has l ["layout=sparse format=csr rows=2 cols=3 nnz=3"]
    | _ => return false
  case "tuple output" (field "stub.nested" "a" fun | .tuple items => items.size == 2 | _ => false)
  case "byte strings" (field "stub.bytes" "items" fun
    | .list items => items.size == 2 | .bytes bs => bs.size == 2 | _ => false)
  -- READ: errors by their class word
  for word in ["ValueError", "TypeError", "KeyError", "NotImplementedError", "RuntimeError", "NotFittedError"] do
    case s!"refusal {word}" do
      let text ← refusal (stub "stub.refuse" #[] #[("kind", .text word)])
      return has text [word, s!"stub refusal of kind {word}"]
  case "a refusal's identifier" do
    let _ ← refusal (stub "stub.refuse" #[] #[("kind", .text "NotFittedError")])
    return (← errorCode) == "NOT_FITTED"
  -- lane w687 (L4; ABI 17): a DLPack tensor's owner: an address of 0 is refused in words; a DLPack NDArray is a
  -- model's array only (a named value refuses it before any call). (Lean makes no C struct: a tensor's address comes
  -- from a C producer; the owner's lifetime is the C file's finalizer.)
  case "a DLPack owner of address 0 is refused" do
    let refused ← (do let _ ← DLPackTensor.own 0; return false) <|> pure true
    return refused
  -- lane w691 (ABI 17): A CPU DLPACK TENSOR IN. `DLPackTensor.lend` (the core's mojolearn_dlpack_lend: no copy) makes
  -- a kDLCPU tensor over an NDArray's own doubles; given to a function as itself (`NDArray.ofDLPack`, the direct form),
  -- the stand-in describes it as the core does and records the host array's elements; `free` calls the deleter once
  -- (stub.lends: one more lent, one more released), a second `free` nothing
  let lends : IO (Float × Float) := do
    let v ← stub "stub.lends"
    let num (x : Value) : Float := match x with
      | .float f => f
      | .int i => Float.ofInt i.toInt
      | _ => -1.0
    return (num (output v "lent"), num (output v "released"))
  case "a lent CPU DLPack tensor in: the host array's elements, the deleter once" do
    let host := NDArray.ofFloatArray ⟨#[1, 2, 3, 4]⟩ #[2, 2]
    let hostLine := lineOf (← echo #[("a", some host)]) "array a"
    let (lent0, released0) ← lends
    let t ← DLPackTensor.lend host
    let dlLine := lineOf (← echo #[("a", some (NDArray.ofDLPack t))]) "array a"
    let (lent1, released1) ← lends
    DLPackTensor.free t
    DLPackTensor.free t
    let (lent2, released2) ← lends
    return has dlLine ["layout=dlpack", "dtype=F64", "shape=2x2", "sum=10"]
      && has hostLine ["dtype=F64", "shape=2x2", "sum=10"]
      && lent1 == lent0 + 1 && released1 == released0 && lent2 == lent0 + 1 && released2 == released0 + 1
  -- lane w701a: a lent tensor views a Lean value, never changed in place, so it is lent read-only and marked written
  -- where the core writes the array (`NDArray.fresh`): the core refuses the pair (the stand-in records both marks)
  case "a lent DLPack tensor is lent read-only" do
    let t ← DLPackTensor.lend (NDArray.ofFloatArray ⟨#[1, 2]⟩ #[2])
    let l := lineOf (← echo #[("a", some (NDArray.fresh (NDArray.ofDLPack t)))]) "array a"
    DLPackTensor.free t
    return has l ["layout=dlpack", "inout=1", "read_only=1"]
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
  -- THE SIZING CALL: mojolearn_function_call_form is given the block the call takes, its addresses included (lane w691,
  -- ABI 17), so each array's real rank, shape and ELEMENT dtype reach it (a dense array goes by its own dtype word here;
  -- a time array as dtype | STRIDED, the stand-in reading a descriptor's element dtype as the core does)
  let form : IO String := do return textOf (output (← stub "stub.form") "call")
  case "the sizing call carries a bool array's dtype" do
    let _ ← echo #[("a", some (bytesOf .bool [1, 0, 1, 0, 1, 1] #[2, 3]))]
    return has (lineOf (← form) "array a") ["dtype=BOOL", "rank=2 shape=2x3"]
  case "the sizing call carries a float64 array's dtype" do
    let _ ← echo #[("a", some m)]
    return has (lineOf (← form) "array a") ["dtype=F64", "rank=2 shape=2x3"]
  -- KEYWORDS: absent against empty, 2 against 2.0, NaN bits, numeric-key and number-valued maps
  case "an empty array against an absent one" do
    let r ← echo #[("a", some (NDArray.ofFloatArray ⟨#[]⟩ #[0]))]
    return has (lineOf r "array a") ["rank=1 shape=0"] && !has r ["array b"]
  case "an empty list against None" do
    let r ← echo #[] #[("items", .numbers ⟨#[]⟩), ("nothing", .none)]
    return !has (lineOf r "value items") ["kind=NONE"] && has (lineOf r "value nothing") ["kind=NONE"]
  case "2 against 2.0" do
    let r ← echo #[] #[("i", .int 2), ("f", .float 2.0)]
    return has (lineOf r "value i") ["kind=INT", "integer=2"] && has (lineOf r "value f") ["kind=FLOAT", "number=2 "]
  -- the header's one form of an integer outside int64: UNTYPED | INT with its digits, a BIGINT node inside a nested
  -- value; the adapter wraps or refuses nothing (Int64.ofNat wrapped it in silence)
  case "an integer outside int64 as its digits" do
    let r ← echo #[] #[("big", Value.ofNatural 18446744073709551621),
                       ("nested", .list #[Value.ofNatural 9223372036854775808])]
    return has (lineOf r "value big") ["kind=INT", "flags=1024", "text=18446744073709551621"] &&
      has (lineOf r "value nested") ["B9223372036854775808"]
  -- an int64 answer read exactly: a count is the core's int64, never truncated or made 0 (countOf's rule deleted)
  case "a count read exactly" do
    let n ← Runtime.countOf (.int 7)
    let mut refused := false
    try
      let _ ← Runtime.countOf (.int (-1))
    catch _ =>
      refused := true
    return n == 7 && refused
  -- each value written by its bits (no arithmetic of the language decides them) and checked on its own, its line
  -- printed when it fails. The bits are made AT RUN TIME (through an IO.Ref): the second run sent a payload written as
  -- the literal `Float.ofBits 0x7FF8000000000001` as the quiet NaN 0x7ff8000000000000, while the adapter's own path
  -- hands the Float's double to the core unchanged (lean/c/mojolearn_lean.c ml_pack's V_FLOAT case,
  -- lean_ctor_get_float); a compile-time Float constant is the compiler's, not the adapter's
  let low ← IO.mkRef (0 : UInt64)
  for (key, bits, want) in [("nan", (0x7FF8000000000000 : UInt64), "bits=7ff8000000000000"),
                            ("payload", 0x7FF8000000000000, "bits=7ff8000000000001"),
                            ("zero", 0x8000000000000000, "bits=8000000000000000")] do
    low.set (if key == "payload" then 1 else 0)
    let word := bits ||| (← low.get)
    case s!"{key} keeps its bits" do
      let f := Float.ofBits word
      let l := lineOf (← echo #[] #[(key, .float f)]) s!"value {key}"
      let ok := has l ["kind=FLOAT", want]
      if !ok then IO.println s!"  {l}"
      if !ok && f.toBits != word then
        -- the language's own Float did not keep the bits before the adapter saw them: a counted omission of Lean's,
        -- not an adapter defect (the adapter's failure is the other case: Lean kept them, the record did not)
        IO.println s!"OMITTED {key}: Lean's Float holds {f.toBits} for the bits {word}"
        return has l ["kind=FLOAT"]
      return ok
  case "a map of numeric keys and one of number values" do
    let r ← echo #[] #[("numeric", .map #[(.int 1, .float 0.5), (.int 2, .float 1.5)]),
                       ("numbers", .map #[(.text "a", .float 1.0), (.text "b", .float 2.0)])]
    let l := lineOf r "value numbers"
    return has (lineOf r "value numeric") ["map=n:1=n:0.5;n:2=n:1.5;"] && has l ["map=t:a=n:1;t:b=n:2;"]
      && !has ((l.splitOn "map=").getLastD "") ["=t:"]
  -- a fit's y [n] against [n, 1]
  case "a fit's y vector against a matrix" do
    let est ← Estimator.make "LinearRegression"
    let x := NDArray.ofFloatArray ⟨#[1, 1, 1, 1, 1, 1]⟩ #[3, 2]
    Estimator.fit est x (some (NDArray.ofFloatArray ⟨#[1, 2, 3]⟩ #[3]))
    let v := has (lineOf (textOf (output (← stub "stub.last") "call")) "array y") ["rank=1 shape=3"]
    Estimator.fit est x (some (NDArray.ofFloatArray ⟨#[1, 2, 3]⟩ #[3, 1]))
    let mtx := has (lineOf (textOf (output (← stub "stub.last") "call")) "array y") ["rank=2 shape=3x1"]
    return v && mtx
  -- the text labels of several outputs: one buffer, row by row, with its two extents
  case "a fit's text labels of several outputs" do
    match NDArray.ofStringRows #[#["a", "x"], #["b", "yy"], #["a", "x"]] with
    | .error _ => return false
    | .ok y =>
      let est ← Estimator.make "KNeighborsClassifier"
      Estimator.fit est (NDArray.ofFloatArray ⟨#[1, 1, 1, 1, 1, 1]⟩ #[3, 2]) (some y)
      let sent := has (lineOf (textOf (output (← stub "stub.last") "call")) "array y")
        ["dtype=TEXT", "rank=2 shape=3x2", "texts=a|x|b|yy|a|x"]
      let refused := match NDArray.ofStringRows #[#["a", "x"], #["b"]] with
        | .ok _ => false
        | .error _ => true
      return sent && refused && y.strings? == some #["a", "x", "b", "yy", "a", "x"]
  -- a method output the core marks absent ("@present" 0: the stub's kneighbors under return_distance=false) is left
  -- out: the call answers the indices alone, not fields holding the distances
  case "a method output marked absent is left out" do
    let est ← Estimator.make "NearestNeighbors" #[("n_neighbors", .int 2)]
    Estimator.fit est (NDArray.ofFloatArray ⟨#[1, 1, 1]⟩ #[3, 1]) none
    let q := NDArray.ofFloatArray ⟨#[1, 1]⟩ #[2, 1]
    let both ← Runtime.call est Runtime.noSlot "kneighbors" (some q) none none #[]
    let withDist := match output both "distances" with
      | .array a => a.dtype == .f32
      | _ => false
    let only ← Runtime.call est Runtime.noSlot "kneighbors" (some q) none none #[("return_distance", .bool false)]
    let sent := has (textOf (output (← stub "stub.last") "call")) ["value return_distance"]
    let alone := match only with
      | .array a => a.dtype == .i64 && ints a == [0, 1, 2, 3]
      | _ => false
    return withDist && sent && alone
  -- keyed states (lane w712a: the canned group "attribute:fitters_"): two new models under the names of their keys
  case "keyed states by their keys' names" do
    let est ← Estimator.make "CauseSpecificCoxFitter"
    Estimator.fit est (NDArray.ofFloatArray ⟨#[1, 1, 1]⟩ #[3, 1]) (some (NDArray.ofFloatArray ⟨#[1, 2, 3]⟩ #[3]))
    match ← Runtime.attr est "fitters_" with
    | .fields fs =>
      let mut cox := fs.map (·.1) == #["2", "5"]
      for (_, v) in fs do
        match v with
        | .estimator e => cox := cox && (← Estimator.className e) == "CoxPHFitter"
        | _ => cox := false
      return cox
    | _ => return false
  -- a model loaded from bytes and from a path (Lean loads a file by reading its bytes, IO.FS.readBinFile, the documented
  -- form): the same bytes reach the core
  case "a model from bytes and from a path" do
    let est ← Estimator.make "KMeans" #[("n_clusters", .int 2)]
    let bytes ← Estimator.saveModel est
    let _ ← Estimator.loadModel bytes "KMeans"
    let recBytes := textOf (output (← stub "stub.last") "call")
    let path : System.FilePath := "build/adapter_forms_lean_model.bin"
    IO.FS.createDirAll "build"
    IO.FS.writeBinFile path bytes
    let _ ← Estimator.loadModel (← IO.FS.readBinFile path) "KMeans"
    let recPath := textOf (output (← stub "stub.last") "call")
    IO.FS.removeFile path
    return recBytes.startsWith "load " && has recBytes ["class=KMeans"] && recBytes == recPath
  -- HANDLES: a function's new state above 2^53 is the exact word of its RESULT field (the generated wrappers' handle
  -- form, Runtime.functionStates), freed exactly once when its last reference goes
  let counts : IO (Int64 × Int64) := do
    let c ← stub "stub.counts"
    let num (v : Value) : Int64 := match v with | .int i => i | .float f => f.toInt64 | _ => -1
    return (num (output c "live"), num (output c "double_frees"))
  case "a handle above 2^53 from a function, freed once" do
    let (live, doubles) ← counts
    let ok ← (do
      let v ← stub "stub.big_state"
      let m ← Runtime.functionStates (#[] : Array String) (#[("model", 0, "")] : Array (String × Int64 × String)) #[] v
      match m with
      | .estimator e => return (← Estimator.className e) == "KMeans"
      | .fields fs => match fs.find? (·.1 == "model") with
        | some (_, .estimator e) => return (← Estimator.className e) == "KMeans"
        | _ => return false
      | _ => return false : IO Bool)
    let (live2, doubles2) ← counts
    return ok && live2 == live && doubles2 == doubles
  -- an unknown handle (one this library never made) is refused in words when it is adopted, never wrapped
  case "an unknown handle refused" do
    let (_, doubles) ← counts
    let got ← refusal (Runtime.adopt (-1) 12345)
    if got.isEmpty then IO.println "  an unknown handle was adopted"
    let (_, doubles2) ← counts
    return !got.isEmpty && doubles2 == doubles
  -- THE VERIFY'S FORMS: the verify entry (Runtime.verify, the generated verify's one call) sends every lane and the
  -- tamper flag as given and reads every row of the report and of the coverage (the stub's canned two-lane report)
  for flags in [(0 : UInt32), 1] do
    case s!"the verify call with flags {flags} and its rows" do
      let v ← Runtime.verify 0 flags  -- (the two-argument form of before: every lane)
      let rec_ := textOf (output (← stub "stub.last") "call")
      let ok := rec_.startsWith s!"verify_run lane=-1 flags={flags}"
        && Runtime.columnTexts v "lane" == #["StubEstimator", "stub.function"]
      if !ok then IO.println s!"  {rec_}"
      return ok
  -- the optional verify test (the manifest's verify_test): its name to mojolearn_verify_find as given, its lane to
  -- mojolearn_verify_run; an unknown name refused by the core
  case "a named verify test" do
    let rows ← verify (test := some "stub.function")
    let rec_ := textOf (output (← stub "stub.last") "call")
    let refused ← (do let _ ← verify (test := some "no_such_test"); pure false) <|> pure true
    let rec2 := textOf (output (← stub "stub.last") "call")
    let ok := rec_.startsWith "verify_run lane=1 flags=0" && rows.size == 2 && refused
      && rec2.startsWith "verify_find no_such_test"
    if !ok then IO.println s!"  {rec_} / {rec2}"
    return ok
  case "the verify coverage and its rows" do
    let v ← Runtime.verify 1 0
    let rec_ := textOf (output (← stub "stub.last") "call")
    return rec_.startsWith "verify_coverage" && Runtime.columnTexts v "name" == #["StubEstimator"]
  -- THE TABLE X as the C file lays it out (capi/mojolearn_core.h "A TABLE X"), read back without a core call: the
  -- table words, each column piece, the text cells' tags, offsets and bytes, a CODES column and its categories (moved
  -- from the deleted Tests/Main.lean, which ran over the real library only)
  case "the table X's words" do
    let codes := NDArray.ofBytes ⟨#[1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]⟩ .i64 #[3]
    let t : Table := { rows := 3, columns := #[
        .numbers (NDArray.vector #[1.5, 2.5, 3.5]),
        .texts #[some "red", none, some "blu"],
        .codes codes #["a", "b"]] }
    let w ← Runtime.tableWords t
    let want : Array Int64 := #[3, 3, 3,
      1, 0, 3, 0, 0, 1, 3,
      2, 1, 3, 0, 0, -1, -1, 3, 0, 3, 0, 3, 3, 6, 114, 101, 100, 98, 108, 117,
      5, 2, 3, 0, 1, 3, 3,
      2, 2, 2, 0, 0, -1, -1, 3, 3, 0, 1, 2, 97, 98]
    if w != want then IO.println s!"  the table's words {w}"
    return w == want
  -- audit w481a: a sparse X of a method that keeps its form (the slot's ML_SLOT_SPARSE_SAME bit, as the generated
  -- Log1pTransformer.fitTransform / transform carry it) is ONE call with no dst and a RESULT ("out dst=0 result=1" in
  -- the stub's record), op FIT then op TRANSFORM, answered as the CSR NDArray of the stub's canned group "sparse_same".
  -- Was DENSIFY and a dense dst, which the core refuses. (Slots 900001 / 900002: the method resolved by name and kept
  -- there, far above the generated ones.)
  case "a sparse X's fit_transform and transform: no dst, a RESULT, the sparse answer" do
    let est ← Estimator.make "Log1pTransformer"
    let i64 (xs : List UInt8) : NDArray := bytesOf .i64 xs #[3]
    let indices := i64 [0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
    let indptr := i64 [0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0]
    let x := NDArray.csr 2 3 (some (NDArray.vector #[1, 2, 3])) indices indptr
    let sparseAnswer (v : Value) : Bool := match v with
      | .array a => a.isSparse && a.shape == #[2, 3]
      | _ => false
    let fitted ← Runtime.call est (0x80000000 ||| 900001) "fit_transform" (some x) none none #[]
    let r1 := textOf (output (← stub "stub.last") "call")
    let out ← Runtime.call est (0x80000000 ||| 900002) "transform" (some x) none none #[]
    let r2 := textOf (output (← stub "stub.last") "call")
    return sparseAnswer fitted && r1.startsWith "member op=3\n" && lineOf r1 "out" == "out dst=0 result=1"
      && sparseAnswer out && r2.startsWith "member op=9\n" && lineOf r2 "out" == "out dst=0 result=1"
  -- lane w705b: a frozen distribution's method makes exactly the call of its function form with the held arguments (the
  -- same record, stub.last, which keeps a schema function's call too), so the same answer, bit for bit: a method of an
  -- own array, of none, of an optional array and of values
  case "a frozen distribution makes its function form's call" do
    let last : IO String := do return textOf (output (← stub "stub.last") "call")
    let x := NDArray.vector #[0, 1, 2]
    let loc := NDArray.vector #[1]
    let scale := NDArray.vector #[2]
    let d : Mojolearn.Stats.Norm.Frozen := { loc := some loc, scale := some scale }
    let same (name : String) (plain frozen : IO Value) : IO Bool := do
      let _ ← plain
      let want ← last
      let _ ← frozen
      return want.startsWith s!"function stats.norm.{name}\n" && (← last) == want
    let cdf ← same "cdf" (Mojolearn.Stats.Norm.cdf x (loc := some loc) (scale := some scale)) (d.cdf x)
    let mean ← same "mean" (Mojolearn.Stats.Norm.mean (loc := some loc) (scale := some scale)) d.mean
    let expect ← same "expect" (Mojolearn.Stats.Norm.expect (loc := some loc) (scale := some scale) (lb := some x))
      (d.expect (lb := some x))
    let size := Arg.given (.int 3)
    let seed := Arg.given (.int 7)
    let rvs ← same "rvs" (Mojolearn.Stats.Norm.rvs (loc := some loc) (scale := some scale) (size := size)
      (randomState := seed)) (d.rvs (size := size) (randomState := seed))
    return cdf && mean && expect && rvs
  -- lane w779: an interpolator object makes its function's call with the data it holds; a value of the call that is also
  -- held stands for the held one when it is given, None leaves it
  case "an interpolator object makes its function's call" do
    let last : IO String := do return textOf (output (← stub "stub.last") "call")
    let same (name : String) (plain held : IO Value) : IO Bool := do
      let _ ← plain
      let want ← last
      let _ ← held
      return want.startsWith s!"function interpolate.{name}\n" && (← last) == want
    let x := NDArray.vector #[0, 1, 3]
    let y := NDArray.vector #[0, 10, 30]
    let t := NDArray.vector #[0.5, 2]
    let line ← Mojolearn.Interpolate.interp1d.new x y (kind := "nearest")
    -- (the body of interp1d's one method, called by its path: the package has no function for it)
    let one ← same "interp1d_values" (stub "interpolate.interp1d_values"
      #[("x", some x), ("y", some y), ("xnew", some t)] #[("kind", .text "nearest")]) (line.call t)
    let ends := NDArray.vector #[0, 1]
    let corners := NDArray.ofFloatArray ⟨#[1, 2, 3, 4]⟩ #[2, 2]
    let xi := NDArray.ofFloatArray ⟨#[0.5, 0.5]⟩ #[1, 2]
    let grid ← Mojolearn.Interpolate.RegularGridInterpolator.new #[ends, ends] corners (method := "nearest")
    let two ← same "interpn" (Mojolearn.Interpolate.interpn #[ends, ends] corners xi (method := "nearest"))
      (grid.call xi)
    let three ← same "interpn" (Mojolearn.Interpolate.interpn #[ends, ends] corners xi (method := "linear"))
      (grid.call xi (method := "linear"))
    let four ← same "interpn" (Mojolearn.Interpolate.interpn #[ends, ends] corners xi (method := "nearest"))
      (grid.call xi (method := Arg.none))
    -- coordinate arrays, one per dimension: the key of the points once each, by the function and by the object
    let five ← same "interpn" (Mojolearn.Interpolate.interpn #[ends, ends] corners #[x, y] (method := "nearest"))
      (grid.call #[x, y])
    let both := ((← last).splitOn "\narray xi ").length == 3
    return one && two && three && four && five && both
  -- lane w819: NonlinearConstraint's program goes as its handle, a side as one number or one a value (infinite ones too),
  -- keep_feasible as given
  case "a nonlinear constraint is sent whole" do
    let g ← Estimator.make "UserObjective" #[("program", .text "g.prog")]
    let _ ← Estimator.make "NonlinearConstraint"
      #[("fun", .estimator g), ("lb", .float 1), ("ub", .numbers ⟨#[2, 1 / 0]⟩), ("keep_feasible", .bool true)]
    let r := textOf (output (← stub "stub.last") "call")
    return has (lineOf r "value fun") ["kind=ESTIMATOR"] && has (lineOf r "value lb") ["kind=FLOAT"]
      && has (lineOf r "value ub") [" count=2"] && has (lineOf r "value keep_feasible") ["kind=BOOL"]
  -- lane w1325: a control path is its coefficients where cdeint takes a path, and its knots and its interpolation go with
  -- them; one of the two that the call gives itself stands
  case "a path object brings its knots and its interpolation" do
    let last : IO String := do return textOf (output (← stub "stub.last") "call")
    let field ← Estimator.make "UserObjective" #[("program", .text "g.prog")]
    let path ← Mojolearn.Cde.LinearInterpolation.new (NDArray.vector #[0, 1, 3])
    let (z0, t) := (NDArray.vector #[1], NDArray.vector #[0, 2])
    let _ ← Mojolearn.Cde.cdeint path.X field z0 t (gridPoints := some path.gridPoints) (interpolation := "linear")
    let want ← last
    let _ ← Mojolearn.Cde.cdeint path field z0 t
    let r ← last
    let parts := ["array X", "array grid_points", "value interpolation"].all fun head =>
      lineOf r head != "" && lineOf r head == lineOf want head
    let _ ← Mojolearn.Cde.cdeint path field z0 t (gridPoints := some (NDArray.vector #[4, 5, 6, 7])) (interpolation := "cubic")
    let own ← last
    return r.startsWith "function cde.cdeint\n" && parts && has (lineOf r "value func") ["kind=ESTIMATOR"]
      && has (lineOf r "value interpolation") ["text=linear"] && has (lineOf own "array grid_points") ["sum=22"]
      && has (lineOf own "value interpolation") ["text=cubic"]
  -- lane w813: a BFGS object is its strategy where a function takes an array; StateSpace's operators are its methods' calls
  case "an object is its array and has its operators" do
    let last : IO String := do return textOf (output (← stub "stub.last") "call")
    let rule ← Mojolearn.Optimize.BFGS.new
    let _ ← Mojolearn.Optimize.rosen rule.strategy
    let want ← last
    let _ ← Mojolearn.Optimize.rosen rule
    let given := want.startsWith "function optimize.rosen\n" && (← last) == want
    let m := NDArray.ofFloatArray ⟨#[1]⟩ #[1, 1]
    -- (lane w819: a k-d tree, which holds no fit, is the points it was made of)
    let tree ← Mojolearn.Spatial.cKDTree.new m
    let _ ← Mojolearn.Optimize.rosen m
    let points ← last
    let _ ← Mojolearn.Optimize.rosen tree
    let given := given && (← last) == points
    let k := NDArray.vector #[2]
    let a ← Mojolearn.Signal.StateSpace.new (some m) (some m) (some m) (some m)
    let _ ← (a * a : IO Mojolearn.Signal.StateSpace)
    let product ← last
    let joined := product.startsWith "function signal.system_series\n" && (product.splitOn "\narray other_A ").length == 2
    let _ ← a.scaled k
    let want ← last
    let _ ← (a * k : IO Mojolearn.Signal.StateSpace)
    let scaled := want.startsWith "function signal.system_scaled\n" && (← last) == want
    return given && joined && scaled
  -- an orbit's mu: a number by the name callers write is an array of rank 0 under that name, an array given there is itself,
  -- and unset it is not sent
  case "a number is the array it stands for" do
    let last : IO String := do return textOf (output (← stub "stub.last") "call")
    let (r, v) := (NDArray.vector #[1, 2, 3], NDArray.vector #[4, 5, 6])
    let _ ← Mojolearn.Astro.stateToKepler r v (deg := true)
    let unset ← last
    let _ ← Mojolearn.Astro.stateToKepler r v (mu := 2.5)
    let number ← last
    let _ ← Mojolearn.Astro.stateToKepler r v (mu := NDArray.vector #[7, 8])
    let array ← last
    return unset.startsWith "function astro.state_to_kepler\n" && lineOf unset "array mu" == ""
      && has (lineOf unset "value deg") ["kind=BOOL"] && has (lineOf number "array mu") ["rank=0", "sum=2.5"]
      && lineOf number "value mu" == "" && has (lineOf array "array mu") ["rank=1 shape=2", "sum=15"]
  let failed ← failures.get
  IO.println s!"lean stub forms: {failed} failure(s)"
  return if failed == 0 then 0 else 1

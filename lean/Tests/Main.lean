/-
SPDX-License-Identifier: Apache-2.0

THE LEAN ADAPTER'S TESTS (lane lean4, 2026-12-07; lane adapters-thin Layer 3, 2026-12-09): `lake test`
(MOJOLEARN_LIB_DIR, MOJOLEARN_RUNTIME_LIB_DIR set).

    lake test                       every test; one summary line `Lean tests: passed N failed M skipped K`; rc 0 / 1
    lake test -- --shard i/n        the i-th of n shards (1-based): the cases are independent, so n processes may run
                                    the shards side by side on the cores of the host

The hand-written tests go through the GENERATED API (Mojolearn.Ridge, Mojolearn.KMeans, Mojolearn.LogisticRegression,
Mojolearn.Metrics.r2Score, Mojolearn.verify): construct, fit, predict, attributes, set / get params, a refusal's words,
an unknown keyword's words, labels as text, the saved state and the model file, clone, the digest, a function, the
verify. Then THE ONE CASE FILE, src/capi/tests/conformance.cases (tools/ops/conformance_cases.py; MOJOLEARN_CASES names
another, the sabotage copy): every estimator case (constructs with its defaults, refuses the case's value at its stage
in the core's words, refuses an unknown fit keyword in the core's words, and in identical mode answers a 64-digit
digest), every split case (THE LIST FORM: a fit of several outputs answers one array per output), every FUNCTION CASE
(kind X, lane thin9-g3: `replayFunction`, through `Runtime.function`), and every MEMBER
CASE (kind M, lane mrun-g3: the C interpreter src/capi/tests/member_cases_run.h's fixed interpreter, through the
adapter's public API; `mcRunCase`). The runner prints `cases <kind> <n>` and `skipped <n>`, fails when it read fewer
records of a kind than the header counts, and fails on a record kind it does not know. Test data is made here or read
from the file; nothing of the adapter computes.
-/
import Mojolearn

open Mojolearn

namespace Mojolearn.Tests

structure Tally where
  passed : Nat := 0
  failed : Nat := 0
  skipped : Nat := 0

def check (cond : Bool) (msg : String) : IO Unit :=
  unless cond do throw (IO.userError msg)

def runOne (t : IO.Ref Tally) (name : String) (act : IO Unit) : IO Unit := do
  try
    act
    t.modify fun s => { s with passed := s.passed + 1 }
  catch e =>
    t.modify fun s => { s with failed := s.failed + 1 }
    IO.eprintln s!"FAIL {name}: {e}"

def skip (t : IO.Ref Tally) (name why : String) : IO Unit := do
  t.modify fun s => { s with skipped := s.skipped + 1 }
  IO.println s!"SKIP {name}: {why}"

/-- The call must refuse, and its text must begin with `want` (the core's words). -/
def expectError {α : Type} (act : IO α) (want : String) : IO Unit := do
  match ← act.toBaseIO with
  | .ok _ => throw (IO.userError s!"expected the refusal {repr want}, the call succeeded")
  | .error e =>
    let got := toString e
    unless got.startsWith want do throw (IO.userError s!"expected {repr want}, got {repr got}")

/-! THE CASE FILE (tools/ops/conformance_cases.py FORMAT): one record per line, TAB-separated tokens, the record's
kind then its JSON value in pre-order (n, t, f, i<int>, d<repr>, s<text>, a<n>, o<n> with k<key> before each entry). -/

/-- A record's value. -/
inductive J where
  | null
  | bool (b : Bool)
  | int (i : Int)
  | num (f : Float)
  | str (s : String)
  | arr (xs : Array J)
  | obj (kv : Array (String × J))
  deriving Inhabited

namespace J

def get (j : J) (k : String) : J :=
  match j with
  | .obj kv => ((kv.find? (·.1 == k)).map (·.2)).getD .null
  | _ => .null

def items : J → Array J
  | .arr xs => xs
  | _ => #[]

def text : J → String
  | .str s => s
  | _ => ""

def isTrue : J → Bool
  | .bool b => b
  | _ => false

def isNull : J → Bool
  | .null => true
  | _ => false

def float? : J → Option Float
  | .int i => some (Float.ofInt i)
  | .num f => some f
  | _ => Option.none

def nat : J → Nat
  | .int i => i.toNat
  | .num f => f.toUInt64.toNat
  | _ => 0

def floats (j : J) : Array Float := j.items.filterMap J.float?

end J

def hexVal (c : Char) : Nat :=
  if c.isDigit then c.toNat - '0'.toNat
  else if 'a' ≤ c && c ≤ 'f' then c.toNat - 'a'.toNat + 10
  else if 'A' ≤ c && c ≤ 'F' then c.toNat - 'A'.toNat + 10
  else 0

/-- A token's <text> unescaped: \\ \t \n \r \xNN. -/
partial def unescapeChars : List Char → String → String
  | [], acc => acc
  | '\\' :: 't' :: r, acc => unescapeChars r (acc.push '\t')
  | '\\' :: 'n' :: r, acc => unescapeChars r (acc.push '\n')
  | '\\' :: 'r' :: r, acc => unescapeChars r (acc.push '\r')
  | '\\' :: '\\' :: r, acc => unescapeChars r (acc.push '\\')
  | '\\' :: 'x' :: a :: b :: r, acc => unescapeChars r (acc.push (Char.ofNat (hexVal a * 16 + hexVal b)))
  | c :: r, acc => unescapeChars r (acc.push c)

def unescape (s : String) : String := unescapeChars s.toList ""

/-- Python's repr of a float (shortest round trip, "nan", "inf", "-inf") as a Float, correctly rounded
(Float.ofScientific). -/
def parseFloat (s : String) : Float :=
  if s == "nan" then 0.0 / 0.0
  else if s == "inf" then 1.0 / 0.0
  else if s == "-inf" then -(1.0 / 0.0)
  else
    let neg := s.startsWith "-"
    -- (thin2-g3: Lean v4.29.1's String.drop answers a String.Slice: `.copy` makes the String these calls take)
    let t := if neg then (s.drop 1).copy else s
    let (mant, ex) : String × Int := match t.splitOn "e" with
      | [m, e] => (m, (if e.startsWith "+" then (e.drop 1).copy else e).toInt?.getD 0)
      | _ => (t, 0)
    let (ip, fp) : String × String := match mant.splitOn "." with
      | [a, b] => (a, b)
      | _ => (mant, "")
    let digits := (ip ++ fp).toNat?.getD 0
    let e10 : Int := ex - Int.ofNat fp.length
    let v := if e10 ≥ 0 then Float.ofScientific digits false e10.toNat
             else Float.ofScientific digits true (-e10).toNat
    if neg then -v else v

/-- The value starting at token `i`, and the token after it. -/
partial def parseAt (ts : Array String) (i : Nat) : Except String (J × Nat) := do
  let some t := ts[i]? | throw s!"the record ends at token {i}"
  let body := (t.drop 1).copy
  match t.front with
  | 'n' => return (.null, i + 1)
  | 't' => return (.bool true, i + 1)
  | 'f' => return (.bool false, i + 1)
  | 'i' =>
    match body.toInt? with
    | some v => return (.int v, i + 1)
    | Option.none => throw s!"a bad integer token {t}"
  | 'd' => return (.num (parseFloat body), i + 1)
  | 's' => return (.str (unescape body), i + 1)
  | 'a' =>
    let mut xs : Array J := #[]
    let mut j := i + 1
    for _ in [0:body.toNat!] do
      let (v, j') ← parseAt ts j
      xs := xs.push v
      j := j'
    return (.arr xs, j)
  | 'o' =>
    let mut kv : Array (String × J) := #[]
    let mut j := i + 1
    for _ in [0:body.toNat!] do
      let some k := ts[j]? | throw s!"an object ends at token {j}"
      unless k.startsWith "k" do throw s!"an object entry without its key: {k}"
      let (v, j') ← parseAt ts (j + 1)
      kv := kv.push (unescape ((k.drop 1).copy), v)
      j := j'
    return (.obj kv, j)
  | _ => throw s!"an unknown token {t}"

/-- The case file: MOJOLEARN_CASES, else src/capi/tests/conformance.cases from the repository root (`lake test` runs in
lean/). -/
def casesPath : IO System.FilePath := do
  if let some p := ← IO.getEnv "MOJOLEARN_CASES" then
    if !p.isEmpty then return System.FilePath.mk p
  for p in ["../src/capi/tests/conformance.cases", "src/capi/tests/conformance.cases"] do
    let fp := System.FilePath.mk p
    if ← fp.pathExists then return fp
  throw (IO.userError "no src/capi/tests/conformance.cases (run tools/ops/gen_function_schema.py, or set MOJOLEARN_CASES)")

/-- The file's records (kind, value) and its header: the `# count <kind> <n>` lines and the schema hash. -/
structure CaseFile where
  records : Array (Char × J) := #[]
  counts : Array (Char × Nat) := #[]
  schemaHash : UInt64 := 0

def readCases (path : System.FilePath) : IO CaseFile := do
  let lines ← IO.FS.lines path
  let mut f : CaseFile := {}
  for line in lines do
    if line.isEmpty then continue
    if line.startsWith "#" then
      match line.splitOn " " with
      | ["#", "count", k, n] => f := { f with counts := f.counts.push (k.front, n.toNat!) }
      | "#" :: "schema_hash" :: h :: _ => f := { f with schemaHash := (h.toNat?.getD 0).toUInt64 }
      | _ => pure ()
      continue
    let toks := (line.splitOn "\t").toArray
    match parseAt toks 1 with
    | .ok (v, _) => f := { f with records := f.records.push (toks[0]!.front, v) }
    | .error why => throw (IO.userError s!"{path}: a record that does not parse: {why}")
  return f

/-! the case values as Lean values (the stated kind first: plan.stated_value's reading) -/

def numberWord (s : String) : Option Float :=
  match s.trimAscii.copy.toLower with
  | "nan" => some (0.0 / 0.0)
  | "inf" | "infinity" => some (1.0 / 0.0)
  | "-inf" | "-infinity" => some (-(1.0 / 0.0))
  | w => if w.isEmpty then Option.none else some (parseFloat w)

/-- A record value as the Lean value Python's would be (lane thin9-g3, for a nested case value: a dict, a tree): null
None, a bool, an int, a float, a text, a list of them, an object a map of text keys. -/
partial def jValue : J → Value
  | .null => .none
  | .bool b => .bool b
  | .int i => .int (Int64.ofInt i)
  | .num f => .float f
  | .str s => .text s
  | .arr xs => .list (xs.map jValue)
  | .obj kv => .map (kv.map fun (k, v) => (Value.text k, jValue v))


/-- Hex text ("0a1f") as bytes (a case's byte strings). -/
def hexBytes (s : String) : ByteArray := Id.run do
  let cs := s.toList.toArray
  let mut b := ByteArray.empty
  for i in [0:cs.size / 2] do
    b := b.push (hexVal cs[2 * i]! * 16 + hexVal cs[2 * i + 1]!).toUInt8
  return b

/-- A case value of `kind`, or none when the value is no such kind (that case is LEFT, counted skipped). (Lane thin9-g3:
`bytes` {bytes: [hex]}, `dict` an object of text keys, `numeric_dict` {numeric_dict: [[key, value], ...]} (lane
last-g3: was read as an object of number keys), `integers` {integers: [ints]} and `tree` any nested value are read
too: they were LEFT.) -/
def caseValue (kind : String) (v : J) : Option Value :=
  match kind, v with
  | "None", _ | "none", _ => some .none
  | "bytes", .obj _ => some (.bytes ((v.get "bytes").items.map fun h => hexBytes h.text))
  | "dict", .obj kv => some (.map (kv.map fun (k, x) => (Value.text k, jValue x)))
  -- (lane last-g3: the generator writes a numeric dict as {"numeric_dict": [[key, value], ...]} and an integers tuple
  -- as {"integers": [ints]} (gen_member_schema.py `_construct_kind`); this runner read them as an object of number keys
  -- and a bare list, so both were LEFT or wrong)
  | "numeric_dict", .obj _ =>
    let pairs := (v.get "numeric_dict").items
    if pairs.all (fun kv => kv.items.size == 2) then
      some (.map (pairs.map fun kv => (jValue kv.items[0]!, jValue kv.items[1]!)))
    else Option.none
  | "integers", .obj _ => some (.integers ((v.get "integers").items.filterMap fun x => match x with
      | .int i => some (Int64.ofInt i)
      | _ => Option.none))
  | "tree", x => some (.tree (jValue x))
  | "int", .int i => some (.int (Int64.ofInt i))
  | "int", .num f => if f == f.floor then some (.int f.toInt64) else Option.none
  | "int", .str s => (s.trimAscii.copy.toInt?).map fun i => Value.int (Int64.ofInt i)
  | "float", .str s => (numberWord s).map Value.float
  | "float", x => x.float?.map Value.float
  | "bool", .bool b => some (.bool b)
  | "bool", .int i => if i == 0 || i == 1 then some (.bool (i == 1)) else Option.none
  | "str", .str s => some (.text s)
  | "numbers", .arr xs => if xs.all (·.float?.isSome) then some (.numbers ⟨xs.filterMap J.float?⟩) else Option.none
  | "texts", .arr xs => some (.texts (xs.map J.text))
  | "integers", .arr xs => some (.integers (xs.filterMap fun x => match x with
      | .int i => some (Int64.ofInt i)
      | _ => Option.none))
  | _, .arr rows =>
    if rows.all (fun r => match r with | .arr _ => true | _ => false) && rows.size > 0 then
      let width := rows[0]!.items.size
      if rows.all (fun r => r.items.size == width && r.items.all (·.float?.isSome)) then
        some (.array (NDArray.ofFloatArray ⟨rows.foldl (fun acc r => acc ++ r.floats) #[]⟩ #[rows.size, width]))
      else Option.none
    else if rows.all (·.float?.isSome) then some (.array (NDArray.vector (rows.filterMap J.float?)))
    else Option.none
  | _, _ => Option.none

/-- A list of {param, kind, value} entries as keywords, or none when one value is no such kind. -/
def caseKwargs (entries : J) : Option Kwargs :=
  entries.items.foldl (init := some #[]) fun acc c => do
    let kw ← acc
    let v ← caseValue (c.get "kind").text (c.get "value")
    return kw.push ((c.get "param").text, v)

/-- A case's fixture: rows x cols of X (row-major), y, and y as class codes. -/
structure Fixture where
  rows : Nat
  cols : Nat
  x : Array Float
  y : Array Float
  yCodes : Array Float
  deriving Inhabited

def fixtureOf (j : J) : Fixture :=
  { rows := (j.get "rows").nat, cols := (j.get "cols").nat, x := (j.get "x").floats, y := (j.get "y").floats,
    yCodes := (j.get "y_codes").floats }

/-- THE LEAN RUNNER'S SKIP RULES (the data the template's rule tables held: tools/ops/adapter_templates/lean_template.py
`WHOLE_SKIPS` and the replay's own rules, moved here so the case file stays language-free): an estimator case whose
"skip" is one of these words is skipped with that word. -/
def wholeSkips : Array String := #["nested", "own_smoke"]

/-- Every verify lane (kind V) is skipped by Lean: the core verify runs them, and `testVerify` runs the whole verify.
(Lane thin9-g3: the function cases, kind X, are replayed: `replayFunction`.) -/
def skippedKinds : Array (Char × String) :=
  #[('V', "a verify lane: Lean runs the whole verify (testVerify)")]

/-! the hand-written tests -/

/-- 12 rows x 3 columns of test data, row-major float64, and a target that depends on them. -/
def xRows : Nat := 12
def xCols : Nat := 3
def xData : Array Float :=
  (Array.range (xRows * xCols)).map fun k => Float.ofNat ((k * 7 + 3) % 11) + 0.25 * Float.ofNat (k / xCols)
def X : NDArray := NDArray.ofFloatArray ⟨xData⟩ #[xRows, xCols]
def yReg : NDArray :=
  NDArray.vector ((Array.range xRows).map fun i => 2.0 * xData[i * xCols]! - xData[i * xCols + 1]! + 0.5)
def yLabels : Array String := (Array.range xRows).map fun i => if i % 2 == 0 then "even" else "odd"

def testRidge : IO Unit := do
  let m ← Ridge.new { alpha := 0.5, solver := "eig", fitIntercept := true }
  m.fit X yReg
  let p ← (← m.predict X).toNDArray
  check (p.size == xRows) s!"predict gave {p.size} values, not {xRows}"
  check (p.dtype == .f32) s!"predict gave {p.dtype.name}, not F32"
  let coef ← (← m.coef_).toNDArray
  check (coef.size == xCols) s!"coef_ has {coef.size} values, not {xCols}"
  match ← m.nFeaturesIn_ with
  | .int n => check (n == 3) s!"n_features_in_ is {n}"
  | v => throw (IO.userError s!"n_features_in_ is {v}")
  let s ← (← m.score X yReg).toFloat
  check (s > 0.9) s!"score {s} on its own training rows"

def testRefusals : IO Unit := do
  let m ← Ridge.new
  expectError (m.fit X yReg (kwargs := #[("bogus", 1)]))
    "TypeError: Ridge.fit() got an unexpected keyword argument 'bogus'"
  let n ← Ridge.new { normalize := true }
  expectError (n.fit X yReg) "NotImplementedError"
  expectError (Ridge.new (kwargs := #[("not_a_parameter", 1)])) "TypeError"
  let u ← Ridge.new
  expectError (u.predict X) ""

def testParams : IO Unit := do
  let m ← Ridge.new { alpha := 0.5 }
  m.setParams { alpha := 2.0 }
  match ← m.getParam "alpha" with
  | .float a => check (a == 2.0) s!"alpha is {a} after set_params"
  | v => throw (IO.userError s!"alpha is {v}")
  let ps ← m.getParams
  check (ps.any (·.1 == "solver")) "get_params has no solver"
  let c ← m.clone
  check ((← c.model.className) == "Ridge") "the clone is not a Ridge"

def sameBytes (a b : Value) : IO Bool := do
  return (← a.toNDArray).bytes.data == (← b.toNDArray).bytes.data

def testSaved : IO Unit := do
  let m ← Ridge.new { alpha := 0.5 }
  m.fit X yReg
  let p ← m.predict X
  let r ← Ridge.loadState (← m.saveState)
  check (← sameBytes p (← r.predict X)) "the restored state predicts other bytes"
  let f ← Ridge.loadModel (← m.saveModel)
  check (← sameBytes p (← f.predict X)) "the loaded model file predicts other bytes"
  expectError (KMeans.loadState (← m.saveState)) ""

def testKMeans : IO Unit := do
  let m ← KMeans.new { nClusters := 2, nInit := 1, randomState := 0 }
  m.fit X
  let labels ← (← m.predict X).toNDArray
  check (labels.size == xRows) s!"predict gave {labels.size} labels"
  let centers ← (← m.clusterCenters_).toNDArray
  check (centers.shape == #[2, xCols]) s!"cluster_centers_ is {centers.shape}"

def testTextLabels : IO Unit := do
  let y ← IO.ofExcept (NDArray.ofStrings yLabels)
  let m ← LogisticRegression.new { maxIter := 200 }
  m.fit X y
  match ← m.predict X with
  | .texts t => check (t.all fun s => s == "even" || s == "odd") s!"predict gave {t}"
  | v => throw (IO.userError s!"predict on text labels gave {v}")
  match ← m.classes_ with
  | .texts t => check (t == #["even", "odd"]) s!"classes_ is {t}"
  | v => throw (IO.userError s!"classes_ is {v}")

def testDigest : IO Unit := do
  let col ← Mojolearn.column
  let m ← Ridge.new
  m.fit X yReg
  if col[2]! == "identical" then
    let d ← m.digest
    check (d.length == 64) s!"digest {d}"
  else
    expectError m.digest ""

def testFunction : IO Unit := do
  let v ← Metrics.r2Score yReg yReg
  match v with
  | .float s => check (s == 1.0) s!"r2_score of y with itself is {s}"
  | .array a => check (a.getFloat 0 == 1.0) s!"r2_score of y with itself is {a.getFloat 0}"
  | other => throw (IO.userError s!"r2_score gave {other}")

/-- Whole numbers as a little-endian int64 NDArray (test data). -/
def i64s (xs : Array Nat) : NDArray := Id.run do
  let mut b := ByteArray.empty
  for x in xs do
    for k in [0:8] do
      b := b.push ((x >>> (8 * k)) % 256).toUInt8
  return NDArray.ofBytes b .i64 #[xs.size]

/-- X as a CSR matrix of every entry (the core makes it dense for a method that takes dense X only). -/
def xCsr : NDArray :=
  NDArray.csr xRows xCols (some (NDArray.ofFloatArray ⟨xData⟩))
    (i64s ((Array.range (xRows * xCols)).map (· % xCols))) (i64s ((Array.range (xRows + 1)).map (· * xCols)))

def testSparse : IO Unit := do
  let a ← Ridge.new { alpha := 0.5 }
  a.fit X yReg
  let b ← Ridge.new { alpha := 0.5 }
  b.fit xCsr yReg
  check (← sameBytes (← a.predict X) (← b.predict xCsr)) "a CSR X predicts other bytes than the same dense X"

def testNested : IO Unit := do
  let r ← Ridge.new { alpha := 2.0 }
  let v ← VotingRegressor.new { estimators := .given (.estimators #["r"] #[.model r.model]) }
  match ← v.getParam "estimators" with
  | .estimators names _ => check (names == #["r"]) s!"get_param(estimators) names {names}"
  | other => throw (IO.userError s!"get_param(estimators) gave {other}")

def testGrid : IO Unit := do
  let g ← ParameterGrid.new { paramGrid := .given (.map #[(.text "alpha", .list #[.float 0.1, .float 1.0, .float 10.0])]) }
  let n ← g.size
  check (n == 3) s!"len(ParameterGrid) is {n}"
  let mut k := 0
  for _ in g do
    k := k + 1
  check (k == 3) s!"the ParameterGrid iterated {k} items"

def testDigestValue : IO Unit := do
  match ← Mojolearn.digest (.list #[.int 1, .text "a", .array X]) with
  | .text s => check (s.length > 0) "the digest of a value is empty"
  | other => throw (IO.userError s!"digest of a value gave {other}")

/-- Explicit folds as a cv through the core (one nested value the core recognises), and a named-value classes list read
back as given; get_params whole in one call (lane adopt-jl-lean, core-forms B4) holds the same classes. (Lane
adapters-thin: the container reads are the core's nested RESULT, replayed by the cases; no Runtime.contain. Lane
adopt-jl-lean, core-forms B1: no Runtime.containDict, a keyed state attribute is the core's present answer.) -/
def testFormsB : IO Unit := do
  let half := xRows / 2
  let first := Array.range half
  let second := (Array.range (xRows - half)).map (· + half)
  let cv := Value.ofFolds #[(first, second), (second, first)]
  let r ← Ridge.new {}
  let out ← Runtime.function Runtime.noSlot "model_selection.cross_validate" #[("X", some X), ("y", some yReg)]
    #[("estimator", .estimator r.model), ("cv", cv)]
  match out.field? "test_score" with
  | some (.array s) => check (s.size == 2) s!"two explicit folds gave {s.size} scores"
  | _ => throw (IO.userError s!"cross_validate with explicit folds answered {out}")
  let mlb ← Estimator.make "MultiLabelBinarizer" #[("classes", .texts #["c", "a", "b"])]
  match ← mlb.getParam "classes" with
  | .texts xs => check (xs == #["c", "a", "b"]) s!"classes read back as {xs}"
  | other => throw (IO.userError s!"classes read back as {other}")
  let all ← mlb.getParams false
  match all.find? (·.1 == "classes") with
  | some (_, .texts xs) => check (xs == #["c", "a", "b"]) s!"get_params' classes read back as {xs}"
  | other => throw (IO.userError s!"get_params' classes read back as {other.map (·.2)}")

/-- lane forms-c: THE TABLE X as the C file lays it out (capi/mojolearn_core.h "A TABLE X"), read back without a core
call; then a text column given to Ridge, refused in the core's words. -/
def testTable : IO Unit := do
  let t : Table := { rows := 3, columns := #[
      .numbers (NDArray.vector #[1.5, 2.5, 3.5]),
      .texts #[some "red", none, some "blu"],
      .codes (i64s #[1, 0, 1]) #["a", "b"]] }
  let w ← Runtime.tableWords t
  let want : Array Int64 := #[3, 3, 3,
    1, 0, 3, 0, 0, 1, 3,
    2, 1, 3, 0, 0, -1, -1, 3, 0, 3, 0, 3, 3, 6, 114, 101, 100, 98, 108, 117,
    5, 2, 3, 0, 1, 3, 3,
    2, 2, 2, 0, 0, -1, -1, 3, 3, 0, 1, 2, 97, 98]
  check (w == want) s!"the table's words {w}"
  let m ← Ridge.new
  expectError (m.fit t (NDArray.vector #[1.0, 2.0, 3.0])) "TypeError: mojolearn: X column 1 holds text"

/-- The natural number after `"<key>": ` in a verify answer (core/verify_documents.mojo `_answer`: {"lines", "exit",
"report"} with the report's "counts"); none when the key is absent. -/
def answerNat (text key : String) : Option Nat :=
  match text.splitOn ("\"" ++ key ++ "\": ") with
  | _ :: rest :: _ =>
    let ds := rest.toList.takeWhile Char.isDigit
    if ds.isEmpty then none else some (ds.foldl (fun n c => n * 10 + (c.toNat - '0'.toNat)) 0)
  | _ => none

/-- The first lane cell's digest (64 characters) in a verify answer, [] when there is none. -/
def answerDigest (text : String) : List Char :=
  match text.splitOn "\"cells\"" with
  | _ :: cells :: _ =>
    match cells.splitOn "\"digest\": \"" with
    | _ :: rest :: _ => rest.toList.take 64
    | _ => []
  | _ => []

/-- lane w9-test-tiers: THE VERIFY'S SCOPE, as src/capi/tests/smoke_verify.h reads it. MOJOLEARN_VERIFY_UNITS unset,
empty or "all": every lane (the release, with MOJOLEARN_VERIFY_STRICT=1); "none": no lane; else a comma list of the
library's units: their lanes only, through the core's own selection (`verifyLanes (units := ...)`: the lanes run in
parallel inside the core). The tamper check runs in every scope: MinMaxScaler's lane twice untouched (one digest) and
once with its first input word moved (another digest), so the verify can still fail. -/
def testVerifyScope (scope : String) (strict : Bool) : IO Unit := do
  check (!strict) s!"MOJOLEARN_VERIFY_STRICT=1 with MOJOLEARN_VERIFY_UNITS={scope}: the strict verify runs every lane"
  if scope != "none" then
    let ans ← Mojolearn.verifyLanes (units := .given (.text scope))
    let text := match ans with | .text s => s | _ => ""
    let code := answerNat text "exit"
    let ok := code == some 0 || code == some 1 || code == some 4 || code == some 5
    unless ok do IO.println s!"verify_lanes(units={scope}) answered: {text}"
    check ok s!"verify_lanes(units={scope}) was refused (exit {repr code})"
    check (answerNat text "refused" == some 0) s!"verify units {scope}: lanes refused ({repr (answerNat text "refused")})"
    check (answerNat text "unstable" == some 0) s!"verify units {scope}: lanes unstable ({repr (answerNat text "unstable")})"
    let differs := (answerNat text "differs").getD 0
    if differs > 0 then
      IO.println s!"verify RECORD OWED: {differs} lanes of units {scope} differ from a stale reference (not a pass)"
    -- audit w60a-verify-units (2026-12-13): units with no verify table (a stack unit; or recipe / evidence, whose
    -- tables hold no lane) select no lane and the core's verdict of no lane is exit 0: said, never read as a pass
    let ran := ["matched", "differs", "owed", "refused", "unstable", "not_on_column"].foldl
      (fun n k => n + (answerNat text k).getD 0) 0
    if ran == 0 then
      IO.println s!"verify NOT VERIFIED: units {scope} hold no verify lane: no lane ran (not a pass)"
  else
    IO.println "verify scope none: no lane run (the tamper check still runs)"
  let digestOf := fun (v : Value) => match v with | .text s => answerDigest s | _ => []
  let plain ← Mojolearn.verifyLanes (lanes := .given (.text "MinMaxScaler"))
  let again ← Mojolearn.verifyLanes (lanes := .given (.text "MinMaxScaler"))
  let moved ← Mojolearn.verifyLanes (lanes := .given (.text "MinMaxScaler")) (tamper := .given (.bool true))
  check ((digestOf plain).length == 64) "MinMaxScaler's lane gave no digest"
  check (digestOf plain == digestOf again) "MinMaxScaler's lane run twice gave two digests"
  check ((digestOf moved).length == 64 && digestOf moved != digestOf plain)
    "MinMaxScaler's lane with its first input word moved gave the untampered digest: the verify cannot fail"
  let cov ← Mojolearn.verifyCoverage
  check (cov.size > 0) "the coverage listing is empty"

def testVerify : IO Unit := do
  let col ← Mojolearn.column
  if col[2]! != "identical" then
    expectError Mojolearn.verify ""
    return
  let scope := (← IO.getEnv "MOJOLEARN_VERIFY_UNITS").getD ""
  if scope != "" && scope != "all" then
    testVerifyScope scope ((← IO.getEnv "MOJOLEARN_VERIFY_STRICT") == some "1")
    return
  let rows ← Mojolearn.verify
  check (rows.size > 0) "the verify ran no lane"
  -- lane w6-core (AGENTS.md "RELEASE-ONLY WORK": a stale reference in a round is RECORD OWED, never a red): a lane that
  -- DIFFERS from its reference fails only under MOJOLEARN_VERIFY_STRICT=1 (the release run and the verify smoke set
  -- it; capi/tests/smoke_verify.h reads the same word); otherwise it is counted and printed as record owed
  let strict := (← IO.getEnv "MOJOLEARN_VERIFY_STRICT") == some "1"
  let bad := rows.filter fun r =>
    (strict && r.outcome == "differs") || r.outcome == "refused" || r.outcome == "unstable"
  check bad.isEmpty s!"{bad.size} lanes failed, the first {repr (bad[0]?.map (·.lane))}"
  let stale := rows.filter fun r => r.outcome == "differs"
  unless strict || stale.isEmpty do
    IO.println s!"verify RECORD OWED: {stale.size} of {rows.size} lanes differ from a stale reference, the first {repr (stale[0]?.map (·.lane))} (MOJOLEARN_VERIFY_STRICT=1 fails on them)"
  -- the verify can still fail in every mode: the tamper moves a digest of the same lanes run again (a stale reference
  -- does not hide it), and under the strict word it is a DIFFERS
  let tampered ← Mojolearn.verify (tamper := true)
  check ((tampered.zip rows).any fun p => p.1.digest != "" && p.1.digest != p.2.digest)
    "the tampered verify moved no digest: it cannot fail"
  if strict then
    check (tampered.any fun r => r.outcome == "differs") "the tampered verify found nothing: it cannot fail"
  let cov ← Mojolearn.verifyCoverage
  check (cov.size > 0) "the coverage listing is empty"

/-! the replay of the case file -/

/-- The case's fit data as its fit takes it (the fit's input words, read from the core) in the case's fit form (the C
smoke's `case_fit_of`; lane thin9-g3: every form, was "xy" only): "xy" / "y_only" X and y as the inputs name them (y
class codes, or the float y; no X for an X-less fit); "label_counts" X one column of ones (each row's label count) and
y the codes; "y_column" no X, y the float y as rows x 1; "y_pairs" X, y rows x 2 (each row's code, its float y);
"epochs" X of rank 3 as n epochs of one channel x cols samples. An X the fit takes at rank 3 (MOJOLEARN_INPUT_X3) is n
sequences of cols steps of one feature. -/
def caseData (name : String) (fx : Fixture) (form : String := "xy") (seriesTimes : Bool := false) :
    IO (Option NDArray × Option NDArray) := do
  let info ← Runtime.methodInfo name "fit"
  let inputs := (info[2]!).toUInt64
  let x3 := inputs &&& 512 != 0
  let shape : Array Nat :=
    if x3 && form == "epochs" then #[fx.rows, 1, fx.cols]
    else if x3 then #[fx.rows, fx.cols, 1]
    else #[fx.rows, fx.cols]
  let x := NDArray.ofFloatArray ⟨fx.x⟩ shape
  match form with
  | "label_counts" =>
    return (some (NDArray.ofFloatArray ⟨Array.replicate fx.rows 1.0⟩ #[fx.rows, 1]), some (NDArray.vector fx.yCodes))
  | "y_column" => return (none, some (NDArray.ofFloatArray ⟨fx.y⟩ #[fx.rows, 1]))
  | "y_pairs" =>
    let pairs := (Array.range fx.rows).foldl (fun acc i => (acc.push (fx.yCodes[i]?.getD 0.0)).push (fx.y[i]?.getD 0.0)) #[]
    return (some x, some (NDArray.ofFloatArray ⟨pairs⟩ #[fx.rows, 2]))
  | _ =>
    -- (the C smoke's rules: an X-less fit is NO_X without X, an optional X "X?" keeps the fixture's X; a float y of an
    -- X-less fit, or beside the "series_times" fixture's times, is ONE series of `rows` observations, 1 x rows)
    let noX := inputs &&& 256 != 0 && inputs &&& 1 == 0
    let series := inputs &&& 4 == 0 && inputs &&& 2 != 0 && (noX || (inputs &&& 1 != 0 && seriesTimes))
    let y : Option NDArray :=
      if inputs &&& 4 != 0 then some (NDArray.vector fx.yCodes)
      else if series then some (NDArray.ofFloatArray ⟨fx.y⟩ #[1, fx.rows])
      else if inputs &&& 2 != 0 then some (NDArray.vector fx.y)
      else none
    return (if noX then none else some x, y)

/-- The case's fit: first its X-less, keyword-free first stage when the case names one (`before`, the method of the
estimator's conformance_before_fit: AutoARIMA's search), then the fit. -/
def caseFit (e : Estimator) (x y : Option NDArray) (kw : Kwargs) (before : String := "") : IO Unit := do
  if !before.isEmpty then
    let _ ← e.call before
  let _ ← e.call "fit" x y none kw

/-- One estimator record (kind E), every case of it, as the C smoke's conformance_case and column_conformance_case
replay it (lane last-g3: the refusal by name, the SPEC construction, numeric labels, a target axis and the mode case
added; they were skipped or absent). -/
def replayCase (t : IO.Ref Tally) (c : J) (fixtures : Array (String × Fixture)) (column : Array String) : IO Unit := do
  let name := (c.get "name").text
  let why := (c.get "skip").text
  if why == "c_pending" || why == "unrouted" then
    -- refused by name at its construction, before any parameter check: that refusal is the whole case
    runOne t s!"{name}: refused by name ({why})" do
      expectError (Estimator.make name) ""
    return
  if why == "spec" then
    -- a SPEC estimator's case is its construction by name with its construct values
    if let some kw := caseKwargs (c.get "construct") then
      runOne t s!"{name}: constructs (a SPEC value)" do
        let _ ← Estimator.make name kw
    else
      skip t name "LEFT: a construct value Lean cannot pass"
    return
  if wholeSkips.contains why then
    skip t name why
    return
  -- (lane thin9-g3: every fit form is replayed, `caseData`; was "xy" only, the rest skipped as "replayed by the C
  -- smoke"; a rank-3 X likewise, was skipped)
  let fitForm := match c.get "fit_form" with
    | .str s => s
    | _ => "xy"
  -- the X-less first stage (the C smoke's before_fit, MOJOLEARN_OP_PARTIAL_FIT): the case names its method
  -- (the case states `before_fit` "PARTIAL_FIT" for the C smoke, which runs that op; a language calls the stage by its
  -- method name, `before_fit_method`: the schema's conformance_before_fit, AutoARIMA's "search", which
  -- tools/ops/gen_member_schema.py writes since lane core11; lane last-g3: a case without it FAILS, was a skip)
  let before := (c.get "before_fit_method").text
  if !(c.get "before_fit").isNull && !((c.get "before_fit") matches .bool false) && before.isEmpty then
    runOne t s!"{name}: its first stage" (throw (IO.userError
      "the case states a first stage and names no method (`before_fit_method`): the case file is older than the runner"))
    return
  let fxName := match c.get "fixture" with
    | .str s => s
    | _ => "shared"
  let some fx := (fixtures.find? (·.1 == fxName)).map (·.2)
    | skip t name s!"no fixture {fxName} in the case file"
  let (some construct, some keywords) := (caseKwargs (c.get "construct"), caseKwargs (c.get "fit_keywords"))
    | skip t name "LEFT: a construct value or fit keyword Lean cannot pass"
  let dataOf := fun (nm : String) (f : Fixture) => caseData nm f fitForm (fxName == "series_times")
  let fitOf := fun (e : Estimator) (x y : Option NDArray) (kw : Kwargs) => caseFit e x y kw before
  if (c.get "gpu_only").isTrue && column[0]! == "cpu" then
    -- (lane thin9-g3, the C smoke's case_gpu_only_here; was a skip): kernels on a GPU column only (IVFIndex): on the
    -- CPU library it constructs and its fit is refused in the core's words ("needs a GPU"), nothing after
    runOne t s!"{name}: constructs, and its fit is refused on a CPU library" do
      let (x, y) ← dataOf name fx
      let e ← Estimator.make name construct
      match ← (fitOf e x y keywords).toBaseIO with
      | .ok _ => throw (IO.userError "the fit succeeded on a CPU library")
      | .error err =>
        check (((toString err).splitOn "needs a GPU").length > 1) s!"refused with {repr (toString err)}"
    return
  runOne t s!"{name}: constructs with its defaults" do
    let _ ← Estimator.make name construct
  runOne t s!"{name}: an unknown fit keyword" do
    let (x, y) ← dataOf name fx
    let e ← Estimator.make name construct
    expectError (fitOf e x y (keywords.push ("bogus", .bool true))) (c.get "unknown_keyword").text
  let r := c.get "refusal"
  if !r.isNull then
    match caseValue (r.get "kind").text (r.get "value") with
    | Option.none => skip t s!"{name} refusal" "LEFT: its refused value is no value of its kind"
    | some value =>
      let param := (r.get "param").text
      let text := (r.get "text").text
      runOne t s!"{name}: refuses {param} at its stage" do
        let kw := (construct.filter (·.1 != param)).push (param, value)
        if (r.get "stage").text == "construct" then
          expectError (Estimator.make name kw) text
        else
          let (x, y) ← dataOf name fx
          -- the construction inside the refusal too (as the C++ and Rust runners): a value the core refuses at
          -- construction where the case states the fit stage is the same refusal (was thrown outside it)
          expectError (Estimator.make name kw >>= fun e => fitOf e x y keywords) text
  -- lane last-g3 (the C smoke's ABI 6 cases): numeric labels (the codes x 10, float64, given as held: the core encodes
  -- them) predicted back as labels, classes_ [0, 10] float64; a target axis (y and 2 y) predicted as two columns
  if (c.get "labels").isTrue then
    runOne t s!"{name}: numeric labels predicted back, classes_ [0, 10]" do
      let (x, _) ← dataOf name fx
      let e ← Estimator.make name construct
      fitOf e x (some (NDArray.vector (fx.yCodes.map (· * 10.0)))) keywords
      let p ← (← e.call "predict" x).toNDArray
      for i in [0:p.size] do
        let v := p.getFloat i.toUSize
        check (v == 0.0 || v == 10.0) s!"labelled predict row {i}: {v}"
      match ← e.attr "classes_" with
      | .list items | .tuple items =>
        -- a CONTAINER attribute (ExtraTreesClassifier / GaussianProcessClassifier classes_, core/
        -- member_container_result.mojo) answers its items: the two labels as numbers (was "expected an array, got
        -- [0.000000, 10.000000]")
        let vs := items.filterMap Value.float?
        check (items.size == 2 && vs.size == 2 && vs[0]! == 0.0 && vs[1]! == 10.0)
          s!"classes_ of numeric labels is {(Value.list items).render}"
      | v =>
        let cls ← v.toNDArray
        check (cls.dtype == .f64 && cls.size == 2 && cls.getFloat 0 == 0.0 && cls.getFloat 1 == 10.0)
          s!"classes_ of numeric labels is {cls.dtype.name} of {cls.size} values"
  let targets := match c.get "targets" with
    | .int k => k.toNat
    | _ => 0
  if targets > 0 then
    runOne t s!"{name}: {targets} targets predicted as {targets} columns" do
      let (x, _) ← dataOf name fx
      let e ← Estimator.make name construct
      let ys := (Array.range fx.rows).foldl
        (fun acc i => (acc.push (fx.y[i]?.getD 0.0)).push (2.0 * fx.y[i]?.getD 0.0)) (#[] : Array Float)
      fitOf e x (some (NDArray.ofFloatArray ⟨ys⟩ #[fx.rows, targets])) keywords
      -- one prediction column per target where the estimator has a predict (the core's answer, mojolearn_estimator_
      -- method, as the Rust and C++ runners' has_method): UMAP's supervised fit takes a target axis with no predict,
      -- as in Python (was called: "'UMAP' object has no attribute 'predict'")
      match ← (Runtime.methodInfo name "predict").toBaseIO with
      | .ok _ =>
        let p ← (← e.call "predict" x).toNDArray
        check (p.shape == #[fx.rows, targets]) s!"predict shape {p.shape}"
      | .error _ => pure ()
  -- lane last-g3 (the C smoke's column_conformance_case mode part): on a fast library the case's `on_fast` side
  -- (served: made and fitted; else refused at its stage); an identical library answers numeric_mode='fast'
  let md := c.get "mode"
  if !md.isNull then
    let param := (md.get "param").text
    if column[2]! == "identical" then
      runOne t s!"{name}: {param}='fast' on an identical library is answered" do
        let (x, y) ← dataOf name fx
        let e ← Estimator.make name ((construct.filter (·.1 != param)).push (param, .text "fast"))
        fitOf e x y keywords
    else
      let onFast := md.get "on_fast"
      if !onFast.isNull then
        let asked := (onFast.get "value").text
        let kw := (construct.filter (·.1 != param)).push (param, .text asked)
        if (onFast.get "served").isTrue then
          runOne t s!"{name}: {param}='{asked}' is served" do
            let (x, y) ← dataOf name fx
            let e ← Estimator.make name kw
            fitOf e x y keywords
        else
          runOne t s!"{name}: refuses {param}='{asked}' on this column" do
            let text := (onFast.get "text").text
            if (md.get "stage").text == "construct" then
              expectError (Estimator.make name kw) text
            else
              let (x, y) ← dataOf name fx
              expectError (Estimator.make name kw >>= fun e => fitOf e x y keywords) text
  -- lane thin6-g3 (decided item 8; tools/ops/gen_member_schema.py `column_cases`): the device case of THIS column.
  -- On a GPU library device='cpu' is SERVED ("served": the core forwards it to libmojolearn_core beside it,
  -- core/column_forward.mojo): construct and fit, expect success. On the CPU library device='gpu' is refused at its
  -- stage in the core's words.
  let d := c.get "device"
  if !d.isNull then
    let param := (d.get "param").text
    let onCol := if column[0]! == "cpu" then d.get "on_cpu" else d.get "on_gpu"
    if !onCol.isNull then
      let asked := (onCol.get "value").text
      let kw := (construct.filter (·.1 != param)).push (param, .text asked)
      if (onCol.get "served").isTrue then
        runOne t s!"{name}: {param}='{asked}' is served" do
          let (x, y) ← dataOf name fx
          let e ← Estimator.make name kw
          fitOf e x y keywords
      else
        runOne t s!"{name}: refuses {param}='{asked}' on this column" do
          let text := (onCol.get "text").text
          if (d.get "stage").text == "construct" then
            expectError (Estimator.make name kw) text
          else
            -- (the construction inside the refusal: GEE / MixedLM / MixedGLM refuse device='gpu' at their construction
            -- on a CPU library, the case's stage the fit; was thrown outside expectError)
            let (x, y) ← dataOf name fx
            expectError (Estimator.make name kw >>= fun e => fitOf e x y keywords) text
  if (c.get "digest").isTrue && column[2]! == "identical" then
    runOne t s!"{name}: the fitted digest" do
      let (x, y) ← dataOf name fx
      let e ← Estimator.make name construct
      fitOf e x y keywords
      let d ← e.digest
      check (d.length == 64) s!"digest {d}"

/-- One split record (kind S): THE LIST FORM (lane adapters-thin, K2). A fit on rows x outputs labels answers the
method as a list of one rows x k_j array per output (the core cuts by its counts attribute); a fit of one output answers
the whole rows x k array. -/
def testSplit (s : J) : IO Unit := do
  let est := (s.get "estimator").text
  let method := (s.get "method").text
  let rows := (s.get "rows").nat
  let outputs := (s.get "outputs").nat
  let counts := (s.get "counts").items.map J.nat
  let xs := (s.get "x").floats
  let ys := (s.get "y").floats
  let X := NDArray.ofFloatArray ⟨xs⟩ #[rows, (s.get "cols").nat]
  let Y := NDArray.ofFloatArray ⟨ys⟩ #[rows, outputs]
  -- lane fault-arms (2026-12-09): a META made from a nested base (MultiOutputClassifier estimator := ...): the base
  -- made with its defaults and handed over (the core clones it at construction)
  let nested := s.get "nested"
  let args : Array (String × Value) ← if nested.isNull then pure #[] else do
    let base ← Estimator.make (nested.get "estimator").text
    pure #[((nested.get "param").text, Value.estimator base)]
  let m ← Estimator.make est args
  m.fit X (some Y)
  let parts ← match ← m.call method (some X) with
    | .list ps => pure ps
    | other => throw (IO.userError s!"{est}.{method}: the answer of {outputs} outputs is not a list: {other}")
  check (parts.size == outputs) s!"{est}.{method}: {parts.size} parts, want {outputs}"
  for j in [0:parts.size] do
    let shape : Array Nat := match parts[j]! with
      | .array p => p.shape
      | _ => #[]
    check (shape == #[rows, counts[j]!]) s!"{est}.{method}: part {j} is {shape}"
  let whole := match s.get "whole" with
    | .bool b => b
    | _ => true
  if !whole then return  -- a META fits a 2-D label matrix only: no one-output answer to compare
  let first := NDArray.ofFloatArray ⟨(Array.range rows).map fun i => ys[i * outputs]!⟩ #[rows]
  let one ← Estimator.make est
  one.fit X (some first)
  let shape : Array Nat := match ← one.call method (some X) with
    | .array p => p.shape
    | _ => #[]
  check (shape == #[rows, counts[0]!]) s!"{est}.{method} of one output is {shape}, not one array"

/-! THE MEMBER CASES (kind M; lane mrun-g3, 2026-12-09). The C interpreter src/capi/tests/member_cases_run.h
(its function beside each word below) in Lean, through the adapter's PUBLIC API: `Estimator.make` (mc_make),
`Estimator.call` / `Estimator.callArrays` (mc_method: a method with block arrays answers every output), `attr`
(mc_attribute_field), `saveModel` + `Estimator.modelFormat` (save), `loadModel` (load), `clone`, `setParams`, `digest`.
No per-case code: each record is read by this one fixed interpreter (docs/plans/CONFORMANCE_MEMBER_CASES.md). Every
expectation word the C implements is implemented with its meaning. (Lane thin9-g3, the two former skips gone: a
`framework` make runs through `Estimator.makeFramework`, mojolearn_estimator_new_framework; a rank-0 answer is read in
its stored form, a rank-0 NDArray of its dtype and bytes (`Runtime.answerRankZero` on for the case), so `dtype` and
`bits` of it are checked.)
(Lane mrun2-g3: a fit's positive `classes` word is passed as the C `classes` word, `Estimator.call (classes := n)`;
the former skip of it is gone, thin8-g3 closed the adapter gap.)
VERSION 2 (lane mrun2-g3; the form's section 8, the C reference's version-2 functions named beside each piece below):
a case lists the version-2 words it uses (`words`) and this runner FAILS a case naming a word it does not implement
(mc_word_known); calls may be a public function (mc_function), a handle attribute's RESULT, the training digest, a
get_param, a framework make; the answer's state outputs are taken as states (mc_take_states); values and construct
values name states (ref, refs), dicts, arrays and earlier outputs (from); arrays come as IEEE words (bits), a fill rule
(mc_fill_bytes) or a reshape; an expectation selects (at / row / col), transforms (apply) and relates to another
output's view (mc_view_of, mc_other_side); a refusal may let the call be served (or_served) and name several phrases
(contains_all); a case file may be bytes (hex). An output's `positions` mark (core8) asks a 1-based language to shift
its expected values (values, in_set, not_in, partition); Lean's index base is 0, so the mark shifts nothing here.
A failure prints `FAIL member case <lane>.<name> call <k> (<op>): ...`; the case counts failed. Serial by nature within a
case (its calls are one walk of one state); the cases themselves are sharded like every other record (`--shard`). -/

/-- A record number: an integer, a float, or one of the words "inf" / "-inf" / "nan" (conformance_cases.py
`_is_number_word`). -/
def J.number? : J → Option Float
  | .int i => some (Float.ofInt i)
  | .num f => some f
  | .str s => numberWord s
  | _ => Option.none

/-- A record integer (cr_integer). -/
def mcInt : J → Int
  | .int i => i
  | .num f => f.toInt64.toInt
  | .bool b => if b then 1 else 0
  | _ => 0

/-- mc_column_matches: a column word against this library's column (#[device, vendor, mode]); none: a word this runner
does not know (the case fails, never skipped silently). -/
def mcColumn (col : Array String) (w : String) : Option Bool :=
  let gpu := col[0]! == "gpu"
  let fast := col[2]! == "fast"
  match w with
  | "any" => some true
  | "cpu" => some (!gpu)
  | "gpu" => some gpu
  | "identical" => some (!fast)
  | "fast" => some fast
  | "gpu_identical" => some (gpu && !fast)
  | "gpu_fast" => some (gpu && fast)
  | "gpu_fast_cuda_hip" => some (gpu && fast && (col[1]! == "cuda" || col[1]! == "hip"))
  | _ => Option.none

/-- mc_case_dir: $MOJOLEARN_CASE_DIR, else build/capi of the repository root (`lake test` runs in lean/). -/
def mcCaseDir : IO String := do
  if let some d := ← IO.getEnv "MOJOLEARN_CASE_DIR" then
    if !d.isEmpty then return d
  if ← (System.FilePath.mk "../src/capi/tests").pathExists then return "../build/capi"
  return "build/capi"

/-- mc_text: `text` with every "{case_dir}" replaced. -/
def mcText (dir text : String) : String := text.replace "{case_dir}" dir

/-- The repository root as `lake test` sees it (it runs in lean/): "../", else "". -/
def mcRoot : IO String := do
  return if ← (System.FilePath.mk "../src/capi/tests").pathExists then "../" else ""

/-- A case VALUE text (a str / texts value or construct value): mc_text, and a repository file ("src/...", which the C
runner opens from the repository root) opened from `root`. Was: opened from lean/, so every case naming a repository
fixture (the BPE tokenizer's ranks.tsv and corpus) failed "does not exist". Expected texts keep mcText. -/
def mcValueText (dir root text : String) : String :=
  let t := mcText dir text
  if t.startsWith "src/" then root ++ t else t

/-- mc_dtype_code: a dtype word (conformance_cases.py DTYPES) as the adapter's DType. -/
def mcDType? : String → Option DType
  | "F32" => some .f32 | "F64" => some .f64 | "I32" => some .i32 | "I64" => some .i64 | "U8" => some .u8
  | "BF16" => some .bf16 | "U32" => some .u32 | "I8" => some .i8 | "C64" => some .c64 | "C128" => some .c128
  | "TEXT" => some .text | "BOOL" => some .bool
  | "DATETIME_NS" => some .datetimeNs  -- (lane arrow-y: resample's datetime array, int64 nanoseconds)
  | "F16" => some .f16  -- (lane w10-glcm: its values, encoded once to IEEE half bits, mcHalfBits; widen_f16's case)
  | _ => Option.none

/-- `v` as `n` little-endian bytes (two's complement). -/
def mcLE (v : Int) (n : Nat) : ByteArray := Id.run do
  let u := (v % ((2 : Int) ^ (8 * n))).toNat
  let mut b := ByteArray.empty
  for k in [0:n] do
    b := b.push ((u >>> (8 * k)) % 256).toUInt8
  return b

/-- The `n` little-endian bytes at `off` as a Nat. -/
def mcReadLE (b : ByteArray) (off n : Nat) : Nat := Id.run do
  let mut v := 0
  for k in [0:n] do
    v := v + ((b.get! (off + k)).toNat <<< (8 * k))
  return v

def mcSigned (v bits : Nat) : Int :=
  if v ≥ 2 ^ (bits - 1) then Int.ofNat v - Int.ofNat (2 ^ bits) else Int.ofNat v

/-- mc_half: an IEEE half's bits as a Float. -/
def mcHalf (h : Nat) : Float :=
  let e := (h >>> 10) % 32
  let m := h % 1024
  let v := if e == 0 then Float.scaleB (Float.ofNat m) (-24)
    else if e == 31 then (if m != 0 then 0.0 / 0.0 else 1.0 / 0.0)
    else Float.scaleB (Float.ofNat (m + 1024)) (Int.ofNat e - 25)
  if (h >>> 15) % 2 == 1 then -v else v

/-- The IEEE half bits of `d`, rounded to nearest even from the Float itself (no Float32 step, so no double rounding);
inf / nan / overflow and subnormals as IEEE says (lane w10-glcm: a F16 case array is given as its values). -/
def mcHalfBits (d : Float) : Nat :=
  let b := d.toBits.toNat
  let sign := (b >>> 48) &&& 0x8000
  let exp := (b >>> 52) &&& 0x7ff
  let man := b &&& 0xfffffffffffff
  let round (m s : Nat) : Nat :=
    let q := m >>> s
    let rem := m % (2 ^ s)
    let half := 2 ^ (s - 1)
    if decide (rem > half) || (rem == half && q % 2 == 1) then q + 1 else q
  if exp == 0x7ff then sign ||| (if man != 0 then 0x7e00 else 0x7c00)
  else
    let e : Int := Int.ofNat exp - 1023 + 15
    if e ≥ 31 then sign ||| 0x7c00
    else if e ≤ 0 then
      -- a subnormal half: the 53-bit significand in units of 2^-24 (a carry to 0x400 is the smallest normal)
      if e < -10 then sign else sign ||| round (man ||| 2 ^ 52) (43 - e).toNat
    else
      -- a normal half: exponent and the top 10 fraction bits (a carry into the exponent is right, up to inf)
      sign ||| round ((e.toNat <<< 52) ||| man) 42

/-- mc_element: element (or complex part) `i` of little-endian bytes stored as `dt`, as a Float. -/
def mcElement (b : ByteArray) (dt : DType) (i : Nat) : Float :=
  match dt with
  | .f32 | .c64 => (Float32.ofBits (mcReadLE b (4 * i) 4).toUInt32).toFloat
  | .f64 | .c128 => Float.ofBits (mcReadLE b (8 * i) 8).toUInt64
  | .i32 => Float.ofInt (mcSigned (mcReadLE b (4 * i) 4) 32)
  | .u32 => Float.ofNat (mcReadLE b (4 * i) 4)
  | .i64 | .datetimeNs | .datetime | .timedelta => Float.ofInt (mcSigned (mcReadLE b (8 * i) 8) 64)
  | .u64 => Float.ofNat (mcReadLE b (8 * i) 8)
  | .u8 | .bool => Float.ofNat (mcReadLE b i 1)
  | .i8 => Float.ofInt (mcSigned (mcReadLE b i 1) 8)
  | .i16 => Float.ofInt (mcSigned (mcReadLE b (2 * i) 2) 16)
  | .u16 => Float.ofNat (mcReadLE b (2 * i) 2)
  | .f16 => mcHalf (mcReadLE b (2 * i) 2)
  | .bf16 => (Float32.ofBits ((mcReadLE b (2 * i) 2) <<< 16).toUInt32).toFloat
  | .text => 0.0 / 0.0

/-- mc_element_bytes for one stored PART: a complex dtype's part (its re or im), any other dtype's element. -/
def mcPartBytes (dt : DType) : Nat :=
  match dt with
  | .c64 => 4
  | .c128 => 8
  | d => d.size

/-- mc_hex_digit -/
def mcHexDigit? (ch : Char) : Option Nat :=
  if ch.isDigit then some (ch.toNat - '0'.toNat)
  else if 'a' ≤ ch && ch ≤ 'f' then some (ch.toNat - 'a'.toNat + 10)
  else if 'A' ≤ ch && ch ≤ 'F' then some (ch.toNat - 'A'.toNat + 10)
  else Option.none

/-- One version-2 `bits` word (mc_bits_bytes): `digits` hexadecimal digits, most significant first, as its value; none
for a word of another length or a character that is no digit. -/
def mcHexWord? (w : String) (digits : Nat) : Option Nat :=
  if w.length != digits || digits == 0 then Option.none
  else w.toList.foldlM (fun acc ch => (mcHexDigit? ch).map fun d => acc * 16 + d) 0

/-- Version 2 `hex` (mc_files): a case file's bytes from its hexadecimal digits, two a byte. -/
def mcHexBytes (s : String) : ByteArray := Id.run do
  let cs := s.toList.toArray
  let mut b := ByteArray.empty
  for k in [0:cs.size / 2] do
    b := b.push (hexVal cs[2 * k]! * 16 + hexVal cs[2 * k + 1]!).toUInt8
  return b

/-- mc_store: one element (a complex dtype's part) of `dt` from `d` (a float dtype) or `w` (an integer dtype; BF16 its
bits), little-endian. -/
def mcStore (dt : DType) (d : Float) (w : Int) : ByteArray :=
  match dt with
  | .f32 | .c64 => mcLE (Int.ofNat d.toFloat32.toBits.toNat) 4
  | .f64 | .c128 => mcLE (Int.ofNat d.toBits.toNat) 8
  | .i32 | .u32 => mcLE w 4
  | .i64 | .datetimeNs | .datetime | .timedelta => mcLE w 8  -- (lane arrow-y: DATETIME_NS, its int64 nanoseconds)
  | .bf16 => mcLE w 2
  | .f16 => mcLE (Int.ofNat (mcHalfBits d)) 2
  | _ => mcLE w 1

/-- Version 2 `bits` (mc_bits_bytes): each word into its part's little-endian bytes (the host order the library reads);
an error naming the array for a word of the wrong length or a character that is no hexadecimal digit. -/
def mcBitsBytes (key : String) (words : Array J) (part : Nat) : Except String ByteArray := do
  let mut b := ByteArray.empty
  for w in words do
    let some u := mcHexWord? w.text (2 * part)
      | throw s!"array {key}: its bits word {w.text} is not {2 * part} hexadecimal digits"
    b := b ++ mcLE (Int.ofNat u) part
  return b

/-- Version 2 `fill` (mc_fill_bytes; docs/plans/CONFORMANCE_MEMBER_CASES.md 8.2): `n` elements of `dt` generated by
the record's rule. Every operation is its own `let` (rounded on its own: no fused multiply-add), so every language
makes the same words. -/
def mcFillBytes (key : String) (fill : J) (dt : DType) (n : Nat) : Except String ByteArray := do
  let rule := (fill.get "rule").text
  let num (k : String) : Float := ((fill.get k).number?).getD 0.0
  let start := num "start"
  let step := num "step"
  let stop := num "stop"
  let lo := num "lo"
  let hi := num "hi"
  let vals := (fill.get "values").items.filterMap J.number?
  let times := (fill.get "times").nat
  let real := dt == .f32 || dt == .f64
  let span0 := stop - start
  let d := if rule == "linspace" && n > 1 then span0 / Float.ofNat (n - 1) else 0.0
  let mut x : Nat := (fill.get "seed").nat
  let mut b := ByteArray.empty
  for i in [0:n] do
    let mut v : Float := 0.0
    let mut w : Int := 0
    let mut exact := false
    if rule == "arange" then
      let p := Float.ofNat i * step
      v := start + p
    else if rule == "linspace" then
      let p := Float.ofNat i * d
      v := if i == n - 1 && n > 1 then stop else start + p
    else if rule == "lcg" then
      x := (48271 * x) % 2147483647
      if real then
        let u := Float.ofNat x / 2147483647.0
        let span := hi - lo
        let p := span * u
        v := lo + p
      else
        let ilo := lo.toInt64.toInt
        let ihi := hi.toInt64.toInt
        w := ilo + Int.ofNat x % (ihi - ilo + 1)
        v := Float.ofInt w
        exact := true
    else if rule == "tile" && vals.size > 0 then
      v := vals[i % vals.size]!
    else if rule == "repeat" && vals.size > 0 && times > 0 then
      v := vals[(i / times) % vals.size]!
    else
      throw s!"array {key}: a fill rule this runner does not know ({rule})"
    unless exact do w := v.toInt64.toInt
    b := b ++ mcStore dt v w
  return b

/-- One output read as data (mc_field): its dtype word ("" a rank-0 number answer: the adapter keeps no stored dtype for
it; "NONE" none), extents, elements as Float (a complex dtype's parts), its texts (a TEXT output), and (version 2) its
stored bytes and the bytes of one stored part (0: not kept, a rank-0 number answer), which `bits` reads. -/
structure MField where
  dtype : String := ""
  shape : Array Nat := #[]
  values : Array Float := #[]
  texts : Option (Array String) := Option.none
  raw : ByteArray := ByteArray.empty
  part : Nat := 0
  deriving Inhabited

/-- mc_result_field / mc_attribute_field / mc_element: an answer Value that is not a container, as an MField. -/
def mcLeaf (v : Value) : Except String MField :=
  match v with
  | .none => .ok { dtype := "NONE" }
  | .int i => .ok { values := #[Float.ofInt i.toInt] }
  | .float f => .ok { values := #[f] }
  | .bool b => .ok { values := #[if b then 1.0 else 0.0] }
  | .text s => .ok { dtype := "TEXT", texts := some #[s] }
  | .texts ts => .ok { dtype := "TEXT", shape := #[ts.size], texts := some ts }
  | .numbers f => .ok { dtype := "F64", shape := #[f.size], values := f.data,
                        raw := f.data.foldl (fun b x => b ++ mcLE (Int.ofNat x.toBits.toNat) 8) ByteArray.empty,
                        part := 8 }
  | .integers xs => .ok { dtype := "I64", shape := #[xs.size], values := xs.map fun x => Float.ofInt x.toInt,
                          raw := xs.foldl (fun b x => b ++ mcLE x.toInt 8) ByteArray.empty, part := 8 }
  | .array a =>
    if a.isSparse then .error "a sparse answer (a member case reads dense outputs)"
    else if a.dtype == DType.text then .ok { dtype := "TEXT", shape := a.shape, texts := a.strings? }
    else
      let b := a.bytes
      let parts := if a.dtype == DType.c64 || a.dtype == DType.c128 then 2 else 1
      .ok { dtype := a.dtype.name, shape := a.shape,
            values := (Array.range (a.size * parts)).map (mcElement b a.dtype), raw := b,
            part := mcPartBytes a.dtype }
  -- (version 2: a state output the adapter adopted, read as its handle, as C reads an ESTIMATOR field's words)
  | .estimator e => .ok { values := #[Float.ofInt (Runtime.stateHandle e).toInt] }
  | other => .error s!"an answer this runner reads no elements of: {other}"

/-- An answer Value as an MField. A tuple or list of leaves (a RESULT field or attribute the core keeps as ONE flat
field, its "@nesting" a TUPLE / LIST, which the adapter presents as Lean's tuple or list) is read as the C runner reads
that field (src/capi/tests/member_cases_run.h mc_result_field / mc_attribute_field): its items' elements in order, shape
[items] then the items' common shape (else the element count), the dtype and stored words only when every item shares
one stored dtype. Was: every tuple / list answer failed "reads no elements of" (fit_loop_, band, estimators' lists). -/
partial def mcField (v : Value) : Except String MField :=
  match v with
  -- (an item that is itself a tuple / list, optimizer_runs_' rows of (iterations, evaluations, stop, lml), is read the
  -- same way, its elements in order, as the C runner's one flat field; was "reads no elements of: (NDArray(I64 ...")
  | .tuple items | .list items => do
    let fs ← items.mapM mcField
    let dt := ((fs[0]?).map (·.dtype)).getD ""
    let oneDtype := fs.all (·.dtype == dt)
    let first := ((fs[0]?).map (·.shape)).getD #[]
    let shape := if fs.all (·.shape == first) then #[fs.size] ++ first
                 else #[fs.foldl (fun n f => n + f.values.size) 0]
    let texts := if !fs.isEmpty && fs.all (·.texts.isSome) then
                   some (fs.foldl (fun a f => a ++ f.texts.getD #[]) #[])
                 else Option.none
    let part := ((fs[0]?).map (·.part)).getD 0
    let words := oneDtype && part != 0 && fs.all (·.part == part)
    return { dtype := if oneDtype then dt else "", shape := shape,
             values := fs.foldl (fun a f => a ++ f.values) #[], texts := texts,
             raw := if words then fs.foldl (fun b f => b ++ f.raw) ByteArray.empty else ByteArray.empty,
             part := if words then part else 0 }
  | .tree x => mcField x
  | other => mcLeaf other

/-- mc_close: NaN matches NaN; tolerance = rtol = 0: the same float64 bits; an infinite want exactly; else
|got - want| <= tolerance + rtol * |want| (abs: both taken sign-free first). -/
def mcClose (got want tol rtol : Float) (absolute : Bool) : Bool :=
  let g := if absolute then got.abs else got
  let w := if absolute then want.abs else want
  if w.isNaN then g.isNaN
  else if tol == 0.0 && rtol == 0.0 then g.toBits == w.toBits
  else if w.isInf then g == w
  else decide ((g - w).abs ≤ tol + rtol * w.abs)

/-- `sub` is in `s` (strstr). -/
def mcHas (s sub : String) : Bool := sub.isEmpty || (s.splitOn sub).length > 1

/-- What a call answered, kept under its `as` (mc_slot): a state; a method's answer (one output itself, several a
Value.fields); the named fields of an attribute / digest / save (a save's model file bytes too). -/
inductive MSlot where
  | state (e : Estimator)
  | answer (v : Value)
  | named (fields : Array (String × Value)) (bytes : ByteArray)

instance : Inhabited MSlot := ⟨.answer .none⟩

/-- A call's outcome: answered (what it keeps), refused in the core's words, or broken (the runner could not make the
call: printed as a failure, never read as a refusal; MC_BROKEN). -/
inductive MOutcome where
  | ok (slot : Option MSlot)
  | refused (text : String)
  | broken

/-- One case being run (mc_case): its named results, the input arrays kept to its end (the header's BORROWED INPUTS
rule: GCNConv's forward reads x until its backward), its failures and skips, and where it is. -/
structure MCase where
  lane : String
  name : String
  column : Array String
  dir : String
  /-- The repository root as `lake test` sees it ("../" in lean/, else ""): a case VALUE naming a repository file
  ("src/...", as the C runner reads it from the root) is opened there (mcValueText). -/
  root : String := ""
  slots : IO.Ref (Array (String × MSlot))
  keep : IO.Ref (Array NDArray)
  fails : IO.Ref (Array String)
  skips : IO.Ref (Array String)
  stop : IO.Ref Bool
  call : IO.Ref Int
  op : IO.Ref String

def mcWhere (c : MCase) : IO String := do
  let k ← c.call.get
  if k < 0 then return s!"member case {c.lane}.{c.name} (the make)"
  return s!"member case {c.lane}.{c.name} call {k} ({← c.op.get})"

/-- mc_fail -/
def mcFail (c : MCase) (msg : String) : IO Unit := do
  let w ← mcWhere c
  c.fails.modify (·.push s!"{w}: {msg}")

/-- A word Lean cannot run: reported SKIPPED with the case's name. -/
def mcSkip (c : MCase) (why : String) : IO Unit := do
  let w ← mcWhere c
  c.skips.modify (·.push s!"{w}: {why}")

def mcOrFail {α : Type} (c : MCase) (x : Except String α) : IO (Option α) := do
  match x with
  | .ok v => return some v
  | .error why =>
    mcFail c why
    return Option.none

/-- mc_slot_named -/
def mcSlot (c : MCase) (name : String) : IO (Option MSlot) := do
  return ((← c.slots.get).find? (·.1 == name)).map (·.2)

def mcPut (c : MCase) (name : String) (s : MSlot) : IO Unit :=
  unless name.isEmpty do c.slots.modify (·.push (name, s))

/-- A sparse (CSR) answer's part "indptr", "indices" or "data" as a dense vector in its own dtype: the RESULT field the
C runner reads under a sparse output's name ("graph.indptr", as the Go, Rust and C++ runners). -/
def mcSparsePart (a : NDArray) (part : String) : Option Value :=
  match a.buffer with
  | .sparse data indices pointers _ _ indexType pointerType =>
    let vec : Buffer → DType → Option Value := fun b dt =>
      match b with
      | .bytes bs => some (.array ⟨.bytes bs, #[bs.size / (mcPartBytes dt).max 1], dt, -1⟩)
      | .floats f => some (.array ⟨.floats f, #[f.size], dt, -1⟩)
      | _ => Option.none
    match part with
    | "indptr" => vec pointers pointerType
    | "indices" => vec indices indexType
    | "data" => data.bind fun d => vec d a.dtype
    | _ => Option.none
  | _ => Option.none

/-- The value at a dotted path of a Value.fields (the adapter nests a RESULT's dotted names). -/
partial def mcLookup (v : Value) (path : String) : Option Value :=
  match v with
  -- a sparse output's part (the C runner's "<output>.indptr" field; was "no output distances.indptr")
  | .array a => if a.isSparse then mcSparsePart a path else Option.none
  | .fields fs =>
    match fs.find? (·.1 == path) with
    | some (_, x) => some x
    | Option.none =>
      match path.splitOn "." with
      | head :: rest@(_ :: _) => (fs.find? (·.1 == head)).bind fun (_, x) => mcLookup x (".".intercalate rest)
      | _ => Option.none
  -- a result object (Value.record: Python's dataclass of named fields, npde's npde_tests) and a text-keyed map are
  -- walked by their field names as Value.fields is (was: "no output npde_tests.n", the RESULT field the C runner reads)
  | .record _ fs => mcLookup (.fields fs) path
  -- a nested value the reader keeps whole (Value.tree) is walked as its content
  | .tree x => mcLookup x path
  | .map kvs =>
    mcLookup (.fields (kvs.filterMap fun (k, x) => match k with
      | .text s => some (s, x)
      | _ => Option.none)) path
  -- a list's / tuple's item by its 0-based number (CONFORMANCE_MEMBER_CASES.md section 5, "Names of nested outputs":
  -- a method's list output "<output>.<j>", a RESULT read of a list "<j>")
  | .list items | .tuple items =>
    match path.splitOn "." with
    | head :: rest =>
      match head.toNat? with
      | some j =>
        match items[j]? with
        | some x => if rest.isEmpty then some x else mcLookup x (".".intercalate rest)
        | Option.none => Option.none
      | Option.none => Option.none
    | [] => Option.none
  | _ => Option.none

/-- mc_read: output `of` of a slot ("" its one output). A method's answer of one output answers itself whatever its
name (the adapter answers one output as itself; "value" too: the call's number); several, a Value.fields read by name. -/
def mcRead (s : MSlot) (outName : String) : Except String Value :=
  match s with
  | .state _ => .error "a state holds no output (read it with an attribute or a method call)"
  | .answer v =>
    match v with
    | .fields fs =>
      if outName.isEmpty then
        (if fs.size == 1 then .ok fs[0]!.2
         else .error s!"the call answers {fs.size} outputs: the expectation names one (of)")
      else
        (match mcLookup v outName with
         | some x => .ok x
         | Option.none => .error s!"no output {outName} (the call answers {fs.map (·.1)})")
    | other =>
      -- one output answered as itself: "<output>.<j>" walks its items, "<j>..." (a RESULT read of a list) its root
      let parts := outName.splitOn "."
      let rest := match parts with
        | head :: tl => if head.toNat?.isSome then parts else tl
        | [] => []
      if rest.isEmpty then .ok other
      else
        match mcLookup other (".".intercalate rest) with
        | some x => .ok x
        | Option.none => .ok other
  | .named fs _ =>
    if outName.isEmpty then
      (match fs[0]? with
       | some (_, x) => .ok x
       | Option.none => .error "no output")
    else
      (match fs.find? (·.1 == outName) with
       | some (_, x) => .ok x
       | Option.none => .error s!"holds no output {outName}")

/-- mc_read_ref: "$k" or "$k.field" of an earlier call. -/
def mcReadRef (c : MCase) (ref : String) : IO (Except String Value) := do
  let parts := ref.splitOn "."
  let head := parts.headD ""
  let field := ".".intercalate parts.tail
  match ← mcSlot c head with
  | Option.none => return .error s!"{ref}: no earlier result {head} (refused, or never made)"
  | some s => return (mcRead s field).mapError fun why => s!"{ref}: {why}"

/-- The state named `name` (a `$k` the case made), none when it names no state. -/
def mcState (c : MCase) (name : String) : IO (Option Estimator) := do
  match ← mcSlot c name with
  | some (.state e) => return some e
  | _ => return Option.none

/-- mc_word: an answer's elements as exact int64 words (a handle, a family, a tensor id: never through a float when the
answer holds integers). -/
def mcWords (v : Value) : Array Int64 :=
  match v with
  | .int i => #[i]
  | .float f => #[f.toInt64]
  | .bool b => #[if b then 1 else 0]
  | .integers xs => xs
  | .numbers f => f.data.map Float.toInt64
  | .array a =>
    if a.dtype == DType.f32 || a.dtype == DType.f64 then (Array.range a.size).map fun i => (a.getFloat i.toUSize).toInt64
    else (Array.range a.size).map fun i => a.getInt i.toUSize
  | .estimator e => #[Runtime.stateHandle e]
  | _ => #[]

/-- Version 2 `refs` (mc_ref_handles, mc_joined): an estimator list's members ("drop" / "passthrough": scikit-learn's
words, the adapter's `Nested.drop` / `.passthrough`, MOJOLEARN_HANDLE_DROP / _PASSTHROUGH) and its names ([]: a plain
list), as the adapter's one estimator-list value. -/
def mcRefs (c : MCase) (what : String) (refs names : J) : IO (Except String Value) := do
  let mut items : Array Nested := #[]
  for r in refs.items do
    match r.text with
    | "drop" => items := items.push .drop
    | "passthrough" => items := items.push .passthrough
    | ref =>
      match ← mcState c ref with
      | some e => items := items.push (.model e)
      | Option.none => return .error s!"{what}: refs: {ref} is no state of this case"
  return .ok (.estimators (names.items.map J.text) items)

/-- Version 2 `dict` (mc_value_dict): a dict value as the adapter's map (the C file sends it as ONE TREE, a DICT node of
its (key, value) pairs; the core decodes it, lane del2 after core-audit3 C3). A dict_texts item that is not empty is a
text value, every other value its number. -/
def mcDict (v : J) : Value :=
  let keys := (v.get "dict_keys").items.map J.text
  let nums := (v.get "dict_numbers").items.map fun j => (j.number?).getD (0.0 / 0.0)
  let texts := (v.get "dict_texts").items.map J.text
  let numeric := (v.get "numeric_keys").isTrue
  .map ((Array.range keys.size).map fun i =>
    let k : Value := if numeric then .float ((numberWord keys[i]!).getD 0.0) else .text keys[i]!
    let t := texts[i]?.getD ""
    let x : Value := if t.isEmpty then .float (nums[i]?.getD (0.0 / 0.0)) else .text t
    (k, x))

/-- mc_values (mc_values_h): a call's values (normalized: key, kind, number, integer, text, tuple, texts, integers, ref)
as keywords; a ref is the state made earlier. Version 2: kind "estimators" (refs), "dict", "array" (array_value:
MOJOLEARN_VALUE_ARRAY, `cols` 0 a vector), and `from` (an earlier output read as a value: int / float its first
element, integers its elements as exact int64, tensors the ids; the adapter sends a tensor list as the core's INTEGERS
form, which the core decodes as it decodes TENSORS: mojo_api/member.mojo `named_tensors`). -/
def mcValues (c : MCase) (list : J) : IO (Except String Kwargs) := do
  let mut out : Kwargs := #[]
  for v in list.items do
    let key := (v.get "key").text
    let kind := (v.get "kind").text
    let num := ((v.get "number").number?).getD 0.0
    let int := mcInt (v.get "integer")
    let ref := (v.get "ref").text
    if let .str src := v.get "from" then
      match ← mcReadRef c src with
      | .error why => return .error s!"value {key}: {why}"
      | .ok got =>
        let words := mcWords got
        let firsts := match mcField got with
          | .ok f => f.values
          | .error _ => #[]
        match kind with
        | "int" =>
          let some w := words[0]? | return .error s!"value {key}: {src} holds no element"
          out := out.push (key, .int w)
        | "float" =>
          let some f := firsts[0]? | return .error s!"value {key}: {src} holds no element"
          out := out.push (key, .float f)
        | "integers" | "tensors" => out := out.push (key, .integers words)
        | k => return .error s!"value {key}: a from value of kind {k} this runner does not know"
      continue
    if kind == "estimators" then
      match ← mcRefs c s!"value {key}" (v.get "refs") (v.get "names") with
      | .ok x => out := out.push (key, x)
      | .error why => return .error why
      continue
    let slot ← if kind == "estimator" then mcSlot c ref else pure Option.none
    let val : Except String Value := match kind, slot with
      | "int", _ => .ok (.int (Int64.ofInt int))
      | "float", _ => .ok (.float num)
      | "bool", _ => .ok (.bool (int != 0 || num != 0.0))
      | "str", _ => .ok (.text (mcValueText c.dir c.root (v.get "text").text))
      | "None", _ => .ok .none
      | "numbers", _ => .ok (.numbers ⟨(v.get "tuple").items.filterMap J.number?⟩)
      | "integers", _ => .ok (.integers ((v.get "integers").items.map fun x => Int64.ofInt (mcInt x)))
      | "texts", _ => .ok (.texts ((v.get "texts").items.map fun x => mcValueText c.dir c.root x.text))
      | "estimator", some (.state e) => .ok (.estimator e)
      | "estimator", _ => .error s!"value {key}: {ref} is no state of this case"
      | "dict", _ => .ok (mcDict v)
      | "array", _ =>
        let xs := (v.get "tuple").items.filterMap J.number?
        let cols := (v.get "cols").nat
        if cols == 0 then .ok (.array (NDArray.vector xs))
        else .ok (.array (NDArray.ofFloatArray ⟨xs⟩ #[xs.size / cols, cols]))
      | k, _ => .error s!"a value of kind {k} this runner does not know"
    match val with
    | .ok x => out := out.push (key, x)
    | .error why => return .error why
  return .ok out

/-- cr_construct_values (mc_construct): construct values in the E records' form ({param, kind, value, cols}). Version 2:
kind "estimator" (ref: the state's own object, the C make's new_with_handles), "estimators" (refs, names), "dict",
"integers" / "texts" (construct_lists) and a 1-D "array" (vector: cols 0, `value` the flat list). -/
def mcConstruct (c : MCase) (list : J) : IO (Except String Kwargs) := do
  let mut out : Kwargs := #[]
  for e in list.items do
    let param := (e.get "param").text
    let v := e.get "value"
    let x : Value ← match (e.get "kind").text with
      | "int" => pure (.int (Int64.ofInt (mcInt v)))
      | "float" =>
        match v.number? with
        | some f => pure (.float f)
        | Option.none => return .error s!"construct value {param} is no number"
      | "bool" => pure (.bool v.isTrue)
      | "str" => pure (.text (mcValueText c.dir c.root v.text))
      | "None" => pure .none
      | "numbers" => pure (.numbers ⟨v.items.filterMap J.number?⟩)
      | "array" =>
        let cols := (e.get "cols").nat
        if cols == 0 then
          pure (.array (NDArray.vector (v.items.filterMap J.number?)))
        else
          let rows := v.items
          let flat := rows.foldl (fun a r => a ++ r.items.filterMap J.number?) #[]
          pure (.array (NDArray.ofFloatArray ⟨flat⟩ #[rows.size, cols]))
      | "dict" => pure (mcDict e)
      | "integers" => pure (.integers (v.items.map fun i => Int64.ofInt (mcInt i)))
      | "texts" => pure (.texts (v.items.map fun t => mcValueText c.dir c.root t.text))
      | "estimator" =>
        let ref := (e.get "ref").text
        match ← mcState c ref with
        | some m => pure (.estimator m)
        | Option.none => return .error s!"construct {param}: {ref} is no state of this case"
      | "estimators" =>
        match ← mcRefs c s!"construct {param}" (e.get "refs") (e.get "names") with
        | .ok x => pure x
        | .error why => return .error why
      | k => return .error s!"a construct value of kind {k} this runner does not know"
    out := out.push (param, x)
  return .ok out

/-- mc_arrays: one literal input array (normalized: key, dtype, shape, data) in its dtype (BF16 data are bits; C64 /
C128 data are (re, im) parts; TEXT the texts). -/
def mcArray (a : J) : Except String NDArray := do
  let word := (a.get "dtype").text
  let shape := (a.get "shape").items.map J.nat
  let data := (a.get "data").items
  let some dt := mcDType? word | throw s!"array {(a.get "key").text}: a dtype this runner does not know ({word})"
  let nums := data.filterMap J.number?
  let ints := data.map mcInt
  let intBytes (n : Nat) : ByteArray := ints.foldl (fun b i => b ++ mcLE i n) ByteArray.empty
  match dt with
  | .text => NDArray.ofStrings (data.map J.text)
  | .f64 => return NDArray.ofFloatArray ⟨nums⟩ shape
  | .c128 => return NDArray.ofBytes (nums.foldl (fun b f => b ++ mcLE (Int.ofNat f.toBits.toNat) 8) ByteArray.empty) dt shape
  | .f32 | .c64 =>
    return NDArray.ofBytes (nums.foldl (fun b f => b ++ mcLE (Int.ofNat f.toFloat32.toBits.toNat) 4) ByteArray.empty)
      dt shape
  | .i32 | .u32 => return NDArray.ofBytes (intBytes 4) dt shape
  | .i64 => return NDArray.ofBytes (intBytes 8) dt shape
  | .bf16 => return NDArray.ofBytes (intBytes 2) dt shape
  | .f16 => return NDArray.ofBytes (nums.foldl (fun b f => b ++ mcLE (Int.ofNat (mcHalfBits f)) 2) ByteArray.empty) dt shape
  | _ => return NDArray.ofBytes (intBytes 1) dt shape

/-- A refusal of the call: the adapter's own refusal (its words start "mojolearn (Lean adapter): ") is the runner's
problem (broken, printed), never read as the core's refusal. -/
def mcError (c : MCase) (text : String) : IO MOutcome := do
  if text.startsWith "mojolearn (Lean adapter): " then
    mcFail c s!"the adapter could not make the call (not the core's refusal): {text}"
    return .broken
  return .refused text

def mcTry (c : MCase) (act : IO (Option MSlot)) : IO MOutcome := do
  match ← act.toBaseIO with
  | .ok s => return .ok s
  | .error e => mcError c (toString e)

/-- mc_arrays: one input array of a call. A literal one (`mcArray`); version 2 `bits` (mc_bits_bytes: its parts' words)
and `fill` (mc_fill_bytes) in its dtype and shape; a ref "$k.field" is that output in its own dtype and shape, and with
a `shape` (version 2 `reshape`) the same elements under that shape. -/
def mcArrayOf (c : MCase) (a : J) : IO (Except String NDArray) := do
  let key := (a.get "key").text
  let ref := (a.get "ref").text
  let shape := (a.get "shape").items.map J.nat
  if !ref.isEmpty then
    let refRead ← mcReadRef c ref
    let got : Except String NDArray := match refRead with
      | .ok (.array nd) => .ok nd
      | .ok (.numbers f) => .ok (NDArray.ofFloatArray f)
      | .ok (.integers xs) => .ok (NDArray.ofBytes (xs.foldl (fun b i => b ++ mcLE i.toInt 8) ByteArray.empty) .i64
                                    #[xs.size])
      | .ok (.texts ts) => NDArray.ofStrings ts
      | .ok (.float f) => .ok (NDArray.ofFloatArray ⟨#[f]⟩ #[])
      | .ok (.int i) => .ok (NDArray.ofBytes (mcLE i.toInt 8) .i64 #[])
      | .ok other => .error s!"array {key}: {ref} is no array ({other})"
      | .error why => .error why
    match got with
    | .error why => return .error why
    | .ok nd =>
      if shape.isEmpty then return .ok nd
      let count := shape.foldl (· * ·) 1
      if count != nd.size then
        return .error s!"array {key}: {ref} holds {nd.size} elements, the reshape asks {count}"
      return .ok { nd with shape := shape }
  let bits := a.get "bits"
  let fill := a.get "fill"
  if bits.isNull && fill.isNull then return mcArray a
  let word := (a.get "dtype").text
  let some dt := mcDType? word | return .error s!"array {key}: a dtype this runner does not know ({word})"
  let parts := if dt == DType.c64 || dt == DType.c128 then 2 else 1
  let n := shape.foldl (· * ·) 1 * parts
  let bytes := if bits.isNull then mcFillBytes key fill dt n else mcBitsBytes key bits.items (mcPartBytes dt)
  return bytes.map fun b => NDArray.ofBytes b dt shape

/-- mc_method: X / y / sample_weight to the call's descriptors, the method's declared arrays to its block (every input
array kept to the case's end); a call with block arrays answers every output (`Estimator.callArrays`), any other is
`Estimator.call` with the record's `classes` word (lane mrun2-g3, thin8-g3's `classes` argument: a positive word is
the C form's count of class codes; 0 and the default CLASSES_LABELS -1 mean `y` as given, the core encodes it). -/
def mcMethod (c : MCase) (e : Estimator) (name : String) (call : J) : IO MOutcome := do
  let some kw ← mcOrFail c (← mcValues c (call.get "values")) | return .broken
  let classes := mcInt (call.get "classes")
  let mut x : Option NDArray := Option.none
  let mut y : Option NDArray := Option.none
  let mut w : Option NDArray := Option.none
  let mut block : Array (String × NDArray) := #[]
  for a in (call.get "arrays").items do
    let key := (a.get "key").text
    let some nd ← mcOrFail c (← mcArrayOf c a) | return .broken
    c.keep.modify (·.push nd)
    match (a.get "to").text with
    | "x" => x := some nd
    | "y" => y := some nd
    | "weights" => w := some nd
    | _ => block := block.push (key, nd)
  -- (lane del-g3, core12: a call with block arrays passes the `classes` word too, as "__classes__"; it was dropped)
  let ncls := if classes > 0 then classes.toNat else 0
  let act : IO Value := if block.isEmpty then e.call name x y w kw (classes := ncls)
    else e.callArrays name x y w kw block (classes := ncls)
  mcTry c (do return some (.answer (← act)))

/-- Version 2 `function` (mc_function): a public function by its path, every array to the call's block (ranked as
given, each kept to the case's end), its values; `Runtime.function` answers its visible outputs (one output itself,
several a `Value.fields`; an output absent for these values is `Value.none`). An unknown function is the core's
refusal. -/
def mcFunction (c : MCase) (path : String) (call : J) : IO MOutcome := do
  let some kw ← mcOrFail c (← mcValues c (call.get "values")) | return .broken
  let mut arrays : Array (String × Option NDArray) := #[]
  for a in (call.get "arrays").items do
    let some nd ← mcOrFail c (← mcArrayOf c a) | return .broken
    c.keep.modify (·.push nd)
    arrays := arrays.push ((a.get "key").text, some nd)
  mcTry c (do return some (.answer (← Runtime.function Runtime.noSlot path arrays kw)))

/-- Version 2 `get_param` (the C get_param's five fields): get_params()[key] as the adapter answers it, read back into
the C entry's words: kind (MOJOLEARN_VALUE_*), number, integer, handle and text. -/
def mcParamWords (v : Value) : Nat × Float × Int × Int × String :=
  match v with
    | .none => (4, 0.0, 0, 0, "")
    | .int i => (0, Float.ofInt i.toInt, i.toInt, 0, "")
    | .float f => (1, f, 0, 0, "")
    | .bool b => (2, if b then 1.0 else 0.0, if b then 1 else 0, 0, "")
    | .text s => (3, 0.0, 0, 0, s)
    | .texts ts => (12, 0.0, ts.size, 0, "\x1f".intercalate ts.toList)
    | .numbers f => (5, 0.0, f.size, 0, "")
    | .integers xs => (11, 0.0, xs.size, 0, "")
    | .array a => (6, (if a.shape.size == 2 then Float.ofNat a.shape[1]! else 0.0), a.size, 0, "")
    | .map kv => (7, 0.0, kv.size, 0, "")
    | .estimator e => (8, 0.0, (Runtime.stateHandle e).toInt, (Runtime.stateHandle e).toInt, "")
    | .estimators names items => (9, 0.0, items.size, 0, "\x1f".intercalate names.toList)
    | .tree _ => (16, 0.0, 0, 0, "")
    | .bytes xs => (15, 0.0, xs.size, 0, "")
    | _ => (4, 0.0, 0, 0, "")

def mcParamFields (v : Value) : Array (String × Value) :=
  let (kind, number, integer, handle, text) := mcParamWords v
  #[("kind", .float (Float.ofNat kind)), ("number", .float number), ("integer", .float (Float.ofInt integer)),
    ("handle", .float (Float.ofInt handle)), ("text", .text text)]

/-- mc_call's forms: method, attribute, digest, save, load, make, clone, set_params; version 2: function, result,
training_digest, get_param, a framework make (`Estimator.makeFramework`) and a named constructor's make (ctor: the class
is the core's answer, which `Estimator.make` keeps). -/
def mcOp (c : MCase) (op name : String) (call : J) (onState : Option Estimator) (onSlot : Option MSlot) :
    IO MOutcome := do
  match op, onState with
  | "method", some e => mcMethod c e name call
  | "function", _ => mcFunction c name call
  -- (lane adopt-jl-lean, core-forms B1: `attr` is mojolearn_estimator_present, which answers a handle-valued attribute
  -- as mojolearn_estimator_result does; the RESULT flag is gone)
  | "result", some e => mcTry c (do return some (.answer (← e.attr name)))
  | "training_digest", some e =>
    mcTry c (do return some (.named #[("digest", .text (← e.trainingDigest))] ByteArray.empty))
  | "get_param", some e => mcTry c (do return some (.named (mcParamFields (← e.getParam name)) ByteArray.empty))
  | "attribute", some e => mcTry c (do return some (.named #[(name, ← e.attr name)] ByteArray.empty))
  | "digest", some e => mcTry c (do return some (.named #[("digest", .text (← e.digest))] ByteArray.empty))
  | "save", some e =>
    mcTry c (do
      let bytes ← e.saveModel
      let fmt ← Estimator.modelFormat bytes
      return some (.named #[("format", .text fmt), ("length", .float (Float.ofNat bytes.size))] bytes))
  | "load", _ =>
    match onSlot with
    | some (.named _ bytes) =>
      if bytes.size == 0 then
        mcFail c "load: no saved bytes (the save refused, or never made)"
        return .broken
      mcTry c (do return some (.state (← Estimator.loadModel bytes)))
    | _ =>
      mcFail c "load: no saved bytes (the save refused, or never made)"
      return .broken
  | "make", _ =>
    match ← mcConstruct c (call.get "construct") with
    | .error why =>
      mcFail c why
      return .broken
    | .ok kw =>
      let fw := call.get "framework"
      if !fw.isNull then
        -- version 2 `framework` (mc_make: mojolearn_estimator_new_framework; lane thin9-g3: Estimator.makeFramework,
        -- the skip deleted): the framework's model description with the construct values, the class the core's
        mcTry c (do return some (.state (← Estimator.makeFramework (fw.get "framework").text (fw.get "model").text
          (fw.get "mode").text kw)))
      else
        mcTry c (do return some (.state (← Estimator.make name kw)))
  | "clone", some e => mcTry c (do return some (.state (← e.clone)))
  -- lane adopt-jl-lean (core-forms-ADOPT.md RUNNERS): the words of src/capi/tests/member_cases_core_forms.json, each
  -- through the package's adopted path. present / attribute_cm: `attr` (mojolearn_estimator_present; a composed answer's
  -- fields by name, any other value as the field `name`; Lean's read is the core's row-major copy, compared element by
  -- element with the case's row-major read)
  | "present", some e =>
    mcTry c (do
      let v ← e.attr name
      return some (match v with
        | .fields _ => .answer v
        | _ => .named #[(name, v)] ByteArray.empty))
  | "attribute_cm", some e => mcTry c (do return some (.named #[(name, ← e.attr name)] ByteArray.empty))
  -- get_params: get_params(deep) whole, one mojolearn_estimator_get_params call (B4)
  | "get_params", some e => mcTry c (do return some (.named (← e.getParams (name == "deep")) ByteArray.empty))
  -- closed: the closed words of the state's class as the core parses them (B8b)
  | "closed", some e => mcTry c (do return some (.answer (← Runtime.closedWords (← e.className))))
  -- items_refuse: the items entry asked to refuse an attribute that is no list (R13)
  | "items_refuse", some e =>
    mcTry c (do return some (.named #[("items", ← Runtime.attributeItems e name 1)] ByteArray.empty))
  -- state_save / state_load: the state's bytes and the class they hold (R15), then a model from them, no class asked
  | "state_save", some e =>
    mcTry c (do
      let bytes ← e.saveState
      return some (.named #[("class", .text (← Estimator.stateClass bytes)),
                            ("length", .float (Float.ofNat bytes.size))] bytes))
  | "state_load", _ =>
    match onSlot with
    | some (.named _ bytes) =>
      if bytes.size == 0 then
        mcFail c "state_load: no state bytes (the state_save refused, or never made)"
        return .broken
      mcTry c (do return some (.state (← Estimator.loadState bytes)))
    | _ =>
      mcFail c "state_load: no state bytes (the state_save refused, or never made)"
      return .broken
  | "set_params", some e =>
    let some kw ← mcOrFail c (← mcValues c (call.get "values")) | return .broken
    mcTry c (do
      e.setParams kw
      return Option.none)
  | _, _ =>
    mcFail c s!"an op this runner does not know: {op}"
    return .broken

def mcColumnHere (c : MCase) (w : String) : IO Bool := do
  match mcColumn c.column w with
  | some b => return b
  | Option.none =>
    mcFail c s!"a column word this runner does not know: {w}"
    return false

/-- mc_refusal_here: the first refusal whose column matches this library's. -/
def mcRefusalHere (c : MCase) (list : J) : IO (Option J) := do
  for r in list.items do
    if (← mcColumnHere c (r.get "column").text) then return some r
  return Option.none

/-- mc_check_refusal: refused, and the core's words match (text exact / prefix / contains / not_contains / any). -/
def mcCheckRefusal (c : MCase) (o : MOutcome) (r : J) : IO Unit := do
  let m := (r.get "match").text
  let want := (r.get "text").text
  match o with
  | .refused got =>
    let good := match m with
      | "text" => got == want
      | "prefix" => got.startsWith want
      | "contains" => mcHas got want
      | "not_contains" => !got.isEmpty && !(mcHas got want)
      | "any" => !got.isEmpty
      | _ => false
    -- version 2 `contains_all`: the list's other phrases ("also") are in the words too
    let good := good && (r.get "also").items.all fun p => mcHas got p.text
    unless good do mcFail c s!"refused with\n  got:  {got}\n  want ({m}): {want}"
  | _ => mcFail c s!"was not refused (expected {m} \"{want}\")"

/-- Version 2 `or_served` (mc_or_served): the refusal that applies, unless it lets the call be served and the call was
served (then its expectations are checked and its states taken). -/
def mcRefusalAfter (o : MOutcome) (r : Option J) : Option J :=
  match o, r with
  | .ok _, some x => if (x.get "or_served").isTrue then Option.none else some x
  | _, _ => r

/-- Version 2: one side of an expectation as a view (mc_view): the selected elements, each one's flat index in the stored
output (`bits` reads its stored words), and its rows x cols. -/
structure MView where
  v : Array Float := #[]
  idx : Array Nat := #[]
  rows : Nat := 0
  cols : Nat := 1
  deriving Inhabited

/-- Version 2 `apply` (mc_view_of's transformations, docs/plans/CONFORMANCE_MEMBER_CASES.md 8.4): exp log sqrt neg abs
(each element), sort_rows (each row ascending), transpose, and the reductions sum mean count count_nonzero (one
element) and sum_rows argmax_rows (one a row; argmax the first maximum). "" leaves the view as it is. -/
def mcApply (w : MView) (apply : String) : MView := Id.run do
  if apply.isEmpty then return w
  if apply == "exp" then return { w with v := w.v.map Float.exp }
  if apply == "log" then return { w with v := w.v.map Float.log }
  if apply == "sqrt" then return { w with v := w.v.map Float.sqrt }
  if apply == "neg" then return { w with v := w.v.map fun a => -a }
  if apply == "abs" then return { w with v := w.v.map Float.abs }
  if apply == "sort_rows" then
    let mut out : Array Float := #[]
    for i in [0:w.rows] do
      out := out ++ (w.v.extract (i * w.cols) ((i + 1) * w.cols)).qsort (fun a b => decide (a < b))
    return { w with v := out }
  if apply == "transpose" then
    let mut out : Array Float := Array.replicate w.v.size 0.0
    for i in [0:w.rows] do
      for j in [0:w.cols] do
        out := out.set! (j * w.rows + i) w.v[i * w.cols + j]!
    return { w with v := out, rows := w.cols, cols := w.rows }
  let perRow := apply == "sum_rows" || apply == "argmax_rows"
  let m := if perRow then w.rows else 1
  let span := if perRow then w.cols else w.v.size
  let mut out : Array Float := #[]
  for i in [0:m] do
    let mut acc := 0.0
    let mut best := 0
    for j in [0:span] do
      let p := w.v[i * span + j]!
      if apply == "argmax_rows" then
        best := if p > w.v[i * span + best]! then j else best
      else if apply == "count_nonzero" then
        acc := acc + (if p != 0.0 then 1.0 else 0.0)
      else
        acc := acc + p
    let one : Float := if apply == "argmax_rows" then Float.ofNat best
      else if apply == "count" then Float.ofNat span
      else if apply == "mean" then (if span > 0 then acc / Float.ofNat span else 0.0 / 0.0)
      else acc
    out := out.push one
  return { w with v := out, rows := m, cols := 1 }

/-- Version 2 `at` / `row` / `col` then `apply` of one side (mc_view_of; `pre` "" the expectation's own output, "ref_"
the other side of a relation): rows x cols are a rank-2 output's extents, else the first axis and the rest (rank 0 /
1: cols 1); `at` flat indices (negative from the end), `row` the r-th slab, `col` element c of every row, both one
element. An index outside the output is an error naming it. -/
def mcViewOf (f : MField) (x : J) (pre what : String) : Except String MView := do
  let n := f.values.size
  let rows0 := if decide (f.shape.size ≥ 1) && decide (f.shape[0]! > 0) then f.shape[0]! else n
  let cols0 := max 1 (if rows0 > 0 then n / rows0 else 1)
  let mut w : MView := { v := f.values, idx := Array.range n, rows := rows0, cols := cols0 }
  -- (`atJ`, not `at`: a Lean keyword token)
  let atJ := x.get (pre ++ "at")
  let row := x.get (pre ++ "row")
  let col := x.get (pre ++ "col")
  if !atJ.isNull || !row.isNull || !col.isNull then
    let rows : Int := Int.ofNat w.rows
    let cols : Int := Int.ofNat w.cols
    let r0 := mcInt row
    let c0 := mcInt col
    let rr : Int := if r0 < 0 then r0 + rows else r0
    let cc : Int := if c0 < 0 then c0 + cols else c0
    if (!row.isNull && (decide (rr < 0) || decide (rr ≥ rows))) || (!col.isNull && (decide (cc < 0) || decide (cc ≥ cols))) then
      throw s!"{what}: {pre}row / {pre}col outside its {w.rows} x {w.cols}"
    let m : Nat := if !atJ.isNull then atJ.items.size else if !row.isNull && !col.isNull then 1
      else if !row.isNull then w.cols else w.rows
    let mut v : Array Float := #[]
    let mut idx : Array Nat := #[]
    for i in [0:m] do
      let a := mcInt (atJ.items[i]?.getD .null)
      let flat : Int :=
        if !atJ.isNull then (if a < 0 then a + Int.ofNat n else a)
        else if !row.isNull && !col.isNull then rr * cols + cc
        else if !row.isNull then rr * cols + Int.ofNat i
        else Int.ofNat i * cols + cc
      if decide (flat < 0) || decide (flat ≥ Int.ofNat n) then
        throw s!"{what}: element {flat} is outside its {n}"
      v := v.push w.v[flat.toNat]!
      idx := idx.push flat.toNat
    w := { v := v, idx := idx, rows := m, cols := 1 }
  return mcApply w (x.get (pre ++ "apply")).text

/-- Version 2 (mc_other_side): the other side of a relation: the output `ref` names, its `ref_*` view, then `ref_scale`
a and `ref_shift` b (each element a * g + b, two rounded operations), then `ref_plus` / `ref_minus` another output
element by element (one element broadcast). -/
def mcOtherSide (c : MCase) (x : J) (ref what : String) : IO (Except String MView) := do
  let got ← mcReadRef c ref
  let side : Except String MView := got >>= fun gv => mcField gv >>= fun g => mcViewOf g x "ref_" what
  -- (do-level matches, each arm its own block: a `let mut w ← match ... | .error why => return ...` left `w` unbound
  -- for the statements after it, "Unknown identifier `w`"; the scale and the shift are bound first, the view built
  -- once, each only when stated: a shift of 0.0 would turn -0.0 into 0.0)
  match side with
  | .error why => return .error why
  | .ok w0 =>
    let scaled : Array Float := match (x.get "ref_scale").number? with
      | some a => w0.v.map fun g => a * g
      | none => w0.v
    let shifted : Array Float := match (x.get "ref_shift").number? with
      | some b => scaled.map fun g => g + b
      | none => scaled
    let mut w : MView := { w0 with v := shifted }
    for minus in [false, true] do
      let .str other := x.get (if minus then "ref_minus" else "ref_plus") | continue
      let hv ← mcReadRef c other
      match hv >>= mcField with
      | .error why => return .error s!"{other}: {why}"
      | .ok h =>
        if h.values.size != w.v.size && h.values.size != 1 then
          return .error s!"{what}: {other} holds {h.values.size} elements, the other side {w.v.size}"
        let cur := w.v
        w := { w with v := (Array.range cur.size).map fun i =>
          let d := h.values[if h.values.size == 1 then 0 else i]!
          if minus then cur[i]! - d else cur[i]! + d }
    return .ok w

/-- mc_expect: one expectation of a call's answer. Version 2: `absent` first (the call answers no such output: Lean
answers an absent output as none), then the checks of the output as stored (dtype, shape with -1 any extent, text and
contains with {case_dir} replaced), then every other check on the expectation's view (selection, apply). -/
def mcExpect (c : MCase) (s : MSlot) (x : J) : IO Unit := do
  unless (← mcColumnHere c (x.get "column").text) do return
  let outName := (x.get "of").text
  let what := if outName.isEmpty then "its output" else outName
  let tol := ((x.get "tolerance").number?).getD 0.0
  let rtol := ((x.get "rtol").number?).getD 0.0
  let absolute := (x.get "abs").isTrue
  if (x.get "absent").isTrue then
    match mcRead s outName with
    | .ok .none => pure ()
    | .ok _ => mcFail c s!"{what}: answered, expected absent"
    | .error _ => pure ()
    return
  let some v ← mcOrFail c (mcRead s outName) | return
  let some f ← mcOrFail c ((mcField v).mapError fun why => s!"{what}: {why}") | return
  if let .str want := x.get "dtype" then
    -- (lane thin9-g3: a rank-0 answer comes as a rank-0 NDArray of its stored dtype, Runtime.answerRankZero; a bare
    -- number here is the call's own number, which has no stored dtype: a failure, never a skip)
    if f.dtype != want then mcFail c s!"{what}: dtype {if f.dtype.isEmpty then "(a number with no stored dtype)" else f.dtype}, expected {want}"
  if let .arr ws := x.get "shape" then
    -- (version 2 `shape_any`: an expected extent -1 matches any extent)
    let same := f.shape.size == ws.size && (Array.range ws.size).all fun k =>
      let want := mcInt ws[k]!
      decide (want < 0) || Int.ofNat f.shape[k]! == want
    unless same do
      mcFail c s!"{what}: shape {f.shape} differs from the expected shape {ws.map mcInt}"
  if let some ts := f.texts then
    if !(x.get "at").isNull || !(x.get "count").isNull then
      -- lane fix-convc-audit (the C runner's TEXT rules, src/capi/tests/member_cases_run.h): a TEXT output's values
      -- are its texts, never a numeric view, which a TEXT field does not have: `count` counts them, `at` selects them
      -- for `text` (WaveletPacket.get_level's paths, woe_binning's dtype)
      if !(x.get "count").isNull then
        let want := mcInt (x.get "count")
        if Int.ofNat ts.size != want then mcFail c s!"{what}: {ts.size} elements, expected {want}"
      if !(x.get "at").isNull then
        for p in (x.get "at").items do
          let k := mcInt p
          if k < 0 || k >= Int.ofNat ts.size then
            mcFail c s!"{what}: value {k} is outside its text"
          else if let .str w0 := x.get "text" then
            let want := mcText c.dir w0
            let got := ts[k.toNat]!
            if got != want then mcFail c s!"{what}[{k}]: text\n  got:  {got}\n  want: {want}"
        return
  if let .str want0 := x.get "text" then
    let want := mcText c.dir want0
    let got := f.texts.bind (·[0]?)
    if got != some want then mcFail c s!"{what}: text\n  got:  {got.getD "(no text)"}\n  want: {want}"
  for neg in [false, true] do
    let words := x.get (if neg then "not_contains" else "contains")
    if words.isNull then continue
    -- (mc_joined_text: the C runner reads a TEXT field's NULs as newlines, and every value of a TEXT array is NUL-ended,
    -- so each value is followed by "\n", the last one too, a rank-0 value included (its one NUL-ended value), as the
    -- Go, Rust and C++ runners read it. Was "\n" between the values only: every `contains` of a names list ending
    -- "x2\n" failed; then no newline after a rank-0 value, so a phrase ending "\n" missed it here alone)
    let t := f.texts.map fun ts => String.join (ts.toList.map (· ++ "\n"))
    for p in words.items do
      let phrase := mcText c.dir p.text  -- (version 2 `case_dir_expect`: {case_dir} replaced)
      let has := match t with
        | some t => mcHas t phrase
        | Option.none => false
      if has == neg then
        mcFail c s!"{what}: the text {if neg then "holds" else "lacks"} \"{phrase}\": {String.ofList ((t.getD "(no text)").toList.take 600)}"
  -- every check below reads the expectation's view (version 2: at / row / col, then apply)
  let some w ← mcOrFail c (mcViewOf f x "" what) | return
  let vs := w.v
  let n := vs.size
  if let .arr ws := x.get "values" then
    if n != ws.size then mcFail c s!"{what}: {n} elements, expected {ws.size}"
    for i in [0:min n ws.size] do
      let want := (ws[i]!.number?).getD (0.0 / 0.0)
      let got := vs[i]!
      unless mcClose got want tol rtol absolute do
        mcFail c s!"{what}[{i}] = {got}, expected {want} (tolerance {tol}, rtol {rtol}{if absolute then ", sign-free" else ""})"
  if let .arr ws := x.get "bits" then
    -- version 2 `bits`: the selected elements' stored words (a complex output: its parts)
    if f.part == 0 then
      -- (lane thin9-g3: a rank-0 answer keeps its stored words, Runtime.answerRankZero; was a skip)
      mcFail c s!"{what}: bits: the answer is a number with no stored words"
    else
      if n != ws.size then mcFail c s!"{what}: {n} elements, expected {ws.size} words"
      for i in [0:min n ws.size] do
        let word := ws[i]!.text
        let at0 := w.idx[i]! * f.part
        let good := match mcHexWord? word (2 * f.part) with
          | some u => decide (at0 + f.part ≤ f.raw.size) && mcReadLE f.raw at0 f.part == u
          | Option.none => false
        unless good do mcFail c s!"{what}[{i}]: stored word differs from {word}"
  for differ in [false, true] do
    let .str r := x.get (if differ then "differs_from" else "same_as") | continue
    if f.texts.isSome && (x.get "ref_apply").isNull && (x.get "at").isNull then
      -- a TEXT output against another: value for value
      match ← mcReadRef c r with
      | .error why => mcFail c why
      | .ok gv =>
        match mcField gv with
        | .error why => mcFail c s!"{r}: {why}"
        | .ok g =>
          let same := g.texts.isSome && g.texts == f.texts
          if same == differ then mcFail c s!"{what} {if differ then "is the same as" else "differs from"} {r}"
      continue
    match ← mcOtherSide c x r what with
    | .error why => mcFail c why
    | .ok o =>
      let m := max n o.v.size
      let mut same := o.v.size == n || o.v.size == 1 || n == 1
      for i in [0:m] do
        if same then
          same := mcClose vs[if n == 1 then 0 else i]! o.v[if o.v.size == 1 then 0 else i]!
            (if differ then 0.0 else tol) (if differ then 0.0 else rtol) absolute
      if same == differ then mcFail c s!"{what} {if differ then "is the same as" else "differs from"} {r}"
  for which in [0, 1, 2] do
    -- version 2 relations: less_than (<), at_most (<= + tolerance), ratio_to (got / other = ratio)
    let rel := if which == 0 then "less_than" else if which == 1 then "at_most" else "ratio_to"
    let .str r := x.get rel | continue
    match ← mcOtherSide c x r what with
    | .error why => mcFail c why
    | .ok o =>
      if o.v.size != n && o.v.size != 1 && n != 1 then
        mcFail c s!"{what}: {n} elements against {r}'s {o.v.size}"
      else
        let ratio := ((x.get "ratio").number?).getD 0.0
        let m := max n o.v.size
        let bad := (Array.range m).find? fun i =>
          let a := vs[if n == 1 then 0 else i]!
          let b := o.v[if o.v.size == 1 then 0 else i]!
          !(if which == 0 then decide (a < b) else if which == 1 then decide (a ≤ b + tol)
            else decide ((a / b - ratio).abs ≤ tol + rtol * ratio.abs))
        if let some i := bad then
          mcFail c s!"{what}[{i}] = {vs[if n == 1 then 0 else i]!} is not {rel} {r} ({o.v[if o.v.size == 1 then 0 else i]!})"
  if !(x.get "finite").isNull then
    match vs.findIdx? (fun v => v.isNaN || v.isInf) with
    | some i => mcFail c s!"{what}[{i}] = {vs[i]!} is not finite"
    | Option.none => pure ()
  if (x.get "nan").isTrue then
    -- version 2 `nan`: every selected element is NaN
    match vs.findIdx? (fun v => !v.isNaN) with
    | some i => mcFail c s!"{what}[{i}] = {vs[i]!} is not NaN"
    | Option.none => pure ()
  if f.texts.isNone && !(x.get "count").isNull then
    -- version 2 `count`: the selected element count
    let want := mcInt (x.get "count")
    if Int.ofNat n != want then mcFail c s!"{what}: {n} elements, expected {want}"
  if (x.get "distinct").isTrue then
    -- version 2 `distinct`: no two selected elements are equal
    let dup := (Array.range n).find? fun i => (Array.range n).any fun j => decide (j > i) && vs[i]! == vs[j]!
    if let some i := dup then mcFail c s!"{what}[{i}] = {vs[i]!}: not distinct"
  if let .arr ls := x.get "partition" then
    -- version 2 `partition`: the same grouping as the labels (equal here iff equal there: labels up to renaming)
    if n != ls.size then mcFail c s!"{what}: {n} elements, the partition {ls.size}"
    else
      let labels := ls.map fun l => (l.number?).getD (0.0 / 0.0)
      let bad := (Array.range n).find? fun a => (Array.range n).any fun b =>
        decide (b > a) && ((vs[a]! == vs[b]!) != (labels[a]! == labels[b]!))
      if let some a := bad then mcFail c s!"{what}: element {a} is grouped otherwise than the partition"
  if let .arr lohi := x.get "range" then
    let lo := ((lohi[0]?.bind J.number?)).getD (0.0 / 0.0)
    let hi := ((lohi[1]?.bind J.number?)).getD (0.0 / 0.0)
    match vs.findIdx? (fun v => !(decide (v ≥ lo) && decide (v ≤ hi))) with
    | some i => mcFail c s!"{what}[{i}] = {vs[i]!} is outside [{lo}, {hi}]"
    | Option.none => pure ()
  if let some want := (x.get "rows_sum").number? then
    let rows := if f.shape.size == 2 && n == f.values.size then f.shape[0]! else 1
    let cols := if rows > 0 && n > 0 then n / rows else 0
    for i in [0:rows] do
      let mut sum := 0.0
      for j in [0:cols] do
        sum := sum + vs[i * cols + j]!
      unless decide ((sum - want).abs ≤ tol + rtol * want.abs) do
        mcFail c s!"{what} row {i} sums to {sum}, expected {want} (tolerance {tol}, rtol {rtol})"
  if let .str dir := x.get "monotone" then
    let up := dir == "up"
    let bad := (Array.range n).find? fun i =>
      i > 0 && (if up then decide (vs[i]! < vs[i - 1]!) else decide (vs[i]! > vs[i - 1]!))
    if let some i := bad then mcFail c s!"{what} is not monotone {dir} at {i}"
  for negate in [false, true] do
    -- in_set: every element is one of these; not_in (version 2): none is
    let .arr setItems := x.get (if negate then "not_in" else "in_set") | continue
    let wants := setItems.filterMap J.number?
    match vs.findIdx? (fun v => (wants.any fun w => mcClose v w tol rtol absolute) == negate) with
    | some i =>
      mcFail c s!"{what}[{i}] = {vs[i]!} is {if negate then "one of" else "in none of"} the expected values"
    | Option.none => pure ()

/-- The value of output `name` an answer holds BY THAT NAME (no "" and no one-output reading: the `family` field of
mc_take_states), none when it holds no such field. -/
def mcNamedOnly (s : MSlot) (name : String) : Option Value :=
  match s with
  | .answer (.fields fs) => mcLookup (.fields fs) name
  | .named fs _ => (fs.find? (·.1 == name)).map (·.2)
  | _ => Option.none

/-- A state output the adapter already adopted: output `v` itself (index 0) or item `i` of a list of them. -/
def mcAdopted (v : Value) (i : Nat) : Option Estimator :=
  match v with
  | .estimator e => if i == 0 then some e else Option.none
  | .list xs =>
    match xs[i]? with
    | some (.estimator e) => some e
    | _ => Option.none
  | _ => Option.none

/-- Version 2 `states` (mc_take_states): each {of, at, as} of a served call's answer taken as a state of the case. A
state output the adapter answers adopted (an ESTIMATOR field: `Value.estimator`, or a list of them) is item `at`; else
the handles are adopted here (`Runtime.adopt`, freed with the Lean object): a RESULT with a "family" field: handle =
of[at], family = family[at]; else of's int64 pairs: family = of[2 at], handle = of[2 at + 1]. -/
def mcTakeStates (c : MCase) (s : MSlot) (list : J) : IO Unit := do
  for e in list.items do
    let outName := (e.get "of").text
    let i := (e.get "at").nat
    let asName := (e.get "as").text
    let some v ← mcOrFail c ((mcRead s outName).mapError fun why => s!"states: {why}") | continue
    if let some m := mcAdopted v i then
      mcPut c asName (.state m)
      continue
    let hw := mcWords v
    -- a function's scalar state handle (lm_corpus.prepare's corpus, check_cv's cv: the schema's handle_of, answered by
    -- the dynamic call as one word without its family): family -1, Runtime.adopt takes the family of its class, as the
    -- C runner's mc_take_states
    let pair : Int64 × Int64 := match mcNamedOnly s "family" with
      | some fv => ((mcWords fv)[i]?.getD (-1), hw[i]?.getD 0)
      | Option.none => if i == 0 && hw.size == 1 then (-1, hw[0]?.getD 0) else (hw[2 * i]?.getD (-1), hw[2 * i + 1]?.getD 0)
    let fam := pair.1
    let h := pair.2
    if h == 0 then
      mcFail c s!"states: {outName} holds no state at {i}"
      continue
    match ← (Runtime.adopt fam h).toBaseIO with
    | .ok (.estimator m) => mcPut c asName (.state m)
    | .ok other => mcFail c s!"states: {outName}[{i}] adopted as {other}, not a state"
    | .error err => mcFail c s!"states: {err}"

/-- mc_call: one call of the case; its answer kept under `as` (a state it made: the case's, refused or not). -/
def mcCall (c : MCase) (call : J) : IO Unit := do
  let op := (call.get "op").text
  let name := (call.get "name").text
  let onName := (call.get "on").text
  let asName := (call.get "as").text
  c.op.set op
  let onSlot ← mcSlot c onName
  let onState : Option Estimator := match onSlot with
    | some (.state e) => some e
    | _ => Option.none
  if op != "make" && op != "load" && op != "function" && op != "state_load" && onState.isNone then
    mcFail c s!"on {onName}: no such state (refused, or never made)"
    return
  let outcome ← mcOp c op name call onState onSlot
  if let .broken := outcome then return
  let refusal := mcRefusalAfter outcome (← mcRefusalHere c (call.get "refusal"))
  match refusal with
  | some r => mcCheckRefusal c outcome r
  | Option.none =>
    match outcome with
    | .refused why => mcFail c s!"{if name.isEmpty then op else name} refused: {why}"
    | .ok slot =>
      let answer := slot.getD (.answer .none)
      for x in (call.get "expect").items do
        mcExpect c answer x
      if !(call.get "states").isNull then mcTakeStates c answer (call.get "states")  -- version 2
    | .broken => pure ()
  if let .ok (some s) := outcome then
    match s with
    | .state _ => mcPut c asName s
    | _ => if refusal.isNone then mcPut c asName s

/-- The case's $self (mc_run_case's make): true when its calls run. -/
def mcMakeSelf (c : MCase) (r : J) : IO Bool := do
  let .str cls := r.get "estimator" | return true
  let made ← match ← mcConstruct c (r.get "construct") with
    | .error why => do
      mcFail c why
      pure MOutcome.broken
    | .ok kw => mcTry c (do return some (MSlot.state (← Estimator.make cls kw)))
  if let .broken := made then return false
  match mcRefusalAfter made (← mcRefusalHere c (r.get "refusal")) with
  | some ref =>
    mcCheckRefusal c made ref
    return false
  | Option.none =>
    match made with
    | .ok (some s) =>
      mcPut c "$self" s
      return true
    | .refused why =>
      mcFail c s!"{cls} refused: {why}"
      return false
    | _ =>
      mcFail c s!"{cls}: no state"
      return false

/-- mc_word_known: the version-2 words this runner implements (tools/ops/conformance_cases.py V2_WORDS, every one). -/
def mcWordsKnown : Array String :=
  #["ref", "refs", "dict", "array_value", "vector", "construct_lists", "from", "bits", "fill", "reshape",
    "function", "result", "states", "training_digest", "get_param", "framework", "ctor", "make_only", "at", "row",
    "col", "apply", "nan", "absent", "count", "partition", "distinct", "not_in", "less_than", "at_most",
    "ratio_to", "shape_any", "ref_at", "ref_row", "ref_col", "ref_apply", "ref_scale", "ref_shift", "ref_plus",
    "ref_minus", "case_dir_expect", "or_served", "contains_all", "hex",
    -- lane adopt-jl-lean: the core-forms words this runner runs (`mcOp`)
    "present", "get_params", "closed", "items_refuse", "state_save", "state_load", "attribute_cm",
    -- audit adopt-jl-lean (core-forms B2): `named_fit` is the method call itself (`mcMethod`, `Estimator.call`): a fit
    -- whose schema states Python's result object answers it (its fields by name and "@result_class")
    "named_fit"]

/-- The version-2 words Lean cannot run, each with its reason (the case is SKIPPED, counted and printed). None today
(audit adopt-jl-lean: `named_fit` runs, a result-object fit answers its RESULT). -/
def mcWordsCannot : Array (String × String) := #[]

/-- mc_run_case: one M record, counted passed / failed / skipped (another column, or a word Lean cannot run). -/
def mcRunCase (t : IO.Ref Tally) (column : Array String) (r : J) : IO Unit := do
  let lane := (r.get "lane").text
  let name := (r.get "name").text
  let label := s!"member case {lane}.{name}"
  match mcColumn column (r.get "column").text with
  | Option.none =>
    runOne t label (throw (IO.userError s!"a column word this runner does not know: {(r.get "column").text}"))
    return
  | some false =>
    skip t label "another column"
    return
  | some true => pure ()
  -- a word Lean cannot run SKIPS the case with its reason (counted and printed by `skip`; lane adopt-jl-lean: the
  -- core-forms words moved to mcWordsKnown, named_fit to mcWordsCannot)
  let cannot := ((r.get "words").items.map J.text).filterMap fun w => mcWordsCannot.find? (·.1 == w)
  if let some (w, why) := cannot[0]? then
    skip t label s!"word {w}: {why}"
    return
  -- version 2 (mc_word_known): every word the case uses must be one this runner implements (a partly updated runner
  -- never passes a case by ignoring a key)
  let unknown := ((r.get "words").items.map J.text).filter fun w => !mcWordsKnown.contains w
  if let some w := unknown[0]? then
    runOne t label (throw (IO.userError s!"{label}: a word this runner does not implement: {w}"))
    return
  let c : MCase := { lane, name, column, dir := ← mcCaseDir, root := ← mcRoot, slots := ← IO.mkRef #[],
                     keep := ← IO.mkRef #[],
                     fails := ← IO.mkRef #[], skips := ← IO.mkRef #[], stop := ← IO.mkRef false,
                     call := ← IO.mkRef (-1), op := ← IO.mkRef "make" }
  try
    let files := (r.get "files").items
    if !files.isEmpty then IO.FS.createDirAll (System.FilePath.mk c.dir)
    for f in files do
      let path := System.FilePath.mk s!"{c.dir}/{(f.get "name").text}"
      if let .str hex := f.get "hex" then
        IO.FS.writeBinFile path (mcHexBytes hex)  -- version 2 `hex`: the file's bytes
      else
        IO.FS.writeFile path (f.get "text").text
  catch e => mcFail c s!"the case's files could not be written: {e}"
  -- lane thin9-g3: a rank-0 answer is read in its STORED form (a rank-0 NDArray of its dtype and bytes) for the case's
  -- `dtype` and `bits` checks (Runtime.answerRankZero; the public default, the Lean number, is restored after)
  Runtime.answerRankZero true
  try
    if (← c.fails.get).isEmpty then
      if (← mcMakeSelf c r) then
        let mut k : Int := 0
        for call in (r.get "calls").items do
          if (← c.stop.get) then break
          c.call.set k
          mcCall c call
          k := k + 1
  catch e => mcFail c s!"the runner stopped: {e}"
  Runtime.answerRankZero false
  let fails ← c.fails.get
  let skips ← c.skips.get
  for f in fails do IO.eprintln s!"FAIL {f}"
  for s in skips do IO.println s!"SKIP {s}"
  if !fails.isEmpty then t.modify fun s => { s with failed := s.failed + 1 }
  else if !skips.isEmpty then t.modify fun s => { s with skipped := s.skipped + 1 }
  else t.modify fun s => { s with passed := s.passed + 1 }

/-! THE FUNCTION CASES (kind X; lane thin9-g3, the Lean X replay mrun2-g3 owed). The C reference
src/capi/tests/function_smoke.c, as the Mojo runner replays it (src/mojo_api/tests/conformance_runner.mojo
`replay_function`), through the adapter's public `Runtime.function` by the function's path: each case's values and
arrays (any rank, the dtype the record names), its expectations (texts, `contains`, shape, elements within the
tolerance: 0 the same value, a NaN met by a NaN), a case's stated refusal in the core's exact words, the unknown keyword
and the function's stated refusal on the first succeeding case's values, and the same call twice answering the same
values. A value of a kind this runner does not read leaves its case (LEFT, reported skipped, never passed). -/

/-- The repository root as `lake test` sees it (it runs in lean/): mcRoot. -/
def xRoot : IO String := mcRoot

/-- A case text naming a repository file ("src/..."): copied into the case directory, its path there; an output path
("build/..."): a path in the case directory; else the text itself (the Mojo runner's `_case_text`). -/
def xText (text : String) : IO String := do
  if !(text.startsWith "src/" || text.startsWith "build/") then return text
  let dir ← mcCaseDir
  IO.FS.createDirAll (System.FilePath.mk dir)
  let dst := s!"{dir}/{text.replace "/" "_"}"
  if text.startsWith "src/" then
    IO.FS.writeBinFile (System.FilePath.mk dst) (← IO.FS.readBinFile (System.FilePath.mk ((← xRoot) ++ text)))
  return dst

/-- A case's named value, its kind's own field read as that kind (the Mojo runner's `_value`); an error for a kind this
runner does not read (the case is LEFT). -/
def xValue (v : J) : IO (Except String Value) := do
  let kind := (v.get "kind").text
  match kind with
  | "texts" => return .ok (.texts ((v.get "texts").items.map J.text))
  | "integers" => return .ok (.integers ((v.get "integers").items.map fun x => Int64.ofInt (mcInt x)))
  | "None" => return .ok .none
  | "numbers" => return .ok (.numbers ⟨(v.get "tuple").items.map fun x => (x.number?).getD 0.0⟩)
  | "int" | "bool" =>
    let node := if (v.get "integer").isNull then v.get "number" else v.get "integer"
    if kind == "bool" then return .ok (.bool ((node.number?).getD 0.0 != 0.0))
    return .ok (.int (Int64.ofInt (mcInt node)))
  | "float" => return .ok (.float (((v.get "number").number?).getD 0.0))
  | "str" => return .ok (.text (← xText (v.get "text").text))
  | k => return .error s!"a case value of kind {k} this runner does not read"

/-- A function's stated refusal value read as its kind (the Mojo runner's `_stated`: kind int, value "3", the int 3). -/
def xStated (kind : String) (v : J) : Option Value :=
  match kind, v with
  | "bool", .str s =>
    let w := s.trimAscii.copy.toLower
    some (.bool (w == "true" || w == "1" || w == "yes"))
  | "bool", .int i => some (.bool (i != 0))
  | "bool", .num f => some (.bool (f != 0.0))
  | k, x => caseValue k x

/-- A case's array as an NDArray of its stated dtype and shape (any rank; TEXT its values). -/
def xArray (a : J) : Except String NDArray := do
  let dt := (a.get "dtype").text
  let data := (a.get "data").items
  let rows := (mcInt (a.get "rows")).toNat
  let cols := (mcInt (a.get "cols")).toNat
  let shape : Array Nat := if (a.get "shape").isNull then (if cols > 0 then #[rows, cols] else #[rows])
    else (a.get "shape").items.map fun s => (mcInt s).toNat
  if dt == "TEXT" || dt == "text" then
    let nd ← NDArray.ofStrings (data.map J.text)
    return nd
  let some d := mcDType? dt | throw s!"array {(a.get "key").text}: a dtype this runner does not know ({dt})"
  if d == .f64 then return NDArray.ofFloatArray ⟨data.map fun x => (x.number?).getD 0.0⟩ shape
  return NDArray.ofBytes (data.foldl (fun b x => b ++ mcStore d ((x.number?).getD 0.0) (mcInt x)) ByteArray.empty) d shape

/-- A case's arrays and values (but `skipKey`) as one call's; an error for one this runner cannot pass (LEFT). -/
def xCall (cs : J) (skipKey : String) : IO (Except String (Array (String × Option NDArray) × Kwargs)) := do
  let mut kw : Kwargs := #[]
  for v in (cs.get "values").items do  -- driver-loop: over the case's values
    let key := (v.get "key").text
    if key == skipKey then continue
    match ← xValue v with
    | .error why => return .error s!"value {key}: {why}"
    | .ok x => kw := kw.push (key, x)
  let mut arrays : Array (String × Option NDArray) := #[]
  for a in (cs.get "arrays").items do  -- driver-loop: over the case's arrays
    match xArray a with
    | .error why => return .error why
    | .ok nd => arrays := arrays.push ((a.get "key").text, some nd)
  return .ok (arrays, kw)

/-- The functions whose stated refusal no values reach (no succeeding case, no verify values without a made state, no
refused case in the same words), as cpp/tests/conformance.cpp `kRefusalsLeftOk`: tokenizer_for and diffusion_pseudotime
(their verify values make an estimator state), read_pairs, verify_compare, verify_challenge and exporters.onnx.write
(they read or write files), single_cell_plan (no case). Any other LEFT one fails. -/
def refusalsLeftOK : Array String := #["lm_corpus.tokenizer_for", "manifold.diffusion_pseudotime",
  "adapters.medimage.read_pairs", "verify_compare", "verify_challenge", "exporters.onnx.write",
  "adapters.single_cell.single_cell_plan"]

/-- The call must refuse in exactly `want` (the core's words). -/
def xRefused (path : String) (arrays : Array (String × Option NDArray)) (kw : Kwargs) (want what : String) :
    IO Unit := do
  match ← (Runtime.function Runtime.noSlot path arrays kw).toBaseIO with
  | .ok _ => throw (IO.userError s!"function conformance: {what} was not refused (expected: {want})")
  | .error e =>
    let got := toString e
    unless got == want do
      throw (IO.userError s!"function conformance: {what} refused with {repr got}, expected {repr want}")

/-- The same value (a NaN equals a NaN). -/
def xSame (a b : Float) : Bool := a == b || (a.isNaN && b.isNaN)

/-- Output `name` of an answer: a field of several outputs (dotted names nested), or the one output itself. -/
def xOutput (ans : Value) (name : String) : Option Value :=
  match ans with
  -- several outputs by name; or ONE mapping output answered as itself (ml_function_call answers a single field as its
  -- value), whose expectations still name it first: "report.class 0.precision" is the key path "class 0.precision"
  -- below it (classification_report's output_dict; was "report.class 0.precision: no output")
  | .fields _ =>
    match mcLookup ans name with
    | some x => some x
    | Option.none =>
      match name.splitOn "." with
      | _ :: rest@(_ :: _) => mcLookup ans (".".intercalate rest)
      | _ => Option.none
  -- one output answered as itself: "<output>.<part>" walks its items or a sparse output's part, as the C runner reads
  -- the RESULT field of that name (total.0, resampled.0, coeffs.0, graph.indptr: was the whole output, "3 elements,
  -- expected 2", "graph.indptr: 0 elements"); the output's own name is the output
  | v =>
    match name.splitOn "." with
    | _ :: rest@(_ :: _) => mcLookup v (".".intercalate rest)
    | _ => some v

/-- An expectation's texts: a text of NUL-separated values (a last empty part dropped), a list, else its `values`. -/
def xTexts (text values : J) : Array String :=
  match text with
  | .str s =>
    let parts := (s.splitOn "\x00").toArray
    if parts.size > 1 && parts.back! == "" then parts.pop else parts
  | .arr xs => xs.map J.text
  | _ => values.items.map J.text

/-- One expectation (the Mojo runner's `_expect`): a TEXT output value for value (or holding each `contains` phrase),
else its shape and its elements within the tolerance. -/
def xExpect (ans : Value) (x : J) (what : String) : IO Unit := do
  let name := (x.get "name").text
  let bad := fun (s : String) => IO.userError s!"function conformance: {what} {name}: {s}"
  let some v := xOutput ans name | throw (bad "no output")
  let .ok f := mcField v | throw (bad s!"an answer this runner reads no elements of: {v}")
  let text := x.get "text"
  let contains := x.get "contains"
  let hasText := !text.isNull
  let phrases : Array String := match contains with
    | .str s => #[s]
    | .arr xs => xs.map J.text
    | _ => #[]
  if !hasText && !phrases.isEmpty then
    -- (function_smoke.c's econtains, as the Go, Rust and C++ function runners: each value's NUL read as a newline,
    -- every value followed by one, a rank-0 value too; was "\n" between the values only)
    let joined := String.join ((f.texts.getD #[]).toList.map (· ++ "\n"))
    for p in phrases do
      unless mcHas joined p do throw (bad s!"the text lacks \"{p}\"")
    return
  if hasText || (x.get "dtype").text == "TEXT" then
    let want := xTexts text (x.get "values")
    let got := f.texts.getD #[]
    if got.size != want.size then throw (bad s!"{got.size} texts, expected {want.size}")
    for i in [0:want.size] do
      if got[i]! != want[i]! then throw (bad s!"[{i}] = {got[i]!}, expected {want[i]!}")
    return
  let shape := (x.get "shape").items
  if shape.size == 1 || shape.size == 2 then
    let want := shape.map fun s => (mcInt s).toNat
    let got := if f.shape.isEmpty then #[f.values.size] else f.shape  -- (a number answer: one element)
    if got != want then throw (bad s!"shape {got}, expected {want}")
  let values := (x.get "values").items
  let tol := ((x.get "tolerance").number?).getD 0.0
  -- a BF16 output's elements as their raw 16 bits (a function case states them so, as function_smoke.c and the Go,
  -- Rust and C++ runners compare them; was each element's value: linalg.to_bf16 "bits: [0] = 1, expected 16256")
  let got := if f.dtype == DType.bf16.name then
      (Array.range (f.raw.size / 2)).map fun i =>
        Float.ofNat ((f.raw.get! (2 * i)).toNat + 256 * (f.raw.get! (2 * i + 1)).toNat)
    else f.values
  if got.size != values.size then throw (bad s!"{got.size} elements, expected {values.size}")
  for i in [0:got.size] do
    let want := (values[i]!.number?).getD (0.0 / 0.0)
    let g := got[i]!
    let good := if tol == 0.0 || want.isNaN then xSame g want
      else if want.isInf then g == want
      else decide ((g - want).abs ≤ tol)
    unless good do throw (bad s!"[{i}] = {g}, expected {want} (tolerance {tol})")

/-- An answer's outputs as (name, elements) (one output: itself under ""). -/
def xFlat (ans : Value) : Array (String × Array Float) :=
  let elems : Value → Array Float := fun v => (mcField v).toOption.map (·.values) |>.getD #[]
  match ans with
  | .fields fs => fs.map fun (k, v) => (k, elems v)
  | v => #[("", elems v)]

/-- The same call twice: the same outputs, value for value; a state-handle output of `path` (stateHandleOutputs, the
schema's handle_family: compute_propensity_score's p_model, lm_corpus.prepare's corpus) only there in both, as
Python's two calls answer two objects (the Mojo runner's `_state_output`). One output alone is under "": a function
with one output that is a handle. -/
def xTwice (a b : Value) (path what : String) : IO Unit := do
  let fa := xFlat a
  let fb := xFlat b
  if fa.size != fb.size then
    throw (IO.userError s!"function conformance: {what}: two calls answer {fa.size} and {fb.size} outputs")
  let handle : String → Bool := fun k =>
    stateHandleOutputs.any fun (p, o) => p == path && (o == k || (k.isEmpty && fa.size == 1))
  for i in [0:fa.size] do
    let (k, xs) := fa[i]!
    let ys := fb[i]!.2
    if xs.size != ys.size then
      throw (IO.userError s!"function conformance: {what}: two calls differ in {k}")
    if !handle k && (Array.range xs.size).any (fun j => !xSame xs[j]! ys[j]!) then
      throw (IO.userError s!"function conformance: {what}: two calls differ in {k}")

/-- One function record (kind X): the record's skip word reported; each case this runner cannot pass LEFT (skipped);
then the function's checks as one test. -/
def replayFunction (t : IO.Ref Tally) (r : J) (column : Array String) : IO Unit := do
  let path := (r.get "function").text
  let why := (r.get "skip").text
  if !why.isEmpty then
    skip t s!"function {path}" why
    return
  let cases := (r.get "cases").items
  let mut good : Array J := #[]
  for cs in cases do  -- driver-loop: over the function's cases
    -- a case of another column is not replayed (the C runner's case_skip, as the Go, Rust and C++ runners: a fast
    -- library's set_numeric_mode case on an identical one answered 'identical'); an unknown column word fails
    let w := (cs.get "column").text
    match mcColumn column (if w.isEmpty then "any" else w) with
    | some false =>
      skip t s!"function {path} case ({(cs.get "source").text})" s!"a case of column {w}, not this library's"
      continue
    | Option.none =>
      runOne t s!"function {path} case ({(cs.get "source").text})"
        (throw (IO.userError s!"a column word this runner does not know: {w}"))
      continue
    | some true => pure ()
    match ← xCall cs "" with
    | .error left => skip t s!"function {path} case ({(cs.get "source").text})" s!"LEFT: {left}"
    | .ok _ => good := good.push cs
  let refused : J → Bool := fun cs => !(cs.get "refusal").text.isEmpty
  runOne t s!"function {path}" do
    -- the unknown keyword and the stated refusal, on the first succeeding case's values; with none, a refused case of
    -- the stated refusal's very words (its values reach that check), else the record's verify values (no state made,
    -- no array), else no values, and a function that requires arrays is not replayed (cpp/tests/conformance.cpp's
    -- rule; was no values at once: "stated refusal refused with <fn>() missing N required positional arguments")
    let st := r.get "refusal"
    let statedText := (st.get "text").text
    let verify := r.get "verify"
    let verifyBase : Option J := match verify with
      | .obj _ =>
        if (verify.get "makes").isNull && (verify.get "arrays").items.isEmpty && !(verify.get "values").items.isEmpty
        then some verify else Option.none
      | _ => Option.none
    let base? := (good.find? fun cs => !refused cs)
      <|> (if statedText.isEmpty then Option.none else good.find? fun cs => (cs.get "refusal").text == statedText)
      <|> verifyBase
    let required ← if base?.isSome then pure 0 else Runtime.functionRequiredArrays path
    if required == 0 then
      let base := base?.getD J.null
      let .ok (arrays, kw) ← xCall base "" | throw (IO.userError s!"{path}: its first case's values")
      xRefused path arrays (kw.push ("bogus", .bool true)) (r.get "unknown_keyword").text s!"{path} unknown keyword"
      if let .obj _ := st then
        let param := (st.get "param").text
        let call ← xCall base param
        match call, xStated (st.get "kind").text (st.get "value") with
        | .ok (arrays, kw), some value =>
          if base?.isSome then
            xRefused path arrays (kw.push (param, value)) statedText s!"{path} stated refusal"
          else
            -- no values reach the other arguments: a function requiring some is refused for them first (the core's
            -- order: keys, then missing, then each param), one this column does not run answers its column refusal
            -- first: that stated refusal is LEFT in the core's words, failed unless listed (refusalsLeftOK)
            match ← (Runtime.function Runtime.noSlot path arrays (kw.push (param, value))).toBaseIO with
            | .ok _ => throw (IO.userError s!"function conformance: {path} stated refusal was not refused (expected: {statedText})")
            | .error e =>
              let got := toString e
              let missing := mcHas got "() missing " && mcHas got " required "
              let otherColumn := mcHas got "has no kernel on this library's column"
              if (missing || otherColumn) && got != statedText then
                IO.println s!"LEFT: {path}: its stated refusal needs values no succeeding case gives ({got})"
                unless otherColumn || refusalsLeftOK.contains path do
                  throw (IO.userError s!"function conformance: {path}: its stated refusal was LEFT, and it is not one of the functions stated to have no values that reach it (refusalsLeftOK)")
              else unless got == statedText do
                throw (IO.userError s!"function conformance: {path} stated refusal refused with {repr got}, expected {repr statedText}")
        | _, _ => IO.println s!"SKIP function {path}: LEFT: its stated refusal's value"
    else
      IO.println s!"function conformance: {path} takes {required} arrays and has no succeeding case to take them from: the unknown keyword and the stated refusal are not replayed"
    let twice := match r.get "twice" with
      | .bool b => b
      | _ => true
    let mut g := 0
    for cs in good do  -- driver-loop: over the function's cases (each one call, twice when stated)
      let what := s!"{path} case {g} ({(cs.get "source").text})"
      g := g + 1
      let .ok (arrays, kw) ← xCall cs "" | throw (IO.userError s!"{what}: its values")
      if let .str want := cs.get "refusal" then
        xRefused path arrays kw want what
      else
        let ans ← Runtime.function Runtime.noSlot path arrays kw
        for x in (cs.get "expect").items do xExpect ans x what
        if twice then xTwice ans (← Runtime.function Runtime.noSlot path arrays kw) path what
    if (r.get "owes_case").isTrue then
      IO.println s!"function conformance: {path} owes a case (no inline case in the schema)"

/-- The record kinds this runner reads (F E S M X replayed; V skipped with its reason): any other kind is an error
naming it, so a kind added to the case file later cannot be skipped silently. -/
def knownKinds : Array Char := #['F', 'E', 'S', 'X', 'V', 'M']

def parseShard (args : List String) : Nat × Nat :=
  match args with
  | "--shard" :: s :: _ =>
    match s.splitOn "/" with
    | [i, n] => (i.toNat!, n.toNat!)
    | _ => (1, 1)
  | _ :: rest => parseShard rest
  | [] => (1, 1)

end Mojolearn.Tests

open Mojolearn.Tests in
def main (args : List String) : IO UInt32 := do
  let (shard, nshard) := parseShard args
  let t ← IO.mkRef ({} : Tally)
  let loaded ← Mojolearn.column.toBaseIO
  if let .error e := loaded then IO.eprintln s!"FAIL load: {e}"
  let .ok column := loaded | do
    IO.println "Lean tests: passed 0 failed 1 skipped 0"
    return 1
  let read? ← (do readCases (← casesPath) : IO CaseFile).toBaseIO
  if let .error e := read? then IO.eprintln s!"FAIL the case file: {e}"
  let .ok file := read? | do
    IO.println "Lean tests: passed 0 failed 1 skipped 0"
    return 1
  if shard == 1 then
    runOne t "check_cv keeps its caller's state live" do
      let fresh ← Mojolearn.ModelSelection.checkCv (.given (.int 2))
      let .estimator owner := fresh | throw (IO.userError "check_cv did not make a splitter")
      for _ in [0:2] do
        let .estimator e ← Mojolearn.ModelSelection.checkCv (.given fresh)
          | throw (IO.userError "check_cv did not return a splitter")
        check (Runtime.stateHandle e == Runtime.stateHandle owner) "check_cv returned a different state"
    runOne t "load: the generated files and the case file are of the library's schema" do
      Mojolearn.load
      let path ← Runtime.load
      check (path.length > 0) "no library path"
      check (file.schemaHash == Mojolearn.schemaHash) "the case file and the generated files differ"
    runOne t "Ridge: construct, fit, predict, attributes, score" testRidge
    runOne t "Ridge: refusals in the core's words" testRefusals
    runOne t "Ridge: set_params, get_params, clone" testParams
    runOne t "Ridge: saved state and model file" testSaved
    runOne t "KMeans: integer parameters, labels, centers" testKMeans
    runOne t "LogisticRegression: text labels in and out" testTextLabels
    runOne t "digest" testDigest
    runOne t "metrics.r2_score" testFunction
    runOne t "Ridge: a sparse (CSR) X" testSparse
    runOne t "VotingRegressor: get_param of a nested estimator list" testNested
    runOne t "ParameterGrid: size and for-in" testGrid
    runOne t "digest of any value (one nested value)" testDigestValue
    runOne t "explicit folds, a keyed map, named-value classes" testFormsB
    runOne t "a Table X laid out as the header says (lane forms-c)" testTable
    runOne t "verify and coverage" testVerify
  -- the fixtures (kind F, one record)
  -- (the F record typed first and the pattern's constructor named in full: the scrutinee `(...).map (·.2)` left its
  -- type a metavariable, so `.obj` had no expected type and `kv` no place to bind)
  let fRecord : Option J := (file.records.find? (fun (r : Char × J) => r.1 == 'F')).map (fun (r : Char × J) => r.2)
  let fixtures : Array (String × Fixture) := match fRecord with
    | some (J.obj kv) => kv.map fun (k, v) => (k, fixtureOf v)
    | _ => #[]
  -- every record, each kind counted; E, S, M and X replayed by shard; the kind Lean does not replay skipped with a reason
  let mut read : Array (Char × Nat) := #[]
  let mut replayed : Array (Char × Nat) := #[]
  let mut skippedN := 0
  let mut confReplayed := 0
  let mut confFailed := 0
  let mut k := 0
  -- (thin-g3 audit: `entry`, not `rec`, which `let rec` claims as a token)
  for (kind, entry) in file.records do
    read := match read.findIdx? (·.1 == kind) with
      | some i => read.modify i fun (c, n) => (c, n + 1)
      | none => read.push (kind, 1)
    if kind == 'F' then continue
    -- (lane mrun-g3) a record kind this runner does not know fails the run, naming it (never skipped silently)
    unless knownKinds.contains kind do
      runOne t s!"record kind {kind}" (throw (IO.userError
        s!"a record of kind {kind} this runner does not know (the case file is newer than the runner)"))
      continue
    if let some (_, why) := skippedKinds.find? (·.1 == kind) then
      skippedN := skippedN + 1
      if shard == 1 then
        let name := match entry.get "function" with
          | .str s => s
          | _ => (entry.get "lane").text
        IO.println s!"SKIP {kind} {name}: {why}"
      continue
    k := k + 1
    if k % nshard != shard - 1 then continue
    let before ← t.get
    if kind == 'E' then replayCase t entry fixtures column
    else if kind == 'S' then
      runOne t s!"{(entry.get "estimator").text}.{(entry.get "method").text}: one array per output (the list form)"
        (testSplit entry)
    else if kind == 'M' then mcRunCase t column entry
    else if kind == 'X' then replayFunction t entry column
    -- the one comparable unit (wave50-cross.md T1 / C2; lane w51-adapters): a record that ran a check is replayed
    -- (one of another column or SKIPPED ran none), failed when it added a failure; each record once in this process
    let after ← t.get
    if after.passed + after.failed > before.passed + before.failed then
      confReplayed := confReplayed + 1
      if after.failed > before.failed then confFailed := confFailed + 1
    replayed := match replayed.findIdx? (·.1 == kind) with
      | some i => replayed.modify i fun (c, n) => (c, n + 1)
      | none => replayed.push (kind, 1)
  for (kind, n) in replayed do
    IO.println s!"cases {kind} {n}"
  IO.println s!"skipped {skippedN}"
  -- the header's counts: a file read short (or a record kind lost) fails the run
  runOne t "the case file: every record of the header's counts was read" do
    for (kind, n) in file.counts do
      let got := ((read.find? (·.1 == kind)).map (·.2)).getD 0
      check (got == n) s!"read {got} records of kind {kind}, the header counts {n}"
  let s ← t.get
  IO.println s!"CONFORMANCE replayed {confReplayed} failed {confFailed}"
  IO.println s!"Lean tests: passed {s.passed} failed {s.failed} skipped {s.skipped}"
  return if s.failed == 0 then 0 else 1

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
digest) and every split case (THE LIST FORM: a fit of several outputs answers one array per output). The runner prints
`cases <kind> <n>` and `skipped <n>`, and fails when it read fewer records of a kind than the header counts. Test data
is made here or read from the file; nothing of the adapter computes.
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

/-! ---- THE CASE FILE (tools/ops/conformance_cases.py FORMAT): one record per line, TAB-separated tokens, the record's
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

/-! ---- the case values as Lean values (the stated kind first: plan.stated_value's reading) -/

def numberWord (s : String) : Option Float :=
  match s.trimAscii.copy.toLower with
  | "nan" => some (0.0 / 0.0)
  | "inf" | "infinity" => some (1.0 / 0.0)
  | "-inf" | "-infinity" => some (-(1.0 / 0.0))
  | w => if w.isEmpty then Option.none else some (parseFloat w)

/-- A case value of `kind`, or none when the value is no such kind (that case is LEFT, counted skipped). -/
def caseValue (kind : String) (v : J) : Option Value :=
  match kind, v with
  | "None", _ | "none", _ => some .none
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
def wholeSkips : Array String := #["c_pending", "unrouted", "spec", "nested", "own_smoke"]

/-- Every function case (kind X) and verify lane (kind V) is skipped by Lean: the functions are checked through the
generated API (`testFunction`, `testFormsB`) and the verify by `testVerify` (lean_template.py `render`: "the Lean tests
call the functions they check by their generated names"). -/
def skippedKinds : Array (Char × String) :=
  #[('X', "a function case: Lean checks its functions through the generated API"),
    ('V', "a verify lane: Lean runs the whole verify (testVerify)")]

/-! ---- the hand-written tests -/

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

/-- Explicit folds as a cv through the core (one nested value the core recognises), the one map an adapter still builds
from two reads (Runtime.containDict: plan `keyed_states`), and a named-value classes list read back as given. (Lane
adapters-thin: the container reads are the core's nested RESULT, replayed by the cases; no Runtime.contain.) -/
def testFormsB : IO Unit := do
  match Runtime.containDict #["int"] (.array (NDArray.vector #[2.0, 7.0])) (.list #[.text "a", .text "b"]) with
  | .map kv => check (kv.size == 2) s!"a map of {kv.size} entries"
  | other => throw (IO.userError s!"a map, got {other}")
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

def testVerify : IO Unit := do
  let col ← Mojolearn.column
  if col[2]! != "identical" then
    expectError Mojolearn.verify ""
    return
  let rows ← Mojolearn.verify
  check (rows.size > 0) "the verify ran no lane"
  let bad := rows.filter fun r => r.outcome == "differs" || r.outcome == "refused" || r.outcome == "unstable"
  check bad.isEmpty s!"{bad.size} lanes failed, the first {repr (bad[0]?.map (·.lane))}"
  let tampered ← Mojolearn.verify (tamper := true)
  check (tampered.any fun r => r.outcome == "differs") "the tampered verify found nothing: it cannot fail"
  let cov ← Mojolearn.verifyCoverage
  check (cov.size > 0) "the coverage listing is empty"

/-! ---- the replay of the case file -/

/-- The case's fit data as its fit takes it (the fit's input words, read from the core). -/
def caseData (name : String) (fx : Fixture) : IO (Option NDArray × Option NDArray) := do
  let info ← Runtime.methodInfo name "fit"
  let inputs := (info[2]!).toUInt64
  let x := NDArray.ofFloatArray ⟨fx.x⟩ #[fx.rows, fx.cols]
  let y : Option NDArray :=
    if inputs &&& 4 != 0 then some (NDArray.vector fx.yCodes)
    else if inputs &&& 2 != 0 then some (NDArray.vector fx.y)
    else none
  let noX := inputs &&& 256 != 0 && y.isSome
  return (if noX then none else some x, y)

def caseFit (e : Estimator) (x y : Option NDArray) (kw : Kwargs) : IO Unit := do
  let _ ← e.call "fit" x y none kw

/-- One estimator record (kind E), as the generated predecessor replayed it. -/
def replayCase (t : IO.Ref Tally) (c : J) (fixtures : Array (String × Fixture)) (column : Array String) : IO Unit := do
  let name := (c.get "name").text
  let why := (c.get "skip").text
  if wholeSkips.contains why then
    skip t name why
    return
  let fitForm := match c.get "fit_form" with
    | .str s => s
    | .null => "xy"
    | _ => "?"
  if fitForm != "xy" then
    skip t name s!"its fit form {fitForm}: replayed by the C smoke"
    return
  if (c.get "before_fit").isTrue then
    skip t name "it runs an X-less partial fit first"
    return
  if (c.get "gpu_only").isTrue && column[0]! == "cpu" then
    skip t name "GPU kernels only"
    return
  let fxName := match c.get "fixture" with
    | .str s => s
    | _ => "shared"
  let some fx := (fixtures.find? (·.1 == fxName)).map (·.2)
    | skip t name s!"no fixture {fxName} in the case file"
  let (some construct, some keywords) := (caseKwargs (c.get "construct"), caseKwargs (c.get "fit_keywords"))
    | skip t name "LEFT: a construct value or fit keyword Lean cannot pass"
  let info ← Runtime.methodInfo name "fit"
  if (info[2]!).toUInt64 &&& 512 != 0 then
    skip t name "its fit takes X of rank 3"
    return
  runOne t s!"{name}: constructs with its defaults" do
    let _ ← Estimator.make name construct
  runOne t s!"{name}: an unknown fit keyword" do
    let (x, y) ← caseData name fx
    let e ← Estimator.make name construct
    expectError (caseFit e x y (keywords.push ("bogus", .bool true))) (c.get "unknown_keyword").text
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
          let (x, y) ← caseData name fx
          let e ← Estimator.make name kw
          expectError (caseFit e x y keywords) text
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
          let (x, y) ← caseData name fx
          let e ← Estimator.make name kw
          caseFit e x y keywords
      else
        runOne t s!"{name}: refuses {param}='{asked}' on this column" do
          let text := (onCol.get "text").text
          if (d.get "stage").text == "construct" then
            expectError (Estimator.make name kw) text
          else
            let (x, y) ← caseData name fx
            let e ← Estimator.make name kw
            expectError (caseFit e x y keywords) text
  if (c.get "digest").isTrue && column[2]! == "identical" then
    runOne t s!"{name}: the fitted digest" do
      let (x, y) ← caseData name fx
      let e ← Estimator.make name construct
      caseFit e x y keywords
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
  let fixtures : Array (String × Fixture) := match (file.records.find? (·.1 == 'F')).map (·.2) with
    | some (.obj kv) => kv.map fun (k, v) => (k, fixtureOf v)
    | _ => #[]
  -- every record, each kind counted; E and S replayed by shard; the kinds Lean does not replay skipped with a reason
  let mut read : Array (Char × Nat) := #[]
  let mut replayed : Array (Char × Nat) := #[]
  let mut skippedN := 0
  let mut k := 0
  -- (thin-g3 audit: `entry`, not `rec`, which `let rec` claims as a token)
  for (kind, entry) in file.records do
    read := match read.findIdx? (·.1 == kind) with
      | some i => read.modify i fun (c, n) => (c, n + 1)
      | none => read.push (kind, 1)
    if kind == 'F' then continue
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
    if kind == 'E' then replayCase t entry fixtures column
    else if kind == 'S' then
      runOne t s!"{(entry.get "estimator").text}.{(entry.get "method").text}: one array per output (the list form)"
        (testSplit entry)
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
  IO.println s!"Lean tests: passed {s.passed} failed {s.failed} skipped {s.skipped}"
  return if s.failed == 0 then 0 else 1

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
digest) and every split case (THE LIST FORM: a fit of several outputs answers one array per output), and every MEMBER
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

/-! ---- THE MEMBER CASES (kind M; lane mrun-g3, 2026-12-09). The C interpreter src/capi/tests/member_cases_run.h
(its function beside each word below) in Lean, through the adapter's PUBLIC API: `Estimator.make` (mc_make),
`Estimator.call` / `Estimator.callArrays` (mc_method: a method with block arrays answers every output), `attr`
(mc_attribute_field), `saveModel` + `Estimator.modelFormat` (save), `loadModel` (load), `clone`, `setParams`, `digest`.
No per-case code: each record is read by this one fixed interpreter (docs/plans/CONFORMANCE_MEMBER_CASES.md). Every
expectation word the C implements is implemented with its meaning; what Lean cannot read is reported SKIPPED with the
case's name (never passed silently):
  - `dtype` of a rank-0 answer: the adapter answers a rank-0 output as a Lean number (Value.int / .float), its stored
    dtype is not kept (the check is skipped, the case's other checks run);
  - a fit whose record states a positive `classes` word: the Lean fit passes its own word (MOJOLEARN_CLASSES_GIVEN)
    and takes no classes argument (the rest of the case is skipped).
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

/-- mc_dtype_code: a dtype word (conformance_cases.py DTYPES) as the adapter's DType. -/
def mcDType? : String → Option DType
  | "F32" => some .f32 | "F64" => some .f64 | "I32" => some .i32 | "I64" => some .i64 | "U8" => some .u8
  | "BF16" => some .bf16 | "U32" => some .u32 | "I8" => some .i8 | "C64" => some .c64 | "C128" => some .c128
  | "TEXT" => some .text | "BOOL" => some .bool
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

/-- mc_element: element (or complex part) `i` of little-endian bytes stored as `dt`, as a Float. -/
def mcElement (b : ByteArray) (dt : DType) (i : Nat) : Float :=
  match dt with
  | .f32 | .c64 => (Float32.ofBits (mcReadLE b (4 * i) 4).toUInt32).toFloat
  | .f64 | .c128 => Float.ofBits (mcReadLE b (8 * i) 8).toUInt64
  | .i32 => Float.ofInt (mcSigned (mcReadLE b (4 * i) 4) 32)
  | .u32 => Float.ofNat (mcReadLE b (4 * i) 4)
  | .i64 | .datetimeNs => Float.ofInt (mcSigned (mcReadLE b (8 * i) 8) 64)
  | .u64 => Float.ofNat (mcReadLE b (8 * i) 8)
  | .u8 | .bool => Float.ofNat (mcReadLE b i 1)
  | .i8 => Float.ofInt (mcSigned (mcReadLE b i 1) 8)
  | .i16 => Float.ofInt (mcSigned (mcReadLE b (2 * i) 2) 16)
  | .u16 => Float.ofNat (mcReadLE b (2 * i) 2)
  | .f16 => mcHalf (mcReadLE b (2 * i) 2)
  | .bf16 => (Float32.ofBits ((mcReadLE b (2 * i) 2) <<< 16).toUInt32).toFloat
  | .text => 0.0 / 0.0

/-- One output read as data (mc_field): its dtype word ("" a rank-0 number answer: the adapter keeps no stored dtype for
it; "NONE" none), extents, elements as Float (a complex dtype's parts), and its texts (a TEXT output). -/
structure MField where
  dtype : String := ""
  shape : Array Nat := #[]
  values : Array Float := #[]
  texts : Option (Array String) := Option.none
  deriving Inhabited

/-- mc_result_field / mc_attribute_field / mc_element: an answer Value as an MField. -/
def mcField (v : Value) : Except String MField :=
  match v with
  | .none => .ok { dtype := "NONE" }
  | .int i => .ok { values := #[Float.ofInt i.toInt] }
  | .float f => .ok { values := #[f] }
  | .bool b => .ok { values := #[if b then 1.0 else 0.0] }
  | .text s => .ok { dtype := "TEXT", texts := some #[s] }
  | .texts ts => .ok { dtype := "TEXT", shape := #[ts.size], texts := some ts }
  | .numbers f => .ok { dtype := "F64", shape := #[f.size], values := f.data }
  | .integers xs => .ok { dtype := "I64", shape := #[xs.size], values := xs.map fun x => Float.ofInt x.toInt }
  | .array a =>
    if a.isSparse then .error "a sparse answer (a member case reads dense outputs)"
    else if a.dtype == DType.text then .ok { dtype := "TEXT", shape := a.shape, texts := a.strings? }
    else
      let b := a.bytes
      let parts := if a.dtype == DType.c64 || a.dtype == DType.c128 then 2 else 1
      .ok { dtype := a.dtype.name, shape := a.shape,
            values := (Array.range (a.size * parts)).map (mcElement b a.dtype) }
  | other => .error s!"an answer this runner reads no elements of: {other}"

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

/-- The value at a dotted path of a Value.fields (the adapter nests a RESULT's dotted names). -/
partial def mcLookup (v : Value) (path : String) : Option Value :=
  match v with
  | .fields fs =>
    match fs.find? (·.1 == path) with
    | some (_, x) => some x
    | Option.none =>
      match path.splitOn "." with
      | head :: rest@(_ :: _) => (fs.find? (·.1 == head)).bind fun (_, x) => mcLookup x (".".intercalate rest)
      | _ => Option.none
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
    | other => .ok other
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

/-- mc_values: a call's values (normalized: key, kind, number, integer, text, tuple, texts, integers, ref) as keywords;
a ref is the state made earlier. -/
def mcValues (c : MCase) (list : J) : IO (Except String Kwargs) := do
  let mut out : Kwargs := #[]
  for v in list.items do
    let key := (v.get "key").text
    let kind := (v.get "kind").text
    let num := ((v.get "number").number?).getD 0.0
    let int := mcInt (v.get "integer")
    let ref := (v.get "ref").text
    let slot ← if kind == "estimator" then mcSlot c ref else pure Option.none
    let val : Except String Value := match kind, slot with
      | "int", _ => .ok (.int (Int64.ofInt int))
      | "float", _ => .ok (.float num)
      | "bool", _ => .ok (.bool (int != 0 || num != 0.0))
      | "str", _ => .ok (.text (mcText c.dir (v.get "text").text))
      | "None", _ => .ok .none
      | "numbers", _ => .ok (.numbers ⟨(v.get "tuple").items.filterMap J.number?⟩)
      | "integers", _ => .ok (.integers ((v.get "integers").items.map fun x => Int64.ofInt (mcInt x)))
      | "texts", _ => .ok (.texts ((v.get "texts").items.map fun x => mcText c.dir x.text))
      | "estimator", some (.state e) => .ok (.estimator e)
      | "estimator", _ => .error s!"value {key}: {ref} is no state of this case"
      | k, _ => .error s!"a value of kind {k} this runner does not know"
    match val with
    | .ok x => out := out.push (key, x)
    | .error why => return .error why
  return .ok out

/-- cr_construct_values: construct values in the E records' form ({param, kind, value, cols}). -/
def mcConstruct (dir : String) (list : J) : Except String Kwargs :=
  list.items.foldlM (init := #[]) fun acc c => do
    let v := c.get "value"
    let x : Value ← match (c.get "kind").text with
      | "int" => pure (.int (Int64.ofInt (mcInt v)))
      | "float" =>
        match v.number? with
        | some f => pure (.float f)
        | Option.none => throw s!"construct value {(c.get "param").text} is no number"
      | "bool" => pure (.bool v.isTrue)
      | "str" => pure (.text (mcText dir v.text))
      | "None" => pure .none
      | "numbers" => pure (.numbers ⟨v.items.filterMap J.number?⟩)
      | "array" =>
        let rows := v.items
        let flat := rows.foldl (fun a r => a ++ r.items.filterMap J.number?) #[]
        pure (.array (NDArray.ofFloatArray ⟨flat⟩ #[rows.size, (c.get "cols").nat]))
      | k => throw s!"a construct value of kind {k} this runner does not know"
    return acc.push ((c.get "param").text, x)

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

/-- mc_method: X / y / sample_weight to the call's descriptors, the method's declared arrays to its block (every input
array kept to the case's end); a call with block arrays answers every output (`Estimator.callArrays`), any other is
`Estimator.call`. -/
def mcMethod (c : MCase) (e : Estimator) (name : String) (call : J) : IO MOutcome := do
  let some kw ← mcOrFail c (← mcValues c (call.get "values")) | return .broken
  let classes := mcInt (call.get "classes")
  if classes > 0 then
    mcSkip c s!"{name}: the fit's classes word {classes}: the Lean fit passes its own word and takes no classes argument (the rest of the case is skipped)"
    c.stop.set true
    return .broken
  let mut x : Option NDArray := Option.none
  let mut y : Option NDArray := Option.none
  let mut w : Option NDArray := Option.none
  let mut block : Array (String × NDArray) := #[]
  for a in (call.get "arrays").items do
    let key := (a.get "key").text
    let ref := (a.get "ref").text
    let made : Except String NDArray ← if ref.isEmpty then pure (mcArray a) else do
      match ← mcReadRef c ref with
      | .ok (.array nd) => pure (.ok nd)
      | .ok (.numbers f) => pure (.ok (NDArray.ofFloatArray f))
      | .ok other => pure (.error s!"array {key}: {ref} is no array ({other})")
      | .error why => pure (.error why)
    let some nd ← mcOrFail c made | return .broken
    c.keep.modify (·.push nd)
    match (a.get "to").text with
    | "x" => x := some nd
    | "y" => y := some nd
    | "weights" => w := some nd
    | _ => block := block.push (key, nd)
  let act : IO Value := if block.isEmpty then e.call name x y w kw else e.callArrays name x y w kw block
  mcTry c (do return some (.answer (← act)))

/-- mc_call's forms: method, attribute, digest, save, load, make, clone, set_params. -/
def mcOp (c : MCase) (op name : String) (call : J) (onState : Option Estimator) (onSlot : Option MSlot) :
    IO MOutcome := do
  match op, onState with
  | "method", some e => mcMethod c e name call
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
    match mcConstruct c.dir (call.get "construct") with
    | .error why =>
      mcFail c why
      return .broken
    | .ok kw => mcTry c (do return some (.state (← Estimator.make name kw)))
  | "clone", some e => mcTry c (do return some (.state (← e.clone)))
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
    unless good do mcFail c s!"refused with\n  got:  {got}\n  want ({m}): {want}"
  | _ => mcFail c s!"was not refused (expected {m} \"{want}\")"

/-- mc_expect: one expectation of a call's answer. -/
def mcExpect (c : MCase) (s : MSlot) (x : J) : IO Unit := do
  unless (← mcColumnHere c (x.get "column").text) do return
  let outName := (x.get "of").text
  let what := if outName.isEmpty then "its output" else outName
  let tol := ((x.get "tolerance").number?).getD 0.0
  let rtol := ((x.get "rtol").number?).getD 0.0
  let absolute := (x.get "abs").isTrue
  let some v ← mcOrFail c (mcRead s outName) | return
  let some f ← mcOrFail c ((mcField v).mapError fun why => s!"{what}: {why}") | return
  if let .str want := x.get "dtype" then
    if f.dtype.isEmpty then
      mcSkip c s!"{what}: dtype {want}: the Lean adapter answers a rank-0 output as a number, its stored dtype is not kept"
    else if f.dtype != want then mcFail c s!"{what}: dtype {f.dtype}, expected {want}"
  if !(x.get "shape").isNull then
    let want := (x.get "shape").items.map J.nat
    if f.shape != want then mcFail c s!"{what}: shape {f.shape} differs from the expected shape {want}"
  if let .str want := x.get "text" then
    let got := f.texts.bind (·[0]?)
    if got != some want then mcFail c s!"{what}: text\n  got:  {got.getD "(no text)"}\n  want: {want}"
  for neg in [false, true] do
    let words := x.get (if neg then "not_contains" else "contains")
    if words.isNull then continue
    let t := f.texts.map fun ts => "\n".intercalate ts.toList
    for p in words.items do
      let has := match t with
        | some t => mcHas t p.text
        | Option.none => false
      if has == neg then
        mcFail c s!"{what}: the text {if neg then "holds" else "lacks"} \"{p.text}\": {((t.getD "(no text)").toList.take 600).asString}"
  if let .arr ws := x.get "values" then
    if f.values.size != ws.size then mcFail c s!"{what}: {f.values.size} elements, expected {ws.size}"
    for i in [0:min f.values.size ws.size] do
      let want := (ws[i]!.number?).getD (0.0 / 0.0)
      let got := f.values[i]!
      unless mcClose got want tol rtol absolute do
        mcFail c s!"{what}[{i}] = {got}, expected {want} (tolerance {tol}, rtol {rtol}{if absolute then ", sign-free" else ""})"
  for differ in [false, true] do
    let .str r := x.get (if differ then "differs_from" else "same_as") | continue
    match ← mcReadRef c r with
    | .error why => mcFail c why
    | .ok gv =>
      match mcField gv with
      | .error why => mcFail c s!"{r}: {why}"
      | .ok g =>
        let mut same := g.values.size == f.values.size && g.texts.isSome == f.texts.isSome
        if same then
          match f.texts, g.texts with
          | some a, some b => same := a == b
          | _, _ =>
            for i in [0:f.values.size] do
              if same then
                same := mcClose f.values[i]! g.values[i]! (if differ then 0.0 else tol) (if differ then 0.0 else rtol)
                  absolute
        if same == differ then mcFail c s!"{what} {if differ then "is the same as" else "differs from"} {r}"
  if !(x.get "finite").isNull then
    match f.values.findIdx? (fun v => v.isNaN || v.isInf) with
    | some i => mcFail c s!"{what}[{i}] = {f.values[i]!} is not finite"
    | Option.none => pure ()
  if let .arr lohi := x.get "range" then
    let lo := ((lohi[0]?.bind J.number?)).getD (0.0 / 0.0)
    let hi := ((lohi[1]?.bind J.number?)).getD (0.0 / 0.0)
    match f.values.findIdx? (fun v => !(decide (v ≥ lo) && decide (v ≤ hi))) with
    | some i => mcFail c s!"{what}[{i}] = {f.values[i]!} is outside [{lo}, {hi}]"
    | Option.none => pure ()
  if let some want := (x.get "rows_sum").number? then
    let rows := if f.shape.size == 2 then f.shape[0]! else 1
    let cols := if rows > 0 && f.values.size > 0 then f.values.size / rows else 0
    for i in [0:rows] do
      let mut sum := 0.0
      for j in [0:cols] do
        sum := sum + f.values[i * cols + j]!
      unless decide ((sum - want).abs ≤ tol + rtol * want.abs) do
        mcFail c s!"{what} row {i} sums to {sum}, expected {want} (tolerance {tol}, rtol {rtol})"
  if let .str dir := x.get "monotone" then
    let up := dir == "up"
    let bad := (Array.range f.values.size).find? fun i =>
      i > 0 && (if up then decide (f.values[i]! < f.values[i - 1]!) else decide (f.values[i]! > f.values[i - 1]!))
    if let some i := bad then mcFail c s!"{what} is not monotone {dir} at {i}"
  if let .arr setItems := x.get "in_set" then
    let wants := setItems.filterMap J.number?
    match f.values.findIdx? (fun v => !(wants.any fun w => mcClose v w tol rtol absolute)) with
    | some i => mcFail c s!"{what}[{i}] = {f.values[i]!} is in none of the expected values"
    | Option.none => pure ()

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
  if op != "make" && op != "load" && onState.isNone then
    mcFail c s!"on {onName}: no such state (refused, or never made)"
    return
  let outcome ← mcOp c op name call onState onSlot
  if let .broken := outcome then return
  let refusal ← mcRefusalHere c (call.get "refusal")
  match refusal with
  | some r => mcCheckRefusal c outcome r
  | Option.none =>
    match outcome with
    | .refused why => mcFail c s!"{if name.isEmpty then op else name} refused: {why}"
    | .ok slot =>
      for x in (call.get "expect").items do
        mcExpect c (slot.getD (.answer .none)) x
    | .broken => pure ()
  if let .ok (some s) := outcome then
    match s with
    | .state _ => mcPut c asName s
    | _ => if refusal.isNone then mcPut c asName s

/-- The case's $self (mc_run_case's make): true when its calls run. -/
def mcMakeSelf (c : MCase) (r : J) : IO Bool := do
  let .str cls := r.get "estimator" | return true
  let made ← match mcConstruct c.dir (r.get "construct") with
    | .error why => do
      mcFail c why
      pure MOutcome.broken
    | .ok kw => mcTry c (do return some (MSlot.state (← Estimator.make cls kw)))
  if let .broken := made then return false
  match ← mcRefusalHere c (r.get "refusal") with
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
  let c : MCase := { lane, name, column, dir := ← mcCaseDir, slots := ← IO.mkRef #[], keep := ← IO.mkRef #[],
                     fails := ← IO.mkRef #[], skips := ← IO.mkRef #[], stop := ← IO.mkRef false,
                     call := ← IO.mkRef (-1), op := ← IO.mkRef "make" }
  try
    let files := (r.get "files").items
    if !files.isEmpty then IO.FS.createDirAll (System.FilePath.mk c.dir)
    for f in files do
      IO.FS.writeFile (System.FilePath.mk s!"{c.dir}/{(f.get "name").text}") (f.get "text").text
  catch e => mcFail c s!"the case's files could not be written: {e}"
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
  let fails ← c.fails.get
  let skips ← c.skips.get
  for f in fails do IO.eprintln s!"FAIL {f}"
  for s in skips do IO.println s!"SKIP {s}"
  if !fails.isEmpty then t.modify fun s => { s with failed := s.failed + 1 }
  else if !skips.isEmpty then t.modify fun s => { s with skipped := s.skipped + 1 }
  else t.modify fun s => { s with passed := s.passed + 1 }

/-- The record kinds this runner reads (F E S M replayed; X V skipped with their reason): any other kind is an error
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
    if kind == 'E' then replayCase t entry fixtures column
    else if kind == 'S' then
      runOne t s!"{(entry.get "estimator").text}.{(entry.get "method").text}: one array per output (the list form)"
        (testSplit entry)
    else if kind == 'M' then mcRunCase t column entry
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

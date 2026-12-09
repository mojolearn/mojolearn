/-
SPDX-License-Identifier: Apache-2.0

THE LEAN ADAPTER'S TESTS (lane lean4, 2026-12-07): `lake test` (MOJOLEARN_LIB_DIR, MOJOLEARN_RUNTIME_LIB_DIR set).

    lake test                       every test; one summary line `Lean tests: passed N failed M skipped K`; rc 0 / 1
    lake test -- --shard i/n        the i-th of n shards (1-based): the conformance cases are independent, so n
                                    processes may run the shards side by side on the cores of the host

The hand-written tests go through the GENERATED API (Mojolearn.Ridge, Mojolearn.KMeans, Mojolearn.LogisticRegression,
Mojolearn.Metrics.r2Score, Mojolearn.verify): construct, fit, predict, attributes, set / get params, a refusal's words,
an unknown keyword's words, labels as text, the saved state and the model file, clone, the digest, a function, the
verify. Then every estimator case of capi/tests/conformance.json (Tests/ConformanceGenerated.lean): constructs with its
defaults, refuses the case's value at its stage in the core's words, refuses an unknown fit keyword in the core's
words, and (identical mode) answers a 64-digit digest. Test data is made here; nothing of the adapter computes.
-/
import Mojolearn
import Tests.ConformanceGenerated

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

/-- lane forms-b: the containers (the layout of an answer, in Lean), explicit folds as a cv through the core, and a
named-value classes list read back as given. -/
def testFormsB : IO Unit := do
  match Runtime.contain "tuple" #["int", "float"] false (.array (NDArray.vector #[3.0, 12.5])) with
  | .tuple xs =>
    check (xs.size == 2) s!"a tuple of {xs.size} items"
    match xs[0]!, xs[1]! with
    | .int i, .float f => check (i == 3 && f == 12.5) "the tuple's typed items"
    | a, b => throw (IO.userError s!"a typed tuple, got {a} and {b}")
  | other => throw (IO.userError s!"a tuple, got {other}")
  let rows := Runtime.contain "list" #[] true (.array (NDArray.ofFloatArray ⟨#[1, 2, 3, 4]⟩ #[2, 2]))
  check ((rows.items?.map (·.size)) == some 2) s!"one list per row, got {rows}"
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
call: a float64 numbers column as one rank-1 piece, a text column with a missing value as one CELLS piece (tags TEXT /
NONE, offsets, the UTF-8 back to back), a categorical as one CODES piece (int64 codes counting from 0, no flag) whose
categories are a CELLS piece; then a text column given to Ridge, refused in the core's words. -/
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

/-- The case's fit data as its fit takes it (the fit's input words, read from the core). -/
def caseData (c : Case) (fx : Fixture) : IO (Option NDArray × Option NDArray) := do
  let info ← Runtime.methodInfo c.estimator "fit"
  let inputs := (info[2]!).toUInt64
  let x := NDArray.ofFloatArray ⟨fx.x⟩ #[fx.rows, fx.cols]
  let y : Option NDArray :=
    if inputs &&& 4 != 0 then some (NDArray.vector (fx.yCodes.map fun i => Float.ofInt i.toInt))
    else if inputs &&& 2 != 0 then some (NDArray.vector fx.y)
    else none
  let noX := inputs &&& 256 != 0 && y.isSome
  return (if noX then none else some x, y)

def caseFit (e : Estimator) (x y : Option NDArray) (kw : Kwargs) : IO Unit := do
  let _ ← e.call "fit" x y none kw

def replayCase (t : IO.Ref Tally) (c : Case) (column : Array String) : IO Unit := do
  let name := c.estimator
  if c.fitForm != "xy" then
    skip t name s!"its fit form {c.fitForm}: replayed by the C smoke"
    return
  if c.beforeFit then
    skip t name "it runs an X-less partial fit first"
    return
  if c.gpuOnly && column[0]! == "cpu" then
    skip t name "GPU kernels only"
    return
  let some fx := (fixtures.find? (·.1 == c.fixture)).map (·.2)
    | skip t name s!"no fixture {c.fixture} in Lean"
  let info ← Runtime.methodInfo name "fit"
  if (info[2]!).toUInt64 &&& 512 != 0 then
    skip t name "its fit takes X of rank 3"
    return
  runOne t s!"{name}: constructs with its defaults" do
    let _ ← Estimator.make name c.construct
  runOne t s!"{name}: an unknown fit keyword" do
    let (x, y) ← caseData c fx
    let e ← Estimator.make name c.construct
    expectError (caseFit e x y (c.fitKeywords.push ("bogus", .bool true))) c.unknownKeyword
  if let some (param, value, stage, text) := c.refusal then
    runOne t s!"{name}: refuses {param} at its stage" do
      let kw := (c.construct.filter (·.1 != param)).push (param, value)
      if stage == "construct" then
        expectError (Estimator.make name kw) text
      else
        let (x, y) ← caseData c fx
        let e ← Estimator.make name kw
        expectError (caseFit e x y c.fitKeywords) text
  if c.digest && column[2]! == "identical" then
    runOne t s!"{name}: the fitted digest" do
      let (x, y) ← caseData c fx
      let e ← Estimator.make name c.construct
      caseFit e x y c.fitKeywords
      let d ← e.digest
      check (d.length == 64) s!"digest {d}"

def parseShard (args : List String) : Nat × Nat :=
  match args with
  | "--shard" :: s :: _ =>
    match s.splitOn "/" with
    | [i, n] => (i.toNat!, n.toNat!)
    | _ => (1, 1)
  | _ :: rest => parseShard rest
  | [] => (1, 1)

/-- Lane adapter-split-key: a fit on rows x outputs labels answers a split method (split_by_attribute) as a list of one
rows x k_j array per output, k_j the core's counts (Runtime.split, the cut the generated method applies); one output
answers the whole rows x k array. -/
def testSplit (s : SplitCase) : IO Unit := do
  let X := NDArray.ofFloatArray ⟨s.x⟩ #[s.rows, s.cols]
  let Y := NDArray.ofFloatArray ⟨s.y⟩ #[s.rows, s.outputs]
  -- lane fault-arms (2026-12-09): a META made from a nested base (MultiOutputClassifier estimator := ...): the base
  -- made with its defaults and handed over (the core clones it at construction)
  let args : Array (String × Value) ← if s.nested.isEmpty then pure #[] else do
    let base ← Estimator.make s.nested
    pure #[(s.nestedParam, Value.estimator base)]
  let m ← Estimator.make s.estimator args
  m.fit X (some Y)
  let answer ← m.call s.method (some X)
  let cut ← Runtime.split m answer s.countsAttribute
  let parts ← match cut with
    | .list ps => pure ps
    | _ => throw (IO.userError s!"{s.estimator}.{s.method}: the answer of {s.outputs} outputs is not a list")
  check (parts.size == s.outputs) s!"{s.estimator}.{s.method}: {parts.size} parts, want {s.outputs}"
  for j in [0:parts.size] do
    let shape : Array Nat := match parts[j]! with
      | .array p => p.shape
      | _ => #[]
    check (shape == #[s.rows, s.counts[j]!]) s!"{s.estimator}.{s.method}: part {j} is {shape}"
  if !s.whole then return  -- a META fits a 2-D label matrix only: no one-output answer to compare
  let first := NDArray.ofFloatArray ⟨(Array.range s.rows).map fun i => s.y[i * s.outputs]!⟩ #[s.rows]
  let one ← Estimator.make s.estimator
  one.fit X (some first)
  let whole ← Runtime.split one (← one.call s.method (some X)) s.countsAttribute
  let shape : Array Nat := match whole with
    | .array p => p.shape
    | _ => #[]
  check (shape == #[s.rows, s.counts[0]!]) s!"{s.estimator}.{s.method} of one output is {shape}, not one array"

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
  if shard == 1 then
    runOne t "load: the generated files are of the library's schema" do
      Mojolearn.load
      let path ← Runtime.load
      check (path.length > 0) "no library path"
      check (conformanceSchemaHash == Mojolearn.schemaHash) "the conformance data and the generated files differ"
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
    runOne t "digest of any value (the structure encoder)" testDigestValue
    runOne t "containers, explicit folds, named-value classes (lane forms-b)" testFormsB
    runOne t "a Table X laid out as the header says (lane forms-c)" testTable
    runOne t "verify and coverage" testVerify
    for s in splitCases do
      runOne t s!"{s.estimator}.{s.method}: one array per output (split_by_attribute)" (testSplit s)
    runOne t "conformance: every generated class has a case or a reason" do
      check (cases.size > 0) "the replay has no case"
      let covered := cases.map (·.estimator) ++ skipped.map (·.1)
      let missing := offered.filter fun n => !covered.contains n
      check missing.isEmpty s!"{missing.size} generated classes have no case and no reason: {missing}"
  for i in [0:cases.size] do
    if i % nshard == shard - 1 then replayCase t cases[i]! column
  for i in [0:skipped.size] do
    if i % nshard == shard - 1 then
      let (n, why) := skipped[i]!
      skip t n why
  let s ← t.get
  IO.println s!"Lean tests: passed {s.passed} failed {s.failed} skipped {s.skipped}"
  return if s.failed == 0 then 0 else 1

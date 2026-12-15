/-
SPDX-License-Identifier: Apache-2.0

The paper's cross-language experiment, the Lean program (experiments/paper/cross_language/README.md), through the Lean
adapter (lean/: the `mojolearn` Lake package, required from a copy by the entry script's fresh Lake package). It only
calls: one estimator with the experiment's settings, fit on the input files (X and the labels handed over as the
files' own little-endian bytes, `NDArray.ofBytes` of dtype f32 and i32: no conversion), predict or predictProba as
the adapter returns it (an array value: its bytes as the core wrote them, or a float64 `FloatArray` written as its
IEEE bits), and the fitted-state digest (`digest`).

    xlang_paper <kmeans|random_forest|gradient_boosting|mlp> <inputs_dir> <out_dir> <n_train> <n_test> <features>

Writes <out_dir>/<algo>.state, .pred (row-major bytes), .meta (dtype and shape), .settings; exit 1 with an
"XLANG_PAPER error:" line on any error.
-/
import Mojolearn
open Mojolearn

def settingsOf : String → String
  | "kmeans" =>
    "KMeans n_clusters=3 init=k-means++ n_init=1 max_iter=50 tol=0.0001 random_state=7 metric=euclidean " ++
    "oversampling_factor=2.0 numeric_mode=identical device=cpu | fit(X_train) | predict(X_test)"
  | "random_forest" =>
    "RandomForestClassifier n_estimators=8 criterion=gini max_depth=6 min_samples_split=2 min_samples_leaf=1 " ++
    "min_weight_fraction_leaf=0.0 max_features=sqrt min_impurity_decrease=0.0 bootstrap=True random_state=11 " ++
    "ccp_alpha=0.0 n_bins=128 numeric_mode=identical device=cpu | fit(X_train, y_train) | predict_proba(X_test)"
  | "gradient_boosting" =>
    "GradientBoostingClassifier n_estimators=16 max_depth=4 learning_rate=0.1 l2_leaf_reg=3.0 border_count=32 " ++
    "random_state=5 bootstrap_type=Bernoulli subsample=0.8 leaf_estimation_method=Newton " ++
    "leaf_estimation_iterations=1 grow_policy=SymmetricTree boosting_type=Plain score_function=Cosine " ++
    "random_strength=1.0 min_data_in_leaf=1 feature_border_type=GreedyLogSum nan_mode=Min feature_fraction=1.0 " ++
    "boost_from_average=False numeric_mode=identical device=cpu | fit(X_train, y_train) | predict_proba(X_test)"
  | "mlp" =>
    "MLPClassifier hidden_layer_sizes=16 activation=relu solver=adam alpha=0.0001 batch_size=32 " ++
    "learning_rate=constant learning_rate_init=0.001 max_iter=20 shuffle=True random_state=3 tol=0.0001 " ++
    "beta_1=0.9 beta_2=0.999 epsilon=1e-08 n_iter_no_change=10 numeric_mode=identical device=cpu | " ++
    "fit(X_train, y_train) | predict_proba(X_test)"
  | _ => ""

/-- A 64-bit word's bytes, little-endian. -/
def word64 (b : ByteArray) (u : UInt64) : ByteArray := Id.run do
  let mut out := b
  for k in [0:8] do
    out := out.push (u >>> (8 * k).toUInt64).toUInt8
  return out

/-- A float64 array's IEEE bits, little-endian (no conversion of the values). -/
def floatBytes (f : FloatArray) : ByteArray := Id.run do
  let mut out := ByteArray.empty
  for x in f.data do
    out := word64 out x.toBits
  return out

/-- An int64 array's words, little-endian. -/
def intBytes (xs : Array Int64) : ByteArray := Id.run do
  let mut out := ByteArray.empty
  for x in xs do
    out := word64 out x.toUInt64
  return out

/-- The prediction's bytes, dtype and shape, as the adapter returned it. -/
def answerBytes (v : Value) : Except String (ByteArray × String × String) :=
  match v with
  | .array a =>
    let shape := "x".intercalate (a.shape.toList.map toString)
    match a.buffer with
    | .bytes b => .ok (b, a.dtype.name, shape)
    | .floats f => .ok (floatBytes f, a.dtype.name, shape)
    | _ => .error "the prediction's storage is not dense bytes or floats"
  | .integers xs => .ok (intBytes xs, "I64", toString xs.size)
  | .numbers f => .ok (floatBytes f, "F64", toString f.size)
  | other => .error s!"the prediction is not an array: {other}"

def readExact (path : String) (bytes : Nat) : IO ByteArray := do
  let b ← IO.FS.readBinFile path
  if b.size != bytes then
    throw <| IO.userError s!"{path} is {b.size} bytes, not {bytes}"
  return b

def fitPredict (algo : String) (X y Xt : NDArray) : IO (Value × String) := do
  match algo with
  | "kmeans" =>
    let m ← KMeans.new { nClusters := 3, init := "k-means++", nInit := 1, maxIter := 50, tol := 0.0001,
                         randomState := 7, metric := "euclidean", oversamplingFactor := 2.0,
                         numericMode := "identical", device := "cpu" }
    m.fit X
    let p ← m.predict Xt
    return (p, ← m.digest)
  | "random_forest" =>
    let m ← RandomForestClassifier.new { nEstimators := 8, criterion := "gini", maxDepth := 6,
                                         minSamplesSplit := 2, minSamplesLeaf := 1,
                                         minWeightFractionLeaf := 0.0, maxFeatures := "sqrt",
                                         minImpurityDecrease := 0.0, bootstrap := true, randomState := 11,
                                         ccpAlpha := 0.0, nBins := 128, numericMode := "identical",
                                         device := "cpu" }
    m.fit X y
    let p ← m.predictProba Xt
    return (p, ← m.digest)
  | "gradient_boosting" =>
    let m ← GradientBoostingClassifier.new { nEstimators := 16, maxDepth := 4, learningRate := 0.1,
                                             l2LeafReg := 3.0, borderCount := 32, randomState := 5,
                                             bootstrapType := "Bernoulli", subsample := 0.8,
                                             leafEstimationMethod := "Newton", leafEstimationIterations := 1,
                                             growPolicy := "SymmetricTree", boostingType := "Plain",
                                             scoreFunction := "Cosine", randomStrength := 1.0,
                                             minDataInLeaf := 1, featureBorderType := "GreedyLogSum",
                                             nanMode := "Min", featureFraction := 1.0,
                                             boostFromAverage := false, numericMode := "identical",
                                             device := "cpu" }
    m.fit X y
    let p ← m.predictProba Xt
    return (p, ← m.digest)
  | "mlp" =>
    let m ← MLPClassifier.new { hiddenLayerSizes := 16, activation := "relu", solver := "adam", alpha := 0.0001,
                                batchSize := 32, learningRate := "constant", learningRateInit := 0.001,
                                maxIter := 20, shuffle := true, randomState := 3, tol := 0.0001, beta1 := 0.9,
                                beta2 := 0.999, epsilon := 1e-8, nIterNoChange := 10,
                                numericMode := "identical", device := "cpu" }
    m.fit X y
    let p ← m.predictProba Xt
    return (p, ← m.digest)
  | other => throw <| IO.userError s!"unknown algorithm {other}"

def run (args : List String) : IO Unit := do
  let [algo, inDir, outDir, a, b, c] := args
    | throw <| IO.userError "usage: xlang_paper <algo> <inputs_dir> <out_dir> <n_train> <n_test> <features>"
  let some nTrain := a.toNat? | throw <| IO.userError s!"{a} is not a count"
  let some nTest := b.toNat? | throw <| IO.userError s!"{b} is not a count"
  let some d := c.toNat? | throw <| IO.userError s!"{c} is not a count"
  -- the files' own bytes, little-endian (the host's order: the entry script checks), row-major as NDArray is
  let X := NDArray.ofBytes (← readExact (inDir ++ "/X_train.f32") (nTrain * d * 4)) .f32 #[nTrain, d]
  let y := NDArray.ofBytes (← readExact (inDir ++ "/y_train.i32") (nTrain * 4)) .i32 #[nTrain]
  let Xt := NDArray.ofBytes (← readExact (inDir ++ "/X_test.f32") (nTest * d * 4)) .f32 #[nTest, d]
  let (pred, digest) ← fitPredict algo X y Xt
  match answerBytes pred with
  | .error why => throw <| IO.userError why
  | .ok (bytes, dtype, shape) =>
    IO.FS.writeBinFile (outDir ++ "/" ++ algo ++ ".pred") bytes
    IO.FS.writeFile (outDir ++ "/" ++ algo ++ ".meta") s!"dtype={dtype}\nshape={shape}\n"
    IO.FS.writeFile (outDir ++ "/" ++ algo ++ ".state") digest
    IO.FS.writeFile (outDir ++ "/" ++ algo ++ ".settings") (settingsOf algo)
    IO.println s!"XLANG_PAPER lean {algo}: state {digest}, {dtype} {shape}"

def main (args : List String) : IO UInt32 := do
  try
    run args
    return 0
  catch e =>
    IO.println s!"XLANG_PAPER error: {e}"
    return 1

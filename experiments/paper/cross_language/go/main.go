// SPDX-License-Identifier: Apache-2.0

// The paper's cross-language experiment, the Go program (experiments/paper/cross_language/README.md), through the Go
// adapter (go/mojolearn). It only calls: one estimator with the experiment's settings, fit on the input files (the
// int32 labels as a Vector, a 1-D y), predict or predict_proba in the element type the adapter's method gives, and the
// fitted-state digest (Model.IdentityDigest). Built by the entry script in a fresh module whose go.mod replaces
// github.com/mojolearn/mojolearn/go/mojolearn by the checkout's go/mojolearn.
//
//	xlang_paper <kmeans|random_forest|gradient_boosting|mlp> <inputs_dir> <out_dir> <n_train> <n_test> <features>
//
// Writes <out_dir>/<algo>.state, .pred (row-major bytes), .meta (dtype and shape), .settings; exit 1 with an
// "XLANG_PAPER error:" line on any error.
package main

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"strconv"

	ml "github.com/mojolearn/mojolearn/go/mojolearn"
)

const (
	kmeansSettings = "KMeans n_clusters=3 init=k-means++ n_init=1 max_iter=50 tol=0.0001 random_state=7 metric=euclidean " +
		"oversampling_factor=2.0 numeric_mode=identical device=cpu | fit(X_train) | predict(X_test)"
	forestSettings = "RandomForestClassifier n_estimators=8 criterion=gini max_depth=6 min_samples_split=2 min_samples_leaf=1 " +
		"min_weight_fraction_leaf=0.0 max_features=sqrt min_impurity_decrease=0.0 bootstrap=True random_state=11 " +
		"ccp_alpha=0.0 n_bins=128 numeric_mode=identical device=cpu | fit(X_train, y_train) | predict_proba(X_test)"
	boostingSettings = "GradientBoostingClassifier n_estimators=16 max_depth=4 learning_rate=0.1 l2_leaf_reg=3.0 border_count=32 " +
		"random_state=5 bootstrap_type=Bernoulli subsample=0.8 leaf_estimation_method=Newton leaf_estimation_iterations=1 " +
		"grow_policy=SymmetricTree boosting_type=Plain score_function=Cosine random_strength=1.0 min_data_in_leaf=1 " +
		"feature_border_type=GreedyLogSum nan_mode=Min feature_fraction=1.0 boost_from_average=False " +
		"numeric_mode=identical device=cpu | fit(X_train, y_train) | predict_proba(X_test)"
	mlpSettings = "MLPClassifier hidden_layer_sizes=16 activation=relu solver=adam alpha=0.0001 batch_size=32 " +
		"learning_rate=constant learning_rate_init=0.001 max_iter=20 shuffle=True random_state=3 tol=0.0001 beta_1=0.9 " +
		"beta_2=0.999 epsilon=1e-08 n_iter_no_change=10 numeric_mode=identical device=cpu | fit(X_train, y_train) | " +
		"predict_proba(X_test)"
)

func fail(err error) {
	fmt.Println("XLANG_PAPER error:", err)
	os.Exit(1)
}

func check(err error) {
	if err != nil {
		fail(err)
	}
}

// readFile reads count little-endian elements of T (the host is little-endian; the entry script checks).
func readFile[T int32 | float32](path string, count int) []T {
	raw, err := os.ReadFile(path)
	check(err)
	v := make([]T, count)
	if len(raw) != count*4 {
		fail(fmt.Errorf("%s is %d bytes, not %d", path, len(raw), count*4))
	}
	check(binary.Read(bytes.NewReader(raw), binary.LittleEndian, v))
	return v
}

func writeFile(path string, data []byte) {
	check(os.WriteFile(path, data, 0o644))
}

// writeResult writes the prediction's elements as they are, little-endian, row-major (Matrix.Data's order), with the
// dtype of the element type the adapter returned.
func writeResult[T int32 | int64 | float32 | float64](out, algo string, m *ml.Matrix[T], digest, settings string) {
	dtype := map[string]string{"int32": "I32", "int64": "I64", "float32": "F32", "float64": "F64"}[fmt.Sprintf("%T", *new(T))]
	var buf bytes.Buffer
	check(binary.Write(&buf, binary.LittleEndian, m.Data))
	writeFile(filepath.Join(out, algo+".pred"), buf.Bytes())
	writeFile(filepath.Join(out, algo+".meta"), []byte(fmt.Sprintf("dtype=%s\nshape=%dx%d\n", dtype, m.Rows, m.Cols)))
	writeFile(filepath.Join(out, algo+".state"), []byte(digest))
	writeFile(filepath.Join(out, algo+".settings"), []byte(settings))
	fmt.Printf("XLANG_PAPER go %s: state %s, %s %dx%d\n", algo, digest, dtype, m.Rows, m.Cols)
}

func atoi(s string) int {
	n, err := strconv.Atoi(s)
	check(err)
	return n
}

func main() {
	if len(os.Args) != 7 {
		fail(fmt.Errorf("usage: xlang_paper <algo> <inputs_dir> <out_dir> <n_train> <n_test> <features>"))
	}
	algo, in, out := os.Args[1], os.Args[2], os.Args[3]
	nTrain, nTest, d := atoi(os.Args[4]), atoi(os.Args[5]), atoi(os.Args[6])
	x := ml.NewMatrix[float32](nTrain, d)
	copy(x.Data, readFile[float32](filepath.Join(in, "X_train.f32"), nTrain*d))
	y := ml.Vector(readFile[int32](filepath.Join(in, "y_train.i32"), nTrain))
	xt := ml.NewMatrix[float32](nTest, d)
	copy(xt.Data, readFile[float32](filepath.Join(in, "X_test.f32"), nTest*d))

	switch algo {
	case "kmeans":
		m, err := ml.NewKMeans(ml.KMeansParams{
			NClusters: ml.Some(3), Init: ml.Some(ml.Str("k-means++")), NInit: ml.Some(1), MaxIter: ml.Some(50),
			Tol: ml.Some(0.0001), RandomState: ml.Some(7), Metric: ml.Some("euclidean"),
			OversamplingFactor: ml.Some(2.0), NumericMode: ml.Some("identical"), Device: ml.Some("cpu"),
		})
		check(err)
		check(m.Fit(x))
		p, err := m.Predict(xt)
		check(err)
		digest, err := m.IdentityDigest()
		check(err)
		writeResult(out, algo, p, digest, kmeansSettings)
		check(m.Release())
	case "random_forest":
		m, err := ml.NewRandomForestClassifier(ml.RandomForestClassifierParams{
			NEstimators: ml.Some(8), Criterion: ml.Some("gini"), MaxDepth: ml.Some(6), MinSamplesSplit: ml.Some(2),
			MinSamplesLeaf: ml.Some(1), MinWeightFractionLeaf: ml.Some(0.0), MaxFeatures: ml.Some(ml.Str("sqrt")),
			MinImpurityDecrease: ml.Some(0.0), Bootstrap: ml.Some(true), RandomState: ml.Some(11),
			CcpAlpha: ml.Some(0.0), NBins: ml.Some(128), NumericMode: ml.Some("identical"), Device: ml.Some("cpu"),
		})
		check(err)
		check(m.Fit(x, y))
		p, err := m.PredictProba(xt)
		check(err)
		digest, err := m.IdentityDigest()
		check(err)
		writeResult(out, algo, p, digest, forestSettings)
		check(m.Release())
	case "gradient_boosting":
		m, err := ml.NewGradientBoostingClassifier(ml.GradientBoostingClassifierParams{
			NEstimators: ml.Some(16), MaxDepth: ml.Some(4), LearningRate: ml.Some(0.1), L2LeafReg: ml.Some(3.0),
			BorderCount: ml.Some(32), RandomState: ml.Some(5), BootstrapType: ml.Some("Bernoulli"),
			Subsample: ml.Some(0.8), LeafEstimationMethod: ml.Some("Newton"), LeafEstimationIterations: ml.Some(1),
			GrowPolicy: ml.Some("SymmetricTree"), BoostingType: ml.Some("Plain"), ScoreFunction: ml.Some("Cosine"),
			RandomStrength: ml.Some(1.0), MinDataInLeaf: ml.Some(1), FeatureBorderType: ml.Some("GreedyLogSum"),
			NanMode: ml.Some("Min"), FeatureFraction: ml.Some(1.0), BoostFromAverage: ml.Some(false),
			NumericMode: ml.Some("identical"), Device: ml.Some("cpu"),
		})
		check(err)
		check(m.Fit(x, y))
		p, err := m.PredictProba(xt)
		check(err)
		digest, err := m.IdentityDigest()
		check(err)
		writeResult(out, algo, p, digest, boostingSettings)
		check(m.Release())
	case "mlp":
		m, err := ml.NewMLPClassifier(ml.MLPClassifierParams{
			HiddenLayerSizes: ml.Some(ml.Int(16)), Activation: ml.Some("relu"), Solver: ml.Some("adam"),
			Alpha: ml.Some(0.0001), BatchSize: ml.Some(ml.Int(32)), LearningRate: ml.Some("constant"),
			LearningRateInit: ml.Some(0.001), MaxIter: ml.Some(20), Shuffle: ml.Some(true), RandomState: ml.Some(3),
			Tol: ml.Some(0.0001), Beta1: ml.Some(0.9), Beta2: ml.Some(0.999), Epsilon: ml.Some(1e-08),
			NIterNoChange: ml.Some(10), NumericMode: ml.Some("identical"), Device: ml.Some("cpu"),
		})
		check(err)
		check(m.Fit(x, y))
		p, err := m.PredictProba(xt)
		check(err)
		digest, err := m.IdentityDigest()
		check(err)
		writeResult(out, algo, p, digest, mlpSettings)
		check(m.Release())
	default:
		fail(fmt.Errorf("unknown algorithm %s", algo))
	}
}

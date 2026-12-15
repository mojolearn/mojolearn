// SPDX-License-Identifier: Apache-2.0
//
// The paper's cross-language experiment, the Rust program (experiments/paper/cross_language/README.md), through the
// Rust adapter (rust/mojolearn). It only calls: one estimator with the experiment's settings (its builder), fit on the
// input files (the int32 labels as a slice, a 1-D y), predict or predict_proba in the element type the adapter's method
// gives, and the fitted-state digest (`digest`). Built by the entry script as src/main.rs of a fresh Cargo project that
// depends on the checkout's rust/mojolearn by path.
//
//     xlang_paper <kmeans|random_forest|gradient_boosting|mlp> <inputs_dir> <out_dir> <n_train> <n_test> <features>
//
// Writes <out_dir>/<algo>.state, .pred (row-major bytes), .meta (dtype and shape), .settings; exit 1 with an
// "XLANG_PAPER error:" line on any error.
use mojolearn::{
    GradientBoostingClassifier, KMeans, MLPClassifier, Matrix, MatrixView, RandomForestClassifier, Value,
};

const KMEANS_SETTINGS: &str = "KMeans n_clusters=3 init=k-means++ n_init=1 max_iter=50 tol=0.0001 random_state=7 \
metric=euclidean oversampling_factor=2.0 numeric_mode=identical device=cpu | fit(X_train) | predict(X_test)";
const FOREST_SETTINGS: &str = "RandomForestClassifier n_estimators=8 criterion=gini max_depth=6 min_samples_split=2 \
min_samples_leaf=1 min_weight_fraction_leaf=0.0 max_features=sqrt min_impurity_decrease=0.0 bootstrap=True \
random_state=11 ccp_alpha=0.0 n_bins=128 numeric_mode=identical device=cpu | fit(X_train, y_train) | \
predict_proba(X_test)";
const BOOSTING_SETTINGS: &str = "GradientBoostingClassifier n_estimators=16 max_depth=4 learning_rate=0.1 \
l2_leaf_reg=3.0 border_count=32 random_state=5 bootstrap_type=Bernoulli subsample=0.8 leaf_estimation_method=Newton \
leaf_estimation_iterations=1 grow_policy=SymmetricTree boosting_type=Plain score_function=Cosine random_strength=1.0 \
min_data_in_leaf=1 feature_border_type=GreedyLogSum nan_mode=Min feature_fraction=1.0 boost_from_average=False \
numeric_mode=identical device=cpu | fit(X_train, y_train) | predict_proba(X_test)";
const MLP_SETTINGS: &str = "MLPClassifier hidden_layer_sizes=16 activation=relu solver=adam alpha=0.0001 \
batch_size=32 learning_rate=constant learning_rate_init=0.001 max_iter=20 shuffle=True random_state=3 tol=0.0001 \
beta_1=0.9 beta_2=0.999 epsilon=1e-08 n_iter_no_change=10 numeric_mode=identical device=cpu | fit(X_train, y_train) | \
predict_proba(X_test)";

/// An element written as it is, little-endian, with its dtype's name.
trait Word: mojolearn::Element {
    const NAME: &'static str;
    fn put(&self, out: &mut Vec<u8>);
}
impl Word for i32 {
    const NAME: &'static str = "I32";
    fn put(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}
impl Word for f32 {
    const NAME: &'static str = "F32";
    fn put(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}
impl Word for f64 {
    const NAME: &'static str = "F64";
    fn put(&self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
}

fn read_words(path: &str, count: usize) -> Result<Vec<[u8; 4]>, String> {
    let raw = std::fs::read(path).map_err(|e| format!("cannot read {path}: {e}"))?;
    if raw.len() != count * 4 {
        return Err(format!("{path} is {} bytes, not {}", raw.len(), count * 4));
    }
    Ok(raw.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect())
}

fn write(path: String, data: &[u8]) -> Result<(), String> {
    std::fs::write(&path, data).map_err(|e| format!("cannot write {path}: {e}"))
}

fn write_result<T: Word>(out: &str, algo: &str, pred: &Matrix<T>, digest: &str, settings: &str) -> Result<(), String> {
    let mut bytes = Vec::with_capacity(pred.as_slice().len() * 8);
    for v in pred.as_slice() {
        v.put(&mut bytes);
    }
    write(format!("{out}/{algo}.pred"), &bytes)?;
    write(format!("{out}/{algo}.meta"), format!("dtype={}\nshape={}x{}\n", T::NAME, pred.rows(), pred.cols()).as_bytes())?;
    write(format!("{out}/{algo}.state"), digest.as_bytes())?;
    write(format!("{out}/{algo}.settings"), settings.as_bytes())?;
    println!("XLANG_PAPER rust {algo}: state {digest}, {} {}x{}", T::NAME, pred.rows(), pred.cols());
    Ok(())
}

fn ml(e: mojolearn::Error) -> String {
    e.text().to_string()
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 7 {
        return Err("usage: xlang_paper <algo> <inputs_dir> <out_dir> <n_train> <n_test> <features>".into());
    }
    let (algo, input, out) = (args[1].as_str(), args[2].as_str(), args[3].as_str());
    let num = |s: &str| s.parse::<usize>().map_err(|e| format!("{s}: {e}"));
    let (n_train, n_test, d) = (num(&args[4])?, num(&args[5])?, num(&args[6])?);
    // the host is little-endian (the entry script checks): each 4-byte word is the value's bytes
    let x_train: Vec<f32> = read_words(&format!("{input}/X_train.f32"), n_train * d)?.into_iter().map(f32::from_le_bytes).collect();
    let y_train: Vec<i32> = read_words(&format!("{input}/y_train.i32"), n_train)?.into_iter().map(i32::from_le_bytes).collect();
    let x_test: Vec<f32> = read_words(&format!("{input}/X_test.f32"), n_test * d)?.into_iter().map(f32::from_le_bytes).collect();
    let x = MatrixView::new(&x_train, n_train, d).map_err(ml)?;
    let xt = MatrixView::new(&x_test, n_test, d).map_err(ml)?;
    let y: &[i32] = &y_train;

    match algo {
        "kmeans" => {
            let mut m = KMeans::builder()
                .n_clusters(3)
                .init(Value::Text("k-means++".to_owned()))
                .n_init(1)
                .max_iter(50)
                .tol(0.0001)
                .random_state(7)
                .metric("euclidean")
                .oversampling_factor(2.0)
                .numeric_mode(Some("identical"))
                .device(Some("cpu"))
                .build()
                .map_err(ml)?;
            m.fit(x).map_err(ml)?;
            let p = m.predict(xt).map_err(ml)?;
            write_result(out, algo, &p, &m.digest().map_err(ml)?, KMEANS_SETTINGS)
        }
        "random_forest" => {
            let mut m = RandomForestClassifier::builder()
                .n_estimators(8)
                .criterion("gini")
                .max_depth(Some(6))
                .min_samples_split(2)
                .min_samples_leaf(1)
                .min_weight_fraction_leaf(0.0)
                .max_features(Value::Text("sqrt".to_owned()))
                .min_impurity_decrease(0.0)
                .bootstrap(true)
                .random_state(Some(11))
                .ccp_alpha(0.0)
                .n_bins(128)
                .numeric_mode(Some("identical"))
                .device(Some("cpu"))
                .build()
                .map_err(ml)?;
            m.fit(x, y).map_err(ml)?;
            let p = m.predict_proba(xt).map_err(ml)?;
            write_result(out, algo, &p, &m.digest().map_err(ml)?, FOREST_SETTINGS)
        }
        "gradient_boosting" => {
            let mut m = GradientBoostingClassifier::builder()
                .n_estimators(Some(16))
                .max_depth(Some(4))
                .learning_rate(Some(0.1))
                .l2_leaf_reg(Some(3.0))
                .border_count(32)
                .random_state(5)
                .bootstrap_type(Some("Bernoulli"))
                .subsample(Some(0.8))
                .leaf_estimation_method(Some("Newton"))
                .leaf_estimation_iterations(Some(1))
                .grow_policy(Some("SymmetricTree"))
                .boosting_type(Some("Plain"))
                .score_function(Some("Cosine"))
                .random_strength(Some(1.0))
                .min_data_in_leaf(1)
                .feature_border_type("GreedyLogSum")
                .nan_mode("Min")
                .feature_fraction(1.0)
                .boost_from_average(Some(false))
                .numeric_mode(Some("identical"))
                .device(Some("cpu"))
                .build()
                .map_err(ml)?;
            m.fit(x, y).map_err(ml)?;
            let p = m.predict_proba(xt).map_err(ml)?;
            write_result(out, algo, &p, &m.digest().map_err(ml)?, BOOSTING_SETTINGS)
        }
        "mlp" => {
            let mut m = MLPClassifier::builder()
                .hidden_layer_sizes(Value::Int(16))
                .activation("relu")
                .solver("adam")
                .alpha(0.0001)
                .batch_size(Value::Int(32))
                .learning_rate("constant")
                .learning_rate_init(0.001)
                .max_iter(20)
                .shuffle(true)
                .random_state(Some(3))
                .tol(0.0001)
                .beta_1(0.9)
                .beta_2(0.999)
                .epsilon(1e-08)
                .n_iter_no_change(10)
                .numeric_mode(Some("identical"))
                .device(Some("cpu"))
                .build()
                .map_err(ml)?;
            m.fit(x, y).map_err(ml)?;
            let p = m.predict_proba(xt).map_err(ml)?;
            write_result(out, algo, &p, &m.digest().map_err(ml)?, MLP_SETTINGS)
        }
        other => Err(format!("unknown algorithm {other}")),
    }
}

fn main() {
    if let Err(e) = run() {
        println!("XLANG_PAPER error: {e}");
        std::process::exit(1);
    }
}

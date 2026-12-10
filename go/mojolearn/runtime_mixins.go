// SPDX-License-Identifier: Apache-2.0

// THE MIXINS (lane g1-size2, 2026-12-09; Andrew: "Rust, Go and C++ should drop to about a third of their size":
// compile time for users is the real cost). A method or fitted-attribute accessor that many generated estimators share
// with the same signature (Fit, Predict, Transform, Score, Clone, NFeaturesIn, ...) is written ONCE here, on a small
// generic struct; each generated estimator struct EMBEDS the ones it has, and Go promotes their methods, so
// km.Predict(x) is what it was and godoc lists the method on the type. A method mixin holds the model and the
// method's data (the generated methodInfo), set once by the type's bind (estimators_generated.go): a call reads two
// fields and makes the same one runtime call the generated method made, nothing more. Only the methods and accessors
// particular to one estimator stay generated. (Deleted with them, per estimator: base, Clone, SetParams, and each
// mixin method's doc, signature and body.)
//
// The method docs below are the shared form; a class's own notes (the *Table X, its keyword struct) are on its type.

package mojolearn

// cloner is Clone, scikit-learn's clone, of the generated type E.
type cloner[E any] struct{ m *Model }

// Clone returns scikit-learn's clone of the model: a new unfitted model of the same class and parameters, which the
// caller owns.
func (c cloner[E]) Clone() (*E, error) {
	m, err := c.m.clone()
	if err != nil {
		return nil, err
	}
	m.info = c.m.info
	e, _ := any(m.info.wrap(m)).(*E) // through any: *E (a pointer to a type parameter) is not known to implement Estimator
	return e, nil
}

// ---- fits ------------------------------------------------------------------------------------------------------

// fitX is a Fit on X (Python's y ignored or absent).
type fitX struct {
	m  *Model
	md *methodInfo
}

// Fit fits the model on X (a second call refits it), the Python method fit. SampleWeight gives one weight per row
// where the method takes sample_weight; the keywords are Args(<Type>FitArgs{...}) (Arg(name, v) gives one by name).
func (f fitX) Fit(x Array, opts ...CallOption) error {
	_, err := f.m.fit(f.md, x, nil, opts)
	return err
}

// fitXY is a Fit on X and y.
type fitXY struct {
	m  *Model
	md *methodInfo
}

// Fit fits the model on X and y (a second call refits it), the Python method fit. y holds the targets, or the class
// labels of a classifier (numbers of any of the four element types, or Labels: the core encodes them and keeps
// classes_). SampleWeight gives one weight per row where the method takes sample_weight; the keywords are
// Args(<Type>FitArgs{...}) (Arg(name, v) gives one by name).
func (f fitXY) Fit(x, y Array, opts ...CallOption) error {
	_, err := f.m.fit(f.md, x, y, opts)
	return err
}

// fitY is a Fit on y alone (a forecaster's series, a label transformer's labels).
type fitY struct {
	m  *Model
	md *methodInfo
}

// Fit fits the model on y (a second call refits it), the Python method fit; the keywords are Args(<Type>FitArgs{...})
// (Arg(name, v) gives one by name).
func (f fitY) Fit(y Array, opts ...CallOption) error {
	_, err := f.m.fit(f.md, nil, y, opts)
	return err
}

// partialFitX is a PartialFit on X.
type partialFitX struct {
	m  *Model
	md *methodInfo
}

// PartialFit updates the model with one more batch X, the Python method partial_fit.
func (f partialFitX) PartialFit(x Array, opts ...CallOption) error {
	_, err := f.m.fit(f.md, x, nil, opts)
	return err
}

// partialFitXY is a PartialFit on X and y.
type partialFitXY struct {
	m  *Model
	md *methodInfo
}

// PartialFit updates the model with one more batch X, y, the Python method partial_fit. Classes gives every class at
// the first call (Python's classes=) where the method takes it.
func (f partialFitXY) PartialFit(x, y Array, opts ...CallOption) error {
	_, err := f.m.fit(f.md, x, y, opts)
	return err
}

// fitTransformerX is a FitTransform on X answering R.
type fitTransformerX[R any] struct {
	m  *Model
	md *methodInfo
}

// FitTransform fits the model on X and returns the output of transform for its rows, in the same call (the Python
// method fit_transform).
func (f fitTransformerX[R]) FitTransform(x Array, opts ...CallOption) (R, error) {
	return answerAs[R](f.m.fit(f.md, x, nil, opts))
}

// fitTransformerXY is a FitTransform on X and y answering R.
type fitTransformerXY[R any] struct {
	m  *Model
	md *methodInfo
}

// FitTransform fits the model on X and y and returns the output of transform for its rows, in the same call (the
// Python method fit_transform).
func (f fitTransformerXY[R]) FitTransform(x, y Array, opts ...CallOption) (R, error) {
	return answerAs[R](f.m.fit(f.md, x, y, opts))
}

// fitPredictorX is a FitPredict on X answering R.
type fitPredictorX[R any] struct {
	m  *Model
	md *methodInfo
}

// FitPredict fits the model on X and returns the output of predict for its rows, in the same call (the Python method
// fit_predict).
func (f fitPredictorX[R]) FitPredict(x Array, opts ...CallOption) (R, error) {
	return answerAs[R](f.m.fit(f.md, x, nil, opts))
}

// fitPredictorXY is a FitPredict on X and y answering R.
type fitPredictorXY[R any] struct {
	m  *Model
	md *methodInfo
}

// FitPredict fits the model on X and y and returns the output of predict for its rows, in the same call (the Python
// method fit_predict).
func (f fitPredictorXY[R]) FitPredict(x, y Array, opts ...CallOption) (R, error) {
	return answerAs[R](f.m.fit(f.md, x, y, opts))
}

// ---- the methods on X ------------------------------------------------------------------------------------------

// predictor is a Predict on X answering R.
type predictor[R any] struct {
	m  *Model
	md *methodInfo
}

// Predict returns the Python method predict's output on X, one row per row of X.
func (p predictor[R]) Predict(x Array, opts ...CallOption) (R, error) {
	return answerAs[R](p.m.call(p.md, x, nil, opts))
}

// probaPredictor is a PredictProba on X answering R.
type probaPredictor[R any] struct {
	m  *Model
	md *methodInfo
}

// PredictProba returns the Python method predict_proba's output on X, one row per row of X.
func (p probaPredictor[R]) PredictProba(x Array, opts ...CallOption) (R, error) {
	return answerAs[R](p.m.call(p.md, x, nil, opts))
}

// logProbaPredictor is a PredictLogProba on X answering R.
type logProbaPredictor[R any] struct {
	m  *Model
	md *methodInfo
}

// PredictLogProba returns the Python method predict_log_proba's output on X, one row per row of X.
func (p logProbaPredictor[R]) PredictLogProba(x Array, opts ...CallOption) (R, error) {
	return answerAs[R](p.m.call(p.md, x, nil, opts))
}

// decider is a DecisionFunction on X answering R.
type decider[R any] struct {
	m  *Model
	md *methodInfo
}

// DecisionFunction returns the Python method decision_function's output on X, one row per row of X.
func (p decider[R]) DecisionFunction(x Array, opts ...CallOption) (R, error) {
	return answerAs[R](p.m.call(p.md, x, nil, opts))
}

// transformer is a Transform on X answering R.
type transformer[R any] struct {
	m  *Model
	md *methodInfo
}

// Transform returns the Python method transform's output on X, one row per row of X.
func (p transformer[R]) Transform(x Array, opts ...CallOption) (R, error) {
	return answerAs[R](p.m.call(p.md, x, nil, opts))
}

// inverseTransformer is an InverseTransform on X answering R.
type inverseTransformer[R any] struct {
	m  *Model
	md *methodInfo
}

// InverseTransform returns the Python method inverse_transform's output on X, one row per row of X.
func (p inverseTransformer[R]) InverseTransform(x Array, opts ...CallOption) (R, error) {
	return answerAs[R](p.m.call(p.md, x, nil, opts))
}

// sampleScorer is a ScoreSamples on X answering R.
type sampleScorer[R any] struct {
	m  *Model
	md *methodInfo
}

// ScoreSamples returns the Python method score_samples' output on X, one row per row of X.
func (p sampleScorer[R]) ScoreSamples(x Array, opts ...CallOption) (R, error) {
	return answerAs[R](p.m.call(p.md, x, nil, opts))
}

// scorerX is a Score on X.
type scorerX struct {
	m  *Model
	md *methodInfo
}

// Score returns the Python method score on X: one number. SampleWeight gives one weight per row where the method
// takes sample_weight.
func (s scorerX) Score(x Array, opts ...CallOption) (float64, error) {
	return s.m.score(s.md, x, nil, opts)
}

// scorerXY is a Score on X and y.
type scorerXY struct {
	m  *Model
	md *methodInfo
}

// Score returns the Python method score on X and y: one number. SampleWeight gives one weight per row where the
// method takes sample_weight.
func (s scorerXY) Score(x, y Array, opts ...CallOption) (float64, error) {
	return s.m.score(s.md, x, y, opts)
}

// namer is GetFeatureNamesOut.
type namer struct {
	m  *Model
	md *methodInfo
}

// GetFeatureNamesOut returns the Python method get_feature_names_out: the output feature names, as the core answers
// them from the fitted shape. Its keyword: Args(<Type>GetFeatureNamesOutArgs{InputFeatures: Some([]string{...})}), or
// Arg("input_features", []string{...}).
func (n namer) GetFeatureNamesOut(opts ...CallOption) (Labels, error) {
	return n.m.names(n.md, opts)
}

// ---- the fitted attributes many estimators share (by name and form) ---------------------------------------------

// nFeaturesInScalar is NFeaturesIn.
type nFeaturesInScalar[T Number] struct{ m *Model }

// NFeaturesIn returns the fitted attribute n_features_in_: the number of features seen during fit.
func (a nFeaturesInScalar[T]) NFeaturesIn() (T, error) {
	return attributeScalar[T](a.m, "n_features_in_")
}

// nIterScalar is NIter, one number.
type nIterScalar[T Number] struct{ m *Model }

// NIter returns the fitted attribute n_iter_: the number of iterations the fit ran.
func (a nIterScalar[T]) NIter() (T, error) { return attributeScalar[T](a.m, "n_iter_") }

// nIterVector is NIter, one number per target or class.
type nIterVector[T Number] struct{ m *Model }

// NIter returns the fitted attribute n_iter_: the number of iterations the fit ran, one per target or class.
func (a nIterVector[T]) NIter() ([]T, error) { return attributeVector[T](a.m, "n_iter_") }

// classesAttr is Classes.
type classesAttr struct{ m *Model }

// Classes returns the fitted attribute classes_: the class labels the fit saw, in the form of the labels it took
// (Labels for a fit on text).
func (a classesAttr) Classes() (Array, error) { return a.m.Attribute("classes_") }

// fitLoopAttr is FitLoop.
type fitLoopAttr struct{ m *Model }

// FitLoop returns the fitted attribute fit_loop_: the number of iterations the last fit ran and the time in
// milliseconds its iteration loop took. Python's tuple as the core nests it: Items (the items in their types).
func (a fitLoopAttr) FitLoop() (Output, error) { return attributeNested(a.m, "fit_loop_") }

// coefVector is Coef, one coefficient per feature.
type coefVector[T Number] struct{ m *Model }

// Coef returns the fitted attribute coef_: the coefficients.
func (a coefVector[T]) Coef() ([]T, error) { return attributeVector[T](a.m, "coef_") }

// coefMatrix is Coef, one row per target or class.
type coefMatrix[T Number] struct{ m *Model }

// Coef returns the fitted attribute coef_: the coefficients, one row per target or class.
func (a coefMatrix[T]) Coef() (*Matrix[T], error) { return attributeAs[T](a.m, "coef_") }

// interceptScalar is Intercept, one number.
type interceptScalar[T Number] struct{ m *Model }

// Intercept returns the fitted attribute intercept_: the intercept.
func (a interceptScalar[T]) Intercept() (T, error) {
	return attributeScalar[T](a.m, "intercept_")
}

// interceptVector is Intercept, one per target or class.
type interceptVector[T Number] struct{ m *Model }

// Intercept returns the fitted attribute intercept_: the intercepts, one per target or class.
func (a interceptVector[T]) Intercept() ([]T, error) {
	return attributeVector[T](a.m, "intercept_")
}

// labelsVector is Labels.
type labelsVector[T Number] struct{ m *Model }

// Labels returns the fitted attribute labels_: the cluster (or label) of each training row, as the core computes it.
func (a labelsVector[T]) Labels() ([]T, error) { return attributeVector[T](a.m, "labels_") }

// componentsMatrix is Components.
type componentsMatrix[T Number] struct{ m *Model }

// Components returns the fitted attribute components_: the components, one row each.
func (a componentsMatrix[T]) Components() (*Matrix[T], error) {
	return attributeAs[T](a.m, "components_")
}

// alphaScalar is Alpha.
type alphaScalar[T Number] struct{ m *Model }

// Alpha returns the fitted attribute alpha_: the regularization strength the fit chose.
func (a alphaScalar[T]) Alpha() (T, error) { return attributeScalar[T](a.m, "alpha_") }

// meanVector is Mean.
type meanVector[T Number] struct{ m *Model }

// Mean returns the fitted attribute mean_: the per-feature means the fit saw.
func (a meanVector[T]) Mean() ([]T, error) { return attributeVector[T](a.m, "mean_") }

// nOutputsScalar is NOutputs.
type nOutputsScalar[T Number] struct{ m *Model }

// NOutputs returns the fitted attribute n_outputs_: the number of outputs (targets) the fit saw.
func (a nOutputsScalar[T]) NOutputs() (T, error) {
	return attributeScalar[T](a.m, "n_outputs_")
}

// nSamplesScalar is NSamples.
type nSamplesScalar[T Number] struct{ m *Model }

// NSamples returns the fitted attribute n_samples_: the number of samples the fit saw.
func (a nSamplesScalar[T]) NSamples() (T, error) {
	return attributeScalar[T](a.m, "n_samples_")
}

// nComponentsScalar is NComponents.
type nComponentsScalar[T Number] struct{ m *Model }

// NComponents returns the fitted attribute n_components_: the number of components the fit kept.
func (a nComponentsScalar[T]) NComponents() (T, error) {
	return attributeScalar[T](a.m, "n_components_")
}

// nClassesScalar is NClasses.
type nClassesScalar[T Number] struct{ m *Model }

// NClasses returns the fitted attribute n_classes_: the number of classes the fit saw.
func (a nClassesScalar[T]) NClasses() (T, error) {
	return attributeScalar[T](a.m, "n_classes_")
}

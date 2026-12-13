// SPDX-License-Identifier: Apache-2.0

// Replays the language-neutral conformance cases (THE ONE CASE FILE, src/capi/tests/conformance.cases, read once by
// conformance_cases_test.go's TestMain; lane thin-g1, Layer 3), as the R package's
// tests/testthat/test-conformance.R replays them: every estimator constructs with its defaults; one invalid value
// per estimator is refused with the core's exact text at the stage Python refuses it; an unknown fit keyword is
// refused in Python's words; numeric labels are the core's, and text labels (one packed TEXT y: classes_ in Python's
// str order, predict answering the labels, score on text); a target axis; the library's column, device and
// numeric_mode by its rule; the fitted digest; each function's inline cases (capi/tests/conformance.cases,
// replayed as capi/tests/function_smoke.c does). Every expected text comes from the JSON (the core's words).

package mojolearn

import (
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

var (
	posInf   = math.Inf(1)
	negInf   = math.Inf(-1)
	nanValue = math.NaN()
)

type conformanceFixture struct {
	name   string
	rows   int
	cols   int
	x      []float64
	y      []float64
	yCodes []int32
}

type conformanceRefusal struct {
	param string
	value Value
	stage string
	text  string
}

type conformanceDevice struct {
	param string
	stage string
	onCPU string
	onGPU string
	// cpuServed / gpuServed: the case file's "served" (dev-cpu, wave 6 decision 8): the other column's device is SERVED
	// on this column's library (device='cpu' on a GPU library is forwarded to the CPU library beside it), not refused
	cpuServed bool
	gpuServed bool
}

type conformanceMode struct {
	param  string
	stage  string
	onFast string
}

type conformanceCase struct {
	estimator      string
	fixture        string
	construct      []Option
	refusal        *conformanceRefusal
	unknownKeyword string
	labels         bool
	targets        int
	digest         bool
	device         *conformanceDevice
	mode           *conformanceMode
	fitForm        string
	gpuOnly        bool
	// fitKeywords: the case's conformance_fit keywords, passed on EVERY fit of it (OrderedRMSE's permutation,
	// NonlinearMixedEffects' AMT); beforeFit: the X-less, keyword-free stage run first, by its name (the entry's
	// before_fit_method: AutoARIMA's search; "" none), as capi/tests/capi_smoke.c case_fit_call runs it
	fitKeywords []CallOption
	beforeFit   string
}

type conformanceSkip struct {
	name   string
	reason string
}

type functionCase struct {
	path           string
	fn             *function
	skip           string
	requiredArrays int
	unknownKeyword string
	refusal        *conformanceRefusal
	// once: the entry's "twice" is false (a process-state function: set_numeric_profile answers the default it
	// replaces, activity_begin / _end start and read one record): its case is called once, never compared twice
	once  bool
	cases []functionInlineCase
	// verify: the record's verify values when they make no state and take no array (the core verify lane's succeeding
	// call: cheby1 / cheby2, mc_barrier / mc_american), the values a stated refusal is replayed with when no case
	// succeeds (cpp/tests/conformance.cpp's rule); nil: none
	verify *functionInlineCase
}

// refusalsLeftOK: the functions whose stated refusal no values reach (no succeeding case, no verify values without a
// made state, no refused case in the same words), as cpp/tests/conformance.cpp kRefusalsLeftOk: tokenizer_for and
// diffusion_pseudotime (their verify values make an estimator state), read_pairs, verify_compare, verify_challenge and
// exporters.onnx.write (they read or write files), single_cell_plan (no case). Any other LEFT one fails the run.
var refusalsLeftOK = map[string]bool{"lm_corpus.tokenizer_for": true, "manifold.diffusion_pseudotime": true,
	"adapters.medimage.read_pairs": true, "verify_compare": true, "verify_challenge": true,
	"adapters.single_cell.single_cell_plan": true, "exporters.onnx.write": true}

// functionInlineCase is one lane case of a function, inline in capi/tests/conformance.cases (lane P3-W1B):
// its named values, its arrays as data, its expected outputs and its refusal ("": the call succeeds).
type functionInlineCase struct {
	source  string
	values  []Option
	arrays  []fnArray
	expect  []functionExpect
	refusal string
	// lane r8-cpp-rust: the column the case is for ("" / "any": every column), as the C runner's case_skip reads it
	column string
}

// functionExpect is one expected output by name: its elements as float64 and a tolerance (0: the same bits); W2: an
// exact TEXT (hasText: compared with the field's first value, as function_smoke.c compares up to the first NUL), the
// field's dtype (-1: not compared; a scalar's is never compared) and its extents (nil: not compared).
type functionExpect struct {
	name      string
	values    []float64
	tolerance float64
	text      string
	hasText   bool
	dtype     DType
	shape     []int
	// lane mrun2-g1 (cases2: function_smoke.c's econtains): a substring the TEXT field must hold (its values' NULs read
	// as newlines); the expectation is then that alone
	contains    string
	hasContains bool
}

func fixtureOf(t *testing.T, name string) conformanceFixture {
	t.Helper()
	for _, f := range conformanceFixtures {
		if f.name == name {
			return f
		}
	}
	t.Fatalf("no conformance fixture %q", name)
	return conformanceFixture{}
}

// X is the fixture's X as a float64 Matrix (the core casts it once).
func (f conformanceFixture) X() *Matrix[float64] {
	return &Matrix[float64]{Rows: f.rows, Cols: f.cols, Data: f.x}
}

func infoOf(t *testing.T, name string) *estimatorInfo {
	t.Helper()
	for _, e := range estimatorInfos {
		if e.name == name {
			return e
		}
	}
	t.Fatalf("estimator %s has no generated data", name)
	return nil
}

// caseY is the y of a case's fit, as the R replay chooses it: class labels where the fit takes labels (the codes,
// numbers the core encodes), the targets where it takes y, none otherwise.
func caseY(info *estimatorInfo, fx conformanceFixture) Array {
	if info.fit == nil || !info.fit.takesY {
		return nil
	}
	if labelsFit(info) {
		return Vector(fx.yCodes)
	}
	return Vector(fx.y)
}

// labelsFit: the estimator's fit takes class labels, as the core's schema says (coreMethod; the runtime routes y as
// given, so the generated data no longer carries it)
func labelsFit(info *estimatorInfo) bool {
	md, err := coreMethod(info.name, info.fit.name)
	return err == nil && md.yLabels
}

// caseXY is the X and y of a case's fit, as capi/tests/capi_smoke.c `case_fit_of` makes them: the fixture's X and
// caseY; a fit without X (a label transformer: y alone; a forecaster: y as one row of the series) passes no X; the
// fit form "label_counts" (MultiLabelBinarizer's ragged input) passes X as one column of ones, each row's label
// count.
func caseXY(info *estimatorInfo, fx conformanceFixture, c conformanceCase) (Array, Array) {
	x, y := caseX(info, fx, c), caseY(info, fx)
	if c.fixture == "series_times" && info.fit != nil && !info.fit.noX && info.fit.takesY && !labelsFit(info) {
		// a forecaster taking its times beside the series (ProphetForecaster "X:given[o]", "y:F32[s,o]"; fixture
		// series_times) reads y SERIES-MAJOR, one series of `rows` observations (1 x rows), X the rows' times
		// (capi_smoke.c case_fit_of, lane SFIX-TS; lane r8-go-py, round 8: "ProphetForecaster: y and t lengths
		// differ": the y was rows x 1)
		y = &Matrix[float64]{Rows: 1, Cols: fx.rows, Data: fx.y}
	}
	if info.fit != nil && info.fit.noX {
		x = nil
		if info.fit.takesY && !labelsFit(info) {
			y = &Matrix[float64]{Rows: 1, Cols: fx.rows, Data: fx.y}
		}
	}
	switch c.fitForm {
	case "label_counts":
		ones := NewMatrix[float64](fx.rows, 1)
		for i := range ones.Data {
			ones.Data[i] = 1
		}
		x = ones
	case "y_column":
		// no X; y the fixture's float y, one value per row (KaplanMeierFitter's durations)
		x, y = nil, Vector(fx.y)
	case "y_pairs":
		// the fixture's X; y rows x 2, each row's (class code, float y) (RandomSurvivalForest's (event, time))
		pairs := NewMatrix[float64](fx.rows, 2)
		for i := 0; i < fx.rows; i++ {
			pairs.Data[2*i], pairs.Data[2*i+1] = float64(fx.yCodes[i]), fx.y[i]
		}
		y = pairs
	}
	return x, y
}

// caseX is the fixture's X as the case's fit takes it: a fit of rank-3 X (the core's MOJOLEARN_INPUT_X3: the recurrent
// estimators' [n,t,f], CSP / Xdawn's [n,c,t]) reads it as n sequences of cols steps of one feature, rows x cols x 1
// (capi_smoke.c case_fit_of's MOJOLEARN_X_STEPS(cols)); the "epochs" fit form as n epochs of one channel x cols
// samples (MOJOLEARN_X_STEPS(1)); any other fit the rows x cols matrix. Lane r8-go-py (round 8: 9 digest cases "X
// must be 3-D" / "X must have at least 3 dimensions", 3 label cases): was always the matrix, which the core reads as
// a plain matrix (steps 0).
func caseX(info *estimatorInfo, fx conformanceFixture, c conformanceCase) Array {
	if info.fit != nil {
		if md, err := coreMethod(info.name, info.fit.name); err == nil && md.x3 {
			if c.fitForm == "epochs" {
				return &Tensor[float64]{Extents: []int{fx.rows, 1, fx.cols}, Data: fx.x}
			}
			return &Tensor[float64]{Extents: []int{fx.rows, fx.cols, 1}, Data: fx.x}
		}
	}
	return fx.X()
}

// caseFit is every fit of a case (capi/tests/capi_smoke.c case_fit_call): first its X-less partial fit when it names
// one (beforeFit), then the fit with the case's conformance_fit keywords and `extra` (the unknown keyword).
func caseFit(m *Model, info *estimatorInfo, c conformanceCase, x, y Array, extra ...CallOption) error {
	if c.beforeFit != "" {
		// (lane last-g1: by its name through the dynamic call, which asks the core for the method's words; was a
		// methodInfo of op PARTIAL_FIT written here, the runner deciding what the stage is)
		if _, _, err := m.CallMethod(c.beforeFit, nil, nil); err != nil {
			return err
		}
	}
	opts := append(append([]CallOption(nil), c.fitKeywords...), extra...)
	md := info.fit
	if c.fitForm == "y_column" || c.fitForm == "y_pairs" {
		// these forms pass y as values, never as labels (case_fit_of sets classes 0)
		// (ABI 14: y goes as given, classes MOJOLEARN_CLASSES_GIVEN: the core routes it by the method's schema)
		md = &methodInfo{name: md.name, op: md.op, fitOutput: md.fitOutput, query: md.query, takesY: md.takesY,
			noX: md.noX}
	}
	if md.result {
		// a fit whose outputs are a RESULT (call_named op FIT): the generated method's own path
		_, err := m.callResult(md, x, y, opts)
		return err
	}
	_, err := m.fit(md, x, y, opts)
	return err
}

// gpuOnlyHere: the case's estimator has kernels on a GPU column only (IVFIndex) and the library is the CPU column:
// it constructs, and its fit is refused in words (the C runner's `case_gpu_only_here`); nothing after the fit runs.
func gpuOnlyHere(t *testing.T, c conformanceCase) bool {
	t.Helper()
	if !c.gpuOnly {
		return false
	}
	col, err := Column()
	if err != nil {
		t.Fatalf("Column: %v", err)
	}
	return col.Device == "cpu"
}

// expectGPUOnlyRefusal fits a GPU-only case on the CPU library and expects the core's refusal.
func expectGPUOnlyRefusal(t *testing.T, info *estimatorInfo, fx conformanceFixture, c conformanceCase) {
	t.Helper()
	m := mustModel(t, c.estimator, c.construct)
	x, y := caseXY(info, fx, c)
	if err := caseFit(m, info, c, x, y); err == nil {
		t.Errorf("%s fitted on the CPU library; its kernels are on a GPU column only", c.estimator)
	} else if _, ok := err.(*Error); !ok {
		t.Errorf("%s: want an *Error, got %T", c.estimator, err)
	}
}

// withParam is the case's construct values with key set to v (replacing a construct value of that key).
func withParam(construct []Option, key string, v Value) []Option {
	out := make([]Option, 0, len(construct)+1)
	for _, o := range construct {
		if o.key != key {
			out = append(out, o)
		}
	}
	return append(out, With(key, v))
}

// expectRefusal checks that err is an *Error whose text holds want and whose Kind is want's class word.
func expectRefusal(t *testing.T, err error, want string) {
	t.Helper()
	if err == nil {
		t.Errorf("want the refusal %q, got none", want)
		return
	}
	e, ok := err.(*Error)
	if !ok {
		t.Errorf("want an *Error, got %T: %v", err, err)
		return
	}
	if !strings.Contains(e.Text, want) {
		t.Errorf("want the refusal %q, got %q", want, e.Text)
	}
	if k := wantKind(want); k != "" && e.Kind != k {
		t.Errorf("want Kind %q, got %q (%s)", k, e.Kind, e.Text)
	}
}

// wantKind is the class word a case's expected refusal text starts with ("ValueError: ..."), "" when it starts with
// none (the test's expectation only: the runtime reads the core's kind, lane adopt-go-cpp B8).
func wantKind(text string) string {
	word, _, found := strings.Cut(text, ": ")
	if !found || word == "" || word[0] < 'A' || word[0] > 'Z' || strings.ContainsAny(word, " .,'\"()") {
		return ""
	}
	return word
}

func mustModel(t *testing.T, name string, opts []Option) *Model {
	t.Helper()
	m, err := newModel(name, opts)
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	t.Cleanup(func() {
		if err := m.Release(); err != nil {
			t.Errorf("%s: Close: %v", name, err)
		}
	})
	return m
}

// floats is an output's values as float64 (the tests compare labels whatever their dtype).
func floats(t *testing.T, a Array) []float64 {
	t.Helper()
	// every element type of the one dtype table (W2): complex as its (re, im) parts interleaved, bfloat16 and float16
	// as their values, bool as 0 / 1, as function_smoke.c reads a field into a float64 dst: the member runner's one
	// reader, fieldOf (was a second type switch here with realFloats / complexFloats / bf16Floats, deleted)
	f, ok := fieldOf(a)
	if !ok || f.none || f.isText {
		t.Fatalf("an output of type %T", a)
	}
	return f.values
}

// textLabels are a case's class codes as text labels: code 0 "Ä" (U+00C4), code 1 "b" (U+0062). Python sorts str by
// code point, so classes_ is ["b", "Ä"] (sorted(["Ä", "b"]) == ["b", "Ä"]): the core's order, not the codes'.
func textLabels(codes []int32) Labels {
	words := [2]string{"Ä", "b"}
	out := make(Labels, len(codes))
	for i, c := range codes {
		out[i] = words[c]
	}
	return out
}

func TestConformanceSchema(t *testing.T) {
	if conformanceSchemaHash != schemaHash {
		t.Fatalf("the conformance cases are of schema %d, the wrappers of %d: regenerate", conformanceSchemaHash,
			schemaHash)
	}
}

func TestConformanceConstructAndRefuse(t *testing.T) {
	for _, c := range conformanceCases {
		t.Run(c.estimator, func(t *testing.T) {
			conformanceCase(t, "E "+c.estimator) // (the one comparable unit, conformance_cases_test.go)
			info := infoOf(t, c.estimator)
			fx := fixtureOf(t, c.fixture)
			mustModel(t, c.estimator, c.construct)
			if gpuOnlyHere(t, c) {
				expectGPUOnlyRefusal(t, info, fx, c)
				return
			}
			// a served estimator with no refusal the generic case can state (skip kind no_refusal)
			if c.refusal == nil {
				return
			}
			params := withParam(c.construct, c.refusal.param, c.refusal.value)
			refusedAtStage(t, c, info, fx, params, c.refusal.stage, c.refusal.text)
		})
	}
}

// refusedAtStage makes the model of opts and expects the refusal text where its stage raises it: "construct" at the
// construction; "call" at the first call after a successful fit (a call-stage refusal is kept by the fit and raised
// by the state's next mojolearn_member_call, capi/mojolearn_core.h:536-538 and :624, as Python's first predict
// raises it); every other stage (fit, fit_x, fit_xy, fit_data) at the fit.
func refusedAtStage(t *testing.T, c conformanceCase, info *estimatorInfo, fx conformanceFixture, opts []Option, stage,
	text string) {
	t.Helper()
	estimator := c.estimator
	if stage == "construct" {
		m, err := newModel(estimator, opts)
		if err == nil {
			_ = m.Release()
		}
		expectRefusal(t, err, text)
		return
	}
	m := mustModel(t, estimator, opts)
	x, y := caseXY(info, fx, c)
	err := caseFit(m, info, c, x, y)
	if stage != "call" {
		expectRefusal(t, err, text)
		return
	}
	if err != nil {
		t.Fatalf("%s: the refusal %q is staged at the call, but the fit refused: %v", estimator, text, err)
	}
	for _, md := range info.methods {
		switch {
		case md.op == opFit || md.op == opPartialFit || md.result || md.noX:
			// the first call on X with a sized output or a score raises it (a RESULT method or one without X is
			// not the C runner's first call either)
			continue
		case md.op == opScore:
			var sy Array
			if md.takesY {
				sy = y
			}
			_, err = m.score(md, x, sy, nil)
		default:
			_, err = m.call(md, x, nil, nil)
		}
		expectRefusal(t, err, text)
		return
	}
	t.Skipf("%s: the refusal %q is staged at the call, and Go offers no call of it (estimators_generated.go lists why)",
		estimator, text)
}

func TestConformanceRefusedByName(t *testing.T) {
	// skip kinds c_pending (the core's words for the estimator) and unrouted (its family has no route in this
	// library): the construction refuses it before any parameter is read
	for _, s := range conformanceSkipped {
		if s.reason != "c_pending" && s.reason != "unrouted" {
			continue
		}
		m, err := newModel(s.name, nil)
		if err == nil {
			_ = m.Release()
			t.Errorf("%s (%s): constructed, want a refusal", s.name, s.reason)
			continue
		}
		if _, ok := err.(*Error); !ok {
			t.Errorf("%s: want an *Error, got %T", s.name, err)
		}
	}
}

func TestConformanceKeywordLabelsTargets(t *testing.T) {
	for _, c := range conformanceCases {
		t.Run(c.estimator, func(t *testing.T) {
			conformanceCase(t, "E "+c.estimator) // (the one comparable unit, conformance_cases_test.go)
			info := infoOf(t, c.estimator)
			fx := fixtureOf(t, c.fixture)
			if gpuOnlyHere(t, c) {
				t.Skipf("%s: kernels on a GPU column only; its CPU refusal is TestConformanceConstructAndRefuse's",
					c.estimator)
			}
			fitX, fitY := caseXY(info, fx, c)
			m := mustModel(t, c.estimator, c.construct)
			err := caseFit(m, info, c, fitX, fitY, Keyword("bogus", Bool(true)))
			expectRefusal(t, err, c.unknownKeyword)
			x := caseX(info, fx, c) // (lane r8-go-py: the recurrent classifiers' rank-3 X, as their fit takes it)
			predict := info.method("predict")
			if c.labels {
				// numeric labels: the core encodes them, predicts them back and keeps classes_
				labels := make([]float64, len(fx.yCodes))
				for i, v := range fx.yCodes {
					labels[i] = 10 * float64(v)
				}
				fitted := mustModel(t, c.estimator, c.construct)
				if err := caseFit(fitted, info, c, x, Vector(labels)); err != nil {
					t.Fatalf("fit on labels: %v", err)
				}
				classes, err := fitted.Attribute("classes_")
				if err != nil {
					t.Fatalf("classes_: %v", err)
				}
				if got := floats(t, classes); len(got) != 2 || got[0] != 0 || got[1] != 10 {
					t.Errorf("classes_ = %v, want [0 10]", got)
				}
				if predict == nil {
					t.Fatalf("%s has labels but no predict method", c.estimator)
				}
				p, err := fitted.call(predict, x, nil, nil)
				if err != nil {
					t.Fatalf("predict: %v", err)
				}
				if _, ok := p.(*Matrix[float64]); !ok {
					t.Errorf("predict of float64 labels gave %T", p)
				}
				hits := 0
				for i, v := range floats(t, p) {
					if v != 0 && v != 10 {
						t.Errorf("predict[%d] = %v, not a label", i, v)
					}
					if v == labels[i] {
						hits++
					}
				}
				// score where the class has one, as the core answers it (R's .ml_has asks the model, not the
				// generated list: a score Go leaves out is still the class's); elsewhere the core's AttributeError
				sm := info.method("score")
				if sm == nil {
					var err error
					if sm, err = coreMethod(c.estimator, "score"); err != nil {
						expectRefusal(t, err, "AttributeError: '"+c.estimator+"' object has no attribute 'score'")
					}
				}
				if sm != nil {
					s, err := fitted.score(sm, x, Vector(labels), nil)
					if err != nil {
						t.Fatalf("score: %v", err)
					}
					if want := float64(hits) / float64(len(labels)); math.Abs(s-want) > 1e-12 {
						t.Errorf("score = %v, want the accuracy %v", s, want)
					}
				}
				// text labels (capi/mojolearn_core.h "THE LABELS RULE"): one packed TEXT y, classes_ in Python's str
				// order (code point), predict answers the labels themselves, score takes them as text
				ty := textLabels(fx.yCodes)
				onText := mustModel(t, c.estimator, c.construct)
				if err := caseFit(onText, info, c, x, ty); err != nil {
					t.Fatalf("fit on text labels: %v", err)
				}
				tc, err := onText.Attribute("classes_")
				if err != nil {
					t.Fatalf("classes_ of a fit on text: %v", err)
				}
				if got, ok := tc.(Labels); !ok || len(got) != 2 || got[0] != "b" || got[1] != "Ä" {
					t.Errorf("classes_ of a fit on text = %#v, want Labels{\"b\", \"Ä\"}", tc)
				}
				tp, err := onText.call(predict, x, nil, nil)
				if err != nil {
					t.Fatalf("predict of a fit on text: %v", err)
				}
				got, ok := tp.(Labels)
				if !ok || len(got) != fx.rows {
					t.Fatalf("predict of a fit on text gave %T of %v, want %d Labels", tp, tp.Shape(), fx.rows)
				}
				textHits := 0
				for i, v := range got {
					if v != "b" && v != "Ä" {
						t.Errorf("predict[%d] = %q, not a label", i, v)
					}
					if v == ty[i] {
						textHits++
					}
				}
				if sm != nil {
					s, err := onText.score(sm, x, ty, nil)
					if err != nil {
						t.Fatalf("score on text labels: %v", err)
					}
					if want := float64(textHits) / float64(len(ty)); math.Abs(s-want) > 1e-12 {
						t.Errorf("score on text labels = %v, want the accuracy %v", s, want)
					}
				}
			}
			if c.targets > 0 {
				y := NewMatrix[float64](fx.rows, 2)
				for i := 0; i < fx.rows; i++ {
					y.Data[2*i] = fx.y[i]
					y.Data[2*i+1] = 2 * fx.y[i]
				}
				fitted := mustModel(t, c.estimator, c.construct)
				if err := caseFit(fitted, info, c, x, y); err != nil {
					t.Fatalf("fit on two targets: %v", err)
				}
				// one prediction column per target where the estimator has a predict: `targets` is set from the fit's y
				// alone (tools/ops/gen_member_schema.py admit_cases), and UMAP's supervised fit takes a target axis
				// with no predict, as in Python (cpp/tests/conformance.cpp does the same); a predict the core has and
				// the wrappers do not offer is still a failure
				if predict == nil {
					if _, err := coreMethod(c.estimator, "predict"); err == nil {
						t.Fatalf("%s has targets and a predict the generated wrappers do not offer", c.estimator)
					}
				}
				if predict != nil {
					p, err := fitted.call(predict, x, nil, nil)
					if err != nil {
						t.Fatalf("predict: %v", err)
					}
					if s := p.Shape(); s[0] != fx.rows || s[1] != 2 {
						t.Errorf("predict shape %v, want [%d 2]", s, fx.rows)
					}
				}
				hasIntercept := false
				for _, a := range info.attributes {
					hasIntercept = hasIntercept || a == "intercept_"
				}
				b, err := fitted.Attribute("intercept_")
				if hasIntercept {
					if err != nil {
						t.Fatalf("intercept_: %v", err)
					}
					if n := len(floats(t, b)); n != 2 {
						t.Errorf("intercept_ has %d values, want one per target", n)
					}
				} else {
					expectRefusal(t, err, "AttributeError: '"+c.estimator+"' object has no attribute 'intercept_'")
				}
			}
		})
	}
}

func TestConformanceColumnDigestDeviceMode(t *testing.T) {
	col, err := Column()
	if err != nil {
		t.Fatalf("Column: %v", err)
	}
	if col.Device != "cpu" && col.Device != "gpu" {
		t.Fatalf("Column().Device = %q", col.Device)
	}
	if col.NumericMode != "identical" && col.NumericMode != "fast" {
		t.Fatalf("Column().NumericMode = %q", col.NumericMode)
	}
	for _, c := range conformanceCases {
		t.Run(c.estimator, func(t *testing.T) {
			conformanceCase(t, "E "+c.estimator) // (the one comparable unit, conformance_cases_test.go)
			info := infoOf(t, c.estimator)
			fx := fixtureOf(t, c.fixture)
			if gpuOnlyHere(t, c) {
				t.Skipf("%s: kernels on a GPU column only; its CPU refusal is TestConformanceConstructAndRefuse's",
					c.estimator)
			}
			x, y := caseXY(info, fx, c)
			fitted := func(t *testing.T, opts []Option) (*Model, error) {
				m := mustModel(t, c.estimator, opts)
				return m, caseFit(m, info, c, x, y)
			}
			if c.digest {
				a, err := fitted(t, c.construct)
				if err != nil {
					t.Fatalf("fit: %v", err)
				}
				da, err := a.IdentityDigest()
				if col.NumericMode == "fast" {
					// a fast library's model has no digest, in digest_'s words
					expectRefusal(t, err, "digest_ exists in identical mode only")
				} else {
					if err != nil {
						t.Fatalf("Digest: %v", err)
					}
					b, err := fitted(t, c.construct)
					if err != nil {
						t.Fatalf("fit: %v", err)
					}
					db, err := b.IdentityDigest()
					if err != nil {
						t.Fatalf("Digest: %v", err)
					}
					if len(da) != 64 || strings.Trim(da, "0123456789abcdef") != "" {
						t.Errorf("digest %q is not 64 lowercase hex digits", da)
					}
					if da != db {
						t.Errorf("two fits gave the digests %s and %s", da, db)
					}
				}
			}
			if c.device != nil {
				t.Run("device", func(t *testing.T) {
					mustModel(t, c.estimator, withParam(c.construct, c.device.param, Str(col.Device)))
					other, text, served := "gpu", c.device.onCPU, c.device.cpuServed
					if col.Device == "gpu" {
						other, text, served = "cpu", c.device.onGPU, c.device.gpuServed
					}
					bad := withParam(c.construct, c.device.param, Str(other))
					if served {
						// wave 6 decision 8 (dev-cpu): the other column's device is SERVED here (device='cpu' on a GPU
						// library is forwarded to the CPU library beside it): made and fitted, no refusal
						m := mustModel(t, c.estimator, bad)
						if err := caseFit(m, info, c, x, y); err != nil {
							t.Fatalf("device=%q on a %s library is served, but the fit refused: %v", other, col.Device, err)
						}
						return
					}
					// the other column's device is refused at its stage OR already at construction: the stage is
					// Python's, and a library of the other column refuses the device when the state is made
					// (QuadraticDiscriminantAnalysis' device='gpu' on a CPU library). The reference replays take
					// either: r/mojolearn/tests/testthat/test-conformance.R wraps the construction and the fit in
					// one expect_error, cpp/tests/conformance.cpp one expect_error lambda, and
					// capi/tests/capi_smoke.c column_conformance_case checks only a construct-stage device.
					if c.device.stage != "construct" {
						m, err := newModel(c.estimator, bad)
						if err != nil {
							expectRefusal(t, err, text)
							return
						}
						_ = m.Release()
					}
					refusedAtStage(t, c, info, fx, bad, c.device.stage, text)
				})
			}
			if c.mode != nil {
				t.Run("mode", func(t *testing.T) {
					other := "fast"
					if col.NumericMode == "fast" {
						other = "identical"
					}
					params := withParam(c.construct, c.mode.param, Str(other))
					if col.NumericMode == "fast" {
						refusedAtStage(t, c, info, fx, params, c.mode.stage, c.mode.onFast)
					} else if _, err := fitted(t, params); err != nil {
						// an identical library answers `fast` with its identical kernels, on every platform
						t.Errorf("numeric_mode=%q on an identical library: %v", other, err)
					}
				})
			}
		})
	}
}

// The generated method data against the core's answers (mojolearn_estimator_method): the header wins; a
// difference is a generator defect.
func TestGeneratedMethodsMatchTheCore(t *testing.T) {
	for _, e := range estimatorInfos {
		for _, md := range e.methods {
			got, err := coreMethod(e.name, md.name)
			if err != nil {
				t.Errorf("%s.%s: %v", e.name, md.name, err)
				continue
			}
			if got.op != md.op || got.fitOutput != md.fitOutput || got.query != md.query || got.takesY != md.takesY {
				t.Errorf("%s.%s: generated op %d fit_output %d query %d y %v; the core answers op %d fit_output %d "+
					"query %d y %v", e.name, md.name, md.op, md.fitOutput, md.query, md.takesY, got.op, got.fitOutput,
					got.query, got.takesY)
			}
		}
	}
}

// chdirRepositoryRoot makes the repository root the working directory until the test ends: a function case text naming a
// repository file or output directory ("src/..." or "build/...": lm_corpus.prepare's corpus, rank file and cache in
// capi/tests/conformance.cases) is relative to the root, and `go test` runs in go/mojolearn (parity-api audit,
// 2026-12-09; was: the core could not open those files from the package directory). No test of this package is
// parallel, so the working directory is this test's alone while it runs.
func chdirRepositoryRoot(t *testing.T) {
	t.Helper()
	here, err := os.Getwd()
	if err != nil {
		t.Fatalf("the working directory: %v", err)
	}
	root := here
	for {
		if _, err := os.Stat(filepath.Join(root, "src", "capi", "mojolearn_core.h")); err == nil {
			break
		}
		parent := filepath.Dir(root)
		if parent == root {
			t.Fatalf("no repository root (src/capi/mojolearn_core.h) at or above %s", here)
		}
		root = parent
	}
	if err := os.Chdir(root); err != nil {
		t.Fatalf("chdir %s: %v", root, err)
	}
	t.Cleanup(func() { _ = os.Chdir(here) })
}

func TestFunctionConformance(t *testing.T) {
	chdirRepositoryRoot(t)
	for _, fc := range functionCases {
		t.Run(fc.path, func(t *testing.T) {
			conformanceCase(t, "F "+fc.path) // (the one comparable unit, conformance_cases_test.go)
			if fc.skip != "" {
				t.Skipf("%s: %s", fc.path, fc.skip)
			}
			if err := fc.fn.resolve(); err != nil {
				t.Fatalf("the library does not serve %s: %v", fc.path, err)
			}
			// lane r8-cpp-rust: a case of another column is not replayed (the C runner's case_skip: a "gpu" case on a
			// CPU column met the column refusal); an unknown column word fails
			col, colErr := Column()
			if colErr != nil {
				t.Fatalf("%s: the library's column: %v", fc.path, colErr)
			}
			for i, ic := range fc.cases {
				switch mcColumnMatches(ic.column, col) {
				case 0:
					// (audit r8-cpp-rust: a visible SKIP, counted by the test report, never silent)
					column := ic.column
					t.Run(fmt.Sprintf("case%d", i), func(t *testing.T) {
						t.Skipf("a case of column %q, not this library's (the C runner's case_skip)", column)
					})
					continue
				case -1:
					t.Errorf("%s case %d: a column word %q this runner does not know", fc.path, i, ic.column)
					continue
				}
				t.Run(fmt.Sprintf("case%d", i), func(t *testing.T) { replayFunctionCase(t, fc, ic) })
			}
			// the unknown keyword and the schema's refusal, with the arrays AND values of the first case that SUCCEEDS
			// (cpp/tests/conformance.cpp's rule, the reference among the adapters: a refused case's own values are
			// refused first, in other words; a required value left out is refused first too). Lane r8-go-py (round 8:
			// 94 "want the refusal ..., got TypeError: <fn>() missing N required positional arguments"): was the first
			// case's arrays and no value, so every function with a required scalar refused that first
			var good *functionInlineCase
			for i := range fc.cases {
				if fc.cases[i].refusal == "" {
					good = &fc.cases[i]
					break
				}
			}
			// with no succeeding case, the values of a refused case of this column refused in the stated refusal's very
			// words (its values reach that check: forecast_arima's estimator, require_vocabulary's tokenizer,
			// verify_install_reference's produced), else the record's verify values (cheby1 / cheby2, mc_barrier /
			// mc_american), so the stated refusal is compared, not failed on a missing argument (cpp/tests/
			// conformance.cpp's rule)
			if good == nil && fc.refusal != nil {
				for i := range fc.cases {
					if fc.cases[i].refusal == fc.refusal.text && mcColumnMatches(fc.cases[i].column, col) == 1 {
						good = &fc.cases[i]
						break
					}
				}
			}
			if good == nil {
				good = fc.verify
			}
			if good == nil {
				for _, ic := range fc.cases {
					if strings.Contains(ic.refusal, "has no kernel on this library's column") {
						// a function this column does not serve (its case: the column refusal) answers that refusal
						// to every call, first (core/function_call.mojo step 0, the sizing likewise): its keywords
						// are not reached on this library (the gpuOnlyHere rule of the estimator cases)
						t.Skipf("%s is not served on this column (%s): the unknown keyword and the stated refusal "+
							"are a serving column's", fc.path, ic.refusal)
					}
				}
				if fc.requiredArrays < 0 {
					// (lane thin-g1, Layer 3: the count is the core's, read once here)
					n, err := fc.fn.requiredArrays()
					if err != nil {
						t.Fatalf("%s: its arrays: %v", fc.path, err)
					}
					fc.requiredArrays = n
				}
				if fc.requiredArrays > 0 {
					t.Skipf("%s takes %d arrays and has no succeeding inline case to take them from: the unknown "+
						"keyword and the stated refusal are not replayed (cpp/tests/conformance.cpp does the same)",
						fc.path, fc.requiredArrays)
				}
			}
			var arrays []fnArray
			var base []Option
			if good != nil {
				arrays, base = good.arrays, good.values
			}
			bogus := append(append([]Option{}, base...), With("bogus", Bool(true)))
			_, err := fc.fn.call(arrays, bogus)
			expectRefusal(t, err, fc.unknownKeyword)
			if fc.refusal != nil {
				bad := []Option{}
				for _, o := range base {
					if o.key != fc.refusal.param {
						bad = append(bad, o)
					}
				}
				bad = append(bad, With(fc.refusal.param, fc.refusal.value))
				_, err := fc.fn.call(arrays, bad)
				if good == nil && err != nil {
					// no values reach the function's other arguments, so one that requires some is refused for them
					// first (the core's order: keys, then missing, then each param), and a function this column does
					// not run answers its column refusal first: that stated refusal is LEFT with the core's words, and
					// fails unless the function is listed (refusalsLeftOK; cpp/tests/conformance.cpp's rule)
					got := err.Error()
					if e, ok := err.(*Error); ok {
						got = e.Text
					}
					missing := strings.Contains(got, "() missing ") && strings.Contains(got, " required ")
					otherColumn := strings.Contains(got, "has no kernel on this library's column")
					if (missing || otherColumn) && got != fc.refusal.text {
						fmt.Printf("LEFT: %s: its stated refusal needs values no succeeding case gives (%s)\n", fc.path,
							got)
						if !otherColumn && !refusalsLeftOK[fc.path] {
							t.Errorf("%s: its stated refusal was LEFT, and it is not one of the functions stated to "+
								"have no values that reach it (refusalsLeftOK)", fc.path)
						}
						return
					}
				}
				expectRefusal(t, err, fc.refusal.text)
			}
		})
	}
}

// replayFunctionCase replays one inline case as capi/tests/function_smoke.c `replay_case` does: the call refused with
// exactly its text, or succeeding with each expected output by name within its tolerance (0: the same bits), and the
// same call twice giving the same bits.
func replayFunctionCase(t *testing.T, fc functionCase, ic functionInlineCase) {
	t.Helper()
	out, err := fc.fn.call(ic.arrays, ic.values)
	if ic.refusal != "" {
		e, ok := err.(*Error)
		if !ok || e.Text != ic.refusal {
			t.Errorf("%s (%s): want the refusal %q, got %v", fc.path, ic.source, ic.refusal, err)
		}
		return
	}
	if err != nil {
		t.Fatalf("%s (%s): refused: %v", fc.path, ic.source, err)
	}
	var again Outputs
	if !fc.once {
		again, err = fc.fn.call(ic.arrays, ic.values)
		if err != nil {
			t.Fatalf("%s (%s): the second call refused: %v", fc.path, ic.source, err)
		}
	}
	for _, x := range ic.expect {
		o, found := out.Get(x.name)
		if found && !o.Absent && o.Array != nil {
			// W2: the field's dtype (a scalar's is not compared, as function_smoke.c) and its extents
			if x.dtype >= 0 && o.Array.DType() != x.dtype {
				t.Errorf("%s %s: dtype %d, expected %d (%s)", fc.path, x.name, o.Array.DType(), x.dtype, ic.source)
			}
			if x.shape != nil && !sameShape(o.Array, x.shape) {
				t.Errorf("%s %s: shape %v, expected %v (%s)", fc.path, x.name, o.Array.Shape(), x.shape, ic.source)
			}
		}
		if x.hasContains || x.hasText {
			// a TEXT field read by the member runner's one reader, outputField, as the C runner reads a RESULT field (a
			// dotted name walks the nested value: resample's resampled.0; a rank-0 TEXT, numeric_mode's value or
			// solve_qp's status, is a TextValue): was o.Get(name) with Labels alone for an exact text ("no TEXT field")
			f, ok := outputField(out, x.name)
			text := ok && f.isText
			var values []string
			if text {
				values = textValues(f.text)
			}
			if x.hasContains {
				// lane mrun2-g1 (function_smoke.c, lane cases2): a TEXT field holding the substring, its values' NULs
				// read as newlines (every value, each followed by one)
				joined := ""
				for _, s := range values {
					joined += s + "\n"
				}
				if !text || !strings.Contains(joined, x.contains) {
					t.Errorf("%s %s: no TEXT field holding %q (%s): %.600s", fc.path, x.name, x.contains, ic.source,
						joined)
				}
			} else if !text {
				// an exact TEXT, compared with the field's first value (function_smoke.c: up to the first NUL)
				t.Errorf("%s %s: no TEXT field (%s)", fc.path, x.name, ic.source)
			} else if first := firstLabel(values); first != x.text {
				t.Errorf("%s %s: text\n  got:  %s\n  want: %s\n  (%s)", fc.path, x.name, first, x.text, ic.source)
			}
			continue
		}
		got, ok := outputFloats(t, out, x.name)
		if !ok {
			t.Errorf("%s: no output named %s", fc.path, x.name)
			continue
		}
		if len(got) != len(x.values) {
			t.Errorf("%s %s: %d elements, expected %d (%s)", fc.path, x.name, len(got), len(x.values), ic.source)
		}
		for i := 0; i < len(got) && i < len(x.values); i++ {
			want := x.values[i]
			good := math.Float64bits(got[i]) == math.Float64bits(want)
			if x.tolerance != 0 {
				good = math.Abs(got[i]-want) <= x.tolerance
				if math.IsInf(want, 0) {
					good = got[i] == want
				}
			}
			if math.IsNaN(want) {
				good = math.IsNaN(got[i]) // (lane cases2: a "nan" expectation matches any NaN, as function_smoke.c)
			}
			if !good {
				t.Errorf("%s %s[%d] = %.17g, expected %.17g (tolerance %g; %s)", fc.path, x.name, i, got[i], want,
					x.tolerance, ic.source)
			}
		}
		if fc.once {
			continue
		}
		got2, _ := outputFloats(t, again, x.name)
		if len(got2) != len(got) {
			t.Errorf("%s %s: the second call gave %d elements, the first %d", fc.path, x.name, len(got2), len(got))
		}
		for i := 0; i < len(got) && i < len(got2); i++ {
			if math.Float64bits(got[i]) != math.Float64bits(got2[i]) {
				t.Errorf("%s %s[%d]: two calls differ (%.17g, %.17g)", fc.path, x.name, i, got[i], got2[i])
			}
		}
	}
}

// firstLabel is a TEXT field's first value ("" when it holds none).
func firstLabel(l []string) string {
	if len(l) == 0 {
		return ""
	}
	return l[0]
}

// sameShape: a Tensor's extents are the expected ones; a Matrix (rank 0 to 2: the runtime keeps rows x cols, a vector
// rows x 1) holds the expected element count, and the expected rows and columns where two extents are expected.
func sameShape(a Array, want []int) bool {
	got := a.Shape()
	if len(got) > 2 {
		return fmt.Sprint(got) == fmt.Sprint(want)
	}
	n, m := 1, 1
	for _, e := range got {
		n *= e
	}
	for _, e := range want {
		m *= e
	}
	if n != m {
		return false
	}
	return len(want) != 2 || len(got) != 2 || (got[0] == want[0] && got[1] == want[1])
}

// outputFloats is output `name`'s elements as float64: a scalar's one value, an array's elements in order.
func outputFloats(t *testing.T, o Outputs, name string) ([]float64, bool) {
	t.Helper()
	// the member runner's one reader, outputField, as the C runner reads a RESULT field: a dotted name walks the
	// nested value ("members.0", "train.1", a mapping's key), a tuple / list of numbers is one flat field
	// (trim_propensity's band). Was o.Get(name) alone: "no output named members.0", "band: 1 elements, expected 2".
	f, ok := outputField(o, name)
	if !ok || f.none {
		return nil, false
	}
	if f.dtype == BF16 {
		// a BF16 element as its raw 16 bits: a function case states them so, as function_smoke.c and
		// cpp/tests/conformance.cpp compare them (the member runner reads a BF16 element as its value, as the C member
		// runner's mc_double; was that value here since bf16Floats was folded onto outputField: linalg.to_bf16 and
		// lowbit.BF16Weight 'bits[0] = 1, expected 16256')
		words := decodeAs[BFloat16](f.raw)
		bits := make([]float64, len(words))
		for i, w := range words { // small-loop(one output's elements, in a test)
			bits[i] = float64(w)
		}
		return bits, true
	}
	return f.values, true
}

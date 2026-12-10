// SPDX-License-Identifier: Apache-2.0

// The runtime's own tests (lane A-GO): handle release and a double Close, a closed or nil model refused in words,
// the core's error text and its Kind, a float32 X read as it is beside a float64 X the core casts, a Matrix whose
// Data does not match its shape refused before the core, a nested estimator value, models used from several
// goroutines at once, the text buffer protocol, query-method sizing, Save / Restore on numeric and text labels. Expectations come from the core's texts as the R tests state them
// (r/mojolearn/tests/testthat/test-conformance.R) and from the pass-3 contract
// (docs/plans/C_LIBRARY_PASS3_SPEC.md 9.1 D3).

package mojolearn

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"testing"
	"unsafe"
)

func expectOwnRefusal(t *testing.T, err error, kind, part string) {
	t.Helper()
	e, ok := err.(*Error)
	if !ok {
		t.Fatalf("want an *Error, got %T: %v", err, err)
	}
	if e.Kind != kind || !strings.Contains(e.Text, part) {
		t.Errorf("want a %s holding %q, got Kind %q: %q", kind, part, e.Kind, e.Text)
	}
}

func TestKindOf(t *testing.T) {
	for _, c := range []struct{ text, kind string }{
		{"ValueError: numeric_mode must be fast, identical or None", "ValueError"},
		{"TypeError: KMeans.fit() got an unexpected keyword argument 'bogus'", "TypeError"},
		{"NotImplementedError: mojolearn core C API: x", "NotImplementedError"},
		{"mojolearn core C API: init is a name", ""},
		{"Input X contains NaN or infinity (LinearRegression).", ""},
		{"X has 3 features, but LinearRegression is expecting 2 features as input.", ""},
	} {
		if got := kindOf(c.text); got != c.kind {
			t.Errorf("kindOf(%q) = %q, want %q", c.text, got, c.kind)
		}
	}
}

// byName makes a model by its Python name from options by name (test-only, thin4-g1: an unknown keyword or a value
// of a kind the typed <Name>Params cannot hold, which the core must refuse in its words).
func byName(name string, opts ...Option) (*Model, error) { return newModel(name, opts) }

func TestErrorCarriesTheCoreText(t *testing.T) {
	// the core's words, as r/mojolearn/tests/testthat/test-conformance.R:62-63 states them
	_, err := byName("StandardScaler", With("with_maen", Bool(false)))
	want := "TypeError: StandardScaler.__init__() got an unexpected keyword argument 'with_maen'"
	e, ok := err.(*Error)
	if !ok {
		t.Fatalf("want an *Error, got %T: %v", err, err)
	}
	if e.Text != want || e.Kind != "TypeError" || e.Error() != want {
		t.Errorf("got Kind %q, text %q; want TypeError, %q", e.Kind, e.Text, want)
	}
}

func TestCloseTwiceAndAClosedModel(t *testing.T) {
	x := fixtureOf(t, "shared").X()
	s, err := NewStandardScaler(StandardScalerParams{})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Fit(x); err != nil {
		t.Fatal(err)
	}
	if err := s.Release(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := s.Release(); err != nil {
		t.Fatalf("a second Close: %v", err)
	}
	// the core's words (mojolearn_estimator_closed_text, lane core12)
	expectOwnRefusal(t, s.Fit(x), "RuntimeError", "this StandardScaler has been closed")
	_, err = s.Transform(x)
	expectOwnRefusal(t, err, "RuntimeError", "has been closed")
	_, err = s.IdentityDigest()
	expectOwnRefusal(t, err, "RuntimeError", "has been closed")
	_, err = s.Attribute("mean_")
	expectOwnRefusal(t, err, "RuntimeError", "has been closed")
}

func TestNilModel(t *testing.T) {
	var s *StandardScaler
	expectOwnRefusal(t, s.Fit(fixtureOf(t, "shared").X()), "ValueError", "a nil model")
}

func TestUnreachableModelsAreFreed(t *testing.T) {
	// 1,000 models made and dropped: each finalizer frees its state once
	x := fixtureOf(t, "shared").X()
	for i := 0; i < 1000; i++ {
		s, err := NewStandardScaler(StandardScalerParams{})
		if err != nil {
			t.Fatal(err)
		}
		if i%100 == 0 {
			if err := s.Fit(x); err != nil {
				t.Fatal(err)
			}
		}
	}
	runtime.GC()
	runtime.GC()
	s, err := NewStandardScaler(StandardScalerParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Release()
	if err := s.Fit(x); err != nil {
		t.Fatalf("a fit after the finalizers ran: %v", err)
	}
}

func TestFloat32IsReadAsItIsAndFloat64IsCastByTheCore(t *testing.T) {
	x64 := fixtureOf(t, "shared").X()
	before := append([]float64(nil), x64.Data...)
	x32 := NewMatrix[float32](x64.Rows, x64.Cols)
	for i, v := range x64.Data {
		x32.Data[i] = float32(v) // the fixture's values are exact in float32
	}
	a, err := NewStandardScaler(StandardScalerParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer a.Release()
	b, err := NewStandardScaler(StandardScalerParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer b.Release()
	if err := a.Fit(x32); err != nil {
		t.Fatal(err)
	}
	if err := b.Fit(x64); err != nil {
		t.Fatal(err)
	}
	ta, err := a.Transform(x32)
	if err != nil {
		t.Fatal(err)
	}
	tb, err := b.Transform(x64)
	if err != nil {
		t.Fatal(err)
	}
	if ta.Rows != x64.Rows || ta.Cols != x64.Cols {
		t.Fatalf("transform is %d x %d", ta.Rows, ta.Cols)
	}
	for i := range ta.Data {
		if ta.Data[i] != tb.Data[i] {
			t.Fatalf("element %d: %v from float32 X, %v from float64 X", i, ta.Data[i], tb.Data[i])
		}
	}
	for i := range before {
		if x64.Data[i] != before[i] {
			t.Fatalf("the input X was written at %d", i)
		}
	}
}

func TestAMatrixOfTheWrongLengthIsRefusedBeforeTheCore(t *testing.T) {
	s, err := NewStandardScaler(StandardScalerParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Release()
	bad := &Matrix[float32]{Rows: 2, Cols: 2, Data: make([]float32, 3)}
	expectOwnRefusal(t, s.Fit(bad), "ValueError", "a 2 x 2 Matrix holds 3 elements")
}

// A text label holding a NUL byte cannot travel in the TEXT form (capi/mojolearn_core.h "THE LABELS RULE": "a label
// containing a NUL byte cannot be passed"): refused before the core, naming the label.
func TestALabelHoldingANULByteIsRefusedBeforeTheCore(t *testing.T) {
	rf, err := NewRandomForestClassifier(RandomForestClassifierParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer rf.Release()
	x := NewMatrix[float64](2, 1)
	expectOwnRefusal(t, rf.Fit(x, Labels{"a", "b\x00c"}), "ValueError", "label 1 holds a NUL byte")
}

func TestNestedEstimatorValues(t *testing.T) {
	closed, err := NewStandardScaler(StandardScalerParams{})
	if err != nil {
		t.Fatal(err)
	}
	_ = closed.Release()
	_, err = byName("KMeans", With("n_clusters", Nested(closed)))
	expectOwnRefusal(t, err, "ValueError", "a closed StandardScaler was given as an estimator value")
	live, err := NewStandardScaler(StandardScalerParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer live.Release()
	// lane adapters-thin (row 36): a half-named list is sent as given; the CORE refuses it in its words
	if _, err = byName("KMeans", With("random_state", NestedList(Item(live), NamedItem("b", live)))); err == nil {
		t.Errorf("a half-named list of estimators was taken")
	}
	// a parameter that takes no estimator refuses one in the reader's words (docs/plans/C_LIBRARY_PASS3_SPEC.md 9.1
	// D3; core/member_schema.mojo "is an estimator, which <param> does not take"): the handle reached the core and
	// came back as an *Error, not a crash. n_clusters is checked at its stage, fit_xy (core/schema/kmeans.json, as
	// scikit-learn's KMeans validates in fit), so the construction keeps the value and the FIT refuses it, as
	// capi/tests/smoke_p3w1.h w1_handles_case states it (audit P3-W1-AUDIT, 480d848c49)
	m, err := byName("KMeans", With("n_clusters", Nested(live)))
	if err != nil {
		t.Fatalf("KMeans(n_clusters=<estimator>) is refused at its fit, not at construction: %v", err)
	}
	km, _ := wrapped[KMeans](kMeansInfo, m, nil)
	defer km.Release()
	expectOwnRefusal(t, km.Fit(fixtureOf(t, "shared").X()), "TypeError", "is an estimator, which n_clusters does not take")
}

func TestModelsOnSeveralGoroutines(t *testing.T) {
	x := fixtureOf(t, "shared").X()
	shared, err := NewKMeans(KMeansParams{NClusters: Some(2), RandomState: Some(0)})
	if err != nil {
		t.Fatal(err)
	}
	defer shared.Release()
	if err := shared.Fit(x); err != nil {
		t.Fatal(err)
	}
	want, err := shared.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	errs := make(chan error, 64)
	for g := 0; g < 8; g++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			s, err := NewStandardScaler(StandardScalerParams{})
			if err != nil {
				errs <- err
				return
			}
			defer s.Release()
			for i := 0; i < 20; i++ {
				if err := s.Fit(x); err != nil {
					errs <- err
					return
				}
				p, err := shared.Predict(x)
				if err != nil {
					errs <- err
					return
				}
				for k := range p.Data {
					if p.Data[k] != want.Data[k] {
						errs <- newError("AssertionError", "a shared model predicted differently on a goroutine")
						return
					}
				}
			}
		}()
	}
	wg.Wait()
	close(errs)
	for err := range errs {
		t.Error(err)
	}
}

// THE TEXT BUFFER PROTOCOL (capi/mojolearn_core.h mojolearn_estimator_get_param, ABI 9 amended): *text_length is
// always written; a buffer too short is refused and nothing is written; a NULL buffer asks the length alone; a
// buffer of the length + 1 bytes takes the text. KMeans' init defaults to 'k-means++' (9 bytes; scikit-learn's
// documented default, core/schema/kmeans.json).
func TestTheTextBufferProtocol(t *testing.T) {
	km, err := NewKMeans(KMeansParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer km.Release()
	km.mu.Lock()
	_, _, _, _, asked, err := km.paramOnce("init", 0)
	if err != nil || asked != 9 {
		t.Errorf("a NULL buffer: length %d, %v; want 9 and no refusal", asked, err)
	}
	_, _, _, text, short, err := km.paramOnce("init", 4)
	if _, ok := err.(*Error); !ok || short != 9 || text != "" {
		t.Errorf("a 4-byte buffer: %v, length %d, text %q; want a refusal, length 9 and nothing written", err, short,
			text)
	}
	_, _, _, text, length, err := km.paramOnce("init", int(short)+1)
	km.mu.Unlock()
	if err != nil || length != 9 || text != "k-means++" {
		t.Errorf("a buffer of length + 1: %q (length %d), %v; want \"k-means++\"", text, length, err)
	}
	if v, err := km.Param("init"); err != nil || v != "k-means++" {
		t.Errorf("Param(init) = %#v, %v", v, err)
	}
	if v, err := km.Param("n_clusters"); err != nil || v != int64(8) {
		t.Errorf("Param(n_clusters) = %#v, %v; want int64(8)", v, err)
	}
	_, err = km.Param("bogus")
	if e, ok := err.(*Error); !ok || e.Kind != "KeyError" {
		t.Errorf("Param(bogus): %v; want the core's KeyError", err)
	}
}

// A query method is sized by the core with the call's flags (its query + 1): predict_log_proba and
// predict_joint_log_proba have predict_proba's rows x classes; a query whose size the inputs do not give
// (kneighbors' k) is refused in words, never answered with the base operation's width.
func TestQueryMethodSizing(t *testing.T) {
	fx := fixtureOf(t, "shared")
	x, y := fx.X(), Vector(fx.yCodes)
	nb, err := NewGaussianNB(GaussianNBParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer nb.Release()
	if err := nb.Fit(x, y); err != nil {
		t.Fatal(err)
	}
	p, err := nb.PredictProba(x)
	if err != nil {
		t.Fatal(err)
	}
	lp, err := nb.PredictLogProba(x)
	if err != nil {
		t.Fatal(err)
	}
	jp, err := nb.PredictJointLogProba(x)
	if err != nil {
		t.Fatal(err)
	}
	if p.Rows != fx.rows || p.Cols != 2 || lp.Rows != p.Rows || lp.Cols != p.Cols || jp.Rows != p.Rows ||
		jp.Cols != p.Cols {
		t.Errorf("predict_proba %d x %d, predict_log_proba %d x %d, predict_joint_log_proba %d x %d; want %d x 2 each",
			p.Rows, p.Cols, lp.Rows, lp.Cols, jp.Rows, jp.Cols, fx.rows)
	}
	knn, err := NewKNeighborsClassifier(KNeighborsClassifierParams{NNeighbors: Some(3)})
	if err != nil {
		t.Fatal(err)
	}
	defer knn.Release()
	if err := knn.Fit(x, y); err != nil {
		t.Fatal(err)
	}
	md, err := coreMethod("KNeighborsClassifier", "kneighbors")
	if err != nil {
		t.Fatal(err)
	}
	xv, _ := x.view()
	knn.mu.Lock()
	_, _, _, err = knn.output(md.op, md.queryFlags(), xv, arrayView{absent: true}, false)
	knn.mu.Unlock()
	if _, ok := err.(*Error); !ok {
		t.Errorf("kneighbors' output was sized (%v): its k is not given by the inputs, the core refuses it", err)
	}
}

// Save / Restore: every block exported and imported, and a classifier's classes_ carried beside the blocks as the
// core stores them (numbers, or TEXT bytes), as r/mojolearn/tests/testthat/test-random_forest.R does it for numbers.
func TestSaveAndRestore(t *testing.T) {
	col, err := Column()
	if err != nil {
		t.Fatal(err)
	}
	fx := fixtureOf(t, "shared")
	km, err := NewKMeans(KMeansParams{NClusters: Some(2), RandomState: Some(7)})
	if err != nil {
		t.Fatal(err)
	}
	defer km.Release()
	if err := km.Fit(fx.X()); err != nil {
		t.Fatal(err)
	}
	saved, err := km.ToSavedState()
	if err != nil {
		t.Fatalf("Save: %v", err)
	}
	back, err := RestoreKMeans(saved)
	if err != nil {
		t.Fatalf("RestoreKMeans: %v", err)
	}
	defer back.Release()
	a, err := km.Predict(fx.X())
	if err != nil {
		t.Fatal(err)
	}
	b, err := back.Predict(fx.X())
	if err != nil {
		t.Fatal(err)
	}
	for i := range a.Data {
		if a.Data[i] != b.Data[i] {
			t.Fatalf("the restored KMeans predicts %v, the saved one %v", b.Data, a.Data)
		}
	}
	if col.NumericMode == "identical" {
		da, _ := km.IdentityDigest()
		db, err := back.IdentityDigest()
		if err != nil || da != db {
			t.Errorf("digests %s and %s (%v)", da, db, err)
		}
	}
	if _, err := RestoreStandardScaler(saved); err == nil {
		t.Errorf("a KMeans state restored as a StandardScaler")
	}
	// the plain fields as another process reads them back, with the options given again (SavedState's doc)
	if len(saved.Options) != 2 {
		t.Errorf("Save kept %d options, want the 2 the model was made with", len(saved.Options))
	}
	// (ABI 14: the plain fields are the core's blob; the core refuses another class: RestoreStandardScaler above)
	plain := &SavedState{Estimator: saved.Estimator, Fitted: saved.Fitted, Blob: append([]byte(nil), saved.Blob...),
		Options: []Option{With("n_clusters", Int(2)), With("random_state", Int(7))}}
	carried, err := RestoreKMeans(plain)
	if err != nil {
		t.Fatalf("RestoreKMeans of the plain fields with the options given again: %v", err)
	}
	defer carried.Release()
	c, err := carried.Predict(fx.X())
	if err != nil {
		t.Fatal(err)
	}
	for i := range a.Data {
		if a.Data[i] != c.Data[i] {
			t.Fatalf("the KMeans restored from plain fields predicts %v, the saved one %v", c.Data, a.Data)
		}
	}

	// a forest on numeric labels, then on text labels (R's fixture: two groups of ten rows)
	x := NewMatrix[float64](20, 2)
	numbers := make([]float64, 20)
	text := make(Labels, 20)
	for i := 0; i < 20; i++ {
		x.Data[2*i], x.Data[2*i+1] = float64(i), float64((i*7)%5)
		numbers[i], text[i] = 10, "Ä"
		if i >= 10 {
			numbers[i], text[i] = 20, "b"
		}
	}
	q := &Matrix[float64]{Rows: 2, Cols: 2, Data: []float64{1, 2, 18, 2}}
	for _, y := range []Array{Vector(numbers), text} {
		rf, err := NewRandomForestClassifier(RandomForestClassifierParams{NEstimators: Some(10), RandomState: Some(0)})
		if err != nil {
			t.Fatal(err)
		}
		defer rf.Release()
		if err := rf.Fit(x, y); err != nil {
			t.Fatalf("fit on %T labels: %v", y, err)
		}
		s, err := rf.ToSavedState()
		if err != nil {
			t.Fatalf("Save of a fit on %T labels: %v", y, err)
		}
		// (the saved state is the core's blob: it carries the labels itself; SavedState has no label fields any more)
		if !s.Fitted || len(s.Blob) == 0 {
			t.Errorf("a fit on %T labels saved fitted=%v with a blob of %d bytes", y, s.Fitted, len(s.Blob))
		}
		r, err := RestoreRandomForestClassifier(s)
		if err != nil {
			t.Fatalf("RestoreRandomForestClassifier of a fit on %T labels: %v", y, err)
		}
		defer r.Release()
		for _, m := range []*RandomForestClassifier{rf, r} {
			p, err := m.Predict(q)
			if err != nil {
				t.Fatalf("predict: %v", err)
			}
			switch y.(type) {
			case Labels:
				if got, ok := p.(Labels); !ok || len(got) != 2 || got[0] != "Ä" || got[1] != "b" {
					t.Errorf("predict of a fit on text = %#v, want Labels{\"Ä\", \"b\"}", p)
				}
				c, err := m.Attribute("classes_")
				if got, ok := c.(Labels); err != nil || !ok || len(got) != 2 || got[0] != "b" || got[1] != "Ä" {
					t.Errorf("classes_ = %#v (%v), want Labels{\"b\", \"Ä\"} (code-point order)", c, err)
				}
			default:
				if got := floats(t, p); len(got) != 2 || got[0] != 10 || got[1] != 20 {
					t.Errorf("predict of a fit on numbers = %v, want [10 20]", got)
				}
			}
		}
		s1, err := rf.Score(x, y)
		if err != nil {
			t.Fatal(err)
		}
		s2, err := r.Score(x, y)
		if err != nil || s1 != s2 || s1 < 0.9 {
			t.Errorf("score %v of the saved forest, %v (%v) of the restored one; want equal and at least 0.9", s1, s2,
				err)
		}
	}
}

func TestShapes(t *testing.T) {
	v := Vector([]int32{1, 2, 3})
	if s := v.Shape(); s[0] != 3 || s[1] != 1 || v.DType() != Int32 {
		t.Errorf("Vector shape %v dtype %d", s, v.DType())
	}
	m := NewMatrix[float64](2, 3)
	m.Data[4] = 7
	if m.At(1, 1) != 7 || len(m.Row(1)) != 3 || m.DType() != Float64 {
		t.Errorf("At / Row / DType of a Matrix")
	}
	tn := &Tensor[float32]{Extents: []int{2, 2, 2}, Data: make([]float32, 8)}
	vw, err := tn.view()
	if err != nil || vw.rows != 2 || vw.cols != 4 || len(vw.extents) != 3 {
		t.Errorf("a 2 x 2 x 2 Tensor's view: %+v, %v", vw, err)
	}
	var nilMatrix *Matrix[float32]
	if vw, err := viewOf(nilMatrix); err != nil || !vw.absent {
		t.Errorf("a nil *Matrix is not an absent array")
	}
}

// ---- ABI 10 (lane A3-GO): one test per capability ----------------------------------------------------------------

// (Deleted, lane g1-size2, wave 6 decision 5: TestOneProcessWideLock, the test of this package's adapterLock /
// lockFor. The process-wide lock is the core's, checked by src/checks/native_tests/process_lock_check.mojo.)

// A REFUSAL'S FIELDS (core/refusal_fields.mojo; gaps-core FOR 3: UnsupportedModel's source): the trailing
// "\n@name: value" lines leave the text and become Fields; a message's own continuation lines stay.
func TestARefusalsFieldLinesBecomeItsFields(t *testing.T) {
	text, fields, _ := splitFields("UnsupportedModel: cannot import\n  op Foo\n@source: /tmp/m.onnx\n@kind: onnx")
	if text != "UnsupportedModel: cannot import\n  op Foo" || fields["source"] != "/tmp/m.onnx" || len(fields) != 2 {
		t.Fatalf("splitFields: %q %v", text, fields)
	}
	if text, fields, problems := splitFields("ValueError: bad"); text != "ValueError: bad" || fields != nil || problems != nil {
		t.Fatalf("splitFields of a plain refusal: %q %v %v", text, fields, problems)
	}
}

// lane thin9-g1 (core10 M2): an import refusal's repeated "problem" lines become Problems in graph order (name, op
// "" for a value, why).
func TestAnImportRefusalsProblemsInOrder(t *testing.T) {
	// (lane del-g1, core12: the class word is UnsupportedModel)
	_, fields, problems := splitFields("UnsupportedModel: 2 nodes of m cannot be imported:\n  a (Foo): no kernel\n  w: no shape" +
		"\n@problem: a\tFoo\tno kernel\n@problem: w\t\tno shape\n@source: m.onnx")
	want := []Problem{{Name: "a", Op: "Foo", Why: "no kernel"}, {Name: "w", Op: "", Why: "no shape"}}
	if len(problems) != 2 || problems[0] != want[0] || problems[1] != want[1] || fields["source"] != "m.onnx" {
		t.Fatalf("problems %v fields %v", problems, fields)
	}
}

// THE REFIT SIZING FLAG (MOJOLEARN_SIZE_FIT_OUTPUT): a second fit_transform on wider X is sized by that X, never by
// the last fit.
func TestARefitIsSizedByItsOwnX(t *testing.T) {
	narrow := fixtureOf(t, "shared").X()
	wide := NewMatrix[float64](narrow.Rows, 5)
	for i := range wide.Data {
		wide.Data[i] = float64(i%7) - 3
	}
	sc, err := NewStandardScaler(StandardScalerParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer sc.Release()
	a, err := sc.FitTransform(narrow)
	if err != nil {
		t.Fatal(err)
	}
	b, err := sc.FitTransform(wide)
	if err != nil {
		t.Fatal(err)
	}
	if a.Cols != narrow.Cols || b.Rows != wide.Rows || b.Cols != 5 {
		t.Errorf("fit_transform gave %d x %d then %d x %d; want %d x %d then %d x 5", a.Rows, a.Cols, b.Rows, b.Cols,
			narrow.Rows, narrow.Cols, wide.Rows)
	}
}

// fitted3 is a KMeans of three clusters fitted on the shared fixture (random_state 0).
func fitted3(t *testing.T) (*KMeans, *Matrix[float64]) {
	t.Helper()
	x := fixtureOf(t, "shared").X()
	km, err := NewKMeans(KMeansParams{NClusters: Some(3), RandomState: Some(0)})
	if err != nil {
		t.Fatal(err)
	}
	if err := km.Fit(x); err != nil {
		t.Fatal(err)
	}
	return km, x
}

// The training digest (mojolearn_member_training_digest) and numeric_mode_used / vendor_used (mojolearn_member_used).
func TestTrainingDigestAndWhatTheModelRunsOn(t *testing.T) {
	col, err := Column()
	if err != nil {
		t.Fatal(err)
	}
	km, _ := fitted3(t)
	defer km.Release()
	d, err := km.TrainingDigest()
	if col.NumericMode == "fast" {
		if err == nil {
			t.Errorf("a fast library answered a training digest %q", d)
		}
	} else if err != nil || len(d) != 64 || strings.Trim(d, "0123456789abcdef") != "" {
		t.Errorf("TrainingDigest = %q, %v; want 64 lowercase hex digits", d, err)
	}
	if mode, err := km.RuntimeNumericMode(); err != nil || mode != col.NumericMode {
		t.Errorf("NumericModeUsed = %q, %v; the library's column is %q", mode, err, col.NumericMode)
	}
	if vendor, err := km.RuntimeVendor(); err != nil || vendor != col.Vendor {
		t.Errorf("VendorUsed = %q, %v; the library's column is %q", vendor, err, col.Vendor)
	}
	if v, err := CoreVersion(); err != nil || v == "" {
		t.Errorf("CoreVersion = %q, %v", v, err)
	}
}

// MODEL FILES (mojolearn_model_save / _load / _format): the bytes round-trip, through memory and through a file, and
// the loaded model predicts as the saved one.
func TestModelFilesRoundTrip(t *testing.T) {
	km, x := fitted3(t)
	defer km.Release()
	want, err := km.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	data, err := km.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	if tag, err := ModelFormat(data); err != nil || !strings.HasPrefix(tag, "mojolearn-") {
		t.Errorf("ModelFormat = %q, %v; want a mojolearn-... tag", tag, err)
	}
	path := t.TempDir() + "/kmeans.mojolearn"
	if err := km.WriteFile(path); err != nil {
		t.Fatal(err)
	}
	fromBytes, err := LoadKMeans(data)
	if err != nil {
		t.Fatal(err)
	}
	defer fromBytes.Release()
	fromFile, err := LoadKMeansFile(path)
	if err != nil {
		t.Fatal(err)
	}
	defer fromFile.Release()
	for _, m := range []*KMeans{fromBytes, fromFile} {
		got, err := m.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		for i := range want.Data {
			if got.Data[i] != want.Data[i] {
				t.Fatalf("a loaded KMeans predicts %v, the saved one %v", got.Data, want.Data)
			}
		}
	}
	if _, err := LoadKMeans([]byte("not a model file")); err == nil {
		t.Errorf("bytes that are no model file were loaded")
	}
}

// CLONE (mojolearn_estimator_clone): a new unfitted model of the same parameters, independent of its source.
func TestCloneIsUnfittedWithTheSameParameters(t *testing.T) {
	km, x := fitted3(t)
	defer km.Release()
	c, err := km.Clone()
	if err != nil {
		t.Fatal(err)
	}
	defer c.Release()
	if v, err := c.Param("n_clusters"); err != nil || v != int64(3) {
		t.Errorf("the clone's n_clusters = %#v, %v; want int64(3)", v, err)
	}
	if _, err := c.Predict(x); err == nil {
		t.Errorf("the clone predicted before its fit")
	}
	if err := c.Fit(x); err != nil {
		t.Fatal(err)
	}
	a, _ := km.Predict(x)
	b, err := c.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	for i := range a.Data {
		if a.Data[i] != b.Data[i] {
			t.Fatalf("the clone fitted on the same X with the same seed predicts %v, its source %v", b.Data, a.Data)
		}
	}
}

// ATTRIBUTE SHAPE BY STATE (mojolearn_estimator_attribute_shape): GaussianMixture's covariances_ is k x d x d for
// covariance_type 'full' and k x d for 'diag'.
func TestAnAttributeShapedByTheState(t *testing.T) {
	x := fixtureOf(t, "shared").X()
	for _, c := range []struct {
		kind string
		want []int
	}{{"full", []int{2, x.Cols, x.Cols}}, {"diag", []int{2, x.Cols}}} {
		gm, err := NewGaussianMixture(GaussianMixtureParams{NComponents: Some(2), CovarianceType: Some(c.kind),
			RandomState: Some(0)})
		if err != nil {
			t.Fatal(err)
		}
		defer gm.Release()
		if err := gm.Fit(x); err != nil {
			t.Fatal(err)
		}
		cov, err := gm.Covariances()
		if err != nil {
			t.Fatal(err)
		}
		shape, err := gm.AttributeShape("covariances_")
		if err != nil {
			t.Fatal(err)
		}
		if fmt.Sprint(cov.Extents) != fmt.Sprint(c.want) || fmt.Sprint(shape) != fmt.Sprint(c.want) {
			t.Errorf("covariance_type %s: covariances_ %v, AttributeShape %v; want %v", c.kind, cov.Extents, shape,
				c.want)
		}
	}
}

// get_feature_names_out (the NAMES form: one TEXT field of a RESULT, as Labels).
func TestGetFeatureNamesOut(t *testing.T) {
	x := fixtureOf(t, "shared").X()
	pca, err := NewPCA(PCAParams{NComponents: Some(Int(2))})
	if err != nil {
		t.Fatal(err)
	}
	defer pca.Release()
	if err := pca.Fit(x); err != nil {
		t.Fatal(err)
	}
	names, err := pca.GetFeatureNamesOut()
	if err != nil {
		t.Fatal(err)
	}
	if len(names) != 2 || names[0] != "pca0" || names[1] != "pca1" {
		t.Errorf("GetFeatureNamesOut = %#v; want Labels{\"pca0\", \"pca1\"}", names)
	}
}

// A SPLITTER (role splitter, no fit) and its RESULT methods: every row is tested once over the folds.
func TestASplittersFolds(t *testing.T) {
	x := fixtureOf(t, "shared").X()
	kf, err := NewKFold(KFoldParams{NSplits: Some(3)})
	if err != nil {
		t.Fatal(err)
	}
	defer kf.Release()
	folds, err := kf.Split(x, nil)
	if err != nil {
		t.Fatal(err)
	}
	// thin4-g1: the core answers the (train, test) pairs
	seen := 0
	for _, p := range folds {
		seen += len(floats(t, p[1]))
	}
	if len(folds) != 3 || seen != x.Rows {
		t.Errorf("split's %d pairs hold %d test rows; want 3 pairs and the %d rows, each once", len(folds), seen, x.Rows)
	}
	n, err := kf.GetNSplits(nil, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got, ok := n.Get("n_splits"); !ok || fmt.Sprint(floats(t, got.Array)) != "[3]" {
		t.Errorf("get_n_splits = %v; want 3", n)
	}
}

// THE CONTAINER PROTOCOL (__len__ / __getitem__ / __iter__ as Len / At / Items): a grid of 2 x 3 candidates.
func TestAContainersProtocol(t *testing.T) {
	g, err := NewParameterGrid(ParameterGridParams{ParamGrid: Some([]Grid{{0, "a", []Value{Int(1), Int(2)}},
		{0, "b", []Value{Str("x"), Str("y"), Str("z")}}})})
	if err != nil {
		t.Fatal(err)
	}
	defer g.Release()
	if n, err := g.Len(); err != nil || n != 6 {
		t.Errorf("Len = %d, %v; want 6", n, err)
	}
	last, err := g.At(-1)
	if err != nil || len(last) == 0 {
		t.Errorf("At(-1) = %v, %v; want its fields", last, err)
	}
	if all, err := g.Items(); err != nil || len(all) == 0 {
		t.Errorf("Items = %v, %v; want its fields", all, err)
	}
}

// get_params' ELEMENTS (mojolearn_estimator_get_param_items): a tuple comes back whole.
func TestParamReadsATuplesElements(t *testing.T) {
	mm, err := NewMinMaxScaler(MinMaxScalerParams{FeatureRange: Some([]float64{0, 2})})
	if err != nil {
		t.Fatal(err)
	}
	defer mm.Release()
	v, err := mm.Param("feature_range")
	if got, ok := v.([]float64); err != nil || !ok || len(got) != 2 || got[0] != 0 || got[1] != 2 {
		t.Errorf("Param(feature_range) = %#v, %v; want []float64{0, 2}", v, err)
	}
}

// THE INTEGERS AND TEXTS VALUE KINDS as the header lays them out: INTEGERS' tuple points at the exact int64 words;
// TEXTS' text at the NUL-ended items back to back; a text holding a NUL is refused before the core.
func TestIntegersAndTextsArePackedAsTheHeaderSays(t *testing.T) {
	big := int64(1)<<60 + 1
	p, err := pack([]string{"a", "b"}, []Value{Integers(3, big), Texts("x", "yz")})
	if err != nil {
		t.Fatal(err)
	}
	defer p.free()
	if int64(p.kinds[0]) != 11 || int64(p.kinds[1]) != 12 || int64(p.integers[0]) != 2 || int64(p.integers[1]) != 2 {
		t.Fatalf("kinds %v counts %v; want 11, 12 and 2, 2", p.kinds, p.integers)
	}
	words := unsafe.Slice((*int64)(unsafe.Pointer(p.tuples[0])), 2)
	if words[0] != 3 || words[1] != big {
		t.Errorf("INTEGERS words %v; want [3 %d] exactly", words, big)
	}
	if got := string(unsafe.Slice((*byte)(unsafe.Pointer(p.texts[1])), 6)); got != "x\x00yz\x00" {
		t.Errorf("TEXTS bytes %q", got)
	}
	if _, err := pack([]string{"c"}, []Value{Texts("a\x00b")}); err == nil {
		t.Errorf("a text holding a NUL byte was packed")
	}
}

// A CSR matrix is one descriptor over its slices (no copy), its three buffers pinned for the call; a CSR whose row
// pointers do not match its rows is refused before the core.
func TestACSRIsOneDescriptor(t *testing.T) {
	s := &CSR{Rows: 2, Cols: 3, Indptr: []int64{0, 1, 3}, Indices: []int64{2, 0, 1}, Data: []float64{1, 2, 3}}
	v, err := viewOf(s)
	if err != nil || v.rows != 2 || v.cols != 3 || v.dtype != 1024 || len(v.pins) != 3 || v.ptr == nil {
		t.Errorf("a 2 x 3 CSR's view: %+v, %v; want dtype MOJOLEARN_LAYOUT_SPARSE (1024) and three pinned buffers", v,
			err)
	}
	if _, err := viewOf(&CSR{Rows: 3, Cols: 3, Indptr: []int64{0, 1}, Indices: []int64{0}}); err == nil {
		t.Errorf("a CSR of 3 rows and 2 row pointers was admitted")
	}
}

// set_params on a FITTED model keeps its fit (ABI 10): the new value is read back and the model still transforms.
func TestSetParamsKeepsTheFit(t *testing.T) {
	x := fixtureOf(t, "shared").X()
	sc, err := NewStandardScaler(StandardScalerParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer sc.Release()
	if err := sc.Fit(x); err != nil {
		t.Fatal(err)
	}
	if err := sc.SetParams(Set("with_mean", false)); err != nil {
		t.Fatal(err)
	}
	if v, err := sc.Param("with_mean"); err != nil || v != false {
		t.Errorf("with_mean after SetParams = %#v, %v; want false", v, err)
	}
	if _, err := sc.Transform(x); err != nil {
		t.Errorf("the model lost its fit at SetParams: %v", err)
	}
}

// A PARTIAL FIT ON TEXT LABELS (ABI 10): classes at the first call (Classes), none at the next; predict answers the
// labels.
func TestPartialFitOnTextLabels(t *testing.T) {
	fx := fixtureOf(t, "shared")
	x, ty := fx.X(), textLabels(fx.yCodes)
	nb, err := NewGaussianNB(GaussianNBParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer nb.Release()
	if err := nb.PartialFit(x, ty, Classes(Texts("b", "Ä"))); err != nil {
		t.Fatal(err)
	}
	if err := nb.PartialFit(x, ty); err != nil {
		t.Fatal(err)
	}
	p, err := nb.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	if got, ok := p.(Labels); !ok || len(got) != fx.rows {
		t.Errorf("predict after partial fits on text gave %T; want %d Labels", p, fx.rows)
	}
}

// A TEXT y FOR TRANSFORM and a method without X (ABI 10): LabelEncoder fits on y alone and transforms text labels to
// their codes.
func TestALabelTransformerTakesTextWithoutX(t *testing.T) {
	le, err := NewLabelEncoder(LabelEncoderParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer le.Release()
	if err := le.Fit(Labels{"b", "a", "b"}); err != nil {
		t.Fatal(err)
	}
	codes, err := le.Transform(Labels{"a", "b"})
	if err != nil {
		t.Fatal(err)
	}
	// (a label-set method answers its named outputs: the codes are the first)
	if len(codes) == 0 || codes[0].Array == nil || fmt.Sprint(floats(t, codes[0].Array)) != "[0 1]" {
		t.Errorf("transform of a, b = %v; want [0 1]", codes)
	}
}

// ---- audit-a3-go: the cases the lane's tests did not hold ---------------------------------------------------------

// A CSR where the core takes no sparse matrix (KMeans' fit X, a regressor's y) reaches the core with its buffers
// pinned and is refused there in words: an *Error, never a cgo panic (y's descriptor was passed unpinned before).
func TestACSRWhereNoSparseIsTakenIsRefusedInWords(t *testing.T) {
	x := fixtureOf(t, "shared").X()
	s := &CSR{Rows: 2, Cols: 3, Indptr: []int64{0, 1, 3}, Indices: []int64{2, 0, 1}, Data: []float64{1, 2, 3}}
	// (the escape by name beside the typed struct: Set by the struct's field of that name)
	km, err := NewKMeans(KMeansParams{}, Set("n_clusters", 2))
	if err != nil {
		t.Fatal(err)
	}
	defer km.Release()
	if err := km.Fit(s); err == nil {
		t.Errorf("KMeans fitted on a CSR, which its fit does not take")
	} else if _, ok := err.(*Error); !ok {
		t.Errorf("KMeans.Fit(CSR): want an *Error, got %T: %v", err, err)
	}
	lr, err := NewLinearRegression(LinearRegressionParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer lr.Release()
	if err := lr.Fit(x, s); err == nil {
		t.Errorf("LinearRegression fitted on a CSR y")
	} else if _, ok := err.(*Error); !ok {
		t.Errorf("LinearRegression.Fit(X, CSR): want an *Error, got %T: %v", err, err)
	}
}

// Load<Estimator> of a model file of another estimator's family is refused (and the state it loaded is freed): a
// KMeans file is no StandardScaler, though the core loads it as the KMeans it is.
func TestLoadRefusesAFileOfAnotherFamily(t *testing.T) {
	km, _ := fitted3(t)
	defer km.Release()
	data, err := km.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	if sc, err := LoadStandardScaler(data); err == nil {
		_ = sc.Release()
		t.Errorf("a KMeans model file loaded as a StandardScaler")
	} else if _, ok := err.(*Error); !ok {
		t.Errorf("want an *Error, got %T: %v", err, err)
	}
}

// WriteFile replaces path only with a whole file: a write that fails (path is a directory) leaves no temporary file
// beside it and the directory as it was; a write that succeeds loads back.
func TestWriteFileLeavesNoCutFile(t *testing.T) {
	km, x := fitted3(t)
	defer km.Release()
	dir := t.TempDir()
	taken := filepath.Join(dir, "taken")
	if err := os.Mkdir(taken, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(taken, "keep"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := km.WriteFile(taken); err == nil {
		t.Errorf("WriteFile over a directory succeeded")
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 || entries[0].Name() != "taken" || !entries[0].IsDir() {
		names := make([]string, 0, len(entries))
		for _, e := range entries {
			names = append(names, e.Name())
		}
		t.Errorf("after a failed WriteFile the directory holds %v; want only the directory \"taken\"", names)
	}
	path := filepath.Join(dir, "km.mojolearn")
	if err := km.WriteFile(path); err != nil {
		t.Fatal(err)
	}
	back, err := LoadKMeansFile(path)
	if err != nil {
		t.Fatal(err)
	}
	defer back.Release()
	if _, err := back.Predict(x); err != nil {
		t.Errorf("the written file does not predict: %v", err)
	}
}

// ---- audit-w2-gen ------------------------------------------------------------------------------------------------

// THE LENT RULE (capi/mojolearn_core.h MOJOLEARN_VALUE_LENT 256): an array value of a construction is flagged LENT and
// pinned with a pin of its own; a name given twice lends the last only; another holder (a clone, a meta-estimator, a
// handed-out state) pins the same buffer under its own pin (pinLent).
func TestLentValuesAreFlaggedAndPinned(t *testing.T) {
	// lane adapters-thin (row 9): EVERY float64 ARRAY is lent (the caller's own row-major slice; the core decides view
	// or copy); an INTEGERS value goes without the flag (the core copies it)
	big := make([]float64, 64)
	keys := []string{"a", "b", "c", "d"}
	values := []Value{VectorValue(big), Str("x"), Integers(4, 5), VectorValue([]float64{1, 2, 3})}
	p, err := pack(keys, values)
	if err != nil {
		t.Fatal(err)
	}
	defer p.free()
	lent := lend(p, keys, values)
	if int64(p.kinds[0]) != 6|256 || int64(p.kinds[1]) != 3 || int64(p.kinds[2]) != 11 || int64(p.kinds[3]) != 6|256 {
		t.Errorf("kinds %v; want ARRAY|LENT, TEXT, INTEGERS, ARRAY|LENT", p.kinds)
	}
	if len(lent) != 2 || lent["a"] == nil || &lent["a"].value.tuple[0] != &big[0] {
		t.Fatalf("lent %v; want a and d, the caller's own slices", lent)
	}
	held := pinLent(nil, lent, "nested:")
	if len(held) != 2 || held["nested:a"] == nil || held["nested:a"].pin == lent["a"].pin {
		t.Errorf("pinLent %v; want its own pin per value under the prefix", held)
	}
	unpinAll(held)
	unpinAll(lent)

	twice := []string{"a", "a"}
	again := []Value{VectorValue(make([]float64, 64)), VectorValue(make([]float64, 64))}
	q, err := pack(twice, again)
	if err != nil {
		t.Fatal(err)
	}
	defer q.free()
	l2 := lend(q, twice, again)
	if int64(q.kinds[0]) != 6 || int64(q.kinds[1]) != 6|256 || len(l2) != 1 || l2["a"].index != 1 {
		t.Errorf("a name given twice: kinds %v, lent %v; want only the last lent", q.kinds, l2)
	}
	unpinAll(l2)
}

// lane adapt2: one light case per second-wave form (a "lent" param at any size, tuple texts, the digest encoder, held
// arrays bound at New and stepped in place, a class's constant).
func TestTheSecondWaveForms(t *testing.T) {
	keys := []string{"a", "b"}
	// lane adapters-thin (row 9): every ARRAY is lent, whatever its size (the core decides view or copy)
	values := []Value{VectorValue([]float64{1, 2}), VectorValue([]float64{1, 2, 3})}
	p, err := pack(keys, values)
	if err != nil {
		t.Fatal(err)
	}
	defer p.free()
	lent := lend(p, keys, values)
	if int64(p.kinds[0]) != 6|256 || int64(p.kinds[1]) != 6|256 || len(lent) != 2 {
		t.Errorf("kinds %v; want both lent", p.kinds)
	}
	unpinAll(lent)

	tt := TupleTexts([]string{"w", "1"}, []string{"b", "2"})
	if tt.kind != 12 || len(tt.texts) != 2 || tt.texts[0] != "w\x1f1" || tt.texts[1] != "b\x1f2" {
		t.Errorf("TupleTexts %+v; want TEXTS of the joined fields", tt)
	}

	// lane adapters-thin (row 6): digest(value) is ONE TREE (bytes raw, an ARRAY node's word its item index)
	raw := &Matrix[uint8]{Rows: 1, Cols: 2, Data: []uint8{1, 2}}
	whole, tree, items, err := digestTree([]any{nil, true, 3, "ab", []byte{0, 1}, 1.0,
		ValueDict([]string{"k"}, []Value{treeLeaf(23, "", 0)}), map[string]any{"a": raw}})
	if err != nil || whole != nil || len(items) != 1 {
		t.Fatalf("digestTree: %v %v %d", err, whole, len(items))
	}
	td := &treeData{}
	if err := td.node(tree); err != nil {
		t.Fatal(err)
	}
	// thin4-g1: the BYTES leaf goes raw, word 2 = its count + 1 (the core writes the hex)
	if td.words[0] != 20|8<<8 || td.words[10] != 24 || td.words[11] != 3 || td.words[18] != 23 || td.words[24] != 23 ||
		td.words[25] != 0 {
		t.Errorf("digestTree words %v", td.words)
	}
	// thin-g1 audit: the texts are PRE-ORDER, one per node, as the header's TREE layout reads them and as the C++ and
	// Rust packers write them (a container's "" before its children's texts; the old Go packer wrote it after them)
	if got, want := string(td.texts), "\x00\x00\x00\x00ab\x00\x00\x01\x00\x00\x00k\x00\x00\x00a\x00\x00"; got != want {
		t.Errorf("digestTree texts %q; want %q", got, want)
	}
	// thin2-g1: a TEXT leaf ("ab", the keys "k" and "a") carries its byte length + 1 in word 2
	if td.words[8] != 3 || td.words[9] != 3 || td.words[17] != 2 || td.words[23] != 2 {
		t.Errorf("digestTree TEXT words %v; want word 2 = byte length + 1", td.words)
	}
	// a text and a key holding NUL travel whole (the core reads the stated length); a big int's digits stay NUL-ended
	nul := &treeData{}
	if err := nul.node(ValueList(Str("a\x00b"), ValueDict([]string{"k\x00"}, []Value{None()}))); err != nil {
		t.Fatal(err)
	}
	if nul.words[3] != 4 || nul.words[7] != 3 || string(nul.texts) != "\x00a\x00b\x00\x00k\x00\x00\x00" {
		t.Errorf("NUL texts: words %v texts %q", nul.words, nul.texts)
	}
	if err := (&treeData{}).node(treeLeaf(25, "1\x00", 0)); err == nil {
		t.Errorf("a NUL-ended leaf holding NUL was packed")
	}
	if _, err := pack([]string{"s"}, []Value{Str("a\x00b")}); err == nil {
		t.Errorf("a TEXT parameter holding a NUL byte was packed")
	}
	if w, _, _, _ := digestTree(&Matrix[float64]{Rows: 1, Cols: 2, Data: []float64{1, 2}}); w == nil {
		t.Errorf("a float64 array is digested whole")
	}

	params := &Matrix[float32]{Rows: 1, Cols: 3, Data: []float32{0.5, -1, 0.25}}
	grads := &Matrix[float32]{Rows: 1, Cols: 3, Data: []float32{0.25, 0.5, -0.5}}
	opt, err := NewSGD([]Array{params}, SGDParams{Lr: Some(0.5)})
	if err != nil {
		t.Fatal(err)
	}
	defer opt.Release()
	if _, err := opt.Step([]Array{grads}); err != nil {
		t.Fatal(err)
	}
	if params.Data[0] != 0.375 || params.Data[1] != -1.25 || params.Data[2] != 0.5 {
		t.Errorf("SGD step %v; want the held params stepped in place", params.Data)
	}
	if k, _ := (&ConstantLR{}).Kind(); k != "constant" {
		t.Errorf("ConstantLR kind %q; want the class's constant", k)
	}
}

// decision (o): a y GIVEN and empty is a non-NULL pointer with 0 rows (Python's y=[]); a nil y is NULL.
func TestAGivenEmptyYIsNotAMissingOne(t *testing.T) {
	for _, y := range []Array{Labels{}, NewMatrix[float64](0, 1)} {
		v, err := yViewOf(y)
		if err != nil || v.absent || v.ptr == nil || v.rows != 0 {
			t.Errorf("%T given empty: %+v, %v; want a non-NULL pointer with 0 rows", y, v, err)
		}
	}
	if v, err := yViewOf(nil); err != nil || !v.absent || v.ptr != nil {
		t.Errorf("a nil y: %+v, %v; want NULL", v, err)
	}
}

// A RESULT's warnings ride on one Outputs entry (Outputs.Warnings); the outputs are read by name as before.
func TestOutputsCarryTheCallsWarnings(t *testing.T) {
	o := Outputs{{Name: "a", Scalar: 1}, {Absent: true, Warnings: []Warning{{Category: "UserWarning", Text: "w"}}}}
	if w := o.Warnings(); len(w) != 1 || w[0].Category != "UserWarning" {
		t.Errorf("Warnings = %v", w)
	}
	if x, ok := o.Get("a"); !ok || x.Scalar != 1 {
		t.Errorf("Get(a) = %v, %v", x, ok)
	}
	if (Outputs{{Name: "a"}}).Warnings() != nil {
		t.Errorf("an Outputs without warnings answered some")
	}
}

// A model named from one goroutine while others read its name and call it: every field the runtime reads is read
// under the model's lock (run with go test -race).
func TestNamingAModelWhileOthersUseItIsNoRace(t *testing.T) {
	km, x := fitted3(t)
	defer km.Release()
	var wg sync.WaitGroup
	for i := 0; i < 4; i++ {
		wg.Add(2)
		go func() {
			defer wg.Done()
			_ = km.EstimatorName()
			if _, err := km.Predict(x); err != nil {
				t.Errorf("predict: %v", err)
			}
		}()
		go func() {
			defer wg.Done()
			km.WithEstimatorName("KMeans")
		}()
	}
	wg.Wait()
	if km.EstimatorName() != "KMeans" {
		t.Errorf("EstimatorName = %q; want KMeans", km.EstimatorName())
	}
}

// lane last-g1 (core11): a function's array list sends a nil item (Python's None) as no array, so the core answers it
// in the list's words, and a named list's item of Name "" under the list's key alone (resample(*arrays)). No library
// call: the arrays as the call would pass them.
func TestAListsNoneItemIsSentAndAnUnnamedItemTakesTheListKey(t *testing.T) {
	got := appendNamed(nil, "arrays", []NamedArray{{"", Vector([]float64{1, 2})}, {"b", nil}}, rankAsGiven)
	got = appendList(got, "coeffs", []Array{nil}, rankAsGiven)
	if len(got) != 3 || got[0].name != "arrays" || got[1].name != "arrays.b" || got[2].name != "coeffs" {
		t.Fatalf("keys %v", got)
	}
	for _, k := range []int{1, 2} {
		v, err := viewOf(got[k].array)
		if err != nil || v.absent || v.ptr != nil || len(v.extents) != 0 || !v.tensor {
			t.Errorf("item %d: a None item must be sent as no array of rank 0, got %+v (%v)", k, v, err)
		}
	}
}

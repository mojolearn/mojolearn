// SPDX-License-Identifier: Apache-2.0

// The runtime's own tests (lane A-GO): handle release and a double Close, a closed or nil model refused in words,
// the core's error text and its Kind, a float32 X read as it is beside a float64 X the core casts, a Matrix whose
// Data does not match its shape refused before the core, a nested estimator value, models used from several
// goroutines at once, the text buffer protocol, query-method sizing, Save / Restore on numeric and text labels. Expectations come from the core's texts as the R tests state them
// (r/mojolearn/tests/testthat/test-conformance.R) and from the pass-3 contract
// (docs/plans/C_LIBRARY_PASS3_SPEC.md 9.1 D3).

package mojolearn

import (
	"runtime"
	"strings"
	"sync"
	"testing"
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

func TestErrorCarriesTheCoreText(t *testing.T) {
	// the core's words, as r/mojolearn/tests/testthat/test-conformance.R:62-63 states them
	_, err := NewStandardScaler(With("with_maen", Bool(false)))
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
	s, err := NewStandardScaler()
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Fit(x); err != nil {
		t.Fatal(err)
	}
	if err := s.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := s.Close(); err != nil {
		t.Fatalf("a second Close: %v", err)
	}
	expectOwnRefusal(t, s.Fit(x), "ValueError", "this StandardScaler was closed")
	_, err = s.Transform(x)
	expectOwnRefusal(t, err, "ValueError", "was closed")
	_, err = s.Digest()
	expectOwnRefusal(t, err, "ValueError", "was closed")
	_, err = s.Attribute("mean_")
	expectOwnRefusal(t, err, "ValueError", "was closed")
}

func TestNilModel(t *testing.T) {
	var s *StandardScaler
	expectOwnRefusal(t, s.Fit(fixtureOf(t, "shared").X()), "ValueError", "a nil model")
}

func TestUnreachableModelsAreFreed(t *testing.T) {
	// 1,000 models made and dropped: each finalizer frees its state once
	x := fixtureOf(t, "shared").X()
	for i := 0; i < 1000; i++ {
		s, err := NewStandardScaler()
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
	s, err := NewStandardScaler()
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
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
	a, err := NewStandardScaler()
	if err != nil {
		t.Fatal(err)
	}
	defer a.Close()
	b, err := NewStandardScaler()
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()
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
	s, err := NewStandardScaler()
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	bad := &Matrix[float32]{Rows: 2, Cols: 2, Data: make([]float32, 3)}
	expectOwnRefusal(t, s.Fit(bad), "ValueError", "a 2 x 2 Matrix holds 3 elements")
}

// A text label holding a NUL byte cannot travel in the TEXT form (capi/mojolearn_core.h "THE LABELS RULE": "a label
// containing a NUL byte cannot be passed"): refused before the core, naming the label.
func TestALabelHoldingANULByteIsRefusedBeforeTheCore(t *testing.T) {
	rf, err := NewRandomForestClassifier()
	if err != nil {
		t.Fatal(err)
	}
	defer rf.Close()
	x := NewMatrix[float64](2, 1)
	expectOwnRefusal(t, rf.Fit(x, Labels{"a", "b\x00c"}), "ValueError", "label 1 holds a NUL byte")
}

func TestNestedEstimatorValues(t *testing.T) {
	closed, err := NewStandardScaler()
	if err != nil {
		t.Fatal(err)
	}
	_ = closed.Close()
	_, err = NewKMeans(With("n_clusters", Nested(closed)))
	expectOwnRefusal(t, err, "ValueError", "a closed StandardScaler was given as an estimator value")
	live, err := NewStandardScaler()
	if err != nil {
		t.Fatal(err)
	}
	defer live.Close()
	_, err = NewKMeans(With("random_state", NestedList(Item(live), NamedItem("b", live))))
	expectOwnRefusal(t, err, "TypeError", "all (name, estimator) pairs or all estimators")
	// a parameter that takes no estimator refuses one in the reader's words (docs/plans/C_LIBRARY_PASS3_SPEC.md 9.1
	// D3; core/member_schema.mojo "is an estimator, which <param> does not take"): the handle reached the core and
	// came back as an *Error, not a crash. n_clusters is checked at its stage, fit_xy (core/schema/kmeans.json, as
	// scikit-learn's KMeans validates in fit), so the construction keeps the value and the FIT refuses it, as
	// capi/tests/smoke_p3w1.h w1_handles_case states it (audit P3-W1-AUDIT, 480d848c49)
	km, err := NewKMeans(With("n_clusters", Nested(live)))
	if err != nil {
		t.Fatalf("KMeans(n_clusters=<estimator>) is refused at its fit, not at construction: %v", err)
	}
	defer km.Close()
	expectOwnRefusal(t, km.Fit(fixtureOf(t, "shared").X()), "TypeError", "is an estimator, which n_clusters does not take")
}

func TestModelsOnSeveralGoroutines(t *testing.T) {
	x := fixtureOf(t, "shared").X()
	shared, err := NewKMeans(KMeansNClusters(2), KMeansRandomState(0))
	if err != nil {
		t.Fatal(err)
	}
	defer shared.Close()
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
			s, err := NewStandardScaler()
			if err != nil {
				errs <- err
				return
			}
			defer s.Close()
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
	km, err := NewKMeans()
	if err != nil {
		t.Fatal(err)
	}
	defer km.Close()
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
	nb, err := NewGaussianNB()
	if err != nil {
		t.Fatal(err)
	}
	defer nb.Close()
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
	knn, err := NewKNeighborsClassifier(With("n_neighbors", Int(3)))
	if err != nil {
		t.Fatal(err)
	}
	defer knn.Close()
	if err := knn.Fit(x, y); err != nil {
		t.Fatal(err)
	}
	md, err := coreMethod("KNeighborsClassifier", "kneighbors")
	if err != nil {
		t.Fatal(err)
	}
	xv, _ := x.view()
	knn.mu.Lock()
	_, _, err = knn.output(md, md.op, md.queryFlags(), xv, 0)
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
	km, err := NewKMeans(KMeansNClusters(2), KMeansRandomState(7))
	if err != nil {
		t.Fatal(err)
	}
	defer km.Close()
	if err := km.Fit(fx.X()); err != nil {
		t.Fatal(err)
	}
	saved, err := km.Save()
	if err != nil {
		t.Fatalf("Save: %v", err)
	}
	back, err := RestoreKMeans(saved)
	if err != nil {
		t.Fatalf("RestoreKMeans: %v", err)
	}
	defer back.Close()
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
		da, _ := km.Digest()
		db, err := back.Digest()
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
	plain := &SavedState{Estimator: saved.Estimator, ABI: saved.ABI, SchemaHash: saved.SchemaHash,
		Classes: saved.Classes, Blocks: saved.Blocks, Labels: saved.Labels, LabelsDType: saved.LabelsDType,
		LabelsCount: saved.LabelsCount, Options: []Option{KMeansNClusters(2), KMeansRandomState(7)}}
	carried, err := RestoreKMeans(plain)
	if err != nil {
		t.Fatalf("RestoreKMeans of the plain fields with the options given again: %v", err)
	}
	defer carried.Close()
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
		rf, err := NewRandomForestClassifier(RandomForestClassifierNEstimators(10), RandomForestClassifierRandomState(0))
		if err != nil {
			t.Fatal(err)
		}
		defer rf.Close()
		if err := rf.Fit(x, y); err != nil {
			t.Fatalf("fit on %T labels: %v", y, err)
		}
		s, err := rf.Save()
		if err != nil {
			t.Fatalf("Save of a fit on %T labels: %v", y, err)
		}
		if s.Labels == nil || s.LabelsCount != 2 {
			t.Errorf("a fit on %T labels saved %d labels (%v)", y, s.LabelsCount, s.Labels)
		}
		r, err := RestoreRandomForestClassifier(s)
		if err != nil {
			t.Fatalf("RestoreRandomForestClassifier of a fit on %T labels: %v", y, err)
		}
		defer r.Close()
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

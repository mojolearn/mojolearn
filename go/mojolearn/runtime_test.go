// SPDX-License-Identifier: Apache-2.0

// The runtime's own tests (lane A-GO): handle release and a double Close, a closed or nil model refused in words,
// the core's error text and its Kind, a float32 X read as it is beside a float64 X the core casts, a Matrix whose
// Data does not match its shape refused before the core, a nested estimator value, models used from several
// goroutines at once. Expectations come from the core's texts as the R tests state them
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

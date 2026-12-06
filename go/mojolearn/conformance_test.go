// SPDX-License-Identifier: Apache-2.0

// Replays the language-neutral conformance cases (capi/tests/conformance.json and
// capi/tests/function_conformance.json, as Go data in conformance_generated_test.go), as the R package's
// tests/testthat/test-conformance.R replays them: every estimator constructs with its defaults; one invalid value
// per estimator is refused with the core's exact text at the stage Python refuses it; an unknown fit keyword is
// refused in Python's words; numeric labels are the core's; a target axis; the library's column, device and
// numeric_mode by its rule; the fitted digest. Every expected text comes from the JSON (the core's words).

package mojolearn

import (
	"math"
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
	if info.fit.yLabels {
		return Vector(fx.yCodes)
	}
	return Vector(fx.y)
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
	if k := kindOf(want); k != "" && e.Kind != k {
		t.Errorf("want Kind %q, got %q (%s)", k, e.Kind, e.Text)
	}
}

func mustModel(t *testing.T, name string, opts []Option) *Model {
	t.Helper()
	m, err := newModel(name, opts)
	if err != nil {
		t.Fatalf("%s: %v", name, err)
	}
	t.Cleanup(func() {
		if err := m.Close(); err != nil {
			t.Errorf("%s: Close: %v", name, err)
		}
	})
	return m
}

// floats is an output's values as float64 (the tests compare labels whatever their dtype).
func floats(t *testing.T, a Array) []float64 {
	t.Helper()
	switch m := a.(type) {
	case *Matrix[float64]:
		return m.Data
	case *Matrix[float32]:
		out := make([]float64, len(m.Data))
		for i, v := range m.Data {
			out[i] = float64(v)
		}
		return out
	case *Matrix[int64]:
		out := make([]float64, len(m.Data))
		for i, v := range m.Data {
			out[i] = float64(v)
		}
		return out
	case *Matrix[int32]:
		out := make([]float64, len(m.Data))
		for i, v := range m.Data {
			out[i] = float64(v)
		}
		return out
	}
	t.Fatalf("an output of type %T", a)
	return nil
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
			info := infoOf(t, c.estimator)
			fx := fixtureOf(t, c.fixture)
			mustModel(t, c.estimator, c.construct)
			// a served estimator with no refusal the generic case can state (skip kind no_refusal)
			if c.refusal == nil {
				return
			}
			params := withParam(c.construct, c.refusal.param, c.refusal.value)
			if c.refusal.stage == "construct" {
				m, err := newModel(c.estimator, params)
				if err == nil {
					_ = m.Close()
				}
				expectRefusal(t, err, c.refusal.text)
				return
			}
			m := mustModel(t, c.estimator, params)
			_, err := m.fit(info.fit, fx.X(), caseY(info, fx), nil)
			expectRefusal(t, err, c.refusal.text)
		})
	}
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
			_ = m.Close()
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
			info := infoOf(t, c.estimator)
			fx := fixtureOf(t, c.fixture)
			x := fx.X()
			m := mustModel(t, c.estimator, c.construct)
			_, err := m.fit(info.fit, x, caseY(info, fx), []CallOption{Keyword("bogus", Bool(true))})
			expectRefusal(t, err, c.unknownKeyword)
			predict := info.method("predict")
			if c.labels {
				// numeric labels: the core encodes them, predicts them back and keeps classes_
				labels := make([]float64, len(fx.yCodes))
				for i, v := range fx.yCodes {
					labels[i] = 10 * float64(v)
				}
				fitted := mustModel(t, c.estimator, c.construct)
				if _, err := fitted.fit(info.fit, x, Vector(labels), nil); err != nil {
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
				p, err := fitted.call(predict, x, nil)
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
				if sm := info.method("score"); sm != nil {
					s, err := fitted.score(sm, x, Vector(labels), nil)
					if err != nil {
						t.Fatalf("score: %v", err)
					}
					if want := float64(hits) / float64(len(labels)); math.Abs(s-want) > 1e-12 {
						t.Errorf("score = %v, want the accuracy %v", s, want)
					}
				} else {
					_, err := coreMethod(c.estimator, "score")
					expectRefusal(t, err, "AttributeError: '"+c.estimator+"' object has no attribute 'score'")
				}
			}
			if c.targets > 0 {
				y := NewMatrix[float64](fx.rows, 2)
				for i := 0; i < fx.rows; i++ {
					y.Data[2*i] = fx.y[i]
					y.Data[2*i+1] = 2 * fx.y[i]
				}
				fitted := mustModel(t, c.estimator, c.construct)
				if _, err := fitted.fit(info.fit, x, y, nil); err != nil {
					t.Fatalf("fit on two targets: %v", err)
				}
				if predict == nil {
					t.Fatalf("%s has targets but no predict method", c.estimator)
				}
				p, err := fitted.call(predict, x, nil)
				if err != nil {
					t.Fatalf("predict: %v", err)
				}
				if s := p.Shape(); s[0] != fx.rows || s[1] != 2 {
					t.Errorf("predict shape %v, want [%d 2]", s, fx.rows)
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
			info := infoOf(t, c.estimator)
			fx := fixtureOf(t, c.fixture)
			x, y := fx.X(), caseY(info, fx)
			fitted := func(opts []Option) (*Model, error) {
				m := mustModel(t, c.estimator, opts)
				_, err := m.fit(info.fit, x, y, nil)
				return m, err
			}
			if c.digest {
				a, err := fitted(c.construct)
				if err != nil {
					t.Fatalf("fit: %v", err)
				}
				da, err := a.Digest()
				if col.NumericMode == "fast" {
					// a fast library's model has no digest, in digest_'s words
					expectRefusal(t, err, "digest_ exists in identical mode only")
				} else {
					if err != nil {
						t.Fatalf("Digest: %v", err)
					}
					b, err := fitted(c.construct)
					if err != nil {
						t.Fatalf("fit: %v", err)
					}
					db, err := b.Digest()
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
				mustModel(t, c.estimator, withParam(c.construct, c.device.param, Str(col.Device)))
				other, text := "gpu", c.device.onCPU
				if col.Device == "gpu" {
					other, text = "cpu", c.device.onGPU
				}
				bad := withParam(c.construct, c.device.param, Str(other))
				if c.device.stage == "construct" {
					m, err := newModel(c.estimator, bad)
					if err == nil {
						_ = m.Close()
					}
					expectRefusal(t, err, text)
				} else {
					_, err := fitted(bad)
					expectRefusal(t, err, text)
				}
			}
			if c.mode != nil {
				other := "fast"
				if col.NumericMode == "fast" {
					other = "identical"
				}
				params := withParam(c.construct, c.mode.param, Str(other))
				if col.NumericMode == "fast" {
					if c.mode.stage == "construct" {
						m, err := newModel(c.estimator, params)
						if err == nil {
							_ = m.Close()
						}
						expectRefusal(t, err, c.mode.onFast)
					} else {
						_, err := fitted(params)
						expectRefusal(t, err, c.mode.onFast)
					}
				} else if _, err := fitted(params); err != nil {
					// an identical library answers `fast` with its identical kernels, on every platform
					t.Errorf("numeric_mode=%q on an identical library: %v", other, err)
				}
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
			if got.op != md.op || got.fitOutput != md.fitOutput || got.query != md.query || got.takesY != md.takesY ||
				got.yLabels != md.yLabels {
				t.Errorf("%s.%s: generated op %d fit_output %d query %d y %v labels %v; the core answers op %d "+
					"fit_output %d query %d y %v labels %v", e.name, md.name, md.op, md.fitOutput, md.query, md.takesY,
					md.yLabels, got.op, got.fitOutput, got.query, got.takesY, got.yLabels)
			}
		}
	}
}

func TestFunctionConformance(t *testing.T) {
	for _, fc := range functionCases {
		t.Run(fc.path, func(t *testing.T) {
			if fc.skip != "" {
				t.Skipf("%s: %s", fc.path, fc.skip)
			}
			if err := fc.fn.resolve(); err != nil {
				t.Fatalf("the library does not serve %s: %v", fc.path, err)
			}
			if fc.requiredArrays > 0 {
				// the case's arrays are an oracle fixture file (function_conformance.json "fixture"), which this
				// replay does not read yet: the call with its keywords alone would meet the missing arrays first
				t.Skipf("%s takes %d arrays: its fixture is not readable from Go yet", fc.path, fc.requiredArrays)
			}
			_, err := fc.fn.call(nil, []Option{With("bogus", Bool(true))})
			expectRefusal(t, err, fc.unknownKeyword)
			if fc.refusal != nil {
				_, err := fc.fn.call(nil, []Option{With(fc.refusal.param, fc.refusal.value)})
				expectRefusal(t, err, fc.refusal.text)
			}
		})
	}
}

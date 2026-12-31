//go:build mojolearn_stub_forms

// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors
//
// THE LIGHT FORMS TEST of the Go adapter (lane w18-stub, 2026-12-12): the adapter linked against the STUB core library
// (src/capi/tests/stand_in/, the Mojo stand-in, built by tools/ops/adapter_forms.sh into a directory of its own; the link goes
// through mojolearn_env.sh's MOJOLEARN_LIB_DIR as for the real library). No estimator math, no fixture: what the adapter
// SENDS is checked in the stub's record of the call (stub.echo's TEXT output; cgo is not available in a test file, so
// the record is read through the adapter's own function path), what it READS in the canned answers of the stub's
// functions. Built only with the tag (the normal go test / go vet never compile it):
//
//	go test -tags mojolearn_stub_forms,mojolearn_env -run TestStubForms ./...
//
// What it cannot catch: anything the core computes or decides (that stays with the conformance cases).
package mojolearn

import (
	"errors"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"
	"unsafe"
)

func stubCall(t *testing.T, path string, arrays []fnArray, opts ...Option) Outputs {
	t.Helper()
	out, err := (&function{path: path}).call(arrays, opts)
	if err != nil {
		t.Fatalf("%s: %v", path, err)
	}
	return out
}

// stubRecord is the stub's record of a stub.echo call with these arrays and values.
func stubRecord(t *testing.T, arrays []fnArray, opts ...Option) string {
	t.Helper()
	out := stubCall(t, "stub.echo", arrays, opts...)
	o, ok := out.Get("call")
	if !ok {
		t.Fatalf("stub.echo answered no output 'call': %+v", out)
	}
	text, ok := o.Array.(TextValue)
	if !ok {
		t.Fatalf("stub.echo's output is %T, not one text", o.Array)
	}
	return string(text)
}

func recordLine(t *testing.T, record, head string) string {
	t.Helper()
	for _, l := range strings.Split(record, "\n") {
		if strings.HasPrefix(l, head+" ") {
			return l
		}
	}
	t.Fatalf("no line %q in the record:\n%s", head, record)
	return ""
}

func mustHave(t *testing.T, line string, parts ...string) {
	t.Helper()
	for _, p := range parts {
		if !strings.Contains(line, p) {
			t.Errorf("%q lacks %q", line, p)
		}
	}
}

func TestStubFormsTheLibraryIsTheStub(t *testing.T) {
	v, err := CoreVersion()
	if err != nil || v != "0.0.0+stub" {
		t.Fatalf("CoreVersion %q, %v", v, err)
	}
}

func TestStubFormsArraysSent(t *testing.T) {
	m := NewMatrix[float64](2, 3)
	copy(m.Data, []float64{1, 2, 3, 4, 5, 6})
	mustHave(t, recordLine(t, stubRecord(t, []fnArray{{"a", m, rankAsGiven}}), "array a"),
		"dtype=F64", "rank=2 shape=2x3", "sum=21", "row0=1,2,3")
	f32 := NewMatrix[float32](1, 2)
	copy(f32.Data, []float32{1.5, 2})
	mustHave(t, recordLine(t, stubRecord(t, []fnArray{{"a", f32, rankAsGiven}}), "array a"), "dtype=F32", "sum=3.5")
	for name, a := range map[string]Array{
		"I32": Vector([]int32{1, 0, 1}), "I64": Vector([]int64{1, 0, 1}), "U8": Vector([]uint8{1, 0, 1}),
		"U32": Vector([]uint32{1, 0, 1}), "I8": Vector([]int8{1, 0, 1}), "C64": Vector([]complex64{1, 0, 1}),
		"C128": Vector([]complex128{1, 0, 1}), "BOOL": BoolVector([]bool{true, false, true}),
	} {
		mustHave(t, recordLine(t, stubRecord(t, []fnArray{{"a", a, 1}}), "array a"), "dtype="+name+" ", "sum=2")
	}
	cube := &Tensor[float64]{Extents: []int{2, 2, 2}, Data: []float64{0, 1, 2, 3, 4, 5, 6, 7}}
	mustHave(t, recordLine(t, stubRecord(t, []fnArray{{"a", cube, rankAsGiven}}), "array a"),
		"rank=3 shape=2x2x2", "sum=28")
	scalar := &Tensor[float64]{Extents: []int{}, Data: []float64{2.5}}
	mustHave(t, recordLine(t, stubRecord(t, []fnArray{{"a", scalar, rankAsGiven}}), "array a"), "rank=0", "sum=2.5")
	mustHave(t, recordLine(t, stubRecord(t, []fnArray{{"a", Labels{"x", "yy"}, 1}}), "array a"),
		"dtype=TEXT", "bytes=5", "texts=x|yy")
}

func TestStubFormsValuesSent(t *testing.T) {
	rec := stubRecord(t, nil, With("alpha", Float(0.5)), With("n", Int(3)), With("name", Str("hi")),
		With("flag", Bool(true)), With("nothing", None()), With("pair", Numbers(1, 2)))
	mustHave(t, recordLine(t, rec, "value alpha"), "kind=FLOAT", "number=0.5")
	mustHave(t, recordLine(t, rec, "value n"), "kind=INT", "integer=3")
	mustHave(t, recordLine(t, rec, "value name"), "kind=TEXT", "text=hi")
	mustHave(t, recordLine(t, rec, "value flag"), "kind=BOOL", "number=1")
	mustHave(t, recordLine(t, rec, "value nothing"), "kind=NONE")
	mustHave(t, recordLine(t, rec, "value pair"), "sum=3")
	// lane w712: a list of models' names described with their byte count, so one may hold the unit separator; a list of
	// tuples one nested value
	rec = stubRecord(t, nil, With("steps", NestedList(NamedDrop("a\x1fb"), NamedDrop("c"))),
		With("pairs", TupleTexts([]string{"1", "w"})))
	mustHave(t, recordLine(t, rec, "value steps"), "kind=ESTIMATOR_LIST", "count=2 bytes=6")
	mustHave(t, recordLine(t, rec, "value pairs"), "kind=TREE", "count=4")
}

// expectOwnRefusal: an *Error of KIND holding PART (moved here with the adapter's own refusals below from the deleted
// runtime_test.go, which needed the built library).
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

// TestStubFormsTheAdaptersOwnRefusals: a closed model and a second Close, a nil model, a Matrix whose Data does not
// match its shape, each refused by the adapter in its words before (or, a closed model,
// with the core's closed text) any call of the core's own work (moved from runtime_test.go, 2026-12-14).
func TestStubFormsTheAdaptersOwnRefusals(t *testing.T) {
	x := NewMatrix[float64](3, 2)
	s, err := NewStandardScaler(StandardScalerParams{})
	if err != nil {
		t.Fatal(err)
	}
	if err := s.Release(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	if err := s.Release(); err != nil {
		t.Fatalf("a second Close: %v", err)
	}
	expectOwnRefusal(t, s.Fit(x), "RuntimeError", "has been closed")
	_, err = s.Transform(x)
	expectOwnRefusal(t, err, "RuntimeError", "has been closed")
	_, err = s.Attribute("mean_")
	expectOwnRefusal(t, err, "RuntimeError", "has been closed")
	var nilModel *StandardScaler
	expectOwnRefusal(t, nilModel.Fit(x), "ValueError", "a nil model")
	live, err := NewStandardScaler(StandardScalerParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer live.Release()
	bad := &Matrix[float32]{Rows: 2, Cols: 2, Data: make([]float32, 3)}
	expectOwnRefusal(t, live.Fit(bad), "ValueError", "a 2 x 2 Matrix holds 3 elements")
	rf, err := NewRandomForestClassifier(RandomForestClassifierParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer rf.Release()
	// a label holding a NUL byte is the core's to refuse (lane w712): it is sent with the byte count that shows it
	if err := rf.Fit(NewMatrix[float64](2, 1), Labels{"a", "b\x00c"}); err != nil {
		t.Fatalf("the package refused a label itself: %v", err)
	}
	mustHave(t, recordLine(t, stubRecord(t, []fnArray{{"a", Labels{"a", "b\x00c"}, 1}}), "array a"),
		"dtype=TEXT", "shape=2", "bytes=6")
}

// stubForm is the stub's record of the last sizing call (mojolearn_function_call_form), read through stub.form.
func stubForm(t *testing.T) string {
	t.Helper()
	o, ok := stubCall(t, "stub.form", nil).Get("call")
	if !ok {
		t.Fatal("stub.form answered no output 'call'")
	}
	text, ok := o.Array.(TextValue)
	if !ok {
		t.Fatalf("stub.form's output is %T, not one text", o.Array)
	}
	return string(text)
}

// TestStubFormsTheSizingCallCarriesEachArraysDtype: mojolearn_function_call_form is given the block the call takes, its
// addresses included (lane w691, ABI 17), so each array's real rank, shape and ELEMENT dtype reach it: the stand-in
// reads a described array's element dtype from its descriptor as the core does (a BoolMatrix's bare
// MOJOLEARN_LAYOUT_STRIDED word was read as float32: found by the record-and-replay pass, 2026-12-14; this runtime's
// copy of the words is deleted).
func TestStubFormsTheSizingCallCarriesEachArraysDtype(t *testing.T) {
	b := &BoolMatrix{Rows: 2, Cols: 3, Data: []bool{true, false, true, false, true, true}}
	f := NewMatrix[float64](2, 3)
	for _, c := range []struct {
		a     Array
		word  string
		shape string
	}{{b, "BOOL", "rank=2 shape=2x3"}, {BoolVector([]bool{true, false}), "BOOL", "rank=1 shape=2"},
		{f, "F64", "rank=2 shape=2x3"}, {Vector([]int32{1, 2}), "I32", "rank=1 shape=2"}} {
		stubRecord(t, []fnArray{{"a", c.a, rankAsGiven}})
		mustHave(t, recordLine(t, stubForm(t), "array a"), "dtype="+c.word, c.shape)
	}
}

// TestStubFormsKeywords: an absent keyword against an empty one, a setting written 2 against 2.0, NaN and -0.0 bits, a
// dictionary of numeric keys and one of number values (each a difference the record-and-replay pass found between this
// adapter's test and the C program).
func TestStubFormsKeywords(t *testing.T) {
	rec := stubRecord(t, []fnArray{{"a", Vector([]float64{}), 1}})
	mustHave(t, recordLine(t, rec, "array a"), "rank=1 shape=0")
	if strings.Contains(rec, "array b") {
		t.Errorf("an absent array was sent: %s", rec)
	}
	rec = stubRecord(t, nil, With("items", Numbers()), With("nothing", None()))
	if l := recordLine(t, rec, "value items"); strings.Contains(l, "kind=NONE") {
		t.Errorf("an empty list was sent as None: %s", l)
	}
	mustHave(t, recordLine(t, rec, "value nothing"), "kind=NONE")
	rec = stubRecord(t, nil, With("i", Int(2)), With("f", Float(2)))
	mustHave(t, recordLine(t, rec, "value i"), "kind=INT", "integer=2")
	mustHave(t, recordLine(t, rec, "value f"), "kind=FLOAT", "number=2 ")
	// the header's one form of an integer outside int64: UNTYPED | INT with its decimal spelling, a BIGINT node inside a
	// nested value; the adapter computes, wraps or refuses nothing (was a TEXT value)
	rec = stubRecord(t, nil, With("big", Uint64(math.MaxUint64)), With("nested", ValueList(Uint64(1<<63))))
	mustHave(t, recordLine(t, rec, "value big"), "kind=INT", "flags=1024", "text=18446744073709551615")
	mustHave(t, recordLine(t, rec, "value nested"), "B9223372036854775808")
	// (Go's math.NaN() is the bits 0x7ff8000000000001: the canonical quiet NaN is written by its bits)
	rec = stubRecord(t, nil, With("nan", Float(math.Float64frombits(0x7ff8000000000000))),
		With("payload", Float(math.Float64frombits(0x7ff8000000000001))),
		With("zero", Float(math.Copysign(0, -1))))
	mustHave(t, recordLine(t, rec, "value nan"), "bits=7ff8000000000000")
	mustHave(t, recordLine(t, rec, "value payload"), "bits=7ff8000000000001")
	mustHave(t, recordLine(t, rec, "value zero"), "bits=8000000000000000")
	rec = stubRecord(t, nil, With("numeric", NumberDict([]float64{1, 2}, []float64{0.5, 1.5})),
		With("numbers", Dict([]string{"a", "b"}, []float64{1, 2})))
	mustHave(t, recordLine(t, rec, "value numeric"), "map=n:1=n:0.5;n:2=n:1.5;")
	l := recordLine(t, rec, "value numbers")
	mustHave(t, l, "map=t:a=n:1;t:b=n:2;")
	if strings.Contains(strings.SplitN(l, "map=", 2)[1], "=t:") {
		t.Errorf("number values were sent as texts: %s", l)
	}
	// lane w712: a mask described as its bools; a dict whose values are numbers or texts as ONE TREE, a separator in a
	// key an ordinary character
	rec = stubRecord(t, nil, With("mask", Bools(true, false, true)),
		With("mixed", MixedDict([]string{"type", "b\x1f"}, []float64{0, 2.5}, []string{"linear", ""})))
	mustHave(t, recordLine(t, rec, "value mask"), "kind=INTEGERS", "dtype=BOOL", "shape=3", "sum=2")
	mustHave(t, recordLine(t, rec, "value mixed"), "kind=TREE", "t:type=t:linear;", "=n:2.5;")
}

// TestStubFormsAFitsYVectorAgainstAMatrix: y [n] goes as a vector, y [n, 1] as a matrix (MOJOLEARN_LAYOUT_Y_MATRIX).
func TestStubFormsAFitsYVectorAgainstAMatrix(t *testing.T) {
	m, err := newModel("LinearRegression", nil)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Release()
	fit := &methodInfo{name: "fit", op: opFit}
	x := NewMatrix[float64](3, 2)
	if _, err := m.fit(fit, x, Vector([]float64{1, 2, 3}), nil); err != nil {
		t.Fatalf("fit with a vector y: %v", err)
	}
	mustHave(t, recordLine(t, stubLast(t), "array y"), "rank=1 shape=3")
	y := NewMatrix[float64](3, 1)
	copy(y.Data, []float64{1, 2, 3})
	if _, err := m.fit(fit, x, y, nil); err != nil {
		t.Fatalf("fit with a matrix y: %v", err)
	}
	mustHave(t, recordLine(t, stubLast(t), "array y"), "rank=2 shape=3x1")
}

// TestStubFormsAScalarAttributeThatIsNone: a scalar attribute that may be Python's None is a pointer (lane w698c): nil
// for None, else its number.
func TestStubFormsAScalarAttributeThatIsNone(t *testing.T) {
	mlp, err := NewMLPRegressor(MLPRegressorParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer mlp.Release()
	if err := mlp.Fit(NewMatrix[float64](2, 1), Vector([]float64{1, 2})); err != nil {
		t.Fatalf("fit: %v", err)
	}
	loss, err := mlp.BestLoss()
	if err != nil || loss != nil {
		t.Fatalf("BestLoss: %v, %v, want nil (Python's None)", loss, err)
	}
	score, err := mlp.BestValidationScore()
	if err != nil || score == nil || *score != 0.75 {
		t.Fatalf("BestValidationScore: %v, %v, want 0.75", score, err)
	}
}

// TestStubFormsKeyedStates: a state map's keys are the numbers the core states in "@keys" (lane w712a: the canned group
// "attribute:fitters_", two new states keyed 2 and 5), never read from their texts.
func TestStubFormsKeyedStates(t *testing.T) {
	m, err := NewCauseSpecificCoxFitter(CauseSpecificCoxFitterParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Release()
	if err := m.Fit(NewMatrix[float64](2, 1), Vector([]float64{1, 2})); err != nil {
		t.Fatalf("fit: %v", err)
	}
	fitters, err := m.Fitters()
	if err != nil {
		t.Fatalf("Fitters: %v", err)
	}
	if len(fitters) != 2 {
		t.Fatalf("Fitters: %d models, want 2", len(fitters))
	}
	for _, key := range []int64{2, 5} {
		cox, ok := fitters[key].(*CoxPHFitter)
		if !ok {
			t.Fatalf("Fitters[%d]: %T, want *CoxPHFitter", key, fitters[key])
		}
		_ = cox.Release()
	}
}

// TestStubFormsAMethodOutputMarkedAbsent: the stub's kneighbors leaves the distances out under return_distance=false
// and marks them 0 in "@present"; Go answers nil for them and the indices as before.
func TestStubFormsAMethodOutputMarkedAbsent(t *testing.T) {
	nn, err := NewNearestNeighbors(NearestNeighborsParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer nn.Release()
	if err := nn.Fit(NewMatrix[float64](3, 1)); err != nil {
		t.Fatalf("fit: %v", err)
	}
	q := NewMatrix[float64](2, 1)
	d, i, err := nn.Kneighbors(q)
	if err != nil {
		t.Fatalf("kneighbors: %v", err)
	}
	if d == nil || len(d.Data) != 4 || d.Data[3] != 3.5 || i == nil || len(i.Data) != 4 || i.Data[3] != 3 {
		t.Fatalf("kneighbors: distances %v, indices %v", d, i)
	}
	d, i, err = nn.Kneighbors(q, Arg("return_distance", false))
	if err != nil {
		t.Fatalf("kneighbors(return_distance=false): %v", err)
	}
	mustHave(t, stubLast(t), "value return_distance")
	if d != nil {
		t.Fatalf("kneighbors(return_distance=false): distances %v, want nil (the core marks them absent)", d)
	}
	if i == nil || len(i.Data) != 4 || i.Data[0] != 0 || i.Data[3] != 3 {
		t.Fatalf("kneighbors(return_distance=false): indices %v", i)
	}
}

// TestStubFormsAModelFromBytesAndFromAPath: the same bytes reach the core either way.
func TestStubFormsAModelFromBytesAndFromAPath(t *testing.T) {
	m, err := newModel("KMeans", []Option{With("n_clusters", Int(2))})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Release()
	data, err := m.MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	fromBytes, err := Load(data)
	if err != nil {
		t.Fatalf("Load: %v", err)
	}
	recBytes := stubLast(t)
	path := filepath.Join(t.TempDir(), "model.bin")
	if err := os.WriteFile(path, data, 0o600); err != nil {
		t.Fatal(err)
	}
	fromPath, err := loadModelFile("", path)
	if err != nil {
		t.Fatalf("load from a path: %v", err)
	}
	recPath := stubLast(t)
	if !strings.HasPrefix(recBytes, "load ") || !strings.Contains(recBytes, "class=KMeans") {
		t.Errorf("the load's record: %s", recBytes)
	}
	if strings.Replace(recBytes, "model_load_as", "model_load", 1) != strings.Replace(recPath, "model_load_as", "model_load", 1) {
		t.Errorf("bytes and path differ:\n%s\n%s", recBytes, recPath)
	}
	_ = fromBytes.base().Release()
	_ = fromPath.Release()
}

// stubCounts is (live states, frees of a handle that was not live), from stub.counts.
func stubCounts(t *testing.T) (int64, int64) {
	t.Helper()
	out := stubCall(t, "stub.counts", nil)
	return int64(get(t, out, "live").Scalar), int64(get(t, out, "double_frees").Scalar)
}

// TestStubFormsHandles: a handle is 64 bits end to end (a function's new state above 2^53 is the exact word of its RESULT
// field, never the double of the values buffer: found by the record-and-replay pass, 2026-12-14), freed exactly once,
// and a freed or unknown handle is refused; goroutines call at once.
func TestStubFormsHandles(t *testing.T) {
	live, doubles := stubCounts(t)
	big := &function{path: "stub.big_state", forms: []outputForm{{name: "model", handle: true}}}
	out, err := big.call(nil, nil)
	if err != nil {
		t.Fatalf("stub.big_state: %v", err)
	}
	owned, ok := get(t, out, "model").Container.(Estimator)
	if !ok || owned == nil || owned.base().state.Load() <= 1<<53 {
		t.Fatalf("the handle above 2^53 was not kept: %+v", get(t, out, "model"))
	}
	// (the release below frees THAT state: a handle read through a double is another one, counted as a double free)
	if l, d := stubCounts(t); l != live+1 || d != doubles {
		t.Errorf("after the new state: live %d (was %d), double frees %d", l, live, d)
	}
	_ = owned.base().Release()
	_ = owned.base().Release() // (a second release frees nothing)
	m, err := newModel("KMeans", nil)
	if err != nil {
		t.Fatal(err)
	}
	if m.state.Load() <= 1<<32 {
		t.Errorf("a handle at or below 2^32: %d", m.state.Load())
	}
	_ = m.Release()
	if _, err := m.Param("n_clusters"); err == nil {
		t.Error("a released model's handle was used")
	}
	if l, d := stubCounts(t); l != live || d != doubles {
		t.Errorf("not freed exactly once: live %d (was %d), double frees %d (was %d)", l, live, d, doubles)
	}
	if _, err := wrapClass(0, 12345); err == nil {
		t.Error("a handle this library never made was taken")
	}
	var wg sync.WaitGroup
	errs := make([]string, 16)
	for k := 0; k < 16; k++ {
		wg.Add(1)
		go func(k int) {
			defer wg.Done()
			o, err := (&function{path: "stub.echo"}).call(nil, []Option{With("n", Int(int64(k)))})
			if err != nil {
				errs[k] = err.Error()
				return
			}
			c, _ := o.Get("call")
			text, _ := c.Array.(TextValue)
			if !strings.Contains(string(text), "value n kind=INT integer="+strconv.Itoa(k)+"\n") {
				errs[k] = string(text)
			}
		}(k)
	}
	wg.Wait()
	for k, e := range errs {
		if e != "" {
			t.Errorf("goroutine %d: %s", k, e)
		}
	}
}

func get(t *testing.T, out Outputs, name string) Output {
	t.Helper()
	o, ok := out.Get(name)
	if !ok {
		t.Fatalf("no output %q in %+v", name, out)
	}
	return o
}

// TestStubFormsEveryDtypeRead reads every dtype the core may answer. A dtype this runtime has no array type for fails
// the call in the adapter's words (the int16 / uint16 / uint64 / tick fields a resample answers).
func TestStubFormsEveryDtypeRead(t *testing.T) {
	out := stubCall(t, "stub.dtypes", nil)
	if a := get(t, out, "f32").Array.(*Matrix[float32]); a.Data[0] != 1.5 || a.Data[1] != -2 {
		t.Errorf("f32 %v", a.Data)
	}
	if a := get(t, out, "f64").Array.(*Matrix[float64]); a.Data[0] != 1.5 || a.Data[1] != -2 {
		t.Errorf("f64 %v", a.Data)
	}
	if a := get(t, out, "i64").Array.(*Matrix[int64]); a.Data[0] != 1<<40 || a.Data[1] != -3 {
		t.Errorf("i64 %v", a.Data)
	}
	if a := get(t, out, "u8").Array.(*Matrix[uint8]); a.Data[1] != 255 {
		t.Errorf("u8 %v", a.Data)
	}
	if a := get(t, out, "f16").Array.(*Matrix[Float16]); a.Data[0] != 0x3e00 || a.Data[1] != 0xc000 {
		t.Errorf("f16 %v", a.Data)
	}
	if a := get(t, out, "bf16").Array.(*Matrix[BFloat16]); a.Data[0] != 0x3fc0 {
		t.Errorf("bf16 %v", a.Data)
	}
	if a := get(t, out, "c64").Array.(*Matrix[complex64]); a.Data[0] != complex(1, 2) || a.Data[1] != complex(3, -4) {
		t.Errorf("c64 %v", a.Data)
	}
	if a := get(t, out, "i16").Array.(*Matrix[int16]); a.Data[0] != -32768 || a.Data[1] != 32767 {
		t.Errorf("i16 %v", a.Data)
	}
	if a := get(t, out, "u16").Array.(*Matrix[uint16]); a.Data[1] != 65535 {
		t.Errorf("u16 %v", a.Data)
	}
	if a := get(t, out, "u64").Array.(*Matrix[uint64]); a.Data[1] != 1<<64-1 {
		t.Errorf("u64 %v", a.Data)
	}
	if a := get(t, out, "datetime").Array.(Ticks); a.Kind != Datetime || a.Unit != 7|1<<8 ||
		a.Values.(*Matrix[int64]).Data[1] != 86400 {
		t.Errorf("datetime %+v", a)
	}
	if a := get(t, out, "timedelta").Array.(Ticks); a.Kind != Timedelta || a.Unit != 8|10<<8 ||
		a.Values.(*Matrix[int64]).Data[1] != -5 {
		t.Errorf("timedelta %+v", a)
	}
	if a := get(t, out, "text").Array.(Labels); len(a) != 3 || a[0] != "a" || a[1] != "bc" || a[2] != "" {
		t.Errorf("text %q", a)
	}
	if o := get(t, out, "none"); o.Array != nil {
		t.Errorf("none %v", o.Array)
	}
}

func TestStubFormsRanksDstScalarAbsentZeroWidth(t *testing.T) {
	out := stubCall(t, "stub.ranks", nil)
	if s := get(t, out, "r0").Scalar; s != 1.5 {
		t.Errorf("r0 %v", s)
	}
	if a := get(t, out, "r1").Array.(*Matrix[float64]); len(a.Data) != 3 || a.Data[2] != 3 {
		t.Errorf("r1 %v", a.Data)
	}
	if a := get(t, out, "r2").Array.(*Matrix[float32]); a.Rows != 2 || a.Cols != 3 || a.At(1, 0) != 4 {
		t.Errorf("r2 %+v", a)
	}
	if a := get(t, out, "r3").Array.(*Tensor[float64]); len(a.Extents) != 3 || a.Data[7] != 7 {
		t.Errorf("r3 %+v", a)
	}
	if !get(t, out, "absent").Absent {
		t.Errorf("absent is present")
	}
	if a := get(t, out, "zw").Array.(*Matrix[float64]); a.Rows != 2 || a.Cols != 0 {
		t.Errorf("zw %+v", a)
	}
}

func TestStubFormsNestedSparseBytesLabels(t *testing.T) {
	nested := stubCall(t, "stub.nested", nil)
	a := get(t, nested, "a")
	if !a.Tuple || len(a.Items) != 2 {
		t.Fatalf("a %+v", a)
	}
	if x, ok := a.Items[1].Array.(TextValue); !ok || x != "x" {
		t.Errorf("a[1] %v", a.Items[1].Array)
	}
	b := get(t, nested, "b")
	if k, ok := b.Map.Get("k"); !ok || k.Array == nil {
		t.Errorf("b %+v", b)
	}
	sparse := get(t, stubCall(t, "stub.sparse", nil), "m")
	if sparse.Map == nil && sparse.Sparse == nil {
		t.Errorf("m %+v", sparse)
	}
	// lane w791: a sparse answer goes back in as it is (splu's L and U to SpluSolve): one descriptor of its parts
	if back := sparse.CSR(); back == nil || back.Rows != 2 || back.Cols != 3 || len(back.Data) != 3 {
		t.Errorf("m as a CSR %+v", back)
	} else if l := recordLine(t, stubRecord(t, []fnArray{{"a", back, rankAsGiven}}), "array a"); !strings.Contains(l,
		"layout=sparse format=csr rows=2 cols=3 nnz=3") {
		t.Errorf("array a %q", l)
	}
	items := get(t, stubCall(t, "stub.bytes", nil), "items").Items
	if len(items) != 2 {
		t.Fatalf("items %+v", items)
	}
	if first := items[0].Array.(*Matrix[uint8]); string(first.Data) != "a\x00b" {
		t.Errorf("items[0] %q", first.Data)
	}
	if second := items[1].Array.(*Matrix[uint8]); len(second.Data) != 0 {
		t.Errorf("items[1] %q", second.Data)
	}
	labels := stubCall(t, "stub.labels", nil)
	for _, name := range []string{"fixed", "objects"} {
		if l := get(t, labels, name).Array.(Labels); len(l) != 2 || l[0] != "cat" || l[1] != "dog" {
			t.Errorf("%s %q", name, l)
		}
	}
}

func TestStubFormsStateWarningsErrors(t *testing.T) {
	// the core's form of a function's NEW state (lane w22-tools): a SCALAR int64 output, its handle the word, adopted by
	// the output's handle_family form (the generated functions' outputForm{handle: true}) as a model the caller owns
	stateFn := &function{path: "stub.state", forms: []outputForm{{name: "model", handle: true}}}
	out, err := stateFn.call(nil, nil)
	if err != nil {
		t.Fatalf("stub.state: %v", err)
	}
	model := get(t, out, "model")
	owned, ok := model.Container.(Estimator)
	if !ok || owned == nil || owned.base().state.Load() <= 0 {
		t.Fatalf("model %+v", model)
	}
	if err := owned.base().Release(); err != nil || owned.base().state.Load() != 0 {
		t.Errorf("the new state was not freed once: %v", err)
	}
	w := stubCall(t, "stub.warn", nil).Warnings()
	if len(w) != 2 || w[0].Category != "UserWarning" || w[0].Text != "stub warning one" ||
		w[1].Category != "RuntimeWarning" {
		t.Errorf("warnings %+v", w)
	}
	for _, word := range []string{"ValueError", "TypeError", "KeyError", "IndexError", "AttributeError",
		"NotImplementedError", "RuntimeError", "NotFittedError", "MemoryError", "UnsupportedModel"} {
		_, err := (&function{path: "stub.refuse"}).call(nil, []Option{With("kind", Str(word))})
		var e *Error
		if !errors.As(err, &e) || e.Kind != word || !strings.Contains(e.Text, "stub refusal of kind "+word) {
			t.Errorf("%s: %v", word, err)
		} else if want := errorWord(word); e.Code() != want || newError(word, "own words").Code() != want {
			t.Errorf("%s: its identifier is %s, want %s", word, e.Code(), want)
		}
	}
	if errorWord("NotFittedError") != "NOT_FITTED" || errorWord("SomeError") != "INTERNAL" {
		t.Errorf("identifiers %s, %s", errorWord("NotFittedError"), errorWord("SomeError"))
	}
	_, err = (&function{path: "stub.refuse"}).call(nil, []Option{With("kind", Str("")), With("field", Bool(true))})
	var e *Error
	if !errors.As(err, &e) || (e.Kind != "" && e.Kind != "Error") || e.Field("stub_field") != "forty-two" {
		t.Errorf("no class word: %+v", err)
	}
}

// TestStubFormsConstructionWithABlock: THE ONE-CALL CONSTRUCTION (newModelBlock, mojolearn_estimator_new_with_block;
// lane w22-tools: the stub answered no such call): named and unnamed block arrays and x in one call, a state the caller
// owns and releases once, and a refused construction makes none. (The record is the stub's stub_last_call, which a Go
// test cannot reach without cgo; the Python and C forms tests read it.)
func TestStubFormsConstructionWithABlock(t *testing.T) {
	w := NewMatrix[float32](2, 2)
	copy(w.Data, []float32{1, 2, 3, 4})
	x := NewMatrix[float64](1, 3)
	m, err := newModelBlock("StubBlock", []Option{With("alpha", Int(4))}, []string{"weights"}, []Array{w}, x)
	if err != nil {
		t.Fatalf("new_with_block: %v", err)
	}
	if v, err := m.Param("alpha"); err != nil || v != int64(4) {
		t.Errorf("alpha %v, %v", v, err)
	}
	if err := m.Release(); err != nil || m.state.Load() != 0 {
		t.Errorf("the state was not freed once: %v", err)
	}
	u, err := newModelBlock("StubBlock", nil, []string{""}, []Array{w}, nil)
	if err != nil {
		t.Fatalf("new_with_block, an unnamed block: %v", err)
	}
	_ = u.Release()
	if _, err := newModelBlock("StubBlock", []Option{With("alpha", Str("refuse"))}, []string{"weights"}, []Array{w},
		nil); err == nil {
		t.Error("a construction 'refuse' with a block was not refused")
	}
}

// TestStubFormsAMatrixSampleWeightKeepsItsShape (lane w39-owners): a MATRIX SampleWeight (a sequence estimator's one
// weight a step) goes DESCRIBED, a rank-2 strided array with its shape (weightStrided), so the core reads the shape and
// refuses it for a per-row estimator naming it; was rows * cols elements of a plain vector. A Vector stays a vector.
// The fit's record is the stub's stub.last (the last estimator call).
func TestStubFormsAMatrixSampleWeightKeepsItsShape(t *testing.T) {
	m, err := newModel("StubWeights", nil)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Release()
	fit := &methodInfo{name: "fit", op: opFit}
	w := NewMatrix[float32](2, 3)
	copy(w.Data, []float32{1, 2, 3, 4, 5, 6})
	if _, err := m.fit(fit, nil, nil, []CallOption{SampleWeight(w)}); err != nil {
		t.Fatalf("fit with a matrix weight: %v", err)
	}
	mustHave(t, recordLine(t, stubLast(t), "array sample_weight"), "dtype=F32 layout=strided", "rank=2 shape=2x3",
		"strides=12,4", "sum=21", "row0=1,2,3")
	if _, err := m.fit(fit, nil, nil, []CallOption{SampleWeight(Vector([]float64{0.5, 1.5}))}); err != nil {
		t.Fatalf("fit with a vector weight: %v", err)
	}
	mustHave(t, recordLine(t, stubLast(t), "array sample_weight"), "dtype=F64 layout=C", "rank=1 shape=2", "sum=2")
}

// TestStubFormsTextLabelsOfSeveralOutputs: a LabelMatrix goes as one text buffer, row by row, with its two extents; one
// that does not hold its shape is refused here.
func TestStubFormsTextLabelsOfSeveralOutputs(t *testing.T) {
	knn, err := NewKNeighborsClassifier(KNeighborsClassifierParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer knn.Release()
	y := &LabelMatrix{Rows: 3, Cols: 2, Data: []string{"a", "x", "b", "yy", "a", "x"}}
	if err := knn.Fit(NewMatrix[float64](3, 2), y); err != nil {
		t.Fatalf("fit on the text labels of two outputs: %v", err)
	}
	mustHave(t, recordLine(t, stubLast(t), "array y"), "dtype=TEXT", "rank=2 shape=3x2", "texts=a|x|b|yy|a|x")
	y.Rows = 2
	expectOwnRefusal(t, knn.Fit(NewMatrix[float64](2, 2), y), "ValueError", "a 2 x 2 LabelMatrix holds 6 labels")
}

// TestStubFormsARandomStreamIsGivenAsASeed (core/seed_stream.mojo): random_state takes the RandomStream itself, a
// field of several kinds (Opt[Value]: Some(Nested(rng)), Some(Int(42))), sent as the stream's handle; SetParams too.
func TestStubFormsARandomStreamIsGivenAsASeed(t *testing.T) {
	rng, err := NewRandomStream(RandomStreamParams{Seed: Some(Int(42))})
	if err != nil {
		t.Fatal(err)
	}
	defer rng.Release()
	handle := "handle=" + strconv.FormatInt(rng.base().state.Load(), 10)
	kf, err := NewKFold(KFoldParams{NSplits: Some(3), Shuffle: Some(true), RandomState: Some(Nested(rng))})
	if err != nil {
		t.Fatalf("KFold(random_state=rng): %v", err)
	}
	defer kf.Release()
	mustHave(t, recordLine(t, stubLast(t), "value random_state"), "kind=ESTIMATOR", handle)
	fixed, err := NewKFold(KFoldParams{NSplits: Some(3), Shuffle: Some(true), RandomState: Some(Int(42))})
	if err != nil {
		t.Fatalf("KFold(random_state=42): %v", err)
	}
	defer fixed.Release()
	mustHave(t, recordLine(t, stubLast(t), "value random_state"), "kind=INT", "integer=42")
	if err := fixed.SetParams(Set("random_state", Nested(rng))); err != nil {
		t.Fatalf("SetParams(random_state=rng): %v", err)
	}
	// (a set_params call is the stub's last call, not its last estimator call: the parameter is read back)
	if v, err := fixed.Param("random_state"); err != nil || v == int64(42) {
		t.Errorf("random_state after SetParams(rng) %v, %v", v, err)
	}
}

// goDLTensor / goDLManaged: DLPack 0.x's structs under the standard's layout (a test file has no cgo), in Go memory
// pinned for the call (runtime.Pinner: the struct holds Go pointers the C call reads).
type goDLTensor struct {
	data       unsafe.Pointer
	deviceType int32
	deviceID   int32
	ndim       int32
	code       uint8
	bits       uint8
	lanes      uint16
	shape      unsafe.Pointer
	strides    unsafe.Pointer
	byteOffset uint64
}
type goDLManaged struct {
	tensor     goDLTensor
	managerCtx unsafe.Pointer
	deleter    unsafe.Pointer // NULL here: Go makes no C function pointer without cgo (Close calls nothing)
}

// TestStubFormsADLPackTensorGoesAsItself (lane w687, L4; ABI 17): a CPU DLPack tensor (kDLCPU, the same entry the core
// serves for a CUDA / ROCm one) owned by a *DLPackTensor goes as a fit's X AS ITSELF (the direct form: its address,
// MOJOLEARN_LAYOUT_DLPACK); the stand-in describes it as the core does ("layout=dlpack" and the values a slice would
// give). Close twice is one free.
func TestStubFormsADLPackTensorGoesAsItself(t *testing.T) {
	m, err := newModel("StubWeights", nil)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Release()
	x := []float32{1, 2, 3, 4}
	shape := []int64{2, 2}
	managed := &goDLManaged{tensor: goDLTensor{data: unsafe.Pointer(&x[0]), deviceType: 1, ndim: 2, code: 2, bits: 32,
		lanes: 1, shape: unsafe.Pointer(&shape[0])}}
	var pin runtime.Pinner
	pin.Pin(&x[0])
	pin.Pin(&shape[0])
	pin.Pin(managed)
	defer pin.Unpin()
	owner := OwnDLPack(unsafe.Pointer(managed), false)
	fit := &methodInfo{name: "fit", op: opFit}
	if _, err := m.fit(fit, owner, nil, nil); err != nil {
		t.Fatalf("fit with a DLPack X: %v", err)
	}
	mustHave(t, recordLine(t, stubLast(t), "array x"), "layout=dlpack", "dtype=F32", "shape=2x2", "sum=10")
	if owner.DType() != DType(32768) || owner.Shape() != nil {
		t.Errorf("a DLPack owner's DType %d, Shape %v; want the layout word 32768 and nil", owner.DType(), owner.Shape())
	}
	if err := owner.Close(); err != nil || owner.Pointer() != nil || owner.Close() != nil {
		t.Errorf("Close: %v, then the pointer %v", err, owner.Pointer())
	}
}

// TestStubFormsAFrozenDistributionMakesItsFunctionFormsCall (lane w705b): a frozen distribution's method makes exactly
// the call of its function form with the held arrays and options (the same record, stub.last, which keeps a schema
// function's call too), so its answer is that call's, bit for bit: a method of an own array, of none, of optional
// arrays and of options.
func TestStubFormsAFrozenDistributionMakesItsFunctionFormsCall(t *testing.T) {
	x, loc, scale := Vector([]float64{0, 1, 2}), Vector([]float64{1}), Vector([]float64{2})
	lb, confidence := Vector([]float64{0}), Vector([]float64{0.9})
	size, seed := With("size", Int(3)), With("random_state", Int(7))
	d := StatsNorm(loc, scale)
	for _, c := range []struct {
		name           string
		plain, through func() (Outputs, error)
	}{
		{"cdf", func() (Outputs, error) { return StatsNormCdf(x, loc, scale) }, func() (Outputs, error) { return d.Cdf(x) }},
		{"mean", func() (Outputs, error) { return StatsNormMean(loc, scale) }, func() (Outputs, error) { return d.Mean() }},
		{"interval", func() (Outputs, error) { return StatsNormInterval(confidence, loc, scale) },
			func() (Outputs, error) { return d.Interval(confidence) }},
		{"expect", func() (Outputs, error) { return StatsNormExpect(loc, scale, lb, nil) },
			func() (Outputs, error) { return d.Expect(lb, nil) }},
		{"rvs", func() (Outputs, error) { return StatsNormRvs(loc, scale, size, seed) },
			func() (Outputs, error) { return d.Rvs(size, seed) }},
	} {
		if _, err := c.plain(); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		want := stubLast(t)
		if _, err := c.through(); err != nil {
			t.Fatalf("the frozen %s: %v", c.name, err)
		}
		if got := stubLast(t); got != want || !strings.HasPrefix(want, "function stats.norm."+c.name+"\n") {
			t.Errorf("the frozen %s made the call\n%s\nits function form\n%s", c.name, got, want)
		}
	}
}

// lane w779: an interpolator object makes its functions' calls with the data it holds; an option of the call that is also
// held stands for the held one when it is given, None leaves it
func TestStubFormsAnInterpolatorObjectMakesItsFunctionsCalls(t *testing.T) {
	x, y, at := Vector([]float64{0, 1, 3}), Vector([]float64{0, 10, 30}), Vector([]float64{0.5, 2})
	nearest := With("kind", Str("nearest"))
	line, err := NewInterpolateInterp1d(x, y, nearest)
	if err != nil {
		t.Fatal(err)
	}
	axes := []Array{Vector([]float64{0, 1}), Vector([]float64{0, 1})}
	v := &Matrix[float64]{Rows: 2, Cols: 2, Data: []float64{1, 2, 3, 4}}
	point := &Matrix[float64]{Rows: 1, Cols: 2, Data: []float64{0.5, 0.5}}
	grid, err := NewInterpolateRegularGridInterpolator(axes, v, With("method", Str("nearest")))
	if err != nil {
		t.Fatal(err)
	}
	plainGrid := func(method string) func() (Outputs, error) {
		return func() (Outputs, error) { return InterpolateInterpn(axes, v, point, With("method", Str(method))) }
	}
	for _, c := range []struct {
		name           string
		plain, through func() (Outputs, error)
	}{
		// (the body of interp1d's one method: the package exports no function for it)
		{"interp1d_values", func() (Outputs, error) {
			return fnInterpolateInterp1dValues.call([]fnArray{{"x", x, rankAsGiven}, {"y", y, rankAsGiven},
				{"xnew", at, rankAsGiven}}, []Option{nearest})
		}, func() (Outputs, error) { return line.Call(at) }},
		{"interpn", plainGrid("nearest"), func() (Outputs, error) { return grid.Call(point) }},
		{"interpn", plainGrid("linear"),
			func() (Outputs, error) { return grid.Call(point, With("method", Str("linear"))) }},
		{"interpn", plainGrid("nearest"), func() (Outputs, error) { return grid.Call(point, With("method", None())) }},
		{"interpn", func() (Outputs, error) {
			return InterpolateInterpn(axes, v, Coordinates(x, y), With("method", Str("nearest")))
		}, func() (Outputs, error) { return grid.Call(Coordinates(x, y)) }},
	} {
		if _, err := c.plain(); err != nil {
			t.Fatalf("%s: %v", c.name, err)
		}
		want := stubLast(t)
		if _, err := c.through(); err != nil {
			t.Fatalf("the object's %s: %v", c.name, err)
		}
		if got := stubLast(t); got != want || !strings.HasPrefix(want, "function interpolate."+c.name+"\n") {
			t.Errorf("the object's %s made the call\n%s\nits function form\n%s", c.name, got, want)
		}
	}
	if line.Array("x") != Array(x) {
		t.Error("the object holds another x")
	}
	if _, err := NewInterpolateInterp1d(x, y, With("kinds", Str("nearest"))); err == nil {
		t.Error("a wrong name was taken at construction")
	}
}

// lane w819: NonlinearConstraint's program goes as its handle, a side as one number or one a value (infinite ones too),
// keep_feasible as given
func TestStubFormsANonlinearConstraintIsSentWhole(t *testing.T) {
	fun, err := NewUserObjective(Str("g.prog"))
	if err != nil {
		t.Fatal(err)
	}
	defer fun.Release()
	rule, err := NewNonlinearConstraint(fun, NonlinearConstraintParams{}, With("lb", Float(1)),
		With("ub", Numbers(2, math.Inf(1))), With("keep_feasible", Bool(true)))
	if err != nil {
		t.Fatal(err)
	}
	defer rule.Release()
	rec := stubLast(t)
	mustHave(t, recordLine(t, rec, "value fun"), "kind=ESTIMATOR")
	mustHave(t, recordLine(t, rec, "value lb"), "kind=FLOAT")
	mustHave(t, recordLine(t, rec, "value ub"), " count=2")
	mustHave(t, recordLine(t, rec, "value keep_feasible"), "kind=BOOL")
}

// lane w813: a BFGS object is an Array, its strategy, where a function takes one
func TestStubFormsAnObjectIsItsArray(t *testing.T) {
	rule, err := NewOptimizeBFGS()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := OptimizeRosen(rule.Array("strategy")); err != nil {
		t.Fatal(err)
	}
	want := stubLast(t)
	if _, err := OptimizeRosen(rule); err != nil {
		t.Fatal(err)
	}
	if got := stubLast(t); got != want || !strings.HasPrefix(want, "function optimize.rosen\n") {
		t.Errorf("the object made the call\n%s\nits strategy\n%s", got, want)
	}
	// (lane w819: a k-d tree, which holds no fit, is the points it was made of)
	points := Vector([]float64{0, 1, 3})
	if _, err := OptimizeRosen(points); err != nil {
		t.Fatal(err)
	}
	want = stubLast(t)
	tree, err := NewSpatialKDTree(points)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := OptimizeRosen(tree); err != nil {
		t.Fatal(err)
	}
	if got := stubLast(t); got != want {
		t.Errorf("the tree made the call\n%s\nits points\n%s", got, want)
	}
}

// lane w1325: a control path is its coefficients where cdeint takes a path, and its knots and its interpolation go with
// them; one of the two that the call gives itself stands
func TestStubFormsAPathObjectBringsItsKnotsAndItsInterpolation(t *testing.T) {
	field, err := NewUserObjective(Str("g.prog"))
	if err != nil {
		t.Fatal(err)
	}
	defer field.Release()
	path, err := NewCdeLinearInterpolation(Vector([]float64{0, 1, 3}), nil)
	if err != nil {
		t.Fatal(err)
	}
	called := func(x, knots Array, opts ...Option) string {
		t.Helper()
		opts = append([]Option{With("func", Nested(field))}, opts...)
		if _, err := CdeCdeint(x, Vector([]float64{1}), Vector([]float64{0, 2}), knots, nil, opts...); err != nil {
			t.Fatal(err)
		}
		return stubLast(t)
	}
	want := called(path.Array("X"), path.Array("grid_points"), With("interpolation", Str("linear")))
	rec := called(path, nil)
	if !strings.HasPrefix(rec, "function cde.cdeint\n") {
		t.Errorf("the path made the call\n%s", rec)
	}
	for _, head := range []string{"array X", "array grid_points", "value interpolation"} {
		if got := recordLine(t, rec, head); got != recordLine(t, want, head) {
			t.Errorf("the path sent %q, its parts %q", got, recordLine(t, want, head))
		}
	}
	mustHave(t, recordLine(t, rec, "value func"), "kind=ESTIMATOR")
	mustHave(t, recordLine(t, rec, "value interpolation"), "text=linear")
	rec = called(path, Vector([]float64{4, 5, 6, 7}), With("interpolation", Str("cubic")))
	mustHave(t, recordLine(t, rec, "array grid_points"), "sum=22")
	mustHave(t, recordLine(t, rec, "value interpolation"), "text=cubic")
}

// lane w785: a method that changes what the object holds (SetYi) answers the changed object, which then makes the calls of
// one made with the new values; the first one stays as it is
func TestStubFormsAnInterpolatorObjectIsChangedIntoAnother(t *testing.T) {
	x, y, z := Vector([]float64{0, 1, 3}), Vector([]float64{0, 10, 30}), Vector([]float64{5, 6, 8})
	at := Vector([]float64{0.5, 2})
	first, err := NewInterpolateBarycentricInterpolator(x, y, nil)
	if err != nil {
		t.Fatal(err)
	}
	fresh, err := NewInterpolateBarycentricInterpolator(x, z, nil)
	if err != nil {
		t.Fatal(err)
	}
	called := func(o InterpolateBarycentricInterpolator) string {
		if _, err := o.Call(at); err != nil {
			t.Fatal(err)
		}
		return stubLast(t)
	}
	old, want := called(first), called(fresh)
	if want == old || !strings.HasPrefix(want, "function interpolate.barycentric_interpolate\n") {
		t.Fatalf("the object made with other values made the call\n%s", want)
	}
	changed, err := first.SetYi(z)
	if err != nil {
		t.Fatal(err)
	}
	if got := stubLast(t); !strings.HasPrefix(got, "function interpolate.barycentric_weights\n") || !strings.Contains(got, "\narray yi ") {
		t.Errorf("SetYi made the call\n%s", got)
	}
	if got := called(changed); got != want {
		t.Errorf("the changed object made the call\n%s\none made with the values\n%s", got, want)
	}
	if got := called(first); got != old {
		t.Errorf("the first object changed: its call is\n%s", got)
	}
}

// stubLast is the stub's record of the last estimator call (stub.last).
func stubLast(t *testing.T) string {
	t.Helper()
	o, ok := stubCall(t, "stub.last", nil).Get("call")
	if !ok {
		t.Fatal("stub.last answered no output 'call'")
	}
	text, ok := o.Array.(TextValue)
	if !ok {
		t.Fatalf("stub.last's output is %T, not one text", o.Array)
	}
	return string(text)
}

func TestStubFormsARefusedSetParamsLeavesTheState(t *testing.T) {
	m, err := newModel("KMeans", []Option{With("n_clusters", Int(3))})
	if err != nil {
		t.Fatal(err)
	}
	defer m.Release()
	if err := m.SetParams(With("n_clusters", Str("refuse"))); err == nil {
		t.Fatal("set_params 'refuse' was not refused")
	}
	if v, err := m.Param("n_clusters"); err != nil || v != int64(3) {
		t.Errorf("n_clusters after the refusal %v, %v", v, err)
	}
	if err := m.SetParams(With("n_clusters", Int(5))); err != nil {
		t.Fatal(err)
	}
	if v, err := m.Param("n_clusters"); err != nil || v != int64(5) {
		t.Errorf("n_clusters %v, %v", v, err)
	}
}

// TestStubFormsTheAdaptersOwnPacking: what the adapter builds itself, before any call (moved from the deleted
// runtime_test.go, which ran over the real library only): THE LENT RULE (MOJOLEARN_VALUE_LENT 256: every float64 ARRAY
// value is lent and pinned with a pin of its own, a TEXT or INTEGERS value is not, a name given twice lends the last
// only, another holder pins under its own pin), a CSR as ONE descriptor of three pinned buffers (MOJOLEARN_LAYOUT_SPARSE
// 1024) and a CSR of too few row pointers refused, a list's None item sent as no array, WriteFile leaving no cut file
// when it fails, and models dropped unreachable freed once each by their finalizers.
func TestStubFormsTheAdaptersOwnPacking(t *testing.T) {
	const lentBit = 256
	big := make([]float64, 64)
	keys := []string{"a", "b", "c", "d"}
	values := []Value{VectorValue(big), Str("x"), Integers(4, 5), VectorValue([]float64{1, 2, 3})}
	p, err := pack(keys, values)
	if err != nil {
		t.Fatal(err)
	}
	defer p.free()
	lent := lend(p, keys, values)
	if int64(p.kinds[0])&lentBit == 0 || int64(p.kinds[1])&lentBit != 0 || int64(p.kinds[2])&lentBit != 0 ||
		int64(p.kinds[3])&lentBit == 0 {
		t.Errorf("kinds %v; want a and d lent, b and c not", p.kinds)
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
	if int64(q.kinds[0])&lentBit != 0 || int64(q.kinds[1])&lentBit == 0 || len(l2) != 1 || l2["a"].index != 1 {
		t.Errorf("a name given twice: kinds %v, lent %v; want only the last lent", q.kinds, l2)
	}
	unpinAll(l2)

	s := &CSR{Rows: 2, Cols: 3, Indptr: []int64{0, 1, 3}, Indices: []int64{2, 0, 1}, Data: []float64{1, 2, 3}}
	v, err := viewOf(s)
	if err != nil || v.rows != 2 || v.cols != 3 || v.dtype != 1024 || len(v.pins) != 3 || v.ptr == nil {
		t.Errorf("a 2 x 3 CSR's view: %+v, %v; want dtype MOJOLEARN_LAYOUT_SPARSE (1024) and three pinned buffers", v, err)
	}
	// lengths that disagree with the shape go over as they are, with their counts: the core refuses them
	// (src/core/sparse_counts.mojo), Go decides nothing
	short, err := viewOf(&CSR{Rows: 3, Cols: 3, Indptr: []int64{0, 1}, Indices: []int64{0}, Data: []float64{1, 2}})
	if err != nil {
		t.Errorf("a CSR of 3 rows and 2 row pointers was refused by Go: %v", err)
	} else if words := unsafe.Slice((*int64)(short.ptr), 15); words[1] != 3 || words[3] != 1 ||
		!reflect.DeepEqual(words[12:], []int64{2, 1, 2}) {
		t.Errorf("a short CSR's descriptor: rows %d nnz %d counts %v; want 3, 1 and [2 1 2]", words[1], words[3],
			words[12:])
	}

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

	m, err := newModel("KMeans", nil)
	if err != nil {
		t.Fatal(err)
	}
	defer m.Release()
	dir := t.TempDir()
	taken := filepath.Join(dir, "taken")
	if err := os.Mkdir(taken, 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(taken, "keep"), []byte("x"), 0o644); err != nil {
		t.Fatal(err)
	}
	if err := m.WriteFile(taken); err == nil {
		t.Errorf("WriteFile over a directory succeeded")
	}
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatal(err)
	}
	if len(entries) != 1 || entries[0].Name() != "taken" || !entries[0].IsDir() {
		t.Errorf("after a failed WriteFile the directory holds %d entries; want only the directory \"taken\"", len(entries))
	}
	path := filepath.Join(dir, "km.mojolearn")
	if err := m.WriteFile(path); err != nil {
		t.Fatal(err)
	}
	back, err := loadModelFile("", path)
	if err != nil {
		t.Fatalf("the written file does not load: %v", err)
	}
	_ = back.Release()

	live, doubles := stubCounts(t)
	// driver-loop: over the models the finalizer check drops
	for i := 0; i < 200; i++ {
		if _, err := newModel("StandardScaler", nil); err != nil {
			t.Fatal(err)
		}
	}
	runtime.GC()
	runtime.GC()
	// (a finalizer runs on its own goroutine after the collection: wait for the count, a bounded number of rounds)
	for k := 0; k < 50; k++ {
		if l, _ := stubCounts(t); l <= live {
			break
		}
		runtime.GC()
		time.Sleep(10 * time.Millisecond)
	}
	if l, d := stubCounts(t); l != live || d != doubles {
		t.Errorf("after 200 dropped models: live %d (was %d), double frees %d (was %d)", l, live, d, doubles)
	}
}

// TestStubFormsTheVerifyCallAndItsRows: the verify entry sends every lane and the tamper flag as given and reads every
// row of the report and of the coverage (the stub's canned two-lane report; nothing is verified).
func TestStubFormsTheVerifyCallAndItsRows(t *testing.T) {
	fields := []string{"lane", "kind", "outcome", "digest", "expected", "text"}
	for _, flags := range []int64{0, 1} {
		cols, err := verifyColumns(false, flags, verifyAll, fields)
		if err != nil {
			t.Fatalf("verify flags %d: %v", flags, err)
		}
		if rec := stubLast(t); !strings.HasPrefix(rec, "verify_run lane=-1 flags="+strconv.FormatInt(flags, 10)) {
			t.Errorf("the verify call's record: %s", rec)
		}
		for _, name := range fields {
			a, ok := cols[name]
			if !ok || a == nil || len(a.Shape()) == 0 || a.Shape()[0] != 2 {
				t.Errorf("verify column %s: %v", name, a)
			}
		}
	}
	// the optional verify test (the manifest's verify_test): its name goes to mojolearn_verify_find as given, its lane
	// to mojolearn_verify_run
	if rows, err := VerifyTest(false, "stub.function"); err != nil || len(rows) != 2 {
		t.Errorf("VerifyTest(false, \"stub.function\"): %v, %v", rows, err)
	} else if rec := stubLast(t); !strings.HasPrefix(rec, "verify_run lane=1 flags=0") {
		t.Errorf("a named verify test's record: %s", rec)
	}
	if _, err := VerifyTest(false, "no_such_test"); err == nil {
		t.Errorf("an unknown verify test was not refused")
	} else if rec := stubLast(t); !strings.HasPrefix(rec, "verify_find no_such_test") {
		t.Errorf("an unknown verify test's record: %s", rec)
	}
	// the existing call form is unchanged (a func(bool) value too): every lane
	var plain func(bool) ([]VerifyRow, error) = Verify
	if rows, err := plain(false); err != nil || len(rows) != 2 {
		t.Errorf("Verify(false): %v, %v", rows, err)
	} else if rec := stubLast(t); !strings.HasPrefix(rec, "verify_run lane=-1 flags=0") {
		t.Errorf("the plain verify's record: %s", rec)
	}
	cov, err := verifyColumns(true, 0, verifyAll, []string{"name", "lane"})
	if err != nil {
		t.Fatalf("verify coverage: %v", err)
	}
	if rec := stubLast(t); !strings.HasPrefix(rec, "verify_coverage") {
		t.Errorf("the coverage call's record: %s", rec)
	}
	if a := cov["name"]; a == nil || len(a.Shape()) == 0 || a.Shape()[0] != 1 {
		t.Errorf("coverage column name: %v", a)
	}
}

// TestStubFormsANumberIsTheArrayItStandsFor: an orbit's mu, a number by the option callers write, is an array of rank 0 under
// that name; an array given by the option beside it is itself; left out, or a nil array, it is not sent.
func TestStubFormsANumberIsTheArrayItStandsFor(t *testing.T) {
	kepler := func(opts ...Option) string {
		t.Helper()
		opts = append(opts, AstroStateToKeplerDeg(true))
		if _, err := AstroStateToKepler(Vector([]float64{1, 2, 3}), Vector([]float64{4, 5, 6}), opts...); err != nil {
			t.Fatal(err)
		}
		return stubLast(t)
	}
	for _, rec := range []string{kepler(), kepler(AstroStateToKeplerMuArray(nil))} {
		if !strings.HasPrefix(rec, "function astro.state_to_kepler\n") || strings.Contains(rec, "mu") {
			t.Errorf("a call without mu: %s", rec)
		}
		mustHave(t, recordLine(t, rec, "value deg"), "kind=BOOL")
	}
	rec := kepler(AstroStateToKeplerMu(2.5))
	mustHave(t, recordLine(t, rec, "array mu"), "rank=0", "sum=2.5")
	if strings.Contains(rec, "value mu") {
		t.Errorf("mu went among the values too: %s", rec)
	}
	mustHave(t, recordLine(t, kepler(With("mu", Int(3))), "array mu"), "rank=0", "sum=3")
	mustHave(t, recordLine(t, kepler(AstroStateToKeplerMuArray(Vector([]float64{7, 8}))), "array mu"), "rank=1 shape=2", "sum=15")
}

// TestStubFormsTransformAndFitTransformOfACSR (lane w481): a *CSR X's Transform and FitTransform are each ONE call with
// no dst and a RESULT ("out dst=0 result=1" in the stand-in's record), op TRANSFORM and op FIT, answered as a *CSR of
// the RESULT's parts (the stand-in's canned group "sparse_same"). FitTransform sent a dense dst, which the core refuses
// for a sparse X.
func TestStubFormsTransformAndFitTransformOfACSR(t *testing.T) {
	s := &CSR{Rows: 2, Cols: 3, Indptr: []int64{0, 2, 3}, Indices: []int64{0, 2, 1}, Data: []float64{1, 2, 3}}
	lt, err := NewLog1pTransformer(Log1pTransformerParams{})
	if err != nil {
		t.Fatal(err)
	}
	defer lt.Release()
	fitted, err := lt.FitTransform(s)
	if err != nil {
		t.Fatal(err)
	}
	check := func(what string, op int, got any) {
		t.Helper()
		rec := stubLast(t)
		if !strings.HasPrefix(rec, "member op="+strconv.Itoa(op)+"\n") || !strings.Contains(rec, "\nout dst=0 result=1\n") {
			t.Errorf("%s of a CSR: the record %q; want op %d, no dst and a RESULT", what, rec, op)
		}
		c, ok := got.(*CSR)
		if !ok || c.Rows != 2 || c.Cols != 3 || !reflect.DeepEqual(c.Data, []float64{0.5, 1.5, 2.5}) ||
			!reflect.DeepEqual(c.Indptr, []int64{0, 2, 3}) || !reflect.DeepEqual(c.Indices, []int64{0, 2, 1}) {
			t.Errorf("%s of a CSR answered %#v; want the *CSR of the RESULT's parts", what, got)
		}
	}
	check("FitTransform", opFit, any(fitted))
	out, err := lt.Transform(s)
	if err != nil {
		t.Fatal(err)
	}
	check("Transform", opTransform, any(out))
}

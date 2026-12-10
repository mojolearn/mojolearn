// SPDX-License-Identifier: Apache-2.0

// THE MEMBER CASE INTERPRETER of the Go runner (lane mrun-g1, 2026-12-09; the form: docs/plans/CONFORMANCE_MEMBER_CASES.md;
// the records: tools/ops/conformance_cases.py `member_records`; THE REFERENCE: src/capi/tests/member_cases_run.h, whose
// function each piece names in brackets). Each M record of the case file is ONE CASE: the case's estimator made by name
// with its construct values (NewModel), then each call in order through this package's public API: a method by its
// Python name (Model.CallMethod: X / y / SampleWeight, its keyword values, KeywordArrays for the arrays its block
// takes), an attribute (Model.Attribute, Model.AttributeShape), a save (MarshalBinary, ModelFormat), a load (Load), a
// make (NewModel), a clone (CloneEstimator), set_params (SetParams), a digest (Digest). After each call, the refusal
// that applies on this library's column or else every expectation that applies. NO per-case code.
//
// Every expectation word of the C interpreter is implemented with its meaning. What Go reads differently (named so a
// reader of a failure knows): an attribute's dtype is the PRESENTED dtype (mojolearn_estimator_attribute_form, as the
// typed accessors return it; the C reads it as stored); a BOOL output is Boolean (Go's bool form); a rank-0 number of a
// RESULT reads as a 1 x 1 Matrix (its shape [1, 1]). A case whose fit states a classes word other than the core's
// label encoding (0 / -1) is SKIPPED by name: the Go fit passes MOJOLEARN_CLASSES_GIVEN (the core routes y by the
// method's schema), it has no form for another word.
//
// OWNERSHIP: every model a case makes, loads or clones is closed at the case's end; every input array is kept
// referenced to the case's end (the header's BORROWED INPUTS rule: GCNConv's forward borrows x until its next
// backward). A failing check names the case (lane.name), the call index and its op.
//
// PARALLEL PLAN: the cases are independent units, each a parallel subtest (GOMAXPROCS of them at once, every core);
// the core's process lock serializes the calls of a kind that is not free-threaded; each case's files are uniquely
// named.

package mojolearn

import (
	"bytes"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"testing"
)

// memberCaseRecords: the M records, in the file's order (loadConformanceCases)
var memberCaseRecords []caseNode

// mcField is one output read as data [mc_field]: its dtype, shape (rank = len), elements as float64 (a complex
// element's (re, im) parts), its text (a TEXT output: the values back to back, each NUL-ended) and the Go array it
// came from (an input of a later call).
type mcField struct {
	dtype  DType
	shape  []int
	values []float64
	text   []byte
	isText bool
	array  Array
	none   bool
}

// mcSlot is one named result of a case: a state (model), a method's answer (outs, value), or fields by name (an
// attribute, a digest, a save's format and length, with its bytes).
type mcSlot struct {
	model  *Model
	outs   Outputs
	value  float64
	answer bool
	fields map[string]mcField
	first  string
	bytes  []byte
}

type mcCase struct {
	t     *testing.T
	lane  string
	name  string
	call  int
	op    string
	col   LibraryColumn
	slots map[string]*mcSlot
	// keep: every model (closed at the end) and every input array (referenced to the end)
	models []*Model
	keep   []Array
}

func (c *mcCase) fail(format string, args ...any) {
	c.t.Helper()
	where := "(the make)"
	if c.call >= 0 {
		where = "call " + strconv.Itoa(c.call) + " (" + c.op + ")"
	}
	c.t.Errorf("FAIL member case %s.%s %s: %s", c.lane, c.name, where, fmt.Sprintf(format, args...))
}

// [mc_column_matches]: 1 this column, 0 another, -1 a word this runner does not know (the case fails)
func mcColumnMatches(word string, col LibraryColumn) int {
	gpu, fast := col.Device == "gpu", col.NumericMode == "fast"
	switch word {
	case "", "any":
		return 1
	case "cpu":
		return b2i(!gpu)
	case "gpu":
		return b2i(gpu)
	case "identical":
		return b2i(!fast)
	case "fast":
		return b2i(fast)
	case "gpu_identical":
		return b2i(gpu && !fast)
	case "gpu_fast":
		return b2i(gpu && fast)
	case "gpu_fast_cuda_hip":
		return b2i(gpu && fast && (col.Vendor == "cuda" || col.Vendor == "hip"))
	}
	return -1
}

func b2i(b bool) int {
	if b {
		return 1
	}
	return 0
}

// [mc_case_dir, mc_text]: {case_dir} is $MOJOLEARN_CASE_DIR, else build/capi (relative to the repository root, where the
// runner runs, as the C does)
func mcCaseDir() string {
	if d := os.Getenv("MOJOLEARN_CASE_DIR"); d != "" {
		return d
	}
	return "build/capi"
}

func mcText(s string) string { return strings.ReplaceAll(s, "{case_dir}", mcCaseDir()) }

// mcNumber is a number word of a record ("inf" / "-inf" / "nan" as texts too)
func mcNumber(n caseNode) float64 {
	if n.kind == 's' {
		f, _ := statedFloat(n)
		return f
	}
	return n.number()
}

// ---- reading an output as data [mc_element, mc_field_values, mc_result_field, mc_attribute_field] ----------------

func half(h uint16) float64 {
	e, m := int(h>>10)&31, float64(h&1023)
	var v float64
	switch {
	case e == 0:
		v = math.Ldexp(m, -24)
	case e == 31 && m != 0:
		v = math.NaN()
	case e == 31:
		v = math.Inf(1)
	default:
		v = math.Ldexp(m+1024, e-25)
	}
	if h&0x8000 != 0 {
		return -v
	}
	return v
}

func elemsOf[T Number](d []T) []float64 {
	out := make([]float64, 0, len(d))
	for _, x := range d {
		switch v := any(x).(type) {
		case complex64:
			out = append(out, float64(real(v)), float64(imag(v)))
		case complex128:
			out = append(out, real(v), imag(v))
		case BFloat16:
			out = append(out, float64(math.Float32frombits(uint32(v)<<16)))
		case Float16:
			out = append(out, half(uint16(v)))
		case float32:
			out = append(out, float64(v))
		case float64:
			out = append(out, v)
		case int32:
			out = append(out, float64(v))
		case int64:
			out = append(out, float64(v))
		case uint8:
			out = append(out, float64(v))
		case uint32:
			out = append(out, float64(v))
		case int8:
			out = append(out, float64(v))
		}
	}
	return out
}

func matrixField[T Number](m *Matrix[T]) mcField {
	f := mcField{dtype: m.DType(), values: elemsOf(m.Data), array: m}
	if m.vector {
		f.shape = []int{m.Rows}
	} else {
		f.shape = []int{m.Rows, m.Cols}
	}
	return f
}

func tensorField[T Number](t *Tensor[T]) mcField {
	return mcField{dtype: t.DType(), values: elemsOf(t.Data), shape: append([]int(nil), t.Extents...), array: t}
}

// fieldOf is a Go output array as data (nil: None, no element).
func fieldOf(a Array) (mcField, bool) {
	switch v := a.(type) {
	case nil:
		return mcField{none: true, dtype: -1}, true
	case Labels:
		var b bytes.Buffer
		for _, s := range v {
			b.WriteString(s)
			b.WriteByte(0)
		}
		return mcField{dtype: Text, shape: []int{len(v)}, text: b.Bytes(), isText: true, array: v}, true
	case TextValue:
		return mcField{dtype: Text, text: append([]byte(v), 0), isText: true, array: v}, true
	case *Bools:
		f := mcField{dtype: Boolean, array: v, values: make([]float64, len(v.Data))}
		for i, x := range v.Data {
			if x {
				f.values[i] = 1
			}
		}
		f.shape = []int{v.Rows, v.Cols}
		if v.vector {
			f.shape = []int{v.Rows}
		}
		return f, true
	case *Matrix[float32]:
		return matrixField(v), true
	case *Matrix[float64]:
		return matrixField(v), true
	case *Matrix[int32]:
		return matrixField(v), true
	case *Matrix[int64]:
		return matrixField(v), true
	case *Matrix[uint8]:
		return matrixField(v), true
	case *Matrix[uint32]:
		return matrixField(v), true
	case *Matrix[int8]:
		return matrixField(v), true
	case *Matrix[complex64]:
		return matrixField(v), true
	case *Matrix[complex128]:
		return matrixField(v), true
	case *Matrix[BFloat16]:
		return matrixField(v), true
	case *Matrix[Float16]:
		return matrixField(v), true
	case *Tensor[float32]:
		return tensorField(v), true
	case *Tensor[float64]:
		return tensorField(v), true
	case *Tensor[int32]:
		return tensorField(v), true
	case *Tensor[int64]:
		return tensorField(v), true
	case *Tensor[uint8]:
		return tensorField(v), true
	case *Tensor[uint32]:
		return tensorField(v), true
	case *Tensor[int8]:
		return tensorField(v), true
	case *Tensor[complex64]:
		return tensorField(v), true
	case *Tensor[complex128]:
		return tensorField(v), true
	case *Tensor[BFloat16]:
		return tensorField(v), true
	case *Tensor[Float16]:
		return tensorField(v), true
	}
	return mcField{}, false
}

func scalarField(v float64) mcField {
	return mcField{dtype: Float64, values: []float64{v}, array: &Matrix[float64]{Rows: 1, Cols: 1, Data: []float64{v}}}
}

func textField(s string) mcField {
	return mcField{dtype: Text, text: []byte(s), isText: true, array: TextValue(s)}
}

// outputField is output `name` of a method's answer: a dotted name walks the nested value (a mapping by key, a list
// by index)
func outputField(outs Outputs, name string) (mcField, bool) {
	parts := strings.Split(name, ".")
	o, ok := outs.Get(parts[0])
	for _, p := range parts[1:] { // small-loop(a dotted name's few parts)
		if !ok {
			break
		}
		if o.Map != nil {
			o, ok = o.Map.Get(p)
		} else if k, err := strconv.Atoi(p); err == nil && k >= 0 && k < len(o.Items) {
			o = o.Items[k]
		} else {
			ok = false
		}
	}
	if !ok {
		return mcField{}, false
	}
	if o.Absent {
		return mcField{none: true, dtype: -1}, true
	}
	if o.Array == nil && o.Items == nil && o.Map == nil {
		return scalarField(o.Scalar), true
	}
	return fieldOf(o.Array)
}

// [mc_read]: output `name` of slot s ("" its one output)
func (c *mcCase) read(s *mcSlot, sname, name string) (mcField, bool) {
	c.t.Helper()
	if s.answer {
		if name == "" {
			var public []Output
			for _, o := range s.outs {
				if o.Warnings == nil {
					public = append(public, o)
				}
			}
			if len(public) == 0 {
				return scalarField(s.value), true
			}
			if len(public) != 1 {
				c.fail("%s answers %d outputs: the expectation names one (of)", sname, len(public))
				return mcField{}, false
			}
			name = public[0].Name
		}
		if f, ok := outputField(s.outs, name); ok {
			return f, true
		}
		if name == "value" {
			return scalarField(s.value), true
		}
		c.fail("no output %s", name)
		return mcField{}, false
	}
	if s.fields != nil {
		if name == "" {
			name = s.first
		}
		if f, ok := s.fields[name]; ok {
			return f, true
		}
	}
	if name == "" {
		name = "(its one)"
	}
	c.fail("%s holds no output %s", sname, name)
	return mcField{}, false
}

// [mc_read_ref]: "$k" or "$k.field" of an earlier call
func (c *mcCase) readRef(ref string) (mcField, bool) {
	c.t.Helper()
	head, field, _ := strings.Cut(ref, ".")
	s := c.slots[head]
	if s == nil {
		c.fail("%s: no earlier result %s (refused, or never made)", ref, head)
		return mcField{}, false
	}
	return c.read(s, head, field)
}

// ---- inputs [mc_values, mc_arrays] -------------------------------------------------------------------------------

// value is a call value {key, kind, number, integer, text, tuple, texts, integers, ref} as the Value Go passes.
func (c *mcCase) value(v caseNode) (Value, bool) {
	switch kind := v.field("kind").text(); kind {
	case "int":
		return Int(v.field("integer").i), true
	case "float":
		return Float(mcNumber(v.field("number"))), true
	case "bool":
		return Bool(v.field("integer").i != 0), true
	case "str":
		return Str(mcText(v.field("text").text())), true
	case "None":
		return None(), true
	case "numbers":
		t := v.field("tuple")
		out := make([]float64, len(t.items))
		for k, x := range t.items {
			out[k] = mcNumber(x)
		}
		return Numbers(out...), true
	case "integers":
		t := v.field("integers")
		out := make([]int64, len(t.items))
		for k, x := range t.items {
			out[k] = x.i
		}
		return Integers(out...), true
	case "texts":
		t := v.field("texts")
		out := make([]string, len(t.items))
		for k, x := range t.items {
			out[k] = mcText(x.text())
		}
		return Texts(out...), true
	case "estimator":
		ref := v.field("ref").text()
		s := c.slots[ref]
		if s == nil || s.model == nil {
			c.fail("value %s: %s is no state of this case", v.field("key").text(), ref)
			return Value{}, false
		}
		return Nested(s.model), true
	default:
		c.fail("a value of kind %s this runner does not know", kind)
		return Value{}, false
	}
}

func recordElems[T Number](data caseNode, conv func(caseNode) T) []T {
	out := make([]T, len(data.items))
	for k, x := range data.items {
		out[k] = conv(x)
	}
	return out
}

func intOf(x caseNode) int64 {
	if x.kind == 'i' {
		return x.i
	}
	return int64(mcNumber(x))
}

// shaped is d in the form its destination takes [mc_method's x / y / weights / block]: x of rank 1 n x 1, rank 2
// rows x cols, rank 3 (n, t, f) a Tensor (one strided descriptor); y rank 1 a vector, rank 2 a matrix; the weights a
// vector; a block array a Tensor of exactly its extents (the block's rank and shape as the record states them).
func shaped[T Number](d []T, shape []int, to string) Array {
	switch {
	case to == "block" || len(shape) > 2:
		return &Tensor[T]{Extents: shape, Data: d}
	case len(shape) == 2:
		return &Matrix[T]{Rows: shape[0], Cols: shape[1], Data: d}
	}
	return Vector(d)
}

// array is one record array {key, to, dtype, shape, data, ref} as the Go array passed.
func (c *mcCase) array(a caseNode) (Array, bool) {
	to := a.field("to").text()
	if ref := a.field("ref").text(); ref != "" {
		f, ok := c.readRef(ref)
		if !ok {
			return nil, false
		}
		return f.array, true
	}
	shape := intsOfNode(a.field("shape"))
	data := a.field("data")
	switch dt := a.field("dtype").text(); dt {
	case "TEXT":
		l := make(Labels, len(data.items))
		for k, x := range data.items {
			l[k] = x.text()
		}
		return l, true
	case "F32":
		return shaped(recordElems(data, func(x caseNode) float32 { return float32(mcNumber(x)) }), shape, to), true
	case "F64":
		return shaped(recordElems(data, mcNumber), shape, to), true
	case "I32":
		return shaped(recordElems(data, func(x caseNode) int32 { return int32(intOf(x)) }), shape, to), true
	case "I64":
		return shaped(recordElems(data, intOf), shape, to), true
	case "U8":
		return shaped(recordElems(data, func(x caseNode) uint8 { return uint8(intOf(x)) }), shape, to), true
	case "U32":
		return shaped(recordElems(data, func(x caseNode) uint32 { return uint32(intOf(x)) }), shape, to), true
	case "I8":
		return shaped(recordElems(data, func(x caseNode) int8 { return int8(intOf(x)) }), shape, to), true
	case "BF16":
		return shaped(recordElems(data, func(x caseNode) BFloat16 { return BFloat16(intOf(x)) }), shape, to), true
	case "BOOL":
		b := make([]bool, len(data.items))
		for k, x := range data.items {
			b[k] = intOf(x) != 0
		}
		if len(shape) == 2 {
			return &Bools{Rows: shape[0], Cols: shape[1], Data: b}, true
		}
		return BoolVector(b), true
	case "C64", "C128":
		parts := recordElems(data, mcNumber)
		if dt == "C64" {
			d := make([]complex64, len(parts)/2)
			for k := range d {
				d[k] = complex(float32(parts[2*k]), float32(parts[2*k+1]))
			}
			return shaped(d, shape, to), true
		}
		d := make([]complex128, len(parts)/2)
		for k := range d {
			d[k] = complex(parts[2*k], parts[2*k+1])
		}
		return shaped(d, shape, to), true
	default:
		c.fail("array %s: a dtype %q this runner does not know", a.field("key").text(), dt)
		return nil, false
	}
}

// ---- refusals and expectations [mc_refusal_here, mc_check_refusal, mc_close, mc_expect] --------------------------

func (c *mcCase) refusalHere(list caseNode) (caseNode, bool) {
	for _, r := range list.items {
		if mcColumnMatches(r.field("column").text(), c.col) == 1 {
			return r, true
		}
	}
	return caseNode{}, false
}

func errText(err error) string {
	if e, ok := err.(*Error); ok {
		return e.Text
	}
	return err.Error()
}

func (c *mcCase) checkRefusal(err error, r caseNode) {
	c.t.Helper()
	match, want := r.field("match").text(), r.field("text").text()
	if err == nil {
		c.fail("was not refused (expected %s %q)", match, want)
		return
	}
	got := errText(err)
	good := false
	switch match {
	case "text":
		good = got == want
	case "prefix":
		good = strings.HasPrefix(got, want)
	case "contains":
		good = strings.Contains(got, want)
	case "not_contains":
		good = got != "" && !strings.Contains(got, want)
	case "any":
		good = got != ""
	}
	if !good {
		c.fail("refused with\n  got:  %s\n  want (%s): %s", got, match, want)
	}
}

func mcClose(got, want, tol, rtol float64, absolute bool) bool {
	if absolute {
		got, want = math.Abs(got), math.Abs(want)
	}
	if math.IsNaN(want) {
		return math.IsNaN(got)
	}
	if tol == 0 && rtol == 0 {
		return math.Float64bits(got) == math.Float64bits(want) // the same bits
	}
	if math.IsInf(want, 0) {
		return got == want
	}
	return math.Abs(got-want) <= tol+rtol*math.Abs(want)
}

// the dtype word's DType (goCaseDTypes, TEXT; BOOL is Go's Boolean)
func mcDType(word string) DType {
	switch word {
	case "TEXT":
		return Text
	case "BOOL":
		return Boolean
	}
	if d, ok := goCaseDTypes[word]; ok {
		return d
	}
	return -2
}

func firstText(t []byte) string {
	if i := bytes.IndexByte(t, 0); i >= 0 {
		return string(t[:i])
	}
	return string(t)
}

func (c *mcCase) expect(s *mcSlot, sname string, x caseNode) {
	c.t.Helper()
	if mcColumnMatches(x.field("column").text(), c.col) != 1 {
		return
	}
	of := x.field("of").text()
	tol, rtol := mcNumber(x.field("tolerance")), mcNumber(x.field("rtol"))
	absolute := x.field("abs").kind == 't'
	what := of
	if what == "" {
		what = "its output"
	}
	f, ok := c.read(s, sname, of)
	if !ok {
		return
	}
	if e := x.field("dtype"); !e.null() && f.dtype != mcDType(e.text()) {
		c.fail("%s: dtype %d, expected %s", what, f.dtype, e.text())
	}
	if e := x.field("shape"); e.kind == 'a' {
		want := intsOfNode(e)
		same := len(f.shape) == len(want)
		for k := 0; same && k < len(want); k++ {
			same = f.shape[k] == want[k]
		}
		if !same {
			c.fail("%s: shape %v differs from the expected shape %v", what, f.shape, want)
		}
	}
	if e := x.field("text"); !e.null() && (!f.isText || firstText(f.text) != e.text()) {
		got := "(no text)"
		if f.isText {
			got = firstText(f.text)
		}
		c.fail("%s: text\n  got:  %s\n  want: %s", what, got, e.text())
	}
	for _, neg := range []bool{false, true} {
		key := "contains"
		if neg {
			key = "not_contains"
		}
		e := x.field(key)
		if e.null() {
			continue
		}
		joined := ""
		if f.isText {
			joined = string(bytes.ReplaceAll(f.text, []byte{0}, []byte{'\n'}))
		}
		for _, p := range e.items {
			has := f.isText && strings.Contains(joined, p.text())
			if has == neg {
				verb := "lacks"
				if neg {
					verb = "holds"
				}
				shown := joined
				if len(shown) > 600 {
					shown = shown[:600]
				}
				c.fail("%s: the text %s %q: %s", what, verb, p.text(), shown)
			}
		}
	}
	if e := x.field("values"); e.kind == 'a' {
		if len(f.values) != len(e.items) {
			c.fail("%s: %d elements, expected %d", what, len(f.values), len(e.items))
		}
		for i := 0; i < len(e.items) && i < len(f.values); i++ {
			if want := mcNumber(e.items[i]); !mcClose(f.values[i], want, tol, rtol, absolute) {
				c.fail("%s[%d] = %.17g, expected %.17g (tolerance %g, rtol %g, sign-free %v)", what, i, f.values[i],
					want, tol, rtol, absolute)
			}
		}
	}
	for _, differ := range []bool{false, true} {
		key := "same_as"
		if differ {
			key = "differs_from"
		}
		e := x.field(key)
		if e.null() {
			continue
		}
		g, ok := c.readRef(e.text())
		if !ok {
			continue
		}
		same := len(g.values) == len(f.values) && f.isText == g.isText
		if same && f.isText {
			same = bytes.Equal(f.text, g.text)
		}
		for i := 0; same && !f.isText && i < len(f.values); i++ {
			t, r := tol, rtol
			if differ {
				t, r = 0, 0
			}
			same = mcClose(f.values[i], g.values[i], t, r, absolute)
		}
		if same == differ {
			verb := "differs from"
			if differ {
				verb = "is the same as"
			}
			c.fail("%s %s %s", what, verb, e.text())
		}
	}
	if x.has("finite") {
		for i, v := range f.values {
			if math.IsNaN(v) || math.IsInf(v, 0) {
				c.fail("%s[%d] = %g is not finite", what, i, v)
				break
			}
		}
	}
	if e := x.field("range"); e.kind == 'a' && len(e.items) == 2 {
		lo, hi := mcNumber(e.items[0]), mcNumber(e.items[1])
		for i, v := range f.values {
			if !(v >= lo && v <= hi) {
				c.fail("%s[%d] = %.17g is outside [%g, %g]", what, i, v, lo, hi)
				break
			}
		}
	}
	if e := x.field("rows_sum"); !e.null() {
		want := mcNumber(e)
		rows := 1
		if len(f.shape) == 2 {
			rows = f.shape[0]
		}
		cols := 0
		if rows > 0 && len(f.values) > 0 {
			cols = len(f.values) / rows
		}
		for i := 0; i < rows; i++ {
			sum := 0.0
			for j := 0; j < cols; j++ {
				sum += f.values[i*cols+j]
			}
			if !(math.Abs(sum-want) <= tol+rtol*math.Abs(want)) {
				c.fail("%s row %d sums to %.17g, expected %g (tolerance %g, rtol %g)", what, i, sum, want, tol, rtol)
			}
		}
	}
	if e := x.field("monotone"); !e.null() {
		up := e.text() == "up"
		for i := 1; i < len(f.values); i++ {
			if (up && f.values[i] < f.values[i-1]) || (!up && f.values[i] > f.values[i-1]) {
				c.fail("%s is not monotone %s at %d", what, e.text(), i)
				break
			}
		}
	}
	if e := x.field("in_set"); e.kind == 'a' {
		for i, v := range f.values {
			found := false
			for _, p := range e.items {
				if found = mcClose(v, mcNumber(p), tol, rtol, absolute); found {
					break
				}
			}
			if !found {
				c.fail("%s[%d] = %.17g is in none of the expected values", what, i, v)
				break
			}
		}
	}
}

// ---- the calls [mc_make, mc_method, mc_call] ---------------------------------------------------------------------

// make is the estimator `cls` made from construct values (the E records' form: caseValue), kept by the case
func (c *mcCase) make(cls string, construct caseNode) (*Model, error, bool) {
	opts := make([]Option, 0, len(construct.items))
	for _, k := range construct.items {
		kind := k.field("kind").text()
		v, err := caseValue(kind, k.field("value"), int(k.field("cols").number()))
		if err != nil {
			c.fail("a construct value this runner cannot pass: %v", err)
			return nil, nil, false
		}
		if kind == "str" {
			v = Str(mcText(k.field("value").text()))
		}
		opts = append(opts, With(k.field("param").text(), v))
	}
	m, err := NewModel(cls, opts...)
	if err == nil {
		c.models = append(c.models, m)
	}
	return m, err, true
}

func (c *mcCase) method(on *Model, name string, call caseNode) (*mcSlot, error, bool) {
	var x, y Array
	var opts []CallOption
	for _, v := range call.field("values").items {
		val, ok := c.value(v)
		if !ok {
			return nil, nil, false
		}
		opts = append(opts, Keyword(v.field("key").text(), val))
	}
	for _, a := range call.field("arrays").items {
		arr, ok := c.array(a)
		if !ok {
			return nil, nil, false
		}
		c.keep = append(c.keep, arr)
		switch a.field("to").text() {
		case "x":
			x = arr
		case "y":
			y = arr
		case "weights":
			opts = append(opts, SampleWeight(arr))
		default:
			opts = append(opts, KeywordArrays(a.field("key").text(), arr))
		}
	}
	outs, value, err := on.CallMethod(name, x, y, opts...)
	return &mcSlot{outs: outs, value: value, answer: true}, err, true
}

func (c *mcCase) state(on string) *Model {
	if s := c.slots[on]; s != nil && s.model != nil {
		return s.model
	}
	c.fail("on %s: no such state (refused, or never made)", on)
	return nil
}

func (c *mcCase) runCall(call caseNode) {
	c.t.Helper()
	op, name := call.field("op").text(), call.field("name").text()
	on, as := call.field("on").text(), call.field("as").text()
	c.op = op
	var model *Model
	if op != "make" && op != "load" {
		if model = c.state(on); model == nil {
			return
		}
	}
	var s *mcSlot
	var err error
	ok := true
	switch op {
	case "method":
		s, err, ok = c.method(model, name, call)
	case "attribute":
		a, aerr := model.Attribute(name)
		err = aerr
		if err == nil {
			f, known := fieldOf(a)
			if !known {
				c.fail("attribute %s: a Go form %T this runner does not read", name, a)
				return
			}
			if !f.none && !f.isText {
				if shape, serr := model.AttributeShape(name); serr == nil {
					f.shape = shape
				}
			}
			s = &mcSlot{fields: map[string]mcField{name: f}, first: name}
		}
	case "digest":
		var d string
		if d, err = model.Digest(); err == nil {
			s = &mcSlot{fields: map[string]mcField{"digest": textField(d)}, first: "digest"}
		}
	case "save":
		var b []byte
		if b, err = model.MarshalBinary(); err == nil {
			var format string
			if format, err = ModelFormat(b); err == nil {
				s = &mcSlot{fields: map[string]mcField{"format": textField(format), "length": scalarField(float64(len(b)))},
					first: "format", bytes: b}
			}
		}
	case "load":
		blob := c.slots[on]
		if blob == nil || blob.bytes == nil {
			c.fail("load %s: no saved bytes (the save refused, or never made)", on)
			return
		}
		var e Estimator
		if e, err = Load(blob.bytes); err == nil {
			s = &mcSlot{model: e.base()}
			c.models = append(c.models, s.model)
		}
	case "make":
		var m *Model
		if m, err, ok = c.make(name, call.field("construct")); ok && err == nil {
			s = &mcSlot{model: m}
		}
	case "clone":
		var e Estimator
		if e, err = model.CloneEstimator(); err == nil {
			s = &mcSlot{model: e.base()}
			c.models = append(c.models, s.model)
		}
	case "set_params":
		var opts []Option
		for _, v := range call.field("values").items {
			val, vok := c.value(v)
			if !vok {
				return
			}
			opts = append(opts, With(v.field("key").text(), val))
		}
		err = model.SetParams(opts...)
	default:
		c.fail("an op %q this runner does not know", op)
		return
	}
	if !ok {
		return // the runner could not make the call (printed): nothing of it is checked
	}
	if r, here := c.refusalHere(call.field("refusal")); here {
		c.checkRefusal(err, r)
		return
	}
	if err != nil {
		what := name
		if what == "" {
			what = op
		}
		c.fail("%s refused: %s", what, errText(err))
		return
	}
	for _, x := range call.field("expect").items {
		c.expect(s, as, x)
	}
	if as != "" && s != nil {
		c.slots[as] = s
	}
}

// [mc_files]: the case's files under {case_dir}
func (c *mcCase) files(files caseNode) bool {
	for _, f := range files.items {
		path := filepath.Join(mcCaseDir(), f.field("name").text())
		if err := os.WriteFile(path, []byte(f.field("text").text()), 0o644); err != nil {
			c.fail("the case's file %s could not be written: %v", path, err)
			return false
		}
	}
	return true
}

// [mc_run_case]
func runMemberCase(t *testing.T, r caseNode, col LibraryColumn) {
	c := &mcCase{t: t, lane: r.field("lane").text(), name: r.field("name").text(), call: -1, op: "make", col: col,
		slots: map[string]*mcSlot{}}
	defer func() {
		for k := len(c.models) - 1; k >= 0; k-- {
			_ = c.models[k].Close()
		}
		runtime.KeepAlive(c.keep) // every input array referenced to the case's end (BORROWED INPUTS)
	}()
	switch mcColumnMatches(r.field("column").text(), col) {
	case -1:
		c.fail("a column word %q this runner does not know", r.field("column").text())
		return
	case 0:
		t.Skipf("member case %s.%s: of another column (%s)", c.lane, c.name, r.field("column").text())
	}
	for _, call := range r.field("calls").items {
		if cl := call.field("classes"); cl.kind == 'i' && cl.i != 0 && cl.i != -1 {
			t.Skipf("SKIPPED member case %s.%s: its fit states the classes word %d; the Go fit passes the core's label "+
				"encoding only (MOJOLEARN_CLASSES_GIVEN)", c.lane, c.name, cl.i)
		}
	}
	if !c.files(r.field("files")) {
		return
	}
	if est := r.field("estimator"); est.kind == 's' {
		m, err, ok := c.make(est.s, r.field("construct"))
		if !ok {
			return
		}
		if ref, here := c.refusalHere(r.field("refusal")); here {
			c.checkRefusal(err, ref)
			return
		}
		if err != nil {
			c.fail("%s refused: %s", est.s, errText(err))
			return
		}
		c.slots["$self"] = &mcSlot{model: m}
	}
	for k, call := range r.field("calls").items {
		c.call = k
		c.runCall(call)
	}
}

// TestMemberCases replays every M record of the case file, each its own case (subtest lane.name), on this library's
// column; a case of another column is skipped by name.
func TestMemberCases(t *testing.T) {
	chdirRepositoryRoot(t)
	col, err := Column()
	if err != nil {
		t.Fatalf("the library's column: %v", err)
	}
	for _, r := range memberCaseRecords {
		r := r // (go 1.21: one variable per iteration for the parallel subtest)
		if r.kind != 'o' {
			t.Errorf("member cases: an M record is not an object")
			continue
		}
		t.Run(r.field("lane").text()+"."+r.field("name").text(), func(t *testing.T) {
			t.Parallel() // (independent units over every core: the parent's chdir holds until they all end)
			runMemberCase(t, r, col)
		})
	}
}

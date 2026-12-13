// SPDX-License-Identifier: Apache-2.0

// THE MEMBER CASE INTERPRETER of the Go runner (lane mrun-g1, 2026-12-09; version 2: lane mrun2-g1; the form:
// docs/plans/CONFORMANCE_MEMBER_CASES.md sections 3 to 5 and 8; the records: tools/ops/conformance_cases.py
// `member_records`; THE REFERENCE: src/capi/tests/member_cases_run.h, whose function each piece names in brackets). Each
// M record of the case file is ONE CASE: the case's estimator made by name with its construct values (NewModel), then
// each call in order through this package's API: a method by its Python name (Model.CallMethod: X / y / SampleWeight,
// its keyword values, KeywordArrays for the arrays its block takes), an attribute (Model.Attribute, its stored dtype
// Model.AttributeDType, Model.AttributeShape), a save (MarshalBinary, ModelFormat), a load (Load), a make (NewModel), a
// clone (CloneEstimator), set_params (SetParams), a digest (IdentityDigest); version 2: a public function (the generated
// function's call, or one found by its path), a RESULT attribute's fields or models (Model.AttributeResult: the `result` call), the
// training digest (TrainingDigest), get_params()[key] (the one get_param read Model.Param makes), state outputs taken as
// models (a function's model outputs; (family, handle) words through the package's answeredModel). After each call,
// the refusal that applies on this library's column or else every expectation that applies. NO per-case code.
//
// Every word of the C interpreter is implemented with its meaning, version 2's included (mcWords; a case naming another
// word FAILS naming it). What Go reads differently (named so a reader of a failure knows): a BOOL output of a method
// is Boolean (Go's bool form) and matches the dtype words BOOL and U8; a rank-0 number of a RESULT is a *Tensor of
// Shape() [] (lane thin8-g1); the `result` call answers the models of Model.Estimators: its field `<name>` holds their
// state handles and "family" their families; a get_param's `handle` reads 0 (the read asks no handle); a ctor make
// ("SCVI.load") is made by NewModel and its state handed to a model of the class the core answers (answeredModel); a
// `framework` make is NewFramework (lane thin9-g1: was SKIPPED). A fit stating a classes COUNT above 0 (class codes,
// the C form) passes it as the reserved INT keyword "__classes__" (lane del2; was SKIPPED).
//
// OWNERSHIP: every model a case makes, loads, clones or takes is closed at the case's end; every input array is kept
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
	"sort"
	"strconv"
	"strings"
	"testing"
	"unsafe"
)

// memberCaseRecords: the M records, in the file's order (loadConformanceCases)
var memberCaseRecords []caseNode

// the C interface's words this runner compares with (capi/mojolearn_core.h MOJOLEARN_DTYPE_*: a test file names no cgo
// constant)
const (
	mcDTypeEstimator DType = 13
	mcDTypeNone      DType = 14
	mcDTypeBool      DType = 16
)

// mcField is one output read as data [mc_field]: its dtype, shape (rank = len), elements as float64 (a complex
// element's (re, im) parts), its stored bytes (`bits`), its text (a TEXT output: the values back to back, each
// NUL-ended) and the Go array it came from (an input of a later call).
type mcField struct {
	dtype    DType
	shape    []int
	values   []float64
	raw      []byte
	text     []byte
	isText   bool
	array    Array
	none     bool
	boolForm bool // Go's bool form (*BoolMatrix): matches the dtype words BOOL and U8
}

// mcSlot is one named result of a case: a state (model), a method's or function's answer (outs, value), or fields by
// name (an attribute, a digest, a save's format and length, with its bytes, get_param's, a `result` call's).
type mcSlot struct {
	model  *Model
	outs   Outputs
	value  float64
	answer bool
	fields map[string]mcField
	first  string
	bytes  []byte
	// taken: version 2 `states`, the models of an output, by name, handed out by index
	taken map[string][]*Model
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
	skip   string // a SKIP reason met while running (the case is skipped by name, never passed)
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
		// (lane w22-tools: the integer widths lane w20-forms added to Number were dropped here: no value)
		case int16:
			out = append(out, float64(v))
		case uint16:
			out = append(out, float64(v))
		case uint64:
			out = append(out, float64(v))
		}
	}
	return out
}

// rawOf is d's elements as stored (the host's byte order), copied once
func rawOf[T Number](d []T) []byte {
	if len(d) == 0 {
		return nil
	}
	n := len(d) * int(unsafe.Sizeof(d[0]))
	return append([]byte(nil), unsafe.Slice((*byte)(unsafe.Pointer(&d[0])), n)...)
}

// decodeAs is raw (the host's byte order) as elements of T, copied once
func decodeAs[T Number](raw []byte) []T {
	var z T
	size := int(unsafe.Sizeof(z))
	out := make([]T, len(raw)/size)
	if len(out) > 0 {
		copy(unsafe.Slice((*byte)(unsafe.Pointer(&out[0])), len(out)*size), raw)
	}
	return out
}

func matrixField[T Number](m *Matrix[T]) mcField {
	f := mcField{dtype: m.DType(), values: elemsOf(m.Data), raw: rawOf(m.Data), array: m}
	if m.vector {
		f.shape = []int{m.Rows}
	} else {
		f.shape = []int{m.Rows, m.Cols}
	}
	return f
}

func tensorField[T Number](t *Tensor[T]) mcField {
	return mcField{dtype: t.DType(), values: elemsOf(t.Data), raw: rawOf(t.Data), shape: append([]int(nil), t.Extents...),
		array: t}
}

// fieldOf is a Go output array as data (nil: None, no element).
func fieldOf(a Array) (mcField, bool) {
	switch v := a.(type) {
	case nil:
		return mcField{none: true, dtype: mcDTypeNone}, true
	case Labels:
		var b bytes.Buffer
		for _, s := range v {
			b.WriteString(s)
			b.WriteByte(0)
		}
		return mcField{dtype: Text, shape: []int{len(v)}, text: b.Bytes(), isText: true, array: v}, true
	case TextValue:
		return mcField{dtype: Text, text: append([]byte(v), 0), isText: true, array: v}, true
	case EstimatorRefs:
		// lane adopt-go-cpp: an ESTIMATOR field (the handles the caller gave), read as the C reads it: int64 words
		h := make([]int64, len(v))
		for i, r := range v {
			h[i] = r.Handle
		}
		f := tensorField(&Tensor[int64]{Extents: []int{len(h)}, Data: h})
		f.dtype = mcDTypeEstimator
		return f, true
	case *BoolMatrix:
		f := mcField{dtype: Boolean, boolForm: true, array: v, values: make([]float64, len(v.Data)),
			raw: make([]byte, len(v.Data))}
		for i, x := range v.Data {
			if x {
				f.values[i], f.raw[i] = 1, 1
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
	// lane w22-tools: the RESULT forms lane w20-forms added (int16 / uint16 / uint64 fields; a Datetime / Timedelta
	// field's Ticks, read as its int64 ticks as the C runner reads them) were "an array this runner cannot read"
	case *Matrix[int16]:
		return matrixField(v), true
	case *Matrix[uint16]:
		return matrixField(v), true
	case *Matrix[uint64]:
		return matrixField(v), true
	case *Tensor[int16]:
		return tensorField(v), true
	case *Tensor[uint16]:
		return tensorField(v), true
	case *Tensor[uint64]:
		return tensorField(v), true
	case Ticks:
		f, ok := fieldOf(v.Values)
		if ok {
			f.dtype = v.Kind
			f.array = v
		}
		return f, ok
	}
	return mcField{}, false
}

func scalarField(v float64) mcField {
	d := []float64{v}
	return mcField{dtype: Float64, values: d, raw: rawOf(d), array: &Tensor[float64]{Extents: []int{}, Data: d}}
}

func textField(s string) mcField {
	return mcField{dtype: Text, text: []byte(s), isText: true, array: TextValue(s)}
}

// handlesField is a list of models as the C reads a state field: their handles (int64) [mc_word]
func handlesField(models []*Model) mcField {
	h := make([]int64, len(models))
	for i, m := range models {
		if m != nil { // (None: handle 0)
			h[i] = m.state.Load()
		}
	}
	f := tensorField(&Tensor[int64]{Extents: []int{len(h)}, Data: h})
	f.dtype = mcDTypeEstimator
	return f
}

// outputField is output `name` of a method's answer: a dotted name walks the nested value (a mapping by key, a list
// by index)
func outputField(outs Outputs, name string) (mcField, bool) {
	parts := strings.Split(name, ".")
	o, ok := outs.Get(parts[0])
	walk := parts[1:]
	if !ok {
		// audit r8-go-py (go-crash-probe: Generator.dropout's `of: "0"`, "call 4: no output 0"): a RESULT whose ROOT is
		// listed (a tuple answer: "0", "1.seed", ...) is one Output named "" holding the items (resultOutputs); the C
		// runner's dotted name walks from that root (spec section 5)
		if root, rok := outs.Get(""); rok && (root.Items != nil || root.Map != nil) {
			o, ok, walk = root, true, parts
		}
	}
	for _, p := range walk { // small-loop(a dotted name's few parts)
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
		return mcField{none: true, dtype: mcDTypeNone}, true
	}
	if o.Array == nil && o.Items == nil && o.Map == nil {
		return scalarField(o.Scalar), true
	}
	if o.Array == nil && o.Items != nil {
		// lane adopt-go-cpp (get_params' tuple of numbers, core-forms B4): a listed rank-1 field the nested reader gave
		// as items of numbers is read as the C reads the field, its elements as float64 of rank 1
		vals := make([]float64, len(o.Items))
		numbers := true
		for i, it := range o.Items {
			if it.Array != nil || it.Items != nil || it.Map != nil || it.Absent {
				numbers = false
				break
			}
			vals[i] = it.Scalar
		}
		if numbers {
			return tensorField(&Tensor[float64]{Extents: []int{len(vals)}, Data: vals}), true
		}
	}
	return fieldOf(o.Array)
}

// [mc_read_quiet]: output `name` of slot s ("" its one output: its one data output, else its one scalar (a
// function's), else the call's number); quiet records nothing (the `absent` check)
func (c *mcCase) readAs(s *mcSlot, sname, name string, quiet bool) (mcField, bool) {
	c.t.Helper()
	if s.answer {
		if name == "" {
			var data, scalars []string
			for _, o := range s.outs {
				switch {
				case o.Warnings != nil:
				case o.Array == nil && o.Items == nil && o.Map == nil && !o.Absent:
					scalars = append(scalars, o.Name)
				default:
					data = append(data, o.Name)
				}
			}
			switch {
			case len(data) == 1:
				name = data[0]
			case len(data) == 0 && len(scalars) == 1:
				name = scalars[0]
			case len(data) == 0 && len(scalars) == 0:
				return scalarField(s.value), true
			default:
				if !quiet {
					c.fail("%s answers %d outputs: the expectation names one (of)", sname, len(data)+len(scalars))
				}
				return mcField{}, false
			}
		}
		if f, ok := outputField(s.outs, name); ok {
			return f, !(quiet && f.none)
		}
		if name == "value" {
			return scalarField(s.value), true
		}
		if !quiet {
			c.fail("no output %s", name)
		}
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
	if !quiet {
		c.fail("%s holds no output %s", sname, name)
	}
	return mcField{}, false
}

func (c *mcCase) read(s *mcSlot, sname, name string) (mcField, bool) {
	c.t.Helper()
	return c.readAs(s, sname, name, false)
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

// mcWord is element i of a field as an exact int64 (a handle, a family, a tensor id: never through a double when
// stored as int64) [mc_word]
func mcWord(f mcField, i int) int64 {
	if (f.dtype == Int64 || f.dtype == mcDTypeEstimator) && (i+1)*8 <= len(f.raw) {
		return decodeAs[int64](f.raw[8*i : 8*i+8])[0]
	}
	if i < len(f.values) {
		return int64(f.values[i])
	}
	return 0
}

// ---- inputs [mc_values_h, mc_construct, mc_arrays] -------------------------------------------------------------

// refs is version 2's estimator list [mc_ref_handles, mc_joined]: "drop" / "passthrough", named by `names` ([]: a
// plain list)
func (c *mcCase) refs(v caseNode) (Value, bool) {
	names := v.field("names").items
	items := make([]ListItem, 0, len(v.field("refs").items))
	for k, r := range v.field("refs").items {
		ref, name, named := r.text(), "", len(names) > 0
		if k < len(names) {
			name = names[k].text()
		}
		switch {
		case ref == "drop" && named:
			items = append(items, NamedDrop(name))
		case ref == "drop":
			items = append(items, Drop())
		case ref == "passthrough" && named:
			items = append(items, NamedPassthrough(name))
		case ref == "passthrough":
			items = append(items, Passthrough())
		default:
			s := c.slots[ref]
			if s == nil || s.model == nil {
				c.fail("refs: %s is no state of this case", ref)
				return Value{}, false
			}
			if named {
				items = append(items, NamedItem(name, s.model))
			} else {
				items = append(items, Item(s.model))
			}
		}
	}
	return NestedList(items...), true
}

// dict is version 2's dict value [mc_value_dict]: text keys joined by "\x1f" (then "\x1e" and the value texts joined
// by "\x1f" when any value is a text, as capi/mojolearn_core.h lays MOJOLEARN_VALUE_DICT out), the values; numeric
// keys: the keys, then the values
func (c *mcCase) dict(v caseNode) Value {
	keys := v.field("dict_keys").items
	nums := make([]float64, len(v.field("dict_numbers").items))
	for k, x := range v.field("dict_numbers").items {
		nums[k] = mcNumber(x)
	}
	if v.field("numeric_keys").kind == 't' {
		ks := make([]float64, len(keys))
		for k, x := range keys {
			ks[k], _ = strconv.ParseFloat(strings.TrimSpace(x.text()), 64)
		}
		return NumberDict(ks, nums)
	}
	ks := make([]string, len(keys))
	for k, x := range keys {
		ks[k] = x.text()
	}
	texts, anyText := make([]string, len(v.field("dict_texts").items)), false
	for k, x := range v.field("dict_texts").items {
		texts[k] = x.text()
		anyText = anyText || x.text() != ""
	}
	if anyText {
		return MixedDict(ks, nums, texts) // lane thin9-g1: the package's own form (was this runner's text edit)
	}
	return Dict(ks, nums)
}

// value is a call value {key, kind, number, integer, text, tuple, texts, integers, ref; version 2: refs, dict, array,
// from} as the Value Go passes [mc_values_h].
func (c *mcCase) value(v caseNode) (Value, bool) {
	kind := v.field("kind").text()
	if from := v.field("from").text(); from != "" {
		// version 2 `from`: the value read from an earlier output (int / float: its first element; integers: its
		// elements as int64; tensors: the ids)
		f, ok := c.readRef(from)
		if !ok {
			return Value{}, false
		}
		if (kind == "int" || kind == "float") && len(f.values) == 0 {
			c.fail("value %s: %s holds no element", v.field("key").text(), from)
			return Value{}, false
		}
		ids := make([]int64, len(f.values))
		for i := range ids {
			ids[i] = mcWord(f, i)
		}
		switch kind {
		case "int":
			return Int(ids[0]), true
		case "float":
			return Float(f.values[0]), true
		case "integers":
			return Integers(ids...), true
		case "tensors":
			return TensorIDs(ids...), true
		}
		c.fail("a from value of kind %s this runner does not know", kind)
		return Value{}, false
	}
	switch kind {
	case "int":
		return Int(intOf(v.field("integer"))), true // (an int beyond int64: refused, never 0)
	case "float":
		return Float(mcNumber(v.field("number"))), true
	case "bool":
		return Bool(v.field("integer").truthy()), true // (an int beyond int64 is true, as in Python)
	case "str":
		return Str(mcText(v.field("text").text())), true
	case "None":
		return None(), true
	case "numbers":
		return Numbers(recordElems(v.field("tuple"), mcNumber)...), true
	case "integers":
		return Integers(recordElems(v.field("integers"), intOf)...), true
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
	case "estimators":
		return c.refs(v) // version 2 `refs`
	case "dict":
		return c.dict(v), true // version 2 `dict`
	case "array":
		// version 2 `array_value`: MOJOLEARN_VALUE_ARRAY, the elements and their cols (0 a vector)
		d := recordElems(v.field("tuple"), mcNumber)
		if cols := int(v.field("cols").number()); cols > 0 {
			return MatrixValue(&Matrix[float64]{Rows: len(d) / cols, Cols: cols, Data: d}), true
		}
		return VectorValue(d), true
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

// intOf is a node's int64; an int beyond int64 (a count, index, seed or integer element) has no exact int64 form and is
// refused (wideIntRefusal, the case's failure in words), never the int64 of its rounded float
func intOf(x caseNode) int64 {
	if x.kind == 'i' {
		return x.exactInt()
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

// typedOf is raw (the stored bytes of `dtype`) as the Go array of its destination
func typedOf(dtype DType, raw []byte, shape []int, to string) (Array, bool) {
	switch dtype {
	case Float32:
		return shaped(decodeAs[float32](raw), shape, to), true
	case Float64:
		return shaped(decodeAs[float64](raw), shape, to), true
	case Int32:
		return shaped(decodeAs[int32](raw), shape, to), true
	case Int64:
		return shaped(decodeAs[int64](raw), shape, to), true
	case Uint8:
		return shaped(decodeAs[uint8](raw), shape, to), true
	case Uint32:
		return shaped(decodeAs[uint32](raw), shape, to), true
	case Int8:
		return shaped(decodeAs[int8](raw), shape, to), true
	case BF16:
		return shaped(decodeAs[BFloat16](raw), shape, to), true
	case Complex64:
		return shaped(decodeAs[complex64](raw), shape, to), true
	case Complex128:
		return shaped(decodeAs[complex128](raw), shape, to), true
	case mcDTypeBool:
		b := make([]bool, len(raw))
		for i, x := range raw {
			b[i] = x != 0
		}
		if len(shape) == 2 {
			return &BoolMatrix{Rows: shape[0], Cols: shape[1], Data: b}, true
		}
		return BoolVector(b), true
	}
	return nil, false
}

// mcPartBytes is the bytes of one element as stored (a complex dtype: one PART) [mc_element_bytes]
func mcPartBytes(dtype DType) int {
	switch dtype {
	case Uint8, Int8, Text, mcDTypeBool:
		return 1
	case BF16, F16:
		return 2
	case Float32, Int32, Uint32, Complex64:
		return 4
	case Float64, Int64, Complex128, mcDTypeEstimator, DatetimeNS:
		return 8
	}
	return 0
}

func mcHexDigit(ch byte) int {
	switch {
	case ch >= '0' && ch <= '9':
		return int(ch - '0')
	case ch >= 'a' && ch <= 'f':
		return int(ch-'a') + 10
	case ch >= 'A' && ch <= 'F':
		return int(ch-'A') + 10
	}
	return -1
}

// mcHexWord is one hexadecimal word of 2 x size digits (most significant first) as its `size` bytes in the host's
// order [mc_bits_bytes]
func mcHexWord(w string, size int) ([]byte, bool) {
	if size < 1 || size > 8 || len(w) != 2*size {
		return nil, false
	}
	var u uint64
	for i := 0; i < len(w); i++ {
		d := mcHexDigit(w[i])
		if d < 0 {
			return nil, false
		}
		u = u<<4 | uint64(d)
	}
	switch size {
	case 8:
		return rawOf([]int64{int64(u)}), true // (the same 64 bits)
	case 4:
		return rawOf([]uint32{uint32(u)}), true
	case 2:
		return rawOf([]BFloat16{BFloat16(u)}), true // (any 16-bit word: its bits)
	}
	return []byte{byte(u)}, true
}

// mcStore writes element (or complex part) i of a buffer of `dtype` from d (a float dtype) or w (an integer dtype;
// BF16 its bits) [mc_store]
func mcStore(b []byte, dtype DType, i int, d float64, w int64) {
	switch dtype {
	case Float32, Complex64:
		copy(b[4*i:], rawOf([]float32{float32(d)}))
	case Float64, Complex128:
		copy(b[8*i:], rawOf([]float64{d}))
	case Int32:
		copy(b[4*i:], rawOf([]int32{int32(w)}))
	case Uint32:
		copy(b[4*i:], rawOf([]uint32{uint32(w)}))
	case Int64:
		copy(b[8*i:], rawOf([]int64{w}))
	case BF16:
		copy(b[2*i:], rawOf([]BFloat16{BFloat16(w)}))
	case Int8:
		b[i] = byte(int8(w))
	default: // U8, BOOL
		b[i] = byte(w)
	}
}

// mcFill is version 2's `fill` [mc_fill_bytes]: n elements (parts) of `dtype` generated; each operation its own
// statement, rounded on its own (an explicit float64 conversion forbids Go's fused multiply-add), so every language
// makes the same words. false: an unknown rule.
func mcFill(fill caseNode, dtype DType, n int) ([]byte, bool) {
	rule := fill.field("rule").text()
	isReal := dtype == Float32 || dtype == Float64 || dtype == Complex64 || dtype == Complex128
	start, step, stop := mcNumber(fill.field("start")), mcNumber(fill.field("step")), mcNumber(fill.field("stop"))
	lo, hi := mcNumber(fill.field("lo")), mcNumber(fill.field("hi"))
	values := recordElems(fill.field("values"), mcNumber)
	times := int(intOf(fill.field("times")))
	x := intOf(fill.field("seed"))
	size := mcPartBytes(dtype)
	if size < 1 {
		size = 1
	}
	b := make([]byte, n*size)
	d := 0.0
	if rule == "linspace" && n > 1 {
		d = float64((stop - start) / float64(n-1))
	}
	for i := 0; i < n; i++ {
		var v float64
		var w int64
		switch {
		case rule == "arange":
			v = start + float64(float64(i)*step)
		case rule == "linspace" && i == n-1 && n > 1:
			v = stop
		case rule == "linspace":
			v = start + float64(float64(i)*d)
		case rule == "lcg":
			x = (48271 * x) % 2147483647 // exact in int64
			if isReal {
				u := float64(float64(x) / 2147483647.0)
				span := float64(hi - lo)
				v = lo + float64(span*u)
			} else {
				ilo, ihi := int64(lo), int64(hi)
				w = ilo + x%(ihi-ilo+1)
				v = float64(w)
			}
		case rule == "tile" && len(values) > 0:
			v = values[i%len(values)]
		case rule == "repeat" && len(values) > 0 && times > 0:
			v = values[(i/times)%len(values)]
		default:
			return nil, false
		}
		if rule != "lcg" || isReal {
			w = int64(v)
		}
		mcStore(b, dtype, i, v, w)
	}
	return b, true
}

// array is one record array {key, to, dtype, shape, data, ref; version 2: bits, fill, ref with shape (reshape)} as the
// Go array passed [mc_arrays]
func (c *mcCase) array(a caseNode, to string) (Array, bool) {
	shape := intsOfNode(a.field("shape"))
	if ref := a.field("ref").text(); ref != "" {
		f, ok := c.readRef(ref)
		if !ok {
			return nil, false
		}
		if len(shape) > 0 && !f.isText {
			// version 2 `reshape`: the same elements under another shape
			count, have := 1, 1
			for _, e := range shape {
				count *= e
			}
			for _, e := range f.shape {
				have *= e
			}
			if count != have {
				c.fail("array %s: %s holds %d elements, the reshape asks %d", a.field("key").text(), ref, have, count)
				return nil, false
			}
			arr, ok := typedOf(f.dtype, f.raw, shape, to)
			if !ok && f.boolForm {
				arr, ok = typedOf(mcDTypeBool, f.raw, shape, to)
			}
			if !ok {
				c.fail("array %s: %s is of a dtype this runner cannot pass reshaped", a.field("key").text(), ref)
			}
			return arr, ok
		}
		return f.array, true
	}
	data := a.field("data")
	dt := a.field("dtype").text()
	if a.has("bits") || a.has("fill") {
		// version 2: the elements as IEEE / integer words, or generated by a fill rule
		dtype := mcDType(dt)
		parts := 1
		if dtype == Complex64 || dtype == Complex128 {
			parts = 2
		}
		n := parts
		for _, e := range shape {
			n *= e
		}
		size := mcPartBytes(dtype)
		var raw []byte
		good := size > 0
		if a.has("bits") {
			words := a.field("bits").items
			good = good && len(words) == n
			for i := 0; good && i < len(words); i++ {
				var w []byte
				w, good = mcHexWord(words[i].text(), size)
				raw = append(raw, w...)
			}
		} else if good {
			raw, good = mcFill(a.field("fill"), dtype, n)
		}
		var arr Array
		if good {
			arr, good = typedOf(dtype, raw, shape, to)
		}
		if !good {
			c.fail("array %s: its bits or fill could not be read", a.field("key").text())
			return nil, false
		}
		return arr, true
	}
	switch dt {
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
			b[k] = (x.kind == 'i' && x.truthy()) || (x.kind != 'i' && intOf(x) != 0) // (an int beyond int64 is true)
		}
		if len(shape) == 2 {
			return &BoolMatrix{Rows: shape[0], Cols: shape[1], Data: b}, true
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

// ---- refusals and expectations [mc_refusal_here, mc_check_refusal, mc_close, mc_view_of, mc_other_side,
// mc_expect] ----------------------------------------------------------------------------------------------------------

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
	// version 2 `contains_all`: the list's other phrases ("also") are in the words too
	for _, p := range r.field("also").items {
		good = good && strings.Contains(got, p.text())
	}
	if !good {
		c.fail("refused with\n  got:  %s\n  want (%s): %s", got, match, want)
	}
}

// mcOrServed is version 2's `or_served` [mc_or_served]
func mcOrServed(r caseNode) bool { return r.field("or_served").kind == 't' }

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

// the dtype word's DType (goCaseDTypes; TEXT; BOOL the C interface's word)
func mcDType(word string) DType {
	switch word {
	case "TEXT":
		return Text
	case "BOOL":
		return mcDTypeBool
	}
	if d, ok := goCaseDTypes[word]; ok {
		return d
	}
	return -2
}

// textValues is a TEXT output's values, each NUL-ended (a tail without its NUL is one more value) (lane fix-convc-audit)
func textValues(t []byte) []string {
	var out []string
	start := 0
	for i, b := range t { // small-loop(one TEXT output's bytes, in a test)
		if b == 0 {
			out = append(out, string(t[start:i]))
			start = i + 1
		}
	}
	if start < len(t) {
		out = append(out, string(t[start:]))
	}
	return out
}

func firstText(t []byte) string {
	if i := bytes.IndexByte(t, 0); i >= 0 {
		return string(t[:i])
	}
	return string(t)
}

// mcView is version 2's side of an expectation (its selection, then its apply); rows x cols: the first axis and the
// rest (rank 0 / 1: cols 1); idx: each selected element's flat index in the stored output (bits read its bytes)
type mcView struct {
	v          []float64
	idx        []int
	rows, cols int
}

// [mc_view_of]: the view of f under the expectation's `<prefix>at / row / col / apply` (prefix "" or "ref_"); false
// (recorded) when an index is outside the output
func (c *mcCase) viewOf(f mcField, x caseNode, prefix, what string) (mcView, bool) {
	c.t.Helper()
	n := len(f.values)
	w := mcView{v: append([]float64(nil), f.values...), idx: make([]int, n), rows: n, cols: 1}
	for i := range w.idx {
		w.idx[i] = i
	}
	if len(f.shape) >= 1 && f.shape[0] > 0 {
		w.rows = f.shape[0]
	}
	if w.rows > 0 {
		w.cols = n / w.rows
	}
	if w.cols < 1 {
		w.cols = 1
	}
	hasAt, hasRow, hasCol := x.has(prefix+"at"), x.has(prefix+"row"), x.has(prefix+"col")
	if hasAt || hasRow || hasCol {
		ats := x.field(prefix + "at").items
		m := w.rows
		switch {
		case hasAt:
			m = len(ats)
		case hasRow && hasCol:
			m = 1
		case hasRow:
			m = w.cols
		}
		rr, cc := int(intOf(x.field(prefix+"row"))), int(intOf(x.field(prefix+"col")))
		if rr < 0 {
			rr += w.rows
		}
		if cc < 0 {
			cc += w.cols
		}
		if (hasRow && (rr < 0 || rr >= w.rows)) || (hasCol && (cc < 0 || cc >= w.cols)) {
			c.fail("%s: %srow / %scol outside its %d x %d", what, prefix, prefix, w.rows, w.cols)
			return w, false
		}
		v, idx := make([]float64, 0, m), make([]int, 0, m)
		for i := 0; i < m; i++ {
			var flat int
			switch {
			case hasAt:
				flat = int(intOf(ats[i]))
				if flat < 0 {
					flat += n
				}
			case hasRow && hasCol:
				flat = rr*w.cols + cc
			case hasRow:
				flat = rr*w.cols + i
			default:
				flat = i*w.cols + cc
			}
			if flat < 0 || flat >= n {
				c.fail("%s: element %d is outside its %d", what, flat, n)
				return w, false
			}
			v = append(v, w.v[flat])
			idx = append(idx, flat)
		}
		w = mcView{v: v, idx: idx, rows: m, cols: 1}
	}
	switch apply := x.field(prefix + "apply").text(); apply {
	case "":
	case "exp", "log", "sqrt", "neg", "abs":
		for i, e := range w.v {
			switch apply {
			case "exp":
				w.v[i] = math.Exp(e)
			case "log":
				w.v[i] = math.Log(e)
			case "sqrt":
				w.v[i] = math.Sqrt(e)
			case "neg":
				w.v[i] = -e
			default:
				w.v[i] = math.Abs(e)
			}
		}
	case "sort_rows":
		for i := 0; i < w.rows && (i+1)*w.cols <= len(w.v); i++ {
			sort.Float64s(w.v[i*w.cols : (i+1)*w.cols])
		}
	case "transpose":
		t := make([]float64, len(w.v))
		for i := 0; i < w.rows; i++ {
			for j := 0; j < w.cols && i*w.cols+j < len(w.v); j++ {
				t[j*w.rows+i] = w.v[i*w.cols+j]
			}
		}
		w = mcView{v: t, rows: w.cols, cols: w.rows}
	default:
		// the reductions: one element (sum, mean, count, count_nonzero) or one a row (sum_rows, argmax_rows)
		perRow := apply == "sum_rows" || apply == "argmax_rows"
		m, span := 1, len(w.v)
		if perRow {
			m, span = w.rows, w.cols
		}
		v := make([]float64, m)
		for i := 0; i < m; i++ {
			p := w.v[min(i*span, len(w.v)):min((i+1)*span, len(w.v))]
			acc, best := 0.0, 0
			for j, e := range p {
				switch apply {
				case "argmax_rows":
					if e > p[best] {
						best = j
					}
				case "count_nonzero":
					if e != 0 {
						acc++
					}
				default:
					acc += e
				}
			}
			switch apply {
			case "argmax_rows":
				v[i] = float64(best)
			case "count":
				v[i] = float64(span)
			case "mean":
				v[i] = math.NaN()
				if span > 0 {
					v[i] = acc / float64(span)
				}
			default:
				v[i] = acc
			}
		}
		w = mcView{v: v, rows: m, cols: 1}
	}
	return w, true
}

// [mc_other_side]: the reference read, its ref_* view, then ref_scale / ref_shift and ref_plus / ref_minus element by
// element (a one-element side broadcast)
func (c *mcCase) otherSide(x caseNode, ref, what string) (mcView, bool) {
	c.t.Helper()
	g, ok := c.readRef(ref)
	if !ok {
		return mcView{}, false
	}
	w, ok := c.viewOf(g, x, "ref_", what)
	if !ok {
		return w, false
	}
	if x.has("ref_scale") {
		a := mcNumber(x.field("ref_scale"))
		for i := range w.v {
			w.v[i] = a * w.v[i]
		}
	}
	if x.has("ref_shift") {
		b := mcNumber(x.field("ref_shift"))
		for i := range w.v {
			w.v[i] = w.v[i] + b
		}
	}
	for _, key := range []string{"ref_plus", "ref_minus"} {
		if !x.has(key) {
			continue
		}
		h, ok := c.readRef(x.field(key).text())
		if !ok {
			return w, false
		}
		if len(h.values) != len(w.v) && len(h.values) != 1 {
			c.fail("%s: %s holds %d elements, the other side %d", what, x.field(key).text(), len(h.values), len(w.v))
			return w, false
		}
		for i := range w.v {
			d := h.values[0]
			if len(h.values) != 1 {
				d = h.values[i]
			}
			if key == "ref_minus" {
				w.v[i] -= d
			} else {
				w.v[i] += d
			}
		}
	}
	return w, true
}

// at is element i of a view, a one-element view broadcast
func (w mcView) at(i int) float64 {
	if len(w.v) == 1 {
		return w.v[0]
	}
	return w.v[i]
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
	if x.has("absent") {
		// version 2 `absent`: the call answers no output of that name
		if _, answered := c.readAs(s, sname, of, true); answered {
			c.fail("%s: answered, expected absent", what)
		}
		return
	}
	f, ok := c.read(s, sname, of)
	if !ok {
		return
	}
	if e := x.field("dtype"); !e.null() {
		want := mcDType(e.text())
		if f.dtype != want && !(f.boolForm && (want == mcDTypeBool || want == Boolean)) {
			c.fail("%s: dtype %d, expected %s", what, f.dtype, e.text())
		}
	}
	if e := x.field("shape"); e.kind == 'a' {
		want := intsOfNode(e)
		same := len(f.shape) == len(want)
		for k := 0; same && k < len(want); k++ {
			same = want[k] < 0 || f.shape[k] == want[k] // (version 2 `shape_any`: -1 any extent)
		}
		if !same {
			c.fail("%s: shape %v differs from the expected shape %v", what, f.shape, want)
		}
	}
	if f.isText && (x.has("at") || x.has("count")) {
		// lane fix-convc-audit (the C runner's TEXT rules, src/capi/tests/member_cases_run.h): a TEXT output's values
		// are its NUL-ended strings (a tail without its NUL one more), never a numeric view, which a TEXT field does not
		// have: `count` counts them, `at` selects them for `text` (WaveletPacket.get_level's paths, woe_binning's dtype)
		values := textValues(f.text)
		if x.has("count") && int64(len(values)) != intOf(x.field("count")) {
			c.fail("%s: %d elements, expected %d", what, len(values), intOf(x.field("count")))
		}
		if x.has("at") {
			want := x.field("text")
			for _, p := range x.field("at").items {
				k := intOf(p)
				if k < 0 || k >= int64(len(values)) {
					c.fail("%s: value %d is outside its text", what, k)
				} else if !want.null() && values[k] != mcText(want.text()) {
					c.fail("%s[%d]: text\n  got:  %s\n  want: %s", what, k, values[k], mcText(want.text()))
				}
			}
			return
		}
	}
	if e := x.field("text"); !e.null() && (!f.isText || firstText(f.text) != mcText(e.text())) {
		got := "(no text)"
		if f.isText {
			got = firstText(f.text)
		}
		c.fail("%s: text\n  got:  %s\n  want: %s", what, got, mcText(e.text()))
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
			phrase := mcText(p.text()) // (version 2: {case_dir} replaced)
			has := f.isText && strings.Contains(joined, phrase)
			if has == neg {
				verb := "lacks"
				if neg {
					verb = "holds"
				}
				shown := joined
				if len(shown) > 600 {
					shown = shown[:600]
				}
				c.fail("%s: the text %s %q: %s", what, verb, phrase, shown)
			}
		}
	}
	w, ok := c.viewOf(f, x, "", what)
	if !ok {
		return
	}
	v, n := w.v, len(w.v)
	if e := x.field("values"); e.kind == 'a' {
		if n != len(e.items) {
			c.fail("%s: %d elements, expected %d", what, n, len(e.items))
		}
		for i := 0; i < len(e.items) && i < n; i++ {
			if want := mcNumber(e.items[i]); !mcClose(v[i], want, tol, rtol, absolute) {
				c.fail("%s[%d] = %.17g, expected %.17g (tolerance %g, rtol %g, sign-free %v)", what, i, v[i], want, tol,
					rtol, absolute)
			}
		}
	}
	if e := x.field("bits"); e.kind == 'a' {
		// version 2 `bits`: the selected elements' stored bytes (a complex output: its parts)
		size := mcPartBytes(f.dtype)
		if f.boolForm {
			size = 1
		}
		if n != len(e.items) {
			c.fail("%s: %d elements, expected %d words", what, n, len(e.items))
		}
		for i := 0; i < len(e.items) && i < n && i < len(w.idx); i++ {
			at := w.idx[i]
			want, good := mcHexWord(e.items[i].text(), size)
			good = good && (at+1)*size <= len(f.raw) && bytes.Equal(f.raw[at*size:(at+1)*size], want)
			if !good {
				c.fail("%s[%d]: stored word differs from %s", what, i, e.items[i].text())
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
		verb := "differs from"
		if differ {
			verb = "is the same as"
		}
		if f.isText && !x.has("ref_apply") && !x.has("at") {
			// a TEXT output against another: byte for byte
			g, ok := c.readRef(e.text())
			if !ok {
				continue
			}
			if same := g.isText && bytes.Equal(f.text, g.text); same == differ {
				c.fail("%s %s %s", what, verb, e.text())
			}
			continue
		}
		o, ok := c.otherSide(x, e.text(), what)
		if !ok {
			continue
		}
		same := len(o.v) == n || len(o.v) == 1 || n == 1
		t, r := tol, rtol
		if differ {
			t, r = 0, 0
		}
		for i := 0; same && i < max(n, len(o.v)); i++ {
			same = mcClose(w.at(i), o.at(i), t, r, absolute)
		}
		if same == differ {
			c.fail("%s %s %s", what, verb, e.text())
		}
	}
	for which, name := range []string{"less_than", "at_most", "ratio_to"} {
		// version 2 relations: less_than (<), at_most (<= + tolerance), ratio_to (got / other = ratio)
		e := x.field(name)
		if e.null() {
			continue
		}
		o, ok := c.otherSide(x, e.text(), what)
		if !ok {
			continue
		}
		if len(o.v) != n && len(o.v) != 1 && n != 1 {
			c.fail("%s: %d elements against %s's %d", what, n, e.text(), len(o.v))
			continue
		}
		ratio := mcNumber(x.field("ratio"))
		for i := 0; i < max(n, len(o.v)); i++ {
			a, b := w.at(i), o.at(i)
			good := false
			switch which {
			case 0:
				good = a < b
			case 1:
				good = a <= b+tol
			default:
				good = math.Abs(a/b-ratio) <= tol+rtol*math.Abs(ratio)
			}
			if !good {
				c.fail("%s[%d] = %.17g is not %s %s (%.17g)", what, i, a, name, e.text(), b)
				break
			}
		}
	}
	if x.has("finite") {
		for i, e := range v {
			if math.IsNaN(e) || math.IsInf(e, 0) {
				c.fail("%s[%d] = %g is not finite", what, i, e)
				break
			}
		}
	}
	if x.has("nan") {
		for i, e := range v {
			if !math.IsNaN(e) {
				c.fail("%s[%d] = %.17g is not NaN", what, i, e)
				break
			}
		}
	}
	if !f.isText && x.has("count") && int64(n) != intOf(x.field("count")) {
		c.fail("%s: %d elements, expected %d", what, n, intOf(x.field("count")))
	}
	if x.has("distinct") {
	distinct:
		for i := 0; i < n; i++ {
			for j := i + 1; j < n; j++ {
				if v[i] == v[j] {
					c.fail("%s[%d] = %s[%d] = %.17g: not distinct", what, i, what, j, v[i])
					break distinct
				}
			}
		}
	}
	if e := x.field("partition"); e.kind == 'a' {
		// the same grouping as the labels: equal here iff equal there (labels up to renaming)
		labels := recordElems(e, mcNumber)
		if len(labels) != n {
			c.fail("%s: %d elements, the partition %d", what, n, len(labels))
		} else {
			word := map[bool]string{true: "together", false: "apart"}
		partition:
			for a := 0; a < n; a++ {
				for b := a + 1; b < n; b++ {
					if (v[a] == v[b]) != (labels[a] == labels[b]) {
						c.fail("%s: elements %d and %d are %s, the partition has them %s", what, a, b, word[v[a] == v[b]],
							word[labels[a] == labels[b]])
						break partition
					}
				}
			}
		}
	}
	if e := x.field("range"); e.kind == 'a' && len(e.items) == 2 {
		lo, hi := mcNumber(e.items[0]), mcNumber(e.items[1])
		for i, e := range v {
			if !(e >= lo && e <= hi) {
				c.fail("%s[%d] = %.17g is outside [%g, %g]", what, i, e, lo, hi)
				break
			}
		}
	}
	if e := x.field("rows_sum"); !e.null() {
		want := mcNumber(e)
		rows := 1
		if len(f.shape) == 2 && n == len(f.values) {
			rows = f.shape[0]
		}
		cols := 0
		if rows > 0 && n > 0 {
			cols = n / rows
		}
		for i := 0; i < rows; i++ {
			sum := 0.0
			for j := 0; j < cols; j++ {
				sum += v[i*cols+j]
			}
			if !(math.Abs(sum-want) <= tol+rtol*math.Abs(want)) {
				c.fail("%s row %d sums to %.17g, expected %g (tolerance %g, rtol %g)", what, i, sum, want, tol, rtol)
			}
		}
	}
	if e := x.field("monotone"); !e.null() {
		up := e.text() == "up"
		for i := 1; i < n; i++ {
			if (up && v[i] < v[i-1]) || (!up && v[i] > v[i-1]) {
				c.fail("%s is not monotone %s at %d", what, e.text(), i)
				break
			}
		}
	}
	for _, negate := range []bool{false, true} {
		// in_set: every element is one of these; not_in (version 2): none is
		key := "in_set"
		if negate {
			key = "not_in"
		}
		e := x.field(key)
		if e.kind != 'a' {
			continue
		}
		for i, val := range v {
			found := false
			for _, p := range e.items {
				if found = mcClose(val, mcNumber(p), tol, rtol, absolute); found {
					break
				}
			}
			if found == negate {
				verb := "in none of"
				if negate {
					verb = "one of"
				}
				c.fail("%s[%d] = %.17g is %s the expected values", what, i, val, verb)
				break
			}
		}
	}
}

// ---- the calls [mc_make, mc_method, mc_function, mc_take_states, mc_call] ----------------------------------------

// construct is the construct values (the E records' form: caseValue; version 2: estimator / estimators, dict,
// integers, texts lists) as Options [mc_construct]; false: one this runner cannot pass (recorded)
func (c *mcCase) construct(list caseNode) ([]Option, bool) {
	opts := make([]Option, 0, len(list.items))
	for _, k := range list.items {
		kind, param := k.field("kind").text(), k.field("param").text()
		var v Value
		switch kind {
		case "estimator":
			s := c.slots[k.field("ref").text()]
			if s == nil || s.model == nil {
				c.fail("construct %s: %s is no state of this case", param, k.field("ref").text())
				return nil, false
			}
			v = Nested(s.model) // version 2 `ref`
		case "estimators":
			var ok bool
			if v, ok = c.refs(k); !ok {
				return nil, false
			}
		case "dict":
			v = c.dict(k)
		case "integers":
			v = Integers(recordElems(k.field("value"), intOf)...) // version 2 `construct_lists`
		case "texts":
			t := k.field("value")
			out := make([]string, len(t.items))
			for i, x := range t.items {
				out[i] = mcText(x.text())
			}
			v = Texts(out...)
		default:
			var err error
			if v, err = caseValue(kind, k.field("value"), int(k.field("cols").number())); err != nil {
				c.fail("a construct value this runner cannot pass: %v", err)
				return nil, false
			}
			if kind == "str" {
				v = Str(mcText(k.field("value").text()))
			}
		}
		opts = append(opts, With(param, v))
	}
	return opts, true
}

// make is the estimator `cls` made from its construct values, kept by the case [mc_make]; a named constructor
// ("SCVI.load": a name with a dot, version 2 `ctor`) is made by name and its state handed to a model of the class the
// core answers
func (c *mcCase) make(cls string, construct caseNode) (*Model, error, bool) {
	opts, ok := c.construct(construct)
	if !ok {
		return nil, nil, false
	}
	m, err := NewModel(cls, opts...)
	if err != nil {
		return nil, err, true
	}
	c.models = append(c.models, m)
	if !strings.Contains(cls, ".") {
		return m, nil, true
	}
	// (the constructor's model keeps its values referenced to the case's end; its state moves to the class's model)
	h, family := m.state.Load(), m.family
	m.state.Store(0)
	e, err := answeredModel(h, family, "", nil, nil)
	if err != nil {
		return nil, err, true
	}
	c.models = append(c.models, e.base())
	return e.base(), nil, true
}

// values is the call's values as call options; false: one this runner cannot pass (recorded)
func (c *mcCase) values(call caseNode) ([]CallOption, []Option, bool) {
	var opts []CallOption
	var named []Option
	for _, v := range call.field("values").items {
		val, ok := c.value(v)
		if !ok {
			return nil, nil, false
		}
		opts = append(opts, Keyword(v.field("key").text(), val))
		named = append(named, With(v.field("key").text(), val))
	}
	return opts, named, true
}

func (c *mcCase) method(on *Model, name string, call caseNode) (*mcSlot, error, bool) {
	var x, y Array
	opts, _, ok := c.values(call)
	if !ok {
		return nil, nil, false
	}
	// a fit stating its classes COUNT (class codes 0 .. count-1, the C form): the reserved INT keyword "__classes__",
	// which mojolearn_member_fit and _call_named both take (lane core-audit3 C1); 0 / -1 / -2: the fit's own
	// MOJOLEARN_CLASSES_GIVEN
	if cl := call.field("classes"); cl.kind == 'i' && intOf(cl) > 0 { // (beyond int64: refused, never skipped)
		opts = append(opts, Keyword("__classes__", Int(cl.i)))
	}
	for _, a := range call.field("arrays").items {
		to := a.field("to").text()
		arr, ok := c.array(a, to)
		if !ok {
			return nil, nil, false
		}
		c.keep = append(c.keep, arr)
		switch to {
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

// function is version 2's public function call [mc_function]: the generated function of the path (else one found by
// its path), every array in the block of its own rank and extents; its scalar outputs are outputs of their names
func (c *mcCase) function(path string, call caseNode) (*mcSlot, error, bool) {
	_, named, ok := c.values(call)
	if !ok {
		return nil, nil, false
	}
	var arrays []fnArray
	for _, a := range call.field("arrays").items {
		arr, ok := c.array(a, "block")
		if !ok {
			return nil, nil, false
		}
		c.keep = append(c.keep, arr)
		rank := len(intsOfNode(a.field("shape")))
		if rank == 0 && a.field("ref").text() != "" {
			// an earlier output passed as it came (no reshape): the rank it was answered at, as the C runner's
			// mc_arrays takes the field's own rank (was: rank 0 from the absent shape, every 2-D or 1-D reference
			// refused 'got 0-D' / 'got ()')
			if f, ok := fieldOf(arr); ok {
				rank = len(f.shape)
			}
		}
		if _, text := arr.(Labels); text {
			rank = 1
		}
		arrays = append(arrays, fnArray{name: a.field("key").text(), array: arr, rank: rank})
	}
	fn := functionsByPath[path]
	if fn == nil {
		fn = &function{path: path}
	}
	outs, err := fn.call(arrays, named)
	return &mcSlot{outs: outs, value: math.NaN(), answer: true}, err, true
}

// getParam is version 2's get_params()[key] as the C's five fields (Model.Param's one read, paramOnce; the read asks
// no handle: 0)
func (c *mcCase) getParam(model *Model, key string) (*mcSlot, error) {
	model.mu.Lock()
	err := model.live()
	var kind, integer, length int64
	var number float64
	var text string
	if err == nil {
		kind, number, integer, text, length, err = model.paramOnce(key, 64)
		if err != nil && length >= 64 {
			kind, number, integer, text, _, err = model.paramOnce(key, int(length)+1)
		}
	}
	model.mu.Unlock()
	if err != nil {
		return nil, err
	}
	return &mcSlot{first: "kind", fields: map[string]mcField{"kind": scalarField(float64(kind)),
		"number": scalarField(number), "integer": scalarField(float64(integer)), "handle": scalarField(0),
		"text": textField(text)}}, nil
}

// result is version 2's RESULT attribute read (Model.AttributeResult; lane go-api, fix-round2's owed read: was only an
// estimator-valued one, so p3vote's {"result": "classes_"} could not pass): an estimator-valued attribute gives its
// models, owned by the case (field `name` their state handles, "family" their families); any other its fields by
// name, read as a method's answer is (the dotted "<output>.<j>" walk included)
func (c *mcCase) result(model *Model, name string) (*mcSlot, error) {
	out, err := model.AttributeResult(name)
	if err != nil {
		return nil, err
	}
	o, _ := out.Get(name)
	states, isStates := o.Container.([]Estimator)
	if !isStates {
		return &mcSlot{outs: out, value: math.NaN(), answer: true}, nil
	}
	models := make([]*Model, len(states))
	for i, s := range states {
		if s != nil { // (a state Python holds as None stays nil: handle 0, family -1, the core's absent handle)
			models[i] = s.base()
		}
	}
	c.models = append(c.models, models...)
	fam := make([]int64, len(models))
	for i, m := range models {
		fam[i] = -1
		if m != nil {
			fam[i] = m.family
		}
	}
	return &mcSlot{first: name, fields: map[string]mcField{name: handlesField(models),
		"family": tensorField(&Tensor[int64]{Extents: []int{len(fam)}, Data: fam})},
		taken: map[string][]*Model{name: models}}, nil
}

// takeStates is version 2's `states` [mc_take_states]: each {of, at, as} of the answer taken as a state of the case: a
// function's model outputs, a `result` call's models, or a RESULT's (family, handle) words (answeredModel)
func (c *mcCase) takeStates(s *mcSlot, sname string, list caseNode) {
	c.t.Helper()
	for _, e := range list.items {
		of, as, at := e.field("of").text(), e.field("as").text(), int(intOf(e.field("at")))
		if _, known := s.taken[of]; !known && s.answer {
			if o, ok := s.outs.Get(of); ok {
				var models []*Model
				switch v := o.Container.(type) {
				case Estimator:
					models = []*Model{v.base()}
				case []Estimator:
					for _, m := range v {
						if m != nil {
							models = append(models, m.base())
						} else {
							models = append(models, nil)
						}
					}
				}
				if models != nil {
					if s.taken == nil {
						s.taken = map[string][]*Model{}
					}
					s.taken[of] = models
					for _, m := range models {
						if m != nil {
							c.models = append(c.models, m)
						}
					}
				}
			}
		}
		if models, known := s.taken[of]; known {
			if at < 0 || at >= len(models) || models[at] == nil {
				c.fail("states: %s holds no state at %d", of, at)
				continue
			}
			c.slots[as] = &mcSlot{model: models[at]}
			continue
		}
		f, ok := c.read(s, sname, of)
		if !ok {
			continue
		}
		fam, hasFamily := c.readAs(s, sname, "family", true)
		var family, state int64
		switch {
		case hasFamily && at < len(f.values) && at < len(fam.values):
			state, family = mcWord(f, at), mcWord(fam, at)
		case !hasFamily && 2*at+1 < len(f.values):
			family, state = mcWord(f, 2*at), mcWord(f, 2*at+1)
		}
		if state == 0 {
			c.fail("states: %s holds no state at %d", of, at)
			continue
		}
		m, err := answeredModel(state, family, "", nil, nil)
		if err != nil {
			c.fail("states: %s: %s", of, errText(err))
			continue
		}
		c.models = append(c.models, m.base())
		c.slots[as] = &mcSlot{model: m.base()}
	}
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
	if op != "make" && op != "load" && op != "function" && op != "state_load" {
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
	case "function":
		s, err, ok = c.function(name, call) // version 2
	case "result":
		s, err = c.result(model, name) // version 2
	case "get_param":
		s, err = c.getParam(model, name) // version 2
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
				// (lane thin8-g1: the dtype as the core STORES it, as the C reads it)
				if dt, derr := model.AttributeDType(name); derr == nil {
					f.dtype, f.boolForm = dt, false
				}
			}
			s = &mcSlot{fields: map[string]mcField{name: f}, first: name}
		}
	case "digest", "training_digest":
		var d string
		if op == "digest" {
			d, err = model.IdentityDigest()
		} else {
			d, err = model.TrainingDigest()
		}
		if err == nil {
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
		if call.has("framework") {
			// lane thin9-g1: NewFramework (was SKIPPED: no framework constructor)
			fw := call.field("framework")
			var opts []Option
			if opts, ok = c.construct(call.field("construct")); ok {
				var e Estimator
				if e, err = NewFramework(fw.field("framework").text(), fw.field("model").text(),
					fw.field("mode").text(), opts...); err == nil {
					m = e.base()
					c.models = append(c.models, m)
					s = &mcSlot{model: m}
				}
			}
		} else if m, err, ok = c.make(name, call.field("construct")); ok && err == nil {
			s = &mcSlot{model: m}
		}
	case "clone":
		var e Estimator
		if e, err = model.CloneEstimator(); err == nil {
			s = &mcSlot{model: e.base()}
			c.models = append(c.models, s.model)
		}
	case "set_params":
		_, named, vok := c.values(call)
		if !vok {
			return
		}
		err = model.SetParams(named...)
	// lane adopt-go-cpp: the core-forms words (src/capi/tests/member_cases_core_forms.json), each through the runtime's
	// adoption of the core's answer [member_cases_run.h: the same words]
	case "present":
		// B1: the attribute's whole answer, one RESULT (Model.Present)
		var out Outputs
		if out, err = model.Present(name); err == nil {
			s = &mcSlot{outs: out, value: math.NaN(), answer: true}
		}
	case "get_params":
		// B4: get_params(deep) whole, one RESULT (Model.GetParams); name "deep" asks deep=True
		var out Outputs
		if out, err = model.GetParams(name == "deep"); err == nil {
			s = &mcSlot{outs: out, value: math.NaN(), answer: true}
		}
	case "closed":
		// B8b: the class's closed words as the thread's refusal, read as every refusal is (closedError, lastError)
		e, isError := closedError(model.EstimatorName()).(*Error)
		if !isError {
			c.fail("the closed words answered no *Error")
			return
		}
		s = &mcSlot{fields: map[string]mcField{"kind": textField(e.Kind), "message": textField(e.Text),
			"text": textField(e.Text)}, first: "kind"}
	case "items_refuse":
		// R13: the item count with *items MOJOLEARN_ITEMS_REFUSE (attributeByteItems' ask): a non-list attribute is the
		// core's refusal
		var items [][]byte
		if items, err = attributeByteItems(model, name); err == nil {
			s = &mcSlot{fields: map[string]mcField{"items": scalarField(float64(len(items)))}, first: "items"}
		}
	case "state_save":
		// R15: the state blob and the class it holds, read from the blob by the core (stateClass; ToSavedState itself
		// names the class it knows, m.name)
		var saved *SavedState
		if saved, err = model.ToSavedState(); err == nil {
			var class string
			if class, err = stateClass(saved.Blob); err == nil {
				s = &mcSlot{fields: map[string]mcField{"class": textField(class),
					"length": scalarField(float64(len(saved.Blob)))}, first: "class", bytes: saved.Blob}
			}
		}
	case "state_load":
		// R15: a state from an earlier state_save's blob with NO class expected (restoreModel with "")
		blob := c.slots[on]
		if blob == nil || blob.bytes == nil {
			c.fail("state_load %s: no saved blob (the state_save refused, or never made)", on)
			return
		}
		var m *Model
		if m, err = restoreModel("", &SavedState{Blob: blob.bytes}); err == nil {
			s = &mcSlot{model: m}
			c.models = append(c.models, m)
		}
	case "attribute_cm":
		// B6: the attribute read column-major (attributeColumnMajor), turned back to row-major HERE, so `same_as`
		// compares it with the row-major read: equal only if the core wrote the exact column-major order
		var cm []float64
		var shape []int
		if cm, shape, err = attributeColumnMajor(model, name); err == nil {
			rm := make([]float64, len(cm))
			coord := make([]int, len(shape))
			for q := range rm { // row-major element q: its coordinates (last axis fastest), then its column-major index
				rest := q
				for a := len(shape) - 1; a >= 0; a-- {
					coord[a] = rest % shape[a]
					rest /= shape[a]
				}
				at, step := 0, 1
				for a := range shape {
					at += coord[a] * step
					step *= shape[a]
				}
				rm[q] = cm[at]
			}
			s = &mcSlot{fields: map[string]mcField{name: tensorField(&Tensor[float64]{Extents: shape, Data: rm})},
				first: name}
		}
	default:
		c.fail("an op %q this runner does not know", op)
		return
	}
	if !ok {
		return // the runner could not make the call (recorded): nothing of it is checked
	}
	r, here := c.refusalHere(call.field("refusal"))
	if here && err == nil && mcOrServed(r) {
		here = false // version 2: served, so checked
	}
	if here {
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
	if s == nil {
		s = &mcSlot{}
	}
	for _, x := range call.field("expect").items {
		c.expect(s, as, x)
	}
	if call.has("states") {
		c.takeStates(s, as, call.field("states")) // version 2
	}
	if as != "" {
		c.slots[as] = s
	}
}

// [mc_files]: the case's files under {case_dir} (version 2 `hex`: its bytes)
func (c *mcCase) files(files caseNode) bool {
	for _, f := range files.items {
		path := filepath.Join(mcCaseDir(), f.field("name").text())
		data := []byte(f.field("text").text())
		if h := f.field("hex"); h.kind == 's' {
			data = make([]byte, len(h.s)/2)
			for k := range data {
				data[k] = byte(16*mcHexDigit(h.s[2*k]) + mcHexDigit(h.s[2*k+1]))
			}
		}
		if err := os.WriteFile(path, data, 0o644); err != nil {
			c.fail("the case's file %s could not be written: %v", path, err)
			return false
		}
	}
	return true
}

// mcWords are the version-2 words this runner implements [mc_word_known] (tools/ops/conformance_cases.py V2_WORDS: every
// one)
var mcWords = map[string]bool{
	"ref": true, "refs": true, "dict": true, "array_value": true, "vector": true, "construct_lists": true, "from": true,
	"bits": true, "fill": true, "reshape": true, "function": true, "result": true, "states": true,
	"training_digest": true, "get_param": true, "framework": true, "ctor": true, "make_only": true, "at": true,
	"row": true, "col": true, "apply": true, "nan": true, "absent": true, "count": true, "partition": true,
	"distinct": true, "not_in": true, "less_than": true, "at_most": true, "ratio_to": true, "shape_any": true,
	"ref_at": true, "ref_row": true, "ref_col": true, "ref_apply": true, "ref_scale": true, "ref_shift": true,
	"ref_plus": true, "ref_minus": true, "case_dir_expect": true, "or_served": true, "contains_all": true, "hex": true,
	// lane adopt-go-cpp: the core-forms words (src/capi/tests/member_cases_core_forms.json), each implemented in
	// runCall (named_fit: CallMethod's plain fit asks the RESULT, core-forms B2). (Deleted: mcCoreFormsPending, the
	// table that SKIPPED a case naming one of them, audit core-forms.)
	"present": true, "get_params": true, "closed": true, "items_refuse": true, "state_save": true, "state_load": true,
	"attribute_cm": true, "named_fit": true,
}

// [mc_run_case]
func runMemberCase(t *testing.T, r caseNode, col LibraryColumn) {
	c := &mcCase{t: t, lane: r.field("lane").text(), name: r.field("name").text(), call: -1, op: "make", col: col,
		slots: map[string]*mcSlot{}}
	defer func() {
		for k := len(c.models) - 1; k >= 0; k-- {
			_ = c.models[k].Release()
		}
		runtime.KeepAlive(c.keep) // every input array referenced to the case's end (BORROWED INPUTS)
	}()
	defer func() {
		// (runs before the release above) an int beyond int64 where the case needs an int64 (intOf, intsOfNode,
		// caseElems): this case fails in words; any other panic goes on
		if p := recover(); p != nil {
			w, ok := p.(wideIntRefusal)
			if !ok {
				panic(p)
			}
			c.fail("%s", w.Error())
		}
	}()
	switch mcColumnMatches(r.field("column").text(), col) {
	case -1:
		c.fail("a column word %q this runner does not know", r.field("column").text())
		return
	case 0:
		t.Skipf("member case %s.%s: of another column (%s)", c.lane, c.name, r.field("column").text())
	}
	// version 2: every word the case uses must be one this runner implements (a partly updated runner never passes a
	// case by ignoring a key)
	for _, w := range r.field("words").items {
		if !mcWords[w.text()] {
			c.fail("a word this runner does not implement: %s", w.text())
			return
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
		ref, here := c.refusalHere(r.field("refusal"))
		if here && err == nil && mcOrServed(ref) {
			here = false // version 2
		}
		if here {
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
		if c.skip != "" {
			t.Skipf("SKIPPED member case %s.%s: %s", c.lane, c.name, c.skip)
		}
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
			conformanceCase(t, "M "+r.field("lane").text()+"."+r.field("name").text()) // (the one comparable unit)
			runMemberCase(t, r, col)
		})
	}
}

// SPDX-License-Identifier: Apache-2.0

// THE GO ADAPTER'S RUNTIME (hand-written, generic; lane A-GO, 2026-12-06). Every estimator type, option, method,
// attribute accessor, function wrapper and constant is GENERATED from capi/mojolearn_api.json into
// estimators_generated.go, functions_generated.go and constants_generated.go (python3 tools/ops/gen_adapters.py
// --lang go). This file names no estimator, parameter, default, choice or attribute storage: the core makes each
// model BY NAME from named values (its defaults, checks, refusal texts and stages), fits and calls it by operation,
// and reads its attributes by name (capi/mojolearn_core.h, ABI 9). What stays here is Go's idiom only: Go values
// sorted into the core's value kinds, the Matrix / Tensor views the core reads and writes in place, the handle with
// Close and a finalizer, the core's refusal text as *Error.
//
// THE CGO POINTER RULES decide the array design (https://pkg.go.dev/cmd/cgo "Passing pointers"):
//   - an array's backing store ([]float32 / []float64 / []int32 / []int64 hold no Go pointers) is passed with
//     unsafe.SliceData as a direct argument of ONE C call: cgo keeps it in place for that call. That is ZERO-COPY,
//     and it is allowed because the C library keeps no pointer after the call returns: capi/mojolearn_core.h
//     "OWNERSHIP AND LIFETIME" ("An input ... is BORROWED FOR THE CALL ONLY ... An output (dst) is written during the
//     call only"), MOJOLEARN_VALUE_ARRAY / _DICT (values "borrowed for the call"), MOJOLEARN_VALUE_ESTIMATOR (a nested
//     estimator is CLONED when the meta-estimator is made: "the caller may free its nested handles at once"),
//     mojolearn_member_fit ("Every buffer is borrowed for the call only"), mojolearn_member_export / _import (they
//     COPY), "THE FUNCTIONS" (a function's arrays "borrowed for the call", an in-place one written during the call).
//     The two entries that keep data past a call keep the core's OWN copy: a fit of a kind that would keep its rows
//     (MOJOLEARN_BORROWS_FIT) copies them before mojolearn_member_fit returns ("OWNERSHIP AND LIFETIME"), and an
//     array parameter a member lends as an auxiliary buffer is copied
//     by the core at construction (docs/plans/C_LIBRARY_PASS3_SPEC.md 9.1 D11, core/member_host_door.mojo
//     `_aux_copy`). So no entry borrows a Go buffer beyond its call, and this runtime never copies into C memory to
//     outlive one.
//   - an argument that is an ARRAY OF POINTERS (a value's tuple, an estimator list's handles, a function's arrays,
//     shapes and dsts) is Go memory holding Go pointers: each pointed-to buffer is pinned with runtime.Pinner for
//     the call (Go 1.21: Go memory passed to C may hold PINNED Go pointers) and unpinned after it. Zero-copy too.
//   - strings are copied once per call into C memory (C.CString: Go strings are not NUL-terminated) and freed
//     after it; the estimator's name once per model (freed by Close or the finalizer).
//   - text class labels (Labels) are packed ONCE per call into one Go []byte of NUL-ended values, the TEXT form the
//     core reads (capi/mojolearn_core.h "THE LABELS RULE"); it holds no Go pointer, so it is passed for the call like
//     a number array (no C copy beside it). The core encodes and sorts them; a fit on text keeps classes_ (read once
//     after the fit) and predict answers class indices, mapped through it: the one per-row map of this package.
//
// THE REFUSAL TEXT is kept by the C library PER CALLING THREAD (capi/mojolearn_core.h "RETURN AND ERRORS"). A goroutine may move
// between OS threads between two cgo calls, so a call that may refuse and the read of its text run with the
// goroutine locked to its thread (ccall).
//
// Cost (Care): every entry is one public call: the C call, the C strings of its names, the pinning of its value
// buffers and the allocation of its Go result. Nothing here loops over the data: dtype and layout conversion is
// the core's, once, over the host's cores.

package mojolearn

/*
#if defined(__has_include)
#if !__has_include("mojolearn_core.h")
#error "mojolearn: mojolearn_core.h was not found. Set CGO_CFLAGS to -I$MOJOLEARN_CAPI_DIR and CGO_LDFLAGS as README.md says (or source mojolearn_env.sh)."
#endif
#endif
#include <stdlib.h>
#include "mojolearn_core.h"
*/
import "C"

import (
	"fmt"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"unsafe"
)

// ---- element types and arrays ---------------------------------------------------------------------------------

// DType is the element type of an array, numbered as the C library numbers it.
type DType int64

// The four element types the library reads and writes.
const (
	Float32 DType = C.MOJOLEARN_DTYPE_F32
	Float64 DType = C.MOJOLEARN_DTYPE_F64
	Int32   DType = C.MOJOLEARN_DTYPE_I32
	Int64   DType = C.MOJOLEARN_DTYPE_I64
)

// The two element types of what the core gives back besides numbers: text values (Labels: class labels, a classes_
// fitted on them) and one byte 0 or 1 per element (Bools: a Python bool or bool array attribute).
const (
	Text    DType = C.MOJOLEARN_DTYPE_TEXT
	Boolean DType = C.MOJOLEARN_DTYPE_U8
)

// dtypeLabels marks an output in the dtype of the class labels the model was fitted on (the core answers it).
const dtypeLabels DType = -1

// Number is the element type of a Matrix or a Tensor.
type Number interface {
	float32 | float64 | int32 | int64
}

func dtypeOf[T Number]() DType {
	var zero T
	switch any(zero).(type) {
	case float32:
		return Float32
	case float64:
		return Float64
	case int32:
		return Int32
	default:
		return Int64
	}
}

// Matrix is a dense row-major matrix: element (i, j) is Data[i*Cols+j]. A vector is a Matrix of one column.
type Matrix[T Number] struct {
	Rows int
	Cols int
	Data []T
}

// NewMatrix returns a rows x cols Matrix of zeros.
func NewMatrix[T Number](rows, cols int) *Matrix[T] {
	return &Matrix[T]{Rows: rows, Cols: cols, Data: make([]T, rows*cols)}
}

// Vector returns data as a Matrix of len(data) rows and one column, sharing data.
func Vector[T Number](data []T) *Matrix[T] {
	return &Matrix[T]{Rows: len(data), Cols: 1, Data: data}
}

// At returns element (i, j).
func (m *Matrix[T]) At(i, j int) T { return m.Data[i*m.Cols+j] }

// Row returns row i, sharing the matrix's data.
func (m *Matrix[T]) Row(i int) []T { return m.Data[i*m.Cols : (i+1)*m.Cols] }

// DType returns the element type.
func (m *Matrix[T]) DType() DType { return dtypeOf[T]() }

// Shape returns {Rows, Cols}.
func (m *Matrix[T]) Shape() []int { return []int{m.Rows, m.Cols} }

// Tensor is a dense row-major array of any rank: Extents are its sizes, the last varying fastest.
type Tensor[T Number] struct {
	Extents []int
	Data    []T
}

// DType returns the element type.
func (t *Tensor[T]) DType() DType { return dtypeOf[T]() }

// Shape returns a copy of the extents.
func (t *Tensor[T]) Shape() []int { return append([]int(nil), t.Extents...) }

// Array is a *Matrix[T] or a *Tensor[T] of one of the four element types. A nil Array (or a nil *Matrix) is an
// absent optional array.
type Array interface {
	DType() DType
	Shape() []int
	view() (arrayView, error)
}

// arrayView is what one C call reads: the backing store (passed for that call only), its matrix view (rows x
// cols; a tensor's rows = its first extent, cols = the product of the others) and, for a tensor, its extents.
type arrayView struct {
	ptr     unsafe.Pointer
	rows    int64
	cols    int64
	dtype   int64
	extents []C.int64_t
	tensor  bool
	absent  bool
}

func (m *Matrix[T]) view() (arrayView, error) {
	if m == nil {
		return arrayView{absent: true}, nil
	}
	if m.Rows < 0 || m.Cols < 0 || len(m.Data) != m.Rows*m.Cols {
		return arrayView{}, newError("ValueError", fmt.Sprintf("mojolearn: a %d x %d Matrix holds %d elements",
			m.Rows, m.Cols, len(m.Data)))
	}
	v := arrayView{rows: int64(m.Rows), cols: int64(m.Cols), dtype: int64(dtypeOf[T]())}
	if len(m.Data) > 0 {
		v.ptr = unsafe.Pointer(unsafe.SliceData(m.Data))
	}
	return v, nil
}

func (t *Tensor[T]) view() (arrayView, error) {
	if t == nil {
		return arrayView{absent: true}, nil
	}
	count := 1
	extents := make([]C.int64_t, len(t.Extents))
	for i, e := range t.Extents {
		if e < 0 {
			return arrayView{}, newError("ValueError", fmt.Sprintf("mojolearn: a Tensor extent is %d", e))
		}
		count *= e
		extents[i] = C.int64_t(e)
	}
	if len(t.Extents) > int(C.MOJOLEARN_FUNCTION_RANK_MAX) || len(t.Data) != count {
		return arrayView{}, newError("ValueError", fmt.Sprintf("mojolearn: a Tensor of extents %v holds %d elements",
			t.Extents, len(t.Data)))
	}
	v := arrayView{dtype: int64(dtypeOf[T]()), extents: extents, tensor: true, rows: 1, cols: 1}
	if len(t.Extents) > 0 {
		v.rows = int64(t.Extents[0])
		v.cols = 1
		for _, e := range t.Extents[1:] {
			v.cols *= int64(e)
		}
	}
	if len(t.Data) > 0 {
		v.ptr = unsafe.Pointer(unsafe.SliceData(t.Data))
	}
	return v, nil
}

// Labels are text class labels, one per row: a classifier's y (Fit, Score), what its Predict returns when it was
// fitted on text, and its classes_. The core sorts the classes as Python sorts str (by code point) and keeps them;
// this package encodes nothing.
type Labels []string

// DType returns Text.
func (l Labels) DType() DType { return Text }

// Shape returns {len(l), 1}.
func (l Labels) Shape() []int { return []int{len(l), 1} }

// view packs the labels ONCE into one buffer of NUL-ended UTF-8 values, the form the core reads (capi/mojolearn_core.h
// "THE LABELS RULE": a TEXT y of len(l) rows x 1). It is Go memory holding no Go pointer, passed for the one call
// like a number array: the only copy of the labels. A label holding a NUL byte cannot be passed in that form (the
// header's words) and is refused here: the core cannot see where such a label ends.
func (l Labels) view() (arrayView, error) {
	if len(l) == 0 {
		return arrayView{absent: true}, nil
	}
	size := 0
	for _, s := range l {
		size += len(s) + 1
	}
	packed := make([]byte, 0, size)
	for i, s := range l {
		if strings.IndexByte(s, 0) >= 0 {
			return arrayView{}, newError("ValueError", fmt.Sprintf("mojolearn: label %d holds a NUL byte, which a "+
				"text label cannot hold", i))
		}
		packed = append(append(packed, s...), 0)
	}
	v := arrayView{rows: int64(len(l)), cols: 1, dtype: int64(Text)}
	v.ptr = unsafe.Pointer(unsafe.SliceData(packed))
	return v, nil
}

// splitText is the values of a TEXT buffer the core wrote (each followed by a NUL byte), as Labels.
func splitText(buf []byte) Labels {
	var out Labels
	start := 0
	for i, b := range buf {
		if b == 0 {
			out = append(out, string(buf[start:i]))
			start = i + 1
		}
	}
	return out
}

// Bools is a matrix of booleans (a Python bool or bool array attribute): element (i, j) is Data[i*Cols+j]. The core
// writes one byte 0 or 1 per element straight into Data.
type Bools struct {
	Rows int
	Cols int
	Data []bool
}

// DType returns Boolean.
func (b *Bools) DType() DType { return Boolean }

// Shape returns {Rows, Cols}.
func (b *Bools) Shape() []int { return []int{b.Rows, b.Cols} }

func (b *Bools) view() (arrayView, error) {
	if b == nil {
		return arrayView{absent: true}, nil
	}
	if b.Rows < 0 || b.Cols < 0 || len(b.Data) != b.Rows*b.Cols {
		return arrayView{}, newError("ValueError", fmt.Sprintf("mojolearn: a %d x %d Bools holds %d elements",
			b.Rows, b.Cols, len(b.Data)))
	}
	v := arrayView{rows: int64(b.Rows), cols: int64(b.Cols), dtype: int64(Boolean)}
	if len(b.Data) > 0 {
		v.ptr = unsafe.Pointer(unsafe.SliceData(b.Data))
	}
	return v, nil
}

// viewOf is the view of an optional array: a nil Array is the zero view (a NULL pointer, 0 rows).
func viewOf(a Array) (arrayView, error) {
	if a == nil {
		return arrayView{absent: true}, nil
	}
	return a.view()
}

// newMatrixOf allocates the rows x cols Matrix of dtype dt the core writes (an output, an attribute, a result).
func newMatrixOf(dt DType, rows, cols int64) (Array, arrayView, error) {
	var a Array
	switch dt {
	case Float32:
		a = NewMatrix[float32](int(rows), int(cols))
	case Float64:
		a = NewMatrix[float64](int(rows), int(cols))
	case Int32:
		a = NewMatrix[int32](int(rows), int(cols))
	case Int64:
		a = NewMatrix[int64](int(rows), int(cols))
	default:
		return nil, arrayView{}, newError("TypeError", fmt.Sprintf(
			"mojolearn: an output of dtype %d (text or bytes) has no Go array type in this runtime", int64(dt)))
	}
	v, err := a.view()
	return a, v, err
}

// newTensorOf allocates a Tensor of dtype dt and these extents (a function output of rank above 2).
func newTensorOf(dt DType, extents []int) (Array, arrayView, error) {
	count := 1
	for _, e := range extents {
		count *= e
	}
	var a Array
	switch dt {
	case Float32:
		a = &Tensor[float32]{Extents: extents, Data: make([]float32, count)}
	case Float64:
		a = &Tensor[float64]{Extents: extents, Data: make([]float64, count)}
	case Int32:
		a = &Tensor[int32]{Extents: extents, Data: make([]int32, count)}
	case Int64:
		a = &Tensor[int64]{Extents: extents, Data: make([]int64, count)}
	default:
		return nil, arrayView{}, newError("TypeError", fmt.Sprintf(
			"mojolearn: an output of dtype %d (text or bytes) has no Go array type in this runtime", int64(dt)))
	}
	v, err := a.view()
	return a, v, err
}

func elemSize(dt int64) int64 {
	switch dt {
	case int64(Float64), int64(Int64):
		return 8
	case int64(Text), int64(Boolean):
		return 1
	case C.MOJOLEARN_DTYPE_F16, C.MOJOLEARN_DTYPE_BF16:
		return 2
	}
	return 4
}

// ---- errors ---------------------------------------------------------------------------------------------------

// Error is a refusal: the core's full text (the same words the Python package raises) and its Kind, the Python
// class word that starts the text ("ValueError", "TypeError", "AttributeError", ...; "" when the text starts with
// none). This package's own refusals (a closed model, a Matrix whose Data does not match its shape) use the same
// form.
type Error struct {
	Kind string
	Text string
}

// Error returns the full text.
func (e *Error) Error() string { return e.Text }

func newError(kind, text string) *Error {
	return &Error{Kind: kind, Text: kind + ": " + text}
}

// kindOf is the class word before the first ": " of a refusal text: a word of letters, digits and underscores
// starting with a capital letter ("ValueError"); "" otherwise.
func kindOf(text string) string {
	i := strings.Index(text, ": ")
	if i <= 0 {
		return ""
	}
	word := text[:i]
	if word[0] < 'A' || word[0] > 'Z' {
		return ""
	}
	for _, r := range word {
		if !(r == '_' || (r >= 'a' && r <= 'z') || (r >= 'A' && r <= 'Z') || (r >= '0' && r <= '9')) {
			return ""
		}
	}
	return word
}

// lastError reads this thread's refusal text (the caller is locked to the thread that made the call).
func lastError(what string, rc int64) *Error {
	n := int64(C.mojolearn_core_last_error(nil, 0))
	if n <= 0 {
		return &Error{Text: fmt.Sprintf("mojolearn core: %s failed (code %d) with no error text", what, rc)}
	}
	buf := make([]byte, n+1)
	C.mojolearn_core_last_error((*C.char)(unsafe.Pointer(&buf[0])), C.int64_t(len(buf)))
	text := string(buf[:n])
	return &Error{Kind: kindOf(text), Text: text}
}

// ccall runs one C call that may refuse and, when it does, reads its text, both on one OS thread.
func ccall(what string, f func() C.int64_t) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if rc := f(); rc != 0 {
		return lastError(what, int64(rc))
	}
	return nil
}

// bytesPtr is a byte buffer as a C text buffer: NULL for an empty one (it then asks the length).
func bytesPtr(buf []byte) *C.char {
	if len(buf) == 0 {
		return nil
	}
	return (*C.char)(unsafe.Pointer(unsafe.SliceData(buf)))
}

// textOut reads a text written with THE TEXT BUFFER PROTOCOL (capi/mojolearn_core.h, mojolearn_estimator_get_param:
// *length is always written, without the NUL; a buffer too short is refused and nothing is written into it; a NULL
// buffer asks the length alone): one call with a buffer of `first` bytes (0: NULL), and only when that one was too
// short (or asked the length), a second with exactly *length + 1 bytes. Both calls and the text of a refusal run on
// one OS thread.
func textOut(what string, first int, call func(*C.char, C.int64_t, *C.int64_t) C.int64_t) (string, error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var buf []byte
	if first > 0 {
		buf = make([]byte, first)
	}
	length := C.int64_t(-1)
	rc := call(bytesPtr(buf), C.int64_t(len(buf)), &length)
	short := rc != 0 && len(buf) > 0 && length >= 0 && int64(length) >= int64(len(buf))
	if rc != 0 && !short {
		return "", lastError(what, int64(rc))
	}
	if rc == 0 && len(buf) > 0 {
		return string(buf[:length]), nil
	}
	if length < 0 {
		return "", newError("RuntimeError", fmt.Sprintf("mojolearn: %s answered no text length", what))
	}
	buf = make([]byte, int(length)+1)
	if rc := call(bytesPtr(buf), C.int64_t(len(buf)), &length); rc != 0 {
		return "", lastError(what, int64(rc))
	}
	return string(buf[:length]), nil
}

// ---- the library --------------------------------------------------------------------------------------------

var (
	libOnce sync.Once
	libErr  error
)

// checkLibrary refuses, once per process, a library of another C API version or another estimator schema than
// the header this package was built against and the manifest its wrappers were generated from.
func checkLibrary() error {
	libOnce.Do(func() {
		abi := int64(C.mojolearn_core_abi_version())
		if headerABI := int64(C.MOJOLEARN_CORE_ABI_VERSION); !(abi == headerABI && abi == abiVersion) {
			libErr = newError("ImportError", fmt.Sprintf("mojolearn: libmojolearn_core has C API version %d, but "+
				"this package was built against the header of version %d and generated for version %d: rebuild "+
				"it against the library it loads", abi, int64(C.MOJOLEARN_CORE_ABI_VERSION), abiVersion))
			return
		}
		hash := int64(C.mojolearn_core_schema_hash())
		if headerHash := int64(C.MOJOLEARN_SCHEMA_HASH); !(hash == headerHash && hash == schemaHash) {
			libErr = newError("ImportError", fmt.Sprintf("mojolearn: libmojolearn_core was built from estimator "+
				"schema %d, this package's header from schema %d and its Go wrappers from schema %d: regenerate "+
				"(python3 tools/ops/gen_adapters.py --lang go) and rebuild from one checkout", hash,
				int64(C.MOJOLEARN_SCHEMA_HASH), schemaHash))
		}
	})
	return libErr
}

// THE THREAD RULES are the header's ("THREADS", capi/mojolearn_core.h, ABI 9 amended), entry by entry:
//   - schema reads (mojolearn_estimator_method, ...), the library's version / hash / column, the error text and
//     RESULT reads take no lock;
//   - a construction and a free take no lock (the core's state table locks itself to mint and release a handle);
//   - one state is used from one thread at a time: Model.mu, held for every call that names the model's state;
//   - a state whose kind has no MOJOLEARN_GIL_FREE in its capability mask is called one operation at a time per
//     FAMILY: familyLocks[its family], resolved once at construction (Model.lock) and held for each call that names
//     the state; a GIL_FREE kind takes none, so its models run at the same time;
//   - a function is called one call at a time per process (functionLock) unless mojolearn_function_describe answers
//     MOJOLEARN_GIL_FREE in its flags (read once, when the function is first resolved).
// No lock here covers a device: the core serializes the device work of every operation on a GPU itself
// (core/device_work_lock.mojo), and the header says that lock does not make a kind without GIL_FREE safe to call
// concurrently, so the family locks stay. What the header leaves to the caller and this package does not take: a
// nested estimator given to a construction is read during that call (Nested's doc), and a Model is not closed while
// another goroutine still calls it (Close waits for Model.mu; the finalizer runs only on an unreachable Model).
var (
	familyLocks   [C.MOJOLEARN_FAMILY_COUNT]sync.Mutex
	otherFamilies sync.Mutex // a family number beyond MOJOLEARN_FAMILY_COUNT (a library of another header is refused at load)
	functionLock  sync.Mutex
)

// familyLock is the lock of a family without MOJOLEARN_GIL_FREE (resolved once per model).
func familyLock(family int64) *sync.Mutex {
	if family >= 0 && family < int64(len(familyLocks)) {
		return &familyLocks[family]
	}
	return &otherFamilies
}

// LibraryColumn is the column of the loaded core library: where every model of this package runs.
type LibraryColumn struct {
	// Device is "cpu" or "gpu".
	Device string
	// Vendor is "cpu", "metal", "cuda" or "hip".
	Vendor string
	// NumericMode is "identical" or "fast".
	NumericMode string
}

// Column returns the device, vendor and numeric mode of the core library this program is linked with.
func Column() (LibraryColumn, error) {
	if err := checkLibrary(); err != nil {
		return LibraryColumn{}, err
	}
	var device, vendor, mode C.int64_t
	err := ccall("core_column", func() C.int64_t { return C.mojolearn_core_column(&device, &vendor, &mode) })
	if err != nil {
		return LibraryColumn{}, err
	}
	col := LibraryColumn{Device: "cpu", Vendor: "unknown", NumericMode: "fast"}
	if device == C.MOJOLEARN_DEVICE_GPU {
		col.Device = "gpu"
	}
	switch vendor {
	case C.MOJOLEARN_VENDOR_CPU:
		col.Vendor = "cpu"
	case C.MOJOLEARN_VENDOR_METAL:
		col.Vendor = "metal"
	case C.MOJOLEARN_VENDOR_CUDA:
		col.Vendor = "cuda"
	case C.MOJOLEARN_VENDOR_HIP:
		col.Vendor = "hip"
	}
	if mode == C.MOJOLEARN_MODE_IDENTICAL {
		col.NumericMode = "identical"
	}
	return col, nil
}

// ---- values ---------------------------------------------------------------------------------------------------

// Value is one parameter value as the core takes it: Python's int, float, bool, str, None, a tuple of numbers, an
// array, a dict, an estimator or a list of estimators. Make one with Int, Float, Bool, Str, None, Numbers,
// MatrixValue, VectorValue, Dict, NumberDict, Nested or NestedList.
type Value struct {
	kind    int64
	number  float64
	integer int64
	text    string
	hasText bool
	tuple   []float64
	model   *Model
	items   []ListItem
}

// Int is an integer value (exact in 64 bits).
func Int(v int64) Value {
	return Value{kind: C.MOJOLEARN_VALUE_INT, number: float64(v), integer: v}
}

// Float is a floating-point value.
func Float(v float64) Value { return Value{kind: C.MOJOLEARN_VALUE_FLOAT, number: v} }

// Bool is True or False.
func Bool(v bool) Value {
	if v {
		return Value{kind: C.MOJOLEARN_VALUE_BOOL, number: 1, integer: 1}
	}
	return Value{kind: C.MOJOLEARN_VALUE_BOOL}
}

// Str is a text value.
func Str(v string) Value { return Value{kind: C.MOJOLEARN_VALUE_TEXT, text: v, hasText: true} }

// None is Python's None.
func None() Value { return Value{kind: C.MOJOLEARN_VALUE_NONE} }

// Numbers is a tuple (or list) of numbers, such as a feature range (0, 1). The slice is read during the call
// that takes the value, not copied.
func Numbers(v ...float64) Value {
	return Value{kind: C.MOJOLEARN_VALUE_NUMBERS, integer: int64(len(v)), tuple: v}
}

// MatrixValue is an array parameter given as a matrix (read during the call, not copied).
func MatrixValue(m *Matrix[float64]) Value {
	if m == nil {
		return None()
	}
	return Value{kind: C.MOJOLEARN_VALUE_ARRAY, integer: int64(len(m.Data)), number: float64(m.Cols), tuple: m.Data}
}

// VectorValue is an array parameter given as a vector (read during the call, not copied).
func VectorValue(v []float64) Value {
	return Value{kind: C.MOJOLEARN_VALUE_ARRAY, integer: int64(len(v)), tuple: v}
}

// Dict is a dict of text keys and number values, in this order (keys and values of one length; a dict of another
// length is refused by the core).
func Dict(keys []string, values []float64) Value {
	return Value{kind: C.MOJOLEARN_VALUE_DICT, integer: int64(len(values)), text: strings.Join(keys, "\x1f"),
		hasText: true, tuple: values}
}

// NumberDict is a dict of number keys and number values, in this order. Its keys and values are copied once
// into one list (the form the core reads: the keys, then the values).
func NumberDict(keys, values []float64) Value {
	both := make([]float64, 0, len(keys)+len(values))
	both = append(append(both, keys...), values...)
	return Value{kind: C.MOJOLEARN_VALUE_DICT, integer: int64(len(keys)), tuple: both}
}

// Estimator is a model of this package given as the value of another estimator's parameter (a meta-estimator's
// estimator, a search's base estimator, a splitter given as cv). Every estimator type of this package is one.
type Estimator interface {
	base() *Model
}

// Nested is an estimator value. The core copies its settings (and its fitted state, for a prefit estimator)
// when the estimator that takes it is made: a later change of e does not reach it, and e may be closed at once.
// The core reads e's state during that one call, so e is not fitted or closed by another goroutine meanwhile (the
// library uses a state from one thread at a time).
func Nested(e Estimator) Value {
	if e == nil {
		return None()
	}
	return Value{kind: C.MOJOLEARN_VALUE_ESTIMATOR, model: e.base()}
}

// ListItem is one entry of a list of estimators: an estimator, or "drop" / "passthrough" where the parameter
// takes them, with or without a name.
type ListItem struct {
	name  string
	named bool
	model *Model
	word  int64
}

// Item is an unnamed estimator of a list.
func Item(e Estimator) ListItem {
	if e == nil {
		return ListItem{}
	}
	return ListItem{model: e.base()}
}

// NamedItem is a (name, estimator) pair of a list.
func NamedItem(name string, e Estimator) ListItem {
	it := Item(e)
	it.name, it.named = name, true
	return it
}

// Drop is 'drop' in a list of estimators.
func Drop() ListItem { return ListItem{word: C.MOJOLEARN_HANDLE_DROP} }

// Passthrough is 'passthrough' in a list of estimators.
func Passthrough() ListItem { return ListItem{word: C.MOJOLEARN_HANDLE_PASSTHROUGH} }

// NamedDrop is a (name, 'drop') pair of a list.
func NamedDrop(name string) ListItem {
	return ListItem{name: name, named: true, word: C.MOJOLEARN_HANDLE_DROP}
}

// NamedPassthrough is a (name, 'passthrough') pair of a list.
func NamedPassthrough(name string) ListItem {
	return ListItem{name: name, named: true, word: C.MOJOLEARN_HANDLE_PASSTHROUGH}
}

// NestedList is a list of estimators: all named (pairs) or all unnamed.
func NestedList(items ...ListItem) Value {
	return Value{kind: C.MOJOLEARN_VALUE_ESTIMATOR_LIST, integer: int64(len(items)), items: items}
}

// Option is one named parameter of a constructor or a function: the generated options (KMeansNClusters(3)),
// With for any name, or a ParamGrid entry. Only the options given are sent: every other parameter takes the
// core's default.
type Option struct {
	key   string
	value Value
	grid  *gridEntry
}

// With is the parameter named key with value v (the core refuses an unknown name in Python's words).
func With(key string, v Value) Option { return Option{key: key, value: v} }

type gridEntry struct {
	dict       int
	key        string
	candidates []Value
}

// ParamGrid is one entry of a search's param_grid (or param_distributions): the candidates of parameter key in
// dict number dict (0 for a single dict). Give one ParamGrid option per (dict, key), in order.
func ParamGrid(dict int, key string, candidates ...Value) Option {
	return Option{grid: &gridEntry{dict: dict, key: key, candidates: candidates}}
}

// CallOption is a method's keyword argument (the generated method options, or Keyword for any name) or its
// sample weights (SampleWeight).
type CallOption struct {
	key    string
	value  Value
	weight Array
	isW    bool
}

// Keyword is the method keyword named key with value v (the core refuses an unknown name in Python's words).
func Keyword(key string, v Value) CallOption { return CallOption{key: key, value: v} }

// SampleWeight gives a fit (or a score) one weight per row of X, float32 or float64 (read during the call, not
// copied).
func SampleWeight(w Array) CallOption { return CallOption{weight: w, isW: true} }

// packed is the C form of n named values for one call: C strings freed and buffers unpinned by free.
//
// models holds every nested estimator whose handle the values carry, until free (deferred after the C call): a
// handle is a plain integer, so without it a nested model the caller no longer references could be finalized (its
// state freed) between pack and the call that reads the handle.
type packed struct {
	keys     []*C.char
	kinds    []C.int64_t
	numbers  []C.double
	integers []C.int64_t
	texts    []*C.char
	tuples   []*C.double
	handles  []*C.int64_t
	words    [][]C.int64_t
	lists    bool
	strs     []*C.char
	models   []*Model
	pin      runtime.Pinner
}

func (p *packed) cstring(s string) *C.char {
	c := C.CString(s)
	p.strs = append(p.strs, c)
	return c
}

// pack makes the C arrays of named values (keys may be nil: values without names, as a grid's candidates).
func pack(keys []string, values []Value) (*packed, error) {
	n := len(values)
	p := &packed{kinds: make([]C.int64_t, n), numbers: make([]C.double, n), integers: make([]C.int64_t, n),
		texts: make([]*C.char, n), tuples: make([]*C.double, n), handles: make([]*C.int64_t, n)}
	if keys != nil {
		p.keys = make([]*C.char, n)
	}
	for i, v := range values {
		if keys != nil {
			p.keys[i] = p.cstring(keys[i])
		}
		p.kinds[i] = C.int64_t(v.kind)
		p.numbers[i] = C.double(v.number)
		p.integers[i] = C.int64_t(v.integer)
		if v.hasText {
			p.texts[i] = p.cstring(v.text)
		}
		if len(v.tuple) > 0 {
			p.pin.Pin(&v.tuple[0])
			p.tuples[i] = (*C.double)(unsafe.Pointer(&v.tuple[0]))
		}
		switch v.kind {
		case C.MOJOLEARN_VALUE_ESTIMATOR:
			h, err := v.model.handle()
			if err != nil {
				p.free()
				return nil, err
			}
			p.integers[i] = C.int64_t(h)
			p.models = append(p.models, v.model)
		case C.MOJOLEARN_VALUE_ESTIMATOR_LIST:
			if err := p.list(i, v.items); err != nil {
				p.free()
				return nil, err
			}
		}
	}
	return p, nil
}

// list fills value i as an ESTIMATOR_LIST: its handles (or drop / passthrough words) and its names.
func (p *packed) list(i int, items []ListItem) error {
	p.lists = true
	words := make([]C.int64_t, len(items))
	names := make([]string, len(items))
	named := 0
	for k, it := range items {
		if it.named {
			named++
			names[k] = it.name
		}
		if it.model == nil {
			if it.word == 0 {
				return newError("TypeError", "mojolearn: a list of estimators holds a nil estimator")
			}
			words[k] = C.int64_t(it.word)
			continue
		}
		h, err := it.model.handle()
		if err != nil {
			return err
		}
		words[k] = C.int64_t(h)
		p.models = append(p.models, it.model)
	}
	if named != 0 && named != len(items) {
		return newError("TypeError", "mojolearn: a list of estimators is all (name, estimator) pairs or all "+
			"estimators")
	}
	if named > 0 {
		p.texts[i] = p.cstring(strings.Join(names, "\x1f"))
	}
	if len(words) > 0 {
		p.pin.Pin(&words[0])
		p.handles[i] = &words[0]
	}
	p.words = append(p.words, words)
	return nil
}

func (p *packed) free() {
	if p == nil {
		return
	}
	p.pin.Unpin()
	for _, s := range p.strs {
		C.free(unsafe.Pointer(s))
	}
	p.strs = nil
	p.models = nil
}

func (p *packed) n() C.int64_t {
	if p == nil {
		return 0
	}
	return C.int64_t(len(p.kinds))
}

func (p *packed) keysPtr() **C.char {
	if p == nil || len(p.keys) == 0 {
		return nil
	}
	return &p.keys[0]
}

func (p *packed) kindsPtr() *C.int64_t {
	if p == nil || len(p.kinds) == 0 {
		return nil
	}
	return &p.kinds[0]
}

func (p *packed) numbersPtr() *C.double {
	if p == nil || len(p.numbers) == 0 {
		return nil
	}
	return &p.numbers[0]
}

func (p *packed) integersPtr() *C.int64_t {
	if p == nil || len(p.integers) == 0 {
		return nil
	}
	return &p.integers[0]
}

func (p *packed) textsPtr() **C.char {
	if p == nil || len(p.texts) == 0 {
		return nil
	}
	return &p.texts[0]
}

func (p *packed) tuplesPtr() **C.double {
	if p == nil || len(p.tuples) == 0 {
		return nil
	}
	return &p.tuples[0]
}

func (p *packed) handlesPtr() **C.int64_t {
	if p == nil || !p.lists {
		return nil
	}
	return &p.handles[0]
}

// ---- the model ------------------------------------------------------------------------------------------------

// estimatorInfo and methodInfo are the generated data the runtime reads (estimators_generated.go).
type estimatorInfo struct {
	name       string
	fit        *methodInfo
	methods    []*methodInfo
	attributes []string
}

func (e *estimatorInfo) method(name string) *methodInfo {
	for _, m := range e.methods {
		if m.name == name {
			return m
		}
	}
	return nil
}

type methodInfo struct {
	name       string
	op         int64
	fitOutput  int64
	query      int64
	takesY     bool
	yLabels    bool
	outDType   DType
	outDefault DType
	outVector  bool
}

// The operations (capi/mojolearn_core.h MOJOLEARN_OP_*), as the generated methods name them.
const (
	opFit              = C.MOJOLEARN_OP_FIT
	opPredict          = C.MOJOLEARN_OP_PREDICT
	opPredictProba     = C.MOJOLEARN_OP_PREDICT_PROBA
	opDecision         = C.MOJOLEARN_OP_DECISION
	opScore            = C.MOJOLEARN_OP_SCORE
	opTransform        = C.MOJOLEARN_OP_TRANSFORM
	opInverseTransform = C.MOJOLEARN_OP_INVERSE_TRANSFORM
	opPartialFit       = C.MOJOLEARN_OP_PARTIAL_FIT
	opPredictStd       = C.MOJOLEARN_OP_PREDICT_STD
	opScoreSamples     = C.MOJOLEARN_OP_SCORE_SAMPLES
)

// Warning is a warning a fit left, as Python raises it: its category ("UserWarning", "RuntimeWarning",
// "UndefinedMetricWarning") and its text.
type Warning struct {
	Category string
	Text     string
}

// Model is the core's state of one estimator. Every estimator type of this package embeds one: Close, Digest,
// Warnings, Attribute, Param, Save and EstimatorName are its methods.
//
// A Model may be used from several goroutines: its calls run one at a time (the library uses a state from one
// thread at a time). Close it when done; a Model that becomes unreachable is closed by its finalizer.
type Model struct {
	mu       sync.Mutex
	name     string
	cname    *C.char
	family   int64
	state    atomic.Int64
	lock     *sync.Mutex // its family's lock; nil for a kind with MOJOLEARN_GIL_FREE (THE THREAD RULES)
	notices  bool
	warnings []Warning

	// opts are the options the model was made with (a SavedState makes the restored model from them)
	opts []Option

	// labels: the last fit took class labels (MOJOLEARN_CLASSES_LABELS), so a save keeps classes_; text: they were
	// TEXT labels, so predict answers class indices; classes holds classes_ of that fit, read ONCE after it (or a
	// restore): predict maps its class indices through it (an index outside it is refused, never returned as a number)
	labels  bool
	text    bool
	classes Labels
}

func (m *Model) base() *Model { return m }

// EstimatorName returns the estimator's Python class name.
func (m *Model) EstimatorName() string {
	if m == nil {
		return ""
	}
	return m.name
}

func nilModel() error {
	return newError("ValueError", "mojolearn: a nil model (make it with its New function)")
}

// live is the refusal of a closed model (the caller holds m.mu).
func (m *Model) live() error {
	if m.state.Load() == 0 {
		return newError("ValueError", fmt.Sprintf("mojolearn: this %s was closed: make a new one", m.name))
	}
	return nil
}

// handle is the state handle of a model given as an estimator value.
func (m *Model) handle() (int64, error) {
	if m == nil {
		return 0, nilModel()
	}
	h := m.state.Load()
	if h == 0 {
		return 0, newError("ValueError", fmt.Sprintf("mojolearn: a closed %s was given as an estimator value",
			m.name))
	}
	return h, nil
}

// do runs one C call that names this model's state (the caller holds m.mu): under its family's lock when its kind
// has no MOJOLEARN_GIL_FREE.
func (m *Model) do(what string, f func() C.int64_t) error {
	if m.lock != nil {
		m.lock.Lock()
		defer m.lock.Unlock()
	}
	return ccall(what, f)
}

// newModel makes the core's state of estimator `name` from the options given (the core's defaults for the
// others; its construct-stage checks run now, in the Python constructor's words), then hands a search's grid
// entries to it.
func newModel(name string, opts []Option) (*Model, error) {
	if err := checkLibrary(); err != nil {
		return nil, err
	}
	keys := make([]string, 0, len(opts))
	values := make([]Value, 0, len(opts))
	var grids []*gridEntry
	for _, o := range opts {
		if o.grid != nil {
			grids = append(grids, o.grid)
			continue
		}
		keys = append(keys, o.key)
		values = append(values, o.value)
	}
	p, err := pack(keys, values)
	if err != nil {
		return nil, err
	}
	defer p.free()
	cname := C.CString(name)
	var family, state, mask C.int64_t
	// a construction takes no lock (THE THREAD RULES); the kind's capability mask (MOJOLEARN_GIL_FREE,
	// MOJOLEARN_CAN_NOTICES) is read ONCE, here, of the new state no other goroutine holds yet; unread, the model
	// takes its family's lock and asks for warnings after each fit
	maskKnown := false
	err = ccall("estimator_new", func() C.int64_t {
		return C.mojolearn_estimator_new_with_handles(cname, p.n(), p.keysPtr(), p.kindsPtr(), p.numbersPtr(),
			p.integersPtr(), p.textsPtr(), p.tuplesPtr(), p.handlesPtr(), &family, &state)
	})
	if err == nil {
		maskKnown = C.mojolearn_member_capabilities(family, state, &mask, nil, nil) == 0
	}
	if err != nil {
		C.free(unsafe.Pointer(cname))
		return nil, err
	}
	m := &Model{name: name, cname: cname, family: int64(family), notices: true}
	m.opts = append([]Option(nil), opts...)
	m.state.Store(int64(state))
	m.lock = familyLock(int64(family))
	if maskKnown {
		if mask&C.MOJOLEARN_GIL_FREE != 0 {
			m.lock = nil
		}
		m.notices = mask&C.MOJOLEARN_CAN_NOTICES != 0
	}
	runtime.SetFinalizer(m, (*Model).finalize)
	for _, g := range grids {
		if err := m.grid(g); err != nil {
			_ = m.Close()
			return nil, err
		}
	}
	return m, nil
}

// grid hands one param_grid entry to the new state (mojolearn_estimator_grid).
func (m *Model) grid(g *gridEntry) error {
	p, err := pack(nil, g.candidates)
	if err != nil {
		return err
	}
	defer p.free()
	key := C.CString(g.key)
	defer C.free(unsafe.Pointer(key))
	state := C.int64_t(m.state.Load())
	return m.do("estimator_grid", func() C.int64_t {
		return C.mojolearn_estimator_grid(state, C.int64_t(g.dict), key, p.n(), p.kindsPtr(), p.numbersPtr(),
			p.integersPtr(), p.textsPtr(), p.tuplesPtr(), p.handlesPtr())
	})
}

// Close frees the core's state. It is safe to call twice; every later call on the model returns an *Error.
func (m *Model) Close() error {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.state.Load() == 0 {
		return nil
	}
	runtime.SetFinalizer(m, nil)
	return m.release()
}

// release frees the state once (Close holds m.mu; the finalizer runs when nothing else holds the model).
func (m *Model) release() error {
	state := C.int64_t(m.state.Swap(0))
	family := C.int64_t(m.family)
	if m.cname != nil {
		C.free(unsafe.Pointer(m.cname))
		m.cname = nil
	}
	if state == 0 {
		return nil
	}
	// a free takes no lock (THE THREAD RULES: the state table locks itself)
	return ccall("member_free", func() C.int64_t { return C.mojolearn_member_free(family, state) })
}

func (m *Model) finalize() { _ = m.release() }

// Warnings returns the warnings the last fit left, in the order Python raises them.
func (m *Model) Warnings() []Warning {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]Warning(nil), m.warnings...)
}

// readWarnings keeps the warnings of the fit just made (only a family whose fits may leave some is asked).
func (m *Model) readWarnings(state C.int64_t) error {
	m.warnings = nil
	if !m.notices {
		return nil
	}
	family := C.int64_t(m.family)
	var count C.int64_t
	err := m.do("estimator_notice", func() C.int64_t {
		return C.mojolearn_estimator_notice(family, state, -1, nil, 0, nil, nil, &count)
	})
	if err != nil {
		return err
	}
	for i := C.int64_t(0); i < count; i++ {
		var length, category C.int64_t
		err = m.do("estimator_notice", func() C.int64_t {
			return C.mojolearn_estimator_notice(family, state, i, nil, 0, &length, &category, nil)
		})
		if err != nil {
			return err
		}
		buf := make([]byte, int(length)+1)
		err = m.do("estimator_notice", func() C.int64_t {
			return C.mojolearn_estimator_notice(family, state, i, (*C.char)(unsafe.Pointer(&buf[0])),
				C.int64_t(len(buf)), &length, &category, nil)
		})
		if err != nil {
			return err
		}
		w := Warning{Category: "Warning", Text: string(buf[:length])}
		switch category {
		case C.MOJOLEARN_NOTICE_CATEGORY_USER:
			w.Category = "UserWarning"
		case C.MOJOLEARN_NOTICE_CATEGORY_RUNTIME:
			w.Category = "RuntimeWarning"
		case C.MOJOLEARN_NOTICE_CATEGORY_UNDEFINED_METRIC:
			w.Category = "UndefinedMetricWarning"
		}
		m.warnings = append(m.warnings, w)
	}
	return nil
}

// splitCall sorts a method's options into its sample weights and its keywords.
func splitCall(opts []CallOption) (Array, []string, []Value) {
	var weight Array
	var keys []string
	var values []Value
	for _, o := range opts {
		if o.isW {
			weight = o.weight
			continue
		}
		keys = append(keys, o.key)
		values = append(values, o.value)
	}
	return weight, keys, values
}

// fit runs a fit method (fit, fit_predict, fit_transform, partial_fit) on the model's state: X, y and the weights
// as the caller holds them (the core casts a non-float32 array once), y's class labels encoded by the core, the
// method's keywords checked by the core at their stages. Returns the training rows' output of a fit that has one.
func (m *Model) fit(md *methodInfo, x, y Array, opts []CallOption) (Array, error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	xv, err := viewOf(x)
	if err != nil {
		return nil, err
	}
	yv, err := viewOf(y)
	if err != nil {
		return nil, err
	}
	weight, keys, values := splitCall(opts)
	wv, err := viewOf(weight)
	if err != nil {
		return nil, err
	}
	p, err := pack(keys, values)
	if err != nil {
		return nil, err
	}
	defer p.free()
	// y's class labels (numbers, or Labels: a TEXT y) go to the core as they are (MOJOLEARN_CLASSES_LABELS); the core
	// encodes them, keeps classes_ and refuses a TEXT y where the fit takes no labels. A y the fit requires and the
	// caller left out is refused by the core in Python's words.
	classes := C.int64_t(0)
	if md.yLabels && !yv.absent {
		classes = C.MOJOLEARN_CLASSES_LABELS
	}
	steps := xSteps(xv)
	flags := steps
	if md.op == opPartialFit {
		flags |= C.MOJOLEARN_OP_PARTIAL_FIT
	}
	var out Array
	var dv arrayView
	if md.fitOutput != 0 {
		// the training rows' output is sized by asking the state BEFORE the fit (THE TWO-CALL PROTOCOL: a fit output
		// is asked of the unfitted state with op = fit_output; the member answers from its constructor words, else
		// refuses in its words), never by a width guessed here
		targets := int64(0)
		if !yv.absent {
			targets = yv.cols
		}
		out, dv, err = m.output(md, md.fitOutput, steps, xv, targets)
		if err != nil {
			return nil, err
		}
	}
	state := C.int64_t(m.state.Load())
	err = m.do("fit", func() C.int64_t {
		return C.mojolearn_member_fit(C.int64_t(m.family), state, xv.ptr, C.int64_t(xv.rows), C.int64_t(xv.cols),
			C.int64_t(xv.dtype), yv.ptr, C.int64_t(yv.rows), C.int64_t(yv.cols), C.int64_t(yv.dtype), wv.ptr,
			C.int64_t(wv.rows*wv.cols), C.int64_t(wv.dtype), classes, flags, C.int64_t(md.fitOutput), dv.ptr,
			C.int64_t(dv.rows), C.int64_t(dv.cols), C.int64_t(dv.dtype), p.n(), p.keysPtr(), p.kindsPtr(),
			p.numbersPtr(), p.integersPtr(), p.textsPtr(), p.tuplesPtr())
	})
	if err != nil {
		return nil, err
	}
	if md.op != opPartialFit {
		// a fit on TEXT labels: classes_ read ONCE here (predict maps its class indices through it)
		m.labels = classes == C.MOJOLEARN_CLASSES_LABELS
		m.text = m.labels && yv.dtype == int64(Text)
		m.classes = nil
		if m.text {
			c, err := m.attribute("classes_")
			if err != nil {
				return nil, err
			}
			labels, ok := c.(Labels)
			if !ok {
				return nil, newError("RuntimeError", fmt.Sprintf("mojolearn: classes_ of this %s fitted on text "+
					"labels is %T, not text", m.name, c))
			}
			m.classes = labels
		}
	}
	if err := m.readWarnings(state); err != nil {
		return nil, err
	}
	return out, nil
}

// xSteps is MOJOLEARN_X_STEPS(t) of an X of rank 3 (a Tensor n x t x f, passed as n rows of t * f columns); 0 for a
// matrix.
func xSteps(xv arrayView) C.int64_t {
	if xv.tensor && len(xv.extents) == 3 {
		return xv.extents[1] << C.MOJOLEARN_X_STEPS_SHIFT
	}
	return 0
}

// output asks the core for the output of op in a call of these flags on this X (THE TWO-CALL PROTOCOL,
// mojolearn_member_outputs: its rows, columns and dtype) and allocates it once: a labels output in the dtype the core
// answers (the labels' own, or int32 class indices for a fit on text); every other in the method's generated dtype
// (the caller holds m.mu).
func (m *Model) output(md *methodInfo, op int64, flags C.int64_t, xv arrayView, targets int64) (Array, arrayView, error) {
	family := C.int64_t(m.family)
	state := C.int64_t(m.state.Load())
	var rows, cols C.int64_t
	odt := C.int64_t(-1)
	err := m.do("outputs", func() C.int64_t {
		return C.mojolearn_member_outputs(family, state, C.int64_t(op), flags, C.int64_t(xv.rows), C.int64_t(xv.cols),
			C.int64_t(targets), &rows, &cols, &odt)
	})
	if err != nil {
		return nil, arrayView{}, err
	}
	dt := md.outDType
	if dt == dtypeLabels {
		dt = md.outDefault
		if odt >= 0 {
			dt = DType(odt)
		}
	} else if odt >= 0 && DType(odt) != dt && (dt == Float32 || dt == Int32) {
		// the core converts only into a WIDE dst (float64 / int64); a float32 / int32 dst is handed to the member as
		// it is (core/member_host_door.mojo "THE CALLER'S OUTPUT DTYPE AND LAYOUT"), so a member whose own dtype
		// is not the generated one would write another element size into this buffer: refused, one compare
		return nil, arrayView{}, newError("RuntimeError", fmt.Sprintf("mojolearn: %s.%s writes element type %d, "+
			"its generated wrapper allocates %d: regenerate the Go files from this library's schema", m.name, md.name,
			int64(odt), int64(dt)))
	}
	return newMatrixOf(dt, int64(rows), int64(cols))
}

// labelsOf maps a labels output of a model fitted on TEXT labels (int32 class indices into classes_) to its Labels:
// an index lookup per row, the one map this package makes; every other output as it is.
func (m *Model) labelsOf(md *methodInfo, out Array) (Array, error) {
	if md.outDType != dtypeLabels || !m.text {
		return out, nil
	}
	idx, ok := out.(*Matrix[int32])
	if !ok {
		return nil, newError("RuntimeError", fmt.Sprintf("mojolearn: %s.%s of a fit on text labels answered %T, "+
			"not class indices", m.name, md.name, out))
	}
	labels := make(Labels, len(idx.Data))
	for i, k := range idx.Data {
		if k < 0 || int(k) >= len(m.classes) {
			return nil, newError("RuntimeError", fmt.Sprintf("mojolearn: %s.%s answered class index %d of %d classes",
				m.name, md.name, k, len(m.classes)))
		}
		labels[i] = m.classes[k]
	}
	return labels, nil
}

// queryFlags is mojolearn_member_call's flags: the method's query + 1, 0 for a method without one.
func (md *methodInfo) queryFlags() C.int64_t {
	if md.query >= 0 {
		return C.int64_t(md.query + 1)
	}
	return 0
}

// call runs a method whose output is one row per row of X (predict, transform, predict_proba, ...): the output is
// sized by the core (rows, columns: mojolearn_member_outputs with the call's flags), allocated once here in the
// method's dtype (a classifier's labels: the dtype the core answers) and written by the core; a model fitted on text
// labels predicts class indices, returned as its Labels.
func (m *Model) call(md *methodInfo, x Array, opts []CallOption) (Array, error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	xv, err := viewOf(x)
	if err != nil {
		return nil, err
	}
	weight, keys, values := splitCall(opts)
	wv, err := viewOf(weight)
	if err != nil {
		return nil, err
	}
	family := C.int64_t(m.family)
	state := C.int64_t(m.state.Load())
	// ask, allocate, call: the same flags (the query word and X's steps) for the ask and the call
	flags := md.queryFlags() | xSteps(xv)
	out, dv, err := m.output(md, md.op, flags, xv, 0)
	if err != nil {
		return nil, err
	}
	if len(keys) == 0 {
		err = m.do("call", func() C.int64_t {
			return C.mojolearn_member_call(family, state, C.int64_t(md.op), xv.ptr, C.int64_t(xv.rows),
				C.int64_t(xv.cols), C.int64_t(xv.dtype), nil, 0, 0, 0, wv.ptr, C.int64_t(wv.rows*wv.cols),
				C.int64_t(wv.dtype), dv.ptr, C.int64_t(dv.rows), C.int64_t(dv.cols), C.int64_t(dv.dtype), flags, nil)
		})
	} else {
		err = m.callNamed(md, xv, arrayView{}, wv, keys, values, &dv, md.outVector, flags, nil)
	}
	if err != nil {
		return nil, err
	}
	return m.labelsOf(md, out)
}

// score runs a method whose output is one number (score: accuracy or R^2, weighted by SampleWeight). y is passed
// as the caller holds it: a classifier's labels (numbers, or Labels for a fit on text), a regressor's targets.
func (m *Model) score(md *methodInfo, x, y Array, opts []CallOption) (float64, error) {
	if m == nil {
		return 0, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return 0, err
	}
	xv, err := viewOf(x)
	if err != nil {
		return 0, err
	}
	yv, err := viewOf(y)
	if err != nil {
		return 0, err
	}
	weight, keys, values := splitCall(opts)
	wv, err := viewOf(weight)
	if err != nil {
		return 0, err
	}
	var value C.double
	flags := md.queryFlags() | xSteps(xv)
	if len(keys) == 0 {
		family := C.int64_t(m.family)
		state := C.int64_t(m.state.Load())
		err = m.do("score", func() C.int64_t {
			return C.mojolearn_member_call(family, state, C.int64_t(md.op), xv.ptr, C.int64_t(xv.rows),
				C.int64_t(xv.cols), C.int64_t(xv.dtype), yv.ptr, C.int64_t(yv.rows), C.int64_t(yv.cols),
				C.int64_t(yv.dtype), wv.ptr, C.int64_t(wv.rows*wv.cols), C.int64_t(wv.dtype), nil, 0, 0, 0, flags,
				&value)
		})
	} else {
		err = m.callNamed(md, xv, yv, wv, keys, values, nil, false, flags, &value)
	}
	if err != nil {
		return 0, err
	}
	return float64(value), nil
}

// callNamed is one call with the method's keywords (mojolearn_member_call_named): one output dst (or none, for a
// score), no array block. The caller holds m.mu.
func (m *Model) callNamed(md *methodInfo, xv, yv, wv arrayView, keys []string, values []Value, dv *arrayView,
	vector bool, flags C.int64_t, value *C.double) error {
	p, err := pack(keys, values)
	if err != nil {
		return err
	}
	defer p.free()
	nDst := C.int64_t(0)
	var dsts []unsafe.Pointer
	var ranks, dtypes []C.int64_t
	var shapes []*C.int64_t
	if dv != nil {
		nDst = 1
		extents := []C.int64_t{C.int64_t(dv.rows), C.int64_t(dv.cols)}
		// a vector output ("[n]") is rank 1 only while the core answers one column for it (mojolearn_member_outputs):
		// a multi-target fit widens it to [n, t], which rank 1 would cut to its first n words
		rank := C.int64_t(2)
		if vector && dv.cols == 1 {
			rank = 1
		}
		p.pin.Pin(&extents[0])
		if dv.ptr != nil {
			p.pin.Pin(dv.ptr)
		}
		dsts = []unsafe.Pointer{dv.ptr}
		ranks = []C.int64_t{rank}
		dtypes = []C.int64_t{C.int64_t(dv.dtype)}
		shapes = []*C.int64_t{&extents[0]}
	}
	family := C.int64_t(m.family)
	state := C.int64_t(m.state.Load())
	var result C.int64_t
	err = m.do("call_named", func() C.int64_t {
		var dstsPtr *unsafe.Pointer
		var ranksPtr, dtypesPtr *C.int64_t
		var shapesPtr **C.int64_t
		if nDst > 0 {
			dstsPtr, ranksPtr, dtypesPtr, shapesPtr = &dsts[0], &ranks[0], &dtypes[0], &shapes[0]
		}
		return C.mojolearn_member_call_named(family, state, C.int64_t(md.op), xv.ptr, C.int64_t(xv.rows),
			C.int64_t(xv.cols), C.int64_t(xv.dtype), yv.ptr, C.int64_t(yv.rows), C.int64_t(yv.cols),
			C.int64_t(yv.dtype), wv.ptr, C.int64_t(wv.rows*wv.cols), C.int64_t(wv.dtype), p.n(), p.keysPtr(),
			p.kindsPtr(), p.numbersPtr(), p.integersPtr(), p.textsPtr(), p.tuplesPtr(), p.handlesPtr(), 0, nil,
			nil, nil, nil, nil, nDst, dstsPtr, ranksPtr, shapesPtr, dtypesPtr, flags, value, &result)
	})
	if result != 0 {
		C.mojolearn_result_free(result)
	}
	return err
}

// Attribute returns the fitted attribute of the Python estimator of the same name ("coef_", "classes_", ...) in
// the dtype the core stores it: a scalar as a 1 x 1 Matrix, a vector as a 1 x n Matrix, a text attribute (the
// classes_ of a fit on text labels) as Labels, a bool one as *Bools. The core refuses an unknown name in Python's
// words. The generated accessors (KMeans.ClusterCenters, ...) give the Python type.
func (m *Model) Attribute(name string) (Array, error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	return m.attribute(name)
}

// attribute reads a fitted attribute as stored: sized, then copied once into the Go value the core writes (the
// caller holds m.mu). TEXT: rows 1 x cols bytes (every value with its NUL), split once into Labels; U8: one byte 0
// or 1 per element, written straight into a []bool.
func (m *Model) attribute(name string) (Array, error) {
	cn := C.CString(name)
	defer C.free(unsafe.Pointer(cn))
	state := C.int64_t(m.state.Load())
	var rows, cols, dt C.int64_t
	err := m.do("attribute", func() C.int64_t {
		return C.mojolearn_estimator_attribute(m.cname, state, cn, nil, 0, -1, &rows, &cols, &dt)
	})
	if err != nil {
		return nil, err
	}
	var out Array
	var ptr unsafe.Pointer
	var text []byte
	n := int64(rows) * int64(cols)
	switch DType(dt) {
	case Text:
		text = make([]byte, n)
		if n > 0 {
			ptr = unsafe.Pointer(unsafe.SliceData(text))
		}
	case Boolean:
		b := &Bools{Rows: int(rows), Cols: int(cols), Data: make([]bool, n)}
		if n > 0 {
			ptr = unsafe.Pointer(unsafe.SliceData(b.Data))
		}
		out = b
	default:
		var dv arrayView
		out, dv, err = newMatrixOf(DType(dt), int64(rows), int64(cols))
		if err != nil {
			return nil, err
		}
		ptr = dv.ptr
	}
	if ptr != nil {
		err = m.do("attribute", func() C.int64_t {
			return C.mojolearn_estimator_attribute(m.cname, state, cn, ptr, C.int64_t(n*elemSize(int64(dt))), -1, &rows,
				&cols, &dt)
		})
		if err != nil {
			return nil, err
		}
	}
	if DType(dt) == Text {
		return splitText(text), nil
	}
	return out, nil
}

// attributeAs reads a fitted attribute in dtype T (the generated accessors: the Python attribute's own type; the
// core converts once when it stores another).
func attributeAs[T Number](m *Model, name string) (*Matrix[T], error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	cn := C.CString(name)
	defer C.free(unsafe.Pointer(cn))
	state := C.int64_t(m.state.Load())
	var rows, cols, dt C.int64_t
	err := m.do("attribute", func() C.int64_t {
		return C.mojolearn_estimator_attribute(m.cname, state, cn, nil, 0, -1, &rows, &cols, &dt)
	})
	if err != nil {
		return nil, err
	}
	out := NewMatrix[T](int(rows), int(cols))
	if len(out.Data) == 0 {
		return out, nil
	}
	want := dtypeOf[T]()
	ptr := unsafe.Pointer(&out.Data[0])
	bytes := C.int64_t(int64(len(out.Data)) * elemSize(int64(want)))
	err = m.do("attribute", func() C.int64_t {
		return C.mojolearn_estimator_attribute(m.cname, state, cn, ptr, bytes, C.int64_t(want), &rows, &cols, &dt)
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

// attributeScalar reads a scalar attribute (n_features_in_, inertia_, ...).
func attributeScalar[T Number](m *Model, name string) (T, error) {
	var zero T
	a, err := attributeAs[T](m, name)
	if err != nil {
		return zero, err
	}
	if len(a.Data) != 1 {
		return zero, newError("ValueError", fmt.Sprintf("mojolearn: attribute %s is %d x %d, not one number", name,
			a.Rows, a.Cols))
	}
	return a.Data[0], nil
}

// attributeVector reads a vector attribute (the core answers it as 1 x n).
func attributeVector[T Number](m *Model, name string) ([]T, error) {
	a, err := attributeAs[T](m, name)
	if err != nil {
		return nil, err
	}
	return a.Data, nil
}

// Digest returns the identity digest of the fitted model: 64 lowercase hex digits over its fitted state. In
// identical mode the same fit gives the same digest on the CPU and on every GPU.
func (m *Model) Digest() (string, error) {
	if m == nil {
		return "", nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return "", err
	}
	family := C.int64_t(m.family)
	state := C.int64_t(m.state.Load())
	buf := make([]byte, 80)
	var length C.int64_t
	err := m.do("member_digest", func() C.int64_t {
		return C.mojolearn_member_digest(family, state, (*C.char)(unsafe.Pointer(&buf[0])), C.int64_t(len(buf)),
			&length)
	})
	if err != nil {
		return "", err
	}
	return string(buf[:length]), nil
}

// Param returns scikit-learn's get_params()[key]: the value the model was made with, else the parameter's default,
// as the core answers it (mojolearn_estimator_get_param): an int64, a float64, a bool, a string or nil (None). A
// value of another kind (a tuple, an array, a dict, an estimator) is refused in words: the C call answers its
// element count, not its elements. An unknown key is refused in Python's KeyError words.
func (m *Model) Param(key string) (any, error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	// the text by the text buffer protocol: one call with 64 bytes; only a longer text takes a second call, of
	// exactly its length + 1 bytes
	kind, number, integer, text, length, err := m.paramOnce(key, 64)
	if err != nil && length >= 64 {
		kind, number, integer, text, _, err = m.paramOnce(key, int(length)+1)
	}
	if err != nil {
		return nil, err
	}
	switch kind {
	case C.MOJOLEARN_VALUE_INT:
		return integer, nil
	case C.MOJOLEARN_VALUE_FLOAT:
		return number, nil
	case C.MOJOLEARN_VALUE_BOOL:
		return number != 0, nil
	case C.MOJOLEARN_VALUE_TEXT:
		return text, nil
	case C.MOJOLEARN_VALUE_NONE:
		return nil, nil
	}
	return nil, newError("TypeError", fmt.Sprintf("mojolearn: %s's parameter %s is a value of kind %d, whose "+
		"elements mojolearn_estimator_get_param does not answer (only their count, %d)", m.name, key, kind, integer))
}

// paramOnce is ONE mojolearn_estimator_get_param call with a text buffer of `capacity` bytes (0: NULL, asking the
// length): the value's kind, number and integer, its text and *text_length, which the core ALWAYS writes; a buffer
// too short is refused and nothing is written into it (THE TEXT BUFFER PROTOCOL). The caller holds m.mu.
func (m *Model) paramOnce(key string, capacity int) (kind int64, number float64, integer int64, text string,
	length int64, err error) {
	ckey := C.CString(key)
	defer C.free(unsafe.Pointer(ckey))
	var buf []byte
	if capacity > 0 {
		buf = make([]byte, capacity)
	}
	state := C.int64_t(m.state.Load())
	var ckind, cinteger C.int64_t
	var cnumber C.double
	clength := C.int64_t(-1)
	err = m.do("get_param", func() C.int64_t {
		return C.mojolearn_estimator_get_param(state, ckey, &ckind, &cnumber, &cinteger, bytesPtr(buf),
			C.int64_t(len(buf)), &clength, nil)
	})
	kind, number, integer, length = int64(ckind), float64(cnumber), int64(cinteger), int64(clength)
	if err == nil && ckind == C.MOJOLEARN_VALUE_TEXT && len(buf) > 0 {
		text = string(buf[:clength])
	}
	return kind, number, integer, text, length, err
}

// SavedState is a fitted model's state (Model.Save): every fitted block the core exports and, for a classifier fitted
// on labels, its classes_ as the core stores them (numbers, or the text values each followed by a NUL byte), as plain
// data; and the options the model was made with, as Go values (Options). The generated Restore<Estimator> functions
// make the model again from it with the same library (C API version and schema compared). In this process Options
// are kept as Save took them; the plain fields may be written out and read back in another process, where Options
// are given again (the same options the model was made with: a fitted block is imported into a model made with them)
// before Restore. An estimator given as an option value is that Go model: restore while it is open.
type SavedState struct {
	// Estimator is the Python class name.
	Estimator string
	// ABI and SchemaHash are the C API version and the estimator schema of the library that saved it.
	ABI        int64
	SchemaHash int64
	// Classes is the classifier's class count (0 otherwise).
	Classes int64
	// Blocks are the fitted blocks, in the core's order.
	Blocks []SavedBlock
	// Labels are classes_ as stored (LabelsDType: Float64, Int64 or Text; LabelsCount values), nil for a model not
	// fitted on labels.
	Labels      []byte
	LabelsDType DType
	LabelsCount int64
	// Options are the options the model was made with (Save copies them; set them again after reading the plain
	// fields back in another process).
	Options []Option
}

// SavedBlock is one fitted block of a SavedState: its name in the core, its shape and element type, its bytes (in
// this machine's byte order).
type SavedBlock struct {
	Name  int64
	Rows  int64
	Cols  int64
	DType DType
	Data  []byte
}

// Save exports the fitted model (mojolearn_member_export, every block by index; a classifier fitted on labels also
// its classes_): plain data that outlives the model. Restore it with the generated Restore<Estimator>.
func (m *Model) Save() (*SavedState, error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	family := C.int64_t(m.family)
	state := C.int64_t(m.state.Load())
	var features, outputs, classes, count, name, rows, cols, dt C.int64_t
	err := m.do("member_shape", func() C.int64_t {
		return C.mojolearn_member_shape(family, state, &features, &outputs, &classes)
	})
	if err != nil {
		return nil, err
	}
	err = m.do("export", func() C.int64_t {
		return C.mojolearn_member_export(family, state, 0, C.MOJOLEARN_BLOCK_BY_INDEX, nil, 0, &rows, &cols, &dt, &name,
			&count)
	})
	if err != nil {
		return nil, err
	}
	if count < 1 {
		return nil, newError("RuntimeError", fmt.Sprintf("mojolearn: this %s answered %d fitted blocks", m.name,
			int64(count)))
	}
	saved := &SavedState{Estimator: m.name, ABI: int64(C.mojolearn_core_abi_version()),
		SchemaHash: int64(C.mojolearn_core_schema_hash()), Classes: int64(classes),
		Options: append([]Option(nil), m.opts...)}
	// driver-loop: over the state's fitted blocks (two calls each: size, then copy into its Go bytes)
	for i := C.int64_t(0); i < count; i++ {
		err = m.do("export", func() C.int64_t {
			return C.mojolearn_member_export(family, state, i, C.MOJOLEARN_BLOCK_BY_INDEX, nil, 0, &rows, &cols, &dt,
				&name, nil)
		})
		if err != nil {
			return nil, err
		}
		b := SavedBlock{Name: int64(name), Rows: int64(rows), Cols: int64(cols), DType: DType(dt)}
		b.Data = make([]byte, int64(rows)*int64(cols)*elemSize(int64(dt)))
		if len(b.Data) > 0 {
			ptr := unsafe.Pointer(unsafe.SliceData(b.Data))
			err = m.do("export", func() C.int64_t {
				return C.mojolearn_member_export(family, state, i, C.MOJOLEARN_BLOCK_BY_INDEX, ptr,
					C.int64_t(len(b.Data)), &rows, &cols, &dt, &name, nil)
			})
			if err != nil {
				return nil, err
			}
		}
		saved.Blocks = append(saved.Blocks, b)
	}
	if m.labels {
		// the classes the core keeps beside the blocks (capi/mojolearn_core.h mojolearn_member_labels_restore): read
		// as stored, kept as bytes, handed back as they are
		if err := m.saveLabels(saved); err != nil {
			return nil, err
		}
	}
	return saved, nil
}

// saveLabels keeps classes_ as stored: its bytes, dtype and value count (the caller holds m.mu).
func (m *Model) saveLabels(saved *SavedState) error {
	cn := C.CString("classes_")
	defer C.free(unsafe.Pointer(cn))
	state := C.int64_t(m.state.Load())
	var rows, cols, dt, items C.int64_t
	err := m.do("attribute", func() C.int64_t {
		return C.mojolearn_estimator_attribute(m.cname, state, cn, nil, 0, -1, &rows, &cols, &dt)
	})
	if err != nil {
		return err
	}
	saved.LabelsDType = DType(dt)
	saved.LabelsCount = int64(rows) * int64(cols)
	saved.Labels = make([]byte, saved.LabelsCount*elemSize(int64(dt)))
	if DType(dt) == Text {
		// a TEXT classes_ is rows 1 x cols BYTES; its value count is the list's item count
		err = m.do("attribute_items", func() C.int64_t {
			return C.mojolearn_estimator_attribute_items(m.cname, state, cn, &items)
		})
		if err != nil {
			return err
		}
		saved.LabelsCount = int64(items)
	}
	if len(saved.Labels) == 0 {
		return nil
	}
	ptr := unsafe.Pointer(unsafe.SliceData(saved.Labels))
	return m.do("attribute", func() C.int64_t {
		return C.mojolearn_estimator_attribute(m.cname, state, cn, ptr, C.int64_t(len(saved.Labels)), -1, &rows, &cols,
			&dt)
	})
}

// restoreModel makes the model of a SavedState again: made BY NAME from its options, every block imported (the last
// with MOJOLEARN_IMPORT_DONE and the class count), then its labels handed back (mojolearn_member_labels_restore).
// The generated Restore<Estimator> functions call it.
func restoreModel(estimator string, s *SavedState) (*Model, error) {
	if s == nil {
		return nil, newError("ValueError", "mojolearn: a nil SavedState")
	}
	if s.Estimator != estimator {
		return nil, newError("ValueError", fmt.Sprintf("mojolearn: this state was saved from a %s, not a %s",
			s.Estimator, estimator))
	}
	if err := checkLibrary(); err != nil {
		return nil, err
	}
	abi, hash := int64(C.mojolearn_core_abi_version()), int64(C.mojolearn_core_schema_hash())
	if s.ABI != abi || s.SchemaHash != hash {
		return nil, newError("ValueError", fmt.Sprintf("mojolearn: this %s was saved by a library of C API version %d "+
			"and schema %d; the loaded one has version %d and schema %d", s.Estimator, s.ABI, s.SchemaHash, abi, hash))
	}
	if len(s.Blocks) == 0 {
		return nil, newError("ValueError", "mojolearn: the saved state has no blocks")
	}
	m, err := newModel(estimator, s.Options)
	if err != nil {
		return nil, err
	}
	if err := m.restore(s); err != nil {
		_ = m.Close()
		return nil, err
	}
	return m, nil
}

// restore imports a SavedState's blocks and labels into the new model m.
func (m *Model) restore(s *SavedState) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	family := C.int64_t(m.family)
	state := C.int64_t(m.state.Load())
	last := len(s.Blocks) - 1
	// driver-loop: over the saved blocks (one import each)
	for i, b := range s.Blocks {
		if b.Rows < 0 || b.Cols < 0 || int64(len(b.Data)) != b.Rows*b.Cols*elemSize(int64(b.DType)) {
			return newError("ValueError", fmt.Sprintf("mojolearn: saved block %d does not hold rows x cols elements "+
				"of its dtype", i))
		}
		flags, classes := C.int64_t(0), C.int64_t(0)
		if i == last {
			flags, classes = C.MOJOLEARN_IMPORT_DONE, C.int64_t(s.Classes)
		}
		var ptr unsafe.Pointer
		if len(b.Data) > 0 {
			ptr = unsafe.Pointer(unsafe.SliceData(b.Data))
		}
		err := m.do("import", func() C.int64_t {
			return C.mojolearn_member_import(family, state, C.int64_t(b.Name), flags, ptr, C.int64_t(b.Rows),
				C.int64_t(b.Cols), C.int64_t(b.DType), classes)
		})
		if err != nil {
			return err
		}
	}
	if s.Labels == nil {
		return nil
	}
	if len(s.Labels) == 0 {
		return newError("ValueError", "mojolearn: the saved labels are empty")
	}
	ptr := unsafe.Pointer(unsafe.SliceData(s.Labels))
	err := m.do("labels_restore", func() C.int64_t {
		return C.mojolearn_member_labels_restore(family, state, ptr, C.int64_t(s.LabelsCount), C.int64_t(s.LabelsDType))
	})
	if err != nil {
		return err
	}
	m.labels = true
	m.text = s.LabelsDType == Text
	if m.text {
		m.classes = splitText(s.Labels)
	}
	return nil
}

// coreMethod asks the core for a method of an estimator by name (the tests compare it with the generated data;
// an unknown method is refused in Python's AttributeError words).
func coreMethod(estimator, method string) (*methodInfo, error) {
	if err := checkLibrary(); err != nil {
		return nil, err
	}
	ce := C.CString(estimator)
	defer C.free(unsafe.Pointer(ce))
	cm := C.CString(method)
	defer C.free(unsafe.Pointer(cm))
	var op, fitOutput, inputs, output, dtype, role, query C.int64_t
	err := ccall("estimator_method", func() C.int64_t {
		return C.mojolearn_estimator_method(ce, cm, 0, nil, 0, nil, &op, &fitOutput, &inputs, &output, &dtype, &role,
			&query)
	})
	if err != nil {
		return nil, err
	}
	md := &methodInfo{name: method, op: int64(op), fitOutput: int64(fitOutput), query: int64(query),
		takesY: inputs&C.MOJOLEARN_INPUT_Y != 0, yLabels: inputs&C.MOJOLEARN_INPUT_Y_LABELS != 0}
	return md, nil
}

// ---- the functions ----------------------------------------------------------------------------------------------

// Output is one visible output of a function: a number (Scalar), or an array (Array: a *Matrix[T] for rank 0 to
// 2, a *Tensor[T] above, in the dtype the function gives). Absent: the function gives no such output for these
// arguments.
type Output struct {
	Name   string
	Scalar float64
	Array  Array
	Absent bool
}

// Outputs are a function's visible outputs, in the order the function documents them.
type Outputs []Output

// Get returns the output named name.
func (o Outputs) Get(name string) (Output, bool) {
	for _, x := range o {
		if x.Name == name {
			return x, true
		}
	}
	return Output{}, false
}

// function is one public function of the core: found ONCE by its path (its id, its outputs' names and kinds),
// then called by id.
type function struct {
	path    string
	once    sync.Once
	err     error
	id      C.int64_t
	gilFree bool
	names   []string
	cnames  []*C.char
	kinds   []C.int64_t
	scalars int
}

// rank1or2 is the manifest rank of an array that may be a vector or a matrix ("[n] or [n,k]").
const rank1or2 = C.MOJOLEARN_FUNCTION_RANK_1_OR_2

// fnArray is one array argument of a function: its name, the array (nil: absent) and its manifest rank (0 .. 8, or
// rank1or2).
type fnArray struct {
	name  string
	array Array
	rank  int
}

func (f *function) resolve() error {
	f.once.Do(func() {
		if f.err = checkLibrary(); f.err != nil {
			return
		}
		path := C.CString(f.path)
		defer C.free(unsafe.Pointer(path))
		if f.err = ccall("function_find", func() C.int64_t { return C.mojolearn_function_find(path, &f.id) }); f.err != nil {
			return
		}
		var nParams, nArrays, nOut, devices, modes, flags C.int64_t
		f.err = ccall("function_describe", func() C.int64_t {
			return C.mojolearn_function_describe(f.id, &nParams, &nArrays, &nOut, &devices, &modes, &flags)
		})
		if f.err != nil {
			return
		}
		// its thread word, read once: without MOJOLEARN_GIL_FREE its calls run one at a time (functionLock)
		f.gilFree = flags&C.MOJOLEARN_GIL_FREE != 0
		for k := C.int64_t(0); k < nOut; k++ {
			var kind, dtype, rank C.int64_t
			// the output's name by the text buffer protocol (a name longer than 64 bytes: one more call)
			var name string
			name, f.err = textOut("function_output", 64, func(buf *C.char, capacity C.int64_t, length *C.int64_t) C.int64_t {
				return C.mojolearn_function_output(f.id, k, buf, capacity, length, &kind, &dtype, &rank)
			})
			if f.err != nil {
				return
			}
			f.names = append(f.names, name)
			f.cnames = append(f.cnames, C.CString(name))
			f.kinds = append(f.kinds, kind)
			if kind == C.MOJOLEARN_OUTPUT_KIND_SCALAR {
				f.scalars++
			}
		}
	})
	return f.err
}

// call is ONE CALL of the function: the arrays as the caller holds them (none copied; the core converts a dtype
// or layout it does not take as given, once), the named values, every output whose size is known before the
// call allocated here and written by the core, a data-sized one copied once out of the core's RESULT.
func (f *function) call(arrays []fnArray, opts []Option) (Outputs, error) {
	if err := f.resolve(); err != nil {
		return nil, err
	}
	keys := make([]string, 0, len(opts))
	values := make([]Value, 0, len(opts))
	for _, o := range opts {
		if o.grid != nil {
			return nil, newError("TypeError", fmt.Sprintf("mojolearn: %s takes no ParamGrid", f.path))
		}
		keys = append(keys, o.key)
		values = append(values, o.value)
	}
	p, err := pack(keys, values)
	if err != nil {
		return nil, err
	}
	defer p.free()
	var akeys []*C.char
	var adata []unsafe.Pointer
	var aranks, adtypes []C.int64_t
	var ashapes []*C.int64_t
	for _, a := range arrays {
		v, err := viewOf(a.array)
		if err != nil {
			return nil, err
		}
		if v.absent {
			continue
		}
		extents := v.extents
		if !v.tensor {
			switch {
			case a.rank == 0:
				extents = []C.int64_t{}
			case a.rank == 1 || (a.rank == rank1or2 && v.cols == 1):
				extents = []C.int64_t{C.int64_t(v.rows * v.cols)}
			default:
				extents = []C.int64_t{C.int64_t(v.rows), C.int64_t(v.cols)}
			}
		}
		var shape *C.int64_t
		if len(extents) > 0 {
			p.pin.Pin(&extents[0])
			shape = &extents[0]
		}
		if v.ptr != nil {
			p.pin.Pin(v.ptr)
		}
		akeys = append(akeys, p.cstring(a.name))
		adata = append(adata, v.ptr)
		aranks = append(aranks, C.int64_t(len(extents)))
		ashapes = append(ashapes, shape)
		adtypes = append(adtypes, C.int64_t(v.dtype))
	}
	nOut := len(f.names)
	width := int(C.MOJOLEARN_FUNCTION_RANK_MAX)
	sranks := make([]C.int64_t, nOut+1)
	sdtypes := make([]C.int64_t, nOut+1)
	sshapes := make([]C.int64_t, (nOut+1)*width)
	var akeysPtr **C.char
	var adataPtr *unsafe.Pointer
	var aranksPtr, adtypesPtr *C.int64_t
	var ashapesPtr **C.int64_t
	if len(akeys) > 0 {
		akeysPtr, adataPtr, aranksPtr, adtypesPtr, ashapesPtr = &akeys[0], &adata[0], &aranks[0], &adtypes[0],
			&ashapes[0]
	}
	nArrays := C.int64_t(len(akeys))
	if !f.gilFree {
		functionLock.Lock()
		defer functionLock.Unlock()
	}
	err = ccall("function_outputs", func() C.int64_t {
		return C.mojolearn_function_outputs(f.id, p.n(), p.keysPtr(), p.kindsPtr(), p.numbersPtr(), p.integersPtr(),
			p.textsPtr(), p.tuplesPtr(), p.handlesPtr(), nArrays, akeysPtr, aranksPtr, ashapesPtr, &sranks[0],
			&sshapes[0], &sdtypes[0])
	})
	if err != nil {
		return nil, err
	}
	out := make(Outputs, nOut)
	dsts := make([]unsafe.Pointer, nOut+1)
	dranks := make([]C.int64_t, nOut+1)
	ddtypes := make([]C.int64_t, nOut+1)
	dshapes := make([]*C.int64_t, nOut+1)
	p.pin.Pin(&sshapes[0])
	for k := 0; k < nOut; k++ {
		out[k].Name = f.names[k]
		s := sshapes[k*width : k*width+width]
		if sdtypes[k] < 0 {
			out[k].Absent = true
			continue
		}
		if f.kinds[k] != C.MOJOLEARN_OUTPUT_KIND_ARRAY || (sranks[k] > 0 && s[0] < 0) {
			continue
		}
		var a Array
		var dv arrayView
		if sranks[k] <= 2 {
			rows, cols := int64(1), int64(1)
			if sranks[k] >= 1 {
				rows = int64(s[0])
			}
			if sranks[k] == 2 {
				cols = int64(s[1])
			}
			a, dv, err = newMatrixOf(DType(sdtypes[k]), rows, cols)
		} else {
			extents := make([]int, sranks[k])
			for i := range extents {
				extents[i] = int(s[i])
			}
			a, dv, err = newTensorOf(DType(sdtypes[k]), extents)
		}
		if err != nil {
			return nil, err
		}
		out[k].Array = a
		if dv.ptr != nil {
			p.pin.Pin(dv.ptr)
		}
		dsts[k] = dv.ptr
		dranks[k] = sranks[k]
		ddtypes[k] = sdtypes[k]
		dshapes[k] = &sshapes[k*width]
	}
	scalars := make([]C.double, f.scalars+1)
	var result C.int64_t
	err = ccall("function_call", func() C.int64_t {
		return C.mojolearn_function_call(f.id, p.n(), p.keysPtr(), p.kindsPtr(), p.numbersPtr(), p.integersPtr(),
			p.textsPtr(), p.tuplesPtr(), p.handlesPtr(), nArrays, akeysPtr, adataPtr, aranksPtr, ashapesPtr,
			adtypesPtr, C.int64_t(nOut), &dsts[0], &dranks[0], &dshapes[0], &ddtypes[0], &scalars[0],
			C.int64_t(f.scalars), &result)
	})
	if result != 0 {
		defer C.mojolearn_result_free(result)
	}
	if err != nil {
		return nil, err
	}
	j := 0
	for k := 0; k < nOut; k++ {
		if f.kinds[k] == C.MOJOLEARN_OUTPUT_KIND_SCALAR {
			out[k].Scalar = float64(scalars[j])
			j++
			continue
		}
		if out[k].Absent || out[k].Array != nil || result == 0 {
			continue
		}
		a, err := resultField(result, f.names[k], f.cnames[k])
		if err != nil {
			return nil, err
		}
		out[k].Array = a
	}
	return out, nil
}

// resultField copies field `name` of a RESULT once into a Go array of its dtype (a RESULT read takes no lock).
func resultField(result C.int64_t, name string, cname *C.char) (Array, error) {
	var rank, rows, cols, dt C.int64_t
	shape := make([]C.int64_t, int(C.MOJOLEARN_FUNCTION_RANK_MAX))
	err := ccall("result_shape", func() C.int64_t { return C.mojolearn_result_shape(result, cname, &rank, &shape[0]) })
	if err != nil {
		return nil, err
	}
	err = ccall("result_get", func() C.int64_t {
		return C.mojolearn_result_get(result, cname, nil, 0, -1, &rows, &cols, &dt)
	})
	if err != nil {
		return nil, err
	}
	width := int64(cols)
	if width == 0 {
		width = 1
	}
	var a Array
	var dv arrayView
	if rank <= 2 {
		a, dv, err = newMatrixOf(DType(dt), int64(rows), width)
	} else {
		extents := make([]int, rank)
		for i := range extents {
			extents[i] = int(shape[i])
		}
		a, dv, err = newTensorOf(DType(dt), extents)
	}
	if err != nil {
		return nil, newError("TypeError", fmt.Sprintf("mojolearn: output %s: %s", name, err.(*Error).Text))
	}
	if dv.ptr == nil {
		return a, nil
	}
	bytes := C.int64_t(int64(rows) * width * elemSize(dv.dtype))
	err = ccall("result_get", func() C.int64_t {
		return C.mojolearn_result_get(result, cname, dv.ptr, bytes, -1, &rows, &cols, &dt)
	})
	if err != nil {
		return nil, err
	}
	return a, nil
}

// ---- constants --------------------------------------------------------------------------------------------------

// ConstPair is one (key, value) entry of a constant given as a list of pairs; a nil Key is Python's None.
type ConstPair struct {
	Key   any
	Value any
}

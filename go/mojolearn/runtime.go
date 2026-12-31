// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// THE GO ADAPTER'S RUNTIME (hand-written, generic; lane A-GO, 2026-12-06). Every estimator type, option, method,
// attribute accessor, function wrapper and constant is GENERATED from capi/mojolearn_api.json into
// estimators_generated.go, functions_generated.go and constants_generated.go (python3 tools/ops/gen_adapters.py
// --lang go). This file names no estimator, parameter, default, choice or attribute storage: the core makes each
// model BY NAME from named values (its defaults, checks, refusal texts and stages), fits and calls it by operation,
// and reads its attributes by name (capi/mojolearn_core.h, ABI 11). What stays here is Go's idiom only: Go values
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
//     outlive one. THE ONE EXCEPTION (ABI 11, decision (q), MOJOLEARN_VALUE_LENT): a float64 ARRAY of >= 64 elements
//     (lane LENT's rule: Value.lendable) given to a constructor or SetParams is LENT for the state's life (no copy); the Model pins its buffer
//     with a runtime.Pinner of its own (Go 1.21: C may keep a PINNED Go pointer until it is unpinned) and unpins it
//     when the state is freed or SetParams replaces that value (Model.lent).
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
#if (defined(__APPLE__) && defined(__aarch64__)) || (defined(__linux__) && defined(__x86_64__))
#error "mojolearn: mojolearn_core.h was not found in the MOJOLEARN_* directories (mojolearn_env.sh), in the Homebrew formula (brew install mojolearn/tap/mojolearn) or in /opt/mojolearn (the release's native archive unpacked there). README.md says how (runtime_library.go)."
#else
#error "mojolearn: the Mojolearn library is built for macOS on Apple silicon (darwin/arm64) and Linux on x86-64 (linux/amd64) only, so there is no library to build this package against on this platform (README.md)."
#endif
#endif
#endif
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include "mojolearn_core.h"

// lane fields-form: n bytes of a RESULT field from the address its one read lists (mojolearn_result_read's word 12,
// readable until the RESULT is freed) into dst, a Go buffer of n bytes; the int64 address is turned into a pointer
// here, in C, so Go never makes a pointer from an integer.
static inline void ml_copy_from(void *dst, int64_t src, int64_t n) {
	memcpy(dst, (const void *)(intptr_t)src, (size_t)n);
}
*/
import "C"

import (
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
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
// fitted on them) and one byte 0 or 1 per element (BoolMatrix: a Python bool or bool array attribute).
const (
	Text    DType = C.MOJOLEARN_DTYPE_TEXT
	Boolean DType = C.MOJOLEARN_DTYPE_U8
)

// The element types of ABI 11 (one dtype table, capi/mojolearn_core.h MOJOLEARN_DTYPE_*): raw bytes (Uint8, the
// same code as Boolean: a Matrix[uint8] holds any byte, BoolMatrix 0 or 1), unsigned 32-bit, signed 8-bit, complex
// (complex64: two float32 parts; complex128: two float64), bfloat16 (BFloat16: the raw 16 bits) and datetimes
// (Times: int64 nanoseconds since the Unix epoch).
const (
	Uint8      DType = C.MOJOLEARN_DTYPE_U8
	BF16       DType = C.MOJOLEARN_DTYPE_BF16
	Uint32     DType = C.MOJOLEARN_DTYPE_U32
	Int8       DType = C.MOJOLEARN_DTYPE_I8
	Complex64  DType = C.MOJOLEARN_DTYPE_C64
	Complex128 DType = C.MOJOLEARN_DTYPE_C128
	DatetimeNS DType = C.MOJOLEARN_DTYPE_DATETIME_NS
	// F16 (adapters4, genfix4 G4-4 / genfix5 G5-1, G5-2): a float16 model's outputs, attributes and RESULT fields
	F16 DType = C.MOJOLEARN_DTYPE_F16
	// the integer widths a RESULT may hold (a resample's fields, lane w8-core): Matrix[int16], Matrix[uint16] and
	// Matrix[uint64] (U64: Uint64 names the seed Value)
	Int16  DType = C.MOJOLEARN_DTYPE_I16
	Uint16 DType = C.MOJOLEARN_DTYPE_U16
	U64    DType = C.MOJOLEARN_DTYPE_U64
	// int64 ticks of a unit (MOJOLEARN_DTYPE_DATETIME / _TIMEDELTA, lane w8-core): read as Ticks, its unit word beside them
	Datetime  DType = C.MOJOLEARN_DTYPE_DATETIME
	Timedelta DType = C.MOJOLEARN_DTYPE_TIMEDELTA
)

// Ticks is a RESULT field of dtype Datetime or Timedelta: its int64 ticks (Values, a *Matrix[int64] or a *Tensor[int64]
// shaped as the field) and the core's unit word (low 8 bits numpy's unit number, the bits above the ticks' count of that
// unit: 10 ms ticks are 8 | 10<<8). An output only; given as an input it is refused.
type Ticks struct {
	Values Array
	Kind   DType
	Unit   int64
}

// DType is Datetime or Timedelta.
func (t Ticks) DType() DType { return t.Kind }

// Shape is the ticks' shape.
func (t Ticks) Shape() []int { return t.Values.Shape() }

func (t Ticks) view() (arrayView, error) {
	return arrayView{}, newError("TypeError", "mojolearn: a ticks output is not an array input")
}

// BFloat16 is one bfloat16 element as its raw 16 bits (the high half of the float32 of the same value): Go has no
// bfloat16 arithmetic, so a BF16 array is carried, never computed on, here.
type BFloat16 uint16

// Float16 is one IEEE half-precision element as its raw 16 bits (a float16 Sequential's predictions and parameters):
// Go has no float16 arithmetic, so an F16 array is carried, never computed on, here.
type Float16 uint16

// Number is the element type of a Matrix or a Tensor.
type Number interface {
	float32 | float64 | int32 | int64 | uint8 | uint32 | int8 | complex64 | complex128 | BFloat16 | Float16 | int16 |
		uint16 | uint64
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
	case uint8:
		return Uint8
	case uint32:
		return Uint32
	case int8:
		return Int8
	case complex64:
		return Complex64
	case complex128:
		return Complex128
	case BFloat16:
		return BF16
	case Float16:
		return F16
	case int16:
		return Int16
	case uint16:
		return Uint16
	case uint64:
		return U64
	default:
		return Int64
	}
}

// Matrix is a dense row-major matrix: element (i, j) is Data[i*Cols+j]. A vector is a Matrix of one column made by
// Vector: as a fit's y it is Python's 1-D y, while any other Matrix of one column is an (n, 1) matrix (a fit whose y
// is a vector then ravels it with scikit-learn's DataConversionWarning, MOJOLEARN_LAYOUT_Y_MATRIX).
type Matrix[T Number] struct {
	Rows int
	Cols int
	Data []T
	// vector: made by Vector (rank 1), else rank 2
	vector bool
}

// NewMatrix returns a rows x cols Matrix of zeros.
func NewMatrix[T Number](rows, cols int) *Matrix[T] {
	return &Matrix[T]{Rows: rows, Cols: cols, Data: make([]T, rows*cols)}
}

// Vector returns data as a Matrix of len(data) rows and one column, sharing data: an array of rank 1 (Python's 1-D
// y).
func Vector[T Number](data []T) *Matrix[T] {
	return &Matrix[T]{Rows: len(data), Cols: 1, Data: data, vector: true}
}

// markVector marks m as an array of rank 1 (a RESULT field of rank 1: resultField).
func (m *Matrix[T]) markVector() { m.vector = true }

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

// Array is a *Matrix[T] or a *Tensor[T] of one of the four element types. A nil Array (or a nil *Matrix, *Tensor, ...,
// or a nil Labels) is an absent optional array; a non-nil one that holds no element (a 0-row Matrix, Labels{}) is
// GIVEN and empty, Python's y=[], and the core refuses it as an empty array, never as a missing one.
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
	pins    []unsafe.Pointer
	// rank: an output's rank as the core presents it (mojolearn_member_output_form), 0 for any other view
	rank int64
	// matrix: a dense array of rank 2 (a Matrix not made by Vector, a Tensor of two extents): as a fit's y it carries
	// MOJOLEARN_LAYOUT_Y_MATRIX (yFitWord)
	matrix bool
	// vector: an array of rank 1 (made by Vector or BoolVector): a function array of any rank ("[...]", rankAsGiven)
	// takes it as rank 1, as Python's 1-D array, never as an (n, 1) matrix
	vector bool
}

// yFitWord is y's dtype word for a fit (mojolearn_member_fit, a fit's call_named): MOJOLEARN_LAYOUT_Y_MATRIX or-ed in
// exactly when y is a dense matrix (rank 2, one column included), never for a vector (Vector, Labels, Times), so a fit
// whose y is a vector raises scikit-learn's DataConversionWarning for an (n, 1) y as Python does (ABI 15,
// MOJOLEARN_INPUT_Y_VECTOR). A described y (strided) says its rank itself.
func yFitWord(yv arrayView) C.int64_t {
	if yv.matrix && !yv.absent {
		return C.int64_t(yv.dtype) | C.MOJOLEARN_LAYOUT_Y_MATRIX
	}
	return C.int64_t(yv.dtype)
}

// pinTo pins, for one call, the Go buffers a view's descriptor points at (a sparse matrix's; none for a dense view,
// whose one buffer is a direct argument of the call).
func (v *arrayView) pinTo(p *runtime.Pinner) {
	for _, q := range v.pins {
		p.Pin(q)
	}
}

// pinViews pins the descriptor buffers of every view one call passes (X, y and the weights: any Array may be a CSR).
// A dense view has none: no work.
func pinViews(p *runtime.Pinner, views ...arrayView) {
	for i := range views {
		views[i].pinTo(p)
	}
}

// CSR is a sparse matrix in compressed sparse row form (SciPy's csr_matrix): row i holds the values
// Data[Indptr[i]:Indptr[i+1]] at the columns Indices[Indptr[i]:Indptr[i+1]]; nil Data means every stored value is 1
// (a pattern matrix, an unweighted graph). Canonical promises strictly ascending column indices within each row and
// no duplicates (the core then skips its order scan, never its bounds check). It is passed where X goes, as ONE
// borrowed descriptor (capi/mojolearn_core.h mojolearn_sparse, MOJOLEARN_LAYOUT_SPARSE) over these slices: no copy.
// A method whose X may be sparse takes it (UMAP's fit with metric='precomputed'); elsewhere the core refuses it in
// words.
type CSR struct {
	Rows      int
	Cols      int
	Indptr    []int64
	Indices   []int64
	Data      []float64
	Canonical bool
}

// DType returns Float64 (the element type of Data).
func (s *CSR) DType() DType { return Float64 }

// Shape returns {Rows, Cols}, the logical shape.
func (s *CSR) Shape() []int { return []int{s.Rows, s.Cols} }

// countedSparse is a mojolearn_sparse with MOJOLEARN_SPARSE_COUNTED's three words after it (pointer, index and data
// element counts): fifteen int64 words, contiguous (the twelve-word struct is 8-aligned and holds no padding).
type countedSparse struct {
	d      C.mojolearn_sparse
	counts [3]C.int64_t
}

func (s *CSR) view() (arrayView, error) {
	if s == nil {
		return arrayView{absent: true}, nil
	}
	nnz := len(s.Indices)
	// ABI 15 (MOJOLEARN_SPARSE_COUNTED): the slices' lengths are known, so the descriptor is fifteen words, the three
	// counts after the twelve, and the core refuses a negative shape or a part whose length disagrees with the shape
	// and nnz in words before reading it (src/core/sparse_counts.mojo, src/core/sparse_admit.mojo): Go checks nothing
	counted := &countedSparse{d: C.mojolearn_sparse{layout: C.MOJOLEARN_SPARSE_CSR, rows: C.int64_t(s.Rows),
		cols: C.int64_t(s.Cols), nnz: C.int64_t(nnz), data_dtype: C.MOJOLEARN_DTYPE_F64,
		index_dtype: C.MOJOLEARN_DTYPE_I64, pointer_dtype: C.MOJOLEARN_DTYPE_I64, flags: C.MOJOLEARN_SPARSE_COUNTED},
		counts: [3]C.int64_t{C.int64_t(len(s.Indptr)), C.int64_t(nnz), C.int64_t(len(s.Data))}}
	d := &counted.d
	if s.Canonical {
		d.flags |= C.MOJOLEARN_SPARSE_CANONICAL
	}
	v := arrayView{rows: int64(s.Rows), cols: int64(s.Cols), dtype: C.MOJOLEARN_LAYOUT_SPARSE}
	if len(s.Data) > 0 {
		d.data = unsafe.Pointer(unsafe.SliceData(s.Data))
		v.pins = append(v.pins, d.data)
	}
	if nnz > 0 {
		d.indices = unsafe.Pointer(unsafe.SliceData(s.Indices))
		v.pins = append(v.pins, d.indices)
	}
	d.pointers = unsafe.Pointer(unsafe.SliceData(s.Indptr))
	v.pins = append(v.pins, d.pointers)
	v.ptr = unsafe.Pointer(d)
	return v, nil
}

func (m *Matrix[T]) view() (arrayView, error) {
	if m == nil {
		return arrayView{absent: true}, nil
	}
	if m.Rows < 0 || m.Cols < 0 || len(m.Data) != m.Rows*m.Cols {
		return arrayView{}, newError("ValueError", fmt.Sprintf("mojolearn: a %d x %d Matrix holds %d elements",
			m.Rows, m.Cols, len(m.Data)))
	}
	v := arrayView{rows: int64(m.Rows), cols: int64(m.Cols), dtype: int64(dtypeOf[T]()), matrix: !m.vector,
		vector: m.vector}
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
	v := arrayView{dtype: int64(dtypeOf[T]()), extents: extents, tensor: true, rows: 1, cols: 1,
		matrix: len(t.Extents) == 2}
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
// this package encodes nothing. A nil Labels is not given (an absent y); Labels{} is given and empty (Python's y=[]).
type Labels []string

// DType returns Text.
func (l Labels) DType() DType { return Text }

// Shape returns {len(l), 1}.
func (l Labels) Shape() []int { return []int{len(l), 1} }

// view packs the labels ONCE into one buffer of NUL-ended UTF-8 values, the form the core reads (capi/mojolearn_core.h
// "THE LABELS RULE": a TEXT y of len(l) rows x 1). It is Go memory holding no Go pointer, passed for the one call
// like a number array: the only copy of the labels. It is described with its byte count (the header's "DESCRIBED
// TEXTS"), so the core refuses a label holding a NUL byte (lane w712; deleted: this package's search of every label
// for one and its own words).
func (l Labels) view() (arrayView, error) {
	if l == nil {
		return arrayView{absent: true}, nil
	}
	if len(l) == 0 {
		// Labels{}: given and empty (Python's y=[]: the core refuses it in its words)
		return arrayView{rows: 0, cols: 1, dtype: int64(Text)}, nil
	}
	packed := packText(l)
	data := unsafe.Pointer(unsafe.SliceData(packed))
	d := describe(data, int64(Text), 0, int64(len(l)))
	d.count = C.int64_t(len(packed))
	return arrayView{rows: int64(len(l)), cols: 1, dtype: C.MOJOLEARN_LAYOUT_STRIDED | C.MOJOLEARN_DTYPE_TEXT,
		ptr: unsafe.Pointer(d), pins: []unsafe.Pointer{data}}, nil
}

// LabelMatrix is the text class labels of SEVERAL OUTPUTS, one row per row of x and one column per output: label
// (i, j) is Data[i*Cols+j]. A classifier that takes several outputs (KNeighborsClassifier, RandomForestClassifier, ...)
// takes it as its y and its Predict returns one. The core encodes each output's classes; this package encodes nothing.
type LabelMatrix struct {
	Rows int
	Cols int
	Data []string
}

// DType returns Text.
func (l *LabelMatrix) DType() DType { return Text }

// Shape returns {Rows, Cols}.
func (l *LabelMatrix) Shape() []int { return []int{l.Rows, l.Cols} }

// view packs the labels as Labels' does, row by row, described with their two extents.
func (l *LabelMatrix) view() (arrayView, error) {
	if l == nil {
		return arrayView{absent: true}, nil
	}
	if l.Rows < 0 || l.Cols < 0 || len(l.Data) != l.Rows*l.Cols {
		return arrayView{}, newError("ValueError", fmt.Sprintf("mojolearn: a %d x %d LabelMatrix holds %d labels",
			l.Rows, l.Cols, len(l.Data)))
	}
	rows, cols := int64(l.Rows), int64(l.Cols)
	if len(l.Data) == 0 {
		// given and empty: the core refuses it in its words
		return arrayView{rows: rows, cols: cols, dtype: int64(Text)}, nil
	}
	packed := packText(l.Data)
	data := unsafe.Pointer(unsafe.SliceData(packed))
	d := describe(data, int64(Text), 0, rows, cols)
	d.count = C.int64_t(len(packed))
	return arrayView{rows: rows, cols: cols, dtype: C.MOJOLEARN_LAYOUT_STRIDED | C.MOJOLEARN_DTYPE_TEXT,
		ptr: unsafe.Pointer(d), pins: []unsafe.Pointer{data}}, nil
}

// packText is texts in the TEXT form the core reads: one buffer of NUL-ended UTF-8 values, built in one pass after
// one pass for the size (the only copy). A Go []string holds neither a missing label nor a value of another type, so the core's two marks for them
// (C.MOJOLEARN_TEXT_NA, C.MOJOLEARN_TEXT_MIXED: one leading byte 0xFF / 0xFE, never valid UTF-8) are never sent from
// Go; a string a caller gives that starts with either byte is not valid UTF-8 and reaches the core as given.
func packText(texts []string) []byte {
	size := 0
	for _, s := range texts {
		size += len(s) + 1
	}
	packed := make([]byte, 0, size)
	for _, s := range texts {
		packed = append(append(packed, s...), 0)
	}
	return packed
}

// splitText is the values of a TEXT buffer the core wrote (each followed by a NUL byte), as Labels. A missing text
// (C.MOJOLEARN_TEXT_NA: a missing category of an encoder's column of texts, a cell its InverseTransform names none for)
// stays the one-byte string "\xff", which is no valid UTF-8 and so equals no text.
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

// BoolMatrix is a matrix of booleans (a Python bool or bool array attribute): element (i, j) is Data[i*Cols+j]. The core
// writes one byte 0 or 1 per element straight into Data.
type BoolMatrix struct {
	Rows int
	Cols int
	Data []bool
	// vector: a bool array of rank 1 (BoolVector; Python's 1-D bool array), else rank 2
	vector bool
}

// BoolVector is a bool array of rank 1 (sharing data).
func BoolVector(data []bool) *BoolMatrix {
	return &BoolMatrix{Rows: len(data), Cols: 1, Data: data, vector: true}
}

// DType returns Boolean.
func (b *BoolMatrix) DType() DType { return Boolean }

// Shape returns {Rows, Cols}.
func (b *BoolMatrix) Shape() []int { return []int{b.Rows, b.Cols} }

// view DESCRIBES the bools (ABI 14, lane adapters2; WIRE_MOVE_CONTRACT.md A5: MOJOLEARN_DTYPE_BOOL is THE form of a
// bool array): one mojolearn_strided over Data (one byte per element, 0 false), MOJOLEARN_LAYOUT_STRIDED; the core
// reads it as it is. Nothing copied.
func (b *BoolMatrix) view() (arrayView, error) {
	if b == nil {
		return arrayView{absent: true}, nil
	}
	if b.Rows < 0 || b.Cols < 0 || len(b.Data) != b.Rows*b.Cols {
		return arrayView{}, newError("ValueError", fmt.Sprintf("mojolearn: a %d x %d BoolMatrix holds %d elements",
			b.Rows, b.Cols, len(b.Data)))
	}
	var data unsafe.Pointer
	if len(b.Data) > 0 {
		data = unsafe.Pointer(unsafe.SliceData(b.Data))
	}
	extents := []int64{int64(b.Rows), int64(b.Cols)}
	if b.vector {
		extents = extents[:1]
	}
	d := describe(data, C.MOJOLEARN_DTYPE_BOOL, 0, extents...)
	v := arrayView{rows: int64(b.Rows), cols: int64(b.Cols), dtype: C.MOJOLEARN_LAYOUT_STRIDED, vector: b.vector}
	if data != nil {
		v.pins = append(v.pins, data)
	}
	v.ptr = unsafe.Pointer(d)
	return v, nil
}

// Times is a column of datetimes (an X or y of dtype "given": Prophet's ds): converted ONCE, by NewTimes, into int64
// nanoseconds since the Unix epoch, passed as MOJOLEARN_DTYPE_DATETIME_NS (rows x 1). An int64 Matrix is never read as
// nanoseconds: datetimes go only through Times.
type Times struct {
	ns []int64
}

// NewTimes converts t once into the nanoseconds the core reads (one pass; the only copy).
func NewTimes(t []time.Time) *Times {
	ns := make([]int64, len(t))
	for i, v := range t {
		ns[i] = v.UnixNano()
	}
	return &Times{ns: ns}
}

// DType returns DatetimeNS.
func (t *Times) DType() DType { return DatetimeNS }

// Shape returns {len, 1}.
func (t *Times) Shape() []int { return []int{len(t.ns), 1} }

// Nanoseconds returns the nanoseconds since the Unix epoch, shared with t.
func (t *Times) Nanoseconds() []int64 { return t.ns }

func (t *Times) view() (arrayView, error) {
	if t == nil {
		return arrayView{absent: true}, nil
	}
	v := arrayView{rows: int64(len(t.ns)), cols: 1, dtype: int64(DatetimeNS)}
	if len(t.ns) > 0 {
		v.ptr = unsafe.Pointer(unsafe.SliceData(t.ns))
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

// emptyGiven is the non-NULL pointer of an array that is GIVEN and holds no element (a package variable: never moved,
// never written through, since a 0-element array is never read).
var emptyGiven [8]byte

// givenViewOf is the view of an array the C call may take as absent (X, y, the sample weights, a construction's or a
// method's array block, a function's arrays: capi/mojolearn_core.h "NULL = an absent optional array"): a nil Array is
// NULL (not given); one that is given and empty (a 0-row Matrix, Labels{}, an empty slice) is a non-NULL pointer with
// no element, so the core refuses it as the empty array it is in Python's words (ABI 11 decision (o): y=[]; lane
// doors-meta D6: a given empty sample_weight, scikit-learn's check_sample_weight), never as a missing one (was: only y
// and the weights; an empty X, block or function array went as NULL and was taken as absent). One rule with the C++
// adapter's Input::block_data. A destination (out=) keeps viewOf.
func givenViewOf(a Array) (arrayView, error) {
	v, err := viewOf(a)
	if err == nil && !v.absent && v.ptr == nil {
		v.ptr = unsafe.Pointer(&emptyGiven[0])
	}
	return v, err
}

// newMatrixOf allocates the rows x cols Matrix of dtype dt the core writes (an output, an attribute, a result).
func newMatrixOf(dt DType, rows, cols int64) (Array, arrayView, error) {
	var a Array
	r, c := int(rows), int(cols)
	switch dt {
	case Float32:
		a = NewMatrix[float32](r, c)
	case Float64:
		a = NewMatrix[float64](r, c)
	case Int32:
		a = NewMatrix[int32](r, c)
	case Int64, DatetimeNS, Datetime, Timedelta:
		// a datetime output is its int64 nanoseconds (the caller makes time.Time of them with time.Unix(0, ns)); a
		// Datetime / Timedelta field its int64 ticks (wrapped as Ticks with its unit word by resultRead.fieldAt)
		a = NewMatrix[int64](r, c)
	case Int16:
		a = NewMatrix[int16](r, c)
	case Uint16:
		a = NewMatrix[uint16](r, c)
	case U64:
		a = NewMatrix[uint64](r, c)
	case Uint8, DType(C.MOJOLEARN_DTYPE_BOOL):
		// (lane doors-data D1: predict of a fit on BoolMatrix answers the labels' bool dtype: one byte 0 / 1, as BoolMatrix)
		a = NewMatrix[uint8](r, c)
	case Uint32:
		a = NewMatrix[uint32](r, c)
	case Int8:
		a = NewMatrix[int8](r, c)
	case Complex64:
		a = NewMatrix[complex64](r, c)
	case Complex128:
		a = NewMatrix[complex128](r, c)
	case BF16:
		a = NewMatrix[BFloat16](r, c)
	case F16:
		a = NewMatrix[Float16](r, c)
	default:
		return nil, arrayView{}, newError("TypeError", fmt.Sprintf(
			"mojolearn: an output of dtype %d has no Go matrix type in this runtime (a text is read as Labels; a "+
				"state handle, MOJOLEARN_DTYPE_ESTIMATOR, is not served as a function output yet)", int64(dt)))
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
	case Int64, DatetimeNS, Datetime, Timedelta:
		a = &Tensor[int64]{Extents: extents, Data: make([]int64, count)}
	case Int16:
		a = &Tensor[int16]{Extents: extents, Data: make([]int16, count)}
	case Uint16:
		a = &Tensor[uint16]{Extents: extents, Data: make([]uint16, count)}
	case U64:
		a = &Tensor[uint64]{Extents: extents, Data: make([]uint64, count)}
	case Uint8, DType(C.MOJOLEARN_DTYPE_BOOL):
		// (lane adopt-go-cpp: a rank-0 BOOL field, get_params' bool, is its one byte 0 / 1, as newMatrixOf's)
		a = &Tensor[uint8]{Extents: extents, Data: make([]uint8, count)}
	case Uint32:
		a = &Tensor[uint32]{Extents: extents, Data: make([]uint32, count)}
	case Int8:
		a = &Tensor[int8]{Extents: extents, Data: make([]int8, count)}
	case Complex64:
		a = &Tensor[complex64]{Extents: extents, Data: make([]complex64, count)}
	case Complex128:
		a = &Tensor[complex128]{Extents: extents, Data: make([]complex128, count)}
	case BF16:
		a = &Tensor[BFloat16]{Extents: extents, Data: make([]BFloat16, count)}
	case F16:
		a = &Tensor[Float16]{Extents: extents, Data: make([]Float16, count)}
	default:
		return nil, arrayView{}, newError("TypeError", fmt.Sprintf(
			"mojolearn: an output of dtype %d has no Go tensor type in this runtime (a text is read as Labels; a "+
				"state handle is not served as a function output yet)", int64(dt)))
	}
	v, err := a.view()
	return a, v, err
}

func elemSize(dt int64) int64 {
	switch dt {
	case int64(Float64), int64(Int64), int64(Complex64), int64(DatetimeNS), C.MOJOLEARN_DTYPE_U64,
		C.MOJOLEARN_DTYPE_ESTIMATOR, C.MOJOLEARN_DTYPE_DATETIME, C.MOJOLEARN_DTYPE_TIMEDELTA:
		return 8
	case int64(Complex128):
		return 16
	case int64(Text), int64(Boolean), int64(Int8), C.MOJOLEARN_DTYPE_BOOL:
		return 1
	case C.MOJOLEARN_DTYPE_F16, C.MOJOLEARN_DTYPE_BF16, C.MOJOLEARN_DTYPE_I16, C.MOJOLEARN_DTYPE_U16:
		return 2
	}
	// float32, int32, uint32 and the core's 4-byte logical MOJOLEARN_DTYPE_BOOL32 (thin4-core D2)
	return 4
}

// ---- errors ---------------------------------------------------------------------------------------------------

// Error is a refusal: the core's full text (the same words the Python package raises) and its Kind, the Python
// class word that starts the text ("ValueError", "TypeError", "AttributeError", ...; "" when the text starts with
// none). This package's own refusals (a closed model, a Matrix whose Data does not match its shape) use the same
// form. Fields are the named values a refusal carries besides its message (core/refusal_fields.mojo: its trailing
// lines "\n@<name>: <value>", taken off Text): an import refusal's "source", the path it was given (Python's
// UnsupportedModel.source); nil when it has none.
type Error struct {
	Kind   string
	Text   string
	Fields map[string]string
	// Problems are the constructs an import refused (Python's UnsupportedModel.problems), in graph order: one
	// "problem" field line each (lane core10 M2: "<name>\t<op>\t<why>"); nil for any other refusal.
	Problems []Problem
	// Warnings are what a refused function had warned of before its refusal (CrossValScore's fits), in the order
	// Python raises them; nil for any other refusal (a refused fit's are its model's: Model.Warnings).
	Warnings []Warning
}

// Problem is one construct an import refused: its name, its op ("" for a value) and why.
type Problem struct {
	Name, Op, Why string
}

// Error returns the full text (without its field lines).
func (e *Error) Error() string { return e.Text }

// Field is the value of the refusal's field name ("source"), "" when it has none.
func (e *Error) Field(name string) string { return e.Fields[name] }

// Code is what the refusal is, for a program: the core's stable identifier ("INVALID_ARGUMENT", "NOT_FITTED", ...).
// Field("operation"), Field("argument"), Field("reason"), Field("supported") and Field("see") say more, "" where the
// refusal states none.
func (e *Error) Code() string {
	if own := e.Fields["error"]; own != "" {
		return own
	}
	return errorWord(e.Kind)
}

// (Deleted, lane adopt-go-cpp, core-forms B8: splitFields and kindOf, this runtime's parse of a refusal text into its
// class word, its "@<name>: <value>" field lines and its "@problem" lines: the core answers them,
// mojolearn_core_last_error_result, read by lastError. Proof: grep -n 'splitFields\|kindOf(' go/mojolearn: no runtime
// caller left; their unit tests in runtime_test.go went with them, conformance_test.go's want-kind reads the case's
// own text.)

func newError(kind, text string) *Error {
	return &Error{Kind: kind, Text: kind + ": " + text}
}

// lastError is THIS THREAD'S LAST REFUSAL AS THE CORE ANSWERS IT (lane adopt-go-cpp, core-forms B8:
// mojolearn_core_last_error_result): Kind its "kind" (the class word; "Error" when the text names none), Text its
// "message" (the text before its field lines), Fields its other public fields (one per "@<name>: <value>" line) and
// Problems its "problems" list of (name, op, why) tuples, read by their dotted paths "problems.<k>.<j>". Nothing of the
// text is parsed here. The caller is locked to the thread that made the call. Refusal path only: every read is a plain
// C call, and a refused read leaves its part empty (never a second lastError).
func lastError(what string, rc int64) *Error {
	var result C.int64_t
	if C.mojolearn_core_last_error_result(&result) != 0 || result == 0 {
		return &Error{Text: fmt.Sprintf("mojolearn core: %s failed (code %d) with no error text", what, rc)}
	}
	defer C.mojolearn_result_free(result)
	// (lane fields-form: the refusal's ONE read, raw (no refusal read of its own), every part copied from it; was a
	// count call, two name calls per field and two calls per text part. A refused read leaves the parts empty)
	read, rrc := readResultRaw(result)
	if rrc != 0 {
		return &Error{Text: fmt.Sprintf("mojolearn core: %s failed (code %d) and its refusal could not be read", what, rc)}
	}
	e := &Error{Kind: read.text("kind"), Text: read.text("message")}
	for i := 0; i < read.count(); i++ { // small-loop(a refusal's few fields)
		name := read.names[i]
		switch {
		case name == "" || name == "kind" || name == "message" || name == "text" || name[0] == '@':
		case strings.HasPrefix(name, "problems."):
			// "problems.<k>.<j>": problem k's name (j 0), op (1, "" for a value: MOJOLEARN_DTYPE_NONE) and why (2)
			ks, js, _ := strings.Cut(name[len("problems."):], ".")
			k, kerr := strconv.Atoi(ks)
			j, jerr := strconv.Atoi(js)
			if kerr != nil || jerr != nil || k < 0 || j < 0 || j > 2 {
				continue
			}
			for len(e.Problems) <= k { // small-loop(the refusal's problems)
				e.Problems = append(e.Problems, Problem{})
			}
			v := read.text(name)
			switch j {
			case 0:
				e.Problems[k].Name = v
			case 1:
				e.Problems[k].Op = v
			default:
				e.Problems[k].Why = v
			}
		default:
			if e.Fields == nil {
				e.Fields = map[string]string{}
			}
			e.Fields[name] = read.text(name)
		}
	}
	return e
}

// (Deleted, lane fields-form: resultText, a TEXT field by a sizing and a copy call (a malloc and a free of its name
// each read); every caller reads resultRead.text from its RESULT's one read.)

// (Deleted, lane fields-form: refusalText, lastError's text buffer reader of a refusal's field names; the names come
// from the refusal's one read, readResultRaw.)

// ccall runs one C call that may refuse and, when it does, reads its text, both on one OS thread.
func ccall(what string, f func() C.int64_t) error {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if rc := f(); rc != 0 {
		return lastError(what, int64(rc))
	}
	return nil
}

// THE RESIDENT SCOPE (doors-device-audit). The library keeps a resident scope PER OS THREAD (resident_open /
// resident_close, core/resident_scope.mojo), and a goroutine may move between OS threads between two cgo calls, so a
// scope opened by the generated ResidentOpen would silently stop applying (or be refused at its close) after a move.
// WithResident is the block form: it locks the goroutine to its OS thread for the whole block, opens the scope,
// runs body, and closes the scope on every path. Every call of the block must run on that goroutine.
var fnResidentOpenBlock = &function{path: "resident_open"}
var fnResidentCloseBlock = &function{path: "resident_close"}

// residentHandle reads the scope handle resident_open answers (JSON text of an integer).
func residentHandle(out Outputs) (int64, error) {
	o, ok := out.Get("value")
	if !ok {
		return 0, fmt.Errorf("mojolearn: resident_open gave no handle")
	}
	m, ok := o.Array.(*Matrix[uint8])
	if !ok {
		return 0, fmt.Errorf("mojolearn: resident_open's handle is not text")
	}
	return strconv.ParseInt(strings.TrimSpace(string(m.Data)), 10, 64)
}

// WithResident runs body inside a resident scope of this goroutine's OS thread (minWords: the floor in 4-byte
// elements; 65536 is the library's default): the large inputs of the block's GPU calls are uploaded once and read on
// the device by every later call of the block. Do not write into an array passed inside the block until it returns.
// The goroutine is locked to its OS thread for the block, as the library's per-thread scope requires.
func WithResident(minWords int64, body func() error) (err error) {
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	out, err := fnResidentOpenBlock.call(nil, []Option{With("min_words", Int(minWords))})
	if err != nil {
		return err
	}
	handle, err := residentHandle(out)
	if err != nil {
		return err
	}
	defer func() {
		_, cerr := fnResidentCloseBlock.call(nil, []Option{With("scope", Int(handle))})
		if err == nil {
			err = cerr
		}
	}()
	return body()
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
// one OS thread. An entry that truncates instead of refusing (mojolearn_result_name, as mojolearn_estimator_name) and
// answers a length that does not fit gets the same second call.
func textOut(what string, first int, call func(*C.char, C.int64_t, *C.int64_t) C.int64_t) (string, error) {
	b, _, err := answerBytes(what, first, call, nil)
	return string(b), err
}

// answerBytes is THE ONE READER OF THE TEXT BUFFER PROTOCOL (textOut's, as bytes; lane thin9-g1: the two warning
// loops and the two saves, a model file and a state blob, read through it too). `stop` (nil: never), read after the
// first call when it succeeded, ends the read with no bytes and ok false (a notice past the end).
func answerBytes(what string, first int, call func(*C.char, C.int64_t, *C.int64_t) C.int64_t,
	stop func() bool) (out []byte, ok bool, err error) {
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
		return nil, false, lastError(what, int64(rc))
	}
	if rc == 0 && stop != nil && stop() {
		return nil, false, nil
	}
	if rc == 0 && len(buf) > 0 && length >= 0 && int64(length) < int64(len(buf)) {
		return buf[:length], true, nil
	}
	if length < 0 {
		return nil, false, newError("RuntimeError", fmt.Sprintf("mojolearn: %s answered no text length", what))
	}
	buf = make([]byte, int(length)+1)
	if rc := call(bytesPtr(buf), C.int64_t(len(buf)), &length); rc != 0 {
		return nil, false, lastError(what, int64(rc))
	}
	return buf[:length], true, nil
}

// readWarnings is THE ONE WARNING READER (lane thin9-g1: the RESULT's and the fitted state's loops merged): notice 0,
// 1, ... by notice(i, buf, cap, &length, &category) (the text buffer protocol per notice: answerBytes), count of them
// (-1: until *category answers -1), in the order Python raises them.
func readWarnings(what string, count C.int64_t,
	notice func(C.int64_t, *C.char, C.int64_t, *C.int64_t, *C.int64_t) C.int64_t) ([]Warning, error) {
	var out []Warning
	for i := C.int64_t(0); count < 0 || i < count; i++ { // driver-loop: over the call's notices (a few)
		category := C.int64_t(-1)
		text, ok, err := answerBytes(what, 0, func(buf *C.char, size C.int64_t, length *C.int64_t) C.int64_t {
			return notice(i, buf, size, length, &category)
		}, func() bool { return category < 0 })
		if err != nil {
			return nil, err
		}
		if !ok {
			break
		}
		out = append(out, Warning{Category: categoryName(int64(category)), Text: string(text)})
	}
	return out, nil
}

// ---- the library --------------------------------------------------------------------------------------------

var (
	libOnce sync.Once
	libErr  error
)

// runtimeABI is the C API version this runtime is written against (ABI 17, lanes w683, w687, w691: the direct DLPack
// form, a run's outputs as RESULT fields on the device, the sizing call given the arrays' addresses; ABI 16, lane w663:
// MOJOLEARN_VALUE_TEXT_COLUMN, the form Texts sends; ABI 15, lane forms-a: FOLD_PAIRS, the lent float32
// view, mojolearn_estimator_get_param_times, mojolearn_estimator_attribute_shape_n; ABI 12: mojolearn_verify_*; ABI
// 11: mojolearn_estimator_class, the LENT flag, the dtypes of one table, MOJOLEARN_OP_NAMES); a library, header or
// generated file of another is refused.
const runtimeABI = 17

// The generated wrappers' ABI equals the runtime's, checked by the compiler (an array of negative length does not
// compile), so checkLibrary compares the library with one number.
var _ [abiVersion - runtimeABI]struct{}
var _ [runtimeABI - abiVersion]struct{}

// checkLibrary refuses, once per process, a library of another C API version or another estimator schema than
// this runtime, the header this package was built against and the manifest its wrappers were generated from.
func checkLibrary() error {
	libOnce.Do(func() {
		abi := int64(C.mojolearn_core_abi_version())
		if headerABI := int64(C.MOJOLEARN_CORE_ABI_VERSION); abi != runtimeABI || abi != headerABI {
			libErr = newError("ImportError", fmt.Sprintf("mojolearn: libmojolearn_core has C API version %d, but "+
				"this runtime is written for version %d, built against the header of version %d and generated for "+
				"version %d: rebuild it against the library it loads", abi, runtimeABI,
				int64(C.MOJOLEARN_CORE_ABI_VERSION), abiVersion))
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

// THE LOCKS (capi/mojolearn_core.h "THREADS"). The ONE PROCESS-WIDE LOCK is the core's (wave 6 decision 5,
// core/process_lock.mojo): the core takes it itself for every call naming a state of a kind without
// MOJOLEARN_GIL_FREE, every function call, every load and the verify; this package takes none and decides nothing
// about it. (Deleted, lane g1-size2: adapterLock, lockFor, Model.lock, function.gilFree and their sites.) What stays
// here is the caller's side: one state is used from one thread at a time (Model.mu, held for every call that names
// the model's state); a nested estimator given to a construction is read during that call (Nested's doc), and a
// Model is not closed while another goroutine still calls it (Close waits for Model.mu; the finalizer runs only on an
// unreachable Model).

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
	if word, ok := vendorWords[int64(vendor)]; ok { // (the manifest's vendor_codes; was a fixed switch here)
		col.Vendor = word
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
	ints    []int64
	texts   []string
	bytes   []byte // MOJOLEARN_VALUE_BYTES (ABI 13): the items back to back, their lengths in ints (runtime_admit.go)
	// list / dictKeys: a NESTED value (ValueList, ValueDict; ABI 14 MOJOLEARN_VALUE_TREE): its items, and a dict's keys
	list     []Value
	dictKeys []string
	// node: lane adapters-thin (row 6): a TREE leaf's node kind (MOJOLEARN_TREE_BYTES / _BIGINT / _OTHER / _ARRAY; its
	// text in text, an ARRAY node's item index in integer)
	node int64
	// f32: lane forms-a (ABI 15, runtime_forms.go Float32Value): a float32 array DESCRIBED (ARRAY | STRIDED) over the
	// caller's slice, f32Rows x f32Cols; lent on a construction (the NN blocks' in-place state)
	f32              []float32
	f32Rows, f32Cols int
	// bools: lane wiring-rows (ABI 15, BoolMatrix): an INTEGERS value whose 0 / 1 elements are a boolean mask; its kind word
	// carries MOJOLEARN_VALUE_BOOLS (TotalCountNormalizer's columns tells a mask from indices by it)
	bools bool
	// shape / shaped / shapedDtype: lane w560-array-params (runtime_forms.go ArrayOf): an array of any shape and element
	// type DESCRIBED over the caller's slice (its first element at shaped); nil shape for every other value
	shape       []int64
	shaped      unsafe.Pointer
	shapedDtype int64
}

// the kinds of a nested value before it is laid out as ONE TREE value (pack): never sent as they are
const (
	treeListKind = -100
	treeDictKind = -101
	// lane adapters-thin (row 6): ONE TREE of the one value in list[0] (a leaf sent as a tree: digest's structure), a
	// leaf node of kind `node`, and a record (its class in text, its fields as a dict's keys and values)
	treeRootKind   = -102
	treeLeafKind   = -103
	treeRecordKind = -104
	treeTupleKind  = -105 // lane thin3-g1: a tuple of values of any kind (ValueTuple)
)

// treeLeaf is a TREE leaf node of kind `node` (lane adapters-thin, row 6: digest's bytes raw with their count + 1 in
// `index` (thin4-g1; the core writes the hex), a wider
// int's digits, another value's type name; an ARRAY node's item index in `index`).
func treeLeaf(node int64, text string, index int64) Value {
	return Value{kind: treeLeafKind, node: node, text: text, integer: index}
}

// ValueList is a list of values (Python's list: a grid's candidates, a list of dicts), sent as ONE nested value
// (ABI 14, MOJOLEARN_VALUE_TREE): the core reads it (a grid's checks, a JSON-text parameter's text).
func ValueList(items ...Value) Value {
	return Value{kind: treeListKind, list: items}
}

// IntegerLists is a list of lists of whole numbers (Python's list of lists of int: a tokenizer's decode_batch id
// sequences, each its own length), sent as ONE nested value, a TREE list of lists of INT leaves, every id exact.
func IntegerLists(v ...[]int64) Value {
	rows := make([]Value, len(v))
	for i, row := range v { // small-loop(the lists of one parameter value, once per call)
		leaves := make([]Value, len(row))
		for j, x := range row { // small-loop(the ids of one list)
			leaves[j] = Int(x)
		}
		rows[i] = ValueList(leaves...)
	}
	return ValueList(rows...)
}

// ValueTuple is a tuple of values of any kind (Python's tuple: a (host, port) pair, a digest's tuple), sent as ONE
// nested value (MOJOLEARN_TREE_TUPLE; lane thin3-g1: Numbers is a tuple of numbers only, and Go has no tuple type, so
// a []any goes as a list).
func ValueTuple(items ...Value) Value {
	return Value{kind: treeTupleKind, list: items}
}

// ValueDict is a dict of text keys and values of any kind (Python's dict: one dict of a param_grid, a settings dict),
// in this order, sent as ONE nested value (ABI 14, MOJOLEARN_VALUE_TREE).
func ValueDict(keys []string, values []Value) Value {
	return Value{kind: treeDictKind, dictKeys: keys, list: values}
}

// treeData is a nested value laid out as the core reads a TREE value (capi/mojolearn_core.h MOJOLEARN_VALUE_TREE):
// pre-order nodes, two int64 words each (kind | child count << 8; an INT's exact value or an ESTIMATOR's handle), one
// double each (a FLOAT's / BOOL's value) and one NUL-ended text each (a TEXT's). Layout only: one walk of the value.
type treeData struct {
	words  []C.int64_t
	nums   []C.double
	texts  []byte
	models []*Model
}

func (t *treeData) node(v Value) error {
	if v.kind == treeRootKind {
		// (one TREE of one value: the value's own node is the root)
		if len(v.list) != 1 {
			return newError("ValueError", "mojolearn: a tree root holds one value")
		}
		return t.node(v.list[0])
	}
	// this node's words, number and text first (PRE-ORDER, every part: lane adapters-thin fixed the text, which was
	// written after a container's children), then its children
	kind, count, exact, number, text := C.int64_t(v.kind), 0, C.int64_t(0), C.double(0), ""
	switch v.kind {
	case C.MOJOLEARN_VALUE_INT:
		exact, number = C.int64_t(v.integer), C.double(v.integer)
	case C.MOJOLEARN_VALUE_INT | C.MOJOLEARN_VALUE_UNTYPED:
		// an integer outside int64 (Uint64 from 2**63): a BIGINT node of its spelling, the header's one form
		kind, text = C.MOJOLEARN_TREE_BIGINT, v.text
	case C.MOJOLEARN_VALUE_FLOAT, C.MOJOLEARN_VALUE_BOOL:
		number = C.double(v.number)
	case C.MOJOLEARN_VALUE_TEXT:
		// thin2-g1 (capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH"): word 2 = its UTF-8 byte length + 1, so the
		// core reads it whole (a NUL byte inside kept); the NUL written after it below still ends it
		text, exact = v.text, C.int64_t(len(v.text)+1)
	case C.MOJOLEARN_VALUE_NONE:
	case C.MOJOLEARN_VALUE_ESTIMATOR:
		h, err := v.model.handle()
		if err != nil {
			return err
		}
		exact = C.int64_t(h)
		t.models = append(t.models, v.model)
	case C.MOJOLEARN_VALUE_NUMBERS:
		kind, count = C.MOJOLEARN_TREE_TUPLE, len(v.tuple)
	case treeListKind:
		kind, count = C.MOJOLEARN_TREE_LIST, len(v.list)
	case treeTupleKind:
		kind, count = C.MOJOLEARN_TREE_TUPLE, len(v.list)
	case treeLeafKind:
		kind, exact, text = C.int64_t(v.node), C.int64_t(v.integer), v.text
	case treeDictKind, treeRecordKind:
		if len(v.dictKeys) != len(v.list) {
			return newError("ValueError", fmt.Sprintf("mojolearn: a ValueDict of %d keys and %d values",
				len(v.dictKeys), len(v.list)))
		}
		kind, count = C.MOJOLEARN_TREE_DICT, len(v.list)
		if v.kind == treeRecordKind {
			kind, text = C.MOJOLEARN_TREE_RECORD, v.text
		}
	default:
		return newError("TypeError", fmt.Sprintf("mojolearn: a value of kind %d is not taken inside a nested value",
			v.kind))
	}
	// a TEXT leaf and a BYTES leaf travel with their length (above; thin4-g1: bytes raw); every other node's text is
	// NUL-ended, so a NUL there is refused
	if v.kind != C.MOJOLEARN_VALUE_TEXT && kind != C.MOJOLEARN_TREE_BYTES && strings.IndexByte(text, 0) >= 0 {
		return newError("ValueError", "mojolearn: a text inside a nested value holds a NUL byte")
	}
	t.words = append(t.words, kind|C.int64_t(count)<<8, exact)
	t.nums = append(t.nums, number)
	t.texts = append(append(t.texts, text...), 0)
	switch v.kind {
	case C.MOJOLEARN_VALUE_NUMBERS:
		for _, x := range v.tuple { // small-loop(a tuple's few numbers)
			if err := t.node(Float(x)); err != nil {
				return err
			}
		}
	case treeListKind, treeTupleKind:
		for _, x := range v.list {
			if err := t.node(x); err != nil {
				return err
			}
		}
	case treeDictKind, treeRecordKind:
		for i, x := range v.list {
			if err := t.node(Str(v.dictKeys[i])); err != nil {
				return err
			}
			if err := t.node(x); err != nil {
				return err
			}
		}
	}
	return nil
}

// Integers is an exact list of whole numbers (Python's list of int: naive Bayes classes above 2**53, a GBDT's index
// lists): MOJOLEARN_VALUE_INTEGERS, read during the call that takes the value, not copied.
func Integers(v ...int64) Value {
	return Value{kind: C.MOJOLEARN_VALUE_INTEGERS, integer: int64(len(v)), ints: v}
}

// Bools is a boolean mask (Python's NumPy bool array or list of bools): MOJOLEARN_VALUE_INTEGERS marked
// MOJOLEARN_VALUE_BOOLS, so a parameter that takes a mask or indices (TotalCountNormalizer's columns) reads a mask. The
// slice is described as it is (one byte a bool, MOJOLEARN_DTYPE_BOOL), read during the call that takes the value, not
// copied (lane w712, deleted: each bool made an int64 here).
func Bools(v ...bool) Value {
	b := Value{kind: valueShapedIntsKind, integer: int64(len(v)), shape: []int64{int64(len(v))},
		shapedDtype: C.MOJOLEARN_DTYPE_BOOL, bools: true}
	if len(v) > 0 {
		b.shaped = unsafe.Pointer(unsafe.SliceData(v))
	}
	return b
}

// IntegerMatrix is an exact matrix of whole numbers (MOJOLEARN_VALUE_INTEGERS of m.Cols columns), read during the
// call, not copied.
func IntegerMatrix(m *Matrix[int64]) Value {
	if m == nil {
		return None()
	}
	return Value{kind: C.MOJOLEARN_VALUE_INTEGERS, integer: int64(len(m.Data)), number: float64(m.Cols), ints: m.Data}
}

// Texts is a list of texts (Python's list of str: a categories list, a partial fit's text classes, the
// input_features of get_feature_names_out, a tokenizer's encode_batch texts, an index's names), sent as ONE TEXT
// COLUMN (ABI 16, MOJOLEARN_VALUE_TEXT_COLUMN; lane w663, task L2): the texts' bytes back to back and their n + 1
// int64 offsets, packed once here (one pass, two allocations). A NUL byte inside a text is an ordinary byte (was: such
// a list sent as a TREE of TEXT leaves).
func Texts(v ...string) Value {
	total := 0
	for _, s := range v { // small-loop(the texts' byte counts: the buffer sized once)
		total += len(s)
	}
	data := make([]byte, 0, total+1)
	offsets := make([]int64, 1, len(v)+1)
	for _, s := range v { // small-loop(one copy of each text's bytes, its end offset)
		data = append(data, s...)
		offsets = append(offsets, int64(len(data)))
	}
	// (one zero byte after the texts, read by no offset: &bytes[0] is a real address for a column of empty texts)
	return Value{kind: C.MOJOLEARN_VALUE_TEXT_COLUMN, integer: int64(len(v)), number: 8, texts: v,
		bytes: append(data, 0), ints: offsets}
}

// TimesValue is a list of datetimes (MOJOLEARN_VALUE_DATETIMES: Prophet's changepoints / holidays dates), converted
// once into int64 nanoseconds since the Unix epoch (laid out as INTEGERS: the count, the elements).
func TimesValue(t ...time.Time) Value {
	ns := NewTimes(t).ns
	return Value{kind: C.MOJOLEARN_VALUE_DATETIMES, integer: int64(len(ns)), ints: ns}
}

// Callable is a Go function given where the Python parameter takes a callable (a metric, a kernel, a scorer function):
// MOJOLEARN_VALUE_CALLABLE (ABI 11) with its type as the text. The core never calls it (no callbacks): it refuses the
// value in the parameter's own words, naming the native alternative, so this package passes it through instead of
// deciding the refusal itself.
func Callable(f any) Value {
	return Value{kind: C.MOJOLEARN_VALUE_CALLABLE, text: fmt.Sprintf("%T", f), hasText: true}
}

// Classes is a partial fit's `classes` keyword (Python's partial_fit(X, y, classes=...)): every class the fits will
// see, given at the first call (numbers as Integers or Numbers, text labels as Texts).
func Classes(v Value) CallOption { return Keyword("classes", v) }

// Int is an integer value (exact in 64 bits).
func Int(v int64) Value {
	return Value{kind: C.MOJOLEARN_VALUE_INT, number: float64(v), integer: v}
}

// Uint64 is an unsigned 64-bit integer (a seed): below 2**63 an Int; from 2**63 on the header's one form of an integer
// outside int64 (MOJOLEARN_VALUE_UNTYPED | INT, its decimal spelling; a MOJOLEARN_TREE_BIGINT node inside a nested
// value): the core takes it or refuses it in its own words. (Was a TEXT value.)
func Uint64(v uint64) Value {
	if v < 1<<63 {
		return Int(int64(v))
	}
	return Value{kind: C.MOJOLEARN_VALUE_INT | C.MOJOLEARN_VALUE_UNTYPED, text: strconv.FormatUint(v, 10), hasText: true}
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

// valueUntypedNumbers is a []float64 given to a parameter typed by the core (core-forms B5: MOJOLEARN_VALUE_NUMBERS |
// MOJOLEARN_VALUE_STRIDED | MOJOLEARN_VALUE_UNTYPED, tuples[i] one mojolearn_strided over the caller's slice): the
// core makes it a tuple, a list, an array or integers by the parameter's stated value type.
const valueUntypedNumbers = C.MOJOLEARN_VALUE_NUMBERS | C.MOJOLEARN_VALUE_STRIDED | C.MOJOLEARN_VALUE_UNTYPED

// untypedNumbers is a typed parameter struct's []float64 field (a constructor's or a method keyword's), sent untyped
// (lane adopt-go-cpp, core-forms B5: was Numbers for a constructor and VectorValue for a method keyword, the kind this
// runtime chose by where the field was declared).
func untypedNumbers(v []float64) Value {
	return Value{kind: valueUntypedNumbers, integer: int64(len(v)), tuple: v}
}

// Dict is a dict of text keys and number values, in this order (keys and values of one length), sent as ONE TREE like
// any nested value: the core reads it as the dict it is (lane w712, deleted: the keys joined by separators here, so a
// key may hold any character).
func Dict(keys []string, values []float64) Value {
	list := make([]Value, len(values))
	for k, v := range values { // driver-loop: over the dict's entries (its structure, once)
		list[k] = Float(v)
	}
	return Value{kind: treeDictKind, dictKeys: keys, list: list}
}

// NumberDict is a dict of number keys and number values, in this order. Its keys and values are copied once
// into one list (the form the core reads: the keys, then the values).
func NumberDict(keys, values []float64) Value {
	both := make([]float64, 0, len(keys)+len(values))
	both = append(append(both, keys...), values...)
	return Value{kind: C.MOJOLEARN_VALUE_DICT, integer: int64(len(keys)), tuple: both}
}

// MixedDict is a dict of text keys whose values are numbers or texts ({"type": "linear", "factor": 2.0}), in this
// order: key k's value is texts[k] when that is not "", else numbers[k], sent as Dict sends its own.
func MixedDict(keys []string, numbers []float64, texts []string) Value {
	list := make([]Value, len(keys))
	for k := range keys { // driver-loop: over the dict's entries (its structure, once)
		switch {
		case k < len(texts) && texts[k] != "":
			list[k] = Str(texts[k])
		case k < len(numbers):
			list[k] = Float(numbers[k])
		default:
			list[k] = None()
		}
	}
	return Value{kind: treeDictKind, dictKeys: keys, list: list}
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

// Option is one named parameter of a constructor or a function: Set(name, v) (a constructor's, by its table), a
// function's generated options, With for any name as a Value, or a ParamGrid entry. Only the options given are sent: every other parameter takes the
// core's default.
type Option struct {
	key   string
	value Value
	grid  *gridEntry

	// dstOf: a function's out= (Dst): the caller's array written as that output, never a named value
	dstOf string
	dst   Array

	// raw / pending: lane thin6-g1 (Set): a Go value given by name, made the core's value by the parameter table's
	// row when the construction reads it (paramOptions), else by its Go type
	raw     any
	pending bool
}

// With is the parameter named key with value v (the core refuses an unknown name in Python's words). A name no
// table holds (an alias a **kwargs parameter takes, as GradientBoosting's) passes through as given.
func With(key string, v Value) Option { return Option{key: key, value: v} }

// withOption is opts with left before them, or opts alone where they give one of its name: a default the wrapper sends.
func withOption(opts []Option, left Option) []Option {
	for _, o := range opts { // small-loop(one call's options)
		if o.key == left.key {
			return opts
		}
	}
	return append([]Option{left}, opts...)
}

// Dst is a function's out= argument (the manifest's "dst_of"): the core writes the output named output into a, the
// caller's array (its dtype and element count must be the output's: refused in words otherwise), and the call
// returns a as that output. No other buffer is allocated for it.
func Dst(output string, a Array) Option { return Option{dstOf: output, dst: a} }

// valueOptions sorts constructor / SetParams options into keys and values (a grid entry to grids when grids is not
// nil); a Dst, which only a function takes, is refused in words.
func valueOptions(what string, opts []Option, grids *[]*gridEntry) ([]string, []Value, error) {
	// lane thin6-g1: a Set value not yet made the core's (a path with no parameter table: Model.SetParams) by its Go
	// type
	opts, err := paramOptions(nil, opts)
	if err != nil {
		return nil, nil, err
	}
	keys := make([]string, 0, len(opts))
	values := make([]Value, 0, len(opts))
	for _, o := range opts {
		if o.dstOf != "" {
			return nil, nil, newError("TypeError", fmt.Sprintf("mojolearn: %s takes no out= array (Dst %q)", what,
				o.dstOf))
		}
		if o.grid != nil {
			if grids == nil {
				return nil, nil, newError("TypeError", fmt.Sprintf("mojolearn: %s takes no ParamGrid", what))
			}
			*grids = append(*grids, o.grid)
			continue
		}
		keys = append(keys, o.key)
		values = append(values, o.value)
	}
	if grids != nil && len(*grids) > 0 {
		params, trees := gridValues(*grids)
		keys = append(keys, params...)
		values = append(values, trees...)
	}
	return keys, values, nil
}

// lendable: a value a construction or SetParams LENDS (decision (q); lane adapters-thin, row 9: EVERY ARRAY and
// described float32 value with elements, whatever its size or param: the core alone decides view or copy). Its
// elements are the caller's own slice, so nothing is copied to lend it; the model pins it for the state's life. An
// INTEGERS / DATETIMES value goes WITHOUT the flag (the core copies it: the int64 conversion). (Deleted: the size test
// against MOJOLEARN_LENT_MIN_ELEMENTS and LentValue's "lent" params.)
func (v Value) lendable() bool {
	if v.kind == valueF32Kind {
		return len(v.f32) > 0
	}
	return v.kind == C.MOJOLEARN_VALUE_ARRAY && len(v.tuple) > 0
}

// lentValue is one lent value a Model keeps: the value (its slice referenced) and the pin that keeps its buffer in
// place for the C library until the state is freed or the value replaced.
type lentValue struct {
	value Value
	pin   *runtime.Pinner
	index int // its position in the call that lent it
}

// lend marks every lendable value of p as MOJOLEARN_VALUE_LENT and pins its buffer with a pin of its own, before the
// call that lends it: returns them by key (the caller keeps them on success and unpins them on failure).
func lend(p *packed, keys []string, values []Value) map[string]*lentValue {
	var out map[string]*lentValue
	for i, v := range values {
		if !v.lendable() {
			continue
		}
		// a pin of the value's own beside the call's (p.pin pins the same buffer for the call): the runtime COUNTS pins
		// of one object (runtime/pinner.go, multiple pins), so the call's Unpin leaves this one holding it
		pin := new(runtime.Pinner)
		pin.Pin(v.lentAddr()) // (lane forms-a: the value's own buffer, a float32 one included)
		p.kinds[i] |= C.MOJOLEARN_VALUE_LENT
		if out == nil {
			out = make(map[string]*lentValue)
		}
		if old, ok := out[keys[i]]; ok {
			// a name given twice: the core reads the last, so the first is passed for the call only (not lent)
			p.kinds[old.index] &^= C.MOJOLEARN_VALUE_LENT
			old.pin.Unpin()
		}
		out[keys[i]] = &lentValue{value: v, pin: pin, index: i}
	}
	return out
}

func unpinAll(lent map[string]*lentValue) {
	for _, l := range lent {
		l.pin.Unpin()
	}
}

// pinLent adds to dst (made when nil) every lent value of src under prefix + its key, each with a pin of ITS OWN on
// the same buffer (the runtime counts pins: a buffer stays pinned until its last holder unpins it), and returns dst.
// THE LENT RULE (capi/mojolearn_core.h MOJOLEARN_VALUE_LENT): a state made from a state that borrows a buffer (a
// clone, a meta-estimator's nested clone, a state a fitted meta-estimator hands out) borrows the same buffer, so its
// life extends to the last such state: each holder keeps it pinned. Once per construction, never per call.
func pinLent(dst, src map[string]*lentValue, prefix string) map[string]*lentValue {
	for k, l := range src {
		pin := new(runtime.Pinner)
		pin.Pin(l.value.lentAddr()) // (lane forms-a: the value's own buffer, a float32 one included)
		if dst == nil {
			dst = make(map[string]*lentValue, len(src))
		}
		if old, ok := dst[prefix+k]; ok {
			old.pin.Unpin()
		}
		dst[prefix+k] = &lentValue{value: l.value, pin: pin, index: -1}
	}
	return dst
}

// inheritNested pins, for m's life, the lent buffers of every nested estimator the construction (or SetParams) just
// passed (p.models): the meta-estimator's nested clones borrow them (THE LENT RULE). Kept under keys no parameter
// has ("\x00nested\x00<n>\x00<key>"), so a SetParams never unpins them; they go when m is freed. The caller holds
// m.mu (or m is new); a nested model's lent map is read under its own lock (it is not m: a model given as its own
// nested value is skipped).
func (m *Model) inheritNested(p *packed) {
	for n, nm := range p.models {
		if nm == nil || nm == m {
			continue
		}
		nm.mu.Lock()
		if len(nm.lent) > 0 {
			m.lent = pinLent(m.lent, nm.lent, fmt.Sprintf("\x00nested\x00%d\x00%p\x00", n, nm))
		}
		nm.mu.Unlock()
	}
}

type gridEntry struct {
	param      string
	dict       int
	key        string
	candidates []Value
}

// ParamGrid is one entry of a search's param_grid: the candidates of parameter key in dict number dict (0 for a single
// dict). Give one ParamGrid option per (dict, key), in order.
func ParamGrid(dict int, key string, candidates ...Value) Option {
	return GridParam("param_grid", dict, key, candidates...)
}

// GridParam is one entry of the grid parameter param (param_grid, param_distributions). ABI 14 (lane adapters2;
// core-params row 18): the entries of one parameter go to the core as ONE nested value (a dict of candidate lists, or a
// list of such dicts), which the core checks in scikit-learn's words; nothing is checked here.
func GridParam(param string, dict int, key string, candidates ...Value) Option {
	return Option{grid: &gridEntry{param: param, dict: dict, key: key, candidates: candidates}}
}

// gridValues lays the grid entries out as one nested value per grid parameter, in the order given: the list of the
// dicts of candidate lists by their number, as given (lane adapters-thin, row 34: a list of one dict stays that list;
// the core reads it as the dict). Layout only.
func gridValues(grids []*gridEntry) ([]string, []Value) {
	var params []string
	dicts := map[string][][]*gridEntry{}
	for _, g := range grids {
		if _, ok := dicts[g.param]; !ok {
			params = append(params, g.param)
		}
		for len(dicts[g.param]) <= g.dict {
			dicts[g.param] = append(dicts[g.param], nil)
		}
		dicts[g.param][g.dict] = append(dicts[g.param][g.dict], g)
	}
	values := make([]Value, len(params))
	for i, param := range params {
		items := make([]Value, len(dicts[param]))
		for d, entries := range dicts[param] {
			keys := make([]string, len(entries))
			lists := make([]Value, len(entries))
			for k, g := range entries {
				keys[k], lists[k] = g.key, ValueList(g.candidates...)
			}
			items[d] = ValueDict(keys, lists)
		}
		values[i] = ValueList(items...)
	}
	return params, values
}

// CallOption is a method's keyword argument (Arg(name, v) by the method's keyword table, or Keyword for any name) or its
// sample weights (SampleWeight).
type CallOption struct {
	key    string
	value  Value
	weight Array
	isW    bool
	// lane wire-gen2 (lack-a2 W10): a fit keyword whose value is ARRAYS (KeywordArrays), sent in the array block
	arrays []Array
	isA    bool
	// raw / pending: lane thin6-g1 (Arg): a Go value given by name, made the core's value by the method's keyword
	// struct's field of that name in the call (splitCall), else by its Go type
	raw     any
	pending bool
	// args: lane go-api (Args): the method's typed keyword struct, each field given one keyword (splitCall)
	args any
}

// KeywordArrays is a fit keyword whose value is one array or a tuple of arrays (GradientBoosting's
// eval_set=(X_val, y_val), group_id, pairs, pairs_weight): sent in the call's array block under the keyword, the
// tuple's items in order (give several KeywordArrays of one key for several tuples). The arrays are read during the
// call, not copied.
func KeywordArrays(key string, arrays ...Array) CallOption {
	return CallOption{key: key, arrays: arrays, isA: true}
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
	bufs     [][]byte
	trees    []*treeData
	// descs: lane forms-a, the strided descriptors of described float32 values, kept until free
	descs []*C.mojolearn_strided
	pin   runtime.Pinner
}

func (p *packed) cstring(s string) *C.char {
	c := C.CString(s)
	p.strs = append(p.strs, c)
	return c
}

// keyNames holds the C form of every keyword NAME a call has sent, made once per name for the process and never
// freed (lane adapters-cost: a name was a C.CString malloc and a free per keyword per call; the names are the
// manifest's parameter and keyword names, a bounded set, and a name the core refuses costs one entry). Values are
// never interned: only names.
var keyNames sync.Map // string -> *C.char

// keyCString is the interned C form of keyword name s (read-only for the core: the header's `const char *const *`).
func keyCString(s string) *C.char {
	if c, ok := keyNames.Load(s); ok {
		return c.(*C.char)
	}
	c := C.CString(s)
	if prev, loaded := keyNames.LoadOrStore(s, c); loaded {
		C.free(unsafe.Pointer(c)) // another goroutine stored the same name first: keep one
		return prev.(*C.char)
	}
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
			if strings.IndexByte(keys[i], 0) >= 0 {
				// a name ends at its NUL (C.CString would cut it there in silence): refused
				p.free()
				return nil, newError("ValueError", fmt.Sprintf("mojolearn: the name %q holds a NUL byte", keys[i]))
			}
			p.keys[i] = keyCString(keys[i]) // interned: not freed with the call's strings
		}
		// A TEXT value travels NUL-ended (C.CString would cut it at a NUL in silence) and a TEXTS value's items end at
		// their NULs: a text holding a NUL byte travels instead as a TREE of TEXT leaves, each with its length
		// (capi/mojolearn_core.h "A TEXT LEAF WITH ITS LENGTH"), as Python sends it. The core takes it where it can (a
		// tokenizer's text) and refuses it in its own words elsewhere.
		if v.kind == C.MOJOLEARN_VALUE_TEXT && strings.IndexByte(v.text, 0) >= 0 {
			v = Value{kind: treeRootKind, list: []Value{v}}
		}
		// (lane w663: a list of texts is ONE TEXT COLUMN, Texts, where a NUL is an ordinary byte: the scan of every item
		// for one and the TREE list it made are deleted)
		p.kinds[i] = C.int64_t(v.kind)
		if v.bools {
			p.kinds[i] |= C.MOJOLEARN_VALUE_BOOLS // lane wiring-rows: a boolean mask's 0 / 1 elements
		}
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
		case C.MOJOLEARN_VALUE_INTEGERS, C.MOJOLEARN_VALUE_DATETIMES:
			// tuples[i] points at the int64 elements (the header's layout), numbers[i] the columns
			if len(v.ints) > 0 {
				p.pin.Pin(&v.ints[0])
				p.tuples[i] = (*C.double)(unsafe.Pointer(&v.ints[0]))
			}
		case valueUntypedNumbers:
			// lane adopt-go-cpp (core-forms B5): tuples[i] is one mojolearn_strided of rank 1 over the caller's float64
			// slice (pinned above), the descriptor pinned for the call
			var data unsafe.Pointer
			if len(v.tuple) > 0 {
				data = unsafe.Pointer(&v.tuple[0])
			}
			d := describe(data, C.MOJOLEARN_DTYPE_F64, 0, int64(len(v.tuple)))
			p.pin.Pin(d)
			p.descs = append(p.descs, d)
			p.tuples[i] = (*C.double)(unsafe.Pointer(d))
		case valueShapedIntsKind:
			// lane w560-array-params (ArrayOf, an integer element type): tuples[i] is one mojolearn_strided of the
			// value's shape over the caller's slice, both pinned for the call
			d := v.shapedDescriptor()
			if v.shaped != nil {
				p.pin.Pin(v.shaped)
			}
			p.pin.Pin(d)
			p.descs = append(p.descs, d)
			p.tuples[i] = (*C.double)(unsafe.Pointer(d))
		case valueF32Kind:
			if v.shape != nil {
				// lane w560-array-params (ArrayOf, a float element type): its shape and element type, described
				d := v.shapedDescriptor()
				if v.shaped != nil {
					p.pin.Pin(v.shaped)
				}
				p.pin.Pin(d)
				p.descs = append(p.descs, d)
				p.tuples[i] = (*C.double)(unsafe.Pointer(d))
				break
			}
			// lane forms-a (ABI 15, Float32Value): tuples[i] is one mojolearn_strided over the caller's float32 slice,
			// both pinned for the call (a construction's lend pins the slice for the state's life)
			d := v.f32Descriptor()
			if d.data != nil {
				p.pin.Pin(d.data)
			}
			p.pin.Pin(d)
			p.descs = append(p.descs, d)
			p.tuples[i] = (*C.double)(unsafe.Pointer(d))
		case C.MOJOLEARN_VALUE_TEXT_COLUMN:
			// ABI 16 (lane w663, task L2): texts[i] the column's bytes, tuples[i] its n + 1 int64 offsets, numbers[i]
			// their width 8 (above): Texts' two buffers, pinned for the call, never copied here
			p.pin.Pin(&v.bytes[0])
			p.texts[i] = (*C.char)(unsafe.Pointer(&v.bytes[0]))
			p.pin.Pin(&v.ints[0])
			p.tuples[i] = (*C.double)(unsafe.Pointer(&v.ints[0]))
		case C.MOJOLEARN_VALUE_TENSORS:
			// ABI 13 (wire-core A3.3): integers[i] the count n, handles[i] the n int64 tensor ids, borrowed for the call
			p.lists = true
			if len(v.ints) > 0 {
				p.pin.Pin(&v.ints[0])
				p.handles[i] = (*C.int64_t)(unsafe.Pointer(&v.ints[0]))
			}
		case valueBytes:
			// ABI 13 (wire-core A3.3): integers[i] the item count, texts[i] the items back to back, handles[i] their
			// lengths (int64), borrowed for the call
			p.lists = true
			if len(v.bytes) > 0 {
				p.pin.Pin(&v.bytes[0])
				p.texts[i] = (*C.char)(unsafe.Pointer(&v.bytes[0]))
			}
			if len(v.ints) > 0 {
				p.pin.Pin(&v.ints[0])
				p.handles[i] = (*C.int64_t)(unsafe.Pointer(&v.ints[0]))
			}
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
		case treeListKind, treeTupleKind, treeDictKind, treeRootKind, treeLeafKind, treeRecordKind:
			// ABI 14 (lane adapters2; core-params W9): ONE TREE value, its node words, numbers and texts pinned for the call
			t := &treeData{}
			if err := t.node(v); err != nil {
				p.free()
				return nil, err
			}
			p.kinds[i] = C.MOJOLEARN_VALUE_TREE
			p.integers[i] = C.int64_t(len(t.nums))
			p.lists = true
			p.pin.Pin(&t.words[0])
			p.handles[i] = &t.words[0]
			p.pin.Pin(&t.nums[0])
			p.tuples[i] = &t.nums[0]
			p.pin.Pin(&t.texts[0])
			p.texts[i] = (*C.char)(unsafe.Pointer(&t.texts[0]))
			p.models = append(p.models, t.models...)
			p.trees = append(p.trees, t)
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
	// (lane adapters-thin, row 36: a list naming some items but not all is sent as given, "" for an unnamed item; the
	// core refuses it in its words)
	if named > 0 {
		// lane w712: tuples[i] is the names' descriptor with their byte count (the header's "DESCRIBED TEXTS"): a name may
		// hold any character but NUL, which the core refuses (was: joined by a separator, one inside a name splitting it)
		packed := packText(names)
		data := unsafe.Pointer(unsafe.SliceData(packed))
		d := describe(data, int64(Text), 0, int64(len(names)))
		d.count = C.int64_t(len(packed))
		p.pin.Pin(data)
		p.pin.Pin(d)
		p.descs = append(p.descs, d)
		p.tuples[i] = (*C.double)(unsafe.Pointer(d))
		p.kinds[i] |= C.MOJOLEARN_VALUE_STRIDED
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
	p.bufs = nil
	p.descs = nil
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

// (Deleted, lane behind-c-a E1: takesHandles, the scan of a fit's keyword kinds that sent it to
// mojolearn_member_call_named instead of mojolearn_member_fit: every fit is that one call.)

// ---- the model ------------------------------------------------------------------------------------------------

// estimatorInfo and methodInfo are the generated data the runtime reads (estimators_generated.go). params: the class's
// parameter struct's packed form, read once per type (paramsOf[<Name>Params]: SetParams' Set by name; nil for a class
// of no struct); wrap: a model as the generated type (wrapAs[<Name>]; estimatorWrapper, Clone). (lane g1-size2; lane
// go-api: was the generated ParamTable)
type estimatorInfo struct {
	name       string
	params     func() *paramSet
	wrap       func(*Model) Estimator
	fit        *methodInfo
	methods    []*methodInfo
	attributes []string
}

var (
	infoByClassOnce sync.Once
	infoByClass     map[string]*estimatorInfo
)

// estimatorWrapper is m as the generated type of class (its Python name), m keeping the class's info; nil for a class
// this package has no type for. The classes are indexed once, from estimatorInfos (was a generated switch of one case
// per class, lane g1-size2).
func estimatorWrapper(class string, m *Model) Estimator {
	infoByClassOnce.Do(func() {
		infoByClass = make(map[string]*estimatorInfo, len(estimatorInfos))
		for _, info := range estimatorInfos { // driver-loop: over the generated classes, once per process
			infoByClass[info.name] = info
		}
	})
	info := infoByClass[class]
	if info == nil || info.wrap == nil {
		return nil
	}
	m.info = info
	return info.wrap(m)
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
	name      string
	op        int64
	fitOutput int64
	query     int64
	takesY    bool
	noX       bool
	result    bool
	// yLabels: the schema's labels input, as coreMethod reads it for the conformance tests' fixtures; the runtime routes
	// nothing by it. (ABI 14, lane adapters2: the generated yLabels, outDType, outDefault and outVector are gone: the
	// core routes y and presents every output's dtype, rank and extents, mojolearn_member_output_form)
	yLabels bool
	// x3: the schema's rank-3 X (MOJOLEARN_INPUT_X3), as coreMethod reads it for the conformance tests' fixtures (the
	// C runner's MOJOLEARN_X_STEPS(cols) form); the runtime routes nothing by it (lane r8-go-py)
	x3 bool

	// outputs: the names of a RESULT method's outputs in Python's tuple order (ABI 11, call form "result": several
	// outputs, X-less or keyword-sized rows): callTuple reads them from the RESULT's one read, by name
	outputs []string

	// sparseSame (lane wire-gen2, C60 "output" "same" / "csr", contract A3.6): a *CSR X is answered as a *CSR, read
	// from the call's RESULT (sparseCall)
	sparseSame bool

	// args: the packed form of the method's keyword struct <Type><Method>Args (argsOf, read once per type), which
	// splitCall reads for Args (the struct's type checked) and Arg (the field's kind); nil for a method of no keywords
	// (lane go-api; was lane thin6-g1's keyword table <Type><Method>Keywords)
	args func() *paramSet

	// self: a method that answers the estimator itself (callSelf): its call asks for its warnings
	// (MOJOLEARN_CALL_NOTICES) as a fit's does, and keeps them as the model's (audit go-api: they were dropped)
	self bool
}

// readsNotices reports whether the method's call asks for its warnings (MOJOLEARN_CALL_NOTICES) and reads them into
// the model's (callMethod): a fit, a partial step, a method that answers the estimator itself.
func (md *methodInfo) readsNotices() bool {
	return md.op == opFit || md.op == opPartialFit || md.self
}

// argSet is the packed form of the method's keyword struct, or nil (a method of no keywords, a dynamic call's md).
func (md *methodInfo) argSet() *paramSet {
	if md == nil || md.args == nil {
		return nil
	}
	return md.args()
}

// TOMBSTONE (audit-w2-gen, 2026-12-06): methodInfo.opByCore / callOp (an operation read from the core once because the
// header named no constant for it) deleted: ABI 11 names every operation (MOJOLEARN_OP_NAMES 64) and the generator set
// it nowhere; the generated md.op is the call's operation.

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

	// get_feature_names_out (ABI 11): mojolearn_member_call_named only, its names a TEXT field "names" of a RESULT
	opNames = C.MOJOLEARN_OP_NAMES
)

// (Deleted, lane fields-form: outputNames, the C strings of md.outputs for callTuple's reads by name; callTuple reads
// each output from its RESULT's one read, by its Go name.)

// Warning is a warning a fit left, as Python raises it: its category ("UserWarning", "RuntimeWarning",
// "UndefinedMetricWarning") and its text.
type Warning struct {
	Category string
	Text     string
}

// Details is what the warning is, for a program: the fields a refusal has (Error.Field), "error" the core's stable
// identifier ("NOT_CONVERGED"; "" for a warning about none of their conditions), "operation", "argument", "reason",
// "supported" and "see". operation is what was called ("Lasso"), "" to read it from the words. Worked out when asked.
func (w Warning) Details(operation string) (map[string]string, error) {
	text := C.CString(w.Text)
	defer C.free(unsafe.Pointer(text))
	var called *C.char
	if operation != "" {
		called = C.CString(operation)
		defer C.free(unsafe.Pointer(called))
	}
	var result C.int64_t
	if err := ccall("notice_details", func() C.int64_t { return C.mojolearn_notice_details(text, called, &result) }); err != nil {
		return nil, err
	}
	defer C.mojolearn_result_free(result)
	read, err := readResult(result)
	if err != nil {
		return nil, err
	}
	details := make(map[string]string, read.count())
	for _, name := range read.names[:read.count()] { // small-loop(the six fields)
		details[name] = read.text(name)
	}
	return details, nil
}

// Model is the core's state of one estimator. Every estimator type of this package embeds one: Release,
// IdentityDigest, Warnings, Attribute, AttributeResult, Param, ToSavedState and EstimatorName are its methods.
//
// A Model may be used from several goroutines: its calls run one at a time (the library uses a state from one
// thread at a time). Close it when done; a Model that becomes unreachable is closed by its finalizer.
type Model struct {
	mu       sync.Mutex
	name     string
	cname    *C.char
	family   int64
	state    atomic.Int64
	notices  bool
	warnings []Warning
	// noticed: the last fit call answered MOJOLEARN_NOTICED (invoke; read and cleared by readWarnings)
	noticed bool

	// opts are the options the model was made with (a SavedState makes the restored model from them)
	opts []Option

	// fitted: a fit (or a load / restore of a fitted state) made it fitted. (ABI 14, lane adapters2: the labels' kind
	// and the text classes_ the runtime kept are gone: the core presents every output, mojolearn_member_output_form.)
	fitted bool

	// lent: the constructor / SetParams values lent to the state (MOJOLEARN_VALUE_LENT, ABI 11 decision (q)), by
	// name, each pinned until the state is freed (release) or SetParams replaces it
	lent map[string]*lentValue

	// held: lane adapt2 (nn2b2 W1, runtime_admit.go bindHeld): the arrays the construction keeps (an optimizer's
	// params, the caller's own slices, written in place by the core), passed as every "held" array of a later call
	held []Array

	// tensorOf: an estimator of a Session given to another (SessionEstimator.base): the tensor it is; no state of its own
	tensorOf *SessionTensor

	// info: the generated class this model was wrapped as (its parameter table for SetParams, its type for Clone); set
	// once, when the model is wrapped (wrapped, estimatorWrapper), nil for a model used by name only
	info *estimatorInfo

	// scratch: the words of one call (invoke, presentedForm), used under mu only (callScratch)
	scratch *callScratch

	// forms: the presented forms this model's plain calls were answered (presentedForm's cache, under mu; formEntry)
	forms    [formSlots]formEntry
	nForms   int
	formNext int
}

// formSlots is the presented forms a model keeps (a model's few plain methods at their few X shapes).
const formSlots = 8

// formGen counts the function calls of this package (a function may fit the estimators it is given): a cached
// presented form is used only while the count is the one it was asked at (audit adopt-go-cpp). AUDIT predict-cache,
// THE RULE: a model's OWN call that may change its state (a fit, a partial step, any other op, a method asking its
// warnings or carrying a query word, SetParams, SetAttribute) drops ITS cached forms under m.mu (ownChanged: the
// per-model count, kept as the forms themselves); this process-wide count is bumped only by a function call. Nothing
// else reaches a state through another model: a meta-estimator CLONES the nested estimators it is given when it is made
// (capi/mojolearn_core.h MOJOLEARN_VALUE_ESTIMATOR) and the states an attribute hands back are new states. (Was bumped
// by every fit of any model: a serving loop lost its forms whenever another model fitted.)
var formGen atomic.Uint64
var errStaleForm = errors.New("the cached output form changed")

// stateMayChange marks every cached presented form stale (formGen): a function call.
func stateMayChange() { formGen.Add(1) }

// ownChanged drops this model's cached presented forms (audit predict-cache): a call of it that may change its state
// ran. The caller holds m.mu.
func (m *Model) ownChanged() { m.nForms, m.formNext = 0, 0 }

// formKey is what a presented form depends on besides the state: the call's op and flags, X's rows, columns, dtype
// word and a rank-3 X's extents, and the keyword count (the core's ask sees no keyword value).
type formKey struct {
	op, flags, rows, cols, dtype, e0, e1, e2 int64
}

// formEntry is one cached presented form: its key, the formGen it was asked at and the core's eight words.
type formEntry struct {
	key  formKey
	gen  uint64
	form [9]C.int64_t // eight presented words and this destination's opaque check word
}

func (m *Model) base() *Model { return m }

// modelOf is the model of a generated estimator e, nil for a nil e: every generated method reads its model through it
// (lane adapters-b-owed, 2026-12-11), so a nil receiver reaches the runtime's own nil-model refusal (nilModel) the way
// Fit's did, instead of panicking on the promoted e.base() (a selector through a nil pointer). One pointer compare and
// one load: every generated estimator struct has the embedded *Model as its FIRST field (go_template.py's struct,
// asserted by test_gen_template_go.py), so e's address is the address of that field. A method promoted from a mixin
// (runtime_mixins.go) or from the embedded *Model is Go's own selector and cannot pass through here.
func modelOf[E any](e *E) *Model {
	if e == nil {
		return nil
	}
	return *(**Model)(unsafe.Pointer(e))
}

// EstimatorName returns the estimator's Python class name.
func (m *Model) EstimatorName() string {
	if m == nil {
		return ""
	}
	// under m.mu: WithEstimatorName may name the model from another goroutine
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.name
}

func nilModel() error {
	return newError("ValueError", "mojolearn: a nil model (make it with its New function)")
}

// live is the refusal of a closed model (the caller holds m.mu).
func (m *Model) live() error {
	if m.state.Load() == 0 {
		// lane del-g1 (core12): the core's words for a closed model of this class (its schema's own, else "this
		// <Class> has been closed"), asked on the refusal path only; no words of the adapter's own. m.cname is freed
		// by release, so the class name is made here (once per refusal, off every loop). Lane adopt-go-cpp (core-forms
		// B8b): asked AS A REFUSAL (closedError), read as every refusal is (lastError: the core's kind and message;
		// deleted: the text read and its kindOf parse)
		return closedError(m.name)
	}
	return nil
}

// closedError is the refusal of a call on a closed model of class `class`: the core's closed words left as the
// thread's refusal (mojolearn_estimator_closed_text with buf NULL, cap -1: core-forms B8b) and read as every refusal is
// (lastError). Refusal path only.
func closedError(class string) error {
	cname := C.CString(class)
	defer C.free(unsafe.Pointer(cname))
	err := ccall("estimator_closed_text", func() C.int64_t {
		return C.mojolearn_estimator_closed_text(cname, nil, -1, nil)
	})
	if err == nil {
		err = &Error{Text: "mojolearn core: estimator_closed_text answered no refusal for a closed " + class}
	}
	return err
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

// do runs one C call that names this model's state (the caller holds m.mu; the core takes the process-wide lock).
func (m *Model) do(what string, f func() C.int64_t) error {
	return ccall(what, f)
}

// (Deleted, lane adopt-go-cpp: doNoticed, the MOJOLEARN_NOTICED rule of a call asking its warnings: it is invoke's, the
// one C call's; no other caller.)

// newModel makes the core's state of estimator `name` from the options given (the core's defaults for the
// others; its construct-stage checks run now, in the Python constructor's words); a search's grid entries are one
// nested value of the construction (ABI 14, core-params row 18: the core checks them).
func newModel(name string, opts []Option) (*Model, error) {
	return newModelBlock(name, opts, nil, nil, nil)
}

// newModelBlock is THE ONE-CALL CONSTRUCTION (ABI 14, lane adapters2; core-state row 28:
// mojolearn_estimator_new_with_block): the options, the construction's array block (keys "" for the declared order:
// an optimizer's kept params; else each array's name: a block's named weights, the arrays a fit reads) handed by the
// core to the methods the schema delivers it to, and x, the data a class fits on at construction (WaveletPacket(data)),
// fitted in the same call. (Deleted: the second and third calls: bindHeld's bind call, construct_with's array call, the
// constructing fit.)
func newModelBlock(name string, opts []Option, akeys []string, arrays []Array, x Array) (*Model, error) {
	return newModelBy(name, nil, opts, akeys, arrays, x)
}

// NewFramework makes a model from ANOTHER FRAMEWORK's model description (mojolearn_estimator_new_framework, ABI 14):
// framework "parsnip" (tidymodels: model "logistic_reg", mode "classification"; parsnip's main arguments by parsnip's
// names and set_engine()'s by the estimator's, as options: Set / Arg). The core chooses the estimator and converts the
// arguments; the answer is the generated type of the class it chose (type-switch on it), else a *Model. lane thin9-g1.
func NewFramework(framework, model, mode string, opts ...Option) (Estimator, error) {
	m, err := newModelBy("", &[3]string{framework, model, mode}, opts, nil, nil, nil)
	if err != nil {
		return nil, err
	}
	return typed(m), nil
}

// newModelBy is the one construction of newModelBlock and NewFramework: by the estimator name (fw nil) or by a
// framework's (framework, model, mode), the class then the one the core answers (one read).
func newModelBy(name string, fw *[3]string, opts []Option, akeys []string, arrays []Array, x Array) (*Model, error) {
	if err := checkLibrary(); err != nil {
		return nil, err
	}
	var grids []*gridEntry
	keys, values, err := valueOptions(name, opts, &grids)
	if err != nil {
		return nil, err
	}
	p, err := pack(keys, values)
	if err != nil {
		return nil, err
	}
	defer p.free()
	// an array value is LENT for the state's life (no copy): pinned now, kept by the model (ABI 11, decision (q))
	lent := lend(p, keys, values)
	var cname *C.char
	var family, state C.int64_t
	// a construction takes no lock here (the core's process lock covers a meta-estimator's)
	switch {
	case fw != nil:
		cf, cm, cd := C.CString(fw[0]), C.CString(fw[1]), C.CString(fw[2])
		err = ccall("estimator_new_framework", func() C.int64_t {
			return C.mojolearn_estimator_new_framework(cf, cm, cd, p.n(), p.keysPtr(), p.kindsPtr(), p.numbersPtr(),
				p.integersPtr(), p.textsPtr(), p.tuplesPtr(), p.handlesPtr(), &family, &state)
		})
		C.free(unsafe.Pointer(cf))
		C.free(unsafe.Pointer(cm))
		C.free(unsafe.Pointer(cd))
		if err == nil {
			if name, err = estimatorClass(state); err != nil {
				_ = ccall("member_free", func() C.int64_t { return C.mojolearn_member_free(family, state) })
			}
		}
		if err == nil {
			cname = C.CString(name)
		}
	case len(arrays) == 0 && x == nil:
		cname = C.CString(name)
		err = ccall("estimator_new", func() C.int64_t {
			return C.mojolearn_estimator_new_with_handles(cname, p.n(), p.keysPtr(), p.kindsPtr(), p.numbersPtr(),
				p.integersPtr(), p.textsPtr(), p.tuplesPtr(), p.handlesPtr(), &family, &state)
		})
	default:
		cname = C.CString(name)
		err = newWithBlock(cname, p, akeys, arrays, x, &family, &state)
	}
	if err != nil {
		unpinAll(lent)
		if cname != nil {
			C.free(unsafe.Pointer(cname))
		}
		return nil, err
	}
	if fw == nil {
		// lane fix-convc-audit (the C runner's rule, src/capi/tests/member_cases_run.h `mc_make`; the Rust adapter's
		// Estimator::make): the state is of the class the core answers (a named constructor's state is the class it
		// constructs: LanguageModel(config) is a Sequential, whose methods a later call names). One read per
		// construction, off every loop; a class that cannot be read keeps the given name
		if core, cerr := estimatorClass(state); cerr == nil && core != "" && core != name {
			C.free(unsafe.Pointer(cname))
			name = core
			cname = C.CString(name)
		}
	}
	m := wrapState(name, cname, int64(family), int64(state))
	m.lent = lent
	// a meta-estimator's nested clones borrow their lent buffers too: pinned for m's life (THE LENT RULE)
	m.inheritNested(p)
	m.opts = append([]Option(nil), opts...)
	return m, nil
}

// newWithBlock is the mojolearn_estimator_new_with_block call of newModelBlock: every array of the block and x by
// pointer in its own dtype (the core casts once), pinned for the call.
func newWithBlock(cname *C.char, p *packed, akeys []string, arrays []Array, x Array, family, state *C.int64_t) error {
	var pin runtime.Pinner
	defer pin.Unpin()
	xv, err := givenViewOf(x)
	if err != nil {
		return err
	}
	pinViews(&pin, xv)
	if xv.ptr != nil {
		pin.Pin(xv.ptr)
	}
	// the keys are the caller's (a model's parameter names: not interned, freed after the call)
	var b arrayBlock
	defer func() {
		for _, k := range b.keys {
			C.free(unsafe.Pointer(k))
		}
	}()
	named := false
	// driver-loop: over the construction's arrays (a block's weights, an optimizer's params: once per construction)
	for i, a := range arrays {
		v, err := givenViewOf(a)
		if err != nil {
			return err
		}
		key := ""
		if i < len(akeys) {
			key = akeys[i]
		}
		named = named || key != ""
		// (memberExtents, the keyword arrays' rule: an n x 1 Matrix is rank 2, a Table rank 2; was "one column is a
		// vector" here alone, so a construction's n x 1 Matrix went as rank 1)
		b.push(C.CString(key), v, memberExtents(v), &pin)
	}
	na := C.int64_t(len(b.ptrs))
	var kPtr **C.char
	var aPtr *unsafe.Pointer
	var rPtr, dPtr *C.int64_t
	var sPtr **C.int64_t
	if na > 0 {
		aPtr, rPtr, dPtr, sPtr = &b.ptrs[0], &b.ranks[0], &b.dtypes[0], &b.shapes[0]
		if named {
			kPtr = &b.keys[0]
		}
	}
	return ccall("estimator_new", func() C.int64_t {
		return C.mojolearn_estimator_new_with_block(cname, p.n(), p.keysPtr(), p.kindsPtr(), p.numbersPtr(),
			p.integersPtr(), p.textsPtr(), p.tuplesPtr(), p.handlesPtr(), na, kPtr, aPtr, rPtr, sPtr, dPtr, xv.ptr,
			C.int64_t(xv.rows), C.int64_t(xv.cols), C.int64_t(xv.dtype), family, state)
	})
}

// wrapState is the Model of a state the core just made (by name, a load, a clone, a handle-valued attribute): its
// kind's capability mask (MOJOLEARN_GIL_FREE, MOJOLEARN_CAN_NOTICES) read ONCE, here, of a state no other goroutine
// holds yet (unread: the model asks for warnings after each fit), and its finalizer. cname is the estimator's name as
// a C string, owned by the model from here (nil: a state whose class the core does not name).
func wrapState(name string, cname *C.char, family, state int64) *Model {
	var mask C.int64_t
	known := C.mojolearn_member_capabilities(C.int64_t(family), C.int64_t(state), &mask, nil, nil) == 0
	m := &Model{name: name, cname: cname, family: family, notices: true,
		scratch: new(callScratch)}
	m.state.Store(state)
	if known {
		m.notices = mask&C.MOJOLEARN_CAN_NOTICES != 0
		// ABI 15: the mask carries MOJOLEARN_CALL_NOTICES while the new state holds a construction's warnings (a
		// CausalLM's NumericProfileSpeedWarning): read once, now (Warnings returns them until the first fit)
		if mask&C.MOJOLEARN_CALL_NOTICES != 0 {
			_ = m.readNotices(C.int64_t(state))
		}
	}
	runtime.SetFinalizer(m, (*Model).finalize)
	return m
}

// Release frees the core's state. It is safe to call twice; every later call on the model returns an *Error.
//
// NAMES (orchestrator's decision, audit left-rust, 2026-12-10): a generated method or accessor keeps the CORE's name,
// so the *Model's own helpers are named so that no core name meets them: Release (was Close: Session's close met it),
// ToSavedState (was Save: SCVI's, Program's save), RuntimeVendor and RuntimeNumericMode (were VendorUsed and
// NumericModeUsed: CausalLM's own), AttributeModels (was Estimators: GaussianProcessClassifier's estimators_). The
// Go template fails generation, naming both sides, if an offered core name ever meets one (go_template.MODEL_HELPERS).
// Lane go-api (text attributes have accessors): IdentityDigest (was Digest: CausalLM's and ParallelCausalLM's
// digest_ met it).
func (m *Model) Release() error {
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
	// a free takes no lock (THE THREAD RULES: the state table locks itself); the lent buffers are unpinned after it
	err := ccall("member_free", func() C.int64_t { return C.mojolearn_member_free(family, state) })
	unpinAll(m.lent)
	m.lent = nil
	return err
}

func (m *Model) finalize() { _ = m.release() }

// Warnings returns the warnings the last fit left (before the first fit: the construction's or the load's), in the
// order Python raises them.
func (m *Model) Warnings() []Warning {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([]Warning(nil), m.warnings...)
}

// readWarnings keeps the warnings of the fit just made: asked of a family whose fits may leave some
// (MOJOLEARN_CAN_NOTICES) and of any fit that answered MOJOLEARN_NOTICED (m.noticed: an (n, 1) y's
// DataConversionWarning, ABI 15).
func (m *Model) readWarnings(state C.int64_t) error {
	m.warnings = nil
	noticed := m.noticed
	m.noticed = false
	if !m.notices && !noticed {
		return nil
	}
	return m.readNotices(state)
}

// readNotices appends the state's warnings (mojolearn_estimator_notice: a fit's, a construction's, a load's) to
// m.warnings: one call for the count (none: that one call), two per warning.
func (m *Model) readNotices(state C.int64_t) error {
	family := C.int64_t(m.family)
	var count C.int64_t
	err := m.do("estimator_notice", func() C.int64_t {
		return C.mojolearn_estimator_notice(family, state, -1, nil, 0, nil, nil, &count)
	})
	if err != nil {
		return err
	}
	found, err := readWarnings("estimator_notice", count,
		func(i C.int64_t, buf *C.char, size C.int64_t, length, category *C.int64_t) C.int64_t {
			return C.mojolearn_estimator_notice(family, state, i, buf, size, length, category, nil)
		})
	m.warnings = append(m.warnings, found...)
	return err
}

// (categoryName, a notice category's Python class, is generated into estimators_generated.go from the manifest's
// notice_categories: was a hand table here)

// resultNotices are the warnings a RESULT carries (ABI 11, mojolearn_result_notice: a function call's or a method's,
// in the order Python raises them): notice 0, 1, ... until *category is -1. One call when there are none (the past-the-
// end answer); two per warning (its length, then its text). A RESULT read takes no lock.
func resultNotices(result C.int64_t) ([]Warning, error) {
	return readWarnings("result_notice", -1,
		func(i C.int64_t, buf *C.char, size C.int64_t, length, category *C.int64_t) C.int64_t {
			return C.mojolearn_result_notice(result, i, category, buf, size, length)
		})
}

// refusedNotices are the warnings a function gave before the refusal this thread holds (mojolearn_core_last_error_result
// carries them); the caller is locked to that thread. The refusal path only; a refused read answers none.
func refusedNotices() []Warning {
	var refusal C.int64_t
	if C.mojolearn_core_last_error_result(&refusal) != 0 || refusal == 0 {
		return nil
	}
	defer C.mojolearn_result_free(refusal)
	found, _ := resultNotices(refusal)
	return found
}

// splitCall sorts a method's options into its sample weights and its keywords; an Args struct gives one keyword per
// field given (its type the method's own, md.args), an Arg value is made the core's by the struct's field of its name,
// else by its Go type (lane thin6-g1; lane go-api).
func splitCall(md *methodInfo, opts []CallOption) (Array, []string, []Value, error) {
	var weight Array
	var keys []string
	var values []Value
	for _, o := range opts {
		if o.isW {
			weight = o.weight
			continue
		}
		if o.isA {
			continue // a keyword array: the array block's (fitArrays)
		}
		if o.args != nil {
			name := "the method"
			if md != nil {
				name = md.name
			}
			var err error
			if keys, values, err = argsValues(md.argSet(), name, o.args, keys, values); err != nil {
				return nil, nil, nil, err
			}
			continue
		}
		v := o.value
		if o.pending {
			var err error
			if v, err = md.argSet().valueOf(o.key, o.raw); err != nil {
				return nil, nil, nil, err
			}
		}
		keys = append(keys, o.key)
		values = append(values, v)
	}
	return weight, keys, values, nil
}

// fit runs a fit method (fit, fit_predict, fit_transform, partial_fit) on the model's state: X, y and the weights
// as the caller holds them (the core casts a non-float32 array once), y's class labels encoded by the core, the
// method's keywords checked by the core at their stages. Returns the training rows' output of a fit that has one.
func (m *Model) fit(md *methodInfo, x, y Array, opts []CallOption) (Array, error) {
	if m == nil {
		return nil, nilModel()
	}
	if s, ok := x.(*CSR); ok && s != nil && md.sparseSame && md.op == opFit && md.fitOutput != 0 {
		// lane w481: a fit output of a *CSR X that keeps its sparse form (Log1pTransformer's, TotalCountNormalizer's
		// FitTransform) is the *CSR Transform answers, from ONE fit call with no dst and a RESULT (sparseCall -> callKeep,
		// op FIT with the fit output in the flags); the dense dst sized below is refused by the core for a sparse X
		return m.sparseCall(md, s, y, opts)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	xv, err := givenViewOf(x)
	if err != nil {
		return nil, err
	}
	yv, err := givenViewOf(y)
	if err != nil {
		return nil, err
	}
	weight, keys, values, err := splitCall(md, opts)
	if err != nil {
		return nil, err
	}
	wv, err := givenViewOf(weight)
	if err != nil {
		return nil, err
	}
	// every view's descriptor buffers (a CSR's three slices) pinned for the call: X's, and y's and the weights' too,
	// since any Array may be a CSR (an unpinned Go pointer inside the descriptor is a cgo panic)
	var pin runtime.Pinner
	defer pin.Unpin()
	pinViews(&pin, xv, yv, wv)
	// the fit's keyword arrays and the arrays it takes by name (KeywordArrays), in the call's array block
	b, err := blockOf(opts, &pin)
	if err != nil {
		return nil, err
	}
	// lane behind-c-a (E1): EVERY fit and partial step is ONE mojolearn_member_call_named (invoke: a fit's warnings
	// asked, MOJOLEARN_CALL_NOTICES, and its y word yFitWord), y AS THE CALLER HOLDS IT (routed by the core), the
	// keywords (ESTIMATOR / TREE / BYTES values through handles), the array block and, for a fit output, its dst.
	// (Deleted: the choice among mojolearn_member_fit, fitArrays, the dynamic call's detour and the named call by
	// packed.takesHandles and the options' arrays: the core takes every form through the one entry.)
	flags := C.int64_t(C.MOJOLEARN_CALL_NOTICES)
	var out Array
	var d dstBlock
	if md.op == opFit && md.fitOutput != 0 {
		// the training rows' output in the form the core presents (mojolearn_member_call_form, E2: the fit's own op,
		// the fit output in the query field, X and y as the fit passes them); a RESULT form answered from the RESULT
		var view arrayView
		var viaResult bool
		out, view, viaResult, _, err = m.output(opFit, C.int64_t(md.fitOutput), xv, yv, len(keys), false)
		if err != nil {
			return nil, err
		}
		if viaResult {
			out, err = m.resultOutput(md.op, C.int64_t(md.fitOutput)|C.MOJOLEARN_CALL_NOTICES, xv, yv, wv,
				keys, values, b, &pin)
			if err != nil {
				return nil, err
			}
			m.fitted = true
			return out, m.readWarnings(C.int64_t(m.state.Load()))
		}
		d = m.oneDst(view, C.int64_t(view.rank), &pin)
		flags |= C.int64_t(md.fitOutput)
	}
	op := int64(opFit)
	if md.op == opPartialFit {
		op = opPartialFit
	}
	if _, _, err = m.invoke(op, flags, xv, yv, wv, keys, values, b, d, &pin, false, false); err != nil {
		return nil, err
	}
	m.fitted = true
	if err := m.readWarnings(C.int64_t(m.state.Load())); err != nil {
		return nil, err
	}
	return out, nil
}

// xStrided is X AS THE CALL PASSES IT (lane adapters-thin, row 22): a dense row-major rank-3 Tensor (n x t x f, a
// sequence model's X) as ONE `mojolearn_strided` descriptor of rank 3 (MOJOLEARN_LAYOUT_STRIDED), pinned for the
// call with its data; the core reads it as n rows of t * f with t steps. Any other X as it is. (Deleted: the
// MOJOLEARN_X_STEPS(t) word in the calls' flags.)
func xStrided(xv arrayView, pin *runtime.Pinner) arrayView {
	if len(xv.extents) != 3 {
		return xv
	}
	return tensorStrided(xv, pin)
}

// weightStrided is sample_weight AS THE CALL PASSES IT (lane w39-owners; capi/mojolearn_core.h NULL RULES, as the Mojo
// adapter's _Weights): a dense matrix of more than one column (a sequence estimator's (n_records, max_length), one
// weight a step) as ONE rank-2 `mojolearn_strided` descriptor (MOJOLEARN_LAYOUT_STRIDED), pinned for the call with
// its data, so the core reads its shape and refuses it for an estimator that takes one weight a row in words naming
// that shape. Was: rows*cols elements as a plain vector, which such an estimator refused in its length words. A vector,
// a described or a sparse weight as it is. Layout words only; the core decides.
func weightStrided(wv arrayView, pin *runtime.Pinner) arrayView {
	if !wv.matrix || wv.absent || wv.ptr == nil || wv.cols <= 1 || wv.dtype&^0xff != 0 {
		return wv
	}
	d := describe(wv.ptr, wv.dtype, 0, wv.rows, wv.cols)
	// cgo: d (Go memory handed to C) holds the weights' data pointer, so both are pinned (as tensorStrided)
	pin.Pin(wv.ptr)
	pin.Pin(d)
	out := wv
	out.ptr = unsafe.Pointer(d)
	out.dtype = C.MOJOLEARN_LAYOUT_STRIDED
	return out
}

// tensorStrided is a dense row-major Tensor of rank 3 or more as ONE `mojolearn_strided` descriptor
// (MOJOLEARN_LAYOUT_STRIDED), pinned for the call with its data; any other view as it is.
func tensorStrided(xv arrayView, pin *runtime.Pinner) arrayView {
	if !xv.tensor || len(xv.extents) < 3 || xv.ptr == nil || xv.dtype&^0xff != 0 {
		return xv
	}
	extents := make([]int64, len(xv.extents))
	for k, e := range xv.extents { // driver-loop: over the axes (at most 8)
		extents[k] = int64(e)
	}
	d := describe(xv.ptr, int64(xv.dtype), 0, extents...)
	// cgo: d (Go memory handed to C) holds X's data pointer, so that buffer is pinned too (a Go pointer stored in Go
	// memory passed to C must be pinned; a dense X passed directly as an argument needs no pin, this one does: thin-g1
	// audit). Pin is a no-op for C memory.
	pin.Pin(xv.ptr)
	pin.Pin(d)
	out := xv
	out.ptr = unsafe.Pointer(d)
	out.dtype = C.MOJOLEARN_LAYOUT_STRIDED
	return out
}

// describe is THE ONE ARRAY DESCRIPTION (header `mojolearn_strided`; lane thin9-g1: the four copies that wrote its
// words, a sequence X's, a BoolMatrix', a table piece's and a float32 value's, merged): a dense row-major array of dtype
// at data with these extents (at most 8), size bytes per element (0: the dtype's own). The caller pins data and the
// descriptor (Go memory handed to C). Once per array per call.
func describe(data unsafe.Pointer, dtype, size int64, extents ...int64) *C.mojolearn_strided {
	d := &C.mojolearn_strided{data: data, dtype: C.int64_t(dtype), rank: C.int64_t(len(extents)), unit: -1}
	ext := [8]*C.int64_t{&d.extent0, &d.extent1, &d.extent2, &d.extent3, &d.extent4, &d.extent5, &d.extent6, &d.extent7}
	str := [8]*C.int64_t{&d.stride0, &d.stride1, &d.stride2, &d.stride3, &d.stride4, &d.stride5, &d.stride6, &d.stride7}
	step := size
	if step <= 0 {
		step = elemSize(dtype)
	}
	for k := len(extents) - 1; k >= 0; k-- { // driver-loop: over the axes (at most 8), last first
		*ext[k], *str[k] = C.int64_t(extents[k]), C.int64_t(step)
		step *= max(extents[k], 1)
	}
	return d
}

// output asks the core for THE PRESENTED FORM of op's output in a call of these flags on this X and y (ABI 14, lane
// adapters2; core-labels-out rows 5, 7: mojolearn_member_output_form: rows, cols, dtype, rank, extents, call form; a
// method without X is asked for y's rows; y's dtype word for a fit output) and allocates it once: a Matrix of the
// core's dtype (a class-coded output of a fit on numeric labels: the labels' own dtype), a Tensor for rank 3. viaResult:
// the core answers the output in a RESULT field (TEXT labels: MOJOLEARN_CALL_FORM_RESULT), nothing allocated. The
// caller holds m.mu. (Deleted: the generated dtype and the labels dtype rule, labelsOf's map through classes_.)
//
// nKeywords: the keyword count the call passes (an answer its keywords size, MOJOLEARN_CALL_FORM_KEYWORDS: the
// spherical transforms' pairs=True, is then formed MOJOLEARN_CALL_FORM_RESULT by the core and read from the RESULT;
// without keywords it is the dst the form names, written by the core straight into it).
func (m *Model) output(op int64, flags C.int64_t, xv, yv arrayView, nKeywords int, keep bool) (Array, arrayView, bool, C.int64_t, error) {
	form, err := m.presentedForm(op, flags, xv, yv, nKeywords, keep)
	if err != nil {
		return nil, arrayView{}, false, 0, err
	}
	if form[7] == C.MOJOLEARN_CALL_FORM_RESULT {
		return nil, arrayView{}, true, 0, nil
	}
	if form[3] >= 3 {
		a, v, err := newTensorOf(DType(form[2]), []int{int(form[4]), int(form[5]), int(form[6])})
		v.rank = int64(form[3])
		return a, v, false, form[8], err
	}
	a, v, err := newMatrixOf(DType(form[2]), int64(form[0]), int64(form[1]))
	v.rank = int64(form[3])
	return a, v, false, form[8], err
}

// presentedForm is the ask of `output` alone, nothing allocated (lane thin3-g1: the list form sizes its own parts):
// lane behind-c-a (E2) ONE mojolearn_member_call_form with the call's own op, flags, X (a rank-3 Tensor as the strided
// descriptor the call passes), y (its dtype word as the call passes it: a fit's yFitWord) and keyword count; the first
// eight of its words (rows, cols, dtype, rank, three extents, call form). (Deleted: the choice between
// mojolearn_member_output_form and _output_form_x, the mojolearn_member_y_word call for a *Table y, a described y's
// element word, the targets, the Y_MATRIX bit and X-less rows rules of this ask: the core makes the ask.) The caller
// holds m.mu.
//
// Audit adopt-go-cpp (a steady-state predict is ONE core call): the answer of a plain call (no y, no query word, no
// warnings asked, not a fit; X a dense numeric Matrix or rank-3 Tensor with no descriptor of its own) is kept on the
// model by formKey and reused while no call that may change a state has run since (formGen: a fit, set_params,
// set_attribute, a function call, any call with a query word or asking warnings). Any other ask is made every time.
func (m *Model) presentedForm(op int64, flags C.int64_t, xv, yv arrayView, nKeywords int, keep bool) ([9]C.int64_t, error) {
	cacheable := keep && nKeywords == 0 && op != opFit && op != opPartialFit && flags == 0 && yv.absent && !xv.absent && len(xv.pins) == 0 &&
		xv.dtype&^0xff == 0 && DType(xv.dtype) != Text && len(xv.extents) <= 3
	var key formKey
	gen := formGen.Load()
	if cacheable {
		key = formKey{op: op, flags: int64(flags), rows: xv.rows, cols: xv.cols, dtype: xv.dtype}
		if len(xv.extents) == 3 {
			key.e0, key.e1, key.e2 = int64(xv.extents[0]), int64(xv.extents[1]), int64(xv.extents[2])
		}
		for i := 0; i < m.nForms; i++ { // small-loop(the model's few kept forms)
			if e := &m.forms[i]; e.key == key && e.gen == gen {
				return e.form, nil
			}
		}
	}
	family := C.int64_t(m.family)
	state := C.int64_t(m.state.Load())
	var pin runtime.Pinner
	defer pin.Unpin()
	pinViews(&pin, xv, yv) // (a *Table / CSR / described view's buffers, read by the core for this ask)
	xs := xStrided(xv, &pin)
	yword := C.int64_t(yv.dtype)
	if op == opFit {
		yword = yFitWord(yv)
	}
	// (lane adopt-go-cpp: the form's words are the model's scratch, the call made here on one OS thread: a local array
	// handed to C and the closure of m.do were two allocations per predict)
	wide := &m.scratch.form
	var form [9]C.int64_t
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	if cacheable {
		flags |= C.MOJOLEARN_CALL_KEEP_FORM
	}
	if rc := C.mojolearn_member_call_form(family, state, C.int64_t(op), flags, xs.ptr, C.int64_t(xv.rows),
		C.int64_t(xv.cols), C.int64_t(xs.dtype), yv.ptr, C.int64_t(yv.rows), C.int64_t(yv.cols), yword,
		C.int64_t(nKeywords), &wide[0]); rc != 0 {
		return form, lastError("member_call_form", int64(rc))
	}
	copy(form[:], wide[:8])
	if cacheable && wide[16] < 0 {
		slot := m.nForms
		if slot == formSlots {
			slot = m.formNext
			m.formNext = (m.formNext + 1) % formSlots
		} else {
			m.nForms++
		}
		m.forms[slot] = formEntry{key: key, gen: gen, form: form}
		m.forms[slot].form[8] = -wide[16]
	}
	return form, nil
}

// resultOutput is an output the core answers in a RESULT field (TEXT labels): mojolearn_member_call_named with no dst,
// the RESULT's one output field read (a TEXT field as Labels) and the RESULT freed, b the call's array block. The
// caller holds m.mu and pinned the views' and b's buffers on pin.
func (m *Model) resultOutput(op int64, flags C.int64_t, xv, yv, wv arrayView, keys []string, values []Value,
	b arrayBlock, pin *runtime.Pinner) (Array, error) {
	result, _, err := m.invoke(op, flags, xv, yv, wv, keys, values, b, dstBlock{}, pin, false, true)
	if err != nil {
		return nil, err
	}
	if result == 0 {
		return nil, nil
	}
	defer C.mojolearn_result_free(result)
	out, err := resultOutputs(result, nil)
	if err != nil {
		return nil, err
	}
	for _, o := range out {
		if o.Sparse != nil { // a CSR RESULT (MOJOLEARN_RESULT_FORM_CSR) is one *CSR, itself an Array
			return o.Sparse, nil
		}
		if !o.Absent && !strings.HasPrefix(o.Name, "@") {
			return o.Array, nil
		}
	}
	return nil, nil
}

// queryFlags is mojolearn_member_call's flags: the method's query + 1, 0 for a method without one.
func (md *methodInfo) queryFlags() C.int64_t {
	if md.query >= 0 {
		return C.int64_t(md.query + 1)
	}
	return 0
}

// call runs a method whose output is one row per row of X (predict, transform, predict_proba, ...): the output in the
// form the core presents (mojolearn_member_output_form with the call's flags), allocated once here and written by the
// core; a model fitted on text labels predicts its Labels (the core writes them into a RESULT field). y is a
// TRANSFORM's labels (a label transformer, ABI 10: numbers or Labels), nil for every other method.
func (m *Model) call(md *methodInfo, x, y Array, opts []CallOption) (Array, error) {
	if m == nil {
		return nil, nilModel()
	}
	if s, ok := x.(*CSR); ok && s != nil && md.sparseSame {
		return m.sparseCall(md, s, nil, opts)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	xv, err := givenViewOf(x)
	if err != nil {
		return nil, err
	}
	yv, err := givenViewOf(y)
	if err != nil {
		return nil, err
	}
	weight, keys, values, err := splitCall(md, opts)
	if err != nil {
		return nil, err
	}
	wv, err := givenViewOf(weight)
	if err != nil {
		return nil, err
	}
	var pin runtime.Pinner
	defer pin.Unpin()
	pinViews(&pin, xv, yv, wv)
	// the arrays the method takes by name (KeywordArrays: IVFIndex.search's filter, Sequential.predict's graph), in
	// the call's array block, pinned for it (audit go-api: this path dropped them; nothing allocated when none)
	b, err := blockOf(opts, &pin)
	if err != nil {
		return nil, err
	}
	// ask, allocate, call: the same query word for the ask and the call (the core reads X's steps itself)
	flags := md.queryFlags()
	out, dv, viaResult, check, err := m.output(md.op, flags, xv, yv, len(keys), len(b.ptrs) == 0)
	if err != nil {
		return nil, err
	}
	if viaResult {
		return m.resultOutput(md.op, flags, xv, yv, arrayView{absent: true}, keys, values, b, &pin)
	}
	// lane behind-c-a (E1): ONE mojolearn_member_call_named for every call (deleted: mojolearn_member_call for a call
	// with no keyword, no array and X given, the choice between the two); lane adopt-go-cpp: its dst in the model's
	// scratch words (oneDst), nothing allocated for the call
	d := m.oneDst(dv, C.int64_t(dv.rank), &pin)
	d.check = check
	if _, _, err = m.invoke(md.op, flags, xv, yv, wv, keys, values, b, d, &pin, false, false); err != nil {
		if err != errStaleForm {
			return nil, err
		}
		again, av, againResult, _, ferr := m.output(md.op, flags, xv, yv, len(keys), false)
		if ferr != nil {
			return nil, ferr
		}
		if againResult {
			return m.resultOutput(md.op, flags, xv, yv, arrayView{absent: true}, keys, values, b, &pin)
		}
		d = m.oneDst(av, C.int64_t(av.rank), &pin)
		if _, _, err = m.invoke(md.op, flags, xv, yv, wv, keys, values, b, d, &pin, false, false); err != nil {
			return nil, err
		}
		return again, nil
	}
	return out, nil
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
	xv, err := givenViewOf(x)
	if err != nil {
		return 0, err
	}
	yv, err := givenViewOf(y)
	if err != nil {
		return 0, err
	}
	weight, keys, values, err := splitCall(md, opts)
	if err != nil {
		return 0, err
	}
	wv, err := givenViewOf(weight)
	if err != nil {
		return 0, err
	}
	var pin runtime.Pinner
	defer pin.Unpin()
	pinViews(&pin, xv, yv, wv)
	b, err := blockOf(opts, &pin) // (the arrays by name, in the call's array block: audit go-api)
	if err != nil {
		return 0, err
	}
	flags := md.queryFlags()
	// lane behind-c-a (E1): ONE mojolearn_member_call_named (deleted: mojolearn_member_call for a call with no keyword,
	// no array and X given)
	_, value, err := m.invoke(md.op, flags, xv, yv, wv, keys, values, b, dstBlock{}, &pin, true, false)
	if err != nil {
		return 0, err
	}
	return value, nil
}

// callScratch is THE WORDS OF ONE CALL kept on its model (lane adopt-go-cpp: lane behind-c-a's one named call made
// five small slices per predict, and every word handed to C escapes to the heap in Go 1.21 cgo): the one dst's
// extents, pointer, rank, dtype and shape pointer, the presented form's words, the call's value and its RESULT
// handle. Every call that uses them holds m.mu, so two goroutines never share them: calls on DIFFERENT models run
// at once with their own words, calls on one model one at a time (the header's ONE STATE ONE THREAD rule). Nothing
// here is allocated per call. Keep the scratch in its own allocation: cgo checks pointers in the backing
// object of the C pointer tables. Only the pinned destination and pinned extents belong in that object.
type callScratch struct {
	extents [2]C.int64_t
	dst     [1]unsafe.Pointer
	rank    [1]C.int64_t
	dtype   [1]C.int64_t
	shape   [1]*C.int64_t
	form    [C.MOJOLEARN_X_FORM_WORDS]C.int64_t
	value   C.double
	result  C.int64_t
}

// dstBlock is THE DST BLOCK of one call (mojolearn_member_call_named's n_dst, dsts, dst_ranks, dst_shapes,
// dst_dtypes): one entry per output buffer, each shape pointer and Go buffer pinned by the caller for the call. The
// zero value is no dst (NULL to the core).
type dstBlock struct {
	check  C.int64_t
	ptrs   []unsafe.Pointer
	ranks  []C.int64_t
	dtypes []C.int64_t
	shapes []*C.int64_t
}

// oneDst is the dst block of ONE output view at the rank the core presented (0 or above 2: 2, a rank-3 output being
// n rows of t * f, row-major: its Tensor's memory), in the model's scratch words (callScratch: nothing allocated).
// The caller holds m.mu; dv's buffer and the extents are pinned on pin for the call.
func (m *Model) oneDst(dv arrayView, rank C.int64_t, pin *runtime.Pinner) dstBlock {
	if rank <= 0 || rank > 2 {
		rank = 2
	}
	s := m.scratch
	s.extents[0], s.extents[1] = C.int64_t(dv.rows), C.int64_t(dv.cols)
	if dv.ptr != nil {
		pin.Pin(dv.ptr)
	}
	pin.Pin(&s.extents[0])
	s.dst[0], s.rank[0], s.dtype[0], s.shape[0] = dv.ptr, rank, C.int64_t(dv.dtype), &s.extents[0]
	return dstBlock{ptrs: s.dst[:], ranks: s.rank[:], dtypes: s.dtype[:], shapes: s.shape[:]}
}

// listDsts is the dst block of the list form's parts (lane thin3-g1: one dst per output, capi/mojolearn_core.h "THE
// LIST FORM IN PLACE"), each rows x cols at rank 2, every buffer and the extents pinned on pin. One small slice per
// word, once per list call (a fit's t outputs; the plain one-dst call uses oneDst).
func listDsts(views []arrayView, pin *runtime.Pinner) dstBlock {
	n := len(views)
	if n == 0 {
		return dstBlock{}
	}
	extents := make([]C.int64_t, 2*n)
	d := dstBlock{ptrs: make([]unsafe.Pointer, n), ranks: make([]C.int64_t, n), dtypes: make([]C.int64_t, n),
		shapes: make([]*C.int64_t, n)}
	pin.Pin(&extents[0])
	// driver-loop: over the call's dsts (the fit's outputs)
	for j, dv := range views {
		extents[2*j], extents[2*j+1] = C.int64_t(dv.rows), C.int64_t(dv.cols)
		if dv.ptr != nil {
			pin.Pin(dv.ptr)
		}
		d.ptrs[j], d.ranks[j], d.dtypes[j], d.shapes[j] = dv.ptr, 2, C.int64_t(dv.dtype), &extents[2*j]
	}
	return d
}

// invoke is THE ONE C CALL OF A MODEL'S METHODS (lane adopt-go-cpp, the call side collapsed as the Rust adapter's
// Estimator::invoke: lane behind-c-a left three copies of the pack, the block, the dst words, the C call and the error
// rule, callNamedDsts, callNamedBlock and callAdmit's own, which are this one): ONE mojolearn_member_call_named with
// op, flags, X as it passes (xStrided: a rank-3 X as ONE strided descriptor), y (a fit's or a partial step's with its
// one y word, yFitWord; any other call's as given), the weights, the keywords (packed here, none: nothing packed), the
// array block b, the dst block d, the call's value (asked when wantValue) and its RESULT. A call asking its warnings
// (MOJOLEARN_CALL_NOTICES) takes MOJOLEARN_NOTICED as success with warnings to read (m.noticed, readWarnings); any
// other non-zero answer is a refusal in the core's words, read on the same OS thread. keep: the RESULT handle is
// answered (the caller frees it); else one the core kept is freed here (a zero-width output's). The caller holds m.mu
// (the scratch words are the model's) and pinned on pin every buffer the views, b and d point at. Per call: the
// keywords' pack when there are any; no other allocation.
func (m *Model) invoke(op int64, flags C.int64_t, xv, yv, wv arrayView, keys []string, values []Value, b arrayBlock,
	d dstBlock, pin *runtime.Pinner, wantValue, keep bool) (C.int64_t, float64, error) {
	var p *packed
	if len(values) > 0 {
		var err error
		if p, err = pack(keys, values); err != nil {
			m.scratch.dst[0], m.scratch.shape[0] = nil, nil // (no output buffer held past a refused pack either)
			return 0, math.NaN(), err
		}
		defer p.free()
	}
	yword := C.int64_t(yv.dtype)
	if op == opFit || op == opPartialFit {
		yword = yFitWord(yv) // (lane adapters-thin, row 21: a fit's y carries the one y word)
	}
	noticed := flags&C.MOJOLEARN_CALL_NOTICES != 0
	if noticed {
		m.noticed = false
	}
	xs := xStrided(xv, pin)
	ws := weightStrided(wv, pin) // lane w39-owners: a matrix sample_weight described with its shape
	s := m.scratch
	s.value, s.result = C.double(math.NaN()), 0
	var valuePtr *C.double
	if wantValue {
		valuePtr = &s.value
	}
	var kPtr **C.char
	var aPtr *unsafe.Pointer
	var rPtr, dPtr *C.int64_t
	var sPtr **C.int64_t
	na := C.int64_t(len(b.ptrs))
	if na > 0 {
		aPtr, rPtr, dPtr, sPtr = &b.ptrs[0], &b.ranks[0], &b.dtypes[0], &b.shapes[0]
		if len(b.keys) > 0 {
			kPtr = &b.keys[0]
		}
	}
	var dstPtr *unsafe.Pointer
	var drPtr, ddPtr *C.int64_t
	var dsPtr **C.int64_t
	nd := C.int64_t(len(d.ptrs))
	if nd > 0 {
		dstPtr, drPtr, ddPtr, dsPtr = &d.ptrs[0], &d.ranks[0], &d.dtypes[0], &d.shapes[0]
	}
	// lane predict-cache: a dst sized from a kept presented form (presentedForm's formKept) is checked by the core in
	// the call (MOJOLEARN_CALL_CHECK_DST: a dst of other extents refused before anything is written), so a kept form
	// that turned out wrong never writes past a buffer; `flags` itself is unchanged (the formGen rule below reads it)
	callFlags := flags | d.check
	// the call and the read of its refusal text on one OS thread (the core keeps the text per thread)
	runtime.LockOSThread()
	rc := C.mojolearn_member_call_named(C.int64_t(m.family), C.int64_t(m.state.Load()), C.int64_t(op), xs.ptr,
		C.int64_t(xv.rows), C.int64_t(xv.cols), C.int64_t(xs.dtype), yv.ptr, C.int64_t(yv.rows), C.int64_t(yv.cols),
		yword, ws.ptr, C.int64_t(ws.rows*ws.cols), C.int64_t(ws.dtype), p.n(), p.keysPtr(), p.kindsPtr(),
		p.numbersPtr(), p.integersPtr(), p.textsPtr(), p.tuplesPtr(), p.handlesPtr(), na, kPtr, aPtr, rPtr, sPtr, dPtr,
		nd, dstPtr, drPtr, dsPtr, ddPtr, callFlags, valuePtr, &s.result)
	var err error
	switch {
	case rc == 0:
	case noticed && rc == C.MOJOLEARN_NOTICED:
		m.noticed = true
	case rc == C.MOJOLEARN_FORM_STALE:
		m.ownChanged()
		err = errStaleForm
	default:
		err = lastError("call_named", int64(rc))
		if op == opFit || op == opPartialFit {
			// a refused fit: the warnings its members gave before the refusal are the model's (Warnings): the
			// state's mask carries MOJOLEARN_CALL_NOTICES while it holds some. The refusal is the one answered
			m.warnings = nil
			var mask C.int64_t
			if m.notices && C.mojolearn_member_capabilities(C.int64_t(m.family), C.int64_t(m.state.Load()), &mask,
				nil, nil) == 0 && mask&C.MOJOLEARN_CALL_NOTICES != 0 {
				_ = m.readNotices(C.int64_t(m.state.Load()))
			}
		}
	}
	runtime.UnlockOSThread()
	switch {
	case flags != 0:
		m.ownChanged() // (a query word or warnings asked: a method that may change the state; presentedForm)
	case opKeepsState(op): // (the manifest's ops_keep_state, generated; was a list of op words here)
	default:
		m.ownChanged() // (a fit, a partial step, any other op)
	}
	result, value := s.result, float64(s.value)
	s.result, s.dst[0], s.shape[0] = 0, nil, nil // (the scratch keeps no output buffer alive past the call)
	if err != nil || !keep {
		if result != 0 {
			C.mojolearn_result_free(result)
		}
		if err != nil {
			return 0, math.NaN(), err
		}
		return 0, value, nil
	}
	return result, value, nil
}

// callResult runs a method whose outputs the core keeps in a RESULT (form "result": several or data-sized outputs, a
// splitter's folds, get_feature_names_out's names, a fit whose output width is known only after it) with
// mojolearn_member_call_named and no dst, then copies every field of the RESULT once, by name, into Outputs (a TEXT
// field as Labels) and frees it. x and y may be nil (a method without X; a splitter without y).
// (Deleted, lane behind-c-a E1: fitArrays, the fit given keyword arrays through mojolearn_member_call_named: Model.fit
// makes every fit that one call with its array block.)

// sparseCall (lane wire-gen2; C60 "output" "same" / "csr", contract A3.6): a method whose result keeps a sparse X's
// form, called with the *CSR as X and its answer kept in a RESULT: the fields data, indices, indptr and shape, each
// copied once (an absent structure field is X's own: the result shares X's structure). Decoding, never computing. y:
// a fit's y (md.op opFit: callKeep makes the fit, its fit output in the flags, and leaves the model fitted), nil for
// any other method.
func (m *Model) sparseCall(md *methodInfo, x *CSR, y Array, opts []CallOption) (Array, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	result, err := m.callKeep(md, x, y, opts)
	if err != nil {
		return nil, err
	}
	if result == 0 {
		return nil, newError("RuntimeError", "mojolearn: "+md.name+" answered no RESULT for a sparse X")
	}
	defer C.mojolearn_result_free(result)
	out := &CSR{Rows: x.Rows, Cols: x.Cols, Indptr: x.Indptr, Indices: x.Indices, Canonical: x.Canonical}
	// lane behind-c-a: each CSR part read ONCE in the CSR's element type, converted by the core (fieldAs:
	// mojolearn_result_get's dst dtype); an absent part is X's own. (Deleted: the read of every field in its stored
	// dtype and float64sOf / int64sOf, this runtime's conversion loops over the elements.)
	// (lane fields-form: the parts from the RESULT's one read, each as stored when in the CSR's type, else converted by
	// the core by name; was a sizing and a copy call per part)
	read, err := readResult(result)
	if err != nil {
		return nil, err
	}
	if out.Data, err = readAs[float64](read, "data"); err != nil {
		return nil, err
	}
	if v, err := readAs[int64](read, "indices"); err != nil {
		return nil, err
	} else if v != nil {
		out.Indices = v
	}
	if v, err := readAs[int64](read, "indptr"); err != nil {
		return nil, err
	} else if v != nil {
		out.Indptr = v
	}
	if s, err := readAs[int64](read, "shape"); err != nil {
		return nil, err
	} else if len(s) == 2 {
		out.Rows, out.Cols = int(s[0]), int(s[1])
	}
	if out.Data == nil {
		out.Data = []float64{}
	}
	return out, nil
}

// fieldAs is RESULT field cname read in T's dtype, CONVERTED BY THE CORE (mojolearn_result_get's dst dtype: one copy,
// no loop here), or nil when the RESULT holds no such field or its value is None (asked by its size first). Lane
// behind-c-a.
func fieldAs[T int64 | float64](result C.int64_t, cname *C.char) ([]T, error) {
	var rows, cols, dt C.int64_t
	if C.mojolearn_result_get(result, cname, nil, 0, -1, &rows, &cols, &dt) != 0 || dt == C.MOJOLEARN_DTYPE_NONE {
		return nil, nil
	}
	width := int64(cols)
	if cols == C.MOJOLEARN_COLS_ZERO_WIDTH {
		width = 0
	} else if width == 0 {
		width = 1
	}
	n := int64(rows) * width
	out := make([]T, n)
	if n == 0 {
		return out, nil
	}
	want := C.int64_t(dtypeOf[T]())
	ptr := unsafe.Pointer(unsafe.SliceData(out))
	err := ccall("result_get", func() C.int64_t {
		return C.mojolearn_result_get(result, cname, ptr, C.int64_t(n*8), want, &rows, &cols, &dt)
	})
	if err != nil {
		return nil, err
	}
	return out, nil
}

func (m *Model) callResult(md *methodInfo, x, y Array, opts []CallOption) (Outputs, error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	result, err := m.callKeep(md, x, y, opts)
	if err != nil {
		return nil, err
	}
	if result == 0 {
		return Outputs{}, nil
	}
	defer C.mojolearn_result_free(result)
	out, err := resultOutputs(result, nil)
	if err != nil {
		return nil, err
	}
	return withNotices(out, result, m, md.op == opFit) // (callKeep read a fit's own warnings)
}

// callRagged runs a method of a RAGGED X (thin4-g1, after thin3-core row 31: the manifest's "ragged", a tokenizer's
// EncodeBatch / DecodeBatch / Train): each item one entry of the call's array list named "X" (a view of the caller's
// slice, pinned for the call: no copy, no join), no X and no y; the core joins them and answers a RESULT, read as
// callResult reads it. (Deleted: Ragged / RaggedIDs, the caller's join into one 1 x total X and its lengths y.)
func callRagged[T uint8 | int64](m *Model, md *methodInfo, items [][]T, opts []CallOption) (Outputs, error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	_, keys, values, err := splitCall(md, opts)
	if err != nil {
		return nil, err
	}
	var pin runtime.Pinner
	defer pin.Unpin() // (unpins everything pinned below, on every path)
	dtype := C.int64_t(C.MOJOLEARN_DTYPE_I64)
	var zero T
	if any(zero) == any(uint8(0)) {
		dtype = C.MOJOLEARN_DTYPE_U8
	}
	n := len(items)
	b := arrayBlock{keys: make([]*C.char, n), ptrs: make([]unsafe.Pointer, n), ranks: make([]C.int64_t, n),
		dtypes: make([]C.int64_t, n), shapes: make([]*C.int64_t, n)}
	lengths := make([]C.int64_t, n)
	if n > 0 {
		pin.Pin(&lengths[0])
	}
	x := keyCString("X")
	// driver-loop: over the call's items (one descriptor each, no copy)
	for i, it := range items {
		b.keys[i] = x
		if len(it) > 0 {
			b.ptrs[i] = unsafe.Pointer(unsafe.SliceData(it))
			pin.Pin(b.ptrs[i])
		} else {
			// an empty item is GIVEN and empty (givenViewOf's rule): non-NULL, never an absent array (was NULL)
			b.ptrs[i] = unsafe.Pointer(&emptyGiven[0])
		}
		lengths[i] = C.int64_t(len(it))
		b.ranks[i] = 1
		b.shapes[i] = &lengths[i]
		b.dtypes[i] = dtype
	}
	// (lane thin8-g1: the one call is Model.callMethod's invoke, as every named call's; was its own copy here)
	none := arrayView{absent: true}
	result, _, err := m.callMethod(md, none, none, none, keys, values, b, &pin)
	if err != nil {
		return nil, err
	}
	if result == 0 {
		return Outputs{}, nil
	}
	defer C.mojolearn_result_free(result)
	out, err := resultOutputs(result, nil)
	if err != nil {
		return nil, err
	}
	return withNotices(out, result, m, md.readsNotices())
}

// withNotices appends the RESULT's warnings to out (one entry, Outputs.Warnings reads it) and, for a method's RESULT
// (m not nil), keeps them as the model's last warnings (Model.Warnings), as Python raises them at that call. after: the
// call already read its own warnings into the model's (a fit, a partial step, a method of form self: readWarnings),
// so the RESULT's follow them (audit go-api: they replaced them).
func withNotices(out Outputs, result C.int64_t, m *Model, after bool) (Outputs, error) {
	ws, err := resultNotices(result)
	if err != nil {
		return nil, err
	}
	if len(ws) == 0 {
		return out, nil
	}
	if m != nil && after {
		m.warnings = append(m.warnings, ws...)
	} else if m != nil {
		m.warnings = ws
	}
	return append(out, Output{Absent: true, Warnings: ws}), nil
}

// callTuple runs a method of call form "result" whose outputs Python returns as a TUPLE (ABI 11: several outputs, as
// kneighbors' (distances, indices); a rows method without X or sized by its keywords, as sample or a forecaster's
// predict): mojolearn_member_call_named with n_dst 0 and a RESULT, then each output of md.outputs read once by name,
// in that order. An output the call did not give (return_distance=False) is nil.
func (m *Model) callTuple(md *methodInfo, x, y Array, opts []CallOption) ([]Array, error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	result, err := m.callKeep(md, x, y, opts)
	if err != nil {
		return nil, err
	}
	out := make([]Array, len(md.outputs))
	if result == 0 {
		return out, nil
	}
	defer C.mojolearn_result_free(result)
	// (lane fields-form: the RESULT's one read names its fields and serves each output; was a count call, two name
	// calls per field and three get / shape calls per output)
	read, err := readResult(result)
	if err != nil {
		return nil, err
	}
	// the RESULT's warnings (ABI 11) kept as the model's last (Model.Warnings): a tuple has no place for them
	ws, err := resultNotices(result)
	if err != nil {
		return nil, err
	}
	if len(ws) > 0 {
		m.warnings = ws
	}
	// driver-loop: over the method's outputs (one to a few)
	for i, name := range md.outputs {
		k, ok := read.index[name]
		if !ok || k >= read.count() {
			continue // (not a public field of this RESULT: an output the call did not give)
		}
		if out[i], err = read.fieldAt(k); err != nil {
			return nil, err
		}
	}
	return out, nil
}

// outputAs is one part of callTuple as the generated method's type (the manifest's dtype): nil stays nil (an output
// the call did not give); another type is refused in words (the generated files and the library disagree).
func outputAs[T Number](a Array, name string) (*Matrix[T], error) {
	if a == nil {
		return nil, nil
	}
	if m, ok := a.(*Matrix[T]); ok {
		return m, nil
	}
	return nil, newError("RuntimeError", fmt.Sprintf("mojolearn: output %s is %T, not *Matrix[%T]: regenerate the "+
		"Go files from this library's schema", name, a, *new(T)))
}

// callKeep is the one call of callResult / callTuple (the caller holds m.mu): the RESULT handle the core keeps (0:
// none), which the caller frees.
func (m *Model) callKeep(md *methodInfo, x, y Array, opts []CallOption) (C.int64_t, error) {
	op := md.op
	xv, err := givenViewOf(x)
	if err != nil {
		return 0, err
	}
	yv, err := givenViewOf(y)
	if err != nil {
		return 0, err
	}
	weight, keys, values, err := splitCall(md, opts)
	if err != nil {
		return 0, err
	}
	wv, err := givenViewOf(weight)
	if err != nil {
		return 0, err
	}
	var pin runtime.Pinner
	defer pin.Unpin()
	pinViews(&pin, xv, yv, wv)
	b, err := blockOf(opts, &pin) // (the arrays by name, in the call's array block: audit go-api)
	if err != nil {
		return 0, err
	}
	flags := md.queryFlags()
	if op == opFit {
		// a FIT method whose outputs are a RESULT (ABI 10): the flags' query field is its fit_output; it asks for its
		// warnings as every fit does (MOJOLEARN_CALL_NOTICES, ABI 15)
		flags = C.int64_t(md.fitOutput) | C.MOJOLEARN_CALL_NOTICES
	}
	result, _, err := m.invoke(op, flags, xv, yv, wv, keys, values, b, dstBlock{}, &pin, false, true)
	if err != nil {
		return 0, err
	}
	if op == opFit {
		m.fitted = true
		if err := m.readWarnings(C.int64_t(m.state.Load())); err != nil {
			if result != 0 {
				C.mojolearn_result_free(result)
			}
			return 0, err
		}
	}
	return result, nil
}

// The capacity of a RESULT's first read (lane fields-form): a RESULT of up to readFields fields and readNames name
// bytes is read whole in ONE mojolearn_result_read call, a larger one in two (the first answers the sizes).
const (
	readFields = 16
	readNames  = 1024
	fieldWords = int(C.MOJOLEARN_RESULT_FIELD_WORDS)
)

// resultRead is THE ONE READ OF A RESULT (lane fields-form; capi/mojolearn_core.h mojolearn_result_read): its form
// words, then the directory of its public fields (in its order) and of its '@' form fields ("@form", "@handles",
// "@names", "@nesting", "@present", "@given.<output>", ...): dtype, rank, extents, stored bytes and their address. Each
// listed field is copied once from those bytes with no further C call (field); a field it does not list is read by
// name as before. (Was mojolearn_result_form, then two mojolearn_result_name and two to three get / shape calls per
// field, and each form field by name.)
type resultRead struct {
	result C.int64_t
	form   [8]C.int64_t
	words  []C.int64_t
	names  []string
	index  map[string]int
}

// readResultRaw is the read with no refusal read of its own (lastError uses it): the return code of the refused call.
func readResultRaw(result C.int64_t) (*resultRead, C.int64_t) {
	b := newReadBuffers()
	rc := C.mojolearn_result_read(result, &b.form[0], &b.words[0], readFields, b.namesPtr(), readNames)
	if rc != 0 {
		return nil, rc
	}
	return b.finish(result)
}

// readBuffers is the first read's buffers (lane fields-form): the form words, readFields fields' words, readNames
// name bytes, filled by mojolearn_result_read or by the answer-and-read entries (mojolearn_estimator_present_read /
// _get_params_read) with the call that answers.
type readBuffers struct {
	form  [8]C.int64_t
	words []C.int64_t
	names []byte
}

func newReadBuffers() *readBuffers {
	return &readBuffers{words: make([]C.int64_t, fieldWords*readFields), names: make([]byte, readNames)}
}

func (b *readBuffers) namesPtr() *C.char { return (*C.char)(unsafe.Pointer(&b.names[0])) }

// finish is the read from the first one already made into b: the second read only when the capacity was short (raw:
// the return code of a refused read).
func (b *readBuffers) finish(result C.int64_t) (*resultRead, C.int64_t) {
	form, words, names := b.form, b.words, b.names
	if form[6] == 0 {
		// (the capacity was short: the sizes the core answered, then the whole read)
		n := max(int(form[1]+form[4]), 1)
		b := max(int(form[5]), 1)
		words = make([]C.int64_t, fieldWords*n)
		names = make([]byte, b)
		rc := C.mojolearn_result_read(result, &form[0], &words[0], C.int64_t(n), (*C.char)(unsafe.Pointer(&names[0])), C.int64_t(b))
		if rc != 0 {
			return nil, rc
		}
		if form[6] == 0 {
			return nil, -1
		}
	}
	listed := int(form[1] + form[4])
	r := &resultRead{result: result, form: form, words: words[:fieldWords*listed], names: make([]string, listed),
		index: make(map[string]int, listed)}
	start := 0
	for i := 0; i < listed; i++ { // driver-loop: over the RESULT's fields, once per RESULT
		end := int(words[fieldWords*i])
		if end < start+1 || end > len(names) {
			return nil, -1
		}
		r.names[i] = string(names[start : end-1])
		r.index[r.names[i]] = i
		start = end
	}
	return r, 0
}

// readResult is the read, its refusal in the core's words.
func readResult(result C.int64_t) (*resultRead, error) {
	var r *resultRead
	err := ccall("result_read", func() C.int64_t {
		var rc C.int64_t
		r, rc = readResultRaw(result)
		return rc
	})
	return r, err
}

// count is the public field count; listed the public and form fields.
func (r *resultRead) count() int { return int(r.form[1]) }

// bytesAt is field i's stored bytes, copied once into a Go slice.
func (r *resultRead) bytesAt(i int) []byte {
	w := r.words[fieldWords*i:]
	n := int64(w[11])
	if n <= 0 || w[12] == 0 {
		return nil
	}
	b := make([]byte, n)
	C.ml_copy_from(unsafe.Pointer(unsafe.SliceData(b)), w[12], C.int64_t(n))
	return b
}

// text is a TEXT field of the read ("@handles", "@names", "@result_class", "@given.<output>", a refusal's parts) up
// to its first NUL, "" when the read does not list it or it is not TEXT (resultText's answer, no C call).
func (r *resultRead) text(name string) string {
	i, ok := r.index[name]
	if !ok || DType(r.words[fieldWords*i+1]) != Text {
		return ""
	}
	b := r.bytesAt(i)
	if n := strings.IndexByte(string(b), 0); n >= 0 {
		b = b[:n]
	}
	return string(b)
}

// field is field `name` as resultField answers it (fieldAt); a field the read does not list is read by name.
func (r *resultRead) field(name string) (Array, error) {
	if i, ok := r.index[name]; ok {
		return r.fieldAt(i)
	}
	return resultField(r.result, name, keyCString(name))
}

// fieldAt is field i as resultField answers it, its bytes copied ONCE from the address the read lists (no
// mojolearn call): the sizing words resultField asks are made from the listed rank and extents.
func (r *resultRead) fieldAt(i int) (Array, error) {
	w := r.words[fieldWords*i : fieldWords*(i+1)]
	rank, dt := w[2], w[1]
	shape := w[3:11]
	// mojolearn_result_get's rows / cols: rank 0 one value, rank 1 (n, 0), rank 2 (rows, cols) or zero-width (rows,
	// MOJOLEARN_COLS_ZERO_WIDTH), rank 3+ its first extent and the product of the rest; a TEXT field's cols its bytes
	rows, cols := C.int64_t(1), C.int64_t(0)
	switch {
	case DType(dt) == Text:
		rows, cols = max(w[3], 1), w[11]
	case rank == 0:
	case w[13] != 0:
		rows, cols = w[3], C.MOJOLEARN_COLS_ZERO_WIDTH
	case rank == 1:
		rows = w[3]
	default:
		rows, cols = w[3], 1
		for a := 1; a < int(rank) && a < 8; a++ {
			cols *= w[3+a]
		}
	}
	name := r.names[i]
	if int64(dt) >= 0 && int64(dt)&int64(C.MOJOLEARN_LAYOUT_DEVICE) != 0 {
		// lane w687 (L4; ABI 17): a field on the device (a run on CUDA / ROCm tensors given no output arrays): the
		// core's DLPack export, owned by a *DLPackTensor (Close frees it once). One bit test per field, once per RESULT
		cname := keyCString(name)
		var managed C.int64_t
		if err := ccall("result_dlpack", func() C.int64_t {
			return C.mojolearn_result_dlpack(r.result, cname, 0, &managed)
		}); err != nil {
			return nil, err
		}
		return OwnDLPack(*(*unsafe.Pointer)(unsafe.Pointer(&managed)), false), nil // (the int64 word as the C pointer it is)
	}
	stored, addr := w[11], w[12]
	a, err := shapedField(name, rank, rows, cols, dt, shape, func(ptr unsafe.Pointer, n C.int64_t) error {
		if n != stored || addr == 0 {
			// (bytes that do not match the stored size: read by name, as before)
			cname := keyCString(name)
			var rr, cc, dd C.int64_t
			return ccall("result_get", func() C.int64_t {
				return C.mojolearn_result_get(r.result, cname, ptr, n, -1, &rr, &cc, &dd)
			})
		}
		C.ml_copy_from(ptr, addr, n)
		return nil
	})
	if err == nil && a != nil && (dt == C.MOJOLEARN_DTYPE_DATETIME || dt == C.MOJOLEARN_DTYPE_TIMEDELTA) {
		// lane w20-forms (the light tier: a RESULT holding a resample's tick field failed the whole call): the int64
		// ticks with the unit word the directory lists beside them (word 14), as Julia and Python read them
		a = Ticks{Values: a, Kind: DType(dt), Unit: int64(w[14])}
	}
	return a, err
}

// readAs is field `name` in T's dtype: its stored bytes when stored as T (no C call), else fieldAs by name (the core
// converts once); nil when absent (the read lists every public and form field) or None.
func readAs[T int64 | float64](r *resultRead, name string) ([]T, error) {
	i, ok := r.index[name]
	if !ok {
		return nil, nil
	}
	w := r.words[fieldWords*i:]
	if w[1] == C.MOJOLEARN_DTYPE_NONE {
		return nil, nil
	}
	if w[1] == C.int64_t(dtypeOf[T]()) {
		n := int64(w[11]) / 8
		out := make([]T, n)
		if n > 0 && w[12] != 0 {
			C.ml_copy_from(unsafe.Pointer(unsafe.SliceData(out)), w[12], C.int64_t(8*n))
		}
		return out, nil
	}
	return fieldAs[T](r.result, keyCString(name))
}

// (Deleted, lane fields-form: resultNames, a RESULT's public names by a count call and two name calls each;
// resultRead lists them, names / index.)

// resultOutputs copies every PUBLIC field of a RESULT into Outputs, in the RESULT's order (a RESULT read takes no
// lock), less the names in skip (a function's outputs already read). THE ONE NESTED READER (lane adapters-thin, K1:
// mojolearn_result_form once): a CSR RESULT is one Output of its Sparse matrix; dotted names nest by the "@nesting"
// grammar (core/result_store.mojo), each top-level name one Output (a leaf as read, a container as Items / Map; the
// root "" listed: one Output named "" holding the list).
func resultOutputs(result C.int64_t, skip map[string]bool) (Outputs, error) {
	r, err := readResult(result)
	if err != nil {
		return nil, err
	}
	return r.outputs(skip)
}

// outputs is resultOutputs over the RESULT's one read (lane fields-form: the form, every field and the nesting from
// ONE mojolearn_result_read call, each field copied once from its stored bytes).
func (r *resultRead) outputs(skip map[string]bool) (Outputs, error) {
	form := r.form
	if form[0] == C.MOJOLEARN_RESULT_FORM_SHARED_TABLE {
		count := r.count()
		labels := make(Outputs, 0, count)
		if count > 0 {
			table, err := r.fieldAt(0)
			if err != nil {
				return nil, err
			}
			for _, name := range r.names[:count] {
				labels = append(labels, Output{Name: decodeSegment(name), Array: table})
			}
		}
		return Outputs{{Map: labels}}, nil
	}
	if form[0] == C.MOJOLEARN_RESULT_FORM_CSR {
		// a CSR RESULT is one Sparse matrix: its four parts each read ONCE in the CSR's element type (readAs: as stored
		// when so, else converted by the core; lane behind-c-a: deleted, float64sOf / int64sOf's conversion loops)
		s := &CSR{}
		var err error
		if s.Data, err = readAs[float64](r, "data"); err != nil {
			return nil, err
		}
		if s.Indices, err = readAs[int64](r, "indices"); err != nil {
			return nil, err
		}
		if s.Indptr, err = readAs[int64](r, "indptr"); err != nil {
			return nil, err
		}
		sh, err := readAs[int64](r, "shape")
		if err != nil {
			return nil, err
		}
		if len(sh) == 2 {
			s.Rows, s.Cols = int(sh[0]), int(sh[1])
		}
		return Outputs{{Sparse: s}}, nil
	}
	count := r.count()
	out := make(Outputs, 0, count)
	dotted := form[2] != 0
	// driver-loop: over the RESULT's fields (each copied from the one read, no call)
	for i := 0; i < count; i++ {
		name := r.names[i]
		if skip[name] {
			continue
		}
		a, err := r.fieldAt(i)
		if err != nil {
			return nil, err
		}
		out = append(out, Output{Name: name, Array: a, Absent: a == nil})
		dotted = dotted || strings.IndexByte(name, '.') >= 0
	}
	if !dotted {
		return out, nil
	}
	var nest resultNesting
	if form[2] != 0 {
		var err error
		if nest, err = r.nesting(); err != nil {
			return nil, err
		}
	}
	out = emptyMappings(nestOutputs(out, nest, ""), nest)
	if f, n := nest.formOf(""); f == C.MOJOLEARN_NESTING_LIST || f == C.MOJOLEARN_NESTING_TUPLE {
		out = Outputs{listedOutput("", out, f, n)}
	}
	return out, nil
}

// resultNesting is THE NESTING of one RESULT (its "@nesting" / "@nesting_forms" / "@nesting_counts" fields, read by
// name once): the paths whose form is not a mapping, each with its form (MOJOLEARN_NESTING_LIST / _TUPLE) and count.
type resultNesting struct {
	paths  []string
	forms  []int64
	counts []int64
}

// nesting is the three nesting fields of the RESULT's one read (lane fields-form: form fields of the same call, copied
// with no C call; was each read by name).
func (r *resultRead) nesting() (resultNesting, error) {
	var n resultNesting
	paths, err := r.field("@nesting")
	if err != nil {
		return n, err
	}
	switch p := paths.(type) {
	case Labels:
		n.paths = []string(p)
	case TextValue:
		n.paths = []string{string(p)}
	}
	// (the two int64 word fields as stored; lane behind-c-a: deleted int64sOf's loop)
	if n.forms, err = readAs[int64](r, "@nesting_forms"); err != nil {
		return n, err
	}
	if n.counts, err = readAs[int64](r, "@nesting_counts"); err != nil {
		return n, err
	}
	return n, nil
}

// formOf is the form of path (0: a mapping or an array, the default) and its count.
func (n resultNesting) formOf(path string) (int64, int) {
	for k, p := range n.paths { // small-loop(the RESULT's few nested paths)
		if p == path {
			var f, c int64
			if k < len(n.forms) {
				f = n.forms[k]
			}
			if k < len(n.counts) {
				c = n.counts[k]
			}
			return f, int(c)
		}
	}
	return 0, 0
}

// listedOutput is a list / tuple Output of count items from items named "0" .. (a missing item: an empty mapping).
func listedOutput(name string, items Outputs, form int64, count int) Output {
	o := Output{Name: name, Items: make([]Output, count), Tuple: form == C.MOJOLEARN_NESTING_TUPLE}
	for i := range o.Items { // small-loop(one container's items)
		o.Items[i] = Output{Name: strconv.Itoa(i), Map: Outputs{}}
	}
	for _, it := range items {
		if i, err := strconv.Atoi(it.Name); err == nil && i >= 0 && i < count {
			o.Items[i] = it
		}
	}
	return o
}

// nestOutputs places fields by their dotted names under prefix (moved, never copied): each top-level name one Output,
// a leaf as read (a listed rank-1 leaf its elements as numbers), a container a list / tuple (the nesting's form) or a
// mapping.
func nestOutputs(fields Outputs, nest resultNesting, prefix string) Outputs {
	var order []string
	leaves := map[string]Output{}
	children := map[string]Outputs{}
	for _, f := range fields {
		head, rest, found := strings.Cut(f.Name, ".")
		if _, seen := leaves[head]; !seen {
			if _, seen := children[head]; !seen {
				order = append(order, head)
			}
		}
		if found {
			f.Name = rest
			children[head] = append(children[head], f)
		} else {
			leaves[head] = f
		}
	}
	out := make(Outputs, 0, len(order))
	for _, key := range order {
		path := key
		if prefix != "" {
			path = prefix + "." + key
		}
		form, count := nest.formOf(path)
		if form == C.MOJOLEARN_NESTING_MAPPING {
			form = 0 // (an empty mapping: emptyMappings places it; a field below it is a mapping's)
		}
		kids, isContainer := children[key]
		name := decodeSegment(key) // (the caller's key the segment encodes; the path stays encoded for formOf)
		if !isContainer {
			leaf := leaves[key]
			leaf.Name = name
			// (a rank-1 field reads as an n x 1 Matrix here; a matrix of several columns or a Tensor is no listed leaf:
			// thin-g1 audit, as C++ / Rust test rank 1)
			var s []int
			if leaf.Array != nil {
				s = leaf.Array.Shape()
			}
			if form != 0 && (len(s) == 1 || (len(s) == 2 && s[1] == 1)) {
				// the grammar's leaf rule: a listed rank-1 field is its elements as a list / tuple of numbers
				vals := elementsOf[float64](leaf.Array)
				items := make(Outputs, len(vals))
				for i, v := range vals { // small-loop(one listed leaf's few elements)
					items[i] = Output{Name: strconv.Itoa(i), Scalar: v}
				}
				leaf = listedOutput(name, items, form, len(vals))
			}
			out = append(out, leaf)
			continue
		}
		inner := nestOutputs(kids, nest, path)
		if form != 0 {
			out = append(out, listedOutput(name, inner, form, count))
		} else {
			out = append(out, Output{Name: name, Map: inner})
		}
	}
	return out
}

// decodeSegment is a path segment as the caller's key it encodes, decoded by the core (C.mojolearn_result_key, THE
// KEY SEGMENTS beside MOJOLEARN_NESTING_MAPPING): the key's text, "True" / "False" / "None" for a mark. One C call per
// segment over its bytes in place; a segment the decoding leaves as it is (every name the core writes itself: its
// length unchanged) is answered as it is with no copy, any other with one buffer viewed as the string.
func decodeSegment(s string) string {
	seg := (*C.char)(unsafe.Pointer(unsafe.StringData(s)))
	var n C.int64_t
	if C.mojolearn_result_key(seg, C.int64_t(len(s)), nil, nil, nil, 0, &n) != 0 || int(n) == len(s) {
		return s
	}
	buf := make([]byte, int(n)+1)
	if C.mojolearn_result_key(seg, C.int64_t(len(s)), nil, nil, (*C.char)(unsafe.Pointer(&buf[0])),
		C.int64_t(len(buf)), &n) != 0 {
		return s
	}
	return unsafe.String(&buf[0], int(n))
}

// emptyMappings places THE EMPTY MAPPINGS of a RESULT (MOJOLEARN_NESTING_MAPPING, count 0: a path with no field of its
// own; core-forms AUDIT ADDENDA) into the nested Outputs as an Output whose Map is empty, not nil (a list's missing
// item is one already: listedOutput). Once per nested read, over its few listed paths.
func emptyMappings(out Outputs, nest resultNesting) Outputs {
	for k, p := range nest.paths { // small-loop(the RESULT's few nested paths)
		if p != "" && k < len(nest.forms) && nest.forms[k] == C.MOJOLEARN_NESTING_MAPPING {
			out = placeEmpty(out, strings.Split(p, "."))
		}
	}
	return out
}

// placeEmpty puts an empty mapping at the encoded path segs under out (a mapping's Map, a list's Items by index).
func placeEmpty(out Outputs, segs []string) Outputs {
	name := decodeSegment(segs[0])
	for i := range out { // small-loop(one level's few entries)
		if out[i].Name != name {
			continue
		}
		if len(segs) == 1 {
			if out[i].Map == nil && out[i].Items == nil && out[i].Array == nil {
				out[i].Map = Outputs{}
			}
			return out
		}
		if out[i].Items != nil {
			out[i].Items = placeEmpty(out[i].Items, segs[1:])
		} else {
			out[i].Map = placeEmpty(out[i].Map, segs[1:])
		}
		return out
	}
	if len(segs) == 1 {
		return append(out, Output{Name: name, Map: Outputs{}})
	}
	return append(out, Output{Name: name, Map: placeEmpty(Outputs{}, segs[1:])})
}

// names runs get_feature_names_out (op NAMES: the core answers it from the fitted shape, with no member call): its
// one TEXT field "names" as Labels.
func (m *Model) names(md *methodInfo, opts []CallOption) (Labels, error) {
	out, err := m.callResult(md, nil, nil, opts)
	if err != nil {
		return nil, err
	}
	o, ok := out.Get("names")
	if !ok {
		return nil, newError("RuntimeError", fmt.Sprintf("mojolearn: %s.%s answered no field \"names\"", m.name,
			md.name))
	}
	labels, ok := o.Array.(Labels)
	if !ok {
		return nil, newError("RuntimeError", fmt.Sprintf("mojolearn: %s.%s answered %T, not text", m.name, md.name,
			o.Array))
	}
	return labels, nil
}

// Attribute returns the fitted attribute of the Python estimator of the same name ("coef_", "classes_", ...) in
// the dtype the core stores it: a scalar as a 1 x 1 Matrix, a vector as a 1 x n Matrix, a text attribute (the
// classes_ of a fit on text labels) as Labels, a bool one as *BoolMatrix. The core refuses an unknown name in Python's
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

// AttributeDType is the dtype the core STORES the fitted attribute name in (mojolearn_estimator_attribute's sizing
// call: its dtype word, nothing copied), as the C interface reads it; Attribute answers the presented form, which may
// differ (classes_ of a fit on numeric labels in the labels' dtype). lane thin8-g1 (mrun-g1: Go read only the
// presented dtype). The core refuses an unknown name in Python's words.
func (m *Model) AttributeDType(name string) (DType, error) {
	if m == nil {
		return 0, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return 0, err
	}
	cn := keyCString(name)
	state := C.int64_t(m.state.Load())
	var rows, cols, dt C.int64_t
	err := m.do("attribute", func() C.int64_t {
		return C.mojolearn_estimator_attribute(m.cname, state, cn, nil, 0, -1, &rows, &cols, &dt)
	})
	return DType(dt), err
}

// SetAttribute ASSIGNS A FITTED ATTRIBUTE (Python's `model.components_ = values`; mojolearn_estimator_set_attribute):
// a's values converted once and copied by the core into the fitted state; the next call uses them (a matrix or vector
// by pointer, a Tensor of rank 3 or more or a BoolMatrix described). Only an attribute the core marks assignable
// (IncrementalPCA's components_, a CNN layer's gradients, BatchNorm's running statistics, Dropout's mask_,
// SkewedChi2Sampler's random_weights_, ...) is taken; any other is refused in AttributeError's words, a shape in
// ValueError's, a dtype in TypeError's.
func (m *Model) SetAttribute(name string, a Array) error {
	if m == nil {
		return nilModel()
	}
	var v arrayView
	if a != nil {
		var err error
		// (lane w675, item 3: givenViewOf, the one rule of a given empty array: a non-NULL address with no element, so
		// the core refuses an empty attribute by its shape, never as the absent one NULL means; was a.view(): NULL)
		if v, err = givenViewOf(a); err != nil {
			return err
		}
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return err
	}
	var pin runtime.Pinner
	defer pin.Unpin()
	v.pinTo(&pin)
	v = tensorStrided(v, &pin)
	cn := keyCString(name)
	state := C.int64_t(m.state.Load())
	defer m.ownChanged() // (the cached presented forms: presentedForm; runs before the deferred unlock)
	return m.do("estimator_set_attribute", func() C.int64_t {
		return C.mojolearn_estimator_set_attribute(m.cname, state, cn, v.ptr, C.int64_t(v.rows), C.int64_t(v.cols),
			C.int64_t(v.dtype))
	})
}

// attribute reads a fitted attribute in THE PRESENTED FORM the core answers (ABI 14, lane adapters2; core-labels-out
// rows 8, 9: mojolearn_estimator_attribute_form: kind, rank, extents, dtype; classes_ of a fit on numeric labels in the
// labels' dtype), copied once into the Go value of that form (the caller holds m.mu): None nil; texts Labels; bools
// *BoolMatrix; a scalar 1 x 1, a vector 1 x n, a matrix rows x cols Matrix; rank 3 a Tensor. A list attribute is read item
// by item (Items, OptionalItems), a state-valued one with AttributeModels. (Deleted: the rank and dtype taken from what is
// stored.)
func (m *Model) attribute(name string) (Array, error) {
	cn := keyCString(name) // an attribute name: interned (lane adapters-cost; was a malloc and a free per read)
	state := C.int64_t(m.state.Load())
	var form [6]C.int64_t
	err := m.do("attribute_form", func() C.int64_t {
		return C.mojolearn_estimator_attribute_form(m.cname, state, cn, &form[0])
	})
	if err != nil {
		return nil, err
	}
	kind, rank, dt := form[0], int(form[1]), form[5]
	if kind == C.MOJOLEARN_PRESENT_RESULT && DType(dt) == Text {
		// audit r8-go-py (round 8 KeywordLabelsTargets: ExtraTreesClassifier / GaussianProcessClassifier classes_ of
		// a fit on text, "an output of dtype 5 has no Go matrix type"): a CONTAINER attribute's form is
		// PRESENT_RESULT (read nested by attributeNested), while the plain read stays served (core/
		// member_container_result.mojo): its TEXT values are read as every TEXT attribute is, as Labels
		kind = C.MOJOLEARN_PRESENT_TEXTS
	}
	switch kind {
	case C.MOJOLEARN_PRESENT_NONE:
		return nil, nil
	case C.MOJOLEARN_PRESENT_LIST, C.MOJOLEARN_PRESENT_OPTIONAL, C.MOJOLEARN_PRESENT_STATE, C.MOJOLEARN_PRESENT_STATES:
		return nil, newError("TypeError", fmt.Sprintf("mojolearn: %s is a list or a fitted estimator: read it with "+
			"Present, OptionalItems or AttributeModels", name))
	}
	var rows, cols, sdt C.int64_t
	err = m.do("attribute", func() C.int64_t {
		return C.mojolearn_estimator_attribute(m.cname, state, cn, nil, 0, -1, &rows, &cols, &sdt)
	})
	if err != nil {
		return nil, err
	}
	n := int64(rows) * int64(cols)
	var out Array
	var ptr unsafe.Pointer
	var text []byte
	want := C.int64_t(-1)
	switch kind {
	case C.MOJOLEARN_PRESENT_TEXTS:
		text = make([]byte, n)
		if n > 0 {
			ptr = unsafe.Pointer(unsafe.SliceData(text))
		}
		dt = C.int64_t(Text)
	case C.MOJOLEARN_PRESENT_BOOL:
		r, c := 1, int(n)
		if rank == 2 {
			r, c = int(form[2]), int(form[3])
		}
		b := &BoolMatrix{Rows: r, Cols: c, Data: make([]bool, n)}
		if n > 0 {
			ptr = unsafe.Pointer(unsafe.SliceData(b.Data))
		}
		out = b
		dt = C.int64_t(Boolean)
	default:
		var dv arrayView
		if rank > 3 {
			// lane forms-a (ABI 15): a rank the presented form's three extents do not hold (Conv2d weight_), its full
			// shape read once (mojolearn_estimator_attribute_shape_n)
			var shape []int
			if shape, err = m.attributeShape(name); err != nil {
				return nil, err
			}
			out, dv, err = newTensorOf(DType(dt), shape)
		} else if rank == 3 {
			out, dv, err = newTensorOf(DType(dt), []int{int(form[2]), int(form[3]), int(form[4])})
		} else if rank == 2 {
			out, dv, err = newMatrixOf(DType(dt), int64(form[2]), int64(form[3]))
		} else {
			out, dv, err = newMatrixOf(DType(dt), 1, n)
		}
		if err != nil {
			return nil, err
		}
		ptr = dv.ptr
		if dt <= C.MOJOLEARN_DTYPE_I64 || dt != sdt {
			// the presented dtype (the core converts once: classes_ in the labels' dtype). A presented dtype other
			// than the stored one (classes_ of a fit on bool labels: presented BOOL, stored int64) is asked by name
			// too, as python_capi's _read_present does (was -1, the stored 8-byte words into a 1-byte-element dst:
			// "the attribute needs 16 bytes, dst holds 2", conv_c.fn275_fit_forest_*_bool_labels)
			want = dt
		}
	}
	if ptr != nil {
		err = m.do("attribute", func() C.int64_t {
			return C.mojolearn_estimator_attribute(m.cname, state, cn, ptr, C.int64_t(n*elemSize(int64(dt))), want,
				&rows, &cols, &sdt)
		})
		if err != nil {
			return nil, err
		}
	}
	if kind == C.MOJOLEARN_PRESENT_TEXTS {
		return splitText(text), nil
	}
	return out, nil
}

// attributeIsNone reports whether the fitted attribute name is Python's None as the core presents it
// (mojolearn_estimator_attribute_form: MOJOLEARN_PRESENT_NONE), one call (lane go-api: attributeEstimator's first read).
func (m *Model) attributeIsNone(name string) (bool, error) {
	if m == nil {
		return false, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return false, err
	}
	cn := keyCString(name)
	state := C.int64_t(m.state.Load())
	var form [6]C.int64_t
	err := m.do("attribute_form", func() C.int64_t {
		return C.mojolearn_estimator_attribute_form(m.cname, state, cn, &form[0])
	})
	return err == nil && form[0] == C.MOJOLEARN_PRESENT_NONE, err
}

// callList is THE LIST FORM's typed companion (the generated `<Method>Outputs`; lane thin3-g1: capi/mojolearn_core.h
// "THE LIST FORM IN PLACE"): the call's form asked once (rows, dtype) and the fit's per-output columns
// (mojolearn_member_list_counts); t 0 (a fit on one output): the plain call into one *Matrix[T], a list of one (the core
// converts to T); else ONE mojolearn_member_call_named with one dst per output, part j rows x counts[j] in the method's
// output dtype, written by the core straight from its answer (one copy, no RESULT, nothing copied here), when T is that
// dtype's element type (the generated one); another T is converted by the core's RESULT read (listConverted; thin4-g1
// D1(b), as before thin3-g1). (Deleted: splitCounts / splitRefuse / splitColumns.)
func callList[T Number](m *Model, md *methodInfo, x Array, opts []CallOption) ([]*Matrix[T], error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	xv, err := givenViewOf(x)
	if err != nil {
		return nil, err
	}
	weight, keys, values, err := splitCall(md, opts)
	if err != nil {
		return nil, err
	}
	wv, err := givenViewOf(weight)
	if err != nil {
		return nil, err
	}
	var pin runtime.Pinner
	defer pin.Unpin()
	pinViews(&pin, xv, wv)
	b, err := blockOf(opts, &pin) // (the arrays by name, in the call's array block: audit go-api)
	if err != nil {
		return nil, err
	}
	family := C.int64_t(m.family)
	state := C.int64_t(m.state.Load())
	flags := md.queryFlags()
	useCache := len(b.ptrs) == 0
askList:
	// the first buffer of counts; a fit of more outputs is asked again at the count the core answered (no limit of
	// Go's own: the core takes one dst per output for any count)
	const firstAsk = 64
	var first [firstAsk]C.int64_t
	counts := first[:]
	var t C.int64_t
	if err := m.do("member_list_counts", func() C.int64_t {
		return C.mojolearn_member_list_counts(family, state, C.int64_t(md.op), flags, &counts[0], firstAsk, &t)
	}); err != nil {
		return nil, err
	}
	if int(t) > len(counts) {
		counts = make([]C.int64_t, int(t))
		if err := m.do("member_list_counts", func() C.int64_t {
			return C.mojolearn_member_list_counts(family, state, C.int64_t(md.op), flags, &counts[0], t, &t)
		}); err != nil {
			return nil, err
		}
	}
	noY := arrayView{absent: true}
	form, err := m.presentedForm(md.op, flags, xv, noY, len(keys), t == 0 && useCache)
	if err != nil {
		return nil, err
	}
	rows, want := int(form[0]), dtypeOf[T]()
	var parts []*Matrix[T]
	rank := C.int64_t(2)
	if t == 0 {
		width := int(form[1])
		if width <= 0 {
			width = 1
		}
		parts = []*Matrix[T]{NewMatrix[T](rows, width)}
		rank = form[3] // (the plain call's dst at the presented rank, as Model.call passes it)
	} else {
		if C.int64_t(want) != form[2] {
			// (thin4-g1 D1(b): converted, as before thin3-g1, never refused) the RESULT form of the same call
			return listConverted[T](m, md, xv, wv, keys, values, b, &pin, flags, rows, counts[:t])
		}
		parts = make([]*Matrix[T], int(t))
		// driver-loop: over the fit's outputs (t dsts)
		for j := range parts {
			parts[j] = NewMatrix[T](rows, int(counts[j]))
		}
	}
	views := make([]arrayView, len(parts))
	for j, p := range parts {
		if views[j], err = p.view(); err != nil {
			return nil, err
		}
	}
	var d dstBlock
	if t == 0 {
		d = m.oneDst(views[0], rank, &pin) // (the plain call's one dst at the presented rank)
	} else {
		d = listDsts(views, &pin)
	}
	d.check = form[8]
	if _, _, err := m.invoke(md.op, flags, xv, noY, wv, keys, values, b, d, &pin, false, false); err != nil {
		if err == errStaleForm && useCache {
			useCache = false
			goto askList // A refit can change a single output into a list. Refresh its count too.
		}
		return nil, err
	}
	return parts, nil
}

// listConverted is callList's parts in an element type other than the method's (thin4-g1 D1(b), the conversion as it
// was before thin3-g1): ONE RESULT call (n_dst 0), whose fields "<output>.0" .. "<output>.<t-1>" the core cut; part j
// (rows x counts[j]) read once by mojolearn_result_get, which converts to T in the core. The RESULT is freed on every
// path; its warnings are kept as the model's last (Model.Warnings). The caller holds m.mu and pins xv, wv and b (the
// call's array block).
func listConverted[T Number](m *Model, md *methodInfo, xv, wv arrayView, keys []string, values []Value, b arrayBlock,
	pin *runtime.Pinner, flags C.int64_t, rows int, counts []C.int64_t) ([]*Matrix[T], error) {
	result, _, err := m.invoke(md.op, flags, xv, arrayView{absent: true}, wv, keys, values, b, dstBlock{}, pin, false,
		true)
	if err != nil {
		return nil, err
	}
	if result != 0 {
		defer C.mojolearn_result_free(result)
	}
	if result == 0 {
		return nil, newError("RuntimeError", "mojolearn: the core answered no RESULT for a fit of several outputs")
	}
	want := dtypeOf[T]()
	parts := make([]*Matrix[T], len(counts))
	// (lane fields-form: the part names from the RESULT's one read; was two name calls per part)
	read, err := readResult(result)
	if err != nil {
		return nil, err
	}
	if read.count() < len(parts) {
		return nil, newError("RuntimeError", fmt.Sprintf("mojolearn: the core answered %d parts for %d outputs",
			read.count(), len(parts)))
	}
	// driver-loop: over the fit's outputs (t fields)
	for j := range parts {
		cn := keyCString(read.names[j])
		p := NewMatrix[T](rows, int(counts[j]))
		if len(p.Data) > 0 {
			var r, c, dt C.int64_t
			ptr := unsafe.Pointer(unsafe.SliceData(p.Data))
			bytes := C.int64_t(int64(len(p.Data)) * elemSize(int64(want)))
			if err := ccall("result_get", func() C.int64_t {
				return C.mojolearn_result_get(result, cn, ptr, bytes, C.int64_t(want), &r, &c, &dt)
			}); err != nil {
				return nil, err
			}
		}
		parts[j] = p
	}
	if ws, err := resultNotices(result); err == nil && len(ws) > 0 {
		m.warnings = ws
	}
	return parts, nil
}

// OptionalItems reads a list attribute of optional integers (ABI 14, lane adapters2; core-labels-out row 9: the core's
// MOJOLEARN_PRESENT_OPTIONAL form, OneHotEncoder.drop_idx_): each item nil (MOJOLEARN_DTYPE_NONE: Python's None) or its
// integer; an attribute that is None is a nil slice. (Deleted: the sentinel comparison this runtime made.)
func (m *Model) OptionalItems(name string) ([]*int64, error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	cn := keyCString(name) // an attribute name: interned (lane adapters-cost; was a malloc and a free per read)
	state := C.int64_t(m.state.Load())
	var form [6]C.int64_t
	if err := m.do("attribute_form", func() C.int64_t {
		return C.mojolearn_estimator_attribute_form(m.cname, state, cn, &form[0])
	}); err != nil {
		return nil, err
	}
	if form[0] == C.MOJOLEARN_PRESENT_NONE {
		return nil, nil
	}
	// (lane adopt-go-cpp, R13: an attribute that is not a list is refused by the core in its words, never a count of -1
	// that sized a slice here)
	items := C.int64_t(C.MOJOLEARN_ITEMS_REFUSE)
	if err := m.do("attribute_items", func() C.int64_t {
		return C.mojolearn_estimator_attribute_items(m.cname, state, cn, &items)
	}); err != nil {
		return nil, err
	}
	out := make([]*int64, int(items))
	// driver-loop: over the attribute's items (one per feature, once per read)
	for i := C.int64_t(0); i < items; i++ {
		var cell [1]int64
		var rows, cols, dt C.int64_t
		err := m.do("attribute_item", func() C.int64_t {
			return C.mojolearn_estimator_attribute_item(m.cname, state, cn, i, nil, 0, -1, &rows, &cols, &dt)
		})
		if err != nil {
			return nil, err
		}
		if dt == C.MOJOLEARN_DTYPE_NONE {
			continue
		}
		err = m.do("attribute_item", func() C.int64_t {
			return C.mojolearn_estimator_attribute_item(m.cname, state, cn, i, unsafe.Pointer(&cell[0]), 8,
				C.MOJOLEARN_DTYPE_I64, &rows, &cols, &dt)
		})
		if err != nil {
			return nil, err
		}
		v := cell[0]
		out[i] = &v
	}
	return out, nil
}

// attributeByteItems reads a LIST OF BYTE STRINGS (the manifest's "ragged_lengths", lm1 G5: TrainedBpeVocabulary's
// tokens): one []byte per item, each read as stored by mojolearn_estimator_attribute_item (the core splits the block
// by its lengths block; nothing is split here), as the Rust adapter's attribute_byte_items. Audit go-api: was not
// offered ("a lengths block the manifest names no reader of").
func attributeByteItems(m *Model, name string) ([][]byte, error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	cn := keyCString(name) // an attribute name: interned
	state := C.int64_t(m.state.Load())
	// lane adopt-go-cpp (core-forms R13): *items given as MOJOLEARN_ITEMS_REFUSE: an attribute that is not a list is
	// refused by the core in its one text (deleted: this runtime's test of -1 and its own TypeError words)
	items := C.int64_t(C.MOJOLEARN_ITEMS_REFUSE)
	if err := m.do("attribute_items", func() C.int64_t {
		return C.mojolearn_estimator_attribute_items(m.cname, state, cn, &items)
	}); err != nil {
		return nil, err
	}
	out := make([][]byte, int(items))
	// driver-loop: over the list's items (one sizing and one copy call each), once per read
	for i := C.int64_t(0); i < items; i++ {
		var rows, cols, dt C.int64_t
		err := m.do("attribute_item", func() C.int64_t {
			return C.mojolearn_estimator_attribute_item(m.cname, state, cn, i, nil, 0, -1, &rows, &cols, &dt)
		})
		if err != nil {
			return nil, err
		}
		n := int64(rows) * max(int64(cols), 1) // (cols 0: a vector of rows bytes)
		data := make([]byte, n)
		if n > 0 {
			ptr := unsafe.Pointer(unsafe.SliceData(data))
			err = m.do("attribute_item", func() C.int64_t {
				return C.mojolearn_estimator_attribute_item(m.cname, state, cn, i, ptr, C.int64_t(n), -1, &rows, &cols,
					&dt)
			})
			if err != nil {
				return nil, err
			}
		}
		out[i] = data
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
	return attributeAsLocked[T](m, name)
}

// attributeAsLocked is attributeAs with m.mu held by the caller (attributeTensor reads the words and the shape under
// one hold, so a refit between the two cannot pair one fit's words with another's shape).
func attributeAsLocked[T Number](m *Model, name string) (*Matrix[T], error) {
	cn := keyCString(name) // an attribute name: interned (lane adapters-cost; was a malloc and a free per read)
	state := C.int64_t(m.state.Load())
	var rows, cols, dt C.int64_t
	err := m.do("attribute", func() C.int64_t {
		return C.mojolearn_estimator_attribute(m.cname, state, cn, nil, 0, -1, &rows, &cols, &dt)
	})
	if err != nil {
		return nil, err
	}
	if dt == C.MOJOLEARN_DTYPE_NONE {
		// Python's None (ABI 11): nil
		return nil, nil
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
	if a == nil {
		// Python's None where the accessor's type is a number: said in words, never a zero that reads as a value
		return zero, newError("ValueError", fmt.Sprintf("mojolearn: attribute %s is None", name))
	}
	if len(a.Data) != 1 {
		return zero, newError("ValueError", fmt.Sprintf("mojolearn: attribute %s is %d x %d, not one number", name,
			a.Rows, a.Cols))
	}
	return a.Data[0], nil
}

// attributeOptional reads a scalar attribute that may be Python's None (best_loss_ after early stopping): nil for None,
// else a pointer to its number. The same one read as attributeScalar.
func attributeOptional[T Number](m *Model, name string) (*T, error) {
	a, err := attributeAs[T](m, name)
	if err != nil || a == nil {
		return nil, err
	}
	if len(a.Data) != 1 {
		return nil, newError("ValueError", fmt.Sprintf("mojolearn: attribute %s is %d x %d, not one number", name,
			a.Rows, a.Cols))
	}
	return &a.Data[0], nil
}

// attributeVector reads a vector attribute (the core answers it as 1 x n).
func attributeVector[T Number](m *Model, name string) ([]T, error) {
	a, err := attributeAs[T](m, name)
	if err != nil || a == nil {
		// a nil slice for Python's None
		return nil, err
	}
	return a.Data, nil
}

// IdentityDigest returns the identity digest of the fitted model: 64 lowercase hex digits over its fitted state. In
// identical mode the same fit gives the same digest on the CPU and on every GPU. (Lane go-api: was Digest, which
// CausalLM's digest_ accessor takes by the names rule.)
func (m *Model) IdentityDigest() (string, error) {
	return m.digestOf("member_digest", func(family, state C.int64_t, buf *C.char, length *C.int64_t) C.int64_t {
		return C.mojolearn_member_digest(family, state, buf, digestCap, length)
	})
}

// TrainingDigest returns the training digest of the fitted model (mojolearn_member_training_digest, ABI 10): 64
// lowercase hex digits over its training records (iteration counts, losses, convergence). The core's rule, as
// IdentityDigest.
func (m *Model) TrainingDigest() (string, error) {
	return m.digestOf("member_training_digest", func(family, state C.int64_t, buf *C.char, length *C.int64_t) C.int64_t {
		return C.mojolearn_member_training_digest(family, state, buf, digestCap, length)
	})
}

// digestCap is the digest buffer's size: the header's cap >= 65 (64 hex digits and a NUL).
const digestCap = 80

// digestRead is one digest entry called with a digestCap-byte buffer.
type digestRead func(family, state C.int64_t, buf *C.char, length *C.int64_t) C.int64_t

// digestOf is one digest read, under the model's lock.
func (m *Model) digestOf(what string, read digestRead) (string, error) {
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
	buf := make([]byte, digestCap)
	var length C.int64_t
	err := m.do(what, func() C.int64_t {
		return read(family, state, (*C.char)(unsafe.Pointer(&buf[0])), &length)
	})
	if err != nil {
		return "", err
	}
	return string(buf[:length]), nil
}

// RuntimeNumericMode returns the numeric mode the model runs in, "identical" or "fast" (Python's numeric_mode_used();
// mojolearn_member_used, ABI 10). It needs no fit.
func (m *Model) RuntimeNumericMode() (string, error) {
	_, mode, err := m.used()
	if err != nil {
		return "", err
	}
	if mode == C.MOJOLEARN_MODE_IDENTICAL {
		return "identical", nil
	}
	return "fast", nil
}

// RuntimeVendor returns the vendor the model runs on, "cpu", "metal", "cuda" or "hip" ("unknown" for a code this
// package's manifest does not name) (Python's vendor_used();
// mojolearn_member_used, ABI 10). It needs no fit.
func (m *Model) RuntimeVendor() (string, error) {
	vendor, _, err := m.used()
	if err != nil {
		return "", err
	}
	if word, ok := vendorWords[int64(vendor)]; ok { // (the manifest's vendor_codes; was a fixed switch here)
		return word, nil
	}
	return "unknown", nil // (a code the manifest does not name: "unknown", as Column and the other adapters answer)
}

func (m *Model) used() (vendor, mode C.int64_t, err error) {
	if m == nil {
		return 0, 0, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return 0, 0, err
	}
	family := C.int64_t(m.family)
	state := C.int64_t(m.state.Load())
	err = m.do("member_used", func() C.int64_t {
		return C.mojolearn_member_used(family, state, nil, &vendor, &mode)
	})
	return vendor, mode, err
}

// MarshalBinary returns the model file of the fitted model (encoding.BinaryMarshaler): the bytes the Python package's
// save writes, built by the core (mojolearn_model_save, ABI 10: one format, one reader, one writer for every
// language). Load it with the generated Load<Estimator> (or the Python package's load).
func (m *Model) MarshalBinary() ([]byte, error) {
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
	// the two calls are one operation of the state (the sizing call keeps the built file until the copy call), both
	// under m.mu (answerBytes)
	out, _, err := answerBytes("model_save", 0, func(buf *C.char, size C.int64_t, length *C.int64_t) C.int64_t {
		return C.mojolearn_model_save(family, state, unsafe.Pointer(buf), size, length)
	}, nil)
	if err != nil {
		return nil, err
	}
	return out, nil
}

// WriteFile writes the model file of the fitted model (MarshalBinary) to path. The bytes go to a new file beside path
// that replaces path only once it is written and closed whole, so a failed write never leaves a cut model file at
// path (a file that is already there stays as it was).
func (m *Model) WriteFile(path string) error {
	b, err := m.MarshalBinary()
	if err != nil {
		return err
	}
	f, err := os.CreateTemp(filepath.Dir(path), "."+filepath.Base(path)+".*.tmp")
	if err != nil {
		return err
	}
	tmp := f.Name()
	_, err = f.Write(b)
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err == nil {
		err = os.Chmod(tmp, 0o644)
	}
	if err == nil {
		err = os.Rename(tmp, path)
	}
	if err != nil {
		_ = os.Remove(tmp)
	}
	return err
}

// ModelFormat returns the format tag of a model file ("mojolearn-kmeans-1", ...) without loading it
// (mojolearn_model_format).
func ModelFormat(data []byte) (string, error) {
	if err := checkLibrary(); err != nil {
		return "", err
	}
	var ptr unsafe.Pointer
	if len(data) > 0 {
		ptr = unsafe.Pointer(unsafe.SliceData(data))
	}
	return textOut("model_format", 64, func(buf *C.char, capacity C.int64_t, length *C.int64_t) C.int64_t {
		return C.mojolearn_model_format(ptr, C.int64_t(len(data)), buf, capacity, length)
	})
}

// estimatorClass is the Python class name of a state the core made by name, loaded or minted (ABI 11,
// mojolearn_estimator_class, the text buffer protocol); it reads the state's record, so the caller holds the state
// (a new one no other goroutine has yet, or m.mu).
func estimatorClass(state C.int64_t) (string, error) {
	return textOut("estimator_class", 64, func(buf *C.char, capacity C.int64_t, length *C.int64_t) C.int64_t {
		return C.mojolearn_estimator_class(state, buf, capacity, length)
	})
}

// wrapClass is the Model of a state the core just made and handed over (a load, a clone, a handle-valued
// attribute's item), named by ITS class (estimatorClass, read once here). On a refusal the state is freed.
func wrapClass(family, state C.int64_t) (*Model, error) {
	class, err := estimatorClass(state)
	if err != nil {
		_ = ccall("member_free", func() C.int64_t { return C.mojolearn_member_free(family, state) })
		return nil, err
	}
	return wrapState(class, C.CString(class), int64(family), int64(state)), nil
}

// typed is m as the generated type of its class (*KMeans, ...; estimatorWrapper), or m itself for a class this
// package has no type for: type-switch on it.
func typed(m *Model) Estimator {
	if w := estimatorWrapper(m.name, m); w != nil {
		return w
	}
	return m
}

// Load makes a fitted model from a model file's bytes (MarshalBinary, or the Python package's save) as the generated
// type of the class the file holds (*KMeans, ...): type-switch on it, as Python's load returns an instance of its
// class.
func Load(data []byte) (Estimator, error) {
	m, err := loadModel("", data)
	if err != nil {
		return nil, err
	}
	return typed(m), nil
}

// loadModel makes a fitted model of estimator from a model file's bytes (mojolearn_model_load, on the library's
// column): the core reads and checks the file, the hyperparameters included. The generated Load<Estimator>
// functions call it; a file of another class is refused here in words (ABI 11: the loaded state's class, read with
// mojolearn_estimator_class) and the loaded state freed. estimator "" takes the file's class, whatever it is (Load).
func loadModel(estimator string, data []byte) (*Model, error) {
	return loadModelOn(estimator, data, C.MOJOLEARN_DEVICE_DEFAULT)
}

// loadModelOn is loadModel on the device word given (DeviceWord; MOJOLEARN_DEVICE_DEFAULT the library's own).
func loadModelOn(estimator string, data []byte, device C.int64_t) (*Model, error) {
	if err := checkLibrary(); err != nil {
		return nil, err
	}
	var ptr unsafe.Pointer
	if len(data) > 0 {
		ptr = unsafe.Pointer(unsafe.SliceData(data))
	}
	var family, state C.int64_t
	// ABI 14 (lane wire5-gen, core-state row 21): the expected class goes to the core (mojolearn_model_load_as), which
	// refuses a file of another class in its words; "" any class
	cname := C.CString(estimator)
	defer C.free(unsafe.Pointer(cname))
	// a load runs the member's NEW and IMPORT: the core takes the process-wide lock for it
	err := ccall("model_load", func() C.int64_t {
		return C.mojolearn_model_load_as(ptr, C.int64_t(len(data)), device, cname, &family, &state)
	})
	if err != nil {
		return nil, err
	}
	m, err := wrapClass(family, state)
	if err != nil {
		return nil, err
	}
	// a loaded model is fitted (the core keeps its labels and presents its outputs: nothing read here, ABI 14)
	m.fitted = true
	// ABI 15: the load's warnings (a .npy header's DeprecationWarning), read once after the load (one call when there
	// are none); wrapState read them already when the mask said so
	if len(m.warnings) == 0 {
		if err := m.readNotices(state); err != nil {
			_ = m.Release()
			return nil, err
		}
	}
	return m, nil
}

// loadModelFile is loadModel of the file at path.
func loadModelFile(estimator, path string) (*Model, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return loadModel(estimator, data)
}

// clone makes scikit-learn's clone of the model (mojolearn_estimator_clone, ABI 10): a NEW unfitted model with the
// same parameters, which the caller owns. The generated <Estimator>.Clone returns it as its type.
func (m *Model) clone() (*Model, error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	state := C.int64_t(m.state.Load())
	var family, made C.int64_t
	// a clone names the source's state: the core takes the process-wide lock for a kind without GIL_FREE
	err := m.do("estimator_clone", func() C.int64_t { return C.mojolearn_estimator_clone(state, &family, &made) })
	if err != nil {
		return nil, err
	}
	// the clone named by ITS class, as the core answers it (ABI 11), not by the source's Go name
	c, err := wrapClass(family, made)
	if err != nil {
		return nil, err
	}
	c.opts = append([]Option(nil), m.opts...)
	// the clone's parameters are the source's: its lent arrays (its nested estimators' too) stay pinned for the
	// clone's life
	c.lent = pinLent(c.lent, m.lent, "")
	return c, nil
}

// CloneEstimator returns scikit-learn's clone of any model as the generated type of its class (the generated
// <Estimator>.Clone returns its own type).
func (m *Model) CloneEstimator() (Estimator, error) {
	c, err := m.clone()
	if err != nil {
		return nil, err
	}
	return typed(c), nil
}

// AttributeShape returns the run-time shape of a fitted attribute (mojolearn_estimator_attribute_shape, ABI 10): its
// extents, as many as its rank (none for a scalar). For an attribute whose rank a setting decides (GaussianMixture's
// covariances_ by covariance_type) it is the state's own.
func (m *Model) AttributeShape(name string) ([]int, error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	return m.attributeShape(name)
}

func (m *Model) attributeShape(name string) ([]int, error) {
	cn := keyCString(name) // an attribute name: interned (lane adapters-cost; was a malloc and a free per read)
	state := C.int64_t(m.state.Load())
	var rank C.int64_t
	// lane forms-a (ABI 15): the full shape, up to MOJOLEARN_SHAPE_MAX extents (Conv2d weight_ is rank 4; the
	// three-extent entry answered its first three only)
	extents := make([]C.int64_t, C.MOJOLEARN_SHAPE_MAX)
	err := m.do("attribute_shape_n", func() C.int64_t {
		return C.mojolearn_estimator_attribute_shape_n(m.cname, state, cn, &rank, &extents[0], C.MOJOLEARN_SHAPE_MAX)
	})
	if err != nil {
		return nil, err
	}
	shape := make([]int, int(rank))
	for i := range shape {
		shape[i] = int(extents[i])
	}
	return shape, nil
}

// attributeColumnMajor is a fitted attribute read COLUMN-MAJOR in float64 at its full shape (core-forms B6:
// MOJOLEARN_DTYPE_F64 | MOJOLEARN_LAYOUT_COLUMN_MAJOR, the first axis fastest, written by the core in one pass): its
// elements in that order and its extents. Go's arrays are row-major, so no accessor uses it; the member case
// core_forms_gmm_covariances_column_major checks the core's order through it. Two reads: the shape, the words.
func attributeColumnMajor(m *Model, name string) ([]float64, []int, error) {
	if m == nil {
		return nil, nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, nil, err
	}
	shape, err := m.attributeShape(name)
	if err != nil {
		return nil, nil, err
	}
	n := 1
	for _, e := range shape {
		n *= e
	}
	out := make([]float64, n)
	if n == 0 {
		return out, shape, nil
	}
	cn := keyCString(name)
	state := C.int64_t(m.state.Load())
	ptr := unsafe.Pointer(unsafe.SliceData(out))
	var rows, cols, dt C.int64_t
	err = m.do("attribute", func() C.int64_t {
		return C.mojolearn_estimator_attribute(m.cname, state, cn, ptr, C.int64_t(8*n),
			C.MOJOLEARN_DTYPE_F64|C.MOJOLEARN_LAYOUT_COLUMN_MAJOR, &rows, &cols, &dt)
	})
	if err != nil {
		return nil, nil, err
	}
	return out, shape, nil
}

// attributeTensor reads a fitted attribute whose rank the state decides (shape_by_state) or whose rank is above 2 as
// a Tensor of its run-time shape, in dtype T: one shape read, then the words copied once (the generated accessors).
func attributeTensor[T Number](m *Model, name string) (*Tensor[T], error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	flat, err := attributeAsLocked[T](m, name)
	if err != nil || flat == nil {
		// nil for Python's None
		return nil, err
	}
	shape, err := m.attributeShape(name)
	if err != nil {
		return nil, err
	}
	count := 1
	for _, e := range shape {
		count *= e
	}
	if count != len(flat.Data) {
		return nil, newError("RuntimeError", fmt.Sprintf("mojolearn: %s's attribute %s has the shape %v but %d "+
			"elements", m.name, name, shape, len(flat.Data)))
	}
	return &Tensor[T]{Extents: shape, Data: flat.Data}, nil
}

// AttributeModels returns a handle-valued fitted attribute (a fitted kernel_, estimators_, best_estimator_; ABI 10
// decision (d), mojolearn_estimator_result) as NEW models the caller owns and releases: one for a single estimator,
// one per item for a list. Each is named by ITS class (ABI 11, mojolearn_estimator_class), so its attributes are
// read by name as any model's; TypedEstimators gives them as their generated types. A state Python holds as None (an
// absent handle) is nil.
func (m *Model) AttributeModels(name string) ([]*Model, error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	cn := keyCString(name) // an attribute name: interned (lane adapters-cost; was a malloc and a free per read)
	state := C.int64_t(m.state.Load())
	var result C.int64_t
	err := m.do("estimator_result", func() C.int64_t { return C.mojolearn_estimator_result(state, cn, &result) })
	if err != nil {
		return nil, err
	}
	defer C.mojolearn_result_free(result)
	read, err := readResult(result)
	if err != nil {
		return nil, err
	}
	return m.statesOf(read, name)
}

// int64Words is the int64 words of a RESULT field of any rank (a rank-0 field is a *Tensor[int64] of no extents, a
// rank 1 or 2 one a *Matrix[int64]; resultField): one state's (family, handle) fields are rank 0 (a GPR's kernel_
// "answered no int64 families" when only the Matrix was taken). The caller's states and pairs read through it.
func int64Words(a Array) ([]int64, bool) {
	switch w := a.(type) {
	case *Matrix[int64]:
		return w.Data, true
	case *Tensor[int64]:
		return w.Data, true
	}
	return nil, false
}

// statesOf wraps the states a handle-valued attribute's RESULT holds (its "family" field and the field named as the
// attribute: one handle each) as new models the caller owns (AttributeModels, AttributeResult; lane go-api: the body
// of AttributeModels, moved here unchanged). The caller holds m.mu and frees the RESULT. Lane fields-form: both fields
// from the RESULT's one read (no call; was a shape and two get calls each).
func (m *Model) statesOf(read *resultRead, name string) ([]*Model, error) {
	// the family field first: every handle the RESULT holds is a NEW state this call owns until it is wrapped, and a
	// state is freed by (family, handle); a read that fails after it frees them, never leaks them
	families, err := read.field("family")
	if err != nil {
		return nil, err
	}
	f, ok := int64Words(families)
	if !ok {
		return nil, newError("RuntimeError", fmt.Sprintf("mojolearn: %s's attribute %s answered no int64 families",
			m.name, name))
	}
	handles, err := read.field(name)
	h, ok := int64Words(handles)
	if err == nil && (!ok || len(h) != len(f)) {
		err = newError("RuntimeError", fmt.Sprintf("mojolearn: %s's attribute %s answered no int64 handles", m.name,
			name))
	}
	if err != nil {
		if ok {
			for i := range h {
				if i < len(f) && h[i] != 0 {
					fam, st := C.int64_t(f[i]), C.int64_t(h[i])
					_ = ccall("member_free", func() C.int64_t { return C.mojolearn_member_free(fam, st) })
				}
			}
		}
		return nil, err
	}
	out := make([]*Model, len(h))
	// driver-loop: over the attribute's states (one, or a list's items: one class and one capability read each)
	for i := range h {
		if h[i] == 0 {
			// audit go-api: an absent handle is Python's None (core/member_result.mojo RESULT_FORM_STATE: "absent
			// handle: None"; a search's scorer_ with scoring=None): a nil model, nothing to wrap or free
			continue
		}
		if out[i], err = wrapClass(C.int64_t(f[i]), C.int64_t(h[i])); err != nil {
			// the wrapped ones are closed and the rest freed: none leaks (wrapClass freed its own; Release of a nil
			// model is nothing)
			for _, w := range out[:i] {
				_ = w.Release()
			}
			for j := i + 1; j < len(h); j++ {
				if h[j] == 0 {
					continue
				}
				fam, st := C.int64_t(f[j]), C.int64_t(h[j])
				_ = ccall("member_free", func() C.int64_t { return C.mojolearn_member_free(fam, st) })
			}
			return nil, err
		}
		// a handed-out state (a fitted estimators_ item, best_estimator_) is made from m's nested clones, which may
		// borrow m's lent buffers: each holds them pinned for its own life (THE LENT RULE; nothing when m lends none)
		out[i].lent = pinLent(out[i].lent, m.lent, "")
	}
	return out, nil
}

// AttributeResult reads a RESULT-VALUED fitted attribute (a meta-estimator's cv_results_, best_params_, best_index_,
// estimators_: mojolearn_estimator_result, the attribute's fields by name) once: its fields as Outputs by name, nested
// as the core nests them (Get(name); Items, Map). An attribute that holds fitted estimators (its RESULT's "family"
// field) answers ONE Output named as the attribute whose Container is the []Estimator, each a new model of its own
// generated type that the caller owns and releases (as TypedEstimators), then any other field by name. Lane go-api
// (fix-round2's owed read): any attribute, not only an estimator-valued one; the generated accessors of RESULT
// attributes call it.
func (m *Model) AttributeResult(name string) (Outputs, error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	cn := keyCString(name)
	state := C.int64_t(m.state.Load())
	var result C.int64_t
	err := m.do("estimator_result", func() C.int64_t { return C.mojolearn_estimator_result(state, cn, &result) })
	if err != nil {
		return nil, err
	}
	defer C.mojolearn_result_free(result)
	return m.readAnswer(result, name)
}

// Present is THE ATTRIBUTE'S WHOLE ANSWER, BY THE CORE (lane adopt-go-cpp, core-forms B1: ONE
// mojolearn_estimator_present, read once by the one nested reader and freed): a plain attribute one Output named as
// the attribute (its presented value), a class constant one text, a construction value as GetParams writes it, a
// composed object its fields by Python name with "@result_class" left out, a container nested, and a state-valued
// attribute (a fitted estimator, a list, a dict keyed by another attribute) ONE Output named as the attribute whose
// Container is the []Estimator, new models the caller owns and releases, beside its other fields (a keyed one's key
// names). The core refuses an unknown name in its words. One C call where the typed reads made one per field.
func (m *Model) Present(name string) (Outputs, error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	cn := keyCString(name)
	state := C.int64_t(m.state.Load())
	var result C.int64_t
	// (lane fields-form: the answer and its read in ONE call, mojolearn_estimator_present_read; was present, then the
	// read)
	b := newReadBuffers()
	err := m.do("estimator_present", func() C.int64_t {
		return C.mojolearn_estimator_present_read(state, cn, &result, &b.form[0], &b.words[0], readFields, b.namesPtr(),
			readNames)
	})
	if result != 0 {
		defer C.mojolearn_result_free(result) // (also after a refused read)
	}
	if err != nil {
		return nil, err
	}
	read, err := finishRead(b, result)
	if err != nil {
		return nil, err
	}
	return m.readAnswerOf(read, name)
}

// finishRead is readBuffers.finish with a refused second read in the core's words.
func finishRead(b *readBuffers, result C.int64_t) (*resultRead, error) {
	var r *resultRead
	err := ccall("result_read", func() C.int64_t {
		var rc C.int64_t
		r, rc = b.finish(result)
		return rc
	})
	return r, err
}

// readAnswer is an attribute's RESULT read by its form (AttributeResult, Present; audit go-api: the form decides the
// read, one call, mojolearn_result_form): fields as Outputs by name, nested; the states of a state form wrapped as new
// models (their handle field the one "@handles" names, else the attribute's own; "family" their families). A form
// this package does not know is refused in words, never read as fields. The caller holds m.mu and frees the RESULT.
func (m *Model) readAnswer(result C.int64_t, name string) (Outputs, error) {
	// (lane fields-form: the RESULT's ONE read, mojolearn_result_read: its form, fields and "@handles" form field)
	read, err := readResult(result)
	if err != nil {
		return nil, err
	}
	return m.readAnswerOf(read, name)
}

// readAnswerOf is readAnswer over the RESULT's one read (made with the answer for Present).
func (m *Model) readAnswerOf(read *resultRead, name string) (Outputs, error) {
	form := read.form
	switch form[0] {
	case C.MOJOLEARN_RESULT_FORM_VALUE, C.MOJOLEARN_RESULT_FORM_FIELDS, C.MOJOLEARN_RESULT_FORM_CSR, C.MOJOLEARN_RESULT_FORM_SHARED_TABLE:
		return read.outputs(nil)
	case C.MOJOLEARN_RESULT_FORM_STATE, C.MOJOLEARN_RESULT_FORM_STATES, C.MOJOLEARN_RESULT_FORM_NAMED_STATES:
	default:
		return nil, newError("TypeError", fmt.Sprintf("mojolearn: %s's attribute %s answered a RESULT of form %d, which "+
			"this package does not read (MOJOLEARN_RESULT_FORM_*)", m.name, name, int64(form[0])))
	}
	field := name
	if h := read.text("@handles"); h != "" {
		field = h // (lane adopt-go-cpp: the field the core names as the handles', a keyed answer's NAMED_STATES)
	}
	models, err := m.statesOf(read, field)
	if err != nil {
		return nil, err
	}
	rest, err := read.outputs(map[string]bool{"family": true, field: true})
	if err != nil {
		for _, x := range models {
			_ = x.Release()
		}
		return nil, err
	}
	if _, numeric := read.index["@keys"]; numeric {
		// keyed states whose keys are numbers (header "@keys"): the names field as those numbers, never their texts
		keys, kerr := read.field("@keys")
		if kerr != nil {
			for _, x := range models {
				_ = x.Release()
			}
			return nil, kerr
		}
		names := read.text("@names")
		for i := range rest { // small-loop(the answer's few fields)
			if rest[i].Name == names {
				rest[i].Array = keys
			}
		}
	}
	if form[0] == C.MOJOLEARN_RESULT_FORM_STATE && len(models) == 1 && models[0] == nil {
		// one state Python holds as None (an absent handle): the attribute is None
		return append(Outputs{{Name: name, Absent: true}}, rest...), nil
	}
	states := make([]Estimator, len(models))
	for i, x := range models { // driver-loop: over the attribute's states (one class read each, in statesOf)
		if x != nil {
			states[i] = typed(x)
		}
	}
	return append(Outputs{{Name: name, Container: states}}, rest...), nil
}

// TypedEstimators is Estimators with each model as the generated type of its class (*KMeans, ...; a class this
// package has no type for: the *Model): type-switch on them, as Python returns instances of their classes.
func (m *Model) TypedEstimators(name string) ([]Estimator, error) {
	models, err := m.AttributeModels(name)
	if err != nil {
		return nil, err
	}
	out := make([]Estimator, len(models))
	for i, x := range models {
		if x != nil { // (a state Python holds as None stays nil: audit go-api)
			out[i] = typed(x)
		}
	}
	return out, nil
}

// WithEstimatorName renames the class of a model, so its attributes are read under that name; it returns the
// model. ABI 11 names every state's class itself (AttributeModels, Load, Clone), so this is never needed for them.
func (m *Model) WithEstimatorName(name string) *Model {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.cname != nil {
		C.free(unsafe.Pointer(m.cname))
	}
	m.name, m.cname = name, C.CString(name)
	return m
}

// SetParams is scikit-learn's set_params (mojolearn_estimator_set_params): the options given replace or join the
// model's own and the core makes the state again from them, its construct-stage checks included. A fitted model
// KEEPS ITS FIT (ABI 10: the core carries its fitted blocks, labels and shape into the new state; where the member
// refuses that, the call is refused in words and the model is left as it was). A parameter is given with Set(name, v),
// made the core's value by the row of the class's <Name>Params table (lane g1-size2: one SetParams for every generated
// type, through the model's class; was one generated per type).
func (m *Model) SetParams(opts ...Option) error {
	if m == nil {
		return nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return err
	}
	if m.info != nil && m.info.params != nil {
		// the Set values by the class's parameter struct (once per call; a model of no generated class or of no struct:
		// by their Go types below)
		var err error
		if opts, err = paramOptions(m.info.params(), opts); err != nil {
			return err
		}
	}
	// ABI 14 (lane adapters2; core-params rows 16, 18): a grid is ONE nested value here too; `a__b` keys and named
	// members are the core's to route
	var grids []*gridEntry
	keys, values, err := valueOptions("SetParams", opts, &grids)
	if err != nil {
		return err
	}
	p, err := pack(keys, values)
	if err != nil {
		return err
	}
	defer p.free()
	// a new array value is lent for the state's life (ABI 11, decision (q)); the value it replaces is unpinned
	lent := lend(p, keys, values)
	state := C.int64_t(m.state.Load())
	defer m.ownChanged() // (the cached presented forms: presentedForm; runs before the deferred unlock)
	err = m.do("set_params", func() C.int64_t {
		return C.mojolearn_estimator_set_params(state, p.n(), p.keysPtr(), p.kindsPtr(), p.numbersPtr(),
			p.integersPtr(), p.textsPtr(), p.tuplesPtr(), p.handlesPtr())
	})
	if err != nil {
		unpinAll(lent)
		return err
	}
	// every value given replaces its name's: a lent one it replaces is unpinned (the core no longer reads it)
	for _, k := range keys {
		if old, ok := m.lent[k]; ok {
			old.pin.Unpin()
			delete(m.lent, k)
		}
	}
	for k, l := range lent {
		if m.lent == nil {
			m.lent = make(map[string]*lentValue)
		}
		m.lent[k] = l
	}
	m.inheritNested(p)
	// the options a SavedState keeps: the new ones after the old (the core reads the last of a name)
	m.opts = append(append([]Option(nil), m.opts...), opts...)
	return nil
}

// GetParams is scikit-learn's get_params(deep) WHOLE (lane adopt-go-cpp, core-forms B4: ONE
// mojolearn_estimator_get_params, read once by the one nested reader and freed): one Output per key in get_params'
// order, as the core writes it: an int a rank-0 int64 and a float a rank-0 float64 (*Tensor of no extents), a bool a
// rank-0 BOOL (its byte), a text a TextValue (a list of texts Labels), None Absent, a tuple or list of numbers Items
// (Tuple for a tuple), an array a Matrix, a dict a Map by its keys, a nested value its nested fields, an estimator
// EstimatorRefs (the handle given: never a new state). A key whose read the core refuses refuses the call (as
// Python). One call where reading every key with Param makes one to three per key; Param stays the read of one key.
func (m *Model) GetParams(deep bool) (Outputs, error) {
	if m == nil {
		return nil, nilModel()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if err := m.live(); err != nil {
		return nil, err
	}
	state := C.int64_t(m.state.Load())
	word := C.int64_t(0)
	if deep {
		word = 1
	}
	var result C.int64_t
	// (lane fields-form: the answer and its read in ONE call, mojolearn_estimator_get_params_read)
	b := newReadBuffers()
	err := m.do("estimator_get_params", func() C.int64_t {
		return C.mojolearn_estimator_get_params_read(state, word, &result, &b.form[0], &b.words[0], readFields,
			b.namesPtr(), readNames)
	})
	if result != 0 {
		defer C.mojolearn_result_free(result) // (also after a refused read)
	}
	if err != nil {
		return nil, err
	}
	read, err := finishRead(b, result)
	if err != nil {
		return nil, err
	}
	return read.outputs(nil)
}

// CoreVersion returns the package version the loaded core library was generated with (mojolearn_core_version).
func CoreVersion() (string, error) {
	if err := checkLibrary(); err != nil {
		return "", err
	}
	return textOut("core_version", 32, func(buf *C.char, capacity C.int64_t, length *C.int64_t) C.int64_t {
		return C.mojolearn_core_version(buf, capacity, length)
	})
}

// Param returns scikit-learn's get_params()[key]: the value the model was made with, else the parameter's default,
// as the core answers it (mojolearn_estimator_get_param): an int64, a float64, a bool, a string or nil (None); a
// tuple or a vector as []float64 (a matrix as *Matrix[float64]), a dict as map[string]float64 or
// map[float64]float64, Integers as []int64 (a matrix as *Matrix[int64]), datetimes as []time.Time, Texts as
// []string (their elements: mojolearn_estimator_get_param_items), an estimator as an EstimatorRef, a list of them as
// []EstimatorRef. An unknown key is refused in Python's KeyError words.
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
	case C.MOJOLEARN_VALUE_ESTIMATOR:
		return m.paramHandle(key)
	case C.MOJOLEARN_VALUE_TREE:
		// lane thin8-g1 (core8, g2 #6): a NESTED value (a param_grid, param groups) whole
		return m.paramTree(key)
	}
	items, err := m.paramItems(key, kind, integer)
	if err != nil {
		return nil, err
	}
	// ABI 11 (audit-a3-rust SHARED NEED 2): *number is an ARRAY's (or a matrix INTEGERS value's) column count, 0 for a
	// vector: a matrix comes back as the matrix it was given as
	if cols := int(number); cols > 0 && (kind == C.MOJOLEARN_VALUE_ARRAY || kind == C.MOJOLEARN_VALUE_INTEGERS) {
		switch v := items.(type) {
		case []float64:
			if len(v)%cols == 0 {
				return &Matrix[float64]{Rows: len(v) / cols, Cols: cols, Data: v}, nil
			}
		case []int64:
			if len(v)%cols == 0 {
				return &Matrix[int64]{Rows: len(v) / cols, Cols: cols, Data: v}, nil
			}
		}
	}
	return items, nil
}

// paramHandle is an ESTIMATOR value's handle as given (get_param's *handle). The caller holds m.mu.
func (m *Model) paramHandle(key string) (any, error) {
	ckey := keyCString(key) // a parameter name: interned (lane adapters-cost; was a malloc and a free per read)
	state := C.int64_t(m.state.Load())
	var handle C.int64_t
	err := m.do("get_param", func() C.int64_t {
		return C.mojolearn_estimator_get_param(state, ckey, nil, nil, nil, nil, 0, nil, &handle)
	})
	if err != nil {
		return nil, err
	}
	return EstimatorRef{Handle: int64(handle)}, nil
}

// paramTree is a NESTED parameter value (lane thin8-g1, after core8: mojolearn_estimator_get_param_tree): its nodes in
// the TREE form a sent value has (one call for the sizes, one for the words, numbers and texts), read back into Go's
// values as Set takes them: a list or tuple []any, a dict map[string]any, an int int64, a float float64, a bool, a
// string, None nil, a nested estimator an EstimatorRef. The layout only; nothing decided. The caller holds m.mu.
func (m *Model) paramTree(key string) (any, error) {
	ckey := keyCString(key)
	state := C.int64_t(m.state.Load())
	var n, bytes C.int64_t
	err := m.do("get_param_tree", func() C.int64_t {
		return C.mojolearn_estimator_get_param_tree(state, ckey, &n, nil, nil, nil, 0, &bytes)
	})
	if err != nil {
		return nil, err
	}
	words := make([]C.int64_t, 2*int(n)+1)
	nums := make([]C.double, int(n)+1)
	texts := make([]byte, int(bytes)+1)
	err = m.do("get_param_tree", func() C.int64_t {
		return C.mojolearn_estimator_get_param_tree(state, ckey, &n, &words[0], &nums[0],
			(*C.char)(unsafe.Pointer(&texts[0])), bytes, &bytes)
	})
	if err != nil {
		return nil, err
	}
	// the n NUL-ended texts, one per node, in order
	nodeTexts := make([]string, 0, int(n))
	start := 0
	for i := 0; i < int(bytes); i++ { // small-loop(the value's text bytes, once per read)
		if texts[i] == 0 {
			nodeTexts = append(nodeTexts, string(texts[start:i]))
			start = i + 1
		}
	}
	at := 0
	var node func() (any, error)
	node = func() (any, error) {
		j := at
		at++
		if j >= int(n) {
			return nil, newError("RuntimeError", "mojolearn core: a nested value's nodes end early")
		}
		head, exact := int64(words[2*j]), int64(words[2*j+1])
		kind, count := head&255, int(head>>8)
		text := ""
		if j < len(nodeTexts) {
			text = nodeTexts[j]
		}
		children := func(c int) ([]any, error) {
			out := make([]any, c)
			for i := range out { // driver-loop: over the node's children
				v, err := node()
				if err != nil {
					return nil, err
				}
				out[i] = v
			}
			return out, nil
		}
		switch kind {
		case C.MOJOLEARN_VALUE_INT:
			return exact, nil
		case C.MOJOLEARN_VALUE_FLOAT:
			return float64(nums[j]), nil
		case C.MOJOLEARN_VALUE_BOOL:
			return nums[j] != 0, nil
		case C.MOJOLEARN_VALUE_TEXT, C.MOJOLEARN_TREE_BIGINT, C.MOJOLEARN_TREE_OTHER:
			return text, nil
		case C.MOJOLEARN_TREE_BYTES:
			return []byte(text), nil
		case C.MOJOLEARN_VALUE_NONE:
			return nil, nil
		case C.MOJOLEARN_VALUE_ESTIMATOR:
			return EstimatorRef{Handle: exact}, nil
		case C.MOJOLEARN_TREE_LIST, C.MOJOLEARN_TREE_TUPLE:
			return children(count)
		case C.MOJOLEARN_TREE_DICT, C.MOJOLEARN_TREE_RECORD:
			pairs, err := children(2 * count)
			if err != nil {
				return nil, err
			}
			d := make(map[string]any, count)
			for i := 0; i+1 < len(pairs); i += 2 { // driver-loop: over the entries (a key node, then its value)
				k, _ := pairs[i].(string)
				d[k] = pairs[i+1]
			}
			return d, nil
		}
		return nil, newError("TypeError", fmt.Sprintf("mojolearn: %s's parameter %s holds a node of kind %d, which "+
			"this runtime does not read", m.name, key, kind))
	}
	return node()
}

// EstimatorRef is a nested estimator as Param answers it: the state handle it was given as (the core keeps its own
// clone) and, in a list of (name, estimator) pairs, its name; drop and passthrough are the header's words
// (MOJOLEARN_HANDLE_DROP, _PASSTHROUGH).
type EstimatorRef struct {
	Name   string
	Handle int64
}

// EstimatorRefs are the nested estimators a RESULT field holds (MOJOLEARN_DTYPE_ESTIMATOR: GetParams' and Present's
// estimator values, a grid candidate's): the handles the caller gave, one per item (one for a single estimator). The
// core never hands out a new state in such a field; nothing is owned.
type EstimatorRefs []EstimatorRef

// DType is MOJOLEARN_DTYPE_ESTIMATOR.
func (r EstimatorRefs) DType() DType { return DType(C.MOJOLEARN_DTYPE_ESTIMATOR) }

// Shape is the item count.
func (r EstimatorRefs) Shape() []int { return []int{len(r)} }

func (r EstimatorRefs) view() (arrayView, error) {
	return arrayView{}, newError("TypeError", "mojolearn: nested estimators read from a RESULT are not an array input")
}

// paramItems is the ELEMENTS of a parameter value Param cannot answer from one call (mojolearn_estimator_get_param_items,
// ABI 10): sized by the count get_param answered, read in one call. A tuple or an array: []float64 (row-major); a
// dict with text keys: map[string]float64; with number keys: map[float64]float64; an exact integer list
// (Integers): []int64; a list of texts (Texts): []string; a list of estimators: []EstimatorRef. The caller holds m.mu.
func (m *Model) paramItems(key string, kind, count int64) (any, error) {
	if kind == C.MOJOLEARN_VALUE_DATETIMES {
		// lane forms-a (ABI 15): the core converts a datetimes value into Go's ticks (mojolearn_estimator_get_param_times)
		return m.paramTimes(key)
	}
	ckey := keyCString(key) // a parameter name: interned (lane adapters-cost; was a malloc and a free per read)
	state := C.int64_t(m.state.Load())
	switch kind {
	case C.MOJOLEARN_VALUE_NUMBERS, C.MOJOLEARN_VALUE_ARRAY, C.MOJOLEARN_VALUE_DICT, C.MOJOLEARN_VALUE_INTEGERS,
		C.MOJOLEARN_VALUE_ESTIMATOR_LIST, C.MOJOLEARN_VALUE_TEXTS:
	default:
		return nil, newError("TypeError", fmt.Sprintf("mojolearn: %s's parameter %s is a value of kind %d, which "+
			"this runtime does not read", m.name, key, kind))
	}
	// lane behind-c-a (E3): every part sized by the core (mojolearn_estimator_get_param_sizes: the doubles, the
	// integers and the text bytes get_param_items writes; deleted: this runtime's per-kind table, a DICT's 2n or n
	// numbers, which kinds carry integers or texts, and the sizing call of get_param_items)
	var nNumbers, nIntegers, textLength C.int64_t
	err := m.do("get_param_sizes", func() C.int64_t {
		return C.mojolearn_estimator_get_param_sizes(state, ckey, &nNumbers, &nIntegers, &textLength)
	})
	if err != nil {
		return nil, err
	}
	numbers := make([]float64, int(nNumbers))
	integers := make([]int64, int(nIntegers))
	var text []byte
	if textLength > 0 || kind == C.MOJOLEARN_VALUE_TEXTS {
		text = make([]byte, int(textLength)+1)
	}
	var n C.int64_t
	var np, ip unsafe.Pointer
	if len(numbers) > 0 {
		np = unsafe.Pointer(unsafe.SliceData(numbers))
	}
	if len(integers) > 0 {
		ip = unsafe.Pointer(unsafe.SliceData(integers))
	}
	err = m.do("get_param_items", func() C.int64_t {
		return C.mojolearn_estimator_get_param_items(state, ckey, 0, (*C.double)(np), C.int64_t(len(numbers)),
			(*C.int64_t)(ip), C.int64_t(len(integers)), bytesPtr(text), C.int64_t(len(text)), &n, &textLength)
	})
	if err != nil {
		return nil, err
	}
	var words []string
	if textLength > 0 || (kind == C.MOJOLEARN_VALUE_TEXTS && n > 0) {
		// a TEXTS value of n items is n texts even when they are all empty (no bytes: one empty text per item)
		// (each text, name and key ended by its NUL)
		words = strings.Split(string(text[:textLength]), "\x00")
	}
	switch kind {
	case C.MOJOLEARN_VALUE_NUMBERS, C.MOJOLEARN_VALUE_ARRAY:
		return numbers, nil
	case C.MOJOLEARN_VALUE_INTEGERS:
		return integers, nil
	case C.MOJOLEARN_VALUE_TEXTS:
		return words, nil
	case C.MOJOLEARN_VALUE_ESTIMATOR_LIST:
		out := make([]EstimatorRef, len(integers))
		for i, h := range integers {
			out[i].Handle = h
			if i < len(words) {
				out[i].Name = words[i]
			}
		}
		return out, nil
	}
	if words != nil {
		// a dict of text keys: the n keys, then the n values in numbers[0 .. n)
		d := make(map[string]float64, len(words))
		for i, k := range words {
			d[k] = numbers[i]
		}
		return d, nil
	}
	// a dict of number keys: the n keys, then the n values
	d := make(map[float64]float64, count)
	for i := int64(0); i < count; i++ {
		d[numbers[i]] = numbers[count+i]
	}
	return d, nil
}

// paramOnce is ONE mojolearn_estimator_get_param call with a text buffer of `capacity` bytes (0: NULL, asking the
// length): the value's kind, number and integer, its text and *text_length, which the core ALWAYS writes; a buffer
// too short is refused and nothing is written into it (THE TEXT BUFFER PROTOCOL). The caller holds m.mu.
func (m *Model) paramOnce(key string, capacity int) (kind int64, number float64, integer int64, text string,
	length int64, err error) {
	ckey := keyCString(key) // a parameter name: interned (lane adapters-cost; was a malloc and a free per read)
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

// SavedState is a model's state (Model.ToSavedState): the core's ONE state blob (ABI 14, core-state row 15:
// mojolearn_state_save; fitted or not, every language's saved-state form) as plain bytes, with the options the model
// was made with as Go values (Options, kept for the model's own record of them). The generated Restore<Estimator>
// functions make the model again from it (mojolearn_state_load: another class or another library build is refused
// in the core's words). The plain fields may be written out and read back in another process.
type SavedState struct {
	// Estimator is the Python class name the blob holds (read from the blob by the core when the state is saved).
	Estimator string
	// Fitted says whether the saved model was fitted on labels (its classes_ are read after the restore).
	Fitted bool
	// Blob is the core's state blob.
	Blob []byte
	// Options are the options the model was made with (Save copies them).
	Options []Option
}

// ToSavedState is the model's state blob (mojolearn_state_save, the two-call protocol): plain data that outlives the
// model. Restore it with the generated Restore<Estimator>. (Deleted: the export walk, the labels read.)
func (m *Model) ToSavedState() (*SavedState, error) {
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
	blob, _, err := answerBytes("state_save", 0, func(buf *C.char, size C.int64_t, length *C.int64_t) C.int64_t {
		return C.mojolearn_state_save(family, state, unsafe.Pointer(buf), size, length)
	}, nil)
	if err != nil {
		return nil, err
	}
	// (audit adopt-go-cpp: the class is m.name, the class the core answered for this state when it was made or wrapped
	// (estimatorClass), so the blob holds it; no stateClass call per save. A blob whose class is not known, restored
	// with restoreModel(""), is made of the class the blob holds, by the core)
	return &SavedState{Estimator: m.name, Fitted: m.fitted, Blob: blob, Options: append([]Option(nil), m.opts...)}, nil
}

// stateClass is the Python class a state blob holds, read from the blob itself (mojolearn_state_class, the text
// buffer protocol; nothing is made). Bytes that are no blob are refused in the core's words. The member case
// state_save reads the core's answer through it; no save calls it (ToSavedState knows its class).
func stateClass(blob []byte) (string, error) {
	var ptr unsafe.Pointer
	if len(blob) > 0 {
		ptr = unsafe.Pointer(unsafe.SliceData(blob))
	}
	return textOut("state_class", 64, func(buf *C.char, capacity C.int64_t, length *C.int64_t) C.int64_t {
		return C.mojolearn_state_class(ptr, C.int64_t(len(blob)), buf, capacity, length)
	})
}

// restoreModel makes the model of a SavedState again (mojolearn_state_load, the class expected: the core refuses a
// blob of another class or another library build in its words). The generated Restore<Estimator> functions call it.
func restoreModel(estimator string, s *SavedState) (*Model, error) {
	if s == nil {
		return nil, newError("ValueError", "mojolearn: a nil SavedState")
	}
	if err := checkLibrary(); err != nil {
		return nil, err
	}
	var ptr unsafe.Pointer
	if len(s.Blob) > 0 {
		ptr = unsafe.Pointer(unsafe.SliceData(s.Blob))
	}
	// estimator "": NULL, no class expected: the state is made of the class the blob holds (core-forms R15)
	var cname *C.char
	if estimator != "" {
		cname = C.CString(estimator)
		defer C.free(unsafe.Pointer(cname))
	}
	var family, state C.int64_t
	// (the core takes the process-wide lock for a state load)
	err := ccall("state_load", func() C.int64_t {
		return C.mojolearn_state_load(ptr, C.int64_t(len(s.Blob)), C.MOJOLEARN_DEVICE_DEFAULT, cname, &family, &state)
	})
	if err != nil {
		return nil, err
	}
	m, err := wrapClass(family, state)
	if err != nil {
		return nil, err
	}
	m.opts = append([]Option(nil), s.Options...)
	m.fitted = s.Fitted
	return m, nil
}

// DeviceWord is a device given as text ("gpu", "cpu"; "" for None, the library's own column) as the core's device word
// (ABI 14, lane adapters2; core-admission row 22: mojolearn_device_word refuses any other text in the constructor's
// words). No device is decided here.
func DeviceWord(device string) (int64, error) {
	var word C.int64_t
	var text *C.char
	if device != "" {
		text = C.CString(device)
		defer C.free(unsafe.Pointer(text))
	}
	err := ccall("device_word", func() C.int64_t { return C.mojolearn_device_word(text, 1, &word) })
	return int64(word), err
}

// LoadOn is Load on a device ("gpu", "cpu", or "" for the library's own column): the core checks the word.
func LoadOn(data []byte, device string) (Estimator, error) {
	word, err := DeviceWord(device)
	if err != nil {
		return nil, err
	}
	m, err := loadModelOn("", data, C.int64_t(word))
	if err != nil {
		return nil, err
	}
	return typed(m), nil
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
		takesY: inputs&C.MOJOLEARN_INPUT_Y != 0, yLabels: inputs&C.MOJOLEARN_INPUT_Y_LABELS != 0,
		x3: inputs&C.MOJOLEARN_INPUT_X3 != 0}
	return md, nil
}

// ---- the functions ----------------------------------------------------------------------------------------------

// Output is one visible output of a function: a number (Scalar), or an array (Array: a *Matrix[T] for rank 1 or
// 2, a *Tensor[T] of rank 0 or above 2, in the dtype the function gives). Absent: the function gives no such output for these
// arguments.
type Output struct {
	Name   string
	Scalar float64
	Array  Array
	Absent bool
	// (Deleted, lane w630a 2026-12-23: Fields, an output of one RESULT field per key, genfix4 G4-1, whose one user was
	// read_h5ad's elements; read_h5ad answers a SingleCellData now, task L7)
	// Warnings: set only on the one entry (Name "", Absent) that carries the call's warnings (Outputs.Warnings)
	Warnings []Warning
	// lane adapters-thin (THE CORE FORMS, the one nested reader): a value the core NESTED. Items: a list's or tuple's
	// items in order (Tuple set for a tuple; a split output's parts, a list output's items, a list form's arrays, a
	// container attribute's items in their types, its rows), each an Output named by its index; Map: a mapping's items
	// by key (a nested_result method's dict of dicts: Python's result[a][b] is Get(a).Map.Get(b)); Sparse: a sparse
	// matrix (a csr container attribute)
	Items  []Output
	Tuple  bool
	Map    Outputs
	Sparse *CSR
	// Container: a flag's bool (a scalar the core answers dtype BOOL), a handle's model ([]Estimator for state rows);
	// nil otherwise. (Every output container is the core's, read nested in Items: thin6-core M1.)
	Container any
}

// CSR returns a sparse output (sparse.linalg.splu's L and U, a function's CSR parts data, indices, indptr and shape) as
// a *CSR, to give to another function as it is (lane w791); nil when the output is not one. The parts already in the
// CSR's element types are shared, the others widened (float32 to float64, int32 to int64: exact).
func (o Output) CSR() *CSR {
	if o.Sparse != nil {
		return o.Sparse
	}
	part := func(name string) Array {
		x, _ := o.Map.Get(name)
		return x.Array
	}
	shape, isShape := wideInts(part("shape"))
	indptr, isIndptr := wideInts(part("indptr"))
	indices, isIndices := wideInts(part("indices"))
	data, isData := wideFloats(part("data"))
	if !isShape || !isIndptr || !isIndices || !isData || len(shape) != 2 {
		return nil
	}
	return &CSR{Rows: int(shape[0]), Cols: int(shape[1]), Indptr: indptr, Indices: indices, Data: data}
}

// wideInts is an int32 or int64 vector's elements as int64 (false: another array).
func wideInts(a Array) ([]int64, bool) {
	switch m := a.(type) {
	case *Matrix[int64]:
		return m.Data, true
	case *Matrix[int32]:
		wide := make([]int64, len(m.Data))
		for i, v := range m.Data {
			wide[i] = int64(v)
		}
		return wide, true
	}
	return nil, false
}

// wideFloats is a float32 or float64 vector's elements as float64 (false: another array).
func wideFloats(a Array) ([]float64, bool) {
	switch m := a.(type) {
	case *Matrix[float64]:
		return m.Data, true
	case *Matrix[float32]:
		wide := make([]float64, len(m.Data))
		for i, v := range m.Data {
			wide[i] = float64(v)
		}
		return wide, true
	}
	return nil, false
}

// Outputs are a function's visible outputs, in the order the function documents them, then, when the call raised
// warnings (ABI 11: a RESULT's notices), one entry holding them.
type Outputs []Output

// Warnings returns the warnings the call raised, in the order Python raises them (none: nil).
func (o Outputs) Warnings() []Warning {
	for _, x := range o {
		if x.Warnings != nil {
			return x.Warnings
		}
	}
	return nil
}

// Get returns the output named name.
func (o Outputs) Get(name string) (Output, bool) {
	for _, x := range o {
		if x.Name == name {
			return x, true
		}
	}
	return Output{}, false
}

// Items returns the items of a nested list output (lane adapters-thin: the core answers a list output, a split
// output's parts and a list form's arrays as "<name>.<i>" fields nested by "@nesting"; no "<name>_<i>" parsing).
func (o Outputs) Items(name string) []Output {
	x, _ := o.Get(name)
	return x.Items
}

// NamedArray is one item of a function's named ARRAY LIST (the manifest's "named": passed as "<list>.<name>"; Name ""
// an unnamed item, Python's positional form, passed as "<list>"; a nil Array Python's None).
type NamedArray struct {
	Name  string
	Array Array
}

// appendList appends the items of a function's ARRAY LIST argument: the list's key once per item, in order (C
// repeats the key; capi/mojolearn_core.h THE FUNCTIONS).
func appendList(arrays []fnArray, name string, items []Array, rank int) []fnArray {
	for _, a := range items {
		arrays = append(arrays, fnArray{name, listItem(a), rank})
	}
	return arrays
}

// appendNamed appends the items of a function's named ARRAY LIST argument, each keyed "<list>.<name>"; an item of
// Name "" is an UNNAMED item (Python's positional resample(*arrays)), keyed by the list's name alone (lane last-g1,
// core11: the core answers unnamed items' outputs as a list, one unnamed item's as the array itself).
func appendNamed(arrays []fnArray, name string, items []NamedArray, rank int) []fnArray {
	for _, a := range items {
		key := name
		if a.Name != "" {
			key = name + "." + a.Name
		}
		arrays = append(arrays, fnArray{key, listItem(a.Array), rank})
	}
	return arrays
}

// listItem is an array list's item as sent: a nil item (Python's None) is noneItem, SENT as no array, so the core
// answers it in the list's words (lane last-g1, core11 R7: signal.waverec's "a detail coefficient of None"); it was
// dropped here, as an absent optional array is.
func listItem(a Array) Array {
	if a == nil {
		return noneItem{}
	}
	return a
}

// noneItem is a None item of a function's array list: NULL data, RANK 0 (the core's one None form; an empty array of
// rank 1 is an array).
type noneItem struct{}

// DType returns Float32 (the word sent with no data).
func (noneItem) DType() DType { return Float32 }

// Shape returns no extents (rank 0).
func (noneItem) Shape() []int { return []int{} }

func (noneItem) view() (arrayView, error) {
	return arrayView{dtype: int64(Float32), extents: []C.int64_t{}, tensor: true}, nil
}

// function is one public function of the core: found ONCE by its path (its id, its outputs' names and kinds),
// then called by id.
type function struct {
	path    string
	once    sync.Once
	err     error
	id      C.int64_t
	names   []string
	kinds   []C.int64_t
	scalars int

	// (thin-g1 audit: the `lists` flag is deleted: a list or per-item output is ONE nested Output of its name, read
	// with the other RESULT fields; nothing reads the RESULT's other fields after the outputs any more)
	// (Deleted, lane behind-c-a E4: `follows`, the generated "dtype_follows" fact that made call ask
	// mojolearn_function_output_dtypes a second time: mojolearn_function_call_form answers a following dtype itself.)
	// forms: lane forms-a, the outputs presented in a container or split by their lengths (generated from
	// plan.container_of; applyForms, once per call)
	forms []outputForm

	// numbers: the options the core takes among the arrays (generated from plan.numbers_named; callNumbers)
	numbers []string
}

// inResult: output name is one the core answers in the RESULT and the adapter reads whole (lane adapters-thin, K3: a
// nested output, or the sizes output it is cut by): no dst (a scan of the function's few forms).
func (f *function) inResult(name string) bool {
	for _, fm := range f.forms {
		if (fm.nested || fm.sizes) && fm.name == name {
			return true
		}
	}
	return false
}

// rank1or2 is the manifest rank of an array that may be a vector or a matrix ("[n] or [n,k]").
const rank1or2 = C.MOJOLEARN_FUNCTION_RANK_1_OR_2

// rankAsGiven is the rank word of an array of any rank ("[...]") or of rank 2 or 3: a Matrix passed as rows x cols,
// a Tensor of its own extents.
const rankAsGiven = 2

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
		// (its thread word is the core's: function_run takes the process-wide lock unless it answers GIL_FREE)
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
			f.kinds = append(f.kinds, kind)
			if kind == C.MOJOLEARN_OUTPUT_KIND_SCALAR {
				f.scalars++
			}
		}
	})
	return f.err
}

// requiredArrays is how many of the function's arrays the core describes as required (mojolearn_function_array's
// optional word 0), read from the core when asked: the conformance runner's generic refusal call passes a case's
// arrays to a function that requires some (lane thin-g1, Layer 3: the count is the core's, not generated).
func (f *function) requiredArrays() (int, error) {
	if err := f.resolve(); err != nil {
		return 0, err
	}
	var nParams, nArrays, nOut, devices, modes, flags C.int64_t
	if err := ccall("function_describe", func() C.int64_t {
		return C.mojolearn_function_describe(f.id, &nParams, &nArrays, &nOut, &devices, &modes, &flags)
	}); err != nil {
		return 0, err
	}
	name := (*C.char)(C.malloc(1024))
	defer C.free(unsafe.Pointer(name))
	n := 0
	for k := C.int64_t(0); k < nArrays; k++ { // driver-loop: over the function's few arrays (once per test)
		var dtypes, rank, optional C.int64_t
		if err := ccall("function_array", func() C.int64_t {
			return C.mojolearn_function_array(f.id, k, name, 1024, &dtypes, &rank, &optional)
		}); err != nil {
			return 0, err
		}
		if optional == 0 {
			n++
		}
	}
	return n, nil
}

// call is ONE CALL of the function: the arrays as the caller holds them (none copied; the core converts a dtype
// or layout it does not take as given, once), the named values, every output whose size is known before the
// call allocated here and written by the core, a data-sized one copied once out of the core's RESULT.
func (f *function) call(arrays []fnArray, opts []Option) (Outputs, error) {
	if err := f.resolve(); err != nil {
		return nil, err
	}
	arrays, opts = besides(arrays, opts)
	// (lane thin6-g1: a Set value by its Go type; a function has no parameter table)
	opts, err := paramOptions(nil, opts)
	if err != nil {
		return nil, err
	}
	keys := make([]string, 0, len(opts))
	values := make([]Value, 0, len(opts))
	var given map[string]Array // out= arrays by output name (Dst)
	for _, o := range opts {
		if o.grid != nil {
			return nil, newError("TypeError", fmt.Sprintf("mojolearn: %s takes no ParamGrid", f.path))
		}
		if o.dstOf != "" {
			if t, ok := o.dst.(SessionTensor); ok { // lane w885 (InSession): an option that is no value is one of two
				return f.callIn(t.of, arrays, opts)
			}
			if given == nil {
				given = make(map[string]Array)
			}
			given[o.dstOf] = o.dst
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
	var b arrayBlock
	// driver-loop: over the function's arrays (a few)
	for _, a := range arrays {
		v, err := givenViewOf(a.array)
		if err != nil {
			if given, ok := err.(tensorGiven); ok { // lane w885: a session's tensor: the call is made there
				return f.callIn(given.of, arrays, opts)
			}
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
			// a Vector / BoolVector goes as the rank-1 array it is (was: an (n, 1) matrix when the parameter takes any
			// rank, so the core saw a shape the caller never gave)
			case a.rank == 1 || (a.rank == rank1or2 && v.cols == 1) || v.vector:
				extents = []C.int64_t{C.int64_t(v.rows * v.cols)}
			default:
				extents = []C.int64_t{C.int64_t(v.rows), C.int64_t(v.cols)}
			}
		}
		b.push(p.cstring(a.name), v, extents, &p.pin)
	}
	nOut := len(f.names)
	width := int(C.MOJOLEARN_FUNCTION_RANK_MAX)
	sranks := make([]C.int64_t, nOut+1)
	sdtypes := make([]C.int64_t, nOut+1)
	sforms := make([]C.int64_t, nOut+1)
	sshapes := make([]C.int64_t, (nOut+1)*width)
	var akeysPtr **C.char
	var adataPtr *unsafe.Pointer
	var aranksPtr, adtypesPtr *C.int64_t
	var ashapesPtr **C.int64_t
	// (Deleted, lane w691: THE SIZING CALL'S DTYPE WORDS, this runtime's copy of the block's words with a described
	// array's element dtype in place of its MOJOLEARN_LAYOUT_STRIDED word. The sizing call takes the arrays' addresses
	// now, ABI 17, and the core reads a descriptor's element dtype and a DLPack tensor's shape itself.)
	if len(b.keys) > 0 {
		akeysPtr, adataPtr, aranksPtr, adtypesPtr, ashapesPtr = &b.keys[0], &b.ptrs[0], &b.ranks[0], &b.dtypes[0],
			&b.shapes[0]
	}
	nArrays := C.int64_t(len(b.keys))
	// lane behind-c-a (E4): ONE sizing call, each output's rank, extents, dtype (one that follows an input array's in it)
	// and CALL FORM from the core (deleted: the second call mojolearn_function_output_dtypes for a generated `follows`
	// function, and this runtime's allocation rule on the output's kind, rank, extents, dtype and nested / sizes forms);
	// lane w691: given the block the call takes, its addresses included (the same words, pinned on p.pin)
	err = ccall("function_call_form", func() C.int64_t {
		return C.mojolearn_function_call_form(f.id, p.n(), p.keysPtr(), p.kindsPtr(), p.numbersPtr(), p.integersPtr(),
			p.textsPtr(), p.tuplesPtr(), p.handlesPtr(), nArrays, akeysPtr, adataPtr, aranksPtr, ashapesPtr, adtypesPtr,
			&sranks[0], &sshapes[0], &sdtypes[0], &sforms[0])
	})
	if err != nil {
		return nil, err
	}
	out := make(Outputs, nOut)
	dsts := make([]unsafe.Pointer, nOut+1)
	dranks := make([]C.int64_t, nOut+1)
	ddtypes := make([]C.int64_t, nOut+1)
	dshapes := make([]*C.int64_t, nOut+1)
	var dext []C.int64_t // a given out='s own (rows, cols), per output (made only when one is given)
	p.pin.Pin(&sshapes[0])
	for k := 0; k < nOut; k++ {
		out[k].Name = f.names[k]
		s := sshapes[k*width : k*width+width]
		// a given out= goes to the core as this output's dst WHATEVER the sizing answer says: the core refuses one
		// for an output it does not write into a dst (absent, data-sized, entry-made, TEXT, a result field),
		// in its words (lane final-core `_check_dsts`; lane final-adapt deleted this runtime's own refusal). The skips
		// below are taken only when no out= is given for the output.
		dst, hasDst := given[f.names[k]]
		hasDst = hasDst && dst != nil
		// the core's CALL FORM (E4): NONE an output that does not exist for these values (or the sizes another is cut
		// by), RESULT one kept in the RESULT and read from it below (data-sized, entry-made, TEXT, nested), SCALAR a
		// number in the values; only a DST output gets a buffer here. An entry-omitted one ("entry_omits") is absent by
		// the RESULT's "@present", below
		if sforms[k] == C.MOJOLEARN_CALL_FORM_NONE {
			out[k].Absent = true
			if !hasDst {
				continue
			}
		}
		if !hasDst && sforms[k] != C.MOJOLEARN_CALL_FORM_DST {
			continue
		}
		var a Array
		var dv arrayView
		if hasDst {
			// out= (ABI 11, "dst_of"): the caller's array is this output's dst, described by ITS OWN rank, extents and
			// dtype; the core converts the dtype (float32 / float64 / int32 / int64) or refuses it, and refuses another
			// element count, in its words (lane core-audit3 C2; deleted, lane del2: this runtime's dtype and count
			// test). A nil out= is not given (Python's out=None): the output is made as any other
			if dv, err = viewOf(dst); err != nil {
				return nil, err
			}
			if dv.ptr != nil {
				p.pin.Pin(dv.ptr)
			}
			dsts[k] = dv.ptr
			ddtypes[k] = C.int64_t(dv.dtype)
			if dv.tensor && len(dv.extents) > 0 {
				p.pin.Pin(&dv.extents[0])
				dranks[k] = C.int64_t(len(dv.extents))
				dshapes[k] = &dv.extents[0]
			} else {
				if dext == nil {
					dext = make([]C.int64_t, 2*(nOut+1)) // (only for a call given an out=)
					p.pin.Pin(&dext[0])
				}
				dext[2*k], dext[2*k+1] = C.int64_t(dv.rows), C.int64_t(dv.cols)
				dranks[k] = 2
				dshapes[k] = &dext[2*k]
			}
			out[k].Array = dst
			continue
		} else if sranks[k] <= 2 {
			rows, cols := int64(1), int64(1)
			if sranks[k] >= 1 {
				rows = int64(s[0])
			}
			if sranks[k] == 2 {
				cols = int64(s[1])
			}
			a, dv, err = newMatrixOf(DType(sdtypes[k]), rows, cols)
			if sranks[k] == 1 && err == nil {
				// a rank-1 DST output is a vector (Python's 1-D array), as resultField marks a rank-1 RESULT field
				// (was an (n, 1) matrix: cumulative_dynamic_auc's auc, brier_score's brier_scores, npde's npde,
				// conformal folds "shape [n 1] differs from the expected shape [n]")
				if v, ok := a.(interface{ markVector() }); ok {
					v.markVector()
				}
			}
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
	// (a function may fit or change the estimators it is given: the cached presented forms go stale; presentedForm)
	defer stateMayChange()
	var told []Warning
	err = ccall("function_call", func() C.int64_t {
		rc := C.mojolearn_function_call(f.id, p.n(), p.keysPtr(), p.kindsPtr(), p.numbersPtr(), p.integersPtr(),
			p.textsPtr(), p.tuplesPtr(), p.handlesPtr(), nArrays, akeysPtr, adataPtr, aranksPtr, ashapesPtr,
			adtypesPtr, C.int64_t(nOut), &dsts[0], &dranks[0], &dshapes[0], &ddtypes[0], &scalars[0],
			C.int64_t(f.scalars), &result)
		if rc != 0 {
			told = refusedNotices() // (on the call's thread, whose refusal it reads and leaves)
		}
		return rc
	})
	if result != 0 {
		defer C.mojolearn_result_free(result)
	}
	if err != nil {
		if refusal, ok := err.(*Error); ok {
			refusal.Warnings = told
		}
		return nil, err
	}
	j := 0
	// the RESULT's kept fields, read ONCE when an output needs them (each public field once, nested by the grammar: a
	// nested output is one Output of its name; lane adapters-thin, K1 / K3)
	var kept Outputs
	keptRead := false
	// lane thin8-g1 (core8): the outputs the call found absent (the RESULT's "@present"; nil: every one exists)
	// lane fields-form: the RESULT's ONE read (mojolearn_result_read), made once when the call kept a RESULT: its
	// fields and its form fields ("@present", "@given.<output>"); was the "@present" probe (1 to 2 calls), then the
	// form, names and fields of every read below
	var present []byte
	var rd *resultRead
	if result != 0 {
		if rd, err = readResult(result); err != nil {
			return nil, err
		}
		if i, ok := rd.index["@present"]; ok {
			present = rd.bytesAt(i) // (uint8, one byte per visible output; absent: every output exists)
		}
	}
	for k := 0; k < nOut; k++ {
		if k < len(present) && present[k] == 0 {
			out[k].Absent = true
			out[k].Array = nil
			if f.kinds[k] == C.MOJOLEARN_OUTPUT_KIND_SCALAR {
				j++ // (an absent scalar keeps its place in the values)
			}
			continue
		}
		if f.kinds[k] == C.MOJOLEARN_OUTPUT_KIND_SCALAR {
			out[k].Scalar = float64(scalars[j])
			if sdtypes[k] == C.MOJOLEARN_DTYPE_BOOL {
				// thin6-core M3: a flag output (has_bf16's available) is answered dtype BOOL by the core: Go's bool, by
				// the dtype word (deleted, lane thin6-g1: the generated `boolean` form from the manifest's bool_outputs)
				out[k].Container = scalars[j] != 0
			}
			j++
			continue
		}
		if out[k].Absent || out[k].Array != nil || result == 0 {
			continue
		}
		_, plain := rd.index[f.names[k]]
		if f.inResult(f.names[k]) || !plain {
			// a nested output, or one the RESULT keeps as dotted fields only (a CSR output: distances.indptr, .indices,
			// .data, .shape; was read as one field by its name: "KeyError: the result has no field 'distances'" in
			// neighbors_graph, shared_neighbors_graph, fingerprint_radius_neighbors_graph, spatial_neighbors)
			if !keptRead {
				if kept, err = rd.outputs(nil); err != nil {
					return nil, err
				}
				keptRead = true
			}
			if x, ok := kept.Get(f.names[k]); ok {
				out[k] = x
			} else {
				out[k].Absent = true
			}
			continue
		}
		a, err := rd.field(f.names[k])
		if err != nil {
			return nil, err
		}
		out[k].Array = a
	}
	if keptRead {
		// every public RESULT field by its own name, as the C runner reads any field (the Mojo adapter's every_field):
		// a field no output of the function names (lowbit.pack's w and b of its nested weights, deeponet_backward's
		// branch_weights_0) is one more Output of its name; nothing more is read (the RESULT's one read, above)
		named := make(map[string]bool, nOut)
		for _, n := range f.names { // small-loop(the function's outputs, a handful)
			named[n] = true
		}
		for _, x := range kept { // small-loop(the RESULT's fields, a handful)
			if !named[x.Name] && x.Name != "" && x.Name[0] != '@' {
				out = append(out, x)
			}
		}
	}
	// (lane adapters-thin: a list or per-item output is one nested Output of its name, read above; deleted: the
	// "<name>_<i>" fields appended after the outputs)
	if len(f.forms) > 0 {
		// kept containers, flags, handles, states; a sizes output leaves (the core's), once per call. A handle output
		// that may be a given model is the one given when the core says so (core-forms R17: "@given.<output>", the
		// parameter's name; one read per such output, only for a function whose manifest names one)
		var given map[string]string
		for _, form := range f.forms { // small-loop(the function's output forms, a handful)
			if form.handle && rd != nil {
				// a handle output is the EXACT int64 word of its RESULT field, as the C program reads it
				// (member_cases_run.h mc_take_states: "only that exact int64 word is a handle"), never the double of
				// the values buffer: a handle above 2^53 does not survive a float64 (a handle is its index plus its
				// generation << 32). From the RESULT's one read, no call.
				if _, ok := rd.index[form.name]; ok {
					if a, ferr := rd.field(form.name); ferr == nil {
						if w, isInt := int64Words(a); isInt && len(w) == 1 {
							for k := range out { // small-loop(the function's outputs, a handful)
								if out[k].Name == form.name && !out[k].Absent {
									out[k].Array = a
								}
							}
						}
					}
				}
			}
			if form.handle && form.given != "" && rd != nil {
				if name := rd.text("@given." + form.name); name != "" {
					if given == nil {
						given = map[string]string{}
					}
					given[form.name] = name
				}
			}
		}
		if out, err = applyForms(out, f.forms, keys, values, given); err != nil {
			return nil, err
		}
	}
	if result != 0 {
		// the function's warnings (ABI 11, THE ONE LIST row 2: on its RESULT)
		return withNotices(out, result, nil, false)
	}
	return out, nil
}

// (Deleted, lane behind-c-a E4: dataSized, this runtime's test of an output's extents for a data-sized one: the core
// forms it MOJOLEARN_CALL_FORM_RESULT, mojolearn_function_call_form.)

// TextValue is a TEXT output the core declares of rank 0: one string (adapters3, wire6 W6-3: Sequential.layers' layer
// name). It is an output only; given as an input it is refused.
type TextValue string

// DType is Text.
func (t TextValue) DType() DType { return Text }

// Shape is empty (rank 0).
func (t TextValue) Shape() []int { return nil }

func (t TextValue) view() (arrayView, error) {
	return arrayView{}, newError("TypeError", "mojolearn: a text output is not an array input")
}

// (Deleted, lane fields-form: presentOf, the "@present" probe by a sizing and a copy call; the function call reads the
// uint8 form field from its RESULT's one read.)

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
	if dt == C.MOJOLEARN_DTYPE_DATETIME || dt == C.MOJOLEARN_DTYPE_TIMEDELTA {
		// lane w22-tools: a tick field read by name keeps its unit word, which only the RESULT's directory lists (word
		// 14): read through the one directory read (fieldAt wraps it as Ticks); was the bare int64 ticks. Tick fields
		// only: every other field is read by name as before
		r, err := readResult(result)
		if err != nil {
			return nil, err
		}
		if i, ok := r.index[name]; ok {
			return r.fieldAt(i)
		}
	}
	return shapedField(name, rank, rows, cols, dt, shape, func(ptr unsafe.Pointer, n C.int64_t) error {
		return ccall("result_get", func() C.int64_t {
			return C.mojolearn_result_get(result, cname, ptr, n, -1, &rows, &cols, &dt)
		})
	})
}

// shapedField is a RESULT field as its Go array, from its rank, its sizing words (rows, cols: mojolearn_result_get's),
// its dtype and extents, its stored bytes written by fill (n bytes, as stored) once into the array: resultField's
// result_get by name, or resultRead's copy from the address its one read lists (lane fields-form).
func shapedField(name string, rank, rows, cols, dt C.int64_t, shape []C.int64_t,
	fill func(ptr unsafe.Pointer, n C.int64_t) error) (Array, error) {
	var err error
	if DType(dt) == Text {
		// a TEXT field (get_feature_names_out's names, ABI 10): rows values, cols its BYTE count, copied as stored
		// and split once into Labels. A U8 field (ABI 11: raw bytes, not only 0 / 1) is a Matrix[uint8] below.
		n := int64(cols)
		text := make([]byte, n)
		if n > 0 {
			if err = fill(unsafe.Pointer(unsafe.SliceData(text)), C.int64_t(n)); err != nil {
				return nil, err
			}
		}
		if rank == 0 {
			// adapters3 (wire6 W6-3): a TEXT field the core declares of rank 0 is ONE string (Sequential.layers' name):
			// its byte count less the one NUL that ends it, a NUL inside kept (a decoded text may hold one; it was cut
			// at its first NUL)
			n := len(text)
			if n > 0 && text[n-1] == 0 {
				n--
			}
			return TextValue(string(text[:n])), nil
		}
		values := splitText(text)
		if rank == 2 && int64(len(values)) == int64(shape[0])*int64(shape[1]) {
			// the labels of several outputs (one label a step of a recurrent classifier): rows x cols, row by row
			return &LabelMatrix{Rows: int(shape[0]), Cols: int(shape[1]), Data: values}, nil
		}
		return values, nil
	}
	if DType(dt) == C.MOJOLEARN_DTYPE_NONE {
		return nil, nil
	}
	if dt == C.MOJOLEARN_DTYPE_ESTIMATOR {
		// lane adopt-go-cpp (core-forms B1 / B3 / B4, AUDIT ADDENDA): an ESTIMATOR field holds the handles THE CALLER
		// GAVE (never a new state): EstimatorRefs, as Param answers a nested estimator; its int64 words read once
		n := int64(rows) * max(int64(cols), 1)
		if rank == 0 {
			n = 1
		}
		words := make([]int64, n)
		if n > 0 {
			if err := fill(unsafe.Pointer(unsafe.SliceData(words)), C.int64_t(8*n)); err != nil {
				return nil, err
			}
		}
		refs := make(EstimatorRefs, n)
		for i, h := range words { // small-loop(the field's few handles)
			refs[i].Handle = h
		}
		return refs, nil
	}
	width := int64(cols)
	if cols == C.MOJOLEARN_COLS_ZERO_WIDTH {
		// parity-api (2026-12-09): a zero-width field (scikit-learn's (n, 0)): a Matrix of rows x 0, nothing to copy
		width = 0
	} else if width == 0 {
		width = 1
	}
	var a Array
	var dv arrayView
	if rank == 0 {
		// lane thin8-g1 (mrun-g1: was a 1 x 1 Matrix): a rank-0 field is ONE number of rank 0, a *Tensor[T] of no
		// extents (Shape() []), as the core keeps it
		a, dv, err = newTensorOf(DType(dt), []int{})
	} else if rank <= 2 {
		a, dv, err = newMatrixOf(DType(dt), int64(rows), width)
		if rank == 1 && err == nil {
			// audit r8-go-py (go-crash-probe: Generator.uniform(shape=4) "values: shape [4 1]", the C runner's [4]): a
			// rank-1 field is a vector (Python's 1-D array), as Vector makes one; was an (n, 1) matrix
			if v, ok := a.(interface{ markVector() }); ok {
				v.markVector()
			}
		}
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
	count := int64(rows) * width
	if rank == 0 {
		count = 1 // (lane thin8-g1: one element whatever rows / cols the sizing words say)
	}
	if dv.ptr == nil || count == 0 {
		return a, nil
	}
	if err = fill(dv.ptr, C.int64_t(count*elemSize(dv.dtype))); err != nil {
		return nil, err
	}
	return a, nil
}

// verifyLane is the lane of the verify test named test (mojolearn_verify_find: an unknown name is refused in the
// core's words). Once per Verify call that names a test.
func verifyLane(test string) (int64, error) {
	if err := checkLibrary(); err != nil {
		return 0, err
	}
	name := C.CString(test)
	defer C.free(unsafe.Pointer(name))
	var lane C.int64_t
	if err := ccall("verify_find", func() C.int64_t { return C.mojolearn_verify_find(name, &lane) }); err != nil {
		return 0, err
	}
	return int64(lane), nil
}

// verifyColumns (ABI 12, lane CORE-VERIFY) runs THE CORE VERIFY: mojolearn_verify_run over lane (the generated Verify
// passes the manifest's verify_all, every lane, or the lane of the test it names) with flags, or, with coverage,
// mojolearn_verify_coverage (the core holds its process-wide lock for
// the whole run: it makes, fits and frees states of kinds without MOJOLEARN_GIL_FREE and calls functions); the RESULT's fields
// (the manifest's names, passed by the generated Verify) are read once each by name, the RESULT freed. The core
// compares and hashes; this reads.
func verifyColumns(coverage bool, flags int64, lane int64, fields []string) (map[string]Array, error) {
	if err := checkLibrary(); err != nil {
		return nil, err
	}
	var result C.int64_t
	var err error
	if coverage {
		err = ccall("verify_coverage", func() C.int64_t { return C.mojolearn_verify_coverage(&result) })
	} else {
		err = ccall("verify_run", func() C.int64_t {
			return C.mojolearn_verify_run(C.int64_t(lane), C.int64_t(flags), &result)
		})
	}
	if err != nil {
		return nil, err
	}
	defer func() { C.mojolearn_result_free(result) }()
	// (lane fields-form: the RESULT's one read, every column copied from it; a field it does not list read by name and
	// refused in the core's words, as before)
	read, err := readResult(result)
	if err != nil {
		return nil, err
	}
	out := make(map[string]Array, len(fields))
	for _, name := range fields {
		a, ferr := read.field(name)
		if ferr != nil {
			return nil, ferr
		}
		out[name] = a
	}
	return out, nil
}

// ---- constants --------------------------------------------------------------------------------------------------

// ConstPair is one (key, value) entry of a constant given as a list of pairs; a nil Key is Python's None.
type ConstPair struct {
	Key   any
	Value any
}

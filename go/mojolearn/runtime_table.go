// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// THE TABLE X (hand-written, generic; lane forms-c, 2026-12-08; capi/mojolearn_core.h "A TABLE X", plan.py
// TABLE_FORM). An X whose columns are not all numbers (text with missing values, categoricals) is ONE borrowed
// mojolearn_table passed where x goes, with MOJOLEARN_X_TABLE in x_dtype. Go's natural table is a *Table of typed
// columns:
//   - NumbersColumn(data): any slice of a Number element type, LENT BY POINTER as a rank-1 mojolearn_strided (no copy; the
//     core converts once);
//   - TextsColumn(values, missing): Go strings (missing[r] true: the missing category, Python's None), laid out ONCE as one
//     CELLS piece: a uint8 tag per row (MOJOLEARN_CELL_TEXT / _NONE), an int64 word per row (0 for a text), the bytes of
//     the texts back to back and rows + 1 int64 offsets. Strings go as they are (no UTF-8 check: Go strings are bytes);
//   - Categorical(codes, categories): integer codes counting from 0 (a negative code is missing, pandas' form) by
//     pointer as a CODES piece, the categories one TextsColumn or NumbersColumn (their rows are the categories in code
//     order); CategoricalOneBased for codes that count from 1 (0 or below missing): MOJOLEARN_COLUMN_ONE_BASED, the
//     core reads them so.
// A *Table is an Array: every method whose X is a matrix of rows takes it (the generated methods' x Array), and a fit's
// eval_set X (KeywordArrays("eval_set", ...)) too. The core admits it once; only GradientBoosting reads text and
// categorical columns (its cat_features); any other estimator refuses a column that is not numbers in words.
//
// LIFETIME (TABLE_FORM's rule): every piece is lent for the one call. The descriptors, the laid-out cells and the
// caller's slices are Go memory, PINNED for the call (runtime.Pinner: the descriptors hold Go pointers) and unpinned
// after it; the core copies what a fitted model keeps (the category map). The caller may change or drop the table
// once the call has returned.
//
// Cost (Care): a table is built per call that is given one: one descriptor per column, and for a TextsColumn one pass
// over its strings (the CELLS layout, the one copy). A numeric X (a *Matrix) never reaches this file: it keeps its path
// (an interface call, as before). Nothing here encodes, sorts, hashes, parses or shifts a value or a code.

package mojolearn

/*
#include <stdlib.h>
#include "mojolearn_core.h"
*/
import "C"

import (
	"fmt"
	"runtime"
	"unsafe"
)

// TableX is the dtype word of a *Table (MOJOLEARN_X_TABLE): its DType.
const TableX DType = C.MOJOLEARN_X_TABLE

// Table is THE TABLE X: Rows samples, one TableColumn per feature (NumbersColumn, TextsColumn, Categorical), in X's column order.
type Table struct {
	Rows    int
	Columns []TableColumn
}

// TableColumn is one column of a Table: made by NumbersColumn, TextsColumn, Categorical or CategoricalOneBased.
type TableColumn interface {
	// piece is the column's piece for feature `feature`, its descriptor buffers appended to pins (b.pins)
	piece(feature int, b *tableBuild) (C.mojolearn_column, int, error)
}

// tableBuild collects the Go buffers a table's descriptors point at: pinned for the call (arrayView.pins).
type tableBuild struct {
	pins []unsafe.Pointer
}

func (b *tableBuild) pin(p unsafe.Pointer) unsafe.Pointer {
	if p != nil {
		b.pins = append(b.pins, p)
	}
	return p
}

// emptyCell is the non-NULL address of a 0-row piece's buffers (never read: a 0-row piece has no element).
var emptyCell [8]byte

// ---- numbers ------------------------------------------------------------------------------------------------------

type numbersColumn struct {
	data  unsafe.Pointer
	rows  int
	dtype int64
	size  int64
}

// NumbersColumn is a column of numbers, lent by pointer (a rank-1 mojolearn_strided over data: no copy).
func NumbersColumn[T Number](data []T) TableColumn {
	var zero T
	c := numbersColumn{rows: len(data), dtype: int64(dtypeOf[T]()), size: int64(unsafe.Sizeof(zero))}
	if len(data) > 0 {
		c.data = unsafe.Pointer(unsafe.SliceData(data))
	}
	return c
}

// strided is one rank-1 descriptor over rows elements of dtype at data (element size `size` bytes).
func strided(b *tableBuild, data unsafe.Pointer, rows int, dtype, size int64) *C.mojolearn_strided {
	if data == nil {
		data = unsafe.Pointer(&emptyCell[0])
	}
	d := describe(b.pin(data), dtype, size, int64(rows))
	b.pin(unsafe.Pointer(d))
	return d
}

func (c numbersColumn) piece(feature int, b *tableBuild) (C.mojolearn_column, int, error) {
	d := strided(b, c.data, c.rows, c.dtype, c.size)
	return C.mojolearn_column{kind: C.MOJOLEARN_COLUMN_NUMBERS, feature: C.int64_t(feature), rows: C.int64_t(c.rows),
		data: unsafe.Pointer(d)}, c.rows, nil
}

// ---- texts --------------------------------------------------------------------------------------------------------

type textsColumn struct {
	values  []string
	missing []bool
}

// TextsColumn is a column of texts; missing (nil: none) marks the rows whose value is missing (the missing category, as
// Python's None). It is laid out once per call as one CELLS piece.
func TextsColumn(values []string, missing []bool) TableColumn {
	return textsColumn{values: values, missing: missing}
}

func (c textsColumn) piece(feature int, b *tableBuild) (C.mojolearn_column, int, error) {
	n := len(c.values)
	if c.missing != nil && len(c.missing) != n {
		return C.mojolearn_column{}, 0, newError("ValueError", fmt.Sprintf("mojolearn: table column %d holds %d "+
			"texts and %d missing marks", feature, n, len(c.missing)))
	}
	size := 0
	for _, s := range c.values {
		size += len(s)
	}
	// THE CELLS LAYOUT (the one copy): a tag and a word per row, the texts' bytes back to back, rows + 1 offsets
	tags := make([]uint8, max(n, 1))
	words := make([]int64, max(n, 1))
	text := make([]byte, 0, max(size, 1))
	offsets := make([]int64, n+1)
	for r, s := range c.values {
		if c.missing != nil && c.missing[r] {
			tags[r] = C.MOJOLEARN_CELL_NONE
		} else {
			tags[r] = C.MOJOLEARN_CELL_TEXT
			text = append(text, s...)
		}
		offsets[r+1] = int64(len(text))
	}
	if len(text) == 0 {
		text = append(text, 0)
	}
	return C.mojolearn_column{kind: C.MOJOLEARN_COLUMN_CELLS, feature: C.int64_t(feature), rows: C.int64_t(n),
		data: b.pin(unsafe.Pointer(&tags[0])), aux: b.pin(unsafe.Pointer(&words[0])),
		text: b.pin(unsafe.Pointer(&text[0])), offsets: (*C.int64_t)(b.pin(unsafe.Pointer(&offsets[0])))}, n, nil
}

// ---- categoricals -------------------------------------------------------------------------------------------------

// CodeInt is the element type of a Categorical's codes.
type CodeInt interface {
	int8 | int16 | int32 | int64 | uint8 | uint16 | uint32 | uint64
}

func codeDType[T CodeInt]() int64 {
	var zero T
	switch any(zero).(type) {
	case int8:
		return C.MOJOLEARN_DTYPE_I8
	case int16:
		return C.MOJOLEARN_DTYPE_I16
	case int32:
		return C.MOJOLEARN_DTYPE_I32
	case uint8:
		return C.MOJOLEARN_DTYPE_U8
	case uint16:
		return C.MOJOLEARN_DTYPE_U16
	case uint32:
		return C.MOJOLEARN_DTYPE_U32
	case uint64:
		return C.MOJOLEARN_DTYPE_U64
	}
	return C.MOJOLEARN_DTYPE_I64
}

type codesColumn struct {
	codes      unsafe.Pointer
	rows       int
	dtype      int64
	size       int64
	flags      int64
	categories TableColumn
}

func codesOf[T CodeInt](codes []T, categories TableColumn, flags int64) TableColumn {
	var zero T
	c := codesColumn{rows: len(codes), dtype: codeDType[T](), size: int64(unsafe.Sizeof(zero)), flags: flags,
		categories: categories}
	if len(codes) > 0 {
		c.codes = unsafe.Pointer(unsafe.SliceData(codes))
	}
	return c
}

// Categorical is a categorical column: codes counting from 0 (a negative code is missing) into categories (a
// TextsColumn or NumbersColumn: the categories in code order), the codes lent by pointer (a CODES piece; no code is shifted).
func Categorical[T CodeInt](codes []T, categories TableColumn) TableColumn {
	return codesOf(codes, categories, 0)
}

// CategoricalOneBased is a categorical column whose codes count from 1 (code c is category c - 1; 0 or below is
// missing): MOJOLEARN_COLUMN_ONE_BASED, read so by the core.
func CategoricalOneBased[T CodeInt](codes []T, categories TableColumn) TableColumn {
	return codesOf(codes, categories, C.MOJOLEARN_COLUMN_ONE_BASED)
}

func (c codesColumn) piece(feature int, b *tableBuild) (C.mojolearn_column, int, error) {
	if c.categories == nil {
		return C.mojolearn_column{}, 0, newError("ValueError", fmt.Sprintf("mojolearn: table column %d is a "+
			"Categorical without categories", feature))
	}
	if _, nested := c.categories.(codesColumn); nested {
		return C.mojolearn_column{}, 0, newError("ValueError", fmt.Sprintf("mojolearn: table column %d's "+
			"categories are a Categorical (give a TextsColumn or a NumbersColumn)", feature))
	}
	// the categories' one piece, in a block of its own (aux: count pieces)
	block := make([]C.mojolearn_column, 1)
	cat, _, err := c.categories.piece(feature, b)
	if err != nil {
		return C.mojolearn_column{}, 0, err
	}
	block[0] = cat
	d := strided(b, c.codes, c.rows, c.dtype, c.size)
	return C.mojolearn_column{kind: C.MOJOLEARN_COLUMN_CODES, feature: C.int64_t(feature), rows: C.int64_t(c.rows),
		flags: C.int64_t(c.flags), data: unsafe.Pointer(d), aux: b.pin(unsafe.Pointer(&block[0])), count: 1}, c.rows, nil
}

// ---- the table ----------------------------------------------------------------------------------------------------

// DType returns TableX.
func (t *Table) DType() DType { return TableX }

// Shape returns {Rows, len(Columns)}.
func (t *Table) Shape() []int { return []int{t.Rows, len(t.Columns)} }

// view lays the table out as the header's descriptors: one mojolearn_table over one piece per column, every buffer
// they point at listed in the view's pins (pinned by the caller for the call: pinViews).
func (t *Table) view() (arrayView, error) {
	if t == nil {
		return arrayView{absent: true}, nil
	}
	if t.Rows < 0 || len(t.Columns) == 0 {
		return arrayView{}, newError("ValueError", fmt.Sprintf("mojolearn: a table of %d rows and %d columns",
			t.Rows, len(t.Columns)))
	}
	b := &tableBuild{}
	pieces := make([]C.mojolearn_column, len(t.Columns))
	// driver-loop: over the table's columns (one descriptor each)
	for j, col := range t.Columns {
		if col == nil {
			return arrayView{}, newError("ValueError", fmt.Sprintf("mojolearn: table column %d is nil", j))
		}
		p, rows, err := col.piece(j, b)
		if err != nil {
			return arrayView{}, err
		}
		if rows != t.Rows {
			return arrayView{}, newError("ValueError", fmt.Sprintf("mojolearn: table column %d holds %d rows; the "+
				"table has %d", j, rows, t.Rows))
		}
		pieces[j] = p
	}
	d := &C.mojolearn_table{rows: C.int64_t(t.Rows), cols: C.int64_t(len(t.Columns)),
		n_pieces: C.int64_t(len(pieces)), pieces: (*C.mojolearn_column)(b.pin(unsafe.Pointer(&pieces[0])))}
	v := arrayView{rows: int64(t.Rows), cols: int64(len(t.Columns)), dtype: C.MOJOLEARN_X_TABLE, pins: b.pins}
	v.ptr = unsafe.Pointer(d)
	return v, nil
}

// ---- lane interchange: DLPACK AND THE ARROW C DATA INTERFACE (header section of that name) -------------------------

// arrowColumn is one Arrow C data interface chunk passed through (MOJOLEARN_COLUMN_ARROW): the producer's structs.
type arrowColumn struct {
	array  unsafe.Pointer
	schema unsafe.Pointer
}

// ArrowColumn is a column given as ONE Arrow C data interface chunk (struct ArrowArray *, struct ArrowSchema *, C
// memory of its producer: Arrow Go's cdata, DuckDB, Polars), passed through as it is. The core reads it: numbers by
// pointer where it can, a fixed-size list as a matrix, strings and dictionaries as GradientBoosting's categories, nulls
// by the core's rule. A *Table of such columns is also taken as a y, a sample_weight or a function's array. BORROWED for
// the call; release both structs once afterwards (ReleaseArrow).
func ArrowColumn(array, schema unsafe.Pointer) TableColumn {
	return arrowColumn{array: array, schema: schema}
}

func (c arrowColumn) piece(feature int, b *tableBuild) (C.mojolearn_column, int, error) {
	if c.array == nil || c.schema == nil {
		return C.mojolearn_column{}, 0, newError("ValueError", fmt.Sprintf("mojolearn: table column %d: an Arrow "+
			"column needs its ArrowArray and its ArrowSchema", feature))
	}
	rows := int(*(*C.int64_t)(c.array)) // the ArrowArray's first word: its length
	return C.mojolearn_column{kind: C.MOJOLEARN_COLUMN_ARROW, feature: C.int64_t(feature), rows: C.int64_t(rows),
		data: c.array, aux: c.schema}, rows, nil
}

// ReleaseArrow calls an ArrowArray's and an ArrowSchema's release callbacks once each (either may be nil; a released
// struct's release is NULL, so a second call does nothing): Go cannot call a C function pointer itself.
func ReleaseArrow(array, schema unsafe.Pointer) {
	C.mojolearn_arrow_release(array, schema)
}

// (Deleted, lane w691, ABI 17: DLPack and DescribeDLPack, the tensor DESCRIBED by the deleted mojolearn_dlpack_describe,
// a second way in beside DLPackTensor's direct form, which every array argument, a function's included, now takes.)

// FreeDLPack calls the tensor's deleter once (after the last call that reads it).
func FreeDLPack(managed unsafe.Pointer, versioned bool) {
	flags := C.int64_t(0)
	if versioned {
		flags = C.MOJOLEARN_DLPACK_VERSIONED
	}
	C.mojolearn_dlpack_free(managed, flags)
}

// DLPackTensor (lane w687, task L4 of docs/plans/CROSS_LANGUAGE_DEVICE_INTEROP_2026-12-22.md; ABI 17) OWNS one DLPack
// managed tensor, in both directions:
//   - IN: wrap a producer's export (an unsafe.Pointer to a DLManagedTensor from cgo: CUDA code, a C library, any DLPack
//     producer) with OwnDLPack and pass it where an estimator's or model's array goes (a Program's RunTorch / Run on
//     CUDA / ROCm tensors, a fit's X, a function's array): the tensor ITSELF (the direct form,
//     MOJOLEARN_LAYOUT_DLPACK), described by the core at the call's entry and refused there in its words when it cannot
//     be read (lane w691: a function's sizing call reads it too, so a function takes it as every call does). AsOutput
//     marks a caller's own output of a run (MOJOLEARN_ARRAY_INOUT). LendDLPack makes one over a host slice's memory.
//   - OUT: a run's device output ("output0", ...) is a *DLPackTensor in its Output.Array: the core's export (kDLCUDA /
//     kDLROCM, no copy).
//   - Close calls mojolearn_dlpack_free (the producer's deleter) EXACTLY ONCE; a finalizer calls it when the owner is
//     collected unclosed. Release hands the pointer to a consumer (DLPack's consume-once rule: the consumer then calls
//     the deleter) and disarms both.
// SYNCHRONIZATION: give the run the producer's stream (its "stream" keyword: a CUstream / hipStream_t as an integer;
// the core waits on it), or synchronize the producer first and give 0. Nothing here waits or polls.
type DLPackTensor struct {
	managed   unsafe.Pointer
	versioned bool
	inout     bool
	// lane w691: a LENT tensor's host Array (LendDLPack) and the Pinner holding its Go memory where the core's tensor
	// points; nil for a producer's tensor. Unpinned by Close (or the finalizer), after the deleter.
	keep Array
	pin  *runtime.Pinner
}

// LendDLPack (lane w691, ABI 17; header "DLPACK AND THE ARROW C DATA INTERFACE", OUT) makes A CPU DLPACK TENSOR over a
// host Array's own memory (kDLCPU, explicit element strides): made by the CORE (mojolearn_dlpack_lend: no copy, the
// tensor's layout written by the core, never here), owned by the answer, whose Close (or finalizer) calls the deleter
// EXACTLY ONCE, ending the core's export. The owner keeps the Array and pins its Go memory until Close: after Release
// keep the owner until the consumer is done with the tensor. Refused in the core's words: text, date-time and 4-byte
// logical arrays. For tests and interchange: give it where an array goes, as any DLPackTensor.
func LendDLPack(a Array, versioned bool) (*DLPackTensor, error) {
	v, err := givenViewOf(a)
	if err != nil {
		return nil, err
	}
	if v.absent {
		return nil, newError("ValueError", "mojolearn: LendDLPack takes an array, got none")
	}
	pin := new(runtime.Pinner)
	v.pinTo(pin)
	pin.Pin(v.ptr)
	d := (*C.mojolearn_strided)(v.ptr) // a described array: its own descriptor
	if v.dtype&C.MOJOLEARN_LAYOUT_STRIDED == 0 {
		ext := memberExtents(v)
		words := make([]int64, len(ext))
		for k := range ext { // driver-loop: over the array's axes (at most 8)
			words[k] = int64(ext[k])
		}
		d = describe(v.ptr, v.dtype&^int64(C.MOJOLEARN_LAYOUT_COLUMN_MAJOR), 0, words...)
		pin.Pin(d)
	}
	flags := C.int64_t(0)
	if versioned {
		flags = C.MOJOLEARN_DLPACK_VERSIONED
	}
	var managed C.int64_t
	err = ccall("dlpack_lend", func() C.int64_t { // (lane w691a: the entry named as every ccall names it)
		return C.mojolearn_dlpack_lend(d, flags, nil, nil, &managed)
	})
	runtime.KeepAlive(a)
	if err != nil {
		pin.Unpin()
		return nil, err
	}
	// (the int64 word as the C pointer it is, read as an unsafe.Pointer: no uintptr step, as result_dlpack's)
	t := &DLPackTensor{managed: *(*unsafe.Pointer)(unsafe.Pointer(&managed)), versioned: versioned, keep: a, pin: pin}
	runtime.SetFinalizer(t, (*DLPackTensor).Close)
	return t, nil
}

// OwnDLPack owns the managed tensor at managed (versioned: a DLManagedTensorVersioned); nothing else may free it.
func OwnDLPack(managed unsafe.Pointer, versioned bool) *DLPackTensor {
	t := &DLPackTensor{managed: managed, versioned: versioned}
	runtime.SetFinalizer(t, (*DLPackTensor).Close)
	return t
}

// Pointer returns the managed tensor (still owned here; nil after Close or Release).
func (t *DLPackTensor) Pointer() unsafe.Pointer { return t.managed }

// Versioned says whether it is a DLManagedTensorVersioned.
func (t *DLPackTensor) Versioned() bool { return t.versioned }

// Close calls the tensor's deleter once; a second Close does nothing. A lent tensor's Array is unpinned after it.
func (t *DLPackTensor) Close() error {
	if t == nil {
		return nil
	}
	if t.managed != nil {
		FreeDLPack(t.managed, t.versioned)
		t.managed = nil
	}
	if t.pin != nil {
		t.pin.Unpin() // (lane w691: a lent tensor's memory, after the deleter that ended the core's export)
		t.pin, t.keep = nil, nil
	}
	runtime.SetFinalizer(t, nil)
	return nil
}

// Release hands the managed tensor to a DLPack consumer and disarms the owner (the consumer calls the deleter). A
// lent tensor's Array stays pinned and referenced until Close or the owner's collection.
func (t *DLPackTensor) Release() unsafe.Pointer {
	p := t.managed
	t.managed = nil
	if t.pin == nil {
		runtime.SetFinalizer(t, nil)
	}
	return p
}

// AsOutput is the same tensor as a run's own output the core writes (MOJOLEARN_ARRAY_INOUT), given after the inputs,
// one per program output in order (io_layout's "outputs" rows size them). It shares the owner: close only one.
func (t *DLPackTensor) AsOutput() Array { return dlpackOut{t} }

// DType is the direct form's layout word (MOJOLEARN_LAYOUT_DLPACK): the element type is the tensor's own, read by the
// core (as a Table's DType is its layout word).
func (t *DLPackTensor) DType() DType { return DType(C.MOJOLEARN_LAYOUT_DLPACK) }

// Shape is nil: the tensor states its extents, read by the core.
func (t *DLPackTensor) Shape() []int { return nil }

func (t *DLPackTensor) word() int64 {
	w := int64(C.MOJOLEARN_LAYOUT_DLPACK)
	if t.versioned {
		w |= int64(C.MOJOLEARN_DLPACK_VERSIONED)
	}
	return w
}

// view: the managed tensor's address with the direct form's word (one case of the packer, once per array per call;
// rows and columns are not read for it).
func (t *DLPackTensor) view() (arrayView, error) {
	if t == nil {
		return arrayView{absent: true}, nil
	}
	if t.managed == nil {
		// lane w687a: a closed or released owner is not an absent optional array (it was given): refused, never NULL
		return arrayView{}, newError("ValueError", "mojolearn: a DLPackTensor given to a call was closed or released")
	}
	// lane w687a: THE OWNER pinned for the call (pinTo / blockWord pin `pins` on the call's runtime.Pinner): the
	// Pinner holds the *DLPackTensor, so it stays reachable and its finalizer (Close: the producer's deleter) cannot run
	// while C reads the tensor, even when the caller's own variable is dead after the call is made. The tensor's memory
	// is C memory (Pin does nothing for it). One slice of one pointer per DLPack array, paid only by such a call.
	return arrayView{ptr: t.managed, rows: 1, cols: 1, dtype: t.word(), pins: []unsafe.Pointer{unsafe.Pointer(t)}}, nil
}

type dlpackOut struct{ t *DLPackTensor }

func (o dlpackOut) DType() DType { return o.t.DType() }
func (o dlpackOut) Shape() []int { return nil }
func (o dlpackOut) view() (arrayView, error) {
	v, err := o.t.view()
	v.dtype |= int64(C.MOJOLEARN_ARRAY_INOUT)
	return v, err
}


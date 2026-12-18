// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: 2026 Andrew Hendel and contributors

// THE TABLE X (lane forms-c, runtime_table.go) and today's C words (ABI 15): the descriptors read back word by word as
// capi/mojolearn_core.h lays them out. None needs the core.

package mojolearn

import (
	"reflect"
	"testing"
	"unsafe"
)

// the header's mojolearn_column and mojolearn_table, as Go reads their words
type columnWords struct {
	kind, feature, rows, flags int64
	data, aux, text            unsafe.Pointer
	offsets                    *int64
	itemsize, stride, count    int64
	reserved                   int64
}

type tableWords struct {
	rows, cols, nPieces int64
	pieces              *columnWords
	flags, reserved     int64
}

type stridedWords struct {
	data                     unsafe.Pointer
	dtype, rank, unit, flags int64
	count, extent0           int64
	_                        [7]int64
	stride0                  int64
}

// A table of a numbers, a text and a categorical column: MOJOLEARN_X_TABLE, one piece per column in column order,
// the numbers lent by pointer (rank-1 strided), the texts laid out once as CELLS (tags TEXT / NONE, words 0, the
// bytes back to back, rows + 1 offsets), the codes lent by pointer with one category piece; every buffer pinned.
func TestATableIsItsDescriptorWords(t *testing.T) {
	nums := []float64{1.5, 2.5, 3.5}
	codes := []int8{1, -1, 0}
	tbl := &Table{Rows: 3, Columns: []TableColumn{
		NumbersColumn(nums),
		TextsColumn([]string{"red", "", "blue"}, []bool{false, true, false}),
		Categorical(codes, TextsColumn([]string{"x", "yy"}, nil)),
	}}
	if tbl.DType() != TableX || int64(TableX) != 8192 || !reflect.DeepEqual(tbl.Shape(), []int{3, 3}) {
		t.Fatalf("dtype %d shape %v; want 8192 and [3 3]", tbl.DType(), tbl.Shape())
	}
	v, err := viewOf(tbl)
	if err != nil {
		t.Fatal(err)
	}
	if v.dtype != 8192 || v.rows != 3 || v.cols != 3 || v.ptr == nil || len(v.pins) == 0 {
		t.Fatalf("view %+v; want MOJOLEARN_X_TABLE 3 x 3 with pinned buffers", v)
	}
	tw := (*tableWords)(v.ptr)
	if tw.rows != 3 || tw.cols != 3 || tw.nPieces != 3 || tw.flags != 0 || tw.reserved != 0 {
		t.Fatalf("table words %+v", *tw)
	}
	pieces := unsafe.Slice(tw.pieces, 3)

	n := pieces[0]
	if n.kind != 1 || n.feature != 0 || n.rows != 3 {
		t.Errorf("numbers piece %+v; want kind NUMBERS 1, feature 0, 3 rows", n)
	}
	d := (*stridedWords)(n.data)
	if d.data != unsafe.Pointer(&nums[0]) || d.dtype != 1 || d.rank != 1 || d.extent0 != 3 || d.stride0 != 8 {
		t.Errorf("numbers descriptor %+v; want the caller's float64 slice, rank 1, 3 rows, byte stride 8", *d)
	}

	c := pieces[1]
	if c.kind != 2 || c.feature != 1 || c.rows != 3 || c.flags != 0 {
		t.Errorf("texts piece %+v; want kind CELLS 2, feature 1, 3 rows", c)
	}
	tags := unsafe.Slice((*uint8)(c.data), 3)
	words := unsafe.Slice((*int64)(c.aux), 3)
	offsets := unsafe.Slice(c.offsets, 4)
	text := unsafe.Slice((*byte)(c.text), 7)
	if !reflect.DeepEqual(tags, []uint8{3, 0, 3}) || !reflect.DeepEqual(words, []int64{0, 0, 0}) ||
		!reflect.DeepEqual(offsets, []int64{0, 3, 3, 7}) || string(text) != "redblue" {
		t.Errorf("cells tags %v words %v offsets %v text %q; want [3 0 3] [0 0 0] [0 3 3 7] \"redblue\"", tags, words,
			offsets, text)
	}

	k := pieces[2]
	if k.kind != 5 || k.feature != 2 || k.rows != 3 || k.flags != 0 || k.count != 1 {
		t.Errorf("codes piece %+v; want kind CODES 5, feature 2, 3 rows, flags 0, one category piece", k)
	}
	kd := (*stridedWords)(k.data)
	if kd.data != unsafe.Pointer(&codes[0]) || kd.dtype != 10 || kd.rank != 1 || kd.extent0 != 3 || kd.stride0 != 1 {
		t.Errorf("codes descriptor %+v; want the caller's int8 codes (MOJOLEARN_DTYPE_I8 10) by pointer", *kd)
	}
	cat := (*columnWords)(k.aux)
	if cat.kind != 2 || cat.rows != 2 || cat.feature != 2 {
		t.Errorf("category piece %+v; want a CELLS piece of the 2 categories", *cat)
	}
	if off := unsafe.Slice(cat.offsets, 3); !reflect.DeepEqual(off, []int64{0, 1, 3}) ||
		string(unsafe.Slice((*byte)(cat.text), 3)) != "xyy" {
		t.Errorf("category offsets %v; want [0 1 3] over \"xyy\"", off)
	}
}

// Codes that count from 1 carry MOJOLEARN_COLUMN_ONE_BASED; unsigned codes keep their own dtype word; numbers as
// categories are a NUMBERS piece.
func TestOneBasedAndUnsignedCodes(t *testing.T) {
	codes := []uint16{1, 2, 0}
	tbl := &Table{Rows: 3, Columns: []TableColumn{CategoricalOneBased(codes, NumbersColumn([]int64{10, 20}))}}
	v, err := viewOf(tbl)
	if err != nil {
		t.Fatal(err)
	}
	k := unsafe.Slice((*tableWords)(v.ptr).pieces, 1)[0]
	kd := (*stridedWords)(k.data)
	if k.flags != 1 || kd.dtype != 18 || kd.stride0 != 2 || (*columnWords)(k.aux).kind != 1 {
		t.Errorf("piece %+v descriptor %+v; want flags ONE_BASED 1, MOJOLEARN_DTYPE_U16 18, a NUMBERS category piece",
			k, *kd)
	}
}

// A column whose rows differ from the table's, or a texts column whose missing marks do not match, is refused
// before the core.
func TestATableOfMismatchedColumnsIsRefused(t *testing.T) {
	for _, tbl := range []*Table{
		{Rows: 2, Columns: []TableColumn{NumbersColumn([]float32{1})}},
		{Rows: 1, Columns: []TableColumn{TextsColumn([]string{"a"}, []bool{false, true})}},
		{Rows: 1, Columns: []TableColumn{Categorical([]int32{0}, nil)}},
		{Rows: 1},
	} {
		if _, err := viewOf(tbl); err == nil {
			t.Errorf("table %+v was admitted", tbl)
		}
	}
}

// MOJOLEARN_LAYOUT_Y_MATRIX (4096) marks a fit's y exactly when it is a matrix: a Matrix of one column made as a
// matrix, never a Vector.
func TestYMatrixMarksAMatrixYOnly(t *testing.T) {
	vec, _ := viewOf(Vector([]float64{1, 2}))
	col, _ := viewOf(&Matrix[float64]{Rows: 2, Cols: 1, Data: []float64{1, 2}})
	if int64(yFitWord(vec)) != 1 || int64(yFitWord(col)) != 1|4096 {
		t.Errorf("y words %d (Vector) and %d (Matrix 2 x 1); want 1 and 4097", yFitWord(vec), yFitWord(col))
	}
	labels, _ := viewOf(Labels{"a", "b"})
	if int64(yFitWord(labels))&4096 != 0 {
		t.Errorf("Labels y carries MOJOLEARN_LAYOUT_Y_MATRIX")
	}
}

// Today's notice categories are named as Python names them.
func TestNoticeCategories(t *testing.T) {
	want := []string{"Warning", "UserWarning", "RuntimeWarning", "UndefinedMetricWarning", "DataConversionWarning",
		"DeprecationWarning", "ComplexWarning", "NumericProfileSpeedWarning", "FitFailedWarning"}
	got := []string{categoryName(0), categoryName(1), categoryName(2), categoryName(3), categoryName(4),
		categoryName(5), categoryName(6), categoryName(7), categoryName(8)}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("categories 0 .. 8 are %v; want %v", got, want)
	}
}

// A CSR's descriptor carries MOJOLEARN_SPARSE_COUNTED (8) and the three counts after its twelve words.
func TestACSRCarriesItsCounts(t *testing.T) {
	s := &CSR{Rows: 2, Cols: 3, Indptr: []int64{0, 1, 3}, Indices: []int64{2, 0, 1}, Data: []float64{1, 2, 3},
		Canonical: true}
	v, err := viewOf(s)
	if err != nil {
		t.Fatal(err)
	}
	words := unsafe.Slice((*int64)(v.ptr), 15)
	if words[10] != 8|2 || !reflect.DeepEqual(words[12:], []int64{3, 3, 3}) {
		t.Errorf("flags %d counts %v; want COUNTED | CANONICAL (10) and [3 3 3]", words[10], words[12:])
	}
}

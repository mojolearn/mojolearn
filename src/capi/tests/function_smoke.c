/* SPDX-License-Identifier: Apache-2.0
 *
 * function_smoke.c: THE CORE'S PUBLIC FUNCTIONS FROM PLAIN C (lane P3-F0, 2026-12-06; docs/plans/
 * C_LIBRARY_PASS3_SPEC.md 4.2 and 4.5). No Python, no Mojo in this program: it links build/capi/libmojolearn_core
 * (tools/ops/capi_build.sh) and calls the generic function surface of capi/mojolearn_core.h (ABI 9):
 * mojolearn_function_find once per name, then mojolearn_function_call by id; data-sized outputs read BY NAME from a
 * RESULT handle (mojolearn_result_get / _count / _free).
 *
 * THE TWO-FUNCTION FIXTURE (the lane's deciding test), every expectation from its source, never from our output.
 * (lane csmoke-c, 2026-12-09: the VALUES and REFUSALS below are shared cases now, replayed by every language's runner:
 * capi/tests/function_conformance_metrics.json and function_conformance_csmoke_c.json; r2_case / roc_case keep only
 * the C interface's part: entry-made sizes, the RESULT handle, ranks, float32 against float64 bits.)
 *   metrics.r2_score   y_true [3, -0.5, 2, 7], y_pred [2.5, 0, 2, 8]: 0.948608137044967 (scikit-learn's r2_score
 *                      docstring example, sklearn/metrics/_regression.py; here every input is dyadic, so the sums are
 *                      exact in float32: 1 - 1.5 / 29.1875), to 1e-6 (Mojolearn computes R^2 in float32:
 *                      bindings/mojolearn/_metrics_impl.py:605); y_pred = y_true gives 1.0 exactly (the definition:
 *                      a zero residual sum); the same numbers as float32 and as float64 give the same bits (float64
 *                      input is converted to float32 once, _metrics_impl.py:614-616, and these are exact in both);
 *                      the one output 'score' is minted by the entry (rank -1 before the call; a rank-0 float64
 *                      after it, or [d] with multioutput='raw_values'; audit-p3-f1b); a NaN in y_true on the default
 *                      call is refused in the 1-D loader's words (bindings/metrics_vector_input_pyapi_unpack.mojo:
 *                      69-72, the route Python takes); multioutput='raw_values' on the docstring's two-output data
 *                      answers 'score' as 2 values, by the definition.
 *   metrics.roc_curve  y_true int64 [0, 0, 1, 1] (labels are integers or strings: a float64 y_true is refused in
 *                      Python's words, bindings/metrics_exp_common_unpack.mojo:253-254),
 *                      y_score float32 [0.1, 0.4, 0.35, 0.8], drop_intermediate True: fpr
 *                      [0, 0, 0.5, 0.5, 1], tpr [0, 0.5, 0.5, 1, 1], thresholds [inf, 0.8, 0.4, 0.35, 0.1] as the
 *                      float32 scores widened (scikit-learn's roc_curve docstring example, sklearn/metrics/
 *                      _ranking.py, with the positive class 1 of {0, 1}; float64 outputs and a first threshold of
 *                      +inf: bindings/mojolearn/_metrics_curves.py:26-28), read from the RESULT handle (a data-sized
 *                      output: its length is known only after the run).
 *   both               an unknown keyword is refused in Python's own words ("<fn>() got an unexpected keyword
 *                      argument 'bogus'"); the same call twice gives the same bits; a freed result is refused and a
 *                      second free is a no-op.
 *
 * THE GENERATED CASES: the X records of capi/tests/conformance.d, written by tools/ops/gen_function_schema.py
 * from the function lanes' capi/tests/function_conformance_<lane>.json and read at startup by function_cases_load.h
 * (lane thin2-core: the generated function_conformance.h is gone), are replayed case by case by `replay_case`
 * (the struct below is its contract: the lane P3-F0 RESULT, SHARED NEEDS for R2). ABI 11 (lane W2-CAPI): every lane's
 * case file is replayed, with the case forms the function audits added (an array's rank and extents above 2, an exact
 * TEXT expectation, the field's dtype, a repeated key for an ARRAY LIST item, complex fields read as their parts, a
 * RESULT field that is no visible output); a case file that cannot be read FAILS the part.
 *
 *   cc -std=c11 -O1 -Wall -Wextra -I capi -I capi/tests -o build/capi/function_smoke capi/tests/function_smoke.c \
 *      -L build/capi -lmojolearn_core -Wl,-rpath,"$PWD/build/capi" -lm && build/capi/function_smoke
 *   (prints function_smoke: PASS; `function_smoke r2` / `roc` / `generated` run one part)
 * One small test program, serial by nature (its cases share one library load).
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "mojolearn_core.h"

static int failures = 0;
/* lane w50-core (wave50-cross.md T1): the cases this process replayed and how many of them failed a check */
static long long conformance_replayed = 0, conformance_failed = 0;

#define CHECK(cond, ...)                                                                    \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            fflush(stdout);                                                                 \
            fprintf(stderr, "function_smoke: FAIL %s:%d: ", __FILE__, __LINE__);            \
            fprintf(stderr, __VA_ARGS__);                                                   \
            fprintf(stderr, "\n");                                                          \
            failures++;                                                                     \
        }                                                                                   \
    } while (0)

static const char *last_error(void) {
    static char text[4096];
    mojolearn_core_last_error(text, (int64_t)sizeof text);
    return text;
}

#define OK(call)                                                                            \
    do {                                                                                    \
        int64_t rc_ = (call);                                                               \
        CHECK(rc_ == 0, "%s returned %lld: %s", #call, (long long)rc_, last_error());       \
    } while (0)

/* `call` is refused with exactly `text` */
#define REFUSED_WITH(call, text)                                                            \
    do {                                                                                    \
        int64_t rc_ = (call);                                                               \
        CHECK(rc_ != 0, "%s was not refused (expected: %s)", #call, (text));                \
        if (rc_ != 0) CHECK(strcmp(last_error(), (text)) == 0, "%s refused with \"%s\", expected \"%s\"", #call, \
                            last_error(), (text));                                          \
    } while (0)

/* `call` is refused with a nonempty text */
#define REFUSED(call, what)                                                                 \
    do {                                                                                    \
        int64_t rc_ = (call);                                                               \
        CHECK(rc_ != 0, "%s was not refused (%s)", #call, what);                            \
        CHECK(mojolearn_core_last_error(NULL, 0) > 0, "%s: refused with no text (%s)", #call, what); \
    } while (0)

static int same_bits(double a, double b) { return memcmp(&a, &b, sizeof a) == 0; }

/* ABI 9 RANKS (lane P3-W1; spec 9.5): every array and dst is (rank, shape). The cases below and the generated ones
   keep the rows / cols form of their fixtures (cols 0: a vector); `ranked` gives the call its ranks and shapes: a
   vector rank 1 [rows], a matrix rank 2 [rows, cols]. */
enum { FS_MAX_ARRAYS = 32 }; /* neuralops.mpnn_backward's graph, network and gradient are 27 */
typedef struct {
    int64_t ranks[FS_MAX_ARRAYS];
    int64_t extents[FS_MAX_ARRAYS][2];
    const int64_t *shapes[FS_MAX_ARRAYS];
} ranked_arrays;

static const ranked_arrays *ranked(int64_t n, const int64_t *rows, const int64_t *cols, ranked_arrays *r) {
    for (int64_t i = 0; i < n && i < FS_MAX_ARRAYS; i++) {
        r->ranks[i] = cols[i] == 0 ? 1 : 2;
        r->extents[i][0] = rows[i];
        r->extents[i][1] = cols[i];
        r->shapes[i] = r->extents[i];
    }
    return r;
}

/* mojolearn_function_outputs' answer: per visible output its rank, dtype and 8 extents */
typedef struct {
    int64_t ranks[8];
    int64_t shapes[8 * MOJOLEARN_FUNCTION_RANK_MAX];
    int64_t dtypes[8];
} output_sizes;

/* ---- one call by name: the case form the generated cases share ---------------------------------------------- */

typedef struct {
    const char *function;          /* the public path ("metrics.r2_score") */
    const char *fixture;           /* the oracle fixture the expectations come from, or the source (file:line) */
    int64_t n_values;              /* the named values, as mojolearn_function_call takes them (MOJOLEARN_VALUE_*) */
    const char *const *keys;
    const int64_t *kinds;
    const double *numbers;
    const int64_t *integers;
    const char *const *texts;
    const double *const *tuples;
    int64_t n_arrays;              /* the arrays: key, data, rows, cols (0: a vector), dtype word */
    const char *const *array_keys;
    const void *const *arrays;
    const int64_t *rows;
    const int64_t *cols;
    const int64_t *dtypes;
    int64_t n_expect;              /* the expected outputs by name: their float64 elements and a tolerance (0: bits) */
    const char *const *expect_names;
    const double *const *expect_values;
    const int64_t *expect_counts;
    const double *expect_tolerances;
    const double *expect_rtols;    /* lane w831: per expectation a relative tolerance beside it (0: none) */
    const char *refusal;           /* NULL: the call succeeds; else it is refused with exactly this text */
    /* ABI 11 (lane W2-CAPI, in W2-GEN's order: wiring-contracts.md "W2-GEN" A, Cases; a case without them leaves them
       NULL, so a header generated before them still compiles and replays): */
    const int64_t *ranks;          /* per array its rank (a case "shape" of rank 3 .. 8: audit-p3-f6b S-CASE-RANK), NULL:
                                      every array is ranked from rows / cols */
    const int64_t *const *shapes;  /* per array its extents, or NULL for an array ranked from rows / cols */
    const char *const *etexts;     /* per expectation its exact TEXT (a TEXT field compared byte for byte up to its
                                      first NUL: THE ONE LIST row 5), or NULL */
    const int64_t *edtypes;        /* per expectation the field's MOJOLEARN_DTYPE_* the RESULT must answer, or -1 */
    /* interface version 13 (lane wire-core with lane wire-gen, contract B6; lane P1a W4): 1 a GPU-only case
       (capi/tests/function_gpu_cases_<lane>.json, "column": "gpu"), skipped and counted on the CPU library; 0 (a header
       generated before it) every case runs */
    int64_t column;
    /* lane cases2: per expectation a substring its TEXT field must hold (gen_function_schema.py's `contains`), or
       NULL; NULL: no expectation has one */
    const char *const *econtains;
} mojolearn_function_case;

/* interface version 13 (contract B6, lane wire-gen's field order; lane P1a W3): a function case that MAKES its
   estimator state first (capi/tests/function_estimator_cases_<lane>.json), replayed by `replay_estimator_case` */
typedef struct {
    const char *function;
    const char *source;
    int64_t column;                 /* 1: a GPU library's case */
    const char *estimator;          /* the make */
    const char *estimator_key;      /* the function's value that takes the made state */
    int64_t compare;                /* 0: the two states' digests; 1: the listed outputs bit for bit */
    int64_t n_construct;
    const char *const *construct_keys;
    const int64_t *construct_kinds;
    const double *construct_numbers;
    const int64_t *construct_integers;
    const char *const *construct_texts;
    const double *const *construct_tuples;
    int64_t n_prefit;               /* -1: no prefit; else its keyed arrays ("X", "y") */
    const char *const *prefit_keys;
    const void *const *prefit_arrays;
    const int64_t *prefit_rows;
    const int64_t *prefit_cols;
    const int64_t *prefit_dtypes;
    int64_t n_values;               /* the function's values (the made state is added by the runner) */
    const char *const *keys;
    const int64_t *kinds;
    const double *numbers;
    const int64_t *integers;
    const char *const *texts;
    const double *const *tuples;
    int64_t n_arrays;
    const char *const *array_keys;
    const void *const *arrays;
    const int64_t *rows;
    const int64_t *cols;
    const int64_t *dtypes;
    const char *same_method;        /* the twin's plain method */
    int64_t n_same_arrays;
    const char *const *same_array_keys;
    const void *const *same_arrays;
    const int64_t *same_rows;
    const int64_t *same_cols;
    const int64_t *same_dtypes;
    int64_t n_same_keywords;
    const char *const *same_keyword_keys;
    const int64_t *same_keyword_kinds;
    const double *same_keyword_numbers;
    const int64_t *same_keyword_integers;
    const char *const *same_keyword_texts;
    const double *const *same_keyword_tuples;
    int64_t n_outputs;
    const char *const *outputs;
    const char *const *output_methods;
    /* genfix (round 4): the twin is this FUNCTION given B as its estimator value, the same_* arrays and keywords as
       its arrays and values; output_methods then name the twin function's outputs. NULL: the twin is same_method */
    const char *same_function;
} mojolearn_function_estimator_case;

/* lane thin2-core: the cases READ from capi/tests/conformance.d (the X records), into these two structs:
   MOJOLEARN_FUNCTION_CASES / _CASE_COUNT, MOJOLEARN_FUNCTION_ESTIMATOR_CASES / _ESTIMATOR_CASE_COUNT */
#include "function_cases_load.h"

/* An output of `function` by name: its index among the visible outputs, its kind, and (for a scalar) its place in
   `values`; -1 when the function has no such output. */
static int64_t output_index(int64_t function, const char *name, int64_t *kind, int64_t *scalar_at) {
    int64_t n_params = 0, n_arrays = 0, n_outputs = 0, devices = 0, modes = 0, flags = -1;
    if (mojolearn_function_describe(function, &n_params, &n_arrays, &n_outputs, &devices, &modes, &flags) != 0)
        return -1;
    int64_t scalars = 0;
    for (int64_t i = 0; i < n_outputs; i++) {
        char buf[256];
        int64_t k = -1, dtype = -1, rank = -1, length = -1;
        if (mojolearn_function_output(function, i, buf, (int64_t)sizeof buf, &length, &k, &dtype, &rank) != 0)
            return -1;
        if (length != (int64_t)strlen(buf)) return -1; /* the length protocol: the name's bytes without the NUL */
        if (!strcmp(buf, name)) {
            *kind = k;
            *scalar_at = k == MOJOLEARN_OUTPUT_KIND_SCALAR ? scalars : -1;
            return i;
        }
        if (k == MOJOLEARN_OUTPUT_KIND_SCALAR) scalars++;
    }
    return -1;
}

/* One call of `c` with every array output kept in the RESULT (no dst); its scalars in `values` (at most 64). The
   RESULT handle in *result (0: none). Returns the call's return word. */
static int64_t call_case(int64_t function, const mojolearn_function_case *c, double *values, int64_t *result) {
    *result = 0;
    ranked_arrays r;
    CHECK(c->n_arrays <= FS_MAX_ARRAYS, "%s: %lld arrays, the runner holds %d", c->function, (long long)c->n_arrays,
          FS_MAX_ARRAYS);
    /* lane AUDIT-W2-CAPI: never call with more arrays than the ranks / shapes it holds (the library read past them) */
    if (c->n_arrays > FS_MAX_ARRAYS) return -1;
    ranked(c->n_arrays, c->rows, c->cols, &r);
    /* ABI 11: an array whose case gives its rank and extents (rank above 2, audit-p3-f6b S-CASE-RANK) is passed so; a
       repeated key is an ARRAY LIST item (the core takes it in order), a TEXT array is [values, bytes] (rows / cols) */
    for (int64_t i = 0; c->ranks != NULL && i < c->n_arrays && i < FS_MAX_ARRAYS; i++) {
        if (c->shapes != NULL && c->shapes[i] != NULL) {
            r.ranks[i] = c->ranks[i];
            r.shapes[i] = c->shapes[i];
        }
    }
    return mojolearn_function_call(function, c->n_values, c->keys, c->kinds, c->numbers, c->integers, c->texts,
                                   c->tuples, NULL, c->n_arrays, c->array_keys, c->arrays, r.ranks, r.shapes,
                                   c->dtypes, 0, NULL, NULL, NULL, NULL, values, 64, result);
}

/* The float64 elements of output `name` after a call: from `values` (a scalar) or the RESULT. *count its element
   count; returns a malloc'd buffer (NULL when absent). */
static double *read_output(int64_t function, const char *name, const double *values, int64_t result,
                           int64_t *count) {
    int64_t kind = -1, scalar_at = -1;
    *count = 0;
    /* a visible scalar comes from `values`; everything else is a RESULT field read by name (ABI 11: also a field that
       is no visible output: an ARRAY LIST's per-item "<list>_<output>_<i>", an entry-minted "lin0.weight") */
    if (output_index(function, name, &kind, &scalar_at) >= 0 && kind == MOJOLEARN_OUTPUT_KIND_SCALAR
        && scalar_at >= 0) {
        double *one = malloc(sizeof(double));
        one[0] = values[scalar_at];
        *count = 1;
        return one;
    }
    int64_t rows = 0, cols = 0, dtype = -1;
    if (mojolearn_result_get(result, name, NULL, 0, -1, &rows, &cols, &dtype) != 0) return NULL;
    int64_t n = rows * (cols > 0 ? cols : 1);
    /* ABI 11: a complex field is read into float64 as its (re, im) parts (the header's DTYPES: 2 x count) */
    if (dtype == MOJOLEARN_DTYPE_C64 || dtype == MOJOLEARN_DTYPE_C128) n *= 2;
    double *buf = malloc(sizeof(double) * (size_t)(n > 0 ? n : 1));
    if (dtype == MOJOLEARN_DTYPE_DATETIME_NS) {
        /* lane fix-hand: a DATETIME_NS field (int64 nanoseconds; lane caps2-core's resample of a datetime column) is
           read as stored (dst_dtype -1: the core converts no time words to float64) and each word widened here, as a
           case's expected values are numbers */
        int64_t *words = malloc(sizeof(int64_t) * (size_t)(n > 0 ? n : 1));
        int64_t rc = mojolearn_result_get(result, name, words, (int64_t)sizeof(int64_t) * n, -1, &rows, &cols, &dtype);
        for (int64_t i = 0; rc == 0 && i < n; i++) buf[i] = (double)words[i];
        free(words);
        if (rc != 0) {
            free(buf);
            return NULL;
        }
        *count = n;
        return buf;
    }
    if (mojolearn_result_get(result, name, buf, (int64_t)sizeof(double) * n, MOJOLEARN_DTYPE_F64, &rows, &cols,
                             &dtype) != 0) {
        free(buf);
        return NULL;
    }
    *count = n;
    return buf;
}

/* Replay one case: the call (refused with its text, or succeeding), each expected output by name within its
   tolerance (0: the same bits), and the same call twice giving the same bits. */
static void replay_case(const mojolearn_function_case *c) {
    int64_t function = -1;
    if (mojolearn_function_find(c->function, &function) != 0) {
        CHECK(0, "%s: mojolearn_function_find refused: %s", c->function, last_error());
        return;
    }
    double values[64], again[64];
    int64_t result = 0, result2 = 0;
    int64_t rc = call_case(function, c, values, &result);
    if (c->refusal) {
        CHECK(rc != 0, "%s (%s) was not refused (expected: %s)", c->function, c->fixture, c->refusal);
        if (rc != 0)
            CHECK(strcmp(last_error(), c->refusal) == 0, "%s (%s) refused with \"%s\", expected \"%s\"", c->function,
                  c->fixture, last_error(), c->refusal);
        if (rc == 0) mojolearn_result_free(result);
        return;
    }
    CHECK(rc == 0, "%s (%s): refused: %s", c->function, c->fixture, last_error());
    if (rc != 0) return;
    /* lane fnfix: a function that reads or writes process state (the schema's "process_state", answered in
       mojolearn_function_describe's *flags) may answer two equal calls differently by design: set_numeric_profile
       returns the default it replaces, so its second call answers the first call's own value. Such a function is
       called once (its answer checked against the case); a second call would also change the state the next cases
       start from. Every other function is called twice and must give the same bits. */
    int64_t describe_flags = 0;
    OK(mojolearn_function_describe(function, NULL, NULL, NULL, NULL, NULL, &describe_flags));
    int process_state = (describe_flags & MOJOLEARN_FUNCTION_PROCESS_STATE) != 0;
    int64_t rc2 = -1;
    if (!process_state) {
        rc2 = call_case(function, c, again, &result2);
        CHECK(rc2 == 0, "%s (%s): the second call refused: %s", c->function, c->fixture, last_error());
    }
    for (int64_t e = 0; e < c->n_expect; e++) {
        if (c->edtypes != NULL && c->edtypes[e] >= 0) {
            /* ABI 11: the field's dtype as the function's Python return has it (U8 / U32 / I8 / C64 / TEXT ...) */
            int64_t r0 = 0, c0 = 0, t0 = -1;
            int64_t got_kind = -1, at = -1;
            if (!(output_index(function, c->expect_names[e], &got_kind, &at) >= 0
                  && got_kind == MOJOLEARN_OUTPUT_KIND_SCALAR)) {
                OK(mojolearn_result_get(result, c->expect_names[e], NULL, 0, -1, &r0, &c0, &t0));
                CHECK(t0 == c->edtypes[e], "%s %s: dtype %lld, expected %lld (%s)", c->function, c->expect_names[e],
                      (long long)t0, (long long)c->edtypes[e], c->fixture);
            }
        }
        if (c->etexts != NULL && c->etexts[e] != NULL) {
            /* ABI 11 (THE ONE LIST row 5): a TEXT field compared byte for byte up to its first NUL */
            int64_t rows = 0, bytes = 0, dtype = -1;
            OK(mojolearn_result_get(result, c->expect_names[e], NULL, 0, -1, &rows, &bytes, &dtype));
            CHECK(dtype == MOJOLEARN_DTYPE_TEXT, "%s %s: dtype %lld, expected TEXT (%s)", c->function,
                  c->expect_names[e], (long long)dtype, c->fixture);
            char *text = calloc((size_t)(bytes > 0 ? bytes + 1 : 1), 1);
            if (dtype == MOJOLEARN_DTYPE_TEXT && bytes > 0)
                OK(mojolearn_result_get(result, c->expect_names[e], text, bytes, -1, &rows, &bytes, &dtype));
            CHECK(strcmp(text, c->etexts[e]) == 0, "%s %s: text\n  got:  %s\n  want: %s\n  (%s)", c->function,
                  c->expect_names[e], text, c->etexts[e], c->fixture);
            free(text);
            continue;
        }
        if (c->econtains != NULL && c->econtains[e] != NULL) {
            /* lane cases2: a TEXT field holding this substring (its values' NULs read as newlines) */
            int64_t rows = 0, bytes = 0, dtype = -1;
            OK(mojolearn_result_get(result, c->expect_names[e], NULL, 0, -1, &rows, &bytes, &dtype));
            CHECK(dtype == MOJOLEARN_DTYPE_TEXT, "%s %s: dtype %lld, expected TEXT (%s)", c->function,
                  c->expect_names[e], (long long)dtype, c->fixture);
            char *text = calloc((size_t)(bytes > 0 ? bytes + 1 : 1), 1);
            if (dtype == MOJOLEARN_DTYPE_TEXT && bytes > 0)
                OK(mojolearn_result_get(result, c->expect_names[e], text, bytes, -1, &rows, &bytes, &dtype));
            for (int64_t i = 0; i < bytes; i++)
                if (text[i] == 0) text[i] = '\n';
            CHECK(strstr(text, c->econtains[e]) != NULL, "%s %s: the text lacks \"%s\": %.600s (%s)", c->function,
                  c->expect_names[e], c->econtains[e], text, c->fixture);
            free(text);
            continue;
        }
        int64_t count = 0, count2 = 0;
        double *got = read_output(function, c->expect_names[e], values, result, &count);
        double *got2 = rc2 == 0 ? read_output(function, c->expect_names[e], again, result2, &count2) : NULL;
        CHECK(got != NULL, "%s: no output named %s: %s", c->function, c->expect_names[e], last_error());
        if (!got) { free(got2); continue; }
        CHECK(count == c->expect_counts[e], "%s %s: %lld elements, expected %lld (%s)", c->function,
              c->expect_names[e], (long long)count, (long long)c->expect_counts[e], c->fixture);
        for (int64_t i = 0; i < count && i < c->expect_counts[e]; i++) {
            double want = c->expect_values[e][i];
            double tol = c->expect_tolerances[e];
            double rtol = c->expect_rtols != NULL ? c->expect_rtols[e] : 0.0;
            /* (lane cases2: a "nan" expectation matches any NaN: its sign and payload are not the case's) */
            int good = isnan(want) ? isnan(got[i])
                     : tol == 0.0 && rtol == 0.0 ? same_bits(got[i], want)
                     : isinf(want) ? got[i] == want
                                   : fabs(got[i] - want) <= tol + rtol * fabs(want);
            CHECK(good, "%s %s[%lld] = %.17g, expected %.17g (tolerance %g, relative %g; %s)", c->function,
                  c->expect_names[e], (long long)i, got[i], want, tol, rtol, c->fixture);
        }
        if (got2) {
            CHECK(count2 == count, "%s %s: the second call gave %lld elements, the first %lld", c->function,
                  c->expect_names[e], (long long)count2, (long long)count);
            for (int64_t i = 0; i < count && i < count2; i++)
                CHECK(same_bits(got[i], got2[i]), "%s %s[%lld]: two calls differ (%.17g, %.17g)", c->function,
                      c->expect_names[e], (long long)i, got[i], got2[i]);
        }
        free(got);
        free(got2);
    }
    OK(mojolearn_result_free(result));
    OK(mojolearn_result_free(result2));
}

/* ---- metrics.r2_score -------------------------------------------------------------------------------------- */

static const char *const R2_KEYS[] = {"y_true", "y_pred"};
static const int64_t R2_ROWS[] = {4, 4};
static const int64_t R2_COLS[] = {0, 0};
static const int64_t R2_F64[] = {MOJOLEARN_DTYPE_F64, MOJOLEARN_DTYPE_F64};
static const int64_t R2_F32[] = {MOJOLEARN_DTYPE_F32, MOJOLEARN_DTYPE_F32};
static const double R2_TRUE[] = {3.0, -0.5, 2.0, 7.0};
static const double R2_PRED[] = {2.5, 0.0, 2.0, 8.0};
static const float R2_TRUE32[] = {3.0f, -0.5f, 2.0f, 7.0f};
static const float R2_PRED32[] = {2.5f, 0.0f, 2.0f, 8.0f};

/* lane csmoke-c (2026-12-09): the construct-call-compare checks of this part are shared cases now, made by every
   language's runner. The docstring value (to 1e-6) and the default route's NaN refusal were twins of
   capi/tests/function_conformance_metrics.json cases 0 and 2 (deleted here); y_pred = y_true giving 1.0, the
   two-output raw_values scores, the unknown keyword and the missing y_pred moved to
   capi/tests/function_conformance_csmoke_c.json cases 0-3. What stays is the C interface: the sizing protocol, the
   RESULT's rank and shape, the float32 / float64 bits, the rank refusals. (The C copies: bdcbf79818.) */
static void r2_case(void) {
    const void *docs[] = {R2_TRUE, R2_PRED};
    int64_t function = -1;
    OK(mojolearn_function_find("metrics.r2_score", &function));
    if (function < 0) return;
    /* lane fnfix (the schema since audit-p3-f1b: core/schema/functions/metrics.json r2_score "entry_result", ONE output
       'score' minted by the entry, core/metrics_fn_regression.mojo: a rank-0 float64, or with 'raw_values' [d]
       float64): before the call its rank is unknown, -1, and its dtype float64 (capi/mojolearn_core.h ENTRY-MADE
       RESULTS); after it the RESULT holds 'score' */
    int64_t n_outputs = -1;
    OK(mojolearn_function_describe(function, NULL, NULL, &n_outputs, NULL, NULL, NULL));
    CHECK(n_outputs == 1, "r2_score has %lld visible outputs, expected 1 ('score')", (long long)n_outputs);
    ranked_arrays r2;
    ranked(2, R2_ROWS, R2_COLS, &r2);
    output_sizes s;
    memset(&s, 0, sizeof s);
    OK(mojolearn_function_outputs(function, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 2, R2_KEYS, r2.ranks,
                                  r2.shapes, s.ranks, s.shapes, s.dtypes));
    CHECK(s.ranks[0] == -1 && s.dtypes[0] == MOJOLEARN_DTYPE_F64, "r2_score's score is rank %lld dtype %lld before "
          "the call, expected an entry-made float64 (rank -1)", (long long)s.ranks[0], (long long)s.dtypes[0]);
    /* float32 and float64 inputs of the same (exact) numbers: the same bits, each a rank-0 'score' in its RESULT */
    double v64[64], v32[64];
    int64_t result = 0, result32 = 0;
    const void *as32[] = {R2_TRUE32, R2_PRED32};
    OK(mojolearn_function_call(function, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 2, R2_KEYS, docs, r2.ranks,
                               r2.shapes, R2_F64, 0, NULL, NULL, NULL, NULL, v64, 64, &result));
    CHECK(result != 0, "r2_score kept no result: its 'score' is a field of the RESULT its entry mints");
    OK(mojolearn_function_call(function, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 2, R2_KEYS, as32, r2.ranks,
                               r2.shapes, R2_F32, 0, NULL, NULL, NULL, NULL, v32, 64, &result32));
    int64_t score_rank = -1, score_shape[MOJOLEARN_FUNCTION_RANK_MAX] = {0};
    OK(mojolearn_result_shape(result, "score", &score_rank, score_shape));
    CHECK(score_rank == 0, "r2_score's score has rank %lld, expected 0 (a Python float)", (long long)score_rank);
    double s64 = 0.0, s32 = 1.0;
    int64_t score_rows = -1, score_cols = -1, score_dtype = -1;
    OK(mojolearn_result_get(result, "score", &s64, (int64_t)sizeof s64, MOJOLEARN_DTYPE_F64, &score_rows, &score_cols,
                            &score_dtype));
    CHECK(score_rows == 1 && score_dtype == MOJOLEARN_DTYPE_F64, "r2_score's score is %lld x %lld of dtype %lld, "
          "expected one float64", (long long)score_rows, (long long)score_cols, (long long)score_dtype);
    OK(mojolearn_result_get(result32, "score", &s32, (int64_t)sizeof s32, MOJOLEARN_DTYPE_F64, &score_rows,
                            &score_cols, &score_dtype));
    CHECK(same_bits(s64, s32), "r2_score of float64 %.17g and of float32 %.17g differ", s64, s32);
    OK(mojolearn_result_free(result));
    OK(mojolearn_result_free(result32));
    /* ABI 9 ranks: a rank outside 0 .. 8 is refused in the library's words (core/function_call.mojo
       `FunctionView.ranked`); a rank-3 y_true, which r2_score's "[n] or [n,k]" does not take, is refused */
    int64_t bad_ranks[2] = {9, 1};
    REFUSED_WITH(mojolearn_function_call(function, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 2, R2_KEYS, docs,
                                         bad_ranks, r2.shapes, R2_F64, 0, NULL, NULL, NULL, NULL, v64, 64, &result),
                 "ValueError: mojolearn core C API: an array's rank is 0 .. 8, got 9");
    int64_t cube[3] = {2, 1, 2};
    int64_t rank3[2] = {3, 1};
    const int64_t *shapes3[2] = {cube, r2.extents[1]};
    REFUSED(mojolearn_function_call(function, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 2, R2_KEYS, docs, rank3,
                                    shapes3, R2_F64, 0, NULL, NULL, NULL, NULL, v64, 64, &result),
            "a rank-3 y_true for r2_score");

    /* multioutput='raw_values' (audit P3-F0-AUDIT: an output that exists only for a param value) on scikit-learn's
       two-output docstring data: its values are function_conformance_csmoke_c.json case 1; here the entry-made sizes
       before the call and the 'score' RESULT field's rank and shape after it (Python's raw_values answer, [2]). */
    static const double MO_TRUE[] = {0.5, 1.0, -1.0, 1.0, 7.0, -6.0};
    static const double MO_PRED[] = {0.0, 2.0, -1.0, 2.0, 8.0, -5.0};
    static const int64_t MO_ROWS[] = {3, 3};
    static const int64_t MO_COLS[] = {2, 2};
    static const char *const MO_KEY[] = {"multioutput"};
    static const int64_t MO_KIND[] = {MOJOLEARN_VALUE_TEXT};
    static const double MO_NUMBER[] = {0.0};
    static const int64_t MO_INTEGER[] = {0};
    static const char *const MO_TEXT[] = {"raw_values"};
    const void *mo_arrays[] = {MO_TRUE, MO_PRED};
    ranked_arrays mo;
    ranked(2, MO_ROWS, MO_COLS, &mo);
    memset(&s, 0, sizeof s);
    OK(mojolearn_function_outputs(function, 1, MO_KEY, MO_KIND, MO_NUMBER, MO_INTEGER, MO_TEXT, NULL, NULL, 2, R2_KEYS,
                                  mo.ranks, mo.shapes, s.ranks, s.shapes, s.dtypes));
    CHECK(s.ranks[0] == -1 && s.dtypes[0] == MOJOLEARN_DTYPE_F64,
          "r2_score raw_values sizes: score rank %lld dtype %lld, expected an entry-made float64 (rank -1)",
          (long long)s.ranks[0], (long long)s.dtypes[0]);
    double raw_values[64];
    result = 0;
    OK(mojolearn_function_call(function, 1, MO_KEY, MO_KIND, MO_NUMBER, MO_INTEGER, MO_TEXT, NULL, NULL, 2, R2_KEYS,
                               mo_arrays, mo.ranks, mo.shapes, R2_F64, 0, NULL, NULL, NULL, NULL, raw_values, 64,
                               &result));
    /* after the call: 'score' is rank 1 [2] (one float64 per output) */
    score_rank = -1;
    OK(mojolearn_result_shape(result, "score", &score_rank, score_shape));
    CHECK(score_rank == 1 && score_shape[0] == 2, "r2_score raw_values: score is rank %lld [%lld], expected rank 1 [2]",
          (long long)score_rank, (long long)score_shape[0]);
    OK(mojolearn_result_free(result));
}

/* ---- metrics.roc_curve ------------------------------------------------------------------------------------- */

static const char *const ROC_KEYS[] = {"y_true", "y_score"};
static const int64_t ROC_ROWS[] = {4, 4};
static const int64_t ROC_COLS[] = {0, 0};
/* lane fnfix: y_true is LABELS, integers or strings (Python refuses float labels: "y_true must contain only strings
   or only integers ...", bindings/metrics_exp_common_unpack.mojo:253-254); the docstring's [0, 0, 1, 1] as int64 */
static const int64_t ROC_DTYPES[] = {MOJOLEARN_DTYPE_I64, MOJOLEARN_DTYPE_F32};
static const int64_t ROC_TRUE[] = {0, 0, 1, 1};
static const float ROC_SCORE[] = {0.1f, 0.4f, 0.35f, 0.8f};

/* lane csmoke-c (2026-12-09): the docstring curves at the default drop_intermediate and the float-label refusal were
   twins of capi/tests/function_conformance_metrics.json's roc_curve cases (deleted here); the curves with
   drop_intermediate=True given and the unknown keyword moved to capi/tests/function_conformance_csmoke_c.json cases
   4-5. What stays is the C interface: the entry-made sizes, the RESULT handle (fields by name, rank and shape, a
   short buffer, a missing field, a freed handle, a second free), a float32 read of a float64 field. (The C copies:
   bdcbf79818.) */
static void roc_case(void) {
    const void *arrays[] = {ROC_TRUE, ROC_SCORE};
    int64_t function = -1;
    OK(mojolearn_function_find("metrics.roc_curve", &function));
    if (function < 0) return;
    /* the sizes before the call (lane fnfix: the schema's "entry_result", the three curves minted by the entry,
       core/metrics_fn_entry.mojo): each rank -1 (known after the call, from the RESULT) and float64
       (capi/mojolearn_core.h ENTRY-MADE RESULTS) */
    ranked_arrays rr;
    ranked(2, ROC_ROWS, ROC_COLS, &rr);
    output_sizes s;
    memset(&s, 0, sizeof s);
    OK(mojolearn_function_outputs(function, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 2, ROC_KEYS, rr.ranks,
                                  rr.shapes, s.ranks, s.shapes, s.dtypes));
    for (int i = 0; i < 3; i++)
        CHECK(s.ranks[i] == -1 && s.dtypes[i] == MOJOLEARN_DTYPE_F64,
              "roc_curve output %d: rank %lld dtype %lld, expected an entry-made float64 (rank -1)", i,
              (long long)s.ranks[i], (long long)s.dtypes[i]);
    /* the RESULT handle: three fields, read by name, freed once; a stale handle refused; a second free a no-op */
    double values[64];
    int64_t result = 0;
    OK(mojolearn_function_call(function, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 2, ROC_KEYS, arrays, rr.ranks,
                               rr.shapes, ROC_DTYPES, 0, NULL, NULL, NULL, NULL, values, 64, &result));
    CHECK(result != 0, "roc_curve kept no result");
    int64_t count = -1;
    OK(mojolearn_result_count(result, &count));
    CHECK(count == 3, "roc_curve's result has %lld fields, expected 3", (long long)count);
    int64_t rows = -1, cols = -1, dtype = -1;
    OK(mojolearn_result_get(result, "fpr", NULL, 0, -1, &rows, &cols, &dtype));
    CHECK(rows == 5 && cols == 0 && dtype == MOJOLEARN_DTYPE_F64, "fpr is %lld x %lld of dtype %lld",
          (long long)rows, (long long)cols, (long long)dtype);
    /* ABI 9: the field's rank and shape (a vector: rank 1, [5]) */
    int64_t field_rank = -1, field_shape[MOJOLEARN_FUNCTION_RANK_MAX];
    OK(mojolearn_result_shape(result, "fpr", &field_rank, field_shape));
    CHECK(field_rank == 1 && field_shape[0] == 5 && field_shape[1] == 0, "fpr's shape: rank %lld, [%lld, %lld]",
          (long long)field_rank, (long long)field_shape[0], (long long)field_shape[1]);
    int64_t name_length = -1;
    char field_name[16];
    OK(mojolearn_result_name(result, 0, field_name, (int64_t)sizeof field_name, &name_length));
    CHECK(name_length > 0, "the result's field 0 has no name");
    float narrow[5];
    REFUSED(mojolearn_result_get(result, "fpr", narrow, 4, MOJOLEARN_DTYPE_F32, &rows, &cols, &dtype),
            "a result buffer too short");
    OK(mojolearn_result_get(result, "fpr", narrow, (int64_t)sizeof narrow, MOJOLEARN_DTYPE_F32, &rows, &cols, &dtype));
    CHECK(narrow[2] == 0.5f && narrow[4] == 1.0f, "fpr read as float32: %g %g", narrow[2], narrow[4]);
    REFUSED(mojolearn_result_get(result, "auc", NULL, 0, -1, &rows, &cols, &dtype), "a field the result lacks");
    OK(mojolearn_result_free(result));
    REFUSED(mojolearn_result_get(result, "fpr", NULL, 0, -1, &rows, &cols, &dtype), "a freed result");
    OK(mojolearn_result_free(result)); /* a second free: a no-op */
}

/* ---- ENTRY-OMITTED OUTPUTS and the singular matrix's warning (audit owed-py) ---------------------------------- */

/* the presence byte of visible output `name` in the RESULT's "@present" (1 when the RESULT has no such field: every
   output exists); -1 when the function has no output of that name */
static int64_t present_byte(int64_t function, int64_t result, const char *name) {
    int64_t kind = -1, at = -1;
    int64_t k = output_index(function, name, &kind, &at);
    if (k < 0) return -1;
    int64_t rank = -1, shape[MOJOLEARN_FUNCTION_RANK_MAX] = {0};
    if (mojolearn_result_shape(result, "@present", &rank, shape) != 0) return 1;
    unsigned char bytes[64];
    int64_t rows = 0, cols = 0, dtype = -1;
    if (rank != 1 || shape[0] <= k || shape[0] > 64
        || mojolearn_result_get(result, "@present", bytes, shape[0], MOJOLEARN_DTYPE_U8, &rows, &cols, &dtype) != 0)
        return -1;
    return bytes[k];
}

/* The schema's "entry_omits" (src/core/schema/functions/decomposition.json lu_factor's a, signal.json lfilter's zf):
   an output the entry writes for some calls only is absent in "@present" when the entry's RESULT holds no such field
   (core/function_call.mojo FunctionOutputSpec.entry_may_omit), never a missing field read as absent by an adapter's
   catch-all. And the singular factor's LinAlgWarning, a RESULT notice every adapter raises (x_decomp/fn_entry.mojo
   `_singular_notice`; the old package's words, bindings/linalg_decomp_native_unpack.mojo `_singular_warning` at
   e8b04101e1^, scipy.linalg.lu_factor's). Expectations from scipy's definition, never from our output. */
static void omits_case(void) {
    /* lu_factor([[1, 2], [2, 4]]): partial pivoting takes row 2 (2, 4); L21 = 0.5, U22 = 2 - 0.5 * 4 = 0 exactly: the
       second diagonal is zero, "Diagonal number 2 is exactly zero. Singular matrix.", LinAlgWarning (category 21); a
       singular factor is a plain pair (pair 0), so the float32 A is not kept: 'a' absent */
    static const char *const LU_KEYS[] = {"a"};
    static const int64_t LU_ROWS[] = {2};
    static const int64_t LU_COLS[] = {2};
    static const int64_t LU_F64[] = {MOJOLEARN_DTYPE_F64};
    static const double LU_A[] = {1.0, 2.0, 2.0, 4.0};
    const void *lu_arrays[] = {LU_A};
    int64_t function = -1;
    OK(mojolearn_function_find("linalg.lu_factor", &function));  /* lane w530-t6: moved into linalg */
    if (function >= 0) {
        ranked_arrays r;
        ranked(1, LU_ROWS, LU_COLS, &r);
        double values[64];
        int64_t result = 0;
        OK(mojolearn_function_call(function, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 1, LU_KEYS, lu_arrays,
                                   r.ranks, r.shapes, LU_F64, 0, NULL, NULL, NULL, NULL, values, 64, &result));
        CHECK(result != 0, "lu_factor kept no RESULT");
        if (result != 0) {
            double singular = -1.0;
            int64_t rows = 0, cols = 0, dtype = -1;
            OK(mojolearn_result_get(result, "singular", &singular, (int64_t)sizeof singular, MOJOLEARN_DTYPE_F64, &rows,
                                    &cols, &dtype));
            CHECK(singular == 2.0, "lu_factor([[1, 2], [2, 4]]): singular %g, expected 2", singular);
            CHECK(present_byte(function, result, "a") == 0, "lu_factor of a singular matrix: 'a' is not absent in "
                  "\"@present\" (byte %lld; the schema's entry_omits)", (long long)present_byte(function, result, "a"));
            CHECK(present_byte(function, result, "lu") == 1, "lu_factor: 'lu' is not present (byte %lld)",
                  (long long)present_byte(function, result, "lu"));
            REFUSED(mojolearn_result_get(result, "a", NULL, 0, -1, &rows, &cols, &dtype), "lu_factor's absent 'a'");
            char text[256] = "";
            int64_t category = -9, length = -9;
            OK(mojolearn_result_notice(result, 0, &category, text, (int64_t)sizeof text, &length));
            CHECK(category == 21 && strcmp(text, "Diagonal number 2 is exactly zero. Singular matrix.") == 0,
                  "lu_factor's singular warning: category %lld \"%s\", expected 21 (LinAlgWarning) \"Diagonal number 2 "
                  "is exactly zero. Singular matrix.\"", (long long)category, text);
            OK(mojolearn_result_free(result));
        }
    }
    /* lfilter([1], [1], [1, 2, 3]) without zi: y = x, and no final states (scipy returns y alone): 'zf' absent */
    static const char *const LF_KEYS[] = {"b", "a", "x"};
    static const int64_t LF_ROWS[] = {1, 1, 3};
    static const int64_t LF_COLS[] = {0, 0, 0};
    static const int64_t LF_DTYPES[] = {MOJOLEARN_DTYPE_F64, MOJOLEARN_DTYPE_F64, MOJOLEARN_DTYPE_F32};
    static const double LF_ONE[] = {1.0};
    static const float LF_X[] = {1.0f, 2.0f, 3.0f};
    const void *lf_arrays[] = {LF_ONE, LF_ONE, LF_X};
    function = -1;
    OK(mojolearn_function_find("signal.lfilter", &function));
    if (function >= 0) {
        ranked_arrays r;
        ranked(3, LF_ROWS, LF_COLS, &r);
        double values[64];
        int64_t result = 0;
        OK(mojolearn_function_call(function, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 3, LF_KEYS, lf_arrays,
                                   r.ranks, r.shapes, LF_DTYPES, 0, NULL, NULL, NULL, NULL, values, 64, &result));
        CHECK(result != 0, "lfilter kept no RESULT");
        if (result != 0) {
            CHECK(present_byte(function, result, "zf") == 0, "lfilter without zi: 'zf' is not absent in \"@present\" "
                  "(byte %lld; the schema's entry_omits)", (long long)present_byte(function, result, "zf"));
            CHECK(present_byte(function, result, "y") == 1, "lfilter: 'y' is not present (byte %lld)",
                  (long long)present_byte(function, result, "y"));
            float y[3] = {0.0f, 0.0f, 0.0f};
            int64_t rows = 0, cols = 0, dtype = -1;
            OK(mojolearn_result_get(result, "y", y, (int64_t)sizeof y, MOJOLEARN_DTYPE_F32, &rows, &cols, &dtype));
            CHECK(y[0] == 1.0f && y[1] == 2.0f && y[2] == 3.0f, "lfilter([1], [1], x): y %g %g %g, expected x", y[0],
                  y[1], y[2]);
            OK(mojolearn_result_free(result));
        }
    }
}

/* lu_solve given lu_factor's RESULT as `lu_and_piv` (lane w1440): the verify holds no result's handle, so its tests give the
   pair as arrays and the handle is judged here (tools/ops/parameter_coverage.py NATIVE_GIVES). By hand, [[2, 1], [4, 3]]
   x = [1, 1]: 2 - 1 = 1 and 4 - 3 = 1, x = [1, -1]; transposed (trans 1), 2 x0 + 4 x1 = 1 and x0 + 3 x1 = 1: x = [-1/2, 1/2].
   A result that is not lu_factor's is refused. */
static void lu_handle_case(void) {
    static const char *const A_KEY[] = {"a"};
    static const char *const B_KEY[] = {"b"};
    static const int64_t TWO[] = {2};
    static const int64_t NONE[] = {0};
    static const int64_t F32S[] = {MOJOLEARN_DTYPE_F32};
    static const float A[] = {2.0f, 1.0f, 4.0f, 3.0f};
    static const float B[] = {1.0f, 1.0f};
    static const float WANTED[2][2] = {{1.0f, -1.0f}, {-0.5f, 0.5f}};
    static const char *const KEYS[] = {"lu_and_piv", "trans"};
    static const int64_t KINDS[] = {MOJOLEARN_VALUE_INT, MOJOLEARN_VALUE_INT};
    static const double NUMBERS[] = {0.0, 0.0};
    const void *a_arrays[] = {A};
    const void *b_arrays[] = {B};
    int64_t factor = -1, solve = -1;
    OK(mojolearn_function_find("linalg.lu_factor", &factor));
    OK(mojolearn_function_find("linalg.lu_solve", &solve));
    if (factor < 0 || solve < 0) return;
    ranked_arrays ra, rb;
    ranked(1, TWO, TWO, &ra);
    ranked(1, TWO, NONE, &rb);
    double values[64];
    int64_t pair = 0;
    OK(mojolearn_function_call(factor, 0, NULL, NULL, NULL, NULL, NULL, NULL, NULL, 1, A_KEY, a_arrays, ra.ranks, ra.shapes,
                               F32S, 0, NULL, NULL, NULL, NULL, values, 64, &pair));
    CHECK(pair != 0, "lu_factor kept no RESULT");
    if (pair == 0) return;
    int64_t solved = 0;
    for (int64_t trans = 0; trans < 2; trans++) {
        int64_t integers[2] = {pair, trans};
        int64_t result = 0;
        OK(mojolearn_function_call(solve, 2, KEYS, KINDS, NUMBERS, integers, NULL, NULL, NULL, 1, B_KEY, b_arrays, rb.ranks,
                                   rb.shapes, F32S, 0, NULL, NULL, NULL, NULL, values, 64, &result));
        CHECK(result != 0, "lu_solve kept no RESULT");
        if (result == 0) continue;
        float x[2] = {0.0f, 0.0f};
        int64_t rows = 0, cols = 0, dtype = -1;
        OK(mojolearn_result_get(result, "x", x, (int64_t)sizeof x, MOJOLEARN_DTYPE_F32, &rows, &cols, &dtype));
        for (int i = 0; i < 2; i++)
            CHECK(x[i] - WANTED[trans][i] < 1e-5f && WANTED[trans][i] - x[i] < 1e-5f,
                  "lu_solve(lu_and_piv=lu_factor's result, trans=%lld): x[%d] %g, expected %g", (long long)trans, i, x[i],
                  WANTED[trans][i]);
        if (trans == 0) solved = result;
        else OK(mojolearn_result_free(result));
    }
    if (solved != 0) {
        int64_t integers[2] = {solved, 0};
        int64_t result = 0;
        REFUSED(mojolearn_function_call(solve, 2, KEYS, KINDS, NUMBERS, integers, NULL, NULL, NULL, 1, B_KEY, b_arrays,
                                        rb.ranks, rb.shapes, F32S, 0, NULL, NULL, NULL, NULL, values, 64, &result),
                "lu_solve given lu_solve's own result as lu_and_piv");
        OK(mojolearn_result_free(solved));
    }
    OK(mojolearn_result_free(pair));
}

/* ---- ESTIMATOR CASES (interface version 13, lane wire-core applying lane P1a's W3 / W4; the struct before the
 * generated include is lane wire-gen's form, docs/plans/WIRE_WAVE1_CONTRACT.md B6). Per case: the make (by name, with
 * its construct values) twice, A and B; both fitted on the prefit arrays (n_prefit >= 0; keys "X" / "y"); the function
 * called with A as its value `estimator_key` (kind ESTIMATOR); B runs the plain `same_method` (a fit:
 * mojolearn_member_fit; else mojolearn_member_call_named with a RESULT) on the twin arrays and keywords; compare 0: the
 * two states' digests are equal; compare 1: each listed output (a case listing none is refused) equals the
 * method's output of the listed name bit for bit. A case with `column` 1 runs on a GPU library only. */

/* the X / y of a keyed array pair ("X", "y"; anything else ignored), as mojolearn_member_fit and call_named take them */
typedef struct {
    const void *x;
    int64_t rows, cols, x_dtype;
    const void *y;
    int64_t y_rows, y_cols, y_dtype;
} case_xy;

static case_xy case_pair(int64_t n, const char *const *keys, const void *const *arrays, const int64_t *rows,
                         const int64_t *cols, const int64_t *dtypes) {
    case_xy p = {NULL, 0, 0, MOJOLEARN_DTYPE_F32, NULL, 0, 0, MOJOLEARN_DTYPE_F32};
    for (int64_t i = 0; i < n; i++) {
        if (!strcmp(keys[i], "X")) {
            p.x = arrays[i];
            p.rows = rows[i];
            p.cols = cols[i] > 0 ? cols[i] : 1;
            p.x_dtype = dtypes[i];
        } else if (!strcmp(keys[i], "y")) {
            p.y = arrays[i];
            p.y_rows = rows[i];
            p.y_cols = cols[i] > 0 ? cols[i] : 1;
            p.y_dtype = dtypes[i];
        }
    }
    return p;
}

/* a classifier's numeric y is handed as labels (the generated adapters' form) */
static int64_t case_classes(const case_xy *p) {
    return (p->y != NULL && (p->y_dtype == MOJOLEARN_DTYPE_I32 || p->y_dtype == MOJOLEARN_DTYPE_I64))
               ? MOJOLEARN_CLASSES_LABELS : 0;
}

static int64_t case_make(const mojolearn_function_estimator_case *c, int64_t *family) {
    int64_t state = 0;
    if (mojolearn_estimator_new_named(c->estimator, c->n_construct, c->construct_keys, c->construct_kinds,
                                      c->construct_numbers, c->construct_integers, c->construct_texts,
                                      c->construct_tuples, family, &state) != 0)
        return 0;
    if (c->n_prefit >= 0) {
        case_xy p = case_pair(c->n_prefit, c->prefit_keys, c->prefit_arrays, c->prefit_rows, c->prefit_cols,
                              c->prefit_dtypes);
        if (mojolearn_member_fit(*family, state, p.x, p.rows, p.cols, p.x_dtype, p.y, p.y_rows, p.y_cols, p.y_dtype,
                                 NULL, 0, MOJOLEARN_DTYPE_F32, case_classes(&p), 0, 0, NULL, 0, 0, MOJOLEARN_DTYPE_F32,
                                 0, NULL, NULL, NULL, NULL, NULL, NULL) != 0) {
            mojolearn_member_free(*family, state);
            return 0;
        }
    }
    return state;
}

/* a RESULT field's float64 elements (malloc'd; NULL absent) */
static double *case_field(int64_t result, const char *name, int64_t *count) {
    int64_t r0 = 0, c0 = 0, t0 = -1;
    *count = -1;
    if (result == 0 || mojolearn_result_get(result, name, NULL, 0, -1, &r0, &c0, &t0) != 0) return NULL;
    int64_t n = r0 * (c0 > 0 ? c0 : 1);
    double *v = malloc(sizeof(double) * (size_t)(n > 0 ? n : 1));
    if (mojolearn_result_get(result, name, v, (int64_t)sizeof(double) * n, MOJOLEARN_DTYPE_F64, &r0, &c0, &t0) != 0) {
        free(v);
        return NULL;
    }
    *count = n;
    return v;
}

/* lane wire6 (wire5-gen's owed item; fast-kernels2's fast-only cases): a case's column word against the loaded
   library's column (mojolearn_core_column): 0 every library's; 1 a GPU library's; 2 a GPU column's IDENTICAL library
   only (a fast library admits what it refuses); 3 a GPU column's FAST library only (an identical library refuses the
   option); 4 a FAST NVIDIA / AMD library only (float64 on the device). Answers 0 (replay it), 1 (a GPU-only case on the
   CPU library) or 2 (another mode's or vendor's case on this GPU library); each skip is counted by the caller. */
static int case_skip(int64_t column, int64_t device, int64_t vendor, int64_t mode) {
    if (column == 0) return 0;
    if (device == MOJOLEARN_DEVICE_CPU) return 1;
    if (column == 2 && mode == MOJOLEARN_MODE_FAST) return 2;
    if ((column == 3 || column == 4) && mode != MOJOLEARN_MODE_FAST) return 2;
    if (column == 4 && vendor != MOJOLEARN_VENDOR_CUDA && vendor != MOJOLEARN_VENDOR_HIP) return 2;
    return 0;
}

static void replay_estimator_case(const mojolearn_function_estimator_case *c, int64_t device, int64_t vendor,
                                  int64_t mode, int64_t *skipped) {
    if (case_skip(c->column, device, vendor, mode)) {
        (*skipped)++;
        return;
    }
    /* lane wire-core2 (wire-core's doubt 3): compare 1 compares the LISTED outputs; a case listing none would compare
       nothing and pass having checked nothing: an error of the case (its generator lists every output by name) */
    if (c->compare == 1 && c->n_outputs <= 0) {
        CHECK(0, "%s: an estimator case with compare 1 lists no outputs (it would compare nothing)", c->function);
        return;
    }
    int64_t fid = -1;
    if (mojolearn_function_find(c->function, &fid) != 0) {
        CHECK(0, "%s: no such function (%s)", c->function, last_error());
        return;
    }
    int64_t fa = 0, fb = 0;
    int64_t a = case_make(c, &fa);
    int64_t b = case_make(c, &fb);
    CHECK(a != 0 && b != 0, "%s: its make %s was refused (%s)", c->function, c->estimator, last_error());
    if (a == 0 || b == 0) {
        if (a) mojolearn_member_free(fa, a);
        if (b) mojolearn_member_free(fb, b);
        return;
    }
    /* the values with the made state appended as `estimator_key` (kind ESTIMATOR: its handle in integers) */
    int64_t n = c->n_values + 1;
    const char **keys = calloc((size_t)n, sizeof(char *));
    int64_t *kinds = calloc((size_t)n, sizeof(int64_t));
    double *numbers = calloc((size_t)n, sizeof(double));
    int64_t *integers = calloc((size_t)n, sizeof(int64_t));
    const char **texts = calloc((size_t)n, sizeof(char *));
    const double **tuples = calloc((size_t)n, sizeof(double *));
    for (int64_t i = 0; i < c->n_values; i++) {
        keys[i] = c->keys[i];
        kinds[i] = c->kinds[i];
        numbers[i] = c->numbers ? c->numbers[i] : 0.0;
        integers[i] = c->integers ? c->integers[i] : 0;
        texts[i] = c->texts ? c->texts[i] : NULL;
        tuples[i] = c->tuples ? c->tuples[i] : NULL;
    }
    keys[n - 1] = c->estimator_key ? c->estimator_key : "estimator";
    kinds[n - 1] = MOJOLEARN_VALUE_ESTIMATOR;
    integers[n - 1] = a;
    ranked_arrays rr;
    double values[64] = {0};
    int64_t result = 0;
    int64_t rc = mojolearn_function_call(fid, n, keys, kinds, numbers, integers, texts, tuples, NULL, c->n_arrays,
                                         c->array_keys, c->arrays,
                                         ranked(c->n_arrays, c->rows, c->cols, &rr)->ranks, rr.shapes, c->dtypes, 0,
                                         NULL, NULL, NULL, NULL, values, 64, &result);
    CHECK(rc == 0, "%s: the call was refused (%s)", c->function, last_error());
    if (c->same_function != NULL) {
        /* genfix (round 4): the twin FUNCTION, given B as its estimator value with the same_* keywords and arrays;
           each listed output equals the twin's output of the listed name bit for bit */
        int64_t tid = -1;
        int64_t tn = c->n_same_keywords + 1;
        const char **tkeys = calloc((size_t)tn, sizeof(char *));
        int64_t *tkinds = calloc((size_t)tn, sizeof(int64_t));
        double *tnumbers = calloc((size_t)tn, sizeof(double));
        int64_t *tintegers = calloc((size_t)tn, sizeof(int64_t));
        const char **ttexts = calloc((size_t)tn, sizeof(char *));
        const double **ttuples = calloc((size_t)tn, sizeof(double *));
        for (int64_t i = 0; i < c->n_same_keywords; i++) {
            tkeys[i] = c->same_keyword_keys[i];
            tkinds[i] = c->same_keyword_kinds[i];
            tnumbers[i] = c->same_keyword_numbers ? c->same_keyword_numbers[i] : 0.0;
            tintegers[i] = c->same_keyword_integers ? c->same_keyword_integers[i] : 0;
            ttexts[i] = c->same_keyword_texts ? c->same_keyword_texts[i] : NULL;
            ttuples[i] = c->same_keyword_tuples ? c->same_keyword_tuples[i] : NULL;
        }
        tkeys[tn - 1] = c->estimator_key ? c->estimator_key : "estimator";
        tkinds[tn - 1] = MOJOLEARN_VALUE_ESTIMATOR;
        tintegers[tn - 1] = b;
        ranked_arrays tr;
        double tvalues[64] = {0};
        int64_t tresult = 0;
        int64_t trc = mojolearn_function_find(c->same_function, &tid);
        CHECK(trc == 0, "%s: no twin function %s (%s)", c->function, c->same_function, last_error());
        if (rc == 0 && trc == 0) {
            trc = mojolearn_function_call(tid, tn, tkeys, tkinds, tnumbers, tintegers, ttexts, ttuples, NULL,
                                          c->n_same_arrays, c->same_array_keys, c->same_arrays,
                                          ranked(c->n_same_arrays, c->same_rows, c->same_cols, &tr)->ranks, tr.shapes,
                                          c->same_dtypes, 0, NULL, NULL, NULL, NULL, tvalues, 64, &tresult);
            CHECK(trc == 0, "%s: the twin %s was refused (%s)", c->function, c->same_function, last_error());
        }
        for (int64_t k = 0; rc == 0 && trc == 0 && k < c->n_outputs; k++) {
            int64_t ca = 0, cb = 0;
            double *va = read_output(fid, c->outputs[k], values, result, &ca);
            double *vb = read_output(tid, c->output_methods[k], tvalues, tresult, &cb);
            CHECK(va != NULL && vb != NULL && ca == cb && !memcmp(va, vb, sizeof(double) * (size_t)ca),
                  "%s: its %s differs from %s's %s", c->function, c->outputs[k], c->same_function,
                  c->output_methods[k]);
            free(va);
            free(vb);
        }
        if (tresult) mojolearn_result_free(tresult);
        free(tkeys);
        free(tkinds);
        free(tnumbers);
        free(tintegers);
        free(ttexts);
        free(ttuples);
        rc = 1; /* the twin method path below does not run */
    }
    int64_t op = -1, fit_output = 0, query = -1;
    if (rc == 0 && mojolearn_estimator_method(c->estimator, c->same_method, -1, NULL, 0, NULL, &op, &fit_output, NULL,
                                              NULL, NULL, NULL, &query) != 0) {
        CHECK(0, "%s: %s has no method %s (%s)", c->function, c->estimator, c->same_method, last_error());
        rc = 1;
    }
    case_xy p = case_pair(c->n_same_arrays, c->same_array_keys, c->same_arrays, c->same_rows, c->same_cols,
                          c->same_dtypes);
    if (rc == 0 && op == MOJOLEARN_OP_FIT) {
        OK(mojolearn_member_fit(fb, b, p.x, p.rows, p.cols, p.x_dtype, p.y, p.y_rows, p.y_cols, p.y_dtype, NULL, 0,
                                MOJOLEARN_DTYPE_F32, case_classes(&p), 0, 0, NULL, 0, 0, MOJOLEARN_DTYPE_F32,
                                c->n_same_keywords, c->same_keyword_keys, c->same_keyword_kinds,
                                c->same_keyword_numbers, c->same_keyword_integers, c->same_keyword_texts,
                                c->same_keyword_tuples));
    }
    if (rc == 0 && c->compare == 0) {
        char da[128], db[128];
        int64_t la = 0, lb = 0;
        OK(mojolearn_member_digest(fa, a, da, (int64_t)sizeof da, &la));
        OK(mojolearn_member_digest(fb, b, db, (int64_t)sizeof db, &lb));
        CHECK(la == lb && !strncmp(da, db, (size_t)la), "%s: the state it fitted differs from %s.%s's", c->function,
              c->estimator, c->same_method);
    } else if (rc == 0) {
        int64_t plain = 0;
        double v = 0.0;
        if (op != MOJOLEARN_OP_FIT)
            OK(mojolearn_member_call_named(fb, b, op, p.x, p.rows, p.cols, p.x_dtype, p.y, p.y_rows, p.y_cols,
                                           p.y_dtype, NULL, 0, MOJOLEARN_DTYPE_F32, c->n_same_keywords,
                                           c->same_keyword_keys, c->same_keyword_kinds, c->same_keyword_numbers,
                                           c->same_keyword_integers, c->same_keyword_texts, c->same_keyword_tuples,
                                           NULL, 0, NULL, NULL, NULL, NULL, NULL, 0, NULL, NULL, NULL, NULL,
                                           query >= 0 ? query + 1 : 0, &v, &plain));
        for (int64_t k = 0; k < c->n_outputs; k++) {
            int64_t ca = 0, cb = 0;
            double *va = read_output(fid, c->outputs[k], values, result, &ca);
            double *vb = case_field(plain, c->output_methods[k], &cb);
            CHECK(va != NULL && vb != NULL && ca == cb && !memcmp(va, vb, sizeof(double) * (size_t)ca),
                  "%s: its %s differs from %s.%s's %s", c->function, c->outputs[k], c->estimator, c->same_method,
                  c->output_methods[k]);
            free(va);
            free(vb);
        }
        if (plain) mojolearn_result_free(plain);
    }
    if (result) mojolearn_result_free(result);
    mojolearn_member_free(fa, a);
    mojolearn_member_free(fb, b);
    free(keys);
    free(kinds);
    free(numbers);
    free(integers);
    free(texts);
    free(tuples);
}

/* ---- the surface ------------------------------------------------------------------------------------------- */

static void surface_case(void) {
    int64_t n = mojolearn_function_count();
    CHECK(n > 0, "the library describes %lld functions", (long long)n);
    for (int64_t i = 0; i < n; i++) {
        char name[256];
        int64_t length = -1, back = -1;
        OK(mojolearn_function_name(i, name, (int64_t)sizeof name, &length));
        CHECK(length > 0 && length < (int64_t)sizeof name, "function %lld's name has length %lld", (long long)i,
              (long long)length);
        OK(mojolearn_function_find(name, &back));
        CHECK(back == i, "%s: find answers %lld, its index is %lld", name, (long long)back, (long long)i);
    }
    int64_t none = -1;
    REFUSED(mojolearn_function_find("metrics.no_such_function", &none), "an unknown function");
    REFUSED(mojolearn_result_count(12345, &none), "a made-up result handle");
}

int main(int argc, char **argv) {
    setvbuf(stdout, NULL, _IOLBF, 0);
    const char *part = argc > 1 ? argv[1] : NULL;
    /* lane AUDIT-W2-CAPI: a part name that matches none ran nothing and printed PASS: refused */
    if (part && strcmp(part, "surface") && strcmp(part, "r2") && strcmp(part, "roc") && strcmp(part, "omits")
        && strcmp(part, "generated")) {
        fprintf(stderr, "function_smoke: FAIL: no part named '%s' (surface, r2, roc, omits, generated)\n", part);
        return 2;
    }
    CHECK(mojolearn_core_abi_version() == MOJOLEARN_CORE_ABI_VERSION, "library ABI %lld, header %d",
          (long long)mojolearn_core_abi_version(), MOJOLEARN_CORE_ABI_VERSION);
    if (!part || !strcmp(part, "surface")) surface_case();
    if (!part || !strcmp(part, "r2")) r2_case();
    if (!part || !strcmp(part, "roc")) roc_case();
    if (!part || !strcmp(part, "omits")) omits_case();  /* (audit owed-py: entry_omits and the singular warning) */
    if (!part || !strcmp(part, "omits")) lu_handle_case();
    /* EVERY capi/tests/function_conformance_<lane>.json (the generator writes them all, as the X records' "cases" and
       "estimator_cases", into the one case file capi/tests/conformance.d; lane thin2-core: read at startup by
       function_cases_load.h, the generated function_conformance.h deleted): one replay each, with the ABI 11 case
       forms (ranks above 2, texts, dtypes, lists). A case passes only when the library's answer equals the record's:
       a refusal by its exact text, each expected output by name within its tolerance (0: the same bits), an exact
       TEXT byte for byte, a stated dtype equal; a sabotaged copy named by $MOJOLEARN_CASES fails the run. */
    if (!part || !strcmp(part, "generated")) {
        if (function_cases_load() != 0) {
            fprintf(stderr, "function_smoke: FAIL: the function cases could not be loaded\n");
            return 1;
        }
        /* lane AUDIT-W2-CAPI: a case file with no case replays nothing: a FAIL, never a pass */
        /* (a scoped copy of the affected tier, `# filter` in its header, may hold none: tools/ops/check_tiers.py cases) */
        CHECK(MOJOLEARN_FUNCTION_CASE_COUNT > 0 || MOJOLEARN_FUNCTION_CASES_FILTERED,
              "capi/tests/conformance.d holds no function case (the generator "
              "read no capi/tests/function_conformance_*.json)");
        /* `generated <from> <to>` replays cases [from, to) only, and FUNCTION_SMOKE_TRACE=1 prints each case's index
           and function before it runs: cases are independent (but for a process-state function's, below), so a runner
           may give each its own process (all the box's cores) and a crash names its case */
        int64_t from = argc > 2 ? strtoll(argv[2], NULL, 10) : 0;
        int64_t to = argc > 3 ? strtoll(argv[3], NULL, 10) : MOJOLEARN_FUNCTION_CASE_COUNT;
        if (from < 0) from = 0;
        if (to > MOJOLEARN_FUNCTION_CASE_COUNT) to = MOJOLEARN_FUNCTION_CASE_COUNT;
        const char *trace = getenv("FUNCTION_SMOKE_TRACE");
        /* lane fnfix2: cases of a PROCESS-STATE function (MOJOLEARN_FUNCTION_PROCESS_STATE) are NOT independent: each
           answers the state the one before it left (set_numeric_profile's restore case answers 'fp32_v1', the
           profile its previous case set). A range that starts past such a function's earlier cases replays them
           first (checked as always), so the range sees the state the whole sequence gives it; in its own process
           the restore case read the fresh default 'fixed15_v1' and failed. */
        for (int64_t i = 0; i < from; i++) {
            const mojolearn_function_case *setup = &MOJOLEARN_FUNCTION_CASES[i];
            int needed = 0;
            for (int64_t j = from; j < to && !needed; j++)
                needed = !strcmp(MOJOLEARN_FUNCTION_CASES[j].function, setup->function);
            if (!needed) continue;
            int64_t fid = -1, flags = 0;
            if (mojolearn_function_find(setup->function, &fid) != 0
                || mojolearn_function_describe(fid, NULL, NULL, NULL, NULL, NULL, &flags) != 0)
                continue; /* the case itself reports a function it cannot find */
            if ((flags & MOJOLEARN_FUNCTION_PROCESS_STATE) == 0) continue;
            if (trace && trace[0] == '1')
                printf("function_smoke: case %lld %s (the state an earlier case of a process-state function leaves)\n",
                       (long long)i, setup->function);
            replay_case(setup);
        }
        int64_t column_device = 0, column_vendor = 0, column_mode = MOJOLEARN_MODE_IDENTICAL, gpu_skipped = 0;
        int64_t mode_skipped = 0;
        mojolearn_core_column(&column_device, &column_vendor, &column_mode);
        for (int64_t i = from; i < to; i++) {
            int skip = case_skip(MOJOLEARN_FUNCTION_CASES[i].column, column_device, column_vendor, column_mode);
            if (skip == 1) {
                gpu_skipped++;  /* lane P1a W4: a GPU-only case on the CPU library */
                continue;
            }
            if (skip == 2) {
                mode_skipped++;  /* lane wire6: another mode's (or vendor's) case on this GPU library */
                continue;
            }
            if (trace && trace[0] == '1')
                printf("function_smoke: case %lld %s\n", (long long)i, MOJOLEARN_FUNCTION_CASES[i].function);
            int failures_before = failures;
            replay_case(&MOJOLEARN_FUNCTION_CASES[i]);
            conformance_replayed++;
            if (failures > failures_before) conformance_failed++;
        }
        if (gpu_skipped)
            printf("function_smoke: %lld GPU-only cases skipped on the CPU library\n", (long long)gpu_skipped);
        if (mode_skipped)
            printf("function_smoke: %lld cases of another mode or vendor skipped on this library\n",
                   (long long)mode_skipped);
        printf("function_smoke: replayed %lld generated cases\n", (long long)(to - from));
        /* interface version 13 (lane wire-core; lane P1a W3 / W4): the cases that make their estimator state first, and
           the GPU-only ones (skipped, counted, on the CPU library) */
        int64_t device = 0, vendor = 0, mode = MOJOLEARN_MODE_IDENTICAL, skipped = 0;
        mojolearn_core_column(&device, &vendor, &mode);
        for (int64_t i = 0; i < MOJOLEARN_FUNCTION_ESTIMATOR_CASE_COUNT; i++) {
            if (trace && trace[0] == '1')
                printf("function_smoke: estimator case %lld %s\n", (long long)i,
                       MOJOLEARN_FUNCTION_ESTIMATOR_CASES[i].function);
            int64_t skipped_before = skipped;
            int failures_before = failures;
            replay_estimator_case(&MOJOLEARN_FUNCTION_ESTIMATOR_CASES[i], device, vendor, mode, &skipped);
            if (skipped == skipped_before) {
                conformance_replayed++;
                if (failures > failures_before) conformance_failed++;
            }
        }
        printf("function_smoke: replayed %lld estimator cases (%lld of another column, mode or vendor skipped)\n",
               (long long)MOJOLEARN_FUNCTION_ESTIMATOR_CASE_COUNT, (long long)skipped);
    }
    /* lane w50-core (wave50-cross.md T1): the adapters' one comparable unit (tools/ops/adapter_tests_job.sh sums it):
       the function and estimator cases this process replayed (not skipped) and how many of them failed a check */
    printf("CONFORMANCE replayed %lld failed %lld\n", conformance_replayed, conformance_failed);
    if (failures) {
        printf("function_smoke: %d FAILED\n", failures);
        return 1;
    }
    printf("function_smoke: PASS\n");
    return 0;
}

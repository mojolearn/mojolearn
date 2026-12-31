/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/conformance_load.h: THE ESTIMATOR CASES OF THE ONE CASE FILE, for the C smoke (lane thin2-core,
 * 2026-12-09; adapters-dedup-PLAN.md Layer 3). Hand-written, not generated: it replaces capi/tests/conformance.h (the
 * generated C copy of the same cases, deleted with its emitter in tools/ops/gen_member_schema.py). At startup
 * `conformance_load()` reads capi/tests/conformance.d (or $MOJOLEARN_CASES: the sabotage copy) with
 * conformance_reader.h and fills the tables the smoke and its parts read, under the names the generated header gave
 * them:
 *   MOJOLEARN_CONFORMANCE[0 .. MOJOLEARN_CONFORMANCE_COUNT)   one mojolearn_conformance_case per E record, in order
 *   MOJOLEARN_CONFORMANCE_FIXTURES[code]                       the F record's fixtures in FIXTURES order (code = place)
 *   MOJOLEARN_CONFORMANCE_X / _COUNTS_X / _Y / _Y_CODES        the "shared" and "counts" fixtures' arrays
 *   MOJOLEARN_CONFORMANCE_HASH                                 the case file's schema hash
 * The record -> struct rules are gen_member_schema.py `conformance_c_text` / `construct_c_lines`, field by field.
 *
 * COMPILE-TIME WORDS. The smoke parts size arrays and enums by the shared fixture's extents (12 x 3, 2 classes) and
 * by the largest fixture's rows, so those stay compile-time here; the loader FAILS the run when the case file's shared
 * fixture differs from them or a fixture is longer than MOJOLEARN_CONFORMANCE_MAX_ROWS (never a silent truncation).
 * The skip and fit-form codes are vocabulary (gen_member_schema.py SKIP_KINDS, FIT_FORMS): the loader maps the
 * records' WORDS to them and fails on an unknown word.
 *
 * Serial by nature: one pass over one sequence of records at startup, before any case runs.
 */
#ifndef MOJOLEARN_CONFORMANCE_LOAD_H
#define MOJOLEARN_CONFORMANCE_LOAD_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "conformance_reader.h"

/* where the C smoke finds the cases when $MOJOLEARN_CASES is not set (the index; conformance_reader.h opens its parts):
   tools/ops/capi_smoke.sh runs it from the repository root */
#define MOJOLEARN_CASES_DEFAULT "src/capi/tests/conformance.d/case_index.cases"

typedef struct {
    const char *estimator; /* construct with the defaults, then with param = the value below */
    const char *param;
    int64_t kind;          /* MOJOLEARN_VALUE_* */
    double number;
    int64_t integer;
    const char *text;
    int64_t stage;         /* 0 construct: mojolearn_estimator_new_named refuses; else the fit */
    const char *refusal;   /* the exact text */
    const char *unknown_keyword; /* ABI 6: the text of a fit given the keyword `bogus` */
    int64_t labels;        /* ABI 6: 1 when the fit's y may be numeric labels (the codes x 10, float64) */
    int64_t targets;       /* ABI 6: 2 when the fit's y has a target axis (y and 2 y) */
    int64_t digest;        /* ABI 7: 1: mojolearn_member_digest and _training_digest are served (the core's digests) */
    const char *device_param;  /* ABI 7: the device parameter (NULL: none), its stage, and the refusal */
    int64_t device_stage;      /*   of device='gpu' on the CPU column and of device='cpu' on a GPU one */
    const char *device_on_cpu;
    const char *device_on_gpu;
    const char *mode_param;    /* ABI 7: the numeric_mode parameter (NULL: none), its stage, the refusal */
    int64_t mode_stage;        /*   of 'identical' on a fast library */
    const char *mode_on_fast;
    int64_t fixture;           /* MOJOLEARN_CONFORMANCE_FIXTURES[fixture], the case's data */
    const char *skip;          /* NULL, or the skip KIND word */
    int64_t skip_kind;         /* MOJOLEARN_CONFORMANCE_SKIP_* (0: none) */
    int64_t construct_count;   /* conformance_construct, the values EVERY construct of the cases passes */
    const char *const *construct_keys;
    const int64_t *construct_kinds;
    const double *construct_numbers;
    const int64_t *construct_integers;
    const char *const *construct_texts;
    const double *const *construct_tuples;
    int64_t fit_form;          /* MOJOLEARN_CONFORMANCE_FIT_* */
    int64_t gpu_only;          /* 1 when the estimator's devices exclude the CPU */
    int64_t before_fit;        /* 0, or MOJOLEARN_OP_PARTIAL_FIT: an X-less, keyword-free partial fit first */
    int64_t fit_keyword_count; /* conformance_fit's keywords, which EVERY fit of the cases passes */
    const char *const *fit_keyword_keys;
    const int64_t *fit_keyword_kinds;
    const double *fit_keyword_numbers;
    const int64_t *fit_keyword_integers;
    const char *const *fit_keyword_texts;
    const double *const *fit_keyword_tuples;
} mojolearn_conformance_case;

typedef struct {             /* one fixture (row-major float32 X, float32 y, int32 class codes) */
    const char *name;
    int64_t rows;
    int64_t cols;
    const float *x;
    const float *y;
    const int32_t *y_codes;
    int64_t classes;
} mojolearn_conformance_fixture;

/* the shared fixture's extents and the longest fixture (checked against the case file at load) */
#define MOJOLEARN_CONFORMANCE_ROWS 12
#define MOJOLEARN_CONFORMANCE_COLS 3
#define MOJOLEARN_CONFORMANCE_CLASSES 2
#define MOJOLEARN_CONFORMANCE_MAX_ROWS 25
#define MOJOLEARN_CONFORMANCE_CONSTRUCT_MAX 8
/* gen_member_schema.py SKIP_KINDS */
#define MOJOLEARN_CONFORMANCE_SKIP_C_PENDING 1
#define MOJOLEARN_CONFORMANCE_SKIP_UNROUTED 2
#define MOJOLEARN_CONFORMANCE_SKIP_NO_REFUSAL 3
#define MOJOLEARN_CONFORMANCE_SKIP_SPEC 4
#define MOJOLEARN_CONFORMANCE_SKIP_NESTED 5
#define MOJOLEARN_CONFORMANCE_SKIP_OWN_SMOKE 6
/* gen_member_schema.py FIT_FORMS */
#define MOJOLEARN_CONFORMANCE_FIT_XY 0
#define MOJOLEARN_CONFORMANCE_FIT_Y_ONLY 1
#define MOJOLEARN_CONFORMANCE_FIT_LABEL_COUNTS 2
#define MOJOLEARN_CONFORMANCE_FIT_Y_COLUMN 3
#define MOJOLEARN_CONFORMANCE_FIT_Y_PAIRS 4
#define MOJOLEARN_CONFORMANCE_FIT_EPOCHS 5

static float MOJOLEARN_CONFORMANCE_X[MOJOLEARN_CONFORMANCE_ROWS * MOJOLEARN_CONFORMANCE_COLS];
static float MOJOLEARN_CONFORMANCE_COUNTS_X[MOJOLEARN_CONFORMANCE_ROWS * MOJOLEARN_CONFORMANCE_COLS];
static float MOJOLEARN_CONFORMANCE_Y[MOJOLEARN_CONFORMANCE_ROWS];
static int32_t MOJOLEARN_CONFORMANCE_Y_CODES[MOJOLEARN_CONFORMANCE_ROWS];
static mojolearn_conformance_fixture *MOJOLEARN_CONFORMANCE_FIXTURES = NULL;
static int64_t MOJOLEARN_CONFORMANCE_FIXTURE_COUNT = 0;
static mojolearn_conformance_case *MOJOLEARN_CONFORMANCE = NULL;
static int MOJOLEARN_CONFORMANCE_COUNT = 0;
static long long MOJOLEARN_CONFORMANCE_HASH = 0;

static int64_t conformance_word(const char *word, const char *const *words, int64_t n) {
    for (int64_t k = 0; word && k < n; k++)
        if (!strcmp(word, words[k])) return k;
    return -1;
}

/* one fixture object {rows, cols, x, y, y_codes, classes} of the F record */
static int conformance_fixture(const cr_record *r, int64_t node, const char *name, mojolearn_conformance_fixture *f) {
    f->name = name;
    f->rows = cr_integer(r, cr_get(r, node, "rows"));
    f->cols = cr_integer(r, cr_get(r, node, "cols"));
    f->classes = cr_integer(r, cr_get(r, node, "classes"));
    int64_t x = cr_get(r, node, "x"), y = cr_get(r, node, "y"), codes = cr_get(r, node, "y_codes");
    /* lane thin3-core: rows and cols bounded before their product is taken (no overflow), and the three lists must
       be arrays of exactly that many elements: a wrong-size fixture FAILS the run */
    if (name == NULL || f->rows < 0 || f->rows > MOJOLEARN_CONFORMANCE_MAX_ROWS || f->cols < 0 || f->cols > (1 << 20) ||
        cr_kind(r, x) != 'a' || cr_kind(r, y) != 'a' || cr_kind(r, codes) != 'a' || cr_len(r, x) != f->rows * f->cols ||
        cr_len(r, y) != cr_len(r, codes) || cr_len(r, y) > MOJOLEARN_CONFORMANCE_MAX_ROWS) {
        /* (compile round 2026-12-10: y's length is the fixture's own, not always `rows`: the `text` fixture is ONE
           row of 44 bytes with 2 targets (wire-core3), and the old `== rows` test refused the whole case file at its
           first load, so no estimator case ran. y and y_codes are stored at their own length below.) */
        fprintf(stderr, "conformance_load: fixture %s is %lld x %lld with %lld / %lld / %lld elements (at most %d rows)\n",
                name ? name : "?", (long long)f->rows, (long long)f->cols, (long long)cr_len(r, x),
                (long long)cr_len(r, y), (long long)cr_len(r, codes), MOJOLEARN_CONFORMANCE_MAX_ROWS);
        return -1;
    }
    float *xs = (float *)cr_alloc((size_t)(f->rows * f->cols), sizeof(float));
    float *ys = (float *)cr_alloc((size_t)cr_len(r, y), sizeof(float));
    int32_t *cs = (int32_t *)cr_alloc((size_t)cr_len(r, codes), sizeof(int32_t));
    int64_t i = 0;
    for (int64_t e = cr_first(r, x); e >= 0; e = cr_after(r, x, e)) xs[i++] = (float)cr_number(r, e);
    i = 0;
    for (int64_t e = cr_first(r, y); e >= 0; e = cr_after(r, y, e)) ys[i++] = (float)cr_number(r, e);
    i = 0;
    for (int64_t e = cr_first(r, codes); e >= 0; e = cr_after(r, codes, e)) cs[i++] = (int32_t)cr_integer(r, e);
    f->x = xs;
    f->y = ys;
    f->y_codes = cs;
    return 0;
}

static int conformance_fixtures(const cr_record *r) {
    if (cr_kind(r, r->root) != 'o') {
        fprintf(stderr, "conformance_load: the F record is not an object of fixtures\n");
        return -1;
    }
    int64_t n = cr_len(r, r->root);
    MOJOLEARN_CONFORMANCE_FIXTURES = (mojolearn_conformance_fixture *)cr_alloc((size_t)n,
                                                                               sizeof(mojolearn_conformance_fixture));
    MOJOLEARN_CONFORMANCE_FIXTURE_COUNT = n;
    int64_t i = 0;
    for (int64_t node = cr_first(r, r->root); node >= 0; node = cr_after(r, r->root, node), i++)
        if (conformance_fixture(r, node, r->nodes[node].key, &MOJOLEARN_CONFORMANCE_FIXTURES[i]) != 0) return -1;
    /* the named shared / counts arrays (the compile-time extents above); lane thin3-core: the shared fixture must be
       there (its arrays are every case's data; zeros would be a silent pass) */
    int seen_shared = 0;
    for (i = 0; i < n; i++) {
        const mojolearn_conformance_fixture *f = &MOJOLEARN_CONFORMANCE_FIXTURES[i];
        int shared = !strcmp(f->name, "shared"), counts = !strcmp(f->name, "counts");
        seen_shared |= shared;
        if (!shared && !counts) continue;
        if (f->rows != MOJOLEARN_CONFORMANCE_ROWS || f->cols != MOJOLEARN_CONFORMANCE_COLS ||
            (shared && f->classes != MOJOLEARN_CONFORMANCE_CLASSES)) {
            fprintf(stderr, "conformance_load: fixture %s is %lld x %lld, %lld classes; this runner is built for %d x %d, "
                    "%d classes (capi/tests/conformance_load.h)\n", f->name, (long long)f->rows, (long long)f->cols,
                    (long long)f->classes, MOJOLEARN_CONFORMANCE_ROWS, MOJOLEARN_CONFORMANCE_COLS,
                    MOJOLEARN_CONFORMANCE_CLASSES);
            return -1;
        }
        memcpy(counts ? MOJOLEARN_CONFORMANCE_COUNTS_X : MOJOLEARN_CONFORMANCE_X, f->x,
               sizeof(float) * MOJOLEARN_CONFORMANCE_ROWS * MOJOLEARN_CONFORMANCE_COLS);
        if (shared) {
            memcpy(MOJOLEARN_CONFORMANCE_Y, f->y, sizeof(float) * MOJOLEARN_CONFORMANCE_ROWS);
            memcpy(MOJOLEARN_CONFORMANCE_Y_CODES, f->y_codes, sizeof(int32_t) * MOJOLEARN_CONFORMANCE_ROWS);
        }
    }
    if (!seen_shared) {
        fprintf(stderr, "conformance_load: the F record has no \"shared\" fixture\n");
        return -1;
    }
    return 0;
}

/* one E record -> one case (gen_member_schema.py conformance_c_text, field by field) */
static int conformance_entry_case(const cr_record *r, mojolearn_conformance_case *k) {
    static const char *const skips[] = {"", "c_pending", "unrouted", "no_refusal", "spec", "nested", "own_smoke"};
    static const char *const forms[] = {"xy", "y_only", "label_counts", "y_column", "y_pairs", "epochs"};
    static const char *const kinds[] = {"int", "float", "bool", "str", "None"};
    static const char *const stages[] = {"construct", "fit", "fit_xy", "fit_data", "fit_x", "call", "unfitted_call"};
    int64_t e = r->root;
    memset(k, 0, sizeof *k);
    if (cr_kind(r, e) != 'o') {
        fprintf(stderr, "conformance_load: an E record is not an object\n");
        return -1;
    }
    k->estimator = cr_str(r, cr_get(r, e, "name"));
    const char *fixture = cr_str(r, cr_get(r, e, "fixture"));
    k->fixture = -1;
    for (int64_t i = 0; fixture && i < MOJOLEARN_CONFORMANCE_FIXTURE_COUNT; i++)
        if (!strcmp(fixture, MOJOLEARN_CONFORMANCE_FIXTURES[i].name)) k->fixture = i;
    k->skip = cr_str(r, cr_get(r, e, "skip"));
    k->skip_kind = k->skip ? conformance_word(k->skip, skips, 7) : 0;
    const char *form = cr_str(r, cr_get(r, e, "fit_form"));
    k->fit_form = form ? conformance_word(form, forms, 6) : MOJOLEARN_CONFORMANCE_FIT_XY;
    if (!k->estimator || k->fixture < 0 || k->skip_kind < 0 || k->fit_form < 0) {
        fprintf(stderr, "conformance_load: estimator %s: fixture %s, skip %s or fit_form %s is no word this runner "
                "knows\n", k->estimator ? k->estimator : "?", fixture ? fixture : "?", k->skip ? k->skip : "-",
                form ? form : "-");
        return -1;
    }
    cr_values construct, keywords;
    if (cr_construct_values(r, cr_get(r, e, "construct"), &construct) != 0 ||
        cr_construct_values(r, cr_get(r, e, "fit_keywords"), &keywords) != 0 ||
        construct.n > MOJOLEARN_CONFORMANCE_CONSTRUCT_MAX || keywords.n > MOJOLEARN_CONFORMANCE_CONSTRUCT_MAX) {
        fprintf(stderr, "conformance_load: estimator %s: a construct or fit keyword value of no known kind, or more than "
                "%d of them\n", k->estimator, MOJOLEARN_CONFORMANCE_CONSTRUCT_MAX);
        return -1;
    }
    k->construct_count = construct.n;
    if (construct.n) {
        k->construct_keys = construct.keys;
        k->construct_kinds = construct.kinds;
        k->construct_numbers = construct.numbers;
        k->construct_integers = construct.integers;
        k->construct_texts = construct.texts;
        k->construct_tuples = construct.tuples;
    } else {
        cr_values_free_empty(&construct);
    }
    k->fit_keyword_count = keywords.n;
    if (keywords.n) {
        k->fit_keyword_keys = keywords.keys;
        k->fit_keyword_kinds = keywords.kinds;
        k->fit_keyword_numbers = keywords.numbers;
        k->fit_keyword_integers = keywords.integers;
        k->fit_keyword_texts = keywords.texts;
        k->fit_keyword_tuples = keywords.tuples;
    } else {
        cr_values_free_empty(&keywords);
    }
    k->gpu_only = cr_kind(r, cr_get(r, e, "gpu_only")) == 't';
    /* lane fix-hand: the generator writes the stage as the op's NAME ("before_fit": "PARTIAL_FIT", tools/ops/
       gen_member_schema.py, conformance_before_fit), never true: reading only true left AutoARIMA's search unrun and
       its fixture fit refused ("call search() before fit()") in the digest, p3digest and restore parts */
    {
        int64_t bf = cr_get(r, e, "before_fit");
        const char *bf_text = cr_str(r, bf);
        k->before_fit = (cr_kind(r, bf) == 't' || (bf_text != NULL && strcmp(bf_text, "PARTIAL_FIT") == 0))
                            ? MOJOLEARN_OP_PARTIAL_FIT : 0;
    }
    /* a WHOLE skip (c_pending, unrouted, spec, nested, own_smoke) carries nothing else */
    if (k->skip_kind && k->skip_kind != MOJOLEARN_CONFORMANCE_SKIP_NO_REFUSAL) return 0;
    int64_t refusal = cr_get(r, e, "refusal");
    if (refusal >= 0 && cr_kind(r, refusal) == 'o') {
        int64_t v = cr_get(r, refusal, "value");
        k->param = cr_str(r, cr_get(r, refusal, "param"));
        k->kind = conformance_word(cr_str(r, cr_get(r, refusal, "kind")), kinds, 5);
        k->stage = conformance_word(cr_str(r, cr_get(r, refusal, "stage")), stages, 7);
        k->refusal = cr_str(r, cr_get(r, refusal, "text"));
        if (k->kind < 0 || k->stage < 0) {
            fprintf(stderr, "conformance_load: estimator %s: refusal kind or stage is no word this runner knows\n",
                    k->estimator);
            return -1;
        }
        char vk = cr_kind(r, v);
        k->number = vk == 't' ? 1.0 : ((vk == 'i' || vk == 'd') ? cr_number(r, v) : 0.0);
        k->integer = k->kind == 0 ? cr_integer(r, v) : (vk == 't' ? 1 : 0);
        k->text = k->kind == 3 ? cr_str(r, v) : NULL;
    }
    k->unknown_keyword = cr_str(r, cr_get(r, e, "unknown_keyword"));
    k->labels = cr_kind(r, cr_get(r, e, "labels")) == 't';
    k->targets = cr_integer(r, cr_get(r, e, "targets"));
    k->digest = cr_kind(r, cr_get(r, e, "digest")) == 't';
    int64_t dev = cr_get(r, e, "device"), mode = cr_get(r, e, "mode");
    if (cr_kind(r, dev) == 'o') {
        k->device_param = cr_str(r, cr_get(r, dev, "param"));
        k->device_stage = conformance_word(cr_str(r, cr_get(r, dev, "stage")), stages, 7);
        k->device_on_cpu = cr_str(r, cr_get(r, cr_get(r, dev, "on_cpu"), "text"));
        k->device_on_gpu = cr_str(r, cr_get(r, cr_get(r, dev, "on_gpu"), "text"));
    }
    if (cr_kind(r, mode) == 'o') {
        k->mode_param = cr_str(r, cr_get(r, mode, "param"));
        k->mode_stage = conformance_word(cr_str(r, cr_get(r, mode, "stage")), stages, 7);
        k->mode_on_fast = cr_str(r, cr_get(r, cr_get(r, mode, "on_fast"), "text"));
    }
    if (k->device_stage < 0 || k->mode_stage < 0) {
        fprintf(stderr, "conformance_load: estimator %s: a device / mode stage is no word this runner knows\n",
                k->estimator);
        return -1;
    }
    return 0;
}

/* Reads the F and E records (the records stay in memory: the cases' texts point into them). Returns 0, or -1 with
   the reason on stderr: no file, an unknown word, a fixture of other extents, or fewer E records than the header's
   `# count E`. */
static int conformance_load(void) {
    cr_file f;
    if (!cr_open(&f, MOJOLEARN_CASES_DEFAULT)) {
        fprintf(stderr, "conformance_load: cannot open %s (MOJOLEARN_CASES unset: run from the repository root)\n",
                getenv("MOJOLEARN_CASES") ? getenv("MOJOLEARN_CASES") : MOJOLEARN_CASES_DEFAULT);
        return -1;
    }
    int64_t cap = 0, fixtures_seen = 0;
    int rc = 0;
    cr_record *r = (cr_record *)cr_alloc(1, sizeof(cr_record));
    while (rc == 0 && cr_next(&f, r)) {
        if (r->kind == 'F') {
            rc = conformance_fixtures(r);
            fixtures_seen++;
        } else if (r->kind == 'E') {
            if (!fixtures_seen) {
                fprintf(stderr, "conformance_load: an E record before the F record\n");
                rc = -1;
                break;
            }
            if (MOJOLEARN_CONFORMANCE_COUNT == cap) {
                cap = cap ? 2 * cap : 512;
                MOJOLEARN_CONFORMANCE = (mojolearn_conformance_case *)cr_xrealloc(
                    MOJOLEARN_CONFORMANCE, (size_t)cap, sizeof(mojolearn_conformance_case));
            }
            rc = conformance_entry_case(r, &MOJOLEARN_CONFORMANCE[MOJOLEARN_CONFORMANCE_COUNT]);
            MOJOLEARN_CONFORMANCE_COUNT++;
        } else {
            cr_free(r);
            continue;
        }
        if (rc != 0) fprintf(stderr, "conformance_load: the record on case file %s line %lld\n", cr_where(&f), f.line_no);
        r = (cr_record *)cr_alloc(1, sizeof(cr_record)); /* the kept record's texts are the cases' */
    }
    free(r);
    MOJOLEARN_CONFORMANCE_HASH = f.schema_hash;
    /* lane thin3-core: a malformed record (f.bad, its line on stderr) or a header without its `# count E` line fails
       the run, as a short count does (lane w11-release-gate: a scoped copy, `# filter` in its header, may hold no E;
       its count line is still required to match) */
    if (rc == 0 && (f.bad || (cr_count(&f, 'E') <= 0 && !f.filtered) || fixtures_seen != 1 ||
                    MOJOLEARN_CONFORMANCE_COUNT != cr_count(&f, 'E'))) {
        fprintf(stderr, "conformance_load: %lld F and %d E records read, the header counts 1 and %lld%s\n",
                (long long)fixtures_seen, MOJOLEARN_CONFORMANCE_COUNT, (long long)cr_count(&f, 'E'),
                f.bad ? " (a malformed record ended the reading)" : "");
        rc = -1;
    }
    cr_close(&f);
    return rc;
}

#endif /* MOJOLEARN_CONFORMANCE_LOAD_H */

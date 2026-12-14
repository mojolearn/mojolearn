/* SPDX-License-Identifier: Apache-2.0
 *
 * glue.h -- THE GLUE LIBRARY'S INTERNAL INTERFACE (lane w120-glue-tests, 2026-12-14; docs/ADAPTERS_GLUE_TESTS.md).
 *
 * One shared library, built twice from the same sources (tools/ops/glue_build.sh): the RECORDER (built with
 * -DGLUE_RECORDER: every exported C function canonicalizes its arguments, forwards the call to the real
 * libmojolearn_core opened from $MOJOLEARN_GLUE_REAL, and appends the call with its answer to the record) and the
 * STAND-IN (the default: every exported C function canonicalizes its arguments the same way, finds the recorded call
 * with those arguments, and answers what the real library answered, computing nothing). The exported functions are
 * GENERATED from capi/mojolearn_core.h by tools/ops/gen_glue_lib.py (glue_wrappers_generated.c, written into the build
 * directory, never checked in); the few whose answer is a store (RESULT reads, frees, the error text) are written by
 * hand in glue_runtime.c. Both files include this header only.
 *
 * A generated wrapper is, for every function (the role of each parameter is the generator's table):
 *
 *     glue_call c;
 *     glue_begin(&c, "<function>", "<canonical name>", GLUE_<CLASS>);
 *     gi_*(&c, ...);                        one per input, in the header's order (the canonical arguments)
 *     int64_t rc = glue_recording() ? <the real function>(...) : glue_lookup(&c);
 *     if (glue_answered(&c, rc)) { go_*(&c, ...); }   one per output (record: read it; stand-in: write it)
 *     return glue_end(&c, rc);
 */
#ifndef MOJOLEARN_GLUE_H
#define MOJOLEARN_GLUE_H

#include "mojolearn_core.h"

#include <stddef.h>
#include <stdint.h>

/* the record's format version (docs/ADAPTERS_GLUE_TESTS.md "THE RECORD"); a stand-in refuses a record of another */
#define GLUE_RECORD_VERSION 1

/* THE CALL CLASSES: how a call is found again and what it does to the handles it names */
#define GLUE_PURE 0   /* names no handle: the same arguments always answer the same (schema reads, the column) */
#define GLUE_READ 1   /* names a state or a RESULT and changes no fit (a call, a read, a sizing ask) */
#define GLUE_MUT 2    /* changes a state's fit or settings (a fit, set_params, an import): the state's epoch moves */
#define GLUE_NEW 3    /* answers a new state (a construction, a load, a clone) */

typedef struct glue_sb {
    char *p;
    size_t n, cap;
} glue_sb;

struct glue_entry;

typedef struct glue_call {
    const char *fn;      /* the C function */
    const char *canon;   /* the canonical name (the three member entries share "member.op") */
    int cls;
    int64_t seq;         /* this process's call number (1, 2, ...) */
    glue_sb key;         /* the canonical arguments, tokens "<name>=<value>" joined by GLUE_SEP */
    glue_sb alt;         /* the same with every untyped TEXT value as a TEXTS list of one (docs: "LANGUAGE FORMS") */
    glue_sb detail;      /* the value kinds ("<name>:<kind word>"), compared by the untyped rule */
    glue_sb outs;        /* record: the answer's tokens */
    int has_alt;
    int64_t state_inst;  /* the state this call names (its first state argument), 0 none */
    struct glue_entry *entry;  /* stand-in: the recorded call found */
    const char *mismatch;      /* stand-in: why none was found (owned by the call) */
    int64_t op;          /* member.op: the operation (for the answer's form) */
    int64_t query;       /* member.op: the query field */
    int64_t classes;     /* member.op: the "__classes__" keyword's count (gi_classes) */
    int64_t steps;       /* member.op: X's steps from the flags (MOJOLEARN_X_STEPS), folded into x's token (gi_matrix) */
    int probe;           /* a call the recorder made itself (not the C runner's) */
    int64_t rc_override; /* stand-in: a short buffer refused by an output (the text buffer protocol), else 0 */
    size_t state_pos, state_len;   /* where the first state token's "@<epoch>" sits in the key */
    int asked_notices;   /* member.op: the caller set MOJOLEARN_CALL_NOTICES */
    int dsts_given;      /* member.op: the caller passed a dst (else its answer is the RESULT form) */
    uint64_t given_mask; /* bit k: the caller passed dst k (go_dst / go_dsts) */
    int64_t family;      /* member.op: the family argument (the recorder's output names) */
    int64_t function;    /* a function's call: its id (its outputs' names for a dst / RESULT form change) */
    int64_t pending;     /* stand-in: a state argument still bound to several recorded symbols (docs "twins") */
    struct glue_entry *head;   /* stand-in: the chain the entry was found in */
    /* stand-in: a construction naming unbound twins (docs "twins"): every recorded chain some assignment of them
     * matched (heads), and per chain the symbol it gave each twin (twin_syms[k * ntwins + i] for twin_handles[i]) */
    int nheads, ntwins;
    struct glue_entry **heads;
    int64_t twin_handles[8];
    int64_t *twin_syms;
} glue_call;

#define GLUE_SEP '\x1f'

/* ---- the mode ---- */
int glue_recording(void);
void *glue_real(const char *name);    /* record: the real library's entry */

/* ---- begin, find, end ---- */
void glue_begin(glue_call *c, const char *fn, const char *canon, int cls);
int64_t glue_lookup(glue_call *c);    /* stand-in: the recorded rc (2 and the mismatch text when none matches) */
int glue_answered(glue_call *c, int64_t rc);   /* the outputs are to be read (record) or written (stand-in) */
int64_t glue_end(glue_call *c, int64_t rc);

/* ---- the inputs: one canonical token each ---- */
void gi_i64(glue_call *c, const char *name, int64_t v);
void gi_f64(glue_call *c, const char *name, double v);
void gi_text(glue_call *c, const char *name, const char *s);
void gi_skip(glue_call *c, const char *name);           /* an argument the canonical form leaves out (a capacity) */
void gi_given(glue_call *c, const char *name, const void *p);   /* only whether a pointer is NULL */
void gi_state(glue_call *c, const char *name, int64_t handle);
void gi_result(glue_call *c, const char *name, int64_t handle);
void gi_bytes(glue_call *c, const char *name, const void *p, int64_t n);
void gi_i64s(glue_call *c, const char *name, const int64_t *p, int64_t n);
void gi_f64s(glue_call *c, const char *name, const double *p, int64_t n);
void gi_matrix(glue_call *c, const char *name, const void *p, int64_t rows, int64_t cols, int64_t word);
void gi_vector(glue_call *c, const char *name, const void *p, int64_t len, int64_t word);
void gi_strided(glue_call *c, const char *name, const void *descriptor);
void gi_labels(glue_call *c, const char *name, const void *p, int64_t count, int64_t dtype);
void gi_named(glue_call *c, const char *name, int64_t n, const char *const *keys, const int64_t *kinds,
              const double *numbers, const int64_t *integers, const char *const *texts, const double *const *tuples,
              const int64_t *const *handles);
void gi_block(glue_call *c, const char *name, int64_t n, const char *const *keys, const void *const *arrays,
              const int64_t *ranks, const int64_t *const *shapes, const int64_t *dtypes);
void gi_shapes(glue_call *c, const char *name, int64_t n, const char *const *keys, const int64_t *ranks,
               const int64_t *const *shapes, const int64_t *dtypes);
void gi_member_op(glue_call *c, int64_t op, int64_t flags, int64_t fit_output);
void gi_classes(glue_call *c, int64_t classes);
void gi_flags(glue_call *c, const char *name, int64_t flags);   /* a sizing ask's flags, the notice bits out */

/* ---- the outputs (record: read; stand-in: written) ---- */
void go_i64(glue_call *c, const char *name, int64_t *p);
void go_f64(glue_call *c, const char *name, double *p);
void go_words(glue_call *c, const char *name, int64_t *p, int64_t n);
void go_doubles(glue_call *c, const char *name, double *p, int64_t n);
void go_text(glue_call *c, const char *name, char *buf, int64_t cap, int64_t *length, int truncates);
void go_bytes(glue_call *c, const char *name, void *buf, int64_t cap, int64_t *length);
void go_new_state(glue_call *c, const char *name, int64_t *p);
void go_state_word(glue_call *c, const char *name, int64_t *p);   /* a handle the caller GAVE answered back */
void go_new_result(glue_call *c, const char *name, int64_t *p);
void go_dst(glue_call *c, const char *name, void *dst, int64_t rows, int64_t cols, int64_t word);
void go_dst_sized(glue_call *c, const char *name, void *dst, int64_t dst_bytes, int64_t word, const int64_t *rows,
                  const int64_t *cols, const int64_t *dtype);
void go_dsts(glue_call *c, const char *name, int64_t n, void *const *dsts, const int64_t *ranks,
             const int64_t *const *shapes, const int64_t *dtypes);

/* ---- record-mode hooks the generated wrappers call (no-ops in the stand-in) ---- */
void glue_probe_state(int64_t family, int64_t state);   /* after a new state or a mutation: the reads adapters make */
void glue_probe_attribute(const char *estimator, int64_t state, const char *attribute);
void glue_probe_param(int64_t state, const char *key);
void glue_probe_member_call(int64_t family, int64_t state, int64_t op, int64_t flags, const void *x, int64_t rows,
                            int64_t cols, int64_t x_dtype, const void *y, int64_t y_rows, int64_t y_cols,
                            int64_t y_dtype, int64_t n_keywords, const char *const *keywords, const int64_t *kinds,
                            const double *numbers, const int64_t *integers, const double *const *tuples,
                            int64_t n_arrays);
void glue_probe_function_call(int64_t function, int64_t n, const char *const *keys, const int64_t *kinds,
                              const double *numbers, const int64_t *integers, const char *const *texts,
                              const double *const *tuples, const int64_t *const *handles, int64_t n_arrays,
                              const char *const *array_keys, const int64_t *ranks, const int64_t *const *shapes,
                              const int64_t *dtypes);
int glue_probing(void);   /* inside a probe of this thread: no probe of a probe */
/* the index base the record is made in (record: injected into each named function call it forwards) */
int64_t glue_index_base(void);
void glue_base_values(int64_t *n, const char *const **keys, const int64_t **kinds, const double **numbers,
                      const int64_t **integers, const char *const **texts, const double *const **tuples,
                      const int64_t *const **handles);
void glue_new_state_hook(int64_t state);   /* record: the index base set on a state the C runner makes */
void glue_member_names(glue_call *c, int64_t state, int64_t n_dst);   /* record: a member call's output names */
void glue_first_call(void);                /* record: the prologue, once per process */
int64_t glue_n_outputs(int64_t function);  /* a function's visible output count (the size of its output words) */

#endif /* MOJOLEARN_GLUE_H */

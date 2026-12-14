/* SPDX-License-Identifier: Apache-2.0
 *
 * glue_runtime.c -- THE RECORDER AND THE STAND-IN OF THE ADAPTER GLUE TESTS (lane w120-glue-tests, 2026-12-14).
 *
 * Andrew, 2026-12-14: the adapters must not fit anything; "write GLUE CODE tests that ONLY test that things move across
 * the adapter to C layer correctly". The design, the record's format and the honest limits are in ONE place,
 * docs/ADAPTERS_GLUE_TESTS.md; this file is the code. Built twice by tools/ops/glue_build.sh with the generated
 * wrappers (tools/ops/gen_glue_lib.py -> glue_wrappers_generated.c):
 *
 *   -DGLUE_RECORDER  the RECORDER, loaded by the C runner (capi_smoke, function_smoke) in place of libmojolearn_core:
 *                    every call is canonicalized, forwarded to the real library ($MOJOLEARN_GLUE_REAL), and written
 *                    with its answer to $MOJOLEARN_GLUE_RECORD_OUT; new RESULTs are read whole once and written as a
 *                    model; a few reads the adapters make and the C runner does not are asked too (the PROBES below).
 *   (default)        the STAND-IN, loaded by an adapter's glue test in place of libmojolearn_core: every call is
 *                    canonicalized the same way and looked up in the records named by $MOJOLEARN_GLUE_RECORDS; a
 *                    found call answers the recorded status, outputs, RESULT and refusal text; a call with no
 *                    recorded twin answers 2 and the first difference in words, and the line goes to
 *                    $MOJOLEARN_GLUE_REPORT. It computes nothing, needs no GPU and no Mojo runtime.
 *
 * Threads: one mutex guards every table; it is never held across a real call. The refusal text is per thread.
 */
#define _GNU_SOURCE
#include "glue.h"

#include <dlfcn.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <pthread.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef GLUE_RECORDER
int glue_recording(void) { return 1; }
#else
int glue_recording(void) { return 0; }
#endif

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
#define LOCK() pthread_mutex_lock(&g_lock)
#define UNLOCK() pthread_mutex_unlock(&g_lock)

/* ---- small text builder --------------------------------------------------------------------------------------- */

static void sb_reserve(glue_sb *b, size_t more) {
    if (b->n + more + 1 <= b->cap) return;
    size_t cap = b->cap ? b->cap : 256;
    while (cap < b->n + more + 1) cap *= 2;
    char *p = (char *)realloc(b->p, cap);
    if (p == NULL) abort();
    b->p = p;
    b->cap = cap;
}

static void sb_raw(glue_sb *b, const char *s, size_t n) {
    sb_reserve(b, n);
    if (n) memcpy(b->p + b->n, s, n);
    b->n += n;
    b->p[b->n] = 0;
}

static void sb_str(glue_sb *b, const char *s) { sb_raw(b, s, strlen(s)); }

static void sb_add(glue_sb *b, const char *fmt, ...) {
    va_list ap, aq;
    va_start(ap, fmt);
    va_copy(aq, ap);
    int need = vsnprintf(NULL, 0, fmt, aq);
    va_end(aq);
    if (need < 0) need = 0;
    sb_reserve(b, (size_t)need);
    vsnprintf(b->p + b->n, (size_t)need + 1, fmt, ap);
    b->n += (size_t)need;
    va_end(ap);
}

static void sb_free(glue_sb *b) {
    free(b->p);
    b->p = NULL;
    b->n = b->cap = 0;
}

static const char *sb_cstr(const glue_sb *b) { return b->p ? b->p : ""; }

/* THE ESCAPE of a text inside a token (docs: "THE RECORD"): '%' and every byte below 0x21 or above 0x7e as %XX, so a
 * token holds no TAB, newline, separator or space and a line splits by TAB alone */
static void sb_esc(glue_sb *b, const char *s, size_t n) {
    static const char hex[] = "0123456789ABCDEF";
    sb_reserve(b, n * 3);
    for (size_t i = 0; i < n; ++i) {
        unsigned char ch = (unsigned char)s[i];
        if (ch == '%' || ch < 0x21 || ch > 0x7e || ch == '=' || ch == ',' || ch == ':') {
            b->p[b->n++] = '%';
            b->p[b->n++] = hex[ch >> 4];
            b->p[b->n++] = hex[ch & 15];
        } else {
            b->p[b->n++] = (char)ch;
        }
    }
    b->p[b->n] = 0;
}

static int hexval(int ch) {
    if (ch >= '0' && ch <= '9') return ch - '0';
    if (ch >= 'a' && ch <= 'f') return ch - 'a' + 10;
    if (ch >= 'A' && ch <= 'F') return ch - 'A' + 10;
    return -1;
}

/* the inverse of sb_esc into a fresh buffer (*n its bytes; a NUL after them) */
static char *unesc(const char *s, size_t len, size_t *n) {
    char *out = (char *)malloc(len + 1);
    if (out == NULL) abort();
    size_t k = 0;
    for (size_t i = 0; i < len; ++i) {
        if (s[i] == '%' && i + 2 < len && hexval(s[i + 1]) >= 0 && hexval(s[i + 2]) >= 0) {
            out[k++] = (char)(hexval(s[i + 1]) * 16 + hexval(s[i + 2]));
            i += 2;
        } else {
            out[k++] = s[i];
        }
    }
    out[k] = 0;
    if (n) *n = k;
    return out;
}

static void sb_hex(glue_sb *b, const void *p, size_t n) {
    static const char hex[] = "0123456789abcdef";
    const unsigned char *q = (const unsigned char *)p;
    sb_reserve(b, 2 * n);
    for (size_t i = 0; i < n; ++i) {
        b->p[b->n++] = hex[q[i] >> 4];
        b->p[b->n++] = hex[q[i] & 15];
    }
    b->p[b->n] = 0;
}

/* hex digits into bytes (out sized by the caller: len / 2) */
static void unhex(const char *s, size_t len, unsigned char *out) {
    for (size_t i = 0; i + 1 < len; i += 2) out[i / 2] = (unsigned char)(hexval(s[i]) * 16 + hexval(s[i + 1]));
}

/* FNV-1a, 64 bits: the canonical bytes of an input array are compared by it (docs: "what equal means") */
typedef struct {
    uint64_t h;
} fnv;
static void fnv_init(fnv *f) { f->h = 0xcbf29ce484222325ULL; }
static void fnv_add(fnv *f, const void *p, size_t n) {
    const unsigned char *q = (const unsigned char *)p;
    for (size_t i = 0; i < n; ++i) f->h = (f->h ^ q[i]) * 0x100000001b3ULL;
}

/* a double as its canonical text: a whole number in int64's range as its digits, a NaN with its bits (Python's None
 * travels as a NaN of its own bits), else %.17g (exact round trip) */
static void sb_num(glue_sb *b, double v) {
    if (v != v) {
        uint64_t bits;
        memcpy(&bits, &v, 8);
        sb_add(b, "nan%016" PRIx64, bits);
    } else if (v == floor(v) && fabs(v) < 9.2e18) {
        if (v == 0 && signbit(v)) {
            sb_str(b, "-0");
        } else {
            sb_add(b, "%" PRId64, (int64_t)v);
        }
    } else {
        sb_add(b, "%.17g", v);
    }
}

/* ---- the environment --------------------------------------------------------------------------------------------- */

static int g_inited = 0;
static int64_t g_seq = 0;
static int64_t g_sym_base = 1000000000LL;   /* the recorder's first state symbol: $MOJOLEARN_GLUE_SYMBOL_BASE */
static int64_t g_sym_next = 0;
static int64_t g_res_next = 0;
static int64_t g_index_base = 0;              /* $MOJOLEARN_GLUE_INDEX_BASE */
static FILE *g_out = NULL;                    /* record */
static FILE *g_report = NULL;                 /* stand-in */
static void *g_real = NULL;
static int64_t g_mismatches = 0, g_served = 0;

static void load_records(void);

static void glue_init_locked(void) {
    if (g_inited) return;
    g_inited = 1;
    const char *v = getenv("MOJOLEARN_GLUE_INDEX_BASE");
    if (v != NULL && *v) g_index_base = strtoll(v, NULL, 10);
#ifdef GLUE_RECORDER
    v = getenv("MOJOLEARN_GLUE_SYMBOL_BASE");
    if (v != NULL && *v) g_sym_base = strtoll(v, NULL, 10);
    const char *real = getenv("MOJOLEARN_GLUE_REAL");
    if (real == NULL || !*real) {
        fprintf(stderr, "glue recorder: MOJOLEARN_GLUE_REAL names no library (the real libmojolearn_core)\n");
        abort();
    }
    int flags = RTLD_NOW | RTLD_LOCAL;
#ifdef RTLD_DEEPBIND
    flags |= RTLD_DEEPBIND;   /* the real library's own calls of its exports stay inside it */
#endif
    g_real = dlopen(real, flags);
    if (g_real == NULL) {
        fprintf(stderr, "glue recorder: cannot open %s: %s\n", real, dlerror());
        abort();
    }
    const char *out = getenv("MOJOLEARN_GLUE_RECORD_OUT");
    if (out == NULL || !*out) {
        fprintf(stderr, "glue recorder: MOJOLEARN_GLUE_RECORD_OUT names no file\n");
        abort();
    }
    g_out = fopen(out, "w");
    if (g_out == NULL) {
        fprintf(stderr, "glue recorder: cannot write %s: %s\n", out, strerror(errno));
        abort();
    }
    fprintf(g_out, "mojolearn-glue-record\t%d\tabi\t%d\tschema\t%lld\tbase\t%lld\tsymbols\t%lld\n",
            GLUE_RECORD_VERSION, MOJOLEARN_CORE_ABI_VERSION, (long long)MOJOLEARN_SCHEMA_HASH, (long long)g_index_base,
            (long long)g_sym_base);
    g_sym_next = g_sym_base;
    g_res_next = g_sym_base;
#else
    const char *rep = getenv("MOJOLEARN_GLUE_REPORT");
    if (rep != NULL && *rep) g_report = fopen(rep, "a");
    load_records();
#endif
}

static void glue_init(void) {
    LOCK();
    glue_init_locked();
    UNLOCK();
}

void *glue_real(const char *name) {
    glue_init();
    if (g_real == NULL) return NULL;
    void *f = dlsym(g_real, name);
    if (f == NULL) {
        fprintf(stderr, "glue recorder: the real library has no %s\n", name);
        abort();
    }
    return f;
}

int64_t glue_index_base(void) {
    glue_init();
    return g_index_base;
}

/* ---- the thread's refusal text ------------------------------------------------------------------------------------ */

static __thread char *t_err = NULL;
static __thread size_t t_err_len = 0;
static __thread int64_t t_err_model = 0;   /* stand-in: the recorded last_error_result model of that refusal */
static __thread int t_probe = 0;

int glue_probing(void) { return t_probe; }

static void set_error(const char *text, size_t n, int64_t model) {
    free(t_err);
    t_err = (char *)malloc(n + 1);
    if (t_err == NULL) abort();
    memcpy(t_err, text, n);
    t_err[n] = 0;
    t_err_len = n;
    t_err_model = model;
}

static int64_t refuse(int64_t rc, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    char buf[2048];
    vsnprintf(buf, sizeof buf, fmt, ap);
    va_end(ap);
    set_error(buf, strlen(buf), 0);
    return rc;
}

/* ---- the handle tables ------------------------------------------------------------------------------------------ */

/* an open-addressing map int64 -> pointer (keys never 0) */
typedef struct {
    int64_t *k;
    void **v;
    size_t cap, n;
} imap;

static size_t ihash(int64_t k) {
    uint64_t x = (uint64_t)k * 0x9e3779b97f4a7c15ULL;
    return (size_t)(x ^ (x >> 29));
}

static void imap_put(imap *m, int64_t k, void *v);

static void imap_grow(imap *m) {
    imap old = *m;
    m->cap = old.cap ? old.cap * 2 : 1024;
    m->k = (int64_t *)calloc(m->cap, sizeof(int64_t));
    m->v = (void **)calloc(m->cap, sizeof(void *));
    if (m->k == NULL || m->v == NULL) abort();
    m->n = 0;
    for (size_t i = 0; i < old.cap; ++i) {
        if (old.k[i] != 0) imap_put(m, old.k[i], old.v[i]);
    }
    free(old.k);
    free(old.v);
}

static void imap_put(imap *m, int64_t k, void *v) {
    if ((m->n + 1) * 2 > m->cap) imap_grow(m);
    size_t i = ihash(k) & (m->cap - 1);
    while (m->k[i] != 0 && m->k[i] != k) i = (i + 1) & (m->cap - 1);
    if (m->k[i] == 0) m->n++;
    m->k[i] = k;
    m->v[i] = v;
}

static void *imap_get(const imap *m, int64_t k) {
    if (m->cap == 0 || k == 0) return NULL;
    size_t i = ihash(k) & (m->cap - 1);
    while (m->k[i] != 0) {
        if (m->k[i] == k) return m->v[i];
        i = (i + 1) & (m->cap - 1);
    }
    return NULL;
}

/* A STATE INSTANCE. Record: the C runner's real handle -> its symbol. Stand-in: the handle the stand-in gave the
 * adapter -> the symbol it answers for. Each instance keeps its symbol's EPOCH (how many distinct mutations it has
 * had: docs "epochs") and the canonical key of its last mutation (a repeat of it does not move the epoch). */
typedef struct {
    int64_t handle;
    int64_t sym;
    int64_t epoch;
    char *last_mut;
    int live;
    int owned;      /* stand-in: handed to the adapter as a NEW state (a free is owed) */
    int64_t family;
    /* stand-in: TWINS. A construction the C runner made several times with the same arguments answered several
     * symbols, whose later calls differ (each case fits its own data). The adapter's state is bound to the one whose
     * record holds the adapter's next call on it: until then `cands` lists the unbound twins, and the state's token is
     * the placeholder "S#<handle>" */
    int64_t *cands;
    int ncands;
    /* stand-in: a state made by a construction whose state arguments were unbound twins (VotingClassifier of two fresh
     * states): per candidate link_sym[j] the symbols ITS recorded construction gave those arguments (link_vals[j *
     * nlink_args + i] for the state link_handles[i]); binding this state binds them (bind_links) */
    int nlinks, nlink_args;
    int64_t *link_sym, *link_vals;
    int64_t link_handles[8];
    /* stand-in: a construction made AGAIN after every twin of it was taken (the glue test's typed replay of a case the
     * dynamic replay made already): its candidates are every symbol of the chain, taken or not, and it is bound like a
     * twin to the one whose record holds its next call (an alias: a state of its own, its own epoch) */
    int alias;
} sinst;

static imap g_states;      /* handle -> sinst */
static imap g_sym_first;   /* stand-in: symbol -> its first instance (the handle that IS the symbol) */
static imap g_ref_freed;   /* stand-in: symbols the C reference freed (a leak is counted only for those) */
static imap g_sym_known;   /* stand-in: every state symbol the records answer somewhere */
static imap g_sym_bound;   /* stand-in: the twins already bound to an adapter's state */
static int64_t g_alias_next = 4000000000000LL;
static int64_t g_live_owned = 0;

static sinst *sinst_new(int64_t handle, int64_t sym) {
    sinst *s = (sinst *)calloc(1, sizeof(sinst));
    if (s == NULL) abort();
    s->handle = handle;
    s->sym = sym;
    s->live = 1;
    imap_put(&g_states, handle, s);
    return s;
}

/* record: the symbol of a real handle the C runner passes (a handle never seen: minted now, its first appearance) */
static sinst *rec_state(int64_t handle) {
    sinst *s = (sinst *)imap_get(&g_states, handle);
    if (s == NULL || !s->live) {
        s = sinst_new(handle, ++g_sym_next);
    }
    return s;
}

/* stand-in: the instance of a handle the adapter passes; a handle equal to a recorded symbol with no instance yet (a
 * handle the adapter read out of a RESULT field) gets its instance now */
static sinst *rep_state(int64_t handle) {
    sinst *s = (sinst *)imap_get(&g_states, handle);
    if (s != NULL) return s;
    if (handle >= 4000000000000LL || imap_get(&g_sym_known, handle) == NULL) return NULL;   /* never answered */
    s = sinst_new(handle, handle);
    if (imap_get(&g_sym_first, handle) == NULL) imap_put(&g_sym_first, handle, s);
    return s;
}

/* stand-in: a NEW state answered as `sym`: its first instance is the symbol itself, a second one an alias */
static sinst *rep_new_state(int64_t sym) {
    sinst *first = (sinst *)imap_get(&g_sym_first, sym);
    sinst *s;
    if (first == NULL) {
        s = sinst_new(sym, sym);
        imap_put(&g_sym_first, sym, s);
    } else if (!first->live && !first->owned) {
        s = first;   /* never handed out (made from a RESULT field and dropped): reuse */
        s->live = 1;
    } else {
        s = sinst_new(++g_alias_next, sym);
    }
    s->epoch = 0;
    free(s->last_mut);
    s->last_mut = NULL;
    s->owned = 1;
    s->live = 1;
    g_live_owned++;
    return s;
}

/* A RESULT MODEL: the fields of one RESULT as the real library answered them, read whole once when it was minted.
 * Record: the real handle -> its model symbol. Stand-in: a RESULT instance (one per answer; the handle the adapter
 * holds) -> its model. */
typedef struct {
    char *name;
    int64_t dtype, rank, ext[8], zero_width, unit;
    unsigned char *data;
    int64_t nbytes;
} rfield;

typedef struct {
    int64_t sym;
    int nf;
    rfield *f;
    int64_t npub;     /* the public fields come first, then the '@' form fields, then the notices' two fields */
    int64_t nlisted;  /* the public and form fields (the ones mojolearn_result_read lists) */
    int64_t form[4];  /* mojolearn_result_form's words as recorded */
} rmodel;

typedef struct {
    int64_t handle;
    rmodel *m;
    int live;
    int owned;
} rinst;

static imap g_models;     /* model symbol -> rmodel */
static imap g_results;    /* handle -> rinst (record: the real handle; stand-in: the instance id) */
static int64_t g_rinst_next = 5000000000000LL;
static int64_t g_live_results = 0;

/* ---- elements ------------------------------------------------------------------------------------------------------ */

static int64_t esize(int64_t dt) {
    switch (dt) {
        case MOJOLEARN_DTYPE_F32: case MOJOLEARN_DTYPE_I32: case MOJOLEARN_DTYPE_U32: case MOJOLEARN_DTYPE_BOOL32:
            return 4;
        case MOJOLEARN_DTYPE_F64: case MOJOLEARN_DTYPE_I64: case MOJOLEARN_DTYPE_U64: case MOJOLEARN_DTYPE_C64:
        case MOJOLEARN_DTYPE_ESTIMATOR: case MOJOLEARN_DTYPE_DATETIME_NS: case MOJOLEARN_DTYPE_DATETIME:
        case MOJOLEARN_DTYPE_DATETIME_F64: case MOJOLEARN_DTYPE_TIMEDELTA:
            return 8;
        case MOJOLEARN_DTYPE_U8: case MOJOLEARN_DTYPE_TEXT: case MOJOLEARN_DTYPE_I8: case MOJOLEARN_DTYPE_BOOL:
            return 1;
        case MOJOLEARN_DTYPE_F16: case MOJOLEARN_DTYPE_BF16: case MOJOLEARN_DTYPE_I16: case MOJOLEARN_DTYPE_U16:
            return 2;
        case MOJOLEARN_DTYPE_C128:
            return 16;
        default:
            return 0;
    }
}

static const char *dtname(int64_t dt) {
    static const char *names[] = {"f32", "f64", "i32", "i64", "u8", "text", "f16", "bf16", "dt8", "u32", "i8", "c64",
                                  "c128", "estimator", "none", "datetime_ns", "bool", "i16", "u16", "u64", "datetime",
                                  "datetime_f64", "bool32", "timedelta"};
    if (dt >= 0 && dt < (int64_t)(sizeof names / sizeof names[0])) return names[dt];
    return "dtype?";
}

static int is_int_dt(int64_t dt) {
    return dt == MOJOLEARN_DTYPE_I32 || dt == MOJOLEARN_DTYPE_I64 || dt == MOJOLEARN_DTYPE_U8 || dt == MOJOLEARN_DTYPE_U32
        || dt == MOJOLEARN_DTYPE_I8 || dt == MOJOLEARN_DTYPE_BOOL || dt == MOJOLEARN_DTYPE_I16 || dt == MOJOLEARN_DTYPE_U16
        || dt == MOJOLEARN_DTYPE_U64 || dt == MOJOLEARN_DTYPE_BOOL32 || dt == MOJOLEARN_DTYPE_ESTIMATOR
        || dt == MOJOLEARN_DTYPE_DATETIME_NS || dt == MOJOLEARN_DTYPE_DATETIME || dt == MOJOLEARN_DTYPE_TIMEDELTA;
}

static double half_to_double(uint16_t h) {
    int s = h >> 15, e = (h >> 10) & 31, m = h & 1023;
    double v;
    if (e == 0) v = ldexp((double)m, -24);
    else if (e == 31) v = m ? NAN : INFINITY;
    else v = ldexp((double)(m | 1024), e - 25);
    return s ? -v : v;
}

static double elem_d(const unsigned char *p, int64_t dt) {
    switch (dt) {
        case MOJOLEARN_DTYPE_F32: { float f; memcpy(&f, p, 4); return f; }
        case MOJOLEARN_DTYPE_F64: case MOJOLEARN_DTYPE_DATETIME_F64: { double d; memcpy(&d, p, 8); return d; }
        case MOJOLEARN_DTYPE_I32: case MOJOLEARN_DTYPE_BOOL32: { int32_t v; memcpy(&v, p, 4); return v; }
        case MOJOLEARN_DTYPE_U32: { uint32_t v; memcpy(&v, p, 4); return v; }
        case MOJOLEARN_DTYPE_I16: { int16_t v; memcpy(&v, p, 2); return v; }
        case MOJOLEARN_DTYPE_U16: { uint16_t v; memcpy(&v, p, 2); return v; }
        case MOJOLEARN_DTYPE_I8: return (double)(int8_t)p[0];
        case MOJOLEARN_DTYPE_U8: case MOJOLEARN_DTYPE_BOOL: return p[0];
        case MOJOLEARN_DTYPE_U64: { uint64_t v; memcpy(&v, p, 8); return (double)v; }
        case MOJOLEARN_DTYPE_F16: { uint16_t h; memcpy(&h, p, 2); return half_to_double(h); }
        case MOJOLEARN_DTYPE_BF16: { uint16_t h; memcpy(&h, p, 2); uint32_t w = (uint32_t)h << 16; float f;
                                     memcpy(&f, &w, 4); return f; }
        default: { int64_t v; memcpy(&v, p, 8); return (double)v; }
    }
}

static int64_t elem_i(const unsigned char *p, int64_t dt) {
    switch (dt) {
        case MOJOLEARN_DTYPE_I64: case MOJOLEARN_DTYPE_ESTIMATOR: case MOJOLEARN_DTYPE_DATETIME_NS:
        case MOJOLEARN_DTYPE_DATETIME: case MOJOLEARN_DTYPE_TIMEDELTA: case MOJOLEARN_DTYPE_U64: {
            int64_t v; memcpy(&v, p, 8); return v; }
        default: {
            double d = elem_d(p, dt);
            return (d == d && fabs(d) < 9.2e18) ? (int64_t)d : 0;
        }
    }
}

/* one value written into an element of dt (the stand-in's dtype conversions of an answer) */
static void put_elem(unsigned char *p, int64_t dt, double d, int64_t i, int exact) {
    switch (dt) {
        case MOJOLEARN_DTYPE_F32: { float f = (float)d; memcpy(p, &f, 4); break; }
        case MOJOLEARN_DTYPE_F64: case MOJOLEARN_DTYPE_DATETIME_F64: memcpy(p, &d, 8); break;
        case MOJOLEARN_DTYPE_I32: case MOJOLEARN_DTYPE_BOOL32: { int32_t v = exact ? (int32_t)i : (int32_t)d;
                                                                memcpy(p, &v, 4); break; }
        case MOJOLEARN_DTYPE_U32: { uint32_t v = exact ? (uint32_t)i : (uint32_t)d; memcpy(p, &v, 4); break; }
        case MOJOLEARN_DTYPE_I16: { int16_t v = exact ? (int16_t)i : (int16_t)d; memcpy(p, &v, 2); break; }
        case MOJOLEARN_DTYPE_U16: { uint16_t v = exact ? (uint16_t)i : (uint16_t)d; memcpy(p, &v, 2); break; }
        case MOJOLEARN_DTYPE_I8: p[0] = (unsigned char)(int8_t)(exact ? i : (int64_t)d); break;
        case MOJOLEARN_DTYPE_U8: case MOJOLEARN_DTYPE_BOOL: p[0] = (unsigned char)(exact ? i : (int64_t)d); break;
        default: { int64_t v = exact ? i : (int64_t)d; memcpy(p, &v, 8); break; }
    }
}

static void swap_bytes(unsigned char *p, int64_t n) {
    for (int64_t a = 0, b = n - 1; a < b; ++a, --b) {
        unsigned char t = p[a];
        p[a] = p[b];
        p[b] = t;
    }
}

static int64_t count_of(int rank, const int64_t *ext) {
    int64_t n = 1;
    for (int a = 0; a < rank; ++a) n *= ext[a] > 0 ? ext[a] : 0;
    return n;
}

/* the bytes of `count` NUL-ended texts back to back at p */
static int64_t texts_bytes(const char *p, int64_t count) {
    if (p == NULL) return 0;
    int64_t at = 0;
    for (int64_t i = 0; i < count; ++i) at += (int64_t)strlen(p + at) + 1;
    return at;
}

/* ---- the canonical form of an array: "<dtype>[e0,e1,..]#<fnv of the C-order bytes>~<the first values>" -------- */

static void canon_elems(glue_sb *b, int64_t dt, int rank, const int64_t *ext, const unsigned char *bytes,
                        int64_t nbytes, const char *more) {
    sb_add(b, "%s[", dtname(dt));
    for (int a = 0; a < rank; ++a) sb_add(b, a ? ",%" PRId64 : "%" PRId64, ext[a]);
    fnv f;
    fnv_init(&f);
    if (bytes != NULL && nbytes > 0) fnv_add(&f, bytes, (size_t)nbytes);
    sb_add(b, "]#%016" PRIx64, f.h);
    if (more != NULL && *more) sb_str(b, more);
    /* the first values, for the words of a difference */
    sb_str(b, "~");
    if (dt == MOJOLEARN_DTYPE_TEXT) {
        int64_t n = nbytes < 24 ? nbytes : 24;
        sb_esc(b, (const char *)bytes, bytes ? (size_t)n : 0);
    } else {
        int64_t es = esize(dt);
        int64_t count = es ? nbytes / es : 0;
        for (int64_t i = 0; i < count && i < 3; ++i) {
            if (i) sb_str(b, ";");
            if (dt == MOJOLEARN_DTYPE_C64 || dt == MOJOLEARN_DTYPE_C128) {
                int64_t ps = es / 2;
                int64_t pdt = dt == MOJOLEARN_DTYPE_C64 ? MOJOLEARN_DTYPE_F32 : MOJOLEARN_DTYPE_F64;
                sb_num(b, elem_d(bytes + i * es, pdt));
                sb_str(b, "+");
                sb_num(b, elem_d(bytes + i * es + ps, pdt));
                sb_str(b, "j");
            } else if (is_int_dt(dt)) {
                sb_add(b, "%" PRId64, elem_i(bytes + i * es, dt));
            } else {
                sb_num(b, elem_d(bytes + i * es, dt));
            }
        }
    }
}

/* the C-order bytes of a strided descriptor (byte order made native, two planes interleaved); *n their count.
 * Returns NULL for a NULL descriptor or one this form cannot read (its words then go into the token as given). */
static unsigned char *strided_bytes(const mojolearn_strided *d, int64_t *n, int64_t *ext_out, int *rank_out) {
    int rank = (int)d->rank;
    if (rank < 0 || rank > 8) return NULL;
    int64_t ext[8] = {d->extent0, d->extent1, d->extent2, d->extent3, d->extent4, d->extent5, d->extent6, d->extent7};
    int64_t st[8] = {d->stride0, d->stride1, d->stride2, d->stride3, d->stride4, d->stride5, d->stride6, d->stride7};
    int64_t es = esize(d->dtype);
    for (int a = 0; a < 8; ++a) ext_out[a] = a < rank ? ext[a] : 0;
    *rank_out = rank;
    int64_t count = count_of(rank, ext);
    *n = count * es;
    unsigned char *out = (unsigned char *)malloc((size_t)(*n > 0 ? *n : 1));
    if (out == NULL) abort();
    if (count == 0 || es == 0 || d->data == NULL) return out;
    int planes = (d->flags & MOJOLEARN_STRIDED_IMAG_PLANE) && (d->dtype == MOJOLEARN_DTYPE_C64 || d->dtype == MOJOLEARN_DTYPE_C128);
    int64_t part = planes ? es / 2 : es;
    int64_t idx[8] = {0};
    for (int64_t i = 0; i < count; ++i) {
        int64_t off = 0;
        for (int a = 0; a < rank; ++a) off += idx[a] * st[a];
        unsigned char *dst = out + i * es;
        if (planes) {
            memcpy(dst, (const unsigned char *)d->data + off, (size_t)part);
            if (d->count != 0) {
                memcpy(dst + part, (const unsigned char *)(intptr_t)d->count + off, (size_t)part);
            } else {
                memset(dst + part, 0, (size_t)part);
            }
            if (d->flags & MOJOLEARN_STRIDED_SWAP) {
                swap_bytes(dst, part);
                swap_bytes(dst + part, part);
            }
        } else {
            memcpy(dst, (const unsigned char *)d->data + off, (size_t)es);
            if (d->flags & MOJOLEARN_STRIDED_SWAP) {
                if (d->dtype == MOJOLEARN_DTYPE_C64 || d->dtype == MOJOLEARN_DTYPE_C128) {
                    swap_bytes(dst, es / 2);
                    swap_bytes(dst + es / 2, es / 2);
                } else {
                    swap_bytes(dst, es);
                }
            }
        }
        for (int a = rank - 1; a >= 0; --a) {
            if (++idx[a] < ext[a]) break;
            idx[a] = 0;
        }
    }
    return out;
}

static void canon_strided(glue_sb *b, const mojolearn_strided *d) {
    if (d == NULL) {
        sb_str(b, "null");
        return;
    }
    int64_t n = 0, ext[8];
    int rank = 0;
    unsigned char *bytes = strided_bytes(d, &n, ext, &rank);
    if (bytes == NULL) {
        sb_add(b, "strided?rank%" PRId64, d->rank);
        return;
    }
    glue_sb more = {0};
    /* (audit w120a: DATETIME_F64 is ticks of `unit` x `count` too, mojolearn_core.h; its unit was left out, so an
     * adapter's seconds and the C runner's nanoseconds of equal bytes were one token) */
    if (d->dtype == MOJOLEARN_DTYPE_DATETIME || d->dtype == MOJOLEARN_DTYPE_TIMEDELTA
        || d->dtype == MOJOLEARN_DTYPE_DATETIME_F64) {
        int64_t mult = (d->flags & MOJOLEARN_STRIDED_IMAG_PLANE) ? 1 : (d->count > 1 ? d->count : 1);
        sb_add(&more, "+u%" PRId64 "x%" PRId64, d->unit, mult);
    }
    if (d->flags & MOJOLEARN_STRIDED_INT_NA) sb_str(&more, "+na");
    if (d->flags & MOJOLEARN_STRIDED_EPOCH_RATA_DIE) sb_str(&more, "+ratadie");
    canon_elems(b, d->dtype, rank, ext, bytes, n, sb_cstr(&more));
    sb_free(&more);
    free(bytes);
}

/* a dense row-major (or column-major, word bit 256) block of rank `rank` */
static void canon_dense(glue_sb *b, const void *p, int64_t dt, int rank, const int64_t *ext, int column) {
    int64_t es = esize(dt);
    if (dt == MOJOLEARN_DTYPE_TEXT) {
        int64_t count = rank ? ext[0] : 1;
        int64_t e1[1] = {count};
        canon_elems(b, dt, 1, e1, (const unsigned char *)p, texts_bytes((const char *)p, count), "");
        return;
    }
    int64_t count = count_of(rank, ext);
    if (p == NULL && count > 0) {
        sb_str(b, "null");
        return;
    }
    if (!column || rank < 2 || count == 0) {
        canon_elems(b, dt, rank, ext, (const unsigned char *)p, count * es, "");
        return;
    }
    /* column-major: element (i0, i1, ...) at i0 + i1 * e0 + ...; gathered into C order */
    unsigned char *out = (unsigned char *)malloc((size_t)(count * es));
    if (out == NULL) abort();
    int64_t idx[8] = {0};
    for (int64_t i = 0; i < count; ++i) {
        int64_t at = 0, mul = 1;
        for (int a = 0; a < rank; ++a) {
            at += idx[a] * mul;
            mul *= ext[a];
        }
        memcpy(out + i * es, (const unsigned char *)p + at * es, (size_t)es);
        for (int a = rank - 1; a >= 0; --a) {
            if (++idx[a] < ext[a]) break;
            idx[a] = 0;
        }
    }
    canon_elems(b, dt, rank, ext, out, count * es, "");
    free(out);
}

/* the int64 values of n index words of dtype idt (an index part of a sparse matrix), less `shift` */
static void index_values(glue_sb *b, const void *p, int64_t idt, int64_t n, int64_t shift, int strided_part) {
    fnv f;
    fnv_init(&f);
    unsigned char *own = NULL;
    const unsigned char *q = (const unsigned char *)p;
    int64_t es = esize(idt);
    if (strided_part && p != NULL) {
        const mojolearn_strided *d = (const mojolearn_strided *)p;
        int64_t ext[8], nb;
        int rank;
        own = strided_bytes(d, &nb, ext, &rank);
        q = own;
        idt = d->dtype;
        es = esize(idt);
        n = es ? nb / es : 0;
    }
    for (int64_t i = 0; q != NULL && es > 0 && i < n; ++i) {
        int64_t v = elem_i(q + i * es, idt) - shift;
        fnv_add(&f, &v, 8);
    }
    sb_add(b, "%" PRId64 "#%016" PRIx64, n, f.h);
    free(own);
}

static void canon_sparse(glue_sb *b, const mojolearn_sparse *s) {
    if (s == NULL) {
        sb_str(b, "null");
        return;
    }
    static const char *layouts[] = {"?", "csr", "csc", "coo"};
    int64_t lay = s->layout >= 1 && s->layout <= 3 ? s->layout : 0;
    int strided = (s->flags & MOJOLEARN_SPARSE_STRIDED_PARTS) != 0;
    int64_t shift = (s->flags & MOJOLEARN_SPARSE_ONE_BASED) ? 1 : 0;
    int64_t major = lay == 2 ? s->cols : s->rows;
    int64_t nptr = lay == 3 ? s->nnz : major + 1;
    sb_add(b, "%s[%" PRId64 ",%" PRId64 "]nnz%" PRId64, layouts[lay], s->rows, s->cols, s->nnz);
    if (s->flags & MOJOLEARN_SPARSE_CANONICAL) sb_str(b, "+canonical");
    if (s->flags & MOJOLEARN_SPARSE_DENSIFY) sb_add(b, "+densify%" PRId64, s->reserved);
    sb_str(b, "/data:");
    if (s->data == NULL) {
        sb_str(b, "pattern");
    } else if (strided) {
        canon_strided(b, (const mojolearn_strided *)s->data);
    } else {
        int64_t e1[1] = {s->nnz};
        canon_dense(b, s->data, s->data_dtype, 1, e1, 0);
    }
    sb_str(b, "/indices:");
    index_values(b, s->indices, s->index_dtype, s->nnz, shift, strided);
    sb_str(b, "/pointers:");
    /* a CSR / CSC pointer is an offset: a one-based caller's offsets count from 1 too */
    index_values(b, s->pointers, s->pointer_dtype, nptr, shift, strided);
}

static void canon_table(glue_sb *b, const mojolearn_table *t, int depth);

static void canon_piece(glue_sb *b, const mojolearn_column *c, int depth) {
    sb_add(b, "{k%" PRId64 ",f%" PRId64 ",r%" PRId64 ",fl%" PRId64 ":", c->kind, c->feature, c->rows, c->flags);
    switch (c->kind) {
        case MOJOLEARN_COLUMN_NUMBERS:
            canon_strided(b, (const mojolearn_strided *)c->data);
            break;
        case MOJOLEARN_COLUMN_CELLS: {
            fnv f;
            fnv_init(&f);
            if (c->data) fnv_add(&f, c->data, (size_t)c->rows);
            if (c->aux) fnv_add(&f, c->aux, (size_t)(8 * c->rows));
            if (c->offsets && c->text) {
                int64_t base = c->offsets[0];
                for (int64_t r = 0; r <= c->rows; ++r) {
                    int64_t o = c->offsets[r] - base;
                    fnv_add(&f, &o, 8);
                }
                fnv_add(&f, (const char *)c->text + base, (size_t)(c->offsets[c->rows] - base));
            }
            sb_add(b, "cells#%016" PRIx64, f.h);
            break;
        }
        case MOJOLEARN_COLUMN_FIXED_TEXT: {
            fnv f;
            fnv_init(&f);
            for (int64_t r = 0; c->data && r < c->rows; ++r) {
                fnv_add(&f, (const unsigned char *)c->data + r * c->stride, (size_t)c->itemsize);
            }
            sb_add(b, "fixed%" PRId64 "#%016" PRIx64, c->itemsize, f.h);
            break;
        }
        case MOJOLEARN_COLUMN_ARROW: {
            /* the Arrow C data interface: ArrowSchema's first word is its format text; ArrowArray's first three
             * words are length, null_count, offset. The buffers are not compared (docs: limits). */
            const char *format = c->aux ? *(const char *const *)c->aux : NULL;
            const int64_t *arr = (const int64_t *)c->data;
            sb_str(b, "arrow:");
            sb_esc(b, format ? format : "", format ? strlen(format) : 0);
            if (arr) sb_add(b, ":%" PRId64 ":%" PRId64 ":%" PRId64, arr[0], arr[1], arr[2]);
            break;
        }
        case MOJOLEARN_COLUMN_CODES: {
            canon_strided(b, (const mojolearn_strided *)c->data);
            sb_add(b, ":%" PRId64 "pieces", c->count);
            const mojolearn_column *sub = (const mojolearn_column *)c->aux;
            for (int64_t i = 0; sub && depth < 4 && i < c->count; ++i) canon_piece(b, &sub[i], depth + 1);
            break;
        }
        default:
            sb_str(b, "?");
    }
    sb_str(b, "}");
}

static void canon_table(glue_sb *b, const mojolearn_table *t, int depth) {
    if (t == NULL) {
        sb_str(b, "null");
        return;
    }
    sb_add(b, "table[%" PRId64 ",%" PRId64 "]", t->rows, t->cols);
    for (int64_t i = 0; i < t->n_pieces; ++i) canon_piece(b, &t->pieces[i], depth);
}

static void canon_device(glue_sb *b, const mojolearn_device_array *d) {
    if (d == NULL) {
        sb_str(b, "null");
        return;
    }
    int64_t ext[8] = {d->extent0, d->extent1, d->extent2, d->extent3, d->extent4, d->extent5, d->extent6, d->extent7};
    sb_add(b, "device:%s[", dtname(d->dtype));
    for (int a = 0; a < d->rank && a < 8; ++a) sb_add(b, a ? ",%" PRId64 : "%" PRId64, ext[a]);
    sb_add(b, "]v%" PRId64 "o%" PRId64, d->vendor, d->ordinal);
}

/* THE FLAG BITS OF A DTYPE WORD that are a FORM, not a value (layout and descriptor kinds): left out of the token, the
 * array read in its form. The others (ARRAY_INOUT, LAYOUT_Y_MATRIX, TEXT_OBJECTS / FIXED, ...) stay in it. */
#define FORM_BITS (MOJOLEARN_LAYOUT_COLUMN_MAJOR | MOJOLEARN_LAYOUT_STRIDED | MOJOLEARN_LAYOUT_SPARSE | MOJOLEARN_X_TABLE \
                   | MOJOLEARN_LAYOUT_DEVICE)

/* an array argument given with its dtype word, rank and extents (dense) */
static void canon_array(glue_sb *b, const void *p, int64_t word, int rank, const int64_t *ext) {
    if (word < 0) {
        sb_add(b, "word%" PRId64, word);
        return;
    }
    int64_t other = word & ~(int64_t)(255 | FORM_BITS);
    if (word & MOJOLEARN_X_TABLE) canon_table(b, (const mojolearn_table *)p, 0);
    else if (word & MOJOLEARN_LAYOUT_SPARSE) canon_sparse(b, (const mojolearn_sparse *)p);
    else if (word & MOJOLEARN_LAYOUT_STRIDED) canon_strided(b, (const mojolearn_strided *)p);
    else if (word & MOJOLEARN_LAYOUT_DEVICE) canon_device(b, (const mojolearn_device_array *)p);
    else canon_dense(b, p, word & 255, rank, ext, (word & MOJOLEARN_LAYOUT_COLUMN_MAJOR) != 0);
    if (other) sb_add(b, "+bits%" PRId64, other);
}

/* ---- the canonical arguments of one call --------------------------------------------------------------------------- */

/* "<name>=" into the key and the alt key */
static void kv(glue_call *c, const char *name) {
    if (c->key.n) {
        char sep = GLUE_SEP;
        sb_raw(&c->key, &sep, 1);
        sb_raw(&c->alt, &sep, 1);
    }
    sb_str(&c->key, name);
    sb_str(&c->key, "=");
    sb_str(&c->alt, name);
    sb_str(&c->alt, "=");
}

static void kv_value(glue_call *c, const char *name, const char *value) {
    kv(c, name);
    sb_str(&c->key, value);
    sb_str(&c->alt, value);
}

static void detail(glue_call *c, const char *name, int64_t kind) {
    if (c->detail.n) {
        char sep = GLUE_SEP;
        sb_raw(&c->detail, &sep, 1);
    }
    sb_add(&c->detail, "%s:%" PRId64, name, kind);
}

/* the token of a state handle: "S<symbol>@<epoch>" (record: the C runner's handle; stand-in: the adapter's) */
static void state_token(glue_call *c, glue_sb *b, int64_t handle, int first) {
    if (handle == 0) {
        sb_str(b, "0");
        return;
    }
    if (handle == MOJOLEARN_HANDLE_DROP || handle == MOJOLEARN_HANDLE_PASSTHROUGH) {
        sb_add(b, "%" PRId64, handle);
        return;
    }
    LOCK();
    /* THE HANDLES A RESULT HELD AS NUMBERS (second execution of the Go glue test: 7 + 7 lines). A function's handle_of
     * output (lm_corpus.prepare's corpus, compute_propensity_score's p_model: the schema's handle_family) and a state's
     * (family, handle) words are I64 fields, not ESTIMATOR ones, so capture_model kept the real handle (index plus
     * generation << 32: 4294967297 is index 1 of generation 1) and the stand-in handed it to the adapter as a number
     * no symbol stood for. The C interface does not say which I64 word is a handle; the C runner's own use does
     * (member_cases_run.h mc_take_states reads it and passes it back). So the recorder, at the FIRST call that passes a
     * real handle it never answered, writes `H <real handle> <symbol>`, and the stand-in replaces that word by the
     * symbol in the RESULT fields loaded before the line (load_one). Only a word the C runner passed back as a state
     * becomes one: no other number is read as a handle. */
    int unseen = glue_recording() && g_out != NULL && imap_get(&g_states, handle) == NULL;
    sinst *s = glue_recording() ? rec_state(handle) : rep_state(handle);
    if (unseen && s != NULL) {
        fprintf(g_out, "H\t%" PRId64 "\t%" PRId64 "\n", handle, s->sym);
        fflush(g_out);
    }
    if (s == NULL) {
        sb_add(b, "S?%" PRId64, handle);
    } else if (!s->live) {
        sb_add(b, "S%" PRId64 "@freed", s->sym);
    } else if (s->ncands > 0) {
        sb_add(b, "S#%" PRId64 "@%" PRId64, s->handle, s->epoch);   /* a twin not bound yet: glue_lookup binds it */
        if (c->pending == 0) c->pending = s->handle;
        if (first && c->state_inst == 0) {
            c->state_inst = s->handle;
            c->state_pos = 0;   /* (a twin's mutation identity is fixed when it is bound: its first call) */
        }
    } else {
        sb_add(b, "S%" PRId64, s->sym);
        size_t at = b->n;
        sb_add(b, "@%" PRId64, s->epoch);
        if (first && c->state_inst == 0) {
            c->state_inst = s->handle;
            c->state_pos = at;          /* gi_state adds the token at the key's end: its offset is fixed up there */
            c->state_len = b->n - at;
        }
    }
    UNLOCK();
}

void gi_i64(glue_call *c, const char *name, int64_t v) {
    char buf[32];
    snprintf(buf, sizeof buf, "%" PRId64, v);
    kv_value(c, name, buf);
}

void gi_f64(glue_call *c, const char *name, double v) {
    glue_sb t = {0};
    sb_num(&t, v);
    kv_value(c, name, sb_cstr(&t));
    sb_free(&t);
}

void gi_text(glue_call *c, const char *name, const char *s) {
    glue_sb t = {0};
    if (s == NULL) sb_str(&t, "null");
    else {
        sb_str(&t, "T:");
        sb_esc(&t, s, strlen(s));
    }
    kv_value(c, name, sb_cstr(&t));
    sb_free(&t);
}

void gi_skip(glue_call *c, const char *name) {
    (void)c;
    (void)name;
}

void gi_given(glue_call *c, const char *name, const void *p) { kv_value(c, name, p ? "given" : "null"); }

void gi_state(glue_call *c, const char *name, int64_t handle) {
    glue_sb t = {0};
    int64_t before = c->state_inst;
    state_token(c, &t, handle, 1);
    kv(c, name);
    if (before == 0 && c->state_inst != 0) c->state_pos += c->key.n;   /* the token's offset inside the key */
    sb_str(&c->key, sb_cstr(&t));
    sb_str(&c->alt, sb_cstr(&t));
    sb_free(&t);
}

void gi_result(glue_call *c, const char *name, int64_t handle) {
    char buf[48];
    LOCK();
    rinst *r = (rinst *)imap_get(&g_results, handle);
    if (handle == 0) snprintf(buf, sizeof buf, "0");
    else if (r == NULL) snprintf(buf, sizeof buf, "R?%" PRId64, handle);
    else if (!r->live) snprintf(buf, sizeof buf, "R%" PRId64 "@freed", r->m->sym);
    else snprintf(buf, sizeof buf, "R%" PRId64, r->m->sym);
    UNLOCK();
    kv_value(c, name, buf);
}

void gi_bytes(glue_call *c, const char *name, const void *p, int64_t n) {
    glue_sb t = {0};
    if (p == NULL) sb_add(&t, "null%" PRId64, n);
    else {
        int64_t e1[1] = {n};
        canon_elems(&t, MOJOLEARN_DTYPE_U8, 1, e1, (const unsigned char *)p, n, "");
    }
    kv_value(c, name, sb_cstr(&t));
    sb_free(&t);
}

void gi_i64s(glue_call *c, const char *name, const int64_t *p, int64_t n) {
    glue_sb t = {0};
    int64_t e1[1] = {n};
    if (p == NULL) sb_add(&t, "null%" PRId64, n);
    else canon_elems(&t, MOJOLEARN_DTYPE_I64, 1, e1, (const unsigned char *)p, 8 * n, "");
    kv_value(c, name, sb_cstr(&t));
    sb_free(&t);
}

void gi_f64s(glue_call *c, const char *name, const double *p, int64_t n) {
    glue_sb t = {0};
    int64_t e1[1] = {n};
    if (p == NULL) sb_add(&t, "null%" PRId64, n);
    else canon_elems(&t, MOJOLEARN_DTYPE_F64, 1, e1, (const unsigned char *)p, 8 * n, "");
    kv_value(c, name, sb_cstr(&t));
    sb_free(&t);
}

/* a member's x / y: rows x cols of the word's dtype (a TEXT one: rows x cols NUL-ended values), or a descriptor */
void gi_matrix(glue_call *c, const char *name, const void *p, int64_t rows, int64_t cols, int64_t word) {
    glue_sb t = {0};
    if (p == NULL) {
        sb_add(&t, "null%" PRId64, rows);   /* a non-NULL y of 0 rows is GIVEN empty: its token says so below */
    } else if ((word & 255) == MOJOLEARN_DTYPE_TEXT && !(word & FORM_BITS)) {
        int64_t count = rows * (cols > 0 ? cols : 1);
        int64_t e1[1] = {count};
        canon_elems(&t, MOJOLEARN_DTYPE_TEXT, 1, e1, (const unsigned char *)p, texts_bytes((const char *)p, count), "");
        int64_t other = word & ~(int64_t)(255 | FORM_BITS);
        if (other) sb_add(&t, "+bits%" PRId64, other);
    } else {
        int64_t ext[2] = {rows, cols};
        int is_x = strcmp(name, "x") == 0 && strcmp(c->canon, "member.op") == 0;
        int dense = !(word & FORM_BITS);
        /* a y of more than one column is a matrix with or without MOJOLEARN_LAYOUT_Y_MATRIX (mojolearn_core.h: the bit
         * makes a DENSE y a matrix "even of one column"): left out there (w120b: an adapter sets it on every matrix y,
         * the C runner never); on a one-column y it stays in the token (a vector and an n x 1 matrix differ) */
        if (strcmp(name, "y") == 0 && dense && cols > 1) word &= ~(int64_t)MOJOLEARN_LAYOUT_Y_MATRIX;
        if (is_x && c->steps > 0 && dense && cols % c->steps == 0) {
            int64_t ext3[3] = {rows, c->steps, cols / c->steps};
            canon_array(&t, p, word, 3, ext3);
        } else {
            canon_array(&t, p, word, 2, ext);
            const mojolearn_strided *d = (word & MOJOLEARN_LAYOUT_STRIDED) ? (const mojolearn_strided *)p : NULL;
            int described = d != NULL && d->rank == 3 && d->extent1 == c->steps;
            if (is_x && c->steps > 0 && !described) sb_add(&t, "+steps%" PRId64, c->steps);
        }
    }
    kv_value(c, name, sb_cstr(&t));
    sb_free(&t);
}

void gi_vector(glue_call *c, const char *name, const void *p, int64_t len, int64_t word) {
    glue_sb t = {0};
    if (p == NULL) sb_add(&t, "null%" PRId64, len);
    else {
        int64_t e1[1] = {len};
        canon_array(&t, p, word, 1, e1);
    }
    kv_value(c, name, sb_cstr(&t));
    sb_free(&t);
}

void gi_strided(glue_call *c, const char *name, const void *descriptor) {
    glue_sb t = {0};
    canon_strided(&t, (const mojolearn_strided *)descriptor);
    kv_value(c, name, sb_cstr(&t));
    sb_free(&t);
}

void gi_labels(glue_call *c, const char *name, const void *p, int64_t count, int64_t dtype) {
    glue_sb t = {0};
    int64_t e1[1] = {count};
    if (p == NULL) sb_str(&t, "null");
    else canon_dense(&t, p, dtype & 255, 1, e1, 0);
    kv_value(c, name, sb_cstr(&t));
    sb_free(&t);
}

/* ---- named values (capi/mojolearn_core.h "named parameter values") ---- */

typedef struct {
    char *key;
    glue_sb val, alt;
    int64_t kind;
} nval;

static int nval_cmp(const void *a, const void *b) {
    const nval *x = (const nval *)a, *y = (const nval *)b;
    return strcmp(x->key, y->key);
}

/* a whole number of a 1-based caller (MOJOLEARN_VALUE_BASE1) in base 0: v >= 1 less one, -1 kept */
static double base1(double v, int on) { return (on && v >= 1 && v == floor(v)) ? v - 1 : v; }
static int64_t base1i(int64_t v, int on) { return (on && v >= 1) ? v - 1 : v; }

/* a list of numbers BY VALUE (NUMBERS, ARRAY, INTEGERS, DATETIMES, a strided one: equal when the values are) */
static void list_doubles(glue_sb *b, const double *p, int64_t n, int rank, const int64_t *ext, int one) {
    glue_sb text = {0};
    for (int64_t i = 0; p && i < n; ++i) {
        if (i) sb_str(&text, ";");
        sb_num(&text, base1(p[i], one));
    }
    fnv f;
    fnv_init(&f);
    fnv_add(&f, sb_cstr(&text), text.n);
    sb_str(b, "L[");
    for (int a = 0; a < rank; ++a) sb_add(b, a ? ",%" PRId64 : "%" PRId64, ext[a]);
    sb_add(b, "]#%016" PRIx64 "~", f.h);
    sb_raw(b, sb_cstr(&text), text.n < 40 ? text.n : 40);
    sb_free(&text);
}

static void list_ints(glue_sb *b, const int64_t *p, int64_t n, int rank, const int64_t *ext, int one) {
    glue_sb text = {0};
    for (int64_t i = 0; p && i < n; ++i) {
        if (i) sb_str(&text, ";");
        sb_add(&text, "%" PRId64, base1i(p[i], one));
    }
    fnv f;
    fnv_init(&f);
    fnv_add(&f, sb_cstr(&text), text.n);
    sb_str(b, "L[");
    for (int a = 0; a < rank; ++a) sb_add(b, a ? ",%" PRId64 : "%" PRId64, ext[a]);
    sb_add(b, "]#%016" PRIx64 "~", f.h);
    sb_raw(b, sb_cstr(&text), text.n < 40 ? text.n : 40);
    sb_free(&text);
}

/* a strided value (MOJOLEARN_VALUE_STRIDED) by value, as list_doubles / list_ints render a dense one */
static void list_strided(glue_sb *b, const mojolearn_strided *d, int one) {
    if (d == NULL) {
        sb_str(b, "null");
        return;
    }
    int64_t n = 0, ext[8];
    int rank = 0;
    unsigned char *bytes = strided_bytes(d, &n, ext, &rank);
    if (bytes == NULL) {
        sb_str(b, "strided?");
        return;
    }
    int64_t es = esize(d->dtype), count = es ? n / es : 0;
    if (is_int_dt(d->dtype) && d->dtype != MOJOLEARN_DTYPE_BOOL32 && !(d->flags & MOJOLEARN_STRIDED_INT_NA)) {
        int64_t *v = (int64_t *)malloc((size_t)(count > 0 ? count : 1) * 8);
        if (v == NULL) abort();
        for (int64_t i = 0; i < count; ++i) v[i] = elem_i(bytes + i * es, d->dtype);
        list_ints(b, v, count, rank, ext, one);
        free(v);
    } else {
        double *v = (double *)malloc((size_t)(count > 0 ? count : 1) * 8);
        if (v == NULL) abort();
        for (int64_t i = 0; i < count; ++i) {
            if (d->flags & MOJOLEARN_STRIDED_INT_NA) {
                int32_t w;
                memcpy(&w, bytes + i * es, 4);
                v[i] = w == INT32_MIN ? NAN : (double)w;
            } else {
                v[i] = elem_d(bytes + i * es, d->dtype);
            }
        }
        list_doubles(b, v, count, rank, ext, one);
        free(v);
    }
    free(bytes);
}

static void texts_list(glue_sb *b, const char *p, int64_t n) {
    sb_add(b, "TT%" PRId64 ":", n);
    int64_t at = 0;
    for (int64_t i = 0; p && i < n; ++i) {
        size_t len = strlen(p + at);
        if (i) sb_str(b, ",");
        sb_esc(b, p + at, len);
        at += (int64_t)len + 1;
    }
}

static void tree_value(glue_call *c, glue_sb *b, int64_t n, const int64_t *words, const double *doubles,
                       const char *texts) {
    sb_add(b, "tree%" PRId64 ":", n);
    int64_t at = 0;
    for (int64_t j = 0; j < n && words; ++j) {
        int64_t w0 = words[2 * j], w1 = words[2 * j + 1];
        int64_t kind = w0 & 255, count = w0 >> 8;
        sb_add(b, "(%" PRId64 "/%" PRId64 "/", kind, count);
        if (kind == MOJOLEARN_VALUE_ESTIMATOR) {
            state_token(c, b, w1, 0);
        } else if (kind != MOJOLEARN_VALUE_TEXT && kind != MOJOLEARN_TREE_BYTES) {
            sb_add(b, "%" PRId64, w1);
        }
        sb_str(b, "/");
        if (doubles && (kind == MOJOLEARN_VALUE_FLOAT || kind == MOJOLEARN_VALUE_BOOL)) sb_num(b, doubles[j]);
        sb_str(b, "/");
        if (texts) {
            size_t len;
            if ((kind == MOJOLEARN_VALUE_TEXT || kind == MOJOLEARN_TREE_BYTES) && w1 > 0) {
                len = (size_t)(w1 - 1);   /* a text with its length (a NUL among its bytes kept) */
                sb_esc(b, texts + at, len);
                at += (int64_t)len + 1;
            } else {
                len = strlen(texts + at);
                sb_esc(b, texts + at, len);
                at += (int64_t)len + 1;
            }
        }
        sb_str(b, ")");
    }
}

/* one named value's canonical text into v (and its alternative into alt), its normalized kind word in *kind_out */
static void named_value(glue_call *c, glue_sb *v, glue_sb *alt, int64_t i, const int64_t *kinds, const double *numbers,
                        const int64_t *integers, const char *const *texts, const double *const *tuples,
                        const int64_t *const *handles, int64_t *kind_out) {
    int64_t k = kinds ? kinds[i] : MOJOLEARN_VALUE_FLOAT;
    int64_t base = k & 63;
    int strided = (k & MOJOLEARN_VALUE_STRIDED) != 0;
    int one = (k & MOJOLEARN_VALUE_BASE1) != 0;
    int untyped = (k & MOJOLEARN_VALUE_UNTYPED) != 0;
    double number = numbers ? numbers[i] : 0.0;
    int64_t integer = integers ? integers[i] : (int64_t)number;
    const char *text = texts ? texts[i] : NULL;
    const double *tuple = tuples ? tuples[i] : NULL;
    const int64_t *hs = handles ? handles[i] : NULL;
    /* the kind as compared: the forms a caller may choose (LENT, STRIDED, BASE1) left out */
    *kind_out = k & ~(int64_t)(MOJOLEARN_VALUE_LENT | MOJOLEARN_VALUE_STRIDED | MOJOLEARN_VALUE_BASE1);
    switch (base) {
        case MOJOLEARN_VALUE_INT:
            sb_str(v, "n:");
            if (untyped && text) {
                sb_esc(v, text, strlen(text));   /* an integer outside int64: its digits */
            } else {
                sb_add(v, "%" PRId64, base1i(integers ? integer : (int64_t)number, one));
            }
            break;
        case MOJOLEARN_VALUE_FLOAT:
            sb_str(v, "n:");
            sb_num(v, base1(number, one));
            break;
        case MOJOLEARN_VALUE_BOOL:
            sb_add(v, "b:%d", number != 0);
            break;
        case MOJOLEARN_VALUE_TEXT:
            if (text == NULL) sb_str(v, "T:null");
            else {
                sb_str(v, "T:");
                sb_esc(v, text, strlen(text));
                if (untyped) {
                    c->has_alt = 1;
                    sb_str(alt, "TT1:");
                    sb_esc(alt, text, strlen(text));
                    return;
                }
            }
            break;
        case MOJOLEARN_VALUE_NONE:
            sb_str(v, "none");
            break;
        case MOJOLEARN_VALUE_NUMBERS: {
            if (strided) list_strided(v, (const mojolearn_strided *)tuple, one);
            else {
                int64_t e1[1] = {integer};
                list_doubles(v, tuple, integer, 1, e1, one);
            }
            break;
        }
        case MOJOLEARN_VALUE_ARRAY:
        case MOJOLEARN_VALUE_INTEGERS:
        case MOJOLEARN_VALUE_DATETIMES: {
            if (strided) {
                list_strided(v, (const mojolearn_strided *)tuple, one);
                break;
            }
            int64_t cols = (int64_t)number;
            int64_t ext[2] = {cols > 0 ? integer / cols : integer, cols};
            int rank = cols > 0 ? 2 : 1;
            if (base == MOJOLEARN_VALUE_ARRAY) list_doubles(v, tuple, integer, rank, ext, one);
            else list_ints(v, (const int64_t *)tuple, integer, rank, ext, one);
            break;
        }
        case MOJOLEARN_VALUE_DICT: {
            int64_t n = integer;
            sb_add(v, "D%" PRId64 ":", n);
            if (text) sb_esc(v, text, strlen(text));
            else sb_str(v, "numeric");
            sb_str(v, "|");
            int64_t count = text ? n : 2 * n;
            for (int64_t j = 0; tuple && j < count; ++j) {
                if (j) sb_str(v, ";");
                sb_num(v, tuple[j]);
            }
            break;
        }
        case MOJOLEARN_VALUE_ESTIMATOR:
            state_token(c, v, integer, 0);
            break;
        case MOJOLEARN_VALUE_ESTIMATOR_LIST:
        case MOJOLEARN_VALUE_TENSORS: {
            sb_add(v, "%s%" PRId64 ":", base == MOJOLEARN_VALUE_TENSORS ? "tensors" : "E", integer);
            for (int64_t j = 0; hs && j < integer; ++j) {
                if (j) sb_str(v, ",");
                if (base == MOJOLEARN_VALUE_TENSORS) sb_add(v, "%" PRId64, hs[j]);
                else state_token(c, v, hs[j], 0);
            }
            if (text) {
                sb_str(v, "|");
                sb_esc(v, text, strlen(text));
            }
            break;
        }
        case MOJOLEARN_VALUE_TEXTS:
            texts_list(v, text, integer);
            break;
        case MOJOLEARN_VALUE_BYTES: {
            int64_t total = 0;
            sb_add(v, "bytes%" PRId64 ":", integer);
            for (int64_t j = 0; hs && j < integer; ++j) {
                sb_add(v, "%s%" PRId64, j ? "," : "", hs[j]);
                total += hs[j];
            }
            sb_str(v, "|");
            if (text) sb_esc(v, text, (size_t)total);
            if (untyped) sb_add(v, "|bytearray%d", number != 0);
            break;
        }
        case MOJOLEARN_VALUE_CALLABLE:
        case MOJOLEARN_VALUE_OBJECT:
            sb_add(v, "%s:", base == MOJOLEARN_VALUE_CALLABLE ? "callable" : "object");
            if (text) sb_esc(v, text, strlen(text));
            if (untyped && tuple) {
                const char *nm = (const char *)tuple;
                sb_str(v, "|");
                sb_esc(v, nm, strlen(nm));
                sb_add(v, "|type%d", number != 0);
            }
            break;
        case MOJOLEARN_VALUE_TREE:
            tree_value(c, v, integer, hs, tuple, text);
            break;
        default:
            sb_add(v, "kind%" PRId64, k);
    }
    sb_raw(alt, sb_cstr(v), v->n);
}

void gi_named(glue_call *c, const char *name, int64_t n, const char *const *keys, const int64_t *kinds,
              const double *numbers, const int64_t *integers, const char *const *texts, const double *const *tuples,
              const int64_t *const *handles) {
    if (n <= 0) {
        kv_value(c, name, "none");
        return;
    }
    nval *vs = (nval *)calloc((size_t)n, sizeof(nval));
    if (vs == NULL) abort();
    int64_t m = 0, classes = 0;
    for (int64_t i = 0; i < n; ++i) {
        const char *key = keys ? keys[i] : NULL;
        if (key != NULL && strcmp(key, "__classes__") == 0 && strcmp(c->canon, "member.op") == 0) {
            classes = integers ? integers[i] : (int64_t)(numbers ? numbers[i] : 0);
            continue;   /* member_fit's `classes`: one token for both entries (gi_member_op) */
        }
        if (key != NULL && strcmp(key, "__index_base__") == 0) {
            int64_t b = integers ? integers[i] : (int64_t)(numbers ? numbers[i] : 0);
            if (b == g_index_base) continue;   /* the record's own base: no argument of the call */
        }
        nval *x = &vs[m++];
        char pos[32];
        snprintf(pos, sizeof pos, "#%" PRId64, i);
        glue_sb kt = {0};
        if (key) sb_esc(&kt, key, strlen(key));
        else sb_str(&kt, pos);
        x->key = kt.p ? kt.p : strdup("");
        named_value(c, &x->val, &x->alt, i, kinds, numbers, integers, texts, tuples, handles, &x->kind);
    }
    if (m == 0) {
        /* every value was a reserved one folded into another token (the "__classes__" count, the record's own
         * "__index_base__"): the call has no named values, the same call as n 0. The core takes such a block as it takes
         * none (the class count is member_fit's `classes`), so a member_call_named fit holding only "__classes__" and
         * the C runner's member_fit with no keywords are one call (was "0{}" against "none": 92 mismatches of the Go
         * glue test's second execution) */
        free(vs);
        kv_value(c, name, "none");
        if (classes > 0) c->classes = classes;
        return;
    }
    if (keys != NULL) qsort(vs, (size_t)m, sizeof(nval), nval_cmp);   /* named values are a set: sorted by name */
    kv(c, name);
    sb_add(&c->key, "%" PRId64 "{", m);
    sb_add(&c->alt, "%" PRId64 "{", m);
    for (int64_t i = 0; i < m; ++i) {
        sb_str(&c->key, i ? "," : "");
        sb_str(&c->alt, i ? "," : "");
        sb_str(&c->key, vs[i].key);
        sb_str(&c->alt, vs[i].key);
        sb_str(&c->key, "=");
        sb_str(&c->alt, "=");
        sb_raw(&c->key, sb_cstr(&vs[i].val), vs[i].val.n);
        sb_raw(&c->alt, sb_cstr(&vs[i].alt), vs[i].alt.n);
        glue_sb dn = {0};
        sb_add(&dn, "%s.%s", name, vs[i].key);
        detail(c, sb_cstr(&dn), vs[i].kind);
        sb_free(&dn);
        free(vs[i].key);
        sb_free(&vs[i].val);
        sb_free(&vs[i].alt);
    }
    sb_str(&c->key, "}");
    sb_str(&c->alt, "}");
    free(vs);
    if (classes > 0) c->classes = classes;   /* its token is gi_classes' */
}

/* the class count of a member fit, one token for both forms (mojolearn_member_fit's `classes`, the "__classes__"
 * keyword of mojolearn_member_call_named): a count only; MOJOLEARN_CLASSES_LABELS and 0 are the same no-count */
void gi_classes(glue_call *c, int64_t classes) {
    if (classes <= 0) classes = c->classes;
    if (classes > 0) gi_i64(c, "classes", classes);
}

/* ---- an array block (a method's or a function's arrays): sorted by key, a key's items in their order ---- */

typedef struct {
    char *key;
    int64_t order;
    glue_sb val;
} bval;

static int bval_cmp(const void *a, const void *b) {
    const bval *x = (const bval *)a, *y = (const bval *)b;
    int k = strcmp(x->key, y->key);
    if (k) return k;
    return x->order < y->order ? -1 : x->order > y->order;
}

static void block_like(glue_call *c, const char *name, int64_t n, const char *const *keys, const void *const *arrays,
                       const int64_t *ranks, const int64_t *const *shapes, const int64_t *dtypes, int data) {
    if (n <= 0) {
        kv_value(c, name, "none");
        return;
    }
    bval *vs = (bval *)calloc((size_t)n, sizeof(bval));
    if (vs == NULL) abort();
    for (int64_t i = 0; i < n; ++i) {
        const char *key = keys ? keys[i] : "";
        glue_sb kt = {0};
        sb_esc(&kt, key ? key : "null", key ? strlen(key) : 4);
        vs[i].key = kt.p ? kt.p : strdup("");
        vs[i].order = i;
        int rank = ranks ? (int)ranks[i] : 0;
        const int64_t *ext = shapes ? shapes[i] : NULL;
        int64_t word = dtypes ? dtypes[i] : -1;
        int64_t e[8] = {0};
        for (int a = 0; a < rank && a < 8 && ext; ++a) e[a] = ext[a];
        glue_sb *v = &vs[i].val;
        if (!data && word >= 0 && (word & 255) == MOJOLEARN_DTYPE_TEXT && !(word & FORM_BITS)) {
            /* a sizing ask's TEXT array: rank 1 [values] or rank 2 [values, bytes] is the same array, as in the data
             * path below (w120b: function_smoke.c gives a rows / cols TEXT array rank 2 [n, bytes], an adapter's
             * labels rank 1 [n]; both are r1[n]) */
            sb_add(v, "r1[%" PRId64 "]d%" PRId64, rank ? e[0] : 1, word);
            continue;
        }
        if (!data) {
            sb_add(v, "r%d[", rank);
            for (int a = 0; a < rank && a < 8; ++a) sb_add(v, a ? ",%" PRId64 : "%" PRId64, e[a]);
            sb_str(v, "]");
            if (dtypes) sb_add(v, "d%" PRId64, word);
            continue;
        }
        const void *p = arrays ? arrays[i] : NULL;
        if (p == NULL && rank == 0) {
            sb_str(v, "None");   /* the one None item of an array list */
        } else if (word >= 0 && (word & 255) == MOJOLEARN_DTYPE_TEXT && !(word & FORM_BITS)) {
            /* a TEXT array: rank 1 [values] or rank 2 [values, bytes], the same values either way */
            int64_t count = rank ? e[0] : 1;
            int64_t e1[1] = {count};
            canon_elems(v, MOJOLEARN_DTYPE_TEXT, 1, e1, (const unsigned char *)p, texts_bytes((const char *)p, count),
                        "");
        } else {
            canon_array(v, p, word, rank > 8 ? 8 : rank, e);
        }
    }
    qsort(vs, (size_t)n, sizeof(bval), bval_cmp);
    kv(c, name);
    sb_add(&c->key, "%" PRId64 "{", n);
    sb_add(&c->alt, "%" PRId64 "{", n);
    for (int64_t i = 0; i < n; ++i) {
        sb_str(&c->key, i ? "," : "");
        sb_str(&c->alt, i ? "," : "");
        sb_str(&c->key, vs[i].key);
        sb_str(&c->alt, vs[i].key);
        sb_str(&c->key, "=");
        sb_str(&c->alt, "=");
        sb_raw(&c->key, sb_cstr(&vs[i].val), vs[i].val.n);
        sb_raw(&c->alt, sb_cstr(&vs[i].val), vs[i].val.n);
        free(vs[i].key);
        sb_free(&vs[i].val);
    }
    sb_str(&c->key, "}");
    sb_str(&c->alt, "}");
    free(vs);
}

void gi_block(glue_call *c, const char *name, int64_t n, const char *const *keys, const void *const *arrays,
              const int64_t *ranks, const int64_t *const *shapes, const int64_t *dtypes) {
    block_like(c, name, n, keys, arrays, ranks, shapes, dtypes, 1);
}

void gi_shapes(glue_call *c, const char *name, int64_t n, const char *const *keys, const int64_t *ranks,
               const int64_t *const *shapes, const int64_t *dtypes) {
    block_like(c, name, n, keys, NULL, ranks, shapes, dtypes, 0);
}

/* THE ONE MEMBER OPERATION (docs: "the three member entries are one"): mojolearn_member_fit, _call and _call_named are
 * the same operation of the core; the token says which operation, its query and X's steps, the notice and
 * destination-check bits left out (they ask for a channel, not for another answer) */
#define FLAG_STEPS (((int64_t)0xffffffff) << MOJOLEARN_X_STEPS_SHIFT)
void gi_member_op(glue_call *c, int64_t op, int64_t flags, int64_t fit_output) {
    int64_t field = flags & MOJOLEARN_QUERY_MASK;
    int64_t query = field;
    if (op == MOJOLEARN_OP_FIT && fit_output >= 0) {
        /* mojolearn_member_fit: its flags' field is 0 or PARTIAL_FIT, its fit output an argument of its own */
        if (field == MOJOLEARN_OP_PARTIAL_FIT) {
            op = MOJOLEARN_OP_PARTIAL_FIT;
            query = 0;
        } else {
            query = fit_output;
        }
    }
    c->op = op;
    c->query = query;
    c->asked_notices = (flags & MOJOLEARN_CALL_NOTICES) != 0;
    gi_i64(c, "op", op);
    gi_i64(c, "query", query);
    /* X's steps are a part of X (w120b): a rank-3 X is dense rows x (t * f) with MOJOLEARN_X_STEPS(t) in the flags (the
     * C runner) or ONE rank-3 strided descriptor, steps 0 (mojolearn_core.h: "X of rank 3 is n x t x f (its steps the
     * second extent)"; the Go adapter); gi_matrix folds them into x's token, so both are x=<dtype>[n,t,f] */
    c->steps = (flags & FLAG_STEPS) >> MOJOLEARN_X_STEPS_SHIFT;
    int64_t other = flags & ~(int64_t)(MOJOLEARN_QUERY_MASK | FLAG_STEPS) & (((int64_t)1 << 48) - 1);
    if (other) gi_i64(c, "flagbits", other);
}

/* a sizing ask's flags: the notice, destination-check and kept-form bits left out (the sizing entries ignore them) */
void gi_flags(glue_call *c, const char *name, int64_t flags) {
    gi_i64(c, name, flags & ~(int64_t)(MOJOLEARN_CALL_NOTICES | MOJOLEARN_CALL_CHECK_DST | MOJOLEARN_CALL_KEEP_FORM));
}

/* ---- the recorded calls ------------------------------------------------------------------------------------------ */

typedef struct glue_entry {
    char *fn, *canon;
    int cls;
    int probe;
    int64_t epoch_after, rc, err_model;
    char *key, *detail, *outs, *err;
    struct glue_entry *next;    /* the next recorded call with the same canonical key (record order) */
    struct glue_entry *hnext;   /* the hash bucket's next key */
    struct glue_entry *fnext;   /* the next call of the same canonical function (for the words of a difference) */
    int64_t cursor;             /* on a chain's head: how many of its calls were served */
    int64_t length;             /* on a chain's head: its calls */
} glue_entry;

#define NBUCKETS (1u << 18)
static glue_entry **g_buckets = NULL;
typedef struct {
    char *canon;
    glue_entry *first;
} fnlist;
static fnlist g_fns[512];
static int g_nfns = 0;

static uint64_t key_hash(const char *canon, const char *key) {
    fnv f;
    fnv_init(&f);
    fnv_add(&f, canon, strlen(canon));
    fnv_add(&f, "\x1e", 1);
    fnv_add(&f, key, strlen(key));
    return f.h;
}

/* --- the record's line (docs: "THE RECORD") --- */

#ifdef GLUE_RECORDER
static void write_entry(glue_call *c, int64_t rc, int64_t epoch_after, const char *err, size_t err_len,
                        int64_t err_model) {
    glue_sb line = {0};
    sb_add(&line, "E\t%" PRId64 "\t%s\t%s\t%d\t%" PRId64 "\t%" PRId64 "\t", c->seq, c->fn, c->canon, c->cls, epoch_after, rc);
    sb_str(&line, sb_cstr(&c->key));
    sb_str(&line, "\t");
    sb_str(&line, sb_cstr(&c->detail));
    sb_str(&line, "\t");
    sb_str(&line, sb_cstr(&c->outs));
    sb_str(&line, "\t");
    if (err) sb_esc(&line, err, err_len);
    sb_add(&line, "\t%" PRId64 "\t%d\n", err_model, c->probe);
    LOCK();
    fwrite(line.p, 1, line.n, g_out);
    fflush(g_out);
    UNLOCK();
    sb_free(&line);
}

static void write_model(const rmodel *m) {
    glue_sb line = {0};
    sb_add(&line, "R\t%" PRId64 "\t%d\t%" PRId64 "\t%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "\t%" PRId64 "\n",
           m->sym, m->nf, m->npub, m->form[0], m->form[1], m->form[2], m->form[3], m->nlisted);
    for (int i = 0; i < m->nf; ++i) {
        const rfield *f = &m->f[i];
        sb_add(&line, "F\t%" PRId64 "\t", m->sym);
        sb_esc(&line, f->name, strlen(f->name));
        sb_add(&line, "\t%" PRId64 "\t%" PRId64 "\t", f->dtype, f->rank);
        for (int a = 0; a < 8; ++a) sb_add(&line, a ? ",%" PRId64 : "%" PRId64, f->ext[a]);
        sb_add(&line, "\t%" PRId64 "\t%" PRId64 "\t", f->zero_width, f->unit);
        sb_hex(&line, f->data, (size_t)f->nbytes);
        sb_str(&line, "\n");
    }
    LOCK();
    fwrite(line.p, 1, line.n, g_out);
    fflush(g_out);
    UNLOCK();
    sb_free(&line);
}

static void write_free(char kind, int64_t sym) {
    LOCK();
    fprintf(g_out, "X\t%c%" PRId64 "\n", kind, sym);
    fflush(g_out);
    UNLOCK();
}
#endif

/* --- the stand-in's reading of the records --- */

#ifndef GLUE_RECORDER
static char *field_dup(const char *s, size_t n) {
    char *p = (char *)malloc(n + 1);
    if (p == NULL) abort();
    memcpy(p, s, n);
    p[n] = 0;
    return p;
}

/* split a line by TAB into at most `max` fields (pointers into a copy the caller frees) */
static int split_tabs(char *line, char **fields, int max) {
    int n = 0;
    char *p = line;
    while (n < max) {
        fields[n++] = p;
        char *t = strchr(p, '\t');
        if (t == NULL) break;
        *t = 0;
        p = t + 1;
    }
    return n;
}

/* the value of output token `name` in an outs string (a fresh copy), NULL when absent */
static char *outs_get(const char *outs, const char *name) {
    size_t nl = strlen(name);
    const char *p = outs;
    while (p && *p) {
        const char *end = strchr(p, GLUE_SEP);
        size_t len = end ? (size_t)(end - p) : strlen(p);
        if (len > nl && strncmp(p, name, nl) == 0 && p[nl] == '=') return field_dup(p + nl + 1, len - nl - 1);
        p = end ? end + 1 : NULL;
    }
    return NULL;
}

/* two answers of one read merge when they agree on every output both hold (a sizing call and its copy call: the
 * copy holds the text the sizing call did not ask for); the merged outs into *merged */
static int outs_merge(const char *a, const char *b, char **merged) {
    glue_sb out = {0};
    int ok = 1;
    /* every token of a, replaced by b's when b holds more of it */
    const char *p = a;
    while (p && *p) {
        const char *end = strchr(p, GLUE_SEP);
        size_t len = end ? (size_t)(end - p) : strlen(p);
        const char *eq = memchr(p, '=', len);
        if (eq != NULL) {
            char *name = field_dup(p, (size_t)(eq - p));
            char *va = field_dup(eq + 1, len - (size_t)(eq - p) - 1);
            char *vb = outs_get(b, name);
            const char *keep = va;
            if (vb != NULL && strcmp(va, vb) != 0) {
                int a_less = strcmp(va, "-") == 0 || va[0] == 'l';   /* not written, or a length alone */
                int b_less = strcmp(vb, "-") == 0 || vb[0] == 'l';
                if (a_less && !b_less) keep = vb;
                else if (!(b_less && !a_less)) ok = 0;
            }
            if (out.n) {
                char sep = GLUE_SEP;
                sb_raw(&out, &sep, 1);
            }
            sb_str(&out, name);
            sb_str(&out, "=");
            sb_str(&out, keep);
            free(name);
            free(va);
            free(vb);
        }
        p = end ? end + 1 : NULL;
    }
    /* b's tokens a lacks */
    p = b;
    while (p && *p) {
        const char *end = strchr(p, GLUE_SEP);
        size_t len = end ? (size_t)(end - p) : strlen(p);
        const char *eq = memchr(p, '=', len);
        if (eq != NULL) {
            char *name = field_dup(p, (size_t)(eq - p));
            char *va = outs_get(a, name);
            if (va == NULL) {
                if (out.n) {
                    char sep = GLUE_SEP;
                    sb_raw(&out, &sep, 1);
                }
                sb_raw(&out, p, len);
            }
            free(va);
            free(name);
        }
        p = end ? end + 1 : NULL;
    }
    if (ok) *merged = out.p ? out.p : strdup("");
    else sb_free(&out);
    return ok;
}

static void index_entry(glue_entry *e) {
    uint64_t h = key_hash(e->canon, e->key) & (NBUCKETS - 1);
    glue_entry *head = g_buckets[h];
    while (head && !(strcmp(head->canon, e->canon) == 0 && strcmp(head->key, e->key) == 0)) head = head->hnext;
    if (head == NULL) {
        e->hnext = g_buckets[h];
        g_buckets[h] = e;
        e->length = 1;
    } else {
        glue_entry *last = head;
        while (last->next) last = last->next;
        if (e->cls == GLUE_PURE || e->cls == GLUE_READ) {
            /* a read refused by its arguments (a short buffer, a NULL the C runner passed to size) beside a read that
             * answered: the answer stands; the same answer twice is one */
            if (e->rc == 2 && last->rc == 0) return;
            if (last->rc == 2 && e->rc == 0 && head == last) {
                free(last->outs);
                last->outs = strdup(e->outs);
                last->rc = 0;
                free(last->err);
                last->err = NULL;
                return;
            }
            char *merged = NULL;
            if (e->rc == last->rc && outs_merge(last->outs, e->outs, &merged)) {
                free(last->outs);
                last->outs = merged;
                return;
            }
        }
        last->next = e;
        head->length++;
    }
    int k = 0;
    while (k < g_nfns && strcmp(g_fns[k].canon, e->canon) != 0) ++k;
    if (k == g_nfns && g_nfns < (int)(sizeof g_fns / sizeof g_fns[0])) {
        g_fns[g_nfns].canon = strdup(e->canon);
        g_fns[g_nfns].first = NULL;
        g_nfns++;
    }
    if (k < g_nfns) {
        e->fnext = g_fns[k].first;
        g_fns[k].first = e;
    }
}

/* every "S<n>" a record answers marks n a known symbol (a handle an adapter may pass back) */
static void note_symbols(const char *s) {
    for (const char *p = s; p && *p; ++p) {
        if (*p == 'S' && p[1] >= '0' && p[1] <= '9' && (p == s || p[-1] == '=' || p[-1] == ',' || p[-1] == ':'
                                                       || p[-1] == '/' || p[-1] == GLUE_SEP || p[-1] == '(')) {
            int64_t sym = strtoll(p + 1, NULL, 10);
            if (sym > 0) imap_put(&g_sym_known, sym, (void *)1);
        }
    }
}

static void load_one(const char *path) {
    FILE *f = fopen(path, "r");
    if (f == NULL) {
        fprintf(stderr, "glue stand-in: cannot read the record %s: %s\n", path, strerror(errno));
        return;
    }
    char *line = NULL;
    size_t cap = 0;
    ssize_t got;
    int first = 1;
    rmodel *m = NULL;
    rfield **wide = NULL;   /* this file's I64 RESULT fields so far (an H line's words) */
    int64_t nwide = 0, capwide = 0;
    while ((got = getline(&line, &cap, f)) > 0) {
        if (line[got - 1] == '\n') line[--got] = 0;
        char *fs[16];
        int n = split_tabs(line, fs, 16);
        if (first) {
            first = 0;
            if (n < 2 || strcmp(fs[0], "mojolearn-glue-record") != 0 || atoi(fs[1]) != GLUE_RECORD_VERSION) {
                fprintf(stderr, "glue stand-in: %s is no record of format %d (tools/ops/glue_record.sh writes them)\n",
                        path, GLUE_RECORD_VERSION);
                break;
            }
            /* (audit w120a: a record of another schema or another index base is a FAILED run, not a warning: its calls
             * are another header's or another base's. load_one runs under the lock: the line is written here, not by
             * report_line, which takes it) */
            const char *stale = NULL;
            if (n >= 6 && strtoll(fs[5], NULL, 10) != (long long)MOJOLEARN_SCHEMA_HASH) stale = "schema";
            else if (n >= 8 && strtoll(fs[7], NULL, 10) != (long long)g_index_base) stale = "index base";
            if (stale != NULL) {
                fprintf(stderr, "glue: MISMATCH the record %s is of another %s (schema %s, base %s; this stand-in: "
                        "schema %lld, base %lld): record again (tools/ops/glue_record.sh)\n", path, stale, fs[5],
                        n >= 8 ? fs[7] : "?", (long long)MOJOLEARN_SCHEMA_HASH, (long long)g_index_base);
                if (g_report != NULL) {
                    fprintf(g_report, "MISMATCH\tthe record %s is of another %s\n", path, stale);
                    fflush(g_report);
                }
                g_mismatches++;
            }
            continue;
        }
        if (strcmp(fs[0], "E") == 0 && n >= 13) {
            glue_entry *e = (glue_entry *)calloc(1, sizeof(glue_entry));
            if (e == NULL) abort();
            e->fn = strdup(fs[2]);
            e->canon = strdup(fs[3]);
            e->cls = atoi(fs[4]);
            e->epoch_after = strtoll(fs[5], NULL, 10);
            e->rc = strtoll(fs[6], NULL, 10);
            e->key = strdup(fs[7]);
            e->detail = strdup(fs[8]);
            e->outs = strdup(fs[9]);
            e->err = fs[10][0] ? unesc(fs[10], strlen(fs[10]), NULL) : NULL;
            e->err_model = strtoll(fs[11], NULL, 10);
            e->probe = atoi(fs[12]);
            note_symbols(e->outs);
            index_entry(e);
        } else if (strcmp(fs[0], "R") == 0 && n >= 6) {
            m = (rmodel *)calloc(1, sizeof(rmodel));
            if (m == NULL) abort();
            m->sym = strtoll(fs[1], NULL, 10);
            m->npub = strtoll(fs[3], NULL, 10);
            m->nlisted = strtoll(fs[5], NULL, 10);
            sscanf(fs[4], "%" SCNd64 ",%" SCNd64 ",%" SCNd64 ",%" SCNd64, &m->form[0], &m->form[1], &m->form[2],
                   &m->form[3]);
            int nf = atoi(fs[2]);
            m->f = (rfield *)calloc((size_t)(nf > 0 ? nf : 1), sizeof(rfield));
            if (m->f == NULL) abort();
            m->nf = 0;
            imap_put(&g_models, m->sym, m);
        } else if (strcmp(fs[0], "F") == 0 && n >= 9 && m != NULL && strtoll(fs[1], NULL, 10) == m->sym) {
            rfield *x = &m->f[m->nf++];
            x->name = unesc(fs[2], strlen(fs[2]), NULL);
            x->dtype = strtoll(fs[3], NULL, 10);
            x->rank = strtoll(fs[4], NULL, 10);
            sscanf(fs[5], "%" SCNd64 ",%" SCNd64 ",%" SCNd64 ",%" SCNd64 ",%" SCNd64 ",%" SCNd64 ",%" SCNd64 ",%" SCNd64,
                   &x->ext[0], &x->ext[1], &x->ext[2], &x->ext[3], &x->ext[4], &x->ext[5], &x->ext[6], &x->ext[7]);
            x->zero_width = strtoll(fs[6], NULL, 10);
            x->unit = strtoll(fs[7], NULL, 10);
            size_t hl = strlen(fs[8]);
            x->nbytes = (int64_t)(hl / 2);
            x->data = (unsigned char *)malloc(hl / 2 + 1);
            if (x->data == NULL) abort();
            unhex(fs[8], hl, x->data);
            if (x->dtype == MOJOLEARN_DTYPE_I64 && x->nbytes >= 8) {
                /* a word of it may be a real handle a later H line names (state_token) */
                if (nwide == capwide) {
                    capwide = capwide ? 2 * capwide : 256;
                    wide = (rfield **)realloc(wide, (size_t)capwide * sizeof(rfield *));
                    if (wide == NULL) abort();
                }
                wide[nwide++] = x;
            }
            if (x->dtype == MOJOLEARN_DTYPE_ESTIMATOR) {
                /* the handles a RESULT holds are symbols: known ones an adapter passes back */
                for (int64_t i = 0; i + 8 <= x->nbytes; i += 8) {
                    int64_t sym;
                    memcpy(&sym, x->data + i, 8);
                    if (sym > 0) imap_put(&g_sym_known, sym, (void *)1);
                }
            }
        } else if (strcmp(fs[0], "X") == 0 && n >= 2 && fs[1][0] == 'S') {
            imap_put(&g_ref_freed, strtoll(fs[1] + 1, NULL, 10), (void *)1);
        } else if (strcmp(fs[0], "H") == 0 && n >= 3) {
            /* a real handle the C runner read out of an I64 field of an earlier RESULT of this record and passed back
             * as a state (state_token): that word of those fields is the symbol, as an ESTIMATOR field's is. Real
             * handles are of this process only, so only this file's fields are looked at. */
            int64_t real = strtoll(fs[1], NULL, 10), sym = strtoll(fs[2], NULL, 10);
            for (int64_t i = 0; real != 0 && sym > 0 && i < nwide; ++i) {
                for (int64_t b = 0; b + 8 <= wide[i]->nbytes; b += 8) {
                    int64_t w;
                    memcpy(&w, wide[i]->data + b, 8);
                    if (w == real) {
                        memcpy(wide[i]->data + b, &sym, 8);
                        imap_put(&g_sym_known, sym, (void *)1);
                    }
                }
            }
        }
    }
    free(wide);
    free(line);
    fclose(f);
}

static void load_records(void) {
    g_buckets = (glue_entry **)calloc(NBUCKETS, sizeof(glue_entry *));
    if (g_buckets == NULL) abort();
    const char *paths = getenv("MOJOLEARN_GLUE_RECORDS");
    if (paths == NULL || !*paths) {
        fprintf(stderr, "glue stand-in: MOJOLEARN_GLUE_RECORDS names no record (tools/ops/glue_record.sh)\n");
        return;
    }
    char *copy = strdup(paths);
    for (char *p = strtok(copy, ":"); p; p = strtok(NULL, ":")) load_one(p);
    free(copy);
}

static glue_entry *find_key(const char *canon, const char *key) {
    if (g_buckets == NULL) return NULL;
    glue_entry *e = g_buckets[key_hash(canon, key) & (NBUCKETS - 1)];
    while (e && !(strcmp(e->canon, canon) == 0 && strcmp(e->key, key) == 0)) e = e->hnext;
    return e;
}

/* the i-th token of a key (a fresh copy), NULL past the end */
static char *nth_token(const char *s, int i) {
    const char *p = s;
    for (int k = 0; p && k < i; ++k) {
        p = strchr(p, GLUE_SEP);
        if (p) ++p;
    }
    if (p == NULL || (*p == 0 && i > 0)) return NULL;
    const char *end = strchr(p, GLUE_SEP);
    return field_dup(p, end ? (size_t)(end - p) : strlen(p));
}

static void clip(glue_sb *b, const char *s) {
    size_t n = strlen(s);
    if (n > 200) {
        sb_raw(b, s, 200);
        sb_str(b, "...");
    } else {
        sb_raw(b, s, n);
    }
}

/* `s` with every `from` replaced by `to` (a fresh copy) */
static char *replace_all(const char *s, const char *from, const char *to) {
    glue_sb b = {0};
    size_t fl = strlen(from);
    const char *p = s;
    for (const char *q; (q = strstr(p, from)) != NULL; p = q + fl) {
        sb_raw(&b, p, (size_t)(q - p));
        sb_str(&b, to);
    }
    sb_str(&b, p);
    return b.p ? b.p : strdup("");
}

/* TWINS (docs): the call names a state bound to several recorded symbols. The twins whose record holds this very call
 * stay its candidates; when ONE is left it is the state's, from now on. While several hold it (a read every twin's
 * record has alike: the class or the capabilities an adapter reads after each construction) the call is answered from
 * the first and the state stays unbound (the caller holds the lock).
 * (audit w120a: was bound to the FIRST twin holding the call: the Go adapter reads mojolearn_estimator_class after
 * every construction, so each state was bound to the first unbound twin, not its own case's, and its fit of the case's
 * own data then had no recorded twin) */
/* SEVERAL unbound twins in one call (w120b: a VotingClassifier made of two fresh states, an estimator list of
 * placeholders; bind_twin replaced the first alone, so no record held the call). The candidates are tried together,
 * each state a different symbol, in record order, at most TWIN_TRIES lookups; a state keeps the candidates some
 * matching assignment gives it and is bound when one is left; the call is answered from the first match (the caller
 * holds the lock). */
#define TWIN_MAX 8
#define TWIN_TRIES 200000   /* (was 20,000: a composite of two default states, LogisticRegression x GaussianNB, has
                             * as many assignments as their twins' product; every one is a hash lookup) */
#define TWIN_HEADS 4096   /* (the matching chains of one construction kept, heads_add; a case late in the record is still among them) */

/* THE TWINS OF A CONSTRUCTION'S ARGUMENTS (Go glue test, second execution: set_params on a VotingClassifier, an
 * IterativeImputer of a Ridge state, a conformal regressor of a held estimator; 3 lines, and the cases' later calls).
 * A construction whose state arguments are unbound twins matches the chains of SEVERAL assignments of them (each case
 * made its own LogisticRegression, GaussianNB and VotingClassifier alike). The new state was given the twins of the
 * FIRST matching chain alone (one symbol: bound at once), so its later calls were another case's. Now every matching
 * chain is kept (c->heads, with the symbols it gave the arguments), the new state's candidates are the symbols of all
 * of them, and the state remembers per candidate its arguments' symbols: when its own later call binds it, its
 * arguments are bound to that construction's symbols (bind_links), never to another case's. */
static void heads_add(glue_call *c, glue_entry *head, sinst *const *s, const int64_t *syms, int n) {
    if (c->cls != GLUE_NEW || n <= 0 || n > TWIN_MAX || c->nheads >= TWIN_HEADS) return;
    if (c->heads == NULL) {
        c->heads = (glue_entry **)calloc(TWIN_HEADS, sizeof(glue_entry *));
        c->twin_syms = (int64_t *)calloc((size_t)TWIN_HEADS * TWIN_MAX, sizeof(int64_t));
        if (c->heads == NULL || c->twin_syms == NULL) abort();
        c->ntwins = n;
        for (int i = 0; i < n; ++i) c->twin_handles[i] = s[i]->handle;
    }
    if (n != c->ntwins) return;
    for (int i = 0; i < n; ++i) c->twin_syms[c->nheads * c->ntwins + i] = syms[i];
    c->heads[c->nheads++] = head;
}

static void bind_links(sinst *s);

/* bind a twin to `sym` (one of its candidates), and the arguments of its construction with it (the caller holds the
 * lock) */
static void bind_to(sinst *s, int64_t sym) {
    s->sym = sym;
    imap_put(&g_sym_bound, sym, (void *)1);
    if (imap_get(&g_sym_first, sym) == NULL) imap_put(&g_sym_first, sym, s);   /* a handle answered back */
    free(s->cands);
    s->cands = NULL;
    s->ncands = 0;
    bind_links(s);
}

static void bind_links(sinst *s) {
    if (s->nlinks == 0) return;
    int j = 0;
    while (j < s->nlinks && s->link_sym[j] != s->sym) ++j;
    int64_t *vals = s->link_vals;
    int nargs = s->nlink_args, found = j < s->nlinks;
    int64_t handles[TWIN_MAX];
    memcpy(handles, s->link_handles, sizeof(int64_t) * (size_t)nargs);
    free(s->link_sym);
    s->link_sym = NULL;
    s->link_vals = NULL;
    s->nlinks = 0;
    for (int i = 0; found && i < nargs; ++i) {
        sinst *a = (sinst *)imap_get(&g_states, handles[i]);
        int64_t v = vals[j * nargs + i];
        if (a == NULL || a->ncands == 0 || imap_get(&g_sym_bound, v) != NULL) continue;
        int holds = 0;
        for (int k = 0; k < a->ncands && !holds; ++k) holds = a->cands[k] == v;
        if (holds) bind_to(a, v);
    }
    free(vals);
}
typedef struct {
    glue_call *c;
    int n;
    sinst *s[TWIN_MAX];
    int at[TWIN_MAX];
    char *seen[TWIN_MAX];   /* per state: 1 for each candidate index some match gave it */
    int64_t tries;
    glue_entry *first;
    char *first_key;
} twin_search;

static char *twin_key(twin_search *t, const char *key) {
    char *k = strdup(key);
    if (k == NULL) abort();
    for (int i = 0; i < t->n; ++i) {
        char from[48], to[48];
        snprintf(from, sizeof from, "S#%" PRId64 "@", t->s[i]->handle);
        snprintf(to, sizeof to, "S%" PRId64 "@", t->s[i]->cands[t->at[i]]);
        char *next = replace_all(k, from, to);
        free(k);
        k = next;
    }
    return k;
}

static void twin_try(twin_search *t, int depth) {
    if (t->tries >= TWIN_TRIES) return;
    if (depth == t->n) {
        t->tries++;
        char *k = twin_key(t, sb_cstr(&t->c->key));
        glue_entry *head = find_key(t->c->canon, k);
        if (head == NULL && t->c->has_alt) {
            char *a = twin_key(t, sb_cstr(&t->c->alt));
            head = find_key(t->c->canon, a);
            free(a);
        }
        if (head == NULL) {
            free(k);
            return;
        }
        int64_t syms[TWIN_MAX];
        for (int i = 0; i < t->n; ++i) {
            t->seen[i][t->at[i]] = 1;
            syms[i] = t->s[i]->cands[t->at[i]];
        }
        heads_add(t->c, head, t->s, syms, t->n);   /* (a construction: every matching chain, heads_add) */
        if (t->first == NULL) {
            t->first = head;
            t->first_key = k;
        } else {
            free(k);
        }
        return;
    }
    sinst *s = t->s[depth];
    for (int j = 0; j < s->ncands && t->tries < TWIN_TRIES; ++j) {
        int64_t sym = s->cands[j];
        if (!s->alias && imap_get(&g_sym_bound, sym) != NULL) continue;
        int taken = 0;
        for (int i = 0; i < depth; ++i) taken |= t->s[i]->cands[t->at[i]] == sym;
        if (taken) continue;
        t->at[depth] = j;
        twin_try(t, depth + 1);
    }
}

static glue_entry *bind_twins(glue_call *c, sinst **states, int n) {
    twin_search t;
    memset(&t, 0, sizeof t);
    t.c = c;
    t.n = n;
    for (int i = 0; i < n; ++i) {
        t.s[i] = states[i];
        t.seen[i] = (char *)calloc((size_t)states[i]->ncands, 1);
        if (t.seen[i] == NULL) abort();
    }
    twin_try(&t, 0);
    glue_entry *first = t.first;
    int all_bound = first != NULL;
    for (int i = 0; i < n; ++i) {
        sinst *s = t.s[i];
        if (first != NULL) {
            int kept = 0;
            for (int j = 0; j < s->ncands; ++j)
                if (t.seen[i][j]) s->cands[kept++] = s->cands[j];   /* in place, record order kept */
            s->ncands = kept;
            s->sym = s->cands[0];
            if (kept == 1) bind_to(s, s->sym);
            else all_bound = 0;
        }
        free(t.seen[i]);
    }
    if (all_bound) {
        sb_free(&c->key);
        sb_str(&c->key, t.first_key);
    }
    free(t.first_key);
    return first;
}

static glue_entry *bind_twin(glue_call *c) {
    /* the call's unbound twins: every "S#<handle>@" placeholder in its key (one: the rule below; several: bind_twins) */
    sinst *many[TWIN_MAX];
    int nmany = 0;
    for (const char *p = strstr(sb_cstr(&c->key), "S#"); p != NULL && nmany < TWIN_MAX; p = strstr(p + 2, "S#")) {
        int64_t h = strtoll(p + 2, NULL, 10);
        sinst *x = (sinst *)imap_get(&g_states, h);
        if (x == NULL || x->ncands == 0) continue;
        int dup = 0;
        for (int i = 0; i < nmany; ++i) dup |= many[i] == x;
        if (!dup) many[nmany++] = x;
    }
    if (nmany > 1) return bind_twins(c, many, nmany);
    sinst *s = (sinst *)imap_get(&g_states, c->pending);
    if (s == NULL || s->ncands == 0) return NULL;
    char from[48], to[48];
    snprintf(from, sizeof from, "S#%" PRId64 "@", s->handle);
    glue_entry *first = NULL;
    char *first_key = NULL;
    int kept = 0;
    for (int i = 0; i < s->ncands; ++i) {
        if (!s->alias && imap_get(&g_sym_bound, s->cands[i]) != NULL) continue;
        snprintf(to, sizeof to, "S%" PRId64 "@", s->cands[i]);
        char *k = replace_all(sb_cstr(&c->key), from, to);
        char *a = c->has_alt ? replace_all(sb_cstr(&c->alt), from, to) : NULL;
        glue_entry *head = find_key(c->canon, k);
        if (head == NULL && a != NULL) head = find_key(c->canon, a);
        free(a);
        if (head == NULL) {
            free(k);
            continue;
        }
        heads_add(c, head, &s, &s->cands[i], 1);   /* (a construction: every matching chain, heads_add) */
        s->cands[kept++] = s->cands[i];   /* in place: kept <= i, and nothing is written when none holds the call */
        if (first == NULL) {
            first = head;
            first_key = k;
        } else {
            free(k);
        }
    }
    if (first == NULL) return NULL;
    s->ncands = kept;
    s->sym = s->cands[0];
    if (kept == 1) {
        bind_to(s, s->sym);   /* (and its construction's arguments, bind_links) */
        sb_free(&c->key);
        sb_str(&c->key, first_key);
    }
    free(first_key);
    return first;
}

/* THE WORDS OF A DIFFERENCE: the recorded call of the same function nearest to this one (most leading arguments
 * equal, the same state first), and its first argument that differs */
/* a token with every state token of the twins in `cands` (and the unbound placeholder "S#<handle>@") written "S*@"
 * (a fresh copy): the words of a difference compare an unbound twin's call as if bound to any of its candidates */
static char *twin_norm(const char *s, int64_t handle, const int64_t *cands, int n) {
    glue_sb b = {0};
    const char *p = s;
    while (*p) {
        if (*p == 'S' && (p[1] == '#' || (p[1] >= '0' && p[1] <= '9'))) {
            const char *q = p + 1 + (p[1] == '#');
            char *end = NULL;
            long long v = strtoll(q, &end, 10);
            if (end != q && *end == '@') {
                int hit = p[1] == '#' ? v == handle : 0;
                for (int i = 0; !hit && p[1] != '#' && i < n; ++i) hit = cands[i] == v;
                if (hit) {
                    sb_str(&b, "S*@");
                    p = end + 1;
                    continue;
                }
            }
        }
        sb_raw(&b, p, 1);
        ++p;
    }
    return b.p ? b.p : strdup("");
}

static char *difference(glue_call *c) {
    /* (w120b: an unbound twin's call, "S#<handle>@<epoch>", differed from every recorded call in its FIRST token, so the
     * words named the state, never the argument that really differed: 87 of the first execution's mismatches) */
    int64_t *cands = NULL;
    int ncands = 0;
    int64_t pending = c->pending;
    if (pending != 0) {
        LOCK();
        sinst *s = (sinst *)imap_get(&g_states, pending);
        if (s != NULL && s->ncands > 0) {
            cands = (int64_t *)malloc(sizeof(int64_t) * (size_t)s->ncands);
            if (cands == NULL) abort();
            memcpy(cands, s->cands, sizeof(int64_t) * (size_t)s->ncands);
            ncands = s->ncands;
        }
        UNLOCK();
    }
    glue_sb w = {0};
    int k = 0;
    while (k < g_nfns && strcmp(g_fns[k].canon, c->canon) != 0) ++k;
    sb_add(&w, "call %" PRId64 " %s: ", c->seq, c->fn);
    if (k == g_nfns) {
        sb_str(&w, "the C reference made no call of this function (an adapter's own call: make the C runner or the "
                   "recorder's probes ask it, or ask what the C runner asks)");
        free(cands);
        return w.p;
    }
    glue_entry *best = NULL;
    int best_n = -1;
    for (glue_entry *e = g_fns[k].first; e; e = e->fnext) {
        int same = 0;
        for (int i = 0;; ++i) {
            char *a = nth_token(sb_cstr(&c->key), i), *b = nth_token(e->key, i);
            int eq = a && b && strcmp(a, b) == 0;
            if (!eq && a && b && ncands > 0) {
                char *na = twin_norm(a, pending, cands, ncands), *nb = twin_norm(b, pending, cands, ncands);
                eq = strcmp(na, nb) == 0;
                free(na);
                free(nb);
            }
            free(a);
            free(b);
            if (!eq) break;
            ++same;
        }
        if (same > best_n) {
            best_n = same;
            best = e;
        }
    }
    char *a = nth_token(sb_cstr(&c->key), best_n), *b = best ? nth_token(best->key, best_n) : NULL;
    if (a == NULL && b == NULL) {
        sb_str(&w, "the record has this call only with other kinds of value (docs: \"value kinds\")");
    } else {
        const char *aeq = a ? strchr(a, '=') : NULL, *beq = b ? strchr(b, '=') : NULL;
        if (a && aeq && b && beq && (aeq - a) == (beq - b) && strncmp(a, b, (size_t)(aeq - a)) == 0) {
            sb_str(&w, "argument ");
            sb_raw(&w, a, (size_t)(aeq - a));
            sb_str(&w, " is ");
            clip(&w, aeq + 1);
            sb_str(&w, ", the record has ");
            clip(&w, beq + 1);
        } else {
            sb_str(&w, "the call gives ");
            clip(&w, a ? a : "(no more arguments)");
            sb_str(&w, " where the record has ");
            clip(&w, b ? b : "(no more arguments)");
        }
    }
    free(a);
    free(b);
    free(cands);
    return w.p;
}

/* the value kinds of an entry against the call's: equal, or the call's kind untyped (the core decides it) */
static char *kinds_differ(glue_call *c, const glue_entry *e) {
    for (int i = 0;; ++i) {
        char *a = nth_token(sb_cstr(&c->detail), i), *b = nth_token(e->detail, i);
        if (a == NULL || b == NULL) {
            free(a);
            free(b);
            return NULL;
        }
        char *ca = strrchr(a, ':'), *cb = strrchr(b, ':');
        int64_t ka = ca ? strtoll(ca + 1, NULL, 10) : -1, kb = cb ? strtoll(cb + 1, NULL, 10) : -1;
        if (ka != kb && !(ka & MOJOLEARN_VALUE_UNTYPED)) {
            glue_sb w = {0};
            if (ca) *ca = 0;
            sb_add(&w, "call %" PRId64 " %s: value %s is of kind %" PRId64 ", the record has kind %" PRId64, c->seq,
                   c->fn, a, ka, kb);
            free(a);
            free(b);
            return w.p;
        }
        free(a);
        free(b);
    }
}

/* whether the call's value kinds differ from the entry's (kinds_differ, without its words) */
static int kinds_differ_quiet(glue_call *c, const glue_entry *e) {
    char *k = kinds_differ(c, e);
    int differ = k != NULL;
    free(k);
    return differ;
}

static void report_line(const char *text) {
    fprintf(stderr, "glue: MISMATCH %s\n", text);
    if (g_report != NULL) {
        LOCK();
        fprintf(g_report, "MISMATCH\t%s\n", text);
        fflush(g_report);
        UNLOCK();
    }
}
#endif

/* ---- begin / find / end ------------------------------------------------------------------------------------------ */

void glue_first_call(void);

void glue_begin(glue_call *c, const char *fn, const char *canon, int cls) {
    memset(c, 0, sizeof *c);
    glue_init();
    glue_first_call();
    c->fn = fn;
    c->canon = canon;
    c->cls = cls;
    c->probe = t_probe;
    LOCK();
    c->seq = ++g_seq;
    UNLOCK();
    sb_reserve(&c->key, 64);
    sb_reserve(&c->alt, 64);
    c->key.p[0] = 0;
    c->alt.p[0] = 0;
}

int64_t glue_lookup(glue_call *c) {
#ifdef GLUE_RECORDER
    (void)c;
    return 2;
#else
    LOCK();
    glue_entry *head = find_key(c->canon, sb_cstr(&c->key));
    if (head == NULL && c->has_alt) head = find_key(c->canon, sb_cstr(&c->alt));
    if (head == NULL && c->pending != 0) head = bind_twin(c);
    c->head = head;
    glue_entry *e = NULL;
    if (head != NULL) {
        /* the chain's calls in record order; past its end, its last one (a read asked more often than the C runner
         * asked it; a construction made more often: an alias of the last one's state) */
        int64_t at = head->cursor < head->length ? head->cursor : head->length - 1;
        e = head;
        for (int64_t i = 0; i < at && e->next; ++i) e = e->next;
        /* THE VALUE KINDS IN ONE CHAIN (Go glue test, second execution: 3 lines). A chain holds the calls of one key,
         * and numbers are keyed by value, so LeavePOut(p=2) and LeavePOut(p=2.0) of two cases are one chain, told apart
         * by their kinds alone. Served by position, an adapter that made them in another order (its cases run in
         * parallel) was answered the other case's call and refused for its kind. The call takes the first entry from
         * its position on (then from the chain's start) whose kinds are its own; only when none is, the positional one
         * is answered and its kind difference reported. */
        if (kinds_differ_quiet(c, e)) {
            glue_entry *f = e->next;
            while (f != NULL && kinds_differ_quiet(c, f)) f = f->next;
            if (f == NULL)
                for (f = head; f != NULL && f != e && kinds_differ_quiet(c, f); f = f->next) {}
            if (f != NULL && f != e) e = f;
        }
        head->cursor++;
    }
    UNLOCK();
    if (e == NULL) {
        c->mismatch = difference(c);
        return 2;
    }
    char *k = kinds_differ(c, e);
    if (k != NULL) {
        c->mismatch = k;
        return 2;
    }
    c->entry = e;
    return e->rc;
#endif
}

int glue_answered(glue_call *c, int64_t rc) {
#ifdef GLUE_RECORDER
    (void)c;
    return rc == 0 || rc == MOJOLEARN_NOTICED;
#else
    (void)rc;
    return c->entry != NULL && (c->entry->rc == 0 || c->entry->rc == MOJOLEARN_NOTICED);
#endif
}

/* the bytes of `key` with the state token's epoch left out (a mutation's identity: a repeat does not move it) */
static char *mut_identity(glue_call *c) {
    const char *k = sb_cstr(&c->key);
    size_t n = strlen(k);
    if (c->state_pos == 0 || c->state_pos + c->state_len > n) return strdup(k);
    char *out = (char *)malloc(n + 1);
    if (out == NULL) abort();
    memcpy(out, k, c->state_pos);
    memcpy(out + c->state_pos, k + c->state_pos + c->state_len, n - c->state_pos - c->state_len + 1);
    return out;
}

static void call_free(glue_call *c) {
    sb_free(&c->key);
    sb_free(&c->alt);
    sb_free(&c->detail);
    sb_free(&c->outs);
    free((void *)c->mismatch);
    c->mismatch = NULL;
    free(c->heads);
    free(c->twin_syms);
    c->heads = NULL;
    c->twin_syms = NULL;
    c->nheads = 0;
}

static void capture_error_model(int64_t *model);

int64_t glue_end(glue_call *c, int64_t rc) {
#ifdef GLUE_RECORDER
    int64_t epoch_after = 0;
    if (c->state_inst != 0) {
        LOCK();
        sinst *s = (sinst *)imap_get(&g_states, c->state_inst);
        if (s != NULL) {
            if (c->cls == GLUE_MUT) {
                char *id = mut_identity(c);
                if (s->last_mut == NULL || strcmp(s->last_mut, id) != 0) {
                    s->epoch++;
                    free(s->last_mut);
                    s->last_mut = id;
                } else {
                    free(id);
                }
            }
            epoch_after = s->epoch;
        }
        UNLOCK();
    }
    char *err = NULL;
    int64_t err_len = 0, err_model = 0;
    if (rc != 0 && rc != MOJOLEARN_NOTICED) {
        int64_t (*last)(char *, int64_t) = (int64_t (*)(char *, int64_t))glue_real("mojolearn_core_last_error");
        err_len = last(NULL, 0);
        err = (char *)malloc((size_t)err_len + 1);
        if (err == NULL) abort();
        last(err, err_len + 1);
        capture_error_model(&err_model);
        set_error(err, (size_t)err_len, err_model);   /* the C runner reads it back from here (record mode) */
    }
    write_entry(c, rc, epoch_after, err, (size_t)err_len, err_model);
    free(err);
    call_free(c);
    return rc;
#else
    if (c->entry == NULL) {
        const char *why = c->mismatch ? c->mismatch : "no recorded call";
        report_line(why);
        LOCK();
        g_mismatches++;
        UNLOCK();
        refuse(2, "glue stand-in: %s", why);
        call_free(c);
        return 2;
    }
    glue_entry *e = c->entry;
    LOCK();
    g_served++;
    if (c->cls == GLUE_MUT && c->state_inst != 0) {
        sinst *s = (sinst *)imap_get(&g_states, c->state_inst);
        if (s != NULL) s->epoch = e->epoch_after;
    }
    UNLOCK();
    int64_t out = e->rc;
    if (out != 0 && out != MOJOLEARN_NOTICED) {
        const char *t = e->err ? e->err : "";
        set_error(t, strlen(t), e->err_model);
    }
    if (out == MOJOLEARN_NOTICED && strcmp(c->canon, "member.op") == 0 && !c->asked_notices) out = 0;
    if (c->rc_override) out = c->rc_override;
    call_free(c);
    return out;
#endif
}

/* ---- outputs ----------------------------------------------------------------------------------------------------- */

static void out_kv(glue_call *c, const char *name) {
    if (c->outs.n) {
        char sep = GLUE_SEP;
        sb_raw(&c->outs, &sep, 1);
    }
    sb_str(&c->outs, name);
    sb_str(&c->outs, "=");
}

static double parse_num(const char *s) {
    if (strncmp(s, "nan", 3) == 0) {
        uint64_t bits = strtoull(s + 3, NULL, 16);
        double d;
        memcpy(&d, &bits, 8);
        return d;
    }
    if (strcmp(s, "-0") == 0) return -0.0;
    return strtod(s, NULL);
}

#ifndef GLUE_RECORDER
/* the recorded output `name` of the call's entry (a fresh copy), NULL when the C runner did not read it */
static char *rec_out(glue_call *c, const char *name) { return c->entry ? outs_get(c->entry->outs, name) : NULL; }

/* whether the entry wrote no first dst (none recorded, or the C reference's NULL "-") */
static int rec_dst_none(glue_call *c) {
    char *v = rec_out(c, "dsts.0");
    int none = v == NULL || strcmp(v, "-") == 0;
    free(v);
    return none;
}

/* THE PLAIN FIT'S UNASKED OUTPUTS (w120b, the Go glue test's first execution: 352 + 323 mismatches). The C runner fits
 * through mojolearn_member_fit, which has no `value` and no `result` parameter; every adapter fits through
 * mojolearn_member_call_named (mojolearn_core.h, lane behind-c-a E1: "ONE CALL ENTRY: every fit, partial step and call
 * an adapter makes is this call"; a plain fit "is taken here with result NULL": it keeps no RESULT and answers no
 * number). The three entries are one call (member.op), so an entry recorded from mojolearn_member_fit answers an
 * adapter's fit: its value left as the adapter set it (nothing is written) and its RESULT 0.
 *
 * Second execution (37 + 1 left): the first rule took only entries recorded FROM mojolearn_member_fit. The C runner
 * also calls mojolearn_member_call (capi_smoke.c: a predict or transform, `value` NULL) and many C smoke helpers call
 * mojolearn_member_call_named with value NULL for a PREDICT / TRANSFORM / NAMES (smoke_p3fcst.h, smoke_lent.h, ...)
 * or with result NULL for a plain fit. The rule is the header's, by operation, whichever entry recorded it:
 *   value: "*value receives SCORE's value (value may be NULL for every other op)" (mojolearn_member_call; call_named
 *     "op, x, y, weights, flags and value as mojolearn_member_call"): for any op but SCORE the core writes nothing, so a
 *     NULL in the record answers the adapter's value unwritten. A SCORE whose C reference passed NULL is still a
 *     mismatch (its number was never read).
 *   result: "a plain fit (query 0) ... is taken here with result NULL" and a partial fit keeps none: for those the
 *     RESULT is 0. Any other call whose C reference passed result NULL is still a mismatch.
 * These are outputs the core never writes for that operation, not arguments: no argument passes that would not. */
static int value_unwritten(const glue_call *c) {
    return c->entry != NULL && strcmp(c->canon, "member.op") == 0 && c->op != MOJOLEARN_OP_SCORE;
}

static int plain_fit_entry(const glue_call *c) {
    if (c->entry == NULL || strcmp(c->canon, "member.op") != 0) return 0;
    if (strcmp(c->entry->fn, "mojolearn_member_fit") == 0) return 1;
    return (c->op == MOJOLEARN_OP_FIT && c->query == 0) || c->op == MOJOLEARN_OP_PARTIAL_FIT;
}

static void out_missing(glue_call *c, const char *name, const char *why) {
    glue_sb w = {0};
    sb_add(&w, "call %" PRId64 " %s: output %s %s", c->seq, c->fn, name, why);
    report_line(sb_cstr(&w));
    LOCK();
    g_mismatches++;
    UNLOCK();
    refuse(2, "glue stand-in: %s", sb_cstr(&w));
    c->rc_override = 2;
    sb_free(&w);
}
#endif

void go_i64(glue_call *c, const char *name, int64_t *p) {
#ifdef GLUE_RECORDER
    out_kv(c, name);
    if (p) sb_add(&c->outs, "i%" PRId64, *p);
    else sb_str(&c->outs, "-");
#else
    if (p == NULL) return;
    char *v = rec_out(c, name);
    if (v != NULL && v[0] == 'i') *p = strtoll(v + 1, NULL, 10);
    else if (v == NULL || strcmp(v, "-") == 0) out_missing(c, name, "was not read by the C reference");
    free(v);
#endif
}

void go_f64(glue_call *c, const char *name, double *p) {
#ifdef GLUE_RECORDER
    out_kv(c, name);
    if (p) {
        sb_str(&c->outs, "f");
        sb_num(&c->outs, *p);
    } else {
        sb_str(&c->outs, "-");
    }
#else
    if (p == NULL) return;
    char *v = rec_out(c, name);
    if (v != NULL && v[0] == 'f') *p = parse_num(v + 1);
    else if ((v == NULL || strcmp(v, "-") == 0) && value_unwritten(c)) {
        /* no SCORE: the core writes no number (value_unwritten); "-" is a C reference's NULL value (member_call) */
    }
    else out_missing(c, name, "was not read by the C reference");
    free(v);
#endif
}

void go_words(glue_call *c, const char *name, int64_t *p, int64_t n) {
#ifdef GLUE_RECORDER
    out_kv(c, name);
    if (p == NULL) {
        sb_str(&c->outs, "-");
        return;
    }
    sb_str(&c->outs, "w");
    for (int64_t i = 0; i < n; ++i) sb_add(&c->outs, i ? ",%" PRId64 : "%" PRId64, p[i]);
#else
    if (p == NULL) return;
    char *v = rec_out(c, name);
    if (v == NULL || v[0] != 'w') {
        out_missing(c, name, "was not read by the C reference");
        free(v);
        return;
    }
    const char *q = v + 1;
    for (int64_t i = 0; i < n && *q; ++i) {
        char *end;
        p[i] = strtoll(q, &end, 10);
        q = *end == ',' ? end + 1 : end;
    }
    free(v);
#endif
}

void go_doubles(glue_call *c, const char *name, double *p, int64_t n) {
#ifdef GLUE_RECORDER
    out_kv(c, name);
    if (p == NULL) {
        sb_str(&c->outs, "-");
        return;
    }
    sb_str(&c->outs, "g");
    for (int64_t i = 0; i < n; ++i) {
        if (i) sb_str(&c->outs, ",");
        sb_num(&c->outs, p[i]);
    }
#else
    if (p == NULL) return;
    char *v = rec_out(c, name);
    if (v == NULL || v[0] != 'g') {
        out_missing(c, name, "was not read by the C reference");
        free(v);
        return;
    }
    char *q = v + 1;
    for (int64_t i = 0; i < n && *q; ++i) {
        char *comma = strchr(q, ',');
        if (comma) *comma = 0;
        p[i] = parse_num(q);
        if (!comma) break;
        q = comma + 1;
    }
    free(v);
#endif
}

/* THE TEXT BUFFER PROTOCOL (capi/mojolearn_core.h): *length first; buf NULL asks the length; a short buffer refused,
 * nothing written (`truncates`: the entries that copy cap - 1 bytes instead: mojolearn_estimator_name, _function_name) */
void go_text(glue_call *c, const char *name, char *buf, int64_t cap, int64_t *length, int truncates) {
#ifdef GLUE_RECORDER
    out_kv(c, name);
    int64_t len = length ? *length : (buf && cap > 0 ? (int64_t)strnlen(buf, (size_t)cap) : -1);
    if (buf != NULL && len >= 0 && (len < cap || (truncates && cap > 0))) {
        int64_t have = len < cap ? len : cap - 1;
        if (have == len) {
            sb_str(&c->outs, "t");
            sb_esc(&c->outs, buf, (size_t)len);
            return;
        }
    }
    sb_add(&c->outs, "l%" PRId64, len);
#else
    char *v = rec_out(c, name);
    if (v == NULL) {
        if (buf != NULL || length != NULL) out_missing(c, name, "was not read by the C reference");
        return;
    }
    if (v[0] == 'l') {
        int64_t len = strtoll(v + 1, NULL, 10);
        if (length) *length = len;
        if (buf != NULL && cap > 0) out_missing(c, name, "was sized by the C reference, never read whole");
        free(v);
        return;
    }
    size_t n = 0;
    char *text = unesc(v + 1, strlen(v + 1), &n);
    if (length) *length = (int64_t)n;
    if (buf != NULL) {
        if (cap > (int64_t)n) {
            memcpy(buf, text, n);
            buf[n] = 0;
        } else if (truncates && cap > 0) {
            memcpy(buf, text, (size_t)cap - 1);
            buf[cap - 1] = 0;
        } else {
            c->rc_override = refuse(2, "%s: a buffer of %lld bytes is short for the %lld bytes of %s and its NUL", c->fn,
                                    (long long)cap, (long long)n, name);
        }
    }
    free(text);
    free(v);
#endif
}

/* binary bytes by the two-call protocol (a model file, a state blob) */
void go_bytes(glue_call *c, const char *name, void *buf, int64_t cap, int64_t *length) {
#ifdef GLUE_RECORDER
    out_kv(c, name);
    int64_t len = length ? *length : -1;
    if (buf != NULL && len >= 0 && len <= cap) {
        sb_str(&c->outs, "b");
        sb_hex(&c->outs, buf, (size_t)len);
    } else {
        sb_add(&c->outs, "l%" PRId64, len);
    }
#else
    char *v = rec_out(c, name);
    if (v == NULL) {
        out_missing(c, name, "was not read by the C reference");
        return;
    }
    if (v[0] == 'l') {
        int64_t len = strtoll(v + 1, NULL, 10);
        if (length) *length = len;
        if (buf != NULL) out_missing(c, name, "was sized by the C reference, never copied");
        free(v);
        return;
    }
    size_t hl = strlen(v + 1);
    int64_t len = (int64_t)(hl / 2);
    if (length) *length = len;
    if (buf != NULL) {
        if (cap >= len) unhex(v + 1, hl, (unsigned char *)buf);
        else c->rc_override = refuse(2, "%s: a buffer of %lld bytes is short for %lld", c->fn, (long long)cap,
                                     (long long)len);
    }
    free(v);
#endif
}

void glue_new_state_hook(int64_t state) {
#ifdef GLUE_RECORDER
    if (state != 0 && g_index_base != 0) {
        int64_t (*base)(int64_t, int64_t) = (int64_t (*)(int64_t, int64_t))glue_real("mojolearn_estimator_index_base");
        base(state, g_index_base);
    }
#else
    (void)state;
#endif
}

void go_new_state(glue_call *c, const char *name, int64_t *p) {
#ifdef GLUE_RECORDER
    out_kv(c, name);
    if (p == NULL || *p == 0) {
        sb_str(&c->outs, "i0");
        return;
    }
    LOCK();
    sinst *s = rec_state(*p);
    UNLOCK();
    sb_add(&c->outs, "S%" PRId64, s->sym);
    glue_new_state_hook(*p);
#else
    if (p == NULL) return;
    char *v = rec_out(c, name);
    if (v != NULL && v[0] == 'S') {
        /* the twins: every symbol the chain of this very construction answered, not bound yet */
        static int64_t cands[TWIN_HEADS];   /* (under the lock) */
        static int from[TWIN_HEADS];   /* the heads index each candidate came from (-1: the one chain) */
        int n = 0;
        LOCK();
        /* (a construction of unbound twin arguments: the chains of every assignment that matched, heads_add) */
        int nchains = c->nheads > 1 ? c->nheads : 1;
        /* pass 0: the twins not taken; pass 1 (none left: the construction made again, sinst.alias): every symbol */
        int alias = 0;
        for (int pass = 0; pass < 2 && n == 0; ++pass) {
            alias = pass;
            for (int h = 0; h < nchains; ++h) {
                glue_entry *chain = c->nheads > 1 ? c->heads[h] : c->head;
                for (glue_entry *e = chain; e != NULL && n < TWIN_HEADS; e = e->next) {
                    char *w = outs_get(e->outs, name);
                    if (w != NULL && w[0] == 'S') {
                        int64_t sym = strtoll(w + 1, NULL, 10);
                        int dup = 0;
                        for (int i = 0; i < n && !dup; ++i) dup = cands[i] == sym;
                        if (!dup && (pass == 1 || imap_get(&g_sym_bound, sym) == NULL)) {
                            from[n] = c->nheads > 1 ? h : -1;
                            cands[n++] = sym;
                        }
                    }
                    free(w);
                }
            }
        }
        sinst *s;
        if (n > 1) {
            s = sinst_new(++g_alias_next, cands[0]);
            s->alias = alias;
            s->cands = (int64_t *)malloc(sizeof(int64_t) * (size_t)n);
            if (s->cands == NULL) abort();
            memcpy(s->cands, cands, sizeof(int64_t) * (size_t)n);
            s->ncands = n;
            s->owned = 1;
            g_live_owned++;
        } else {
            s = rep_new_state(n == 1 ? cands[0] : strtoll(v + 1, NULL, 10));
            imap_put(&g_sym_bound, s->sym, (void *)1);
        }
        if (c->nheads > 1 && n >= 1) {
            /* per candidate, the symbols its construction gave the twin arguments (bind_links) */
            s->nlinks = n;
            s->nlink_args = c->ntwins;
            memcpy(s->link_handles, c->twin_handles, sizeof(int64_t) * (size_t)c->ntwins);
            s->link_sym = (int64_t *)malloc(sizeof(int64_t) * (size_t)n);
            s->link_vals = (int64_t *)malloc(sizeof(int64_t) * (size_t)n * (size_t)c->ntwins);
            if (s->link_sym == NULL || s->link_vals == NULL) abort();
            for (int j = 0; j < n; ++j) {
                s->link_sym[j] = cands[j];
                memcpy(&s->link_vals[j * c->ntwins], &c->twin_syms[from[j] * c->ntwins],
                       sizeof(int64_t) * (size_t)c->ntwins);
            }
            if (n == 1) bind_links(s);   /* one candidate left: its arguments are its construction's now */
        }
        UNLOCK();
        *p = s->handle;
    } else if (v != NULL && v[0] == 'i') {
        *p = strtoll(v + 1, NULL, 10);
    } else {
        out_missing(c, name, "was not answered to the C reference");
    }
    free(v);
#endif
}

/* a handle the call answers BACK (one the caller gave: get_param's *handle; or a lent ARRAY's address, which is the
 * caller's own memory: answered 0 here, docs "limits") */
void go_state_word(glue_call *c, const char *name, int64_t *p) {
#ifdef GLUE_RECORDER
    out_kv(c, name);
    if (p == NULL) {
        sb_str(&c->outs, "-");
        return;
    }
    LOCK();
    sinst *s = (sinst *)imap_get(&g_states, *p);
    UNLOCK();
    if (*p != 0 && s != NULL && s->live) sb_add(&c->outs, "S%" PRId64, s->sym);
    else sb_add(&c->outs, "i%" PRId64, *p == 0 ? (int64_t)0 : (int64_t)-1);
#else
    if (p == NULL) return;
    char *v = rec_out(c, name);
    if (v != NULL && v[0] == 'S') {
        int64_t sym = strtoll(v + 1, NULL, 10);
        LOCK();
        sinst *s = (sinst *)imap_get(&g_sym_first, sym);
        UNLOCK();
        *p = s ? s->handle : sym;
    } else {
        *p = 0;
    }
    free(v);
#endif
}

/* ---- arrays written into a caller's buffer (the stand-in's answer in the caller's dtype and layout) ---- */

#ifndef GLUE_RECORDER
/* rec (dtype, rank, ext, C-order bytes) into dst laid out by `word` (its dtype or -1 as stored, column-major bit,
 * or a writable strided descriptor) holding `cap` bytes (-1: unknown); returns 0 or a refusal */
static int64_t write_array(glue_call *c, void *dst, int64_t word, int64_t cap, int64_t rdt, int rrank,
                           const int64_t *rext, const unsigned char *bytes, int64_t nbytes) {
    if (dst == NULL) return 0;
    int64_t res = esize(rdt);
    if (rdt == MOJOLEARN_DTYPE_NONE) return 0;
    if (rdt == MOJOLEARN_DTYPE_TEXT || (word >= 0 && (word & 255) == MOJOLEARN_DTYPE_TEXT)) {
        if (cap >= 0 && cap < nbytes) return refuse(2, "%s: a buffer of %lld bytes is short for %lld", c->fn,
                                                     (long long)cap, (long long)nbytes);
        memcpy(dst, bytes, (size_t)nbytes);
        return 0;
    }
    int64_t count = res ? nbytes / res : 0;
    if (word >= 0 && (word & MOJOLEARN_LAYOUT_STRIDED)) {
        const mojolearn_strided *d = (const mojolearn_strided *)dst;
        int64_t ext[8] = {d->extent0, d->extent1, d->extent2, d->extent3, d->extent4, d->extent5, d->extent6, d->extent7};
        int64_t st[8] = {d->stride0, d->stride1, d->stride2, d->stride3, d->stride4, d->stride5, d->stride6, d->stride7};
        if (count_of((int)d->rank, ext) != count) {
            return refuse(2, "%s: the described dst holds %lld elements, the answer %lld", c->fn,
                          (long long)count_of((int)d->rank, ext), (long long)count);
        }
        int64_t ddt = d->dtype, des = esize(ddt);
        int64_t idx[8] = {0};
        for (int64_t i = 0; i < count; ++i) {
            int64_t off = 0;
            for (int a = 0; a < d->rank; ++a) off += idx[a] * st[a];
            const unsigned char *src = bytes + i * res;
            unsigned char *out = (unsigned char *)(intptr_t)d->data + off;
            if (ddt == rdt) memcpy(out, src, (size_t)des);
            else put_elem(out, ddt, elem_d(src, rdt), elem_i(src, rdt), is_int_dt(rdt));
            for (int a = (int)d->rank - 1; a >= 0; --a) {
                if (++idx[a] < ext[a]) break;
                idx[a] = 0;
            }
        }
        return 0;
    }
    int64_t ddt = word < 0 ? rdt : (word & 255);
    int column = word >= 0 && (word & MOJOLEARN_LAYOUT_COLUMN_MAJOR) && rrank >= 2;
    int cplx = rdt == MOJOLEARN_DTYPE_C64 || rdt == MOJOLEARN_DTYPE_C128;
    if (cplx && (ddt == MOJOLEARN_DTYPE_F32 || ddt == MOJOLEARN_DTYPE_F64)) {
        int64_t pdt = rdt == MOJOLEARN_DTYPE_C64 ? MOJOLEARN_DTYPE_F32 : MOJOLEARN_DTYPE_F64, pes = res / 2;
        if (cap >= 0 && cap < 2 * count * esize(ddt)) return refuse(2, "%s: a buffer of %lld bytes is short", c->fn,
                                                                    (long long)cap);
        for (int64_t i = 0; i < 2 * count; ++i) {
            put_elem((unsigned char *)dst + i * esize(ddt), ddt, elem_d(bytes + i * pes, pdt), 0, 0);
        }
        return 0;
    }
    int64_t des = esize(ddt);
    if (des == 0) return refuse(1, "TypeError: %s: an answer of dtype %lld is not read as dtype %lld", c->fn,
                                (long long)rdt, (long long)ddt);
    if (cap >= 0 && cap < count * des) return refuse(2, "%s: a buffer of %lld bytes is short for %lld", c->fn,
                                                     (long long)cap, (long long)(count * des));
    int64_t idx[8] = {0};
    for (int64_t i = 0; i < count; ++i) {
        int64_t at = i;
        if (column) {
            int64_t mul = 1;
            at = 0;
            for (int a = 0; a < rrank; ++a) {
                at += idx[a] * mul;
                mul *= rext[a];
            }
            for (int a = rrank - 1; a >= 0; --a) {
                if (++idx[a] < rext[a]) break;
                idx[a] = 0;
            }
        }
        const unsigned char *src = bytes + i * res;
        unsigned char *out = (unsigned char *)dst + at * des;
        if (ddt == rdt) memcpy(out, src, (size_t)des);
        else if (cplx && (ddt == MOJOLEARN_DTYPE_C64 || ddt == MOJOLEARN_DTYPE_C128)) {
            int64_t pdt = rdt == MOJOLEARN_DTYPE_C64 ? MOJOLEARN_DTYPE_F32 : MOJOLEARN_DTYPE_F64;
            int64_t qdt = ddt == MOJOLEARN_DTYPE_C64 ? MOJOLEARN_DTYPE_F32 : MOJOLEARN_DTYPE_F64;
            put_elem(out, qdt, elem_d(src, pdt), 0, 0);
            put_elem(out + des / 2, qdt, elem_d(src + res / 2, pdt), 0, 0);
        } else {
            put_elem(out, ddt, elem_d(src, rdt), elem_i(src, rdt), is_int_dt(rdt));
        }
    }
    return 0;
}

/* an "A<dtype>:<e0,..>:<hex>" token parsed; *bytes owned by the caller */
static int parse_array(const char *v, int64_t *dt, int *rank, int64_t *ext, unsigned char **bytes, int64_t *nbytes) {
    if (v == NULL || v[0] != 'A') return 0;
    char *end;
    *dt = strtoll(v + 1, &end, 10);
    if (*end != ':') return 0;
    const char *q = end + 1;
    *rank = 0;
    while (*q && *q != ':') {
        if (*rank < 8) ext[(*rank)++] = strtoll(q, &end, 10);
        else strtoll(q, &end, 10);
        q = *end == ',' ? end + 1 : end;
    }
    if (*q != ':') return 0;
    ++q;
    size_t hl = strlen(q);
    *nbytes = (int64_t)(hl / 2);
    *bytes = (unsigned char *)malloc(hl / 2 + 1);
    if (*bytes == NULL) abort();
    unhex(q, hl, *bytes);
    return 1;
}
#endif

#ifdef GLUE_RECORDER
/* the C-order bytes of a dense dst of `word` and extents (column-major gathered) */
static void capture_dense(glue_sb *outs, const void *dst, int64_t word, int rank, const int64_t *ext) {
    if (word < 0) {
        sb_str(outs, "-");   /* a dst with no dtype word: nothing the record can read back */
        return;
    }
    if (word & MOJOLEARN_LAYOUT_STRIDED) {
        const mojolearn_strided *d = (const mojolearn_strided *)dst;
        int64_t n = 0, e[8];
        int r = 0;
        unsigned char *b = strided_bytes(d, &n, e, &r);
        sb_add(outs, "A%" PRId64 ":", d->dtype);
        for (int a = 0; a < r; ++a) sb_add(outs, a ? ",%" PRId64 : "%" PRId64, e[a]);
        sb_str(outs, ":");
        if (b) sb_hex(outs, b, (size_t)n);
        free(b);
        return;
    }
    int64_t dt = word & 255, es = esize(dt), count = count_of(rank, ext);
    sb_add(outs, "A%" PRId64 ":", dt);
    for (int a = 0; a < rank; ++a) sb_add(outs, a ? ",%" PRId64 : "%" PRId64, ext[a]);
    sb_str(outs, ":");
    if (dst == NULL || count == 0) return;
    if (!(word & MOJOLEARN_LAYOUT_COLUMN_MAJOR) || rank < 2) {
        sb_hex(outs, dst, (size_t)(count * es));
        return;
    }
    unsigned char *tmp = (unsigned char *)malloc((size_t)(count * es));
    if (tmp == NULL) abort();
    int64_t idx[8] = {0};
    for (int64_t i = 0; i < count; ++i) {
        int64_t at = 0, mul = 1;
        for (int a = 0; a < rank; ++a) {
            at += idx[a] * mul;
            mul *= ext[a];
        }
        memcpy(tmp + i * es, (const unsigned char *)dst + at * es, (size_t)es);
        for (int a = rank - 1; a >= 0; --a) {
            if (++idx[a] < ext[a]) break;
            idx[a] = 0;
        }
    }
    sb_hex(outs, tmp, (size_t)(count * es));
    free(tmp);
}
#endif

/* a member operation's dst: rows x cols (cols 0: a vector of rows) of the word's dtype and layout */
void go_dst(glue_call *c, const char *name, void *dst, int64_t rows, int64_t cols, int64_t word) {
    int rank = cols > 0 ? 2 : 1;
    int64_t ext[2] = {rows, cols};
    if (dst != NULL) {
        c->dsts_given = 1;
        c->given_mask |= 1;
    }
#ifdef GLUE_RECORDER
    out_kv(c, name);
    if (dst == NULL) sb_str(&c->outs, "-");
    else capture_dense(&c->outs, dst, word, rank, ext);
#else
    if (dst == NULL) return;
    char *v = rec_out(c, name);
    int64_t dt, e[8], nb;
    int r;
    unsigned char *bytes = NULL;
    if (!parse_array(v, &dt, &r, e, &bytes, &nb)) {
        out_missing(c, name, "is no array the C reference was answered");
    } else {
        int64_t n_have = word >= 0 && (word & MOJOLEARN_LAYOUT_STRIDED) ? -1 : count_of(rank, ext);
        if (n_have >= 0 && n_have != count_of(r, e) && esize(dt) > 0) {
            out_missing(c, name, "is of another element count than the C reference's dst");
        } else {
            int64_t rc = write_array(c, dst, word, -1, dt, r, e, bytes, nb);
            if (rc) c->rc_override = rc;
        }
    }
    free(bytes);
    free(v);
#endif
}

/* an attribute- or export-like dst: its shape is the call's own *rows / *cols / *dtype outputs (read before it) */
void go_dst_sized(glue_call *c, const char *name, void *dst, int64_t dst_bytes, int64_t word, const int64_t *rows,
                  const int64_t *cols, const int64_t *dtype) {
#ifdef GLUE_RECORDER
    out_kv(c, name);
    if (dst == NULL || rows == NULL || cols == NULL || dtype == NULL) {
        sb_str(&c->outs, "-");
        return;
    }
    int64_t stored = *dtype;
    int64_t dt = word < 0 ? stored : (word & 255);
    if (dt == MOJOLEARN_DTYPE_TEXT || stored == MOJOLEARN_DTYPE_TEXT) {
        sb_add(&c->outs, "A%d:%" PRId64 ":", MOJOLEARN_DTYPE_TEXT, *cols);
        sb_hex(&c->outs, dst, (size_t)*cols);
        return;
    }
    if (stored == MOJOLEARN_DTYPE_NONE) {
        sb_add(&c->outs, "A%d::", MOJOLEARN_DTYPE_NONE);
        return;
    }
    int64_t r = *rows, k = *cols == MOJOLEARN_COLS_ZERO_WIDTH ? 0 : *cols;
    int64_t ext[2] = {r, k};
    capture_dense(&c->outs, dst, word < 0 ? dt : ((word & ~(int64_t)255) | dt), 2, ext);
#else
    if (dst == NULL) return;
    char *v = rec_out(c, name);
    int64_t dt, e[8], nb;
    int r;
    unsigned char *bytes = NULL;
    if (!parse_array(v, &dt, &r, e, &bytes, &nb)) out_missing(c, name, "was not copied by the C reference");
    else {
        int64_t rc = write_array(c, dst, word, dst_bytes, dt, r, e, bytes, nb);
        if (rc) c->rc_override = rc;
    }
    (void)rows;
    (void)cols;
    (void)dtype;
    free(bytes);
    free(v);
#endif
}

#ifndef GLUE_RECORDER
static rmodel *model_of(int64_t sym) { return (rmodel *)imap_get(&g_models, sym); }
static rfield *field_named(rmodel *m, const char *name);
static int output_name(int64_t function, int64_t k, char *buf, size_t cap);
#endif

/* several dsts (a method's outputs, a function's): "<name>.<k>" each; a dst the C runner kept in a RESULT is answered
 * from that RESULT's public field k (the core's output order) */
void go_dsts(glue_call *c, const char *name, int64_t n, void *const *dsts, const int64_t *ranks,
             const int64_t *const *shapes, const int64_t *dtypes) {
    for (int64_t k = 0; k < n; ++k) {
        char nm[96];
        snprintf(nm, sizeof nm, "%s.%" PRId64, name, k);
        void *dst = dsts ? dsts[k] : NULL;
        int rank = ranks ? (int)ranks[k] : 0;
        int64_t ext[8] = {0};
        for (int a = 0; a < rank && a < 8 && shapes && shapes[k]; ++a) ext[a] = shapes[k][a];
        int64_t word = dtypes ? dtypes[k] : -1;
        if (dst != NULL) {
            c->dsts_given = 1;
            if (k < 64) c->given_mask |= (uint64_t)1 << k;
        }
#ifdef GLUE_RECORDER
        out_kv(c, nm);
        if (dst == NULL) sb_str(&c->outs, "-");
        else capture_dense(&c->outs, dst, word, rank, ext);
#else
        if (dst == NULL) continue;
        char *v = rec_out(c, nm);
        int64_t dt, e[8], nb;
        int r;
        unsigned char *bytes = NULL;
        if (parse_array(v, &dt, &r, e, &bytes, &nb)) {
            int64_t rc = write_array(c, dst, word, -1, dt, r, e, bytes, nb);
            if (rc) c->rc_override = rc;
        } else {
            /* the C runner asked a RESULT where this caller hands a dst: the field of output k (a function's by the
             * output's name, a method's the public field k, the core's output order) */
            char *rv = rec_out(c, "result");
            rmodel *m = (rv && rv[0] == 'R') ? model_of(strtoll(rv + 1, NULL, 10)) : NULL;
            rfield *f = NULL;
            if (m != NULL && c->function != 0) {
                char oname[256];
                if (output_name(c->function, k, oname, sizeof oname)) f = field_named(m, oname);
            } else if (m != NULL && k < m->npub) {
                f = &m->f[k];
            }
            if (f != NULL) {
                int64_t rc = write_array(c, dst, word, -1, f->dtype, (int)f->rank, f->ext, f->data, f->nbytes);
                if (rc) c->rc_override = rc;
            } else {
                out_missing(c, nm, "was neither a dst nor a RESULT field of the C reference's call");
            }
            free(rv);
        }
        free(bytes);
        free(v);
#endif
    }
}

/* ---- RESULTs: captured whole (record), served from the model (stand-in) ------------------------------------------- */

typedef int64_t (*fn_result_read_t)(int64_t, int64_t *, int64_t *, int64_t, char *, int64_t);
typedef int64_t (*fn_result_notice_t)(int64_t, int64_t, int64_t *, char *, int64_t, int64_t *);
typedef int64_t (*fn_result_free_t)(int64_t);
typedef int64_t (*fn_last_result_t)(int64_t *);

static void field_set(rfield *f, const char *name, int64_t dtype, int rank, const int64_t *ext, const void *data,
                      int64_t nbytes) {
    f->name = strdup(name);
    f->dtype = dtype;
    f->rank = rank;
    for (int a = 0; a < 8; ++a) f->ext[a] = a < rank ? ext[a] : 0;
    f->unit = -1;
    f->nbytes = nbytes;
    f->data = (unsigned char *)malloc((size_t)(nbytes > 0 ? nbytes : 1));
    if (f->data == NULL) abort();
    if (nbytes > 0 && data) memcpy(f->data, data, (size_t)nbytes);
}

#ifdef GLUE_RECORDER
/* the whole RESULT of a real handle, read once with the real reader: its listed fields (with every handle field's
 * handles as symbols) and its notices as the two fields the core reads them from; written to the record */
static rmodel *capture_model(int64_t r) {
    fn_result_read_t rd = (fn_result_read_t)glue_real("mojolearn_result_read");
    fn_result_notice_t nt = (fn_result_notice_t)glue_real("mojolearn_result_notice");
    int64_t form[MOJOLEARN_RESULT_READ_WORDS] = {0};
    rd(r, form, NULL, 0, NULL, 0);
    int64_t listed = form[1] + form[4];
    int64_t *words = (int64_t *)calloc((size_t)(listed > 0 ? listed : 1) * MOJOLEARN_RESULT_FIELD_WORDS, 8);
    char *names = (char *)calloc((size_t)(form[5] > 0 ? form[5] : 1) + 1, 1);
    if (words == NULL || names == NULL) abort();
    if (listed > 0) rd(r, form, words, listed, names, form[5] + 1);
    /* the notices (read by mojolearn_result_notice; the core keeps them in two fields of their own) */
    glue_sb ntext = {0};
    int64_t ncats[256];
    int64_t nn = 0;
    for (int64_t i = 0; i < 256; ++i) {
        int64_t cat = -1, len = 0;
        if (nt(r, i, &cat, NULL, 0, &len) != 0 || cat < 0) break;
        char *buf = (char *)malloc((size_t)len + 1);
        if (buf == NULL) abort();
        nt(r, i, &cat, buf, len + 1, &len);
        sb_raw(&ntext, buf, (size_t)len);
        sb_raw(&ntext, "", 0);
        sb_reserve(&ntext, 1);
        ntext.p[ntext.n++] = 0;
        ntext.p[ntext.n] = 0;
        ncats[nn++] = cat;
        free(buf);
    }
    rmodel *m = (rmodel *)calloc(1, sizeof(rmodel));
    if (m == NULL) abort();
    m->f = (rfield *)calloc((size_t)(listed + 2 > 0 ? listed + 2 : 1), sizeof(rfield));
    if (m->f == NULL) abort();
    for (int k = 0; k < 4; ++k) m->form[k] = form[k];
    m->npub = form[1];
    m->nlisted = listed;
    int64_t at = 0;
    for (int64_t i = 0; i < listed; ++i) {
        const int64_t *w = words + MOJOLEARN_RESULT_FIELD_WORDS * i;
        rfield *f = &m->f[m->nf++];
        const unsigned char *data = (const unsigned char *)(intptr_t)w[12];
        field_set(f, names + at, w[1], (int)w[2], w + 3, data, data ? w[11] : 0);
        f->zero_width = w[13];
        f->unit = w[14];
        at = w[0];
        if (f->dtype == MOJOLEARN_DTYPE_ESTIMATOR) {
            for (int64_t b = 0; b + 8 <= f->nbytes; b += 8) {
                int64_t h;
                memcpy(&h, f->data + b, 8);
                if (h > 0) {
                    LOCK();
                    int64_t sym = rec_state(h)->sym;
                    UNLOCK();
                    memcpy(f->data + b, &sym, 8);
                }
            }
        }
    }
    if (nn > 0) {
        int64_t e1[1] = {nn};
        field_set(&m->f[m->nf++], "notices", MOJOLEARN_DTYPE_TEXT, 1, e1, ntext.p, (int64_t)ntext.n);
        field_set(&m->f[m->nf++], "notice_categories", MOJOLEARN_DTYPE_I64, 1, e1, ncats, 8 * nn);
    }
    sb_free(&ntext);
    free(words);
    free(names);
    LOCK();
    m->sym = ++g_res_next;
    UNLOCK();
    write_model(m);
    return m;
}

static void capture_error_model(int64_t *model) {
    *model = 0;
    fn_last_result_t lr = (fn_last_result_t)glue_real("mojolearn_core_last_error_result");
    fn_result_free_t fr = (fn_result_free_t)glue_real("mojolearn_result_free");
    int64_t r = 0;
    if (lr(&r) != 0 || r == 0) return;
    rmodel *m = capture_model(r);
    fr(r);
    *model = m->sym;
}
#else
static void capture_error_model(int64_t *model) { *model = 0; }

static rinst *new_rinst(rmodel *m) {
    rinst *r = (rinst *)calloc(1, sizeof(rinst));
    if (r == NULL) abort();
    r->handle = ++g_rinst_next;
    r->m = m;
    r->live = 1;
    r->owned = 1;
    imap_put(&g_results, r->handle, r);
    g_live_results++;
    return r;
}

/* THE RESULT FORM OF AN ANSWER THE C RUNNER TOOK IN DSTS: the recorded RESULT (`base`, may be NULL) with one public
 * field more per dst the C runner passed and this caller did not, named as the output is named (a method's by the
 * recorder's "names" output, a function's by mojolearn_function_output); NULL when there is none to move */
static rmodel *model_plus_dsts(glue_call *c, rmodel *base) {
    char *names = strcmp(c->canon, "member.op") == 0 ? rec_out(c, "names") : NULL;
    char *list[64] = {0};
    int nlist = 0;
    for (char *p = names; p && *p && nlist < 64;) {
        char *comma = strchr(p, ',');
        if (comma) *comma = 0;
        list[nlist++] = unesc(p, strlen(p), NULL);
        p = comma ? comma + 1 : NULL;
    }
    free(names);
    int moved = 0;
    rfield extra[64];
    for (int k = 0; k < 64; ++k) {
        if (c->given_mask & ((uint64_t)1 << k)) continue;
        char nm[64];
        snprintf(nm, sizeof nm, "dsts.%d", k);
        char *v = rec_out(c, nm);
        int64_t dt, e[8], nb;
        int r;
        unsigned char *bytes = NULL;
        if (v == NULL) break;
        char oname[256] = "";
        int named = c->function != 0 ? output_name(c->function, k, oname, sizeof oname)
                                     : (k < nlist ? (snprintf(oname, sizeof oname, "%s", list[k]), 1) : 0);
        if (named && parse_array(v, &dt, &r, e, &bytes, &nb)) {
            memset(&extra[moved], 0, sizeof(rfield));
            field_set(&extra[moved++], oname, dt, r, e, bytes, nb);
        }
        free(bytes);
        free(v);
    }
    for (int i = 0; i < nlist; ++i) free(list[i]);
    if (moved == 0) return NULL;
    int nb = base ? base->nf : 0;
    rmodel *m = (rmodel *)calloc(1, sizeof(rmodel));
    if (m == NULL) abort();
    m->f = (rfield *)calloc((size_t)(nb + moved), sizeof(rfield));
    if (m->f == NULL) abort();
    /* the public fields (the base's, then the moved ones), then the base's form and notice fields */
    int64_t pub = base ? base->npub : 0;
    for (int64_t i = 0; i < pub; ++i) m->f[m->nf++] = base->f[i];
    for (int i = 0; i < moved; ++i) m->f[m->nf++] = extra[i];
    for (int64_t i = pub; i < nb; ++i) m->f[m->nf++] = base->f[i];
    m->npub = pub + moved;
    m->nlisted = (base ? base->nlisted : 0) + moved;
    m->form[1] = m->npub;
    m->form[2] = base ? base->form[2] : 0;
    m->form[0] = (m->npub == 1 && !m->form[2]) ? MOJOLEARN_RESULT_FORM_VALUE : MOJOLEARN_RESULT_FORM_FIELDS;
    for (int64_t i = 0; i < m->npub; ++i) m->form[3] += (int64_t)strlen(m->f[i].name) + 1;
    return m;
}
#endif

void go_new_result(glue_call *c, const char *name, int64_t *p) {
#ifdef GLUE_RECORDER
    out_kv(c, name);
    if (p == NULL || *p == 0) {
        sb_str(&c->outs, "i0");
        return;
    }
    rmodel *m = capture_model(*p);
    rinst *r = (rinst *)calloc(1, sizeof(rinst));
    if (r == NULL) abort();
    r->handle = *p;
    r->m = m;
    r->live = 1;
    LOCK();
    imap_put(&g_results, *p, r);
    UNLOCK();
    sb_add(&c->outs, "R%" PRId64, m->sym);
#else
    if (p == NULL) return;
    char *v = rec_out(c, name);
    rmodel *m = NULL;
    if (v != NULL && v[0] == 'R') m = model_of(strtoll(v + 1, NULL, 10));
    if (strcmp(c->canon, "member.op") == 0 || c->function != 0) {
        rmodel *plus = model_plus_dsts(c, m);
        if (plus != NULL) m = plus;
    }
    if (m != NULL) {
        LOCK();
        *p = new_rinst(m)->handle;
        UNLOCK();
    } else if ((v != NULL && v[0] == 'i') || (v == NULL && plain_fit_entry(c))) {
        *p = 0;   /* (a plain fit's entry: it keeps no RESULT, plain_fit_entry) */
    } else if (v == NULL && c->entry != NULL && strcmp(c->entry->fn, "mojolearn_member_call") == 0 &&
               rec_dst_none(c)) {
        /* mojolearn_member_call has no result parameter. With no dst written (a SCORE: "dst ... NULL / 0 for SCORE",
         * its number in *value) the call keeps nothing to move into a RESULT, and member_call_named answers such a
         * method's result 0 ("0 when the method keeps none"). A member_call whose dst holds an output is moved into
         * the RESULT above (model_plus_dsts) or, unnamed, stays a mismatch. (Second execution: 1 line.) */
        *p = 0;
    } else {
        out_missing(c, name, "was no RESULT of the C reference's call");
    }
    free(v);
#endif
}

#ifndef GLUE_RECORDER
static rinst *rinst_live(int64_t handle, const char *fn) {
    LOCK();
    rinst *r = (rinst *)imap_get(&g_results, handle);
    UNLOCK();
    if (r == NULL || !r->live) {
        refuse(2, "%s: %lld is no live RESULT handle of the glue stand-in", fn, (long long)handle);
        return NULL;
    }
    return r;
}

static rfield *field_named(rmodel *m, const char *name) {
    for (int i = 0; i < m->nf; ++i) {
        if (strcmp(m->f[i].name, name) == 0) return &m->f[i];
    }
    return NULL;
}

static int64_t f_rows(const rfield *f) { return f->rank == 0 ? 1 : f->ext[0]; }
static int64_t f_cols(const rfield *f) {
    if (f->rank < 2) return 0;
    int64_t c = 1;
    for (int64_t a = 1; a < f->rank; ++a) c *= f->ext[a];
    return c;
}

static void field_words(const rfield *f, int64_t *w, int64_t end) {
    w[0] = end;
    w[1] = f->dtype;
    w[2] = f->rank;
    for (int a = 0; a < 8; ++a) w[3 + a] = a < f->rank ? f->ext[a] : 0;
    w[11] = f->nbytes;
    w[12] = (f->data != NULL && f->nbytes > 0) ? (int64_t)(intptr_t)f->data : 0;
    w[13] = f->zero_width;
    w[14] = f->unit;
}
#endif

/* ---- the hand-written exports: the RESULT readers, the frees, the refusal text --------------------------------------- */

#define REAL(fn, type) ((type)glue_real(#fn))

int64_t mojolearn_result_read(int64_t result, int64_t *form, int64_t *words, int64_t n_fields, char *names,
                              int64_t names_cap) {
#ifdef GLUE_RECORDER
    return REAL(mojolearn_result_read, fn_result_read_t)(result, form, words, n_fields, names, names_cap);
#else
    if (form == NULL) return refuse(2, "mojolearn_result_read: form must not be NULL");
    rinst *r = rinst_live(result, "mojolearn_result_read");
    if (r == NULL) return 2;
    rmodel *m = r->m;
    int64_t bytes = 0;
    for (int64_t i = 0; i < m->nlisted; ++i) bytes += (int64_t)strlen(m->f[i].name) + 1;
    for (int k = 0; k < 4; ++k) form[k] = m->form[k];
    form[4] = m->nlisted - m->npub;
    form[5] = bytes;
    form[7] = 0;
    if (m->nlisted == 0) {
        form[6] = 1;
        return 0;
    }
    if (words == NULL || names == NULL || n_fields < m->nlisted || names_cap < bytes) {
        form[6] = 0;
        return 0;
    }
    int64_t at = 0;
    for (int64_t i = 0; i < m->nlisted; ++i) {
        size_t len = strlen(m->f[i].name);
        memcpy(names + at, m->f[i].name, len + 1);
        at += (int64_t)len + 1;
        field_words(&m->f[i], words + MOJOLEARN_RESULT_FIELD_WORDS * i, at);
    }
    form[6] = 1;
    return 0;
#endif
}

int64_t mojolearn_result_form(int64_t result, int64_t *form) {
#ifdef GLUE_RECORDER
    return REAL(mojolearn_result_form, int64_t (*)(int64_t, int64_t *))(result, form);
#else
    if (form == NULL) return refuse(2, "mojolearn_result_form: form must not be NULL");
    rinst *r = rinst_live(result, "mojolearn_result_form");
    if (r == NULL) return 2;
    for (int k = 0; k < 4; ++k) form[k] = r->m->form[k];
    return 0;
#endif
}

int64_t mojolearn_result_fields(int64_t result, int64_t *words, int64_t n_fields, char *names, int64_t names_cap,
                                int64_t *names_length) {
#ifdef GLUE_RECORDER
    return REAL(mojolearn_result_fields, int64_t (*)(int64_t, int64_t *, int64_t, char *, int64_t, int64_t *))(
        result, words, n_fields, names, names_cap, names_length);
#else
    rinst *r = rinst_live(result, "mojolearn_result_fields");
    if (r == NULL) return 2;
    rmodel *m = r->m;
    int64_t bytes = 0;
    for (int64_t i = 0; i < m->npub; ++i) bytes += (int64_t)strlen(m->f[i].name) + 1;
    if (names_length != NULL) *names_length = bytes;
    if (words == NULL && names == NULL) return 0;
    if (words == NULL || names == NULL || n_fields < m->npub || names_cap < bytes) {
        return refuse(2, "mojolearn_result_fields: the result has %lld fields and %lld name bytes", (long long)m->npub,
                      (long long)bytes);
    }
    int64_t at = 0;
    for (int64_t i = 0; i < m->npub; ++i) {
        size_t len = strlen(m->f[i].name);
        memcpy(names + at, m->f[i].name, len + 1);
        at += (int64_t)len + 1;
        field_words(&m->f[i], words + MOJOLEARN_RESULT_FIELD_WORDS * i, at);
    }
    return 0;
#endif
}

int64_t mojolearn_result_count(int64_t result, int64_t *count) {
#ifdef GLUE_RECORDER
    return REAL(mojolearn_result_count, int64_t (*)(int64_t, int64_t *))(result, count);
#else
    if (count == NULL) return refuse(2, "mojolearn_result_count: count must not be NULL");
    rinst *r = rinst_live(result, "mojolearn_result_count");
    if (r == NULL) return 2;
    *count = r->m->npub;
    return 0;
#endif
}

#ifndef GLUE_RECORDER
static int64_t text_answer(const char *fn, const char *s, size_t n, char *buf, int64_t cap, int64_t *length) {
    if (length) *length = (int64_t)n;
    if (buf == NULL) return 0;
    if (cap <= (int64_t)n) return refuse(2, "%s: a buffer of %lld bytes is short for %lld bytes and a NUL", fn,
                                         (long long)cap, (long long)n);
    memcpy(buf, s, n);
    buf[n] = 0;
    return 0;
}
#endif

int64_t mojolearn_result_name(int64_t result, int64_t index, char *buf, int64_t cap, int64_t *length) {
#ifdef GLUE_RECORDER
    return REAL(mojolearn_result_name, int64_t (*)(int64_t, int64_t, char *, int64_t, int64_t *))(result, index, buf,
                                                                                                  cap, length);
#else
    rinst *r = rinst_live(result, "mojolearn_result_name");
    if (r == NULL) return 2;
    if (index < 0 || index >= r->m->npub) {
        return refuse(2, "mojolearn_result_name: index %lld is not in 0 .. %lld", (long long)index,
                      (long long)r->m->npub - 1);
    }
    const char *n = r->m->f[index].name;
    return text_answer("mojolearn_result_name", n, strlen(n), buf, cap, length);
#endif
}

int64_t mojolearn_result_shape(int64_t result, const char *name, int64_t *rank, int64_t *shape) {
#ifdef GLUE_RECORDER
    return REAL(mojolearn_result_shape, int64_t (*)(int64_t, const char *, int64_t *, int64_t *))(result, name, rank,
                                                                                                 shape);
#else
    if (name == NULL || rank == NULL || shape == NULL) {
        return refuse(2, "mojolearn_result_shape: name, rank and shape must not be NULL");
    }
    rinst *r = rinst_live(result, "mojolearn_result_shape");
    if (r == NULL) return 2;
    rfield *f = field_named(r->m, name);
    if (f == NULL) return refuse(1, "KeyError: the result has no field '%s'", name);
    *rank = f->rank;
    for (int a = 0; a < 8; ++a) shape[a] = a < f->rank ? f->ext[a] : 0;
    return 0;
#endif
}

int64_t mojolearn_result_get(int64_t result, const char *name, void *dst, int64_t dst_bytes, int64_t dst_dtype,
                             int64_t *rows, int64_t *cols, int64_t *dtype) {
#ifdef GLUE_RECORDER
    return REAL(mojolearn_result_get, int64_t (*)(int64_t, const char *, void *, int64_t, int64_t, int64_t *,
                                                  int64_t *, int64_t *))(result, name, dst, dst_bytes, dst_dtype, rows,
                                                                         cols, dtype);
#else
    if (name == NULL) return refuse(2, "mojolearn_result_get: name must not be NULL");
    rinst *r = rinst_live(result, "mojolearn_result_get");
    if (r == NULL) return 2;
    rfield *f = field_named(r->m, name);
    if (f == NULL) return refuse(1, "KeyError: the result has no field '%s'", name);
    if (dst != NULL) {
        glue_call c;
        memset(&c, 0, sizeof c);
        c.fn = "mojolearn_result_get";
        int64_t rc = write_array(&c, dst, dst_dtype, (dst_dtype >= 0 && (dst_dtype & MOJOLEARN_LAYOUT_STRIDED)) ? -1
                                                                                                          : dst_bytes,
                                 f->dtype, (int)f->rank, f->ext, f->data, f->nbytes);
        if (rc) return rc;
    }
    int none = f->dtype == MOJOLEARN_DTYPE_NONE;
    if (rows != NULL) *rows = none ? 0 : f->dtype == MOJOLEARN_DTYPE_TEXT ? (f->rank == 0 ? 1 : f->ext[0]) : f_rows(f);
    if (cols != NULL) {
        *cols = none ? 0 : f->dtype == MOJOLEARN_DTYPE_TEXT ? f->nbytes
                                                           : (f->zero_width ? MOJOLEARN_COLS_ZERO_WIDTH : f_cols(f));
    }
    if (dtype != NULL) *dtype = f->dtype;
    return 0;
#endif
}

int64_t mojolearn_result_notice(int64_t result, int64_t index, int64_t *category, char *buf, int64_t cap,
                                int64_t *length) {
#ifdef GLUE_RECORDER
    return REAL(mojolearn_result_notice, fn_result_notice_t)(result, index, category, buf, cap, length);
#else
    if (index < 0) return refuse(2, "mojolearn_result_notice: index %lld is negative", (long long)index);
    rinst *r = rinst_live(result, "mojolearn_result_notice");
    if (r == NULL) return 2;
    rfield *texts = field_named(r->m, "notices"), *cats = field_named(r->m, "notice_categories");
    int64_t n = cats ? cats->nbytes / 8 : 0;
    if (texts == NULL || index >= n) {
        if (category != NULL) *category = -1;
        if (length != NULL) *length = 0;
        return 0;
    }
    const char *p = (const char *)texts->data;
    for (int64_t i = 0; i < index; ++i) p += strlen(p) + 1;
    int64_t cat;
    memcpy(&cat, cats->data + 8 * index, 8);
    if (category != NULL) *category = cat;
    return text_answer("mojolearn_result_notice", p, strlen(p), buf, cap, length);
#endif
}

int64_t mojolearn_result_free(int64_t result) {
#ifdef GLUE_RECORDER
    int64_t rc = REAL(mojolearn_result_free, fn_result_free_t)(result);
    LOCK();
    rinst *r = (rinst *)imap_get(&g_results, result);
    int64_t sym = 0;
    if (r != NULL && r->live) {
        r->live = 0;
        sym = r->m->sym;
        imap_put(&g_results, result, NULL);
    }
    UNLOCK();
    if (sym) write_free('R', sym);
    return rc;
#else
    if (result == 0) return 0;
    LOCK();
    rinst *r = (rinst *)imap_get(&g_results, result);
    int dead = r == NULL || !r->live;
    if (!dead) {
        r->live = 0;
        g_live_results--;
    }
    UNLOCK();
    if (dead) {
        char why[160];
        snprintf(why, sizeof why, "mojolearn_result_free: %lld is %s (a double free)", (long long)result,
                 r == NULL ? "no RESULT the stand-in answered" : "a RESULT freed before");
        report_line(why);
        LOCK();
        g_mismatches++;
        UNLOCK();
    }
    return 0;   /* the core's own answer for a freed or unknown handle: nothing to free */
#endif
}

int64_t mojolearn_core_last_error(char *buf, int64_t cap) {
#ifdef GLUE_RECORDER
    return REAL(mojolearn_core_last_error, int64_t (*)(char *, int64_t))(buf, cap);
#else
    size_t n = t_err != NULL ? t_err_len : 0;
    if (buf != NULL && cap > 0) {
        size_t k = n < (size_t)(cap - 1) ? n : (size_t)(cap - 1);
        if (k) memcpy(buf, t_err, k);
        buf[k] = 0;
    }
    return (int64_t)n;
#endif
}

int64_t mojolearn_core_last_error_result(int64_t *result) {
#ifdef GLUE_RECORDER
    return REAL(mojolearn_core_last_error_result, fn_last_result_t)(result);
#else
    if (result == NULL) return refuse(2, "mojolearn_core_last_error_result: result must not be NULL");
    *result = 0;
    if (t_err == NULL) return 0;
    rmodel *m = t_err_model ? model_of(t_err_model) : NULL;
    if (m == NULL) {
        /* a refusal of the stand-in itself (no recorded call): the three fields every refusal has */
        m = (rmodel *)calloc(1, sizeof(rmodel));
        if (m == NULL) abort();
        m->f = (rfield *)calloc(3, sizeof(rfield));
        if (m->f == NULL) abort();
        int64_t e0[1] = {0};
        field_set(&m->f[0], "kind", MOJOLEARN_DTYPE_TEXT, 0, e0, "Error", 6);
        field_set(&m->f[1], "message", MOJOLEARN_DTYPE_TEXT, 0, e0, t_err, (int64_t)t_err_len + 1);
        field_set(&m->f[2], "text", MOJOLEARN_DTYPE_TEXT, 0, e0, t_err, (int64_t)t_err_len + 1);
        m->nf = 3;
        m->npub = m->nlisted = 3;
        m->form[0] = MOJOLEARN_RESULT_FORM_FIELDS;
        m->form[1] = 3;
        m->form[3] = 5 + 8 + 5;
    }
    LOCK();
    *result = new_rinst(m)->handle;
    UNLOCK();
    return 0;
#endif
}

int64_t mojolearn_member_free(int64_t family, int64_t state) {
#ifdef GLUE_RECORDER
    int64_t rc = REAL(mojolearn_member_free, int64_t (*)(int64_t, int64_t))(family, state);
    int64_t sym = 0;
    LOCK();
    sinst *s = (sinst *)imap_get(&g_states, state);
    if (rc == 0 && s != NULL && s->live) {
        s->live = 0;
        sym = s->sym;
        imap_put(&g_states, state, NULL);   /* a handle the core mints again later is a new symbol */
    }
    UNLOCK();
    if (sym) write_free('S', sym);
    return rc;
#else
    (void)family;
    if (state == 0) return 0;
    LOCK();
    sinst *s = (sinst *)imap_get(&g_states, state);
    int bad = s == NULL || !s->live;
    if (!bad) {
        s->live = 0;
        if (s->owned) g_live_owned--;
    }
    UNLOCK();
    if (bad) {
        char why[200];
        snprintf(why, sizeof why, "mojolearn_member_free: %lld is %s", (long long)state,
                 s == NULL ? "no state the stand-in answered" : "a state freed before (a double free)");
        report_line(why);
        LOCK();
        g_mismatches++;
        UNLOCK();
        return refuse(1, "ValueError: mojolearn core C API: state handle %lld is not live", (long long)state);
    }
    return 0;
#endif
}

int64_t mojolearn_member_held(int64_t state, int64_t *held) {
#ifdef GLUE_RECORDER
    return REAL(mojolearn_member_held, int64_t (*)(int64_t, int64_t *))(state, held);
#else
    if (held == NULL) return refuse(2, "mojolearn_member_held: held must not be NULL");
    LOCK();
    sinst *s = (sinst *)imap_get(&g_states, state);
    *held = (s != NULL && s->live) ? 1 : 0;
    UNLOCK();
    return 0;
#endif
}

/* THE INDEX BASE: a 1-based adapter sets it on every state; the record of that base was made with it set on every
 * state the C runner made (glue_new_state_hook), so the stand-in takes the record's own base as given */
int64_t mojolearn_estimator_index_base(int64_t state, int64_t base) {
    glue_call c;
    glue_begin(&c, "mojolearn_estimator_index_base", "mojolearn_estimator_index_base", GLUE_MUT);
    gi_state(&c, "state", state);
    gi_i64(&c, "base", base);
#ifdef GLUE_RECORDER
    int64_t rc = REAL(mojolearn_estimator_index_base, int64_t (*)(int64_t, int64_t))(state, base);
    return glue_end(&c, rc);
#else
    int64_t rc = glue_lookup(&c);
    if (c.entry == NULL && base == g_index_base) {
        call_free(&c);
        return 0;
    }
    return glue_end(&c, rc);
#endif
}

/* a C-order copy of a described array: a byte copy (no value is computed), done here as the core does it */
int64_t mojolearn_array_contiguous(const mojolearn_strided *src, void *dst, int64_t dst_bytes) {
#ifdef GLUE_RECORDER
    return REAL(mojolearn_array_contiguous, int64_t (*)(const mojolearn_strided *, void *, int64_t))(src, dst,
                                                                                                    dst_bytes);
#else
    if (src == NULL || dst == NULL) return refuse(2, "mojolearn_array_contiguous: src and dst must not be NULL");
    int64_t n = 0, ext[8];
    int rank = 0;
    unsigned char *b = strided_bytes(src, &n, ext, &rank);
    if (b == NULL) return refuse(2, "mojolearn_array_contiguous: rank %lld is outside 0 .. 8", (long long)src->rank);
    if (dst_bytes < n) {
        free(b);
        return refuse(2, "mojolearn_array_contiguous: dst holds %lld bytes, the array %lld", (long long)dst_bytes,
                      (long long)n);
    }
    /* as stored: a byte-swapped array stays swapped (strided_bytes made it native; swap it back) */
    if (src->flags & MOJOLEARN_STRIDED_SWAP) {
        int64_t es = esize(src->dtype);
        int cplx = src->dtype == MOJOLEARN_DTYPE_C64 || src->dtype == MOJOLEARN_DTYPE_C128;
        for (int64_t i = 0; es > 0 && i < n / es; ++i) {
            if (cplx) {
                swap_bytes(b + i * es, es / 2);
                swap_bytes(b + i * es + es / 2, es / 2);
            } else {
                swap_bytes(b + i * es, es);
            }
        }
    }
    memcpy(dst, b, (size_t)n);
    free(b);
    return 0;
#endif
}

/* ---- THE REPORT: the pseudo-function "glue.report", reached by every adapter through its own function path ------- */

/* the generated wrappers of the functions whose exports are here (tools/ops/gen_glue_lib.py WRAPPED) */
int64_t glue_gen_mojolearn_function_find(const char *name, int64_t *function);
int64_t glue_gen_mojolearn_function_describe(int64_t function, int64_t *n_params, int64_t *n_arrays,
                                             int64_t *n_outputs, int64_t *devices, int64_t *modes, int64_t *flags);
int64_t glue_gen_mojolearn_function_param(int64_t function, int64_t index, char *name_buf, int64_t name_cap,
                                          int64_t *reads, int64_t *default_kind, double *default_number,
                                          char *text_buf, int64_t text_cap);
int64_t glue_gen_mojolearn_function_array(int64_t function, int64_t index, char *name_buf, int64_t cap,
                                          int64_t *dtypes, int64_t *rank, int64_t *optional);
int64_t glue_gen_mojolearn_function_output(int64_t function, int64_t index, char *name_buf, int64_t cap,
                                           int64_t *length, int64_t *kind, int64_t *dtype, int64_t *rank);
int64_t glue_gen_mojolearn_function_outputs(int64_t function, int64_t n, const char *const *keys,
                                            const int64_t *kinds, const double *numbers, const int64_t *integers,
                                            const char *const *texts, const double *const *tuples,
                                            const int64_t *const *handles, int64_t n_arrays,
                                            const char *const *array_keys, const int64_t *ranks,
                                            const int64_t *const *shapes, int64_t *dst_ranks, int64_t *dst_shapes,
                                            int64_t *dst_dtypes);
int64_t glue_gen_mojolearn_function_output_dtypes(int64_t function, int64_t n_arrays, const char *const *array_keys,
                                                  const int64_t *array_dtypes, int64_t n_dst, int64_t *dst_dtypes);
int64_t glue_gen_mojolearn_function_call_form(int64_t function, int64_t n, const char *const *keys,
                                              const int64_t *kinds, const double *numbers, const int64_t *integers,
                                              const char *const *texts, const double *const *tuples,
                                              const int64_t *const *handles, int64_t n_arrays,
                                              const char *const *array_keys, const int64_t *ranks,
                                              const int64_t *const *shapes, const int64_t *array_dtypes,
                                              int64_t *dst_ranks, int64_t *dst_shapes, int64_t *dst_dtypes,
                                              int64_t *dst_forms);
int64_t glue_gen_mojolearn_function_call(int64_t function, int64_t n, const char *const *keys, const int64_t *kinds,
                                         const double *numbers, const int64_t *integers, const char *const *texts,
                                         const double *const *tuples, const int64_t *const *handles,
                                         int64_t n_arrays, const char *const *array_keys, const void *const *arrays,
                                         const int64_t *ranks, const int64_t *const *shapes, const int64_t *dtypes,
                                         int64_t n_dst, void *const *dsts, const int64_t *dst_ranks,
                                         const int64_t *const *dst_shapes, const int64_t *dst_dtypes, double *values,
                                         int64_t n_values, int64_t *result);

#define GLUE_FN_REPORT 2000000001LL   /* outside every function id the library answers */
#define IS_REPORT(f) (!glue_recording() && (f) == GLUE_FN_REPORT)

#ifndef GLUE_RECORDER
/* the text of the report: its first line "glue: clean ..." or "glue: FAILED ...", then one line per leaked handle */
static char *report_text(void) {
    glue_sb t = {0};
    LOCK();
    int64_t leaks = 0;
    glue_sb lines = {0};
    for (size_t i = 0; i < g_states.cap; ++i) {
        sinst *s = (sinst *)g_states.v[i];
        if (g_states.k[i] == 0 || s == NULL) continue;
        if (s->owned && s->live && imap_get(&g_ref_freed, s->sym) != NULL) {
            if (leaks < 20) sb_add(&lines, "leak: state %lld (symbol %lld) is never freed; the C reference frees it\n",
                                   (long long)s->handle, (long long)s->sym);
            leaks++;
        }
    }
    int64_t rleaks = 0;
    for (size_t i = 0; i < g_results.cap; ++i) {
        rinst *r = (rinst *)g_results.v[i];
        if (g_results.k[i] == 0 || r == NULL) continue;
        if (r->owned && r->live) {
            if (rleaks < 20) sb_add(&lines, "leak: RESULT %lld (model %lld) is never freed\n", (long long)r->handle,
                                    (long long)r->m->sym);
            rleaks++;
        }
    }
    int clean = g_mismatches == 0 && leaks == 0 && rleaks == 0;
    sb_add(&t, "glue: %s: served %lld calls, %lld mismatches, %lld states and %lld RESULTs not freed\n",
           clean ? "clean" : "FAILED", (long long)g_served, (long long)g_mismatches, (long long)leaks, (long long)rleaks);
    UNLOCK();
    sb_raw(&t, sb_cstr(&lines), lines.n);
    sb_free(&lines);
    return t.p;
}
#endif

int64_t mojolearn_function_find(const char *name, int64_t *function) {
    if (!glue_recording() && name != NULL && strcmp(name, "glue.report") == 0) {
        if (function == NULL) return refuse(2, "mojolearn_function_find: function must not be NULL");
        *function = GLUE_FN_REPORT;
        return 0;
    }
    return glue_gen_mojolearn_function_find(name, function);
}

int64_t mojolearn_function_describe(int64_t function, int64_t *n_params, int64_t *n_arrays, int64_t *n_outputs,
                                    int64_t *devices, int64_t *modes, int64_t *flags) {
    if (IS_REPORT(function)) {
        if (n_params) *n_params = 0;
        if (n_arrays) *n_arrays = 0;
        if (n_outputs) *n_outputs = 1;
        if (devices) *devices = (1 << MOJOLEARN_DEVICE_GPU) | (1 << MOJOLEARN_DEVICE_CPU);
        if (modes) *modes = (1 << MOJOLEARN_MODE_FAST) | (1 << MOJOLEARN_MODE_IDENTICAL);
        if (flags) *flags = 0;
        return 0;
    }
    return glue_gen_mojolearn_function_describe(function, n_params, n_arrays, n_outputs, devices, modes, flags);
}

int64_t mojolearn_function_param(int64_t function, int64_t index, char *name_buf, int64_t name_cap, int64_t *reads,
                                 int64_t *default_kind, double *default_number, char *text_buf, int64_t text_cap) {
    if (IS_REPORT(function)) return refuse(2, "mojolearn_function_param: glue.report takes no parameter %lld",
                                           (long long)index);
    return glue_gen_mojolearn_function_param(function, index, name_buf, name_cap, reads, default_kind, default_number,
                                             text_buf, text_cap);
}

int64_t mojolearn_function_array(int64_t function, int64_t index, char *name_buf, int64_t cap, int64_t *dtypes,
                                 int64_t *rank, int64_t *optional) {
    if (IS_REPORT(function)) return refuse(2, "mojolearn_function_array: glue.report takes no array %lld",
                                           (long long)index);
    return glue_gen_mojolearn_function_array(function, index, name_buf, cap, dtypes, rank, optional);
}

int64_t mojolearn_function_output(int64_t function, int64_t index, char *name_buf, int64_t cap, int64_t *length,
                                  int64_t *kind, int64_t *dtype, int64_t *rank) {
#ifndef GLUE_RECORDER
    if (IS_REPORT(function)) {
        if (index != 0) return refuse(2, "mojolearn_function_output: glue.report has one output");
        if (kind) *kind = MOJOLEARN_OUTPUT_KIND_DATA;
        if (dtype) *dtype = MOJOLEARN_DTYPE_TEXT;
        if (rank) *rank = -1;
        return text_answer("mojolearn_function_output", "report", 6, name_buf, cap, length);
    }
#endif
    return glue_gen_mojolearn_function_output(function, index, name_buf, cap, length, kind, dtype, rank);
}

#ifndef GLUE_RECORDER
/* the name of a function's visible output k (the stand-in's own recorded answer of mojolearn_function_output) */
static int output_name(int64_t function, int64_t k, char *buf, size_t cap) {
    int64_t len = 0;
    char *saved = t_err ? strdup(t_err) : NULL;   /* a miss here is no refusal of the caller's call */
    size_t saved_len = t_err_len;
    int64_t saved_model = t_err_model;
    int ok = mojolearn_function_output(function, k, buf, (int64_t)cap, &len, NULL, NULL, NULL) == 0;
    if (saved) {
        set_error(saved, saved_len, saved_model);
        free(saved);
    }
    return ok;
}
#endif

/* a function's visible output count: the record's describe of it (record: the real library's) */
int64_t glue_n_outputs(int64_t function) {
    int64_t n = 0;
    if (glue_recording()) {
        int64_t (*describe)(int64_t, int64_t *, int64_t *, int64_t *, int64_t *, int64_t *, int64_t *) =
            (int64_t (*)(int64_t, int64_t *, int64_t *, int64_t *, int64_t *, int64_t *, int64_t *))glue_real(
                "mojolearn_function_describe");
        if (describe(function, NULL, NULL, &n, NULL, NULL, NULL) != 0) n = 0;
    } else if (mojolearn_function_describe(function, NULL, NULL, &n, NULL, NULL, NULL) != 0) {
        n = 0;
    }
    return n > 0 && n < 4096 ? n : 0;
}

static void report_sizes(int64_t *dst_ranks, int64_t *dst_shapes, int64_t *dst_dtypes, int64_t *dst_forms) {
    if (dst_ranks) dst_ranks[0] = -1;
    if (dst_dtypes) dst_dtypes[0] = MOJOLEARN_DTYPE_TEXT;
    if (dst_forms) dst_forms[0] = MOJOLEARN_CALL_FORM_RESULT;
    for (int a = 0; dst_shapes && a < 8; ++a) dst_shapes[a] = 0;
}

int64_t mojolearn_function_outputs(int64_t function, int64_t n, const char *const *keys, const int64_t *kinds,
                                   const double *numbers, const int64_t *integers, const char *const *texts,
                                   const double *const *tuples, const int64_t *const *handles, int64_t n_arrays,
                                   const char *const *array_keys, const int64_t *ranks, const int64_t *const *shapes,
                                   int64_t *dst_ranks, int64_t *dst_shapes, int64_t *dst_dtypes) {
    if (IS_REPORT(function)) {
        report_sizes(dst_ranks, dst_shapes, dst_dtypes, NULL);
        return 0;
    }
    /* (audit w120a: a probe too, so the base-1 record's probe is answered for the "__index_base__" a 1-based adapter
     * sends with this ask; was: the probe asked the real library at base 0. glue_probe_function_call passes the C
     * runner's own arrays, never these thread arrays, so the copy below does not alias) */
    if (glue_recording()) {
        glue_base_values(&n, &keys, &kinds, &numbers, &integers, &texts, &tuples, &handles);
    }
    return glue_gen_mojolearn_function_outputs(function, n, keys, kinds, numbers, integers, texts, tuples, handles,
                                               n_arrays, array_keys, ranks, shapes, dst_ranks, dst_shapes, dst_dtypes);
}

int64_t mojolearn_function_output_dtypes(int64_t function, int64_t n_arrays, const char *const *array_keys,
                                         const int64_t *array_dtypes, int64_t n_dst, int64_t *dst_dtypes) {
    if (IS_REPORT(function)) return 0;
    return glue_gen_mojolearn_function_output_dtypes(function, n_arrays, array_keys, array_dtypes, n_dst, dst_dtypes);
}

int64_t mojolearn_function_call_form(int64_t function, int64_t n, const char *const *keys, const int64_t *kinds,
                                     const double *numbers, const int64_t *integers, const char *const *texts,
                                     const double *const *tuples, const int64_t *const *handles, int64_t n_arrays,
                                     const char *const *array_keys, const int64_t *ranks,
                                     const int64_t *const *shapes, const int64_t *array_dtypes, int64_t *dst_ranks,
                                     int64_t *dst_shapes, int64_t *dst_dtypes, int64_t *dst_forms) {
    if (IS_REPORT(function)) {
        report_sizes(dst_ranks, dst_shapes, dst_dtypes, dst_forms);
        return 0;
    }
    if (glue_recording()) {   /* a probe too (audit w120a: see mojolearn_function_outputs) */
        glue_base_values(&n, &keys, &kinds, &numbers, &integers, &texts, &tuples, &handles);
    }
    return glue_gen_mojolearn_function_call_form(function, n, keys, kinds, numbers, integers, texts, tuples, handles,
                                                 n_arrays, array_keys, ranks, shapes, array_dtypes, dst_ranks,
                                                 dst_shapes, dst_dtypes, dst_forms);
}

int64_t mojolearn_function_call(int64_t function, int64_t n, const char *const *keys, const int64_t *kinds,
                                const double *numbers, const int64_t *integers, const char *const *texts,
                                const double *const *tuples, const int64_t *const *handles, int64_t n_arrays,
                                const char *const *array_keys, const void *const *arrays, const int64_t *ranks,
                                const int64_t *const *shapes, const int64_t *dtypes, int64_t n_dst,
                                void *const *dsts, const int64_t *dst_ranks, const int64_t *const *dst_shapes,
                                const int64_t *dst_dtypes, double *values, int64_t n_values, int64_t *result) {
#ifndef GLUE_RECORDER
    if (IS_REPORT(function)) {
        char *text = report_text();
        rmodel *m = (rmodel *)calloc(1, sizeof(rmodel));
        if (m == NULL) abort();
        m->f = (rfield *)calloc(1, sizeof(rfield));
        if (m->f == NULL) abort();
        int64_t e0[1] = {0};
        field_set(&m->f[0], "report", MOJOLEARN_DTYPE_TEXT, 0, e0, text, (int64_t)strlen(text) + 1);
        m->nf = 1;
        m->npub = m->nlisted = 1;
        m->form[0] = MOJOLEARN_RESULT_FORM_VALUE;
        m->form[1] = 1;
        m->form[3] = 7;
        free(text);
        if (result != NULL) {
            LOCK();
            rinst *r = new_rinst(m);
            r->owned = 0;   /* the report's own RESULT is no leak of the adapter's */
            g_live_results--;
            *result = r->handle;
            UNLOCK();
        }
        return 0;
    }
#endif
    if (glue_recording() && !glue_probing()) {
        glue_probe_function_call(function, n, keys, kinds, numbers, integers, texts, tuples, handles, n_arrays,
                                 array_keys, ranks, shapes, dtypes);
        glue_base_values(&n, &keys, &kinds, &numbers, &integers, &texts, &tuples, &handles);
    }
    return glue_gen_mojolearn_function_call(function, n, keys, kinds, numbers, integers, texts, tuples, handles,
                                            n_arrays, array_keys, arrays, ranks, shapes, dtypes, n_dst, dsts,
                                            dst_ranks, dst_shapes, dst_dtypes, values, n_values, result);
}

/* THE INDEX BASE OF A FUNCTION CALL (record of base 1): the reserved named INT "__index_base__" added to the values the
 * real library is given (the canonical arguments are the C runner's own: gi_named leaves it out). Positional values
 * (keys NULL) cannot carry it: they go as they are. The arrays are this thread's until its next call. */
static __thread const char *t_keys[1024];
static __thread int64_t t_kinds[1024], t_integers[1024];
static __thread double t_numbers[1024];
static __thread const char *t_texts[1024];
static __thread const double *t_tuples[1024];
static __thread const int64_t *t_handles[1024];
void glue_base_values(int64_t *n, const char *const **keys, const int64_t **kinds, const double **numbers,
                      const int64_t **integers, const char *const **texts, const double *const **tuples,
                      const int64_t *const **handles) {
    if (g_index_base == 0 || *n >= 1023 || (*n > 0 && *keys == NULL)) return;
    int64_t m = *n;
    for (int64_t i = 0; i < m; ++i) {
        t_keys[i] = (*keys)[i];
        t_kinds[i] = *kinds ? (*kinds)[i] : MOJOLEARN_VALUE_FLOAT;
        t_numbers[i] = *numbers ? (*numbers)[i] : 0.0;
        t_integers[i] = *integers ? (*integers)[i] : (int64_t)t_numbers[i];
        t_texts[i] = *texts ? (*texts)[i] : NULL;
        t_tuples[i] = *tuples ? (*tuples)[i] : NULL;
        t_handles[i] = *handles ? (*handles)[i] : NULL;
    }
    t_keys[m] = "__index_base__";
    t_kinds[m] = MOJOLEARN_VALUE_INT;
    t_numbers[m] = (double)g_index_base;
    t_integers[m] = g_index_base;
    t_texts[m] = NULL;
    t_tuples[m] = NULL;
    t_handles[m] = NULL;
    *n = m + 1;
    *keys = t_keys;
    *kinds = t_kinds;
    *numbers = t_numbers;
    *integers = t_integers;
    *texts = t_texts;
    *tuples = t_tuples;
    *handles = t_handles;
}

/* ---- AN ANSWER AND ITS READ IN ONE CALL: the answer is the plain read's (its canonical name), the read the model's -- */

static int64_t answer_and_read(int64_t rc, int64_t *result, int64_t *form, int64_t *words, int64_t n_fields,
                               char *names, int64_t names_cap) {
    if (rc != 0 || result == NULL || *result == 0) {
        if (result != NULL && rc != 0) *result = 0;
        return rc;
    }
    return mojolearn_result_read(*result, form, words, n_fields, names, names_cap);
}

int64_t mojolearn_estimator_present_read(int64_t state, const char *name, int64_t *result, int64_t *form,
                                         int64_t *words, int64_t n_fields, char *names, int64_t names_cap) {
    if (form == NULL) return refuse(2, "mojolearn_estimator_present_read: form must not be NULL");
    glue_call c;
    glue_begin(&c, "mojolearn_estimator_present_read", "mojolearn_estimator_present", GLUE_READ);
    gi_state(&c, "state", state);
    gi_text(&c, "name", name);
    int64_t rc;
#ifdef GLUE_RECORDER
    rc = REAL(mojolearn_estimator_present, int64_t (*)(int64_t, const char *, int64_t *))(state, name, result);
#else
    rc = glue_lookup(&c);
#endif
    if (glue_answered(&c, rc)) go_new_result(&c, "result", result);
    rc = glue_end(&c, rc);
    return answer_and_read(rc, result, form, words, n_fields, names, names_cap);
}

int64_t mojolearn_estimator_get_params_read(int64_t state, int64_t deep, int64_t *result, int64_t *form,
                                            int64_t *words, int64_t n_fields, char *names, int64_t names_cap) {
    if (form == NULL) return refuse(2, "mojolearn_estimator_get_params_read: form must not be NULL");
    glue_call c;
    glue_begin(&c, "mojolearn_estimator_get_params_read", "mojolearn_estimator_get_params", GLUE_READ);
    gi_state(&c, "state", state);
    gi_i64(&c, "deep", deep);
    int64_t rc;
#ifdef GLUE_RECORDER
    rc = REAL(mojolearn_estimator_get_params, int64_t (*)(int64_t, int64_t, int64_t *))(state, deep, result);
#else
    rc = glue_lookup(&c);
#endif
    if (glue_answered(&c, rc)) go_new_result(&c, "result", result);
    rc = glue_end(&c, rc);
    return answer_and_read(rc, result, form, words, n_fields, names, names_cap);
}

/* ---- THE PROBES (record only): the reads an adapter makes that the C runner does not, asked at the same moment --------
 * Each is an ordinary call through this library's own export, so it is recorded like any other (marked a probe). A
 * probe is asked only on the C runner's own thread outside a probe, and never after a refusal (the C runner reads that
 * refusal's text next). docs/ADAPTERS_GLUE_TESTS.md "probes" lists them; an adapter's call that none covers is a
 * mismatch that names itself, and is added here (or the adapter asks what the C runner asks). */

#ifdef GLUE_RECORDER
static int probe_enter(void) {
    if (t_probe) return 0;
    t_probe = 1;
    return 1;
}
static void probe_leave(void) { t_probe = 0; }

void glue_probe_state(int64_t family, int64_t state) {
    if (state == 0 || !probe_enter()) return;
    LOCK();
    sinst *s = (sinst *)imap_get(&g_states, state);
    if (s != NULL) {
        if (family >= 0) s->family = family;
        else family = s->family;
    }
    UNLOCK();
    int64_t mask, devices, modes, len = 0, device, vendor, mode, count = 0;
    mojolearn_member_capabilities(family, state, &mask, &devices, &modes);
    if (mojolearn_estimator_class(state, NULL, 0, &len) == 0) {
        char *buf = (char *)malloc((size_t)len + 1);
        if (buf) mojolearn_estimator_class(state, buf, len + 1, &len);
        free(buf);
    }
    mojolearn_member_used(family, state, &device, &vendor, &mode);
    if (mojolearn_estimator_notice(family, state, -1, NULL, 0, NULL, NULL, &count) == 0) {
        for (int64_t i = 0; i < count && i < 64; ++i) {
            int64_t cat = 0;
            len = 0;
            mojolearn_estimator_notice(family, state, i, NULL, 0, &len, &cat, NULL);
            char *buf = (char *)malloc((size_t)len + 1);
            if (buf) mojolearn_estimator_notice(family, state, i, buf, len + 1, &len, &cat, NULL);
            free(buf);
        }
    }
    probe_leave();
}

void glue_probe_attribute(const char *estimator, int64_t state, const char *attribute) {
    if (estimator == NULL || attribute == NULL || !probe_enter()) return;
    int64_t r = 0, form[6], items = -1, rank = 0, ext[8];
    if (mojolearn_estimator_present(state, attribute, &r) == 0 && r != 0) mojolearn_result_free(r);
    mojolearn_estimator_attribute_form(estimator, state, attribute, form);
    mojolearn_estimator_attribute_items(estimator, state, attribute, &items);
    mojolearn_estimator_attribute_shape_n(estimator, state, attribute, &rank, ext, 8);
    probe_leave();
}

void glue_probe_param(int64_t state, const char *key) {
    if (key == NULL || !probe_enter()) return;
    int64_t nn = 0, ni = 0, tl = 0, count = 0, tlen = 0, rank = 0, ext[2], container = 0;
    if (mojolearn_estimator_get_param_sizes(state, key, &nn, &ni, &tl) == 0) {
        double *numbers = (double *)calloc((size_t)(nn > 0 ? nn : 1), 8);
        int64_t *ints = (int64_t *)calloc((size_t)(ni > 0 ? ni : 1), 8);
        char *texts = (char *)calloc((size_t)tl + 1, 1);
        if (numbers && ints && texts) {
            mojolearn_estimator_get_param_items(state, key, nn ? numbers : NULL, nn, ni ? ints : NULL, ni,
                                                texts, tl + 1, &count, &tlen);
        }
        free(numbers);
        free(ints);
        free(texts);
    }
    mojolearn_estimator_get_param_shape(state, key, &rank, ext, &container);
    probe_leave();
}

void glue_probe_member_call(int64_t family, int64_t state, int64_t op, int64_t flags, const void *x, int64_t rows,
                            int64_t cols, int64_t x_dtype, const void *y, int64_t y_rows, int64_t y_cols,
                            int64_t y_dtype, int64_t n_keywords, const char *const *keywords, const int64_t *kinds,
                            const double *numbers, const int64_t *integers, const double *const *tuples,
                            int64_t n_arrays) {
    if (!probe_enter()) return;
    int64_t form[MOJOLEARN_X_FORM_WORDS], counts[64], t = 0;
    mojolearn_member_call_form(family, state, op, flags, x, rows, cols, x_dtype, y, y_rows, y_cols, y_dtype, n_keywords,
                               form);
    mojolearn_member_call_form_named(family, state, op, flags, x, rows, cols, x_dtype, y, y_rows, y_cols, y_dtype,
                                     n_keywords, keywords, kinds, numbers, integers, tuples, n_arrays, form);
    mojolearn_member_list_counts(family, state, op, flags, counts, 64, &t);
    probe_leave();
}

void glue_probe_function_call(int64_t function, int64_t n, const char *const *keys, const int64_t *kinds,
                              const double *numbers, const int64_t *integers, const char *const *texts,
                              const double *const *tuples, const int64_t *const *handles, int64_t n_arrays,
                              const char *const *array_keys, const int64_t *ranks, const int64_t *const *shapes,
                              const int64_t *dtypes) {
    if (!probe_enter()) return;
    int64_t n_outputs = 0;
    if (mojolearn_function_describe(function, NULL, NULL, &n_outputs, NULL, NULL, NULL) == 0 && n_outputs >= 0
        && n_outputs < 4096) {
        int64_t k = n_outputs > 0 ? n_outputs : 1;
        int64_t *dr = (int64_t *)calloc((size_t)k, 8), *ds = (int64_t *)calloc((size_t)(8 * k), 8);
        int64_t *dd = (int64_t *)calloc((size_t)k, 8), *df = (int64_t *)calloc((size_t)k, 8);
        if (dr && ds && dd && df) {
            mojolearn_function_call_form(function, n, keys, kinds, numbers, integers, texts, tuples, handles, n_arrays,
                                         array_keys, ranks, shapes, dtypes, dr, ds, dd, df);
            mojolearn_function_outputs(function, n, keys, kinds, numbers, integers, texts, tuples, handles, n_arrays,
                                       array_keys, ranks, shapes, dr, ds, dd);
        }
        free(dr);
        free(ds);
        free(dd);
        free(df);
    }
    probe_leave();
}

/* THE PROLOGUE: every schema read an adapter may make at load or per call, answered once into the record (the
 * estimators' parameters, methods, outputs and attributes; the functions' parameters, arrays and outputs; the
 * handshake). Asked by the first call of the process, before the C runner's own. */
static void prologue(void) {
    if (!probe_enter()) return;
    char buf[4096];
    int64_t len = 0;
    mojolearn_core_abi_version();
    mojolearn_core_schema_hash();
    mojolearn_core_version(NULL, 0, &len);
    mojolearn_core_version(buf, sizeof buf, &len);
    len = 0;
    mojolearn_core_citation(NULL, 0, &len);
    if (len > 0) {
        char *cite = (char *)malloc((size_t)len + 1);
        if (cite) mojolearn_core_citation(cite, len + 1, &len);
        free(cite);
    }
    int64_t device, vendor, mode;
    mojolearn_core_column(&device, &vendor, &mode);
    int64_t ne = mojolearn_estimator_count();
    for (int64_t i = 0; i < ne; ++i) {
        char name[256];
        if (mojolearn_estimator_name(i, name, sizeof name, &len) != 0) continue;
        int64_t family, kind, n_params = 0, count = 0;
        mojolearn_estimator_describe(name, &family, &kind, &n_params);
        for (int64_t j = 0; j < n_params; ++j) {
            int64_t reads, dkind;
            double dnum;
            char pname[256], ptext[1024];
            mojolearn_estimator_param(name, j, pname, sizeof pname, &reads, &dkind, &dnum, ptext, sizeof ptext);
        }
        char mname[256], oname[256];
        if (mojolearn_estimator_method(name, NULL, -1, NULL, 0, &count, NULL, NULL, NULL, NULL, NULL, NULL, NULL) == 0) {
            for (int64_t k = 0; k < count; ++k) {
                int64_t op, fo, in, out, od, role, q, cnt, n_out = 0;
                if (mojolearn_estimator_method(name, NULL, k, mname, sizeof mname, &cnt, &op, &fo, &in, &out, &od,
                                               &role, &q) != 0) continue;
                mojolearn_estimator_method(name, mname, 0, NULL, 0, &cnt, &op, &fo, &in, &out, &od, &role, &q);
                if (mojolearn_estimator_method_output(name, mname, -1, NULL, 0, &n_out, NULL, NULL) == 0) {
                    for (int64_t o = 0; o < n_out; ++o) {
                        int64_t dt, rk;
                        mojolearn_estimator_method_output(name, mname, o, oname, sizeof oname, &n_out, &dt, &rk);
                    }
                }
            }
        }
        count = 0;
        if (mojolearn_estimator_attribute_info(name, NULL, -1, NULL, 0, &count, NULL, NULL) == 0) {
            for (int64_t k = 0; k < count; ++k) {
                int64_t cnt, rk, dt;
                char aname[256];
                if (mojolearn_estimator_attribute_info(name, NULL, k, aname, sizeof aname, &cnt, &rk, &dt) == 0) {
                    mojolearn_estimator_attribute_info(name, aname, 0, NULL, 0, &cnt, &rk, &dt);
                }
            }
        }
        mojolearn_estimator_model_format(name, buf, sizeof buf, &len);
        mojolearn_estimator_closed_text(name, buf, sizeof buf, &len);
    }
    int64_t nf = mojolearn_function_count();
    for (int64_t i = 0; i < nf; ++i) {
        char path[512];
        int64_t id = 0, n_params = 0, n_arrays = 0, n_outputs = 0, devices, modes, flags;
        if (mojolearn_function_name(i, path, sizeof path, &len) != 0) continue;
        if (mojolearn_function_find(path, &id) != 0) continue;
        mojolearn_function_describe(id, &n_params, &n_arrays, &n_outputs, &devices, &modes, &flags);
        for (int64_t j = 0; j < n_params; ++j) {
            int64_t reads, dkind;
            double dnum;
            char pname[256], ptext[1024];
            mojolearn_function_param(id, j, pname, sizeof pname, &reads, &dkind, &dnum, ptext, sizeof ptext);
        }
        for (int64_t j = 0; j < n_arrays; ++j) {
            int64_t dts, rk, opt;
            char aname[256];
            mojolearn_function_array(id, j, aname, sizeof aname, &dts, &rk, &opt);
        }
        for (int64_t j = 0; j < n_outputs; ++j) {
            int64_t olen, kind, dt, rk;
            char oname[256];
            mojolearn_function_output(id, j, oname, sizeof oname, &olen, &kind, &dt, &rk);
        }
    }
    int64_t nv = mojolearn_verify_count();
    for (int64_t i = 0; i < nv; ++i) {
        int64_t kind;
        mojolearn_verify_name(i, buf, sizeof buf, &len, &kind);
    }
    probe_leave();
}

/* the names of a member call's outputs, for the RESULT form of an answer the C runner took in dsts: the method of the
 * state's class whose op and query this call has, and its outputs (mojolearn_estimator_method / _method_output) */
static void member_output_names(glue_call *c, int64_t state, int64_t n) {
    char cls[256], mname[256], oname[256];
    int64_t len = 0, count = 0;
    typedef int64_t (*fclass)(int64_t, char *, int64_t, int64_t *);
    typedef int64_t (*fmethod)(const char *, const char *, int64_t, char *, int64_t, int64_t *, int64_t *, int64_t *,
                               int64_t *, int64_t *, int64_t *, int64_t *, int64_t *);
    typedef int64_t (*fout)(const char *, const char *, int64_t, char *, int64_t, int64_t *, int64_t *, int64_t *);
    fclass klass = (fclass)glue_real("mojolearn_estimator_class");
    fmethod method = (fmethod)glue_real("mojolearn_estimator_method");
    fout output = (fout)glue_real("mojolearn_estimator_method_output");
    if (klass(state, cls, sizeof cls, &len) != 0) return;
    if (method(cls, NULL, -1, NULL, 0, &count, NULL, NULL, NULL, NULL, NULL, NULL, NULL) != 0) return;
    for (int64_t k = 0; k < count; ++k) {
        int64_t op = 0, fo = 0, q = -1, cnt;
        if (method(cls, NULL, k, mname, sizeof mname, &cnt, &op, &fo, NULL, NULL, NULL, NULL, &q) != 0) continue;
        int match = c->op == MOJOLEARN_OP_FIT ? (op == MOJOLEARN_OP_FIT && fo == c->query)
                                              : (op == c->op && q + 1 == c->query);
        if (!match) continue;
        out_kv(c, "names");
        for (int64_t o = 0; o < n; ++o) {
            int64_t dt, rk, n_out;
            if (output(cls, mname, o, oname, sizeof oname, &n_out, &dt, &rk) != 0) break;
            if (o) sb_str(&c->outs, ",");
            sb_esc(&c->outs, oname, strlen(oname));
        }
        return;
    }
}
#else
void glue_probe_state(int64_t family, int64_t state) { (void)family; (void)state; }
void glue_probe_attribute(const char *estimator, int64_t state, const char *attribute) {
    (void)estimator; (void)state; (void)attribute;
}
void glue_probe_param(int64_t state, const char *key) { (void)state; (void)key; }
void glue_probe_member_call(int64_t family, int64_t state, int64_t op, int64_t flags, const void *x, int64_t rows,
                            int64_t cols, int64_t x_dtype, const void *y, int64_t y_rows, int64_t y_cols,
                            int64_t y_dtype, int64_t n_keywords, const char *const *keywords, const int64_t *kinds,
                            const double *numbers, const int64_t *integers, const double *const *tuples,
                            int64_t n_arrays) {
    (void)family; (void)state; (void)op; (void)flags; (void)x; (void)rows; (void)cols; (void)x_dtype; (void)y;
    (void)y_rows; (void)y_cols; (void)y_dtype; (void)n_keywords; (void)keywords; (void)kinds; (void)numbers;
    (void)integers; (void)tuples; (void)n_arrays;
}
void glue_probe_function_call(int64_t function, int64_t n, const char *const *keys, const int64_t *kinds,
                              const double *numbers, const int64_t *integers, const char *const *texts,
                              const double *const *tuples, const int64_t *const *handles, int64_t n_arrays,
                              const char *const *array_keys, const int64_t *ranks, const int64_t *const *shapes,
                              const int64_t *dtypes) {
    (void)function; (void)n; (void)keys; (void)kinds; (void)numbers; (void)integers; (void)texts; (void)tuples;
    (void)handles; (void)n_arrays; (void)array_keys; (void)ranks; (void)shapes; (void)dtypes;
}
#endif

/* record: the output names of a member call answered in dsts (glue_member_names, called by the three member
 * wrappers after their dsts); the stand-in reads them back in model_from_dsts */
void glue_member_names(glue_call *c, int64_t state, int64_t n) {
#ifdef GLUE_RECORDER
    if (c->dsts_given && n > 0) member_output_names(c, state, n);
#else
    (void)c;
    (void)state;
    (void)n;
#endif
}

/* the first call of a recording process asks the prologue (glue_begin calls it outside the lock) */
static int g_prologue = 0;
void glue_first_call(void) {
#ifdef GLUE_RECORDER
    if (g_prologue || t_probe) return;
    g_prologue = 1;
    prologue();
#endif
}

/* an interchange entry (DLPack, Arrow: a pointer or a callback of the caller's crosses) the stand-in does not replay */
int64_t glue_unserved(const char *name) {
    return refuse(1, "NotImplementedError: glue stand-in: %s is not replayed (an interchange entry: "
                     "docs/ADAPTERS_GLUE_TESTS.md, limits)", name);
}

/* THE PROCESS'S SUMMARY on stderr at exit (the report pseudo-function is the gate; this line is for a reader) */
__attribute__((destructor)) static void glue_summary(void) {
#ifndef GLUE_RECORDER
    if (g_inited) {
        fprintf(stderr, "glue stand-in: served %lld calls, %lld mismatches\n", (long long)g_served,
                (long long)g_mismatches);
    }
#endif
}

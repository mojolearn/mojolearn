/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/conformance_reader.h: THE ONE SET OF CASES' reader for C and C++ runners (lane adapters-thin, 2026-12-09;
 * adapters-dedup-PLAN.md Layer 3; the format: tools/ops/conformance_cases.py). capi/tests/conformance.d holds one
 * RECORD per line: its kind (F, E, S, V, X, M), then its JSON value as pre-order TAB-separated tokens (n, t, f, i<int>,
 * d<double>, s<text>, a<n>, o<n> with k<key> before each entry's value). This file parses a record into a node arena
 * and answers lookups by key and index; a runner walks the record exactly as its generated predecessor walked the
 * generated arrays. Header-only, C99, no allocation per lookup (one arena per record, freed by cr_free).
 *
 *   cr_file f; cr_open(&f, path)            the file (path NULL: $MOJOLEARN_CASES, else the given default)
 *   cr_record r; while (cr_next(&f, &r))    each record: r.kind ('E', 'X', ...), r.root (the value's node)
 *   cr_get(&r, node, "key")                 an object's entry (-1 none)       cr_at(&r, node, i)  an array's item
 *   cr_len(&r, node)                        an array's / object's count        cr_kind(&r, node)   'n' 't' 'f' 'i' 'd' 's' 'a' 'o'
 *   cr_int(&r, node) / cr_num(&r, node)     a number (an int as double too)    cr_str(&r, node)    a string (NUL-ended)
 *   cr_free(&r); cr_close(&f)
 * A count line "# count E 557" is kept in f.counts (cr_count(&f, 'E')), so a runner fails when it replayed fewer.
 *   cr_where(&f)                            the name of the file the last record came from, beside f.line_no
 *
 * THE PARTS (lane w1285, 2026-12-31; conformance_cases.py ONE PART A UNIT). The path a runner opens is the INDEX,
 * capi/tests/conformance.d/case_index.cases: the header, a line "# part <name> <records> <bytes> <sha256>" for each part
 * (<name>.cases beside the index) and lines "# run <name> <n>", the order: the next <n> records of that part, run after
 * run. cr_next follows the runs, so a runner sees one sequence of records and opens no part itself. A part that is
 * missing, ends inside a run or holds records after its last run is said on stderr and ends the iteration as a malformed
 * record does (f->bad). A file with no "# part" line is a whole one (a scoped copy, $MOJOLEARN_CASES) and is read as it
 * is. The parts are open together, one small buffer each: some eighty files.
 *
 * lane thin3-core (audit of thin2-core): bounded and checked. Every allocation goes through cr_xalloc / cr_xrealloc,
 * which end the run (exit 2, the reason on stderr) when memory is refused; a line longer than CR_LINE_MAX, a token
 * past the line's end, an array / object whose count is negative or larger than the tokens left on its line, or a
 * child count other than the stated one makes the record MALFORMED: cr_next prints "case file line <n>: <why>",
 * sets f->bad and ends the iteration (returns 0), so a runner reads fewer records than the header's `# count` and
 * fails; the C loaders also check f->bad by name. cr_at / cr_get never index outside the arena.
 */
#ifndef MOJOLEARN_CONFORMANCE_READER_H
#define MOJOLEARN_CONFORMANCE_READER_H

#include <errno.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    char kind;       /* n t f i d s a o */
    int64_t count;   /* a / o: items; s: bytes */
    int64_t first;   /* a / o: the first child's node index (children are consecutive subtrees) */
    int64_t next;    /* the node after this one's subtree */
    int64_t integer;
    double number;
    char *wide;      /* i beyond int64: its digits (integer then has no exact value; cr_int / cr_integer refuse it) */
    char *text;      /* s: the unescaped text; o: unused */
    char *key;       /* the key of an object's entry (NULL elsewhere) */
} cr_node;

typedef struct {
    char kind;
    int64_t root;
    cr_node *nodes;
    int64_t n_nodes;
    int64_t cap;
    char *line;
} cr_record;

/* one part of the index: its file, opened at its first run, and where its reading stands */
typedef struct {
    char *name; /* "<part>.cases" */
    FILE *fp;
    long long line_no;
} cr_part;

typedef struct {
    int64_t part;
    long long records;
} cr_run;

typedef struct {
    FILE *fp;      /* the index, or a whole case file */
    char *path;    /* as opened */
    FILE *now;     /* what cr_line reads: fp, then the part of the current run */
    cr_part *parts;
    int64_t n_parts;
    cr_run *runs;
    int64_t n_runs;
    int64_t runs_cap;
    int64_t run;   /* the current run; -1 while fp is read */
    long long left; /* its records not read yet */
    int64_t counts[256];
    char *buf;
    size_t cap;
    /* lane thin2-core: the header's "# schema_hash <n> function_schema_hash <m>" (0 when absent), so a C runner checks
       the cases against its header's MOJOLEARN_SCHEMA_HASH as the generated conformance.h's _HASH did */
    long long schema_hash;
    long long function_schema_hash;
    /* lane thin3-core: the line number of the last line read (in the file cr_where names), and 1 once a record was
       malformed */
    long long line_no;
    int bad;
    /* lane w11-release-gate: 1 when the header holds a `# filter <why>` line: a SCOPED copy of the case file (the
       affected tier's, tools/ops/check_tiers.py cases), whose kinds may hold no record; the loaders accept a zero count
       of a kind only then (the repository's file has no such line, so an empty kind there still fails) */
    int filtered;
} cr_file;

/* the longest line the reader takes (1 GiB): longer is a malformed file, never an int overflow in fgets' size */
#define CR_LINE_MAX ((size_t)1 << 30)

static void *cr_xrealloc(void *p, size_t count, size_t size) {
    if (size && count > ((size_t)-1) / size) {
        fprintf(stderr, "conformance_reader: an allocation of %zu x %zu bytes overflows\n", count, size);
        exit(2);
    }
    void *q = realloc(p, (count * size) != 0 ? count * size : 1);
    if (q == NULL) {
        fprintf(stderr, "conformance_reader: out of memory (%zu x %zu bytes)\n", count, size);
        exit(2);
    }
    return q;
}

static void *cr_xalloc(size_t count, size_t size) {
    void *p = cr_xrealloc(NULL, count, size);
    memset(p, 0, (count * size) != 0 ? count * size : 1);
    return p;
}

static char *cr_unescape(const char *s, size_t n) {
    char *out = (char *)cr_xalloc(n + 1, 1);
    size_t j = 0;
    for (size_t i = 0; i < n; i++) {
        if (s[i] == '\\' && i + 1 < n) {
            char c = s[++i];
            if (c == 't') out[j++] = '\t';
            else if (c == 'n') out[j++] = '\n';
            else if (c == 'r') out[j++] = '\r';
            else if (c == 'x' && i + 2 < n) {
                char hex[3] = {s[i + 1], s[i + 2], 0};
                out[j++] = (char)strtol(hex, NULL, 16);
                i += 2;
            } else out[j++] = c; /* "\\\\" */
        } else out[j++] = s[i];
    }
    out[j] = 0;
    return out;
}

static int cr_open(cr_file *f, const char *path) {
    memset(f, 0, sizeof *f);
    f->run = -1;
    const char *given = getenv("MOJOLEARN_CASES");
    if (given && *given) path = given;
    if (path == NULL) return 0;
    f->fp = f->now = fopen(path, "rb");
    if (f->fp == NULL) return 0;
    f->path = (char *)cr_xalloc(strlen(path) + 1, 1);
    strcpy(f->path, path);
    return 1;
}

static inline const char *cr_where(const cr_file *f) {
    return f->run >= 0 && f->run < f->n_runs ? f->parts[f->runs[f->run].part].name : (f->path ? f->path : "?");
}

static int64_t cr_count(const cr_file *f, char kind) { return f->counts[(unsigned char)kind]; }

static int64_t cr_push(cr_record *r) {
    if (r->n_nodes == r->cap) {
        r->cap = r->cap ? 2 * r->cap : 64;
        r->nodes = (cr_node *)cr_xrealloc(r->nodes, (size_t)r->cap, sizeof(cr_node));
    }
    memset(&r->nodes[r->n_nodes], 0, sizeof(cr_node));
    return r->n_nodes++;
}

/* one value from the token cursor *at (NUL-separated tokens in r->line, `end` one past the last token's NUL);
   returns its node, or -1 with *why set when the record is malformed (a token past the end, an unknown token kind, a
   count that is negative or larger than the tokens left, an object entry without its k<key> token) */
static int64_t cr_value(cr_record *r, char **at, char *end, const char *key, const char **why) {
    if (*at >= end) {
        *why = "a value is missing at the end of the line";
        return -1;
    }
    char *tok = *at;
    size_t len = strlen(tok);
    *at = tok + len + 1;
    int64_t me = cr_push(r);
    r->nodes[me].key = key ? cr_unescape(key, strlen(key)) : NULL;
    r->nodes[me].kind = tok[0];
    switch (tok[0]) {
    /* an int of any size (the format's ints are Python's): `number` is its nearest double read from the digits (equal
       to (double)integer within int64), so an int beyond int64 (a scale of 2^121) compares whole as a number; strtoll
       saturates `integer` there, so the node keeps its digits in `wide` and the int64 readers refuse it in words */
    case 'i':
        errno = 0;
        r->nodes[me].integer = strtoll(tok + 1, NULL, 10);
        if (errno == ERANGE) r->nodes[me].wide = cr_unescape(tok + 1, len - 1);
        r->nodes[me].number = strtod(tok + 1, NULL);
        break;
    case 'd': r->nodes[me].number = strtod(tok + 1, NULL); break;
    case 's': r->nodes[me].text = cr_unescape(tok + 1, len - 1); r->nodes[me].count = (int64_t)strlen(r->nodes[me].text); break;
    case 'a': case 'o': {
        long long n = strtoll(tok + 1, NULL, 10);
        /* every item takes at least one token of at least two bytes (an object's entry two tokens): a count above the
           bytes left is malformed, never a loop past the line */
        if (n < 0 || n > (long long)(end - *at)) {
            *why = "an array or object count is negative or larger than the tokens left on the line";
            return -1;
        }
        r->nodes[me].count = (int64_t)n;
        r->nodes[me].first = r->n_nodes;
        for (long long i = 0; i < n; i++) {
            const char *k = NULL;
            if (tok[0] == 'o') {
                if (*at >= end || (*at)[0] != 'k') {
                    *why = "an object entry has no k<key> token";
                    return -1;
                }
                k = *at + 1; /* the k<key> token */
                *at += strlen(*at) + 1;
            }
            if (cr_value(r, at, end, k, why) < 0) return -1;
        }
        break;
    }
    case 'n': case 't': case 'f': break;
    default:
        *why = "a token of no known kind (n t f i d s a o)";
        return -1;
    }
    r->nodes[me].next = r->n_nodes;
    return me;
}

/* one line into f->buf (its length; -1 at the end). lane thin2-core: plain C11 (fgets into a growing buffer), since
   POSIX getline / ssize_t are not declared under -std=c11 on glibc (the C runners compile with -std=c11) */
static long long cr_line(cr_file *f) {
    size_t got = 0;
    if (f->cap == 0) {
        f->cap = 1 << 16;
        f->buf = (char *)cr_xalloc(f->cap, 1);
    }
    for (;;) {
        if (fgets(f->buf + got, (int)(f->cap - got), f->now) == NULL) return got > 0 ? (long long)got : -1;
        got += strlen(f->buf + got);
        if (got > 0 && f->buf[got - 1] == '\n') return (long long)got;
        if (got + 1 < f->cap) continue; /* a NUL inside the line: never in the format; read on */
        if (f->cap >= CR_LINE_MAX) return -2; /* longer than CR_LINE_MAX: malformed (cr_next says so) */
        f->cap *= 2;
        f->buf = (char *)cr_xrealloc(f->buf, f->cap, 1);
    }
}

/* an index line of the parts ("# part ..." / "# run ..."), kept. 0, or -1 when it does not read or a run names no part */
static int cr_index_line(cr_file *f) {
    char name[64];
    long long n = 0;
    if (strncmp(f->buf, "# part ", 7) == 0) {
        if (sscanf(f->buf, "# part %63s %lld", name, &n) != 2) return -1;
        f->parts = (cr_part *)cr_xrealloc(f->parts, (size_t)f->n_parts + 1, sizeof(cr_part));
        cr_part *p = &f->parts[f->n_parts++];
        memset(p, 0, sizeof *p);
        p->name = (char *)cr_xalloc(strlen(name) + sizeof ".cases", 1);
        strcpy(p->name, name);
        strcat(p->name, ".cases");
        return 0;
    }
    if (sscanf(f->buf, "# run %63s %lld", name, &n) != 2 || n < 1) return -1;
    size_t len = strlen(name);
    int64_t part = 0;
    while (part < f->n_parts && (strncmp(f->parts[part].name, name, len) || strcmp(f->parts[part].name + len, ".cases")))
        part++;
    if (part == f->n_parts) return -1;
    if (f->n_runs == f->runs_cap) {
        f->runs_cap = f->runs_cap ? 2 * f->runs_cap : 1024;
        f->runs = (cr_run *)cr_xrealloc(f->runs, (size_t)f->runs_cap, sizeof(cr_run));
    }
    f->runs[f->n_runs].part = part;
    f->runs[f->n_runs++].records = n;
    return 0;
}

/* the next run: its part opened at the first one, read on from where it stood. 1, or 0 at the end of the runs (every part
   then read to its end) and when a part does not hold what the index says (f->bad, the reason on stderr) */
static int cr_next_run(cr_file *f) {
    if (f->run >= 0 && f->run < f->n_runs) f->parts[f->runs[f->run].part].line_no = f->line_no;
    if (f->run < f->n_runs) f->run++;
    if (f->run == f->n_runs) {
        for (int64_t i = 0; i < f->n_parts; i++) {
            long long got = 0;
            f->now = f->parts[i].fp;
            while (f->now != NULL && (got = cr_line(f)) > 0 && (f->buf[0] == '#' || f->buf[0] == '\n')) {}
            if (f->now == NULL || got != -1) {
                fprintf(stderr, "case file %s: %s\n", f->parts[i].name,
                        f->now == NULL ? "no run of the index reads it" : "it holds records after the index's last run of it");
                f->bad = 1;
            }
        }
        return 0;
    }
    cr_part *p = &f->parts[f->runs[f->run].part];
    if (p->fp == NULL) {
        const char *slash = strrchr(f->path, '/');
        size_t dir = slash ? (size_t)(slash - f->path) + 1 : 0;
        char *path = (char *)cr_xalloc(dir + strlen(p->name) + 1, 1);
        memcpy(path, f->path, dir);
        strcpy(path + dir, p->name);
        p->fp = fopen(path, "rb");
        if (p->fp == NULL) fprintf(stderr, "case file %s: cannot open this part of %s\n", path, f->path);
        free(path);
        if (p->fp == NULL) {
            f->bad = 1;
            return 0;
        }
    }
    f->now = p->fp;
    f->line_no = p->line_no;
    f->left = f->runs[f->run].records;
    return 1;
}

static int cr_next(cr_file *f, cr_record *r) {
    memset(r, 0, sizeof *r);
    if (f->bad) return 0;
    for (;;) {
        if (f->run >= 0 && f->left == 0 && (f->run == f->n_runs || !cr_next_run(f))) return 0;
        long long got = cr_line(f);
        f->line_no++;
        if (got == -2) {
            fprintf(stderr, "case file %s line %lld: longer than %zu bytes\n", cr_where(f), f->line_no, CR_LINE_MAX);
            f->bad = 1;
            return 0;
        }
        if (got <= 0 && f->run >= 0) {
            fprintf(stderr, "case file %s: it ends %lld records before the index's run of it does\n", cr_where(f), f->left);
            f->bad = 1;
            return 0;
        }
        if (got <= 0) {
            if (f->n_parts == 0) return 0; /* a whole file, read */
            if (!cr_next_run(f)) return 0; /* the index is read: its first run */
            continue;
        }
        if (f->buf[got - 1] == '\n') f->buf[--got] = 0;
        if (f->buf[0] == '#') {
            if (f->run >= 0) continue; /* a part's comment line: the header is the index's */
            if (strncmp(f->buf, "# part ", 7) == 0 || strncmp(f->buf, "# run ", 6) == 0) {
                if (cr_index_line(f) == 0) continue;
                fprintf(stderr, "case file %s line %lld: malformed: %s\n", cr_where(f), f->line_no, f->buf);
                f->bad = 1;
                return 0;
            }
            char kind = 0;
            long long n = 0;
            if (sscanf(f->buf, "# count %c %lld", &kind, &n) == 2) f->counts[(unsigned char)kind] = n;
            if (strncmp(f->buf, "# filter ", 9) == 0) f->filtered = 1;
            (void)sscanf(f->buf, "# schema_hash %lld function_schema_hash %lld", &f->schema_hash,
                         &f->function_schema_hash);
            continue;
        }
        if (got < 2) continue;
        r->line = (char *)cr_xalloc((size_t)got + 1, 1);
        memcpy(r->line, f->buf, (size_t)got + 1);
        for (long long i = 0; i < got; i++)
            if (r->line[i] == '\t') r->line[i] = 0;
        r->kind = r->line[0];
        char *at = r->line + strlen(r->line) + 1, *end = r->line + got + 1;
        const char *why = NULL;
        r->root = cr_value(r, &at, end, NULL, &why);
        if (r->root >= 0 && at != end) why = "tokens left after the record's value";
        if (why != NULL || r->root < 0) {
            fprintf(stderr, "case file %s line %lld (a %c record): malformed: %s\n", cr_where(f), f->line_no, r->kind,
                    why ? why : "no value");
            f->bad = 1;
            /* the partly built record is freed here: the caller sees the end of the iteration */
            for (int64_t i = 0; i < r->n_nodes; i++) {
                free(r->nodes[i].text);
                free(r->nodes[i].key);
            }
            free(r->nodes);
            free(r->line);
            memset(r, 0, sizeof *r);
            return 0;
        }
        if (f->run >= 0) f->left--;
        return 1;
    }
}

static char cr_kind(const cr_record *r, int64_t node) { return node < 0 ? 0 : r->nodes[node].kind; }
static int64_t cr_len(const cr_record *r, int64_t node) { return node < 0 ? 0 : r->nodes[node].count; }

static int64_t cr_at(const cr_record *r, int64_t node, int64_t i) {
    if (node < 0 || (r->nodes[node].kind != 'a' && r->nodes[node].kind != 'o') || i < 0 || i >= r->nodes[node].count)
        return -1;
    int64_t at = r->nodes[node].first;
    for (int64_t k = 0; k < i && at < r->n_nodes; k++) at = r->nodes[at].next;
    return at < r->n_nodes ? at : -1;
}

/* lane thin3-core: a linear walk over an array's items (cr_at is O(i), so a loop over a long data array is O(n^2)):
   for (int64_t e = cr_first(r, node); e >= 0; e = cr_after(r, node, e)) ... */
static int64_t cr_first(const cr_record *r, int64_t node) {
    if (node < 0 || (r->nodes[node].kind != 'a' && r->nodes[node].kind != 'o') || r->nodes[node].count == 0) return -1;
    return r->nodes[node].first;
}
static int64_t cr_after(const cr_record *r, int64_t node, int64_t item) {
    int64_t at = r->nodes[item].next;
    return at < r->nodes[node].next ? at : -1;
}

static int64_t cr_get(const cr_record *r, int64_t node, const char *key) {
    if (node < 0 || r->nodes[node].kind != 'o') return -1;
    int64_t at = r->nodes[node].first;
    for (int64_t k = 0; k < r->nodes[node].count && at < r->n_nodes; k++) {
        if (r->nodes[at].key && strcmp(r->nodes[at].key, key) == 0) return at;
        at = r->nodes[at].next;
    }
    return -1;
}

/* an 'i' node's int64. An int beyond int64 has no exact int64 (strtoll saturated it): a count, id, index, seed or
   integer element read from it would be a clamped value, so the reader refuses it in words and stops (exit 2, as for
   a malformed file); a number reader (cr_num / cr_number) takes its nearest double instead */
static int64_t cr_exact_int(const cr_record *r, int64_t node) {
    if (r->nodes[node].wide) {
        fprintf(stderr, "conformance_reader: the stated integer %s is beyond int64; this reader has no exact int64 "
                        "form of it\n", r->nodes[node].wide);
        exit(2);
    }
    return r->nodes[node].integer;
}

static int64_t cr_int(const cr_record *r, int64_t node) {
    return node < 0 ? 0 : (r->nodes[node].kind == 'i' ? cr_exact_int(r, node) : (int64_t)r->nodes[node].number);
}
static double cr_num(const cr_record *r, int64_t node) { return node < 0 ? 0.0 : r->nodes[node].number; }
static const char *cr_str(const cr_record *r, int64_t node) {
    return (node < 0 || r->nodes[node].kind != 's') ? NULL : r->nodes[node].text;
}

static void cr_free(cr_record *r) {
    for (int64_t i = 0; i < r->n_nodes; i++) {
        free(r->nodes[i].text);
        free(r->nodes[i].wide);
        free(r->nodes[i].key);
    }
    free(r->nodes);
    free(r->line);
    memset(r, 0, sizeof *r);
}

static void cr_close(cr_file *f) {
    if (f->fp) fclose(f->fp);
    for (int64_t i = 0; i < f->n_parts; i++) {
        if (f->parts[i].fp) fclose(f->parts[i].fp);
        free(f->parts[i].name);
    }
    free(f->parts);
    free(f->runs);
    free(f->path);
    free(f->buf);
    memset(f, 0, sizeof *f);
}

/* ---- lane thin2-core: the value forms the C runners hand the library (the generated conformance.h /
   function_conformance.h wrote them as C arrays; the runners now build the same arrays from the records) ---- */

/* a case number: an int, a float, true / false as 1 / 0, or a string "inf" / "-inf" / "nan" (the case files' words
   for a value JSON cannot hold: gen_function_schema.py `_c_number`) */
static inline double cr_number(const cr_record *r, int64_t node) {
    if (node < 0) return 0.0;
    switch (r->nodes[node].kind) {
    case 't': return 1.0;
    case 'f': return 0.0;
    case 's': return strtod(r->nodes[node].text, NULL); /* strtod reads "inf", "-inf", "nan" */
    default: return r->nodes[node].number;
    }
}

/* a case integer (an int, a float truncated as Python's int(), true / false as 1 / 0) */
static inline int64_t cr_integer(const cr_record *r, int64_t node) {
    if (node < 0) return 0;
    switch (r->nodes[node].kind) {
    case 'i': return cr_exact_int(r, node);
    case 't': return 1;
    case 'f': return 0;
    default: return (int64_t)cr_number(r, node);
    }
}

/* an F16 case value (a number, or "inf" / "-inf" / "nan") as its IEEE half bits, round half to even, as the C++
   runner's f16_bits (cpp/tests/conformance.cpp) and numpy's float16 encode it. THE ONE ENCODER of both C programs
   (lane w17-core wrote it for function_smoke.c's function cases; capi_smoke.c's member cases write F16 arrays with it
   too, 2026-12-15): a value conversion only, no arithmetic on the case's numbers */
static inline uint16_t cr_f16_round(uint64_t m, unsigned shift) {
    uint64_t q = m >> shift, rem = m & (((uint64_t)1 << shift) - 1), half = (uint64_t)1 << (shift - 1);
    if (rem > half || (rem == half && (q & 1) == 1)) ++q;
    return (uint16_t)q;
}

static inline uint16_t cr_f16_bits(double v) {
    uint64_t b = 0;
    memcpy(&b, &v, sizeof b);
    uint16_t sign = (uint16_t)((b >> 48) & 0x8000u);
    int exp = (int)((b >> 52) & 0x7ffu);
    uint64_t man = b & 0x000fffffffffffffull;
    if (exp == 0x7ff) return (uint16_t)(sign | (man != 0 ? 0x7e00u : 0x7c00u));
    int e = exp - 1023 + 15;
    if (e >= 0x1f) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return sign;
        /* a subnormal half: the 53-bit significand in units of 2^-24 (a carry to 0x400 is the smallest normal) */
        return (uint16_t)(sign | cr_f16_round(man | ((uint64_t)1 << 52), (unsigned)(43 - e)));
    }
    /* a normal half: exponent and the top 10 fraction bits (a carry into the exponent is right, up to inf) */
    return (uint16_t)(sign | cr_f16_round(((uint64_t)e << 52) | man, 42));
}

/* zeroed, checked (cr_xalloc ends the run when memory is refused); a negative count from a record is malformed */
static inline void *cr_alloc(size_t count, size_t size) { return cr_xalloc(count ? count : 1, size); }

/* NAMED VALUES (the form mojolearn_estimator_new_named, mojolearn_member_fit's keywords and mojolearn_function_call
   take): n, keys, MOJOLEARN_VALUE_* kinds, numbers, integers, texts, tuples. The arrays are the runner's for its life. */
typedef struct {
    int64_t n;
    const char **keys;
    int64_t *kinds;
    double *numbers;
    int64_t *integers;
    const char **texts;
    const double **tuples;
} cr_values;

static inline void cr_values_alloc(cr_values *v, int64_t n) {
    v->n = n;
    v->keys = (const char **)cr_alloc((size_t)n, sizeof(char *));
    v->kinds = (int64_t *)cr_alloc((size_t)n, sizeof(int64_t));
    v->numbers = (double *)cr_alloc((size_t)n, sizeof(double));
    v->integers = (int64_t *)cr_alloc((size_t)n, sizeof(int64_t));
    v->texts = (const char **)cr_alloc((size_t)n, sizeof(char *));
    v->tuples = (const double **)cr_alloc((size_t)n, sizeof(double *));
}

/* lane thin3-core: the six arrays of an EMPTY list (n 0), which a loader does not keep (a kept list lives as long as
   the runner) */
static inline void cr_values_free_empty(cr_values *v) {
    free((void *)v->keys);
    free(v->kinds);
    free(v->numbers);
    free(v->integers);
    free((void *)v->texts);
    free((void *)v->tuples);
    memset(v, 0, sizeof *v);
}

/* A list of CONSTRUCT values ({param, kind, value, cols}: the E records' construct / fit_keywords, an estimator
   case's make.construct) as gen_member_schema.py `construct_c_lines` wrote them: int its integer and number; float its
   number; bool 1 / 0 in both; str its text; numbers its elements (count in integers); array its elements row-major
   (count in integers, columns in numbers, 0 a vector); None nothing. Returns 0, or -1 on a kind it does not know. */
static inline int cr_construct_values(const cr_record *r, int64_t list, cr_values *v) {
    static const char *const kinds[] = {"int", "float", "bool", "str", "None", "numbers", "array"};
    int64_t n = cr_len(r, list);
    cr_values_alloc(v, n);
    for (int64_t j = 0; j < n; j++) {
        int64_t c = cr_at(r, list, j), value = cr_get(r, c, "value");
        const char *kind = cr_str(r, cr_get(r, c, "kind"));
        int64_t code = -1;
        for (int64_t k = 0; kind && k < 7; k++)
            if (!strcmp(kind, kinds[k])) code = k;
        if (code < 0) return -1;
        v->keys[j] = cr_str(r, cr_get(r, c, "param"));
        v->kinds[j] = code;
        if (code == 0) {
            v->integers[j] = cr_integer(r, value);
            v->numbers[j] = (double)v->integers[j];
        } else if (code == 1) {
            v->numbers[j] = cr_number(r, value);
        } else if (code == 2) {
            v->integers[j] = cr_integer(r, value);
            v->numbers[j] = (double)v->integers[j];
        } else if (code == 3) {
            v->texts[j] = cr_str(r, value);
        } else if (code == 5 || code == 6) {
            int64_t cols = code == 6 ? cr_integer(r, cr_get(r, c, "cols")) : 0;
            if (cols < 0) return -1;
            int64_t count = 0;
            for (int64_t item = cr_first(r, value); item >= 0; item = cr_after(r, value, item)) {
                /* an array value's rows are `cols` long each: another length is a wrong-size case (-1) */
                if (cols && (cr_kind(r, item) != 'a' || cr_len(r, item) != cols)) return -1;
                count += cols ? cols : 1;
            }
            double *flat = (double *)cr_alloc((size_t)count, sizeof(double));
            int64_t at = 0;
            for (int64_t item = cr_first(r, value); item >= 0; item = cr_after(r, value, item)) {
                if (cols)
                    for (int64_t e = cr_first(r, item); e >= 0; e = cr_after(r, item, e)) flat[at++] = cr_number(r, e);
                else
                    flat[at++] = cr_number(r, item);
            }
            v->tuples[j] = flat;
            v->integers[j] = count;
            if (code == 6) v->numbers[j] = (double)cols;
        }
    }
    return 0;
}

#endif

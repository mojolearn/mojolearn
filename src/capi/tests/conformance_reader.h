/* SPDX-License-Identifier: Apache-2.0
 *
 * capi/tests/conformance_reader.h: THE ONE CASE FILE's reader for C and C++ runners (lane adapters-thin, 2026-12-09;
 * adapters-dedup-PLAN.md Layer 3; the format: tools/ops/conformance_cases.py). capi/tests/conformance.cases holds one
 * RECORD per line: its kind (F, E, S, V, X), then its JSON value as pre-order TAB-separated tokens (n, t, f, i<int>,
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
 */
#ifndef MOJOLEARN_CONFORMANCE_READER_H
#define MOJOLEARN_CONFORMANCE_READER_H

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

typedef struct {
    FILE *fp;
    int64_t counts[256];
    char *buf;
    size_t cap;
} cr_file;

static char *cr_unescape(const char *s, size_t n) {
    char *out = (char *)malloc(n + 1);
    size_t j = 0;
    for (size_t i = 0; i < n; i++) {
        if (s[i] == '\\' && i + 1 < n) {
            char c = s[++i];
            if (c == 't') out[j++] = '\t';
            else if (c == 'n') out[j++] = '\n';
            else if (c == 'r') out[j++] = '\r';
            else if (c == 'x' && i + 2 < n + 1) {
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
    const char *given = getenv("MOJOLEARN_CASES");
    f->fp = fopen(given && *given ? given : path, "rb");
    return f->fp != NULL;
}

static int64_t cr_count(const cr_file *f, char kind) { return f->counts[(unsigned char)kind]; }

static int64_t cr_push(cr_record *r) {
    if (r->n_nodes == r->cap) {
        r->cap = r->cap ? 2 * r->cap : 64;
        r->nodes = (cr_node *)realloc(r->nodes, (size_t)r->cap * sizeof(cr_node));
    }
    memset(&r->nodes[r->n_nodes], 0, sizeof(cr_node));
    return r->n_nodes++;
}

/* one value from the token cursor *at (NUL-separated tokens in r->line); returns its node */
static int64_t cr_value(cr_record *r, char **at, char *end, const char *key) {
    char *tok = *at;
    size_t len = strlen(tok);
    *at = tok + len + 1;
    int64_t me = cr_push(r);
    r->nodes[me].key = key ? cr_unescape(key, strlen(key)) : NULL;
    r->nodes[me].kind = tok[0];
    switch (tok[0]) {
    case 'i': r->nodes[me].integer = strtoll(tok + 1, NULL, 10); r->nodes[me].number = (double)r->nodes[me].integer; break;
    case 'd': r->nodes[me].number = strtod(tok + 1, NULL); break;
    case 's': r->nodes[me].text = cr_unescape(tok + 1, len - 1); r->nodes[me].count = (int64_t)strlen(r->nodes[me].text); break;
    case 'a': case 'o': {
        int64_t n = strtoll(tok + 1, NULL, 10);
        r->nodes[me].count = n;
        r->nodes[me].first = r->n_nodes;
        for (int64_t i = 0; i < n && *at < end; i++) {
            const char *k = NULL;
            if (tok[0] == 'o') {
                k = *at + 1; /* the k<key> token */
                *at += strlen(*at) + 1;
            }
            (void)cr_value(r, at, end, k);
        }
        break;
    }
    default: break; /* n t f */
    }
    r->nodes[me].next = r->n_nodes;
    return me;
}

static int cr_next(cr_file *f, cr_record *r) {
    memset(r, 0, sizeof *r);
    for (;;) {
        ssize_t got = getline(&f->buf, &f->cap, f->fp);
        if (got <= 0) return 0;
        if (f->buf[got - 1] == '\n') f->buf[--got] = 0;
        if (f->buf[0] == '#') {
            char kind = 0;
            long long n = 0;
            if (sscanf(f->buf, "# count %c %lld", &kind, &n) == 2) f->counts[(unsigned char)kind] = n;
            continue;
        }
        if (got < 2) continue;
        r->line = (char *)malloc((size_t)got + 1);
        memcpy(r->line, f->buf, (size_t)got + 1);
        for (ssize_t i = 0; i < got; i++)
            if (r->line[i] == '\t') r->line[i] = 0;
        r->kind = r->line[0];
        char *at = r->line + strlen(r->line) + 1;
        r->root = cr_value(r, &at, r->line + got + 1, NULL);
        return 1;
    }
}

static char cr_kind(const cr_record *r, int64_t node) { return node < 0 ? 0 : r->nodes[node].kind; }
static int64_t cr_len(const cr_record *r, int64_t node) { return node < 0 ? 0 : r->nodes[node].count; }

static int64_t cr_at(const cr_record *r, int64_t node, int64_t i) {
    if (node < 0 || (r->nodes[node].kind != 'a' && r->nodes[node].kind != 'o') || i < 0 || i >= r->nodes[node].count)
        return -1;
    int64_t at = r->nodes[node].first;
    for (int64_t k = 0; k < i; k++) at = r->nodes[at].next;
    return at;
}

static int64_t cr_get(const cr_record *r, int64_t node, const char *key) {
    if (node < 0 || r->nodes[node].kind != 'o') return -1;
    int64_t at = r->nodes[node].first;
    for (int64_t k = 0; k < r->nodes[node].count; k++) {
        if (r->nodes[at].key && strcmp(r->nodes[at].key, key) == 0) return at;
        at = r->nodes[at].next;
    }
    return -1;
}

static int64_t cr_int(const cr_record *r, int64_t node) {
    return node < 0 ? 0 : (r->nodes[node].kind == 'i' ? r->nodes[node].integer : (int64_t)r->nodes[node].number);
}
static double cr_num(const cr_record *r, int64_t node) { return node < 0 ? 0.0 : r->nodes[node].number; }
static const char *cr_str(const cr_record *r, int64_t node) {
    return (node < 0 || r->nodes[node].kind != 's') ? NULL : r->nodes[node].text;
}

static void cr_free(cr_record *r) {
    for (int64_t i = 0; i < r->n_nodes; i++) {
        free(r->nodes[i].text);
        free(r->nodes[i].key);
    }
    free(r->nodes);
    free(r->line);
    memset(r, 0, sizeof *r);
}

static void cr_close(cr_file *f) {
    if (f->fp) fclose(f->fp);
    free(f->buf);
    memset(f, 0, sizeof *f);
}

#endif
